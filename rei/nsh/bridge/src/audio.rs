use std::{
    cell::{Cell, RefCell},
    future::{Future, poll_fn},
    rc::Rc,
    task::{Context, Poll, Waker},
    time::Duration,
};

use nsh_core::audio::{AudioError, AudioEvent, PROGRESS_INTERVAL, PlayerSettings};
use nsh_core::prelude::{AudioPlayer, Owner, Sound, SoundSource, audio_player, load_sound, spawn};

use crate::abi::{closure, failure, guard, sink, status, string_view};
use crate::app::{hand_to, option_kind, uncaught};
use crate::reactive::{engine_thread, handle, slab};

thread_local! {
    pub static faked: Cell<bool> = const { Cell::new(false) };
    static sounds: RefCell<slab<sound>> = const { RefCell::new(slab::new()) };
    static players: RefCell<slab<Rc<player>>> = const { RefCell::new(slab::new()) };
}

fn playable() -> Result<(), failure> {
    engine_thread()?;
    if faked.get() {
        return Ok(());
    }

    match rei_nsh_backend::missing_sound_library() {
        Some(library) => Err((status::unavailable, format!("{library} is missing"))),
        None => Ok(()),
    }
}

fn unowned(run: impl Future<Output = ()> + 'static) {
    Owner::detached().run(|| drop(spawn(run)));
}

fn status_of(error: AudioError) -> status {
    match error {
        AudioError::NotAllowed => status::not_allowed,
        AudioError::Network => status::network,
        AudioError::Decode => status::decode,
        AudioError::NotSupported => status::not_supported,
        AudioError::QuotaExceeded => status::limit_exceeded,
        AudioError::Unavailable => status::unavailable,
        _ => status::failed,
    }
}

fn nanoseconds(time: Duration) -> i64 {
    i64::try_from(time.as_nanos()).unwrap_or(i64::MAX)
}

#[repr(C)]
pub struct time_option {
    pub kind: option_kind,
    pub nanoseconds: i64,
}

impl From<Option<Duration>> for time_option {
    fn from(time: Option<Duration>) -> Self {
        Self {
            kind: option_kind::of(&time),
            nanoseconds: nanoseconds(time.unwrap_or_default()),
        }
    }
}

/// # Safety
/// No requirement: off the engine thread it fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_engine_thread(failure: sink) -> i32 {
    guard(failure, engine_thread)
}

#[repr(C)]
pub struct encoded_bytes {
    pub data: *const u8,
    pub size: usize,
}

#[repr(C)]
pub struct sound_answer {
    pub status: i32,
    pub text: string_view,
    pub nanoseconds: i64,
}

struct voice {
    pub volume: f32,
    pub rate: f32,
}

#[derive(Default)]
struct sound {
    pub loaded: Option<Sound>,
    pub kept: Option<voice>,
}

async fn loading(kept: handle, source: SoundSource, told: closure) {
    match load_sound(source).await {
        Ok(made) => {
            let waiting = sounds.with(|table| {
                table.borrow_mut().get_mut(kept).map(|held| {
                    held.loaded = Some(made.clone());
                    held.kept.take()
                })
            });
            let Some(waiting) = waiting else {
                return;
            };
            if let Some(voice) = waiting {
                made.play(voice.volume, voice.rate);
            }

            let answer = sound_answer {
                status: 0,
                text: string_view::from(""),
                nanoseconds: nanoseconds(made.duration()),
            };
            hand_to(told, "a sound's listener", answer);
        }
        Err(failed) => {
            if sounds.with(|table| table.borrow_mut().take(kept)).is_none() {
                return;
            }

            let answer = sound_answer {
                status: status_of(failed.error) as i32,
                text: string_view::from(failed.message.as_str()),
                nanoseconds: 0,
            };
            hand_to(told, "a sound's listener", answer);
        }
    }
}

fn load(source: SoundSource, told: closure) -> Result<handle, failure> {
    playable()?;
    let kept = sounds.with(|table| table.borrow_mut().insert(sound::default()));
    unowned(loading(kept, source, told));
    Ok(kept)
}

/// # Safety
/// `out` is writable, `source` views `size` readable bytes, and `loaded` is a closure whose argument
/// is a `*const sound_answer` that is readable during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_sound_load(
    failure: sink,
    out: *mut handle,
    source: string_view,
    loaded: closure,
) -> i32 {
    let source = unsafe { source.read() };

    guard(failure, || {
        let made = load(SoundSource::from(source), loaded)?;
        unsafe { out.write(made) };
        Ok(())
    })
}

/// # Safety
/// As `rei_nsh_sound_load`, and `encoded` views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_sound_decode(
    failure: sink,
    out: *mut handle,
    encoded: encoded_bytes,
    loaded: closure,
) -> i32 {
    let bytes = match encoded.size {
        0 => Vec::new(),
        size => unsafe { std::slice::from_raw_parts(encoded.data, size) }.to_vec(),
    };

    guard(failure, || {
        let made = load(SoundSource::from(bytes), loaded)?;
        unsafe { out.write(made) };
        Ok(())
    })
}

fn with_sound(kept: handle, run: impl FnOnce(&mut sound)) -> Result<(), failure> {
    engine_thread()?;
    sounds
        .with(|table| table.borrow_mut().get_mut(kept).map(run))
        .ok_or((status::closed, String::new()))
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's sounds before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_sound_play(
    failure: sink,
    kept: handle,
    volume: f32,
    rate: f32,
) -> i32 {
    guard(failure, || {
        with_sound(kept, |held| match &held.loaded {
            Some(loaded) => loaded.play(volume, rate),
            None => held.kept = Some(voice { volume, rate }),
        })
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's sounds before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_sound_stop(failure: sink, kept: handle) -> i32 {
    guard(failure, || {
        with_sound(kept, |held| match &held.loaded {
            Some(loaded) => loaded.stop(),
            None => held.kept = None,
        })
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's sounds before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_sound_close(failure: sink, kept: handle) -> i32 {
    guard(failure, || {
        engine_thread()?;
        sounds
            .with(|table| table.borrow_mut().take(kept))
            .map(drop)
            .ok_or((status::closed, String::new()))
    })
}

#[repr(C)]
pub struct player_settings {
    pub volume: f32,
    pub rate: f32,
    pub looped: bool,
}

#[repr(i32)]
#[derive(Clone, Copy)]
pub enum player_event_kind {
    load = 0,
    playing = 1,
    paused = 2,
    progress = 3,
    buffer = 4,
    ended = 5,
    failed = 6,
}

#[repr(C)]
pub struct player_event {
    pub kind: player_event_kind,
    pub position: i64,
    pub duration: time_option,
    pub buffering: bool,
    pub status: i32,
    pub text: string_view,
}

impl player_event {
    pub fn plain(kind: player_event_kind) -> Self {
        Self {
            kind,
            position: 0,
            duration: time_option::from(None),
            buffering: false,
            status: 0,
            text: string_view::from(""),
        }
    }

    pub fn viewing(event: &AudioEvent) -> Option<Self> {
        match event {
            AudioEvent::Load { duration } => Some(Self {
                duration: time_option::from(*duration),
                ..Self::plain(player_event_kind::load)
            }),
            AudioEvent::Playing => Some(Self::plain(player_event_kind::playing)),
            AudioEvent::Paused => Some(Self::plain(player_event_kind::paused)),
            AudioEvent::Progress { position, duration } => Some(Self {
                position: nanoseconds(*position),
                duration: time_option::from(*duration),
                ..Self::plain(player_event_kind::progress)
            }),
            AudioEvent::Buffer { buffering } => Some(Self {
                buffering: *buffering,
                ..Self::plain(player_event_kind::buffer)
            }),
            AudioEvent::Ended => Some(Self::plain(player_event_kind::ended)),
            AudioEvent::Failed { error, message } => Some(Self {
                status: status_of(*error) as i32,
                text: string_view::from(message.as_str()),
                ..Self::plain(player_event_kind::failed)
            }),
            _ => None,
        }
    }
}

struct player {
    m_source: String,
    m_told: closure,
    m_open: RefCell<Option<AudioPlayer>>,
    m_refused: Cell<bool>,
}

impl player {
    pub fn new(source: String, told: closure) -> Self {
        Self {
            m_source: source,
            m_told: told,
            m_open: RefCell::new(None),
            m_refused: Cell::new(false),
        }
    }

    pub fn open(self: &Rc<Self>, settings: PlayerSettings) {
        self.m_open
            .replace(Some(audio_player(&self.m_source, settings)));
        let followed = self.clone();
        unowned(async move { followed._follow().await });
    }

    pub fn open_again_if_refused(self: &Rc<Self>) {
        if self.m_refused.take() {
            let settings = self.m_open.borrow().as_ref().map(AudioPlayer::settings);
            self.open(settings.unwrap_or_default());
        }
    }

    pub fn asked(&self, ask: impl FnOnce(&AudioPlayer)) {
        if let Some(open) = &*self.m_open.borrow() {
            ask(open);
        }
    }

    pub fn close(&self) {
        drop(self.m_open.take());
    }

    fn _poll(&self, context: &mut Context<'_>) -> Poll<Option<AudioEvent>> {
        match self.m_open.borrow_mut().as_mut() {
            Some(open) => open.poll_next(context),
            None => Poll::Ready(None),
        }
    }

    async fn _follow(&self) {
        let mut next = poll_fn(|context| self._poll(context)).await;
        while let Some(event) = next {
            let after = self._poll(&mut Context::from_waker(Waker::noop()));
            let refused = matches!(after, Poll::Ready(None));
            self.m_refused.set(refused);
            self._tell(&event);
            if refused || self.m_open.borrow().is_none() {
                return;
            }

            next = match after {
                Poll::Ready(given) => given,
                Poll::Pending => poll_fn(|context| self._poll(context)).await,
            };
        }
    }

    fn _tell(&self, event: &AudioEvent) {
        let Some(mut seen) = player_event::viewing(event) else {
            return;
        };
        if let Err(text) = unsafe { self.m_told.attempt((&raw mut seen).cast()) } {
            uncaught("a player's listener", &text);
        }
    }
}

fn allowed_rate(rate: f32) -> Result<(), failure> {
    if rate == 1.0 || rei_nsh_backend::player_has_rate {
        return Ok(());
    }

    Err((
        status::not_supported,
        "this platform's player plays at the rate of its source".to_owned(),
    ))
}

/// # Safety
/// `out` is writable, `source` views `size` readable bytes, and `listener` is a closure whose argument
/// is a `*const player_event` that is readable during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_player_open(
    failure: sink,
    out: *mut handle,
    source: string_view,
    given: player_settings,
    listener: closure,
) -> i32 {
    let source = unsafe { source.read() };

    guard(failure, || {
        playable()?;
        allowed_rate(given.rate)?;
        let mut settings = PlayerSettings::default();
        settings.volume = given.volume;
        settings.rate = given.rate;
        settings.looped = given.looped;

        let made = Rc::new(player::new(source, listener));
        made.open(settings);
        unsafe { out.write(players.with(|table| table.borrow_mut().insert(made))) };
        Ok(())
    })
}

fn player_of(kept: handle) -> Result<Rc<player>, failure> {
    engine_thread()?;
    players
        .with(|table| table.borrow().get(kept).cloned())
        .ok_or((status::closed, String::new()))
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's players before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_player_play(failure: sink, kept: handle) -> i32 {
    guard(failure, || {
        let found = player_of(kept)?;
        found.open_again_if_refused();
        found.asked(AudioPlayer::play);
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's players before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_player_preload(failure: sink, kept: handle) -> i32 {
    guard(failure, || {
        player_of(kept)?.asked(AudioPlayer::preload);
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's players before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_player_pause(failure: sink, kept: handle) -> i32 {
    guard(failure, || {
        player_of(kept)?.asked(AudioPlayer::pause);
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's players before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_player_seek(failure: sink, kept: handle, nanoseconds: u64) -> i32 {
    let position = Duration::from_nanos(nanoseconds);

    guard(failure, || {
        player_of(kept)?.asked(|open| open.seek(position));
        Ok(())
    })
}

fn change(kept: handle, apply: impl FnOnce(&mut PlayerSettings)) -> Result<(), failure> {
    player_of(kept)?.asked(|open| {
        let mut settings = open.settings();
        apply(&mut settings);
        open.set_settings(settings);
    });
    Ok(())
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's players before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_player_volume(failure: sink, kept: handle, volume: f32) -> i32 {
    guard(failure, || {
        change(kept, |settings| settings.volume = volume)
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's players before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_player_rate(failure: sink, kept: handle, rate: f32) -> i32 {
    guard(failure, || {
        allowed_rate(rate)?;
        change(kept, |settings| settings.rate = rate)
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's players before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_player_looped(failure: sink, kept: handle, looped: bool) -> i32 {
    guard(failure, || {
        change(kept, |settings| settings.looped = looped)
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's players before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_player_close(failure: sink, kept: handle) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let closed = players
            .with(|table| table.borrow_mut().take(kept))
            .ok_or((status::closed, String::new()))?;
        closed.close();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rei_nsh_player_progress_interval() -> u64 {
    PROGRESS_INTERVAL.as_millis() as u64
}
