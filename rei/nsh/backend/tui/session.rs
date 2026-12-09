use std::{
    io::{self, IsTerminal, Write},
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use nsh_core::platform::ColorScheme;
use nsh_platform_tui::{ColorDepth, CursorStyle, RunEvent, TerminalCapabilities};
use ratatui_crossterm::crossterm::{cursor, event, execute, terminal};

use crate::convert::convert;

static active: AtomicBool = AtomicBool::new(false);
static exit_requested: AtomicBool = AtomicBool::new(false);

pub fn restore() {
    if !active.swap(false, Ordering::AcqRel) {
        return;
    }

    let _ = execute!(
        io::stdout(),
        event::DisableMouseCapture,
        event::DisableBracketedPaste,
        event::DisableFocusChange,
        cursor::SetCursorStyle::DefaultUserShape,
        terminal::LeaveAlternateScreen,
        cursor::Show
    );
    let _ = terminal::disable_raw_mode();
}

pub struct screen_writer;

impl Write for screen_writer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if !active.load(Ordering::Acquire) {
            return Ok(bytes.len());
        }

        io::stdout().write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        io::stdout().flush()
    }
}

pub fn set_cursor(style: CursorStyle) -> io::Result<()> {
    match style {
        CursorStyle::Bar => execute!(io::stdout(), cursor::SetCursorStyle::SteadyBar),
        _ => execute!(io::stdout(), cursor::SetCursorStyle::DefaultUserShape),
    }
}

pub struct session {
    m_capabilities: TerminalCapabilities,
    m_signals: signals,
}

impl session {
    pub fn enter() -> io::Result<Self> {
        if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
            return Err(io::Error::new(
                io::ErrorKind::NotConnected,
                "stdin and stdout are not a terminal",
            ));
        }

        let mut opened = Self {
            m_capabilities: TerminalCapabilities::default(),
            m_signals: signals::install()?,
        };
        terminal::enable_raw_mode()?;
        active.store(true, Ordering::Release);
        opened.m_capabilities = capabilities(&replies());
        execute!(
            io::stdout(),
            terminal::EnterAlternateScreen,
            cursor::Hide,
            event::EnableBracketedPaste,
            event::EnableFocusChange,
            event::EnableMouseCapture
        )?;
        Ok(opened)
    }

    pub fn capabilities(&self) -> TerminalCapabilities {
        self.m_capabilities.clone()
    }

    pub fn poll(&self, wait: Duration) -> io::Result<RunEvent> {
        if exit_requested.load(Ordering::Relaxed) {
            return Ok(RunEvent::Exit);
        }
        if !active.load(Ordering::Acquire) {
            return Err(io::Error::other("the terminal session ended after a panic"));
        }
        if !event::poll(wait)? {
            return Ok(RunEvent::Idle);
        }

        let arrived = event::read()?;
        if matches!(arrived, event::Event::FocusGained) {
            execute!(
                io::stdout(),
                event::EnableBracketedPaste,
                event::EnableFocusChange,
                event::EnableMouseCapture
            )?;
        }

        Ok(convert(arrived))
    }
}

impl Drop for session {
    fn drop(&mut self) {
        restore();
        self.m_signals.put_back();
    }
}

#[cfg(unix)]
struct signals {
    m_saved: Vec<(libc::c_int, libc::sigaction)>,
}

#[cfg(unix)]
extern "C" fn requested(_: libc::c_int) {
    exit_requested.store(true, Ordering::Relaxed);
}

#[cfg(unix)]
impl signals {
    fn install() -> io::Result<Self> {
        let mut installed = Self {
            m_saved: Vec::new(),
        };

        for number in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
            let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
            let mut previous: libc::sigaction = unsafe { std::mem::zeroed() };
            action.sa_sigaction = requested as *const () as libc::sighandler_t;
            unsafe { libc::sigemptyset(&mut action.sa_mask) };
            if unsafe { libc::sigaction(number, &action, &mut previous) } != 0 {
                let failed = io::Error::last_os_error();
                installed.put_back();
                return Err(failed);
            }

            installed.m_saved.push((number, previous));
        }

        Ok(installed)
    }

    fn put_back(&self) {
        for (number, previous) in &self.m_saved {
            unsafe { libc::sigaction(*number, previous, std::ptr::null_mut()) };
        }

        exit_requested.store(false, Ordering::Relaxed);
    }
}

#[cfg(not(unix))]
struct signals;

#[cfg(not(unix))]
impl signals {
    fn install() -> io::Result<Self> {
        Ok(Self)
    }

    fn put_back(&self) {}
}

#[cfg(unix)]
fn replies() -> Vec<u8> {
    let mut out = io::stdout();
    let asked = out
        .write_all(b"\x1b]10;?\x1b\\\x1b]11;?\x1b\\\x1b[c")
        .and_then(|()| out.flush());
    if asked.is_err() {
        return Vec::new();
    }

    let deadline = std::time::Instant::now() + Duration::from_secs(1);
    let mut gathered = Vec::new();
    let mut chunk = [0_u8; 256];
    while !attributes_arrived(&gathered) {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            break;
        }

        let mut watched = libc::pollfd {
            fd: libc::STDIN_FILENO,
            events: libc::POLLIN,
            revents: 0,
        };
        let wait = libc::c_int::try_from(left.as_millis().clamp(1, 1000)).unwrap_or(1000);
        let ready = unsafe { libc::poll(&mut watched, 1, wait) };
        if ready < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
            continue;
        }
        if ready <= 0 {
            break;
        }

        let read =
            unsafe { libc::read(libc::STDIN_FILENO, chunk.as_mut_ptr().cast(), chunk.len()) };
        let Ok(count) = usize::try_from(read) else {
            break;
        };
        if count == 0 {
            break;
        }

        gathered.extend_from_slice(&chunk[..count]);
    }

    gathered
}

#[cfg(not(unix))]
fn replies() -> Vec<u8> {
    Vec::new()
}

#[cfg(unix)]
fn attributes_arrived(gathered: &[u8]) -> bool {
    gathered
        .windows(3)
        .enumerate()
        .filter(|(_, window)| *window == b"\x1b[?")
        .any(|(at, _)| {
            gathered[at + 3..]
                .iter()
                .find(|byte| !byte.is_ascii_digit() && **byte != b';')
                == Some(&b'c')
        })
}

fn reply_color(gathered: &[u8], prefix: &[u8]) -> Option<[u8; 3]> {
    let start = gathered
        .windows(prefix.len())
        .position(|window| window == prefix)?
        + prefix.len();
    let rest = &gathered[start..];
    let end = rest
        .iter()
        .position(|byte| *byte == 0x07 || *byte == 0x1b)
        .unwrap_or(rest.len());
    let channels = std::str::from_utf8(&rest[..end]).ok()?;

    let mut parts = channels.split('/');
    let mut color = [0_u8; 3];
    for slot in &mut color {
        let part = parts.next()?;
        if part.is_empty() || part.len() > 4 {
            return None;
        }

        let value = u32::from_str_radix(part, 16).ok()?;
        let full = (1_u32 << (4 * part.len())) - 1;
        *slot = u8::try_from((value * 255 + full / 2) / full).ok()?;
    }

    Some(color)
}

fn depth() -> ColorDepth {
    let lower = |name: &str| {
        std::env::var(name)
            .ok()
            .map(|value| value.to_ascii_lowercase())
    };

    match lower("NSH_TUI_COLORS").as_deref() {
        Some("truecolor" | "24bit") => return ColorDepth::TrueColor,
        Some("256") => return ColorDepth::Ansi256,
        Some("16") => return ColorDepth::Ansi16,
        Some("mono" | "none") => return ColorDepth::Monochrome,
        _ => {}
    }
    if lower("NO_COLOR").is_some_and(|value| !value.is_empty()) {
        return ColorDepth::Monochrome;
    }

    let term = lower("TERM").unwrap_or_default();
    let program = lower("TERM_PROGRAM").unwrap_or_default();
    let direct = lower("COLORTERM").is_some_and(|value| value == "truecolor" || value == "24bit")
        || term.ends_with("-direct")
        || ["kitty", "alacritty", "ghostty", "foot", "wezterm", "rio"]
            .iter()
            .any(|brand| term.contains(brand))
        || ["iterm.app", "wezterm", "ghostty", "vscode"].contains(&program.as_str());

    if direct {
        ColorDepth::TrueColor
    } else if term.contains("256color") {
        ColorDepth::Ansi256
    } else {
        ColorDepth::Ansi16
    }
}

fn capabilities(gathered: &[u8]) -> TerminalCapabilities {
    let mut found = TerminalCapabilities::default();
    found.foreground_color = reply_color(gathered, b"\x1b]10;rgb:");
    found.background_color = reply_color(gathered, b"\x1b]11;rgb:");
    if let Some([red, green, blue]) = found.background_color {
        let luma = 0.2126 * f32::from(red) + 0.7152 * f32::from(green) + 0.0722 * f32::from(blue);
        found.background = if luma > 127.5 {
            ColorScheme::Light
        } else {
            ColorScheme::Dark
        };
    }

    found.colors = depth();
    found.hyperlinks = !std::env::var("TERM").is_ok_and(|term| term.starts_with("linux"));
    found
}
