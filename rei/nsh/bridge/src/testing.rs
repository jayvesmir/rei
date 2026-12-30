use std::{
    collections::HashMap,
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, PoisonError},
    time::{Duration, SystemTime},
};

use nsh_core::desktop::{DesktopCommand, WindowAttributes};
use nsh_core::geometry::{DevicePixels, Point, Points, Size};
use nsh_core::platform::{ColorScheme, Os};
use nsh_core::time::Clock;
use nsh_core::{Command, EventKind, EventPayload, NodeId};
use nsh_engine::EngineConfig;
use nsh_testing::{
    DialogAnswer, DragOptions, Headless, SCREEN_TEXT_LIMIT, TouchAction, TouchPointer, screen_texts,
};

use crate::abi::{borrowed, closure, depth, failure, guard, sink, status, string_view};
use crate::accessible::{accessibility_state, role_index};
use crate::app::{option_kind, text_option};
use crate::audio::{faked, time_option};
use crate::drawn::{drawing, drawn_look, drawn_record};
use crate::element::{bounds, closure_props, point, root_closure};
use crate::journal::{class_record, install, unknown_classes};
use crate::pixels::pixel_size;
use crate::window::window_attributes;

#[cfg(target_os = "macos")]
const host: Os = Os::MacOs;
#[cfg(target_os = "windows")]
const host: Os = Os::Windows;
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
const host: Os = Os::Linux;

pub struct headless_app {
    m_driver: Headless,
    m_unknown: class_record,
    m_drawn: drawn_record,
}

impl headless_app {
    pub fn step(
        &mut self,
        run: impl FnOnce(&mut Headless) -> Result<(), failure>,
    ) -> Result<(), failure> {
        let ran = run(&mut self.m_driver);

        let seen = std::mem::take(
            &mut *self
                .m_unknown
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        if !seen.is_empty() {
            return Err((status::invalid_style, seen.join("; ")));
        }

        ran
    }
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum clock_kind {
    system = 0,
    manual = 1,
}

impl clock_kind {
    pub fn made(self) -> Clock {
        match self {
            clock_kind::system => Clock::system(),
            clock_kind::manual => Clock::manual(SystemTime::now()),
        }
    }
}

unsafe fn driver<'a>(app: *mut headless_app) -> Result<&'a mut headless_app, failure> {
    if depth.get() > 0 {
        return Err((status::on_engine_thread, String::new()));
    }

    unsafe { app.as_mut() }.ok_or((status::disposed, String::new()))
}

/// # Safety
/// `out` is writable, and `root` is a closure whose argument is a writable `*mut el_box` and which
/// may be sent to and shared with the engine's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_start(
    failure: sink,
    out: *mut *mut headless_app,
    root: closure,
    clock: clock_kind,
    windows: bool,
) -> i32 {
    let clock = clock.made();
    let root = Arc::new(root_closure(root));

    guard(failure, || {
        if depth.get() > 0 {
            return Err((status::on_engine_thread, String::new()));
        }

        install();

        let unknown = class_record::default();
        let record = unknown.clone();
        let made = crate::app::rooted(windows, move || {
            faked.set(true);
            unknown_classes.set(Some(record.clone()));
            closure_props(Some(root.clone()))
        });
        let mut config = EngineConfig::new(made);
        config.environment.os = host;
        config.clock = clock;

        let mut started =
            Headless::start(config).map_err(|error| (status::failed, error.to_string()))?;
        let drawn = drawing::record(started.clock());
        started.observe(drawing::watch(&drawn));
        let mut app = headless_app {
            m_driver: started,
            m_unknown: unknown,
            m_drawn: drawn,
        };
        app.m_driver.answer_dialogs_myself();
        unsafe { out.write(Box::into_raw(Box::new(app))) };
        Ok(())
    })
}

/// # Safety
/// Called from outside nsh's callbacks, `app` is null or a live app that nothing else uses during
/// the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_first_render(
    failure: sink,
    app: *mut headless_app,
) -> i32 {
    guard(failure, || {
        unsafe { driver(app) }?.step(|run| run.first_render().map_err(|text| (status::step, text)))
    })
}

/// # Safety
/// Called from outside nsh's callbacks, `app` is null or a live app that nothing else uses during
/// the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_run_for(
    failure: sink,
    app: *mut headless_app,
    milliseconds: u64,
) -> i32 {
    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            if !run.clock().is_manual() {
                return Err((
                    status::step,
                    "run_for needs a manual clock: start the app with testing::clock::manual"
                        .to_owned(),
                ));
            }

            run.run_for(Duration::from_millis(milliseconds))
                .map_err(|text| (status::step, text))
        })
    })
}

/// # Safety
/// `selector` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a
/// live app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_wait_for(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?
            .step(|run| run.wait_for(&selector).map_err(|text| (status::step, text)))
    })
}

/// # Safety
/// `selector` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a
/// live app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_press(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?
            .step(|run| run.press(&selector).map_err(|text| (status::step, text)))
    })
}

/// # Safety
/// `selector` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a
/// live app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_long_press(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.long_press(&selector)
                .map_err(|text| (status::step, text))
        })
    })
}

/// # Safety
/// `selector` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a
/// live app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_hover(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?
            .step(|run| run.hover(&selector).map_err(|text| (status::step, text)))
    })
}

/// # Safety
/// `text` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a live
/// app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_shows(
    failure: sink,
    app: *mut headless_app,
    text: string_view,
) -> i32 {
    let text = unsafe { text.read() };

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            if run.shows(&text) {
                return Ok(());
            }

            let shown = screen_texts(&run.screen().texts(), Some(SCREEN_TEXT_LIMIT));
            Err((
                status::step,
                format!("`{text}` is not on screen; on screen: [{shown}]"),
            ))
        })
    })
}

/// # Safety
/// `selector` views `size` readable bytes and `out` is writable. Called from outside nsh's
/// callbacks, `app` is null or a live app that nothing else uses during the call; called from
/// inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_layout(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
    out: *mut bounds,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            let laid = run
                .screen()
                .layout(&selector)
                .map_err(|text| (status::step, text))?
                .ok_or_else(|| {
                    (
                        status::step,
                        format!("no view on screen matches `{selector}`"),
                    )
                })?;

            unsafe { out.write(bounds::from(&laid.bounds)) };
            Ok(())
        })
    })
}

/// # Safety
/// `selector` views `size` readable bytes, `look` is writable, `transform` takes a pointer to a
/// `transform_step`, `filters` and `backdrop_filters` take a pointer to a `filter`, none of the
/// three unwinds, and `parent` and `children` add into storage that lives during the call. Called
/// from outside nsh's callbacks, `app` is null or a live app that nothing else uses during the
/// call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_drawn(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
    look: *mut drawn_look,
    transform: borrowed,
    filters: borrowed,
    backdrop_filters: borrowed,
    parent: text_list,
    children: text_list,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        let app = unsafe { driver(app) }?;
        let record = app.m_drawn.clone();
        app.step(|run| {
            let screen = run.screen();
            let id = screen.id(&selector).map_err(|text| (status::step, text))?;
            let nodes = screen.layout_nodes();
            let parents = nodes
                .iter()
                .map(|node| (node.id, node.parent))
                .collect::<HashMap<_, _>>();
            let around = std::iter::successors(parents.get(&id).copied(), |outer| {
                parents.get(outer).copied()
            })
            .collect::<Vec<_>>();
            let mut record = record.lock().unwrap_or_else(PoisonError::into_inner);
            let (seen, steps) = record.drawn(id, &around);
            let (own, behind) = record.filters(id);

            unsafe { look.write(seen) };
            for mut step in steps {
                unsafe { transform.call((&raw mut step).cast()) };
            }
            for mut each in own {
                unsafe { filters.call((&raw mut each).cast()) };
            }
            for mut each in behind {
                unsafe { backdrop_filters.call((&raw mut each).cast()) };
            }
            if let Some(outer) = around.first() {
                let named = format!("view:{outer}");
                unsafe { (parent.add)(parent.into, string_view::from(named.as_str())) };
            }
            for inside in nodes.iter().filter(|node| node.parent == id) {
                let named = format!("view:{}", inside.id);
                unsafe { (children.add)(children.into, string_view::from(named.as_str())) };
            }
            Ok(())
        })
    })
}

/// # Safety
/// `selector` and `text` view their `size` readable bytes. Called from outside nsh's callbacks,
/// `app` is null or a live app that nothing else uses during the call; called from inside one,
/// `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_type_text(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
    text: string_view,
) -> i32 {
    let selector = unsafe { selector.read() };
    let text = unsafe { text.read() };

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.type_text(&selector, &text)
                .map_err(|said| (status::step, said))
        })
    })
}

/// # Safety
/// `selector` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a
/// live app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_submit(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?
            .step(|run| run.submit(&selector).map_err(|text| (status::step, text)))
    })
}

/// # Safety
/// `keys` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a live
/// app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_press_key(
    failure: sink,
    app: *mut headless_app,
    keys: string_view,
) -> i32 {
    let keys = unsafe { keys.read() };

    guard(failure, || {
        unsafe { driver(app) }?
            .step(|run| run.press_key(&keys).map_err(|text| (status::step, text)))
    })
}

/// # Safety
/// `keys` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a live
/// app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_hold_keys(
    failure: sink,
    app: *mut headless_app,
    keys: string_view,
    down: bool,
) -> i32 {
    let keys = unsafe { keys.read() };

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.hold_keys(&keys, down)
                .map_err(|text| (status::step, text))
        })
    })
}

/// # Safety
/// `selector` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a
/// live app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_scroll(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
    distance: f32,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.scroll(&selector, Points(distance))
                .map_err(|text| (status::step, text))
        })
    })
}

/// # Safety
/// `selector` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a
/// live app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_drag(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
    offset: point,
) -> i32 {
    let selector = unsafe { selector.read() };
    let moved = Point {
        x: Points(offset.x),
        y: Points(offset.y),
    };

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.drag(&selector, moved, DragOptions::default())
                .map_err(|text| (status::step, text))
        })
    })
}

/// # Safety
/// `url` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a live
/// app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_fail_images(
    failure: sink,
    app: *mut headless_app,
    url: string_view,
) -> i32 {
    let url = unsafe { url.read() };

    guard(failure, || {
        unsafe { driver(app) }?
            .step(|run| run.fail_images(&url).map_err(|text| (status::step, text)))
    })
}

/// # Safety
/// Called from outside nsh's callbacks, `app` is null or a live app that nothing else uses during
/// the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_set_pixel_ratio(
    failure: sink,
    app: *mut headless_app,
    ratio: f32,
) -> i32 {
    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.set_environment(&format!("setPixelRatio({ratio})"), |environment| {
                environment.pixel_ratio = ratio
            })
            .map_err(|text| (status::step, text))
        })
    })
}

/// # Safety
/// `selector` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a
/// live app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_load_image(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
    loaded: pixel_size,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            let id = run
                .screen()
                .id(&selector)
                .map_err(|text| (status::step, text))?;
            let size = Size::new(DevicePixels(loaded.width), DevicePixels(loaded.height));
            run.engine()
                .control()
                .dispatch_event(id, EventKind::Load, EventPayload::Image(size));
            run.settle();
            run.wait(Duration::ZERO)
                .map_err(|text| (status::step, text))
        })
    })
}

/// # Safety
/// `selector` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a
/// live app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_wheel(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
    delta: point,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.wheel(&selector, delta.into())
                .map_err(|text| (status::step, text))
        })
    })
}

/// # Safety
/// `selector` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a
/// live app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_right_click(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.right_click(&selector)
                .map_err(|text| (status::step, text))
        })
    })
}

/// # Safety
/// `selector` views `size` readable bytes and `uris` points to `count` texts that each view their
/// `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a live app that
/// nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_drop_files(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
    uris: *const string_view,
    count: usize,
) -> i32 {
    let selector = unsafe { selector.read() };
    let uris = unsafe { listed(uris, count) }
        .iter()
        .map(|uri| unsafe { uri.read() })
        .collect::<Vec<_>>();

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.drop_files(&selector, uris)
                .map_err(|text| (status::step, text))
        })
    })
}

unsafe fn listed<'a, T>(items: *const T, count: usize) -> &'a [T] {
    match items.is_null() {
        true => &[],
        false => unsafe { std::slice::from_raw_parts(items, count) },
    }
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum touch_action_kind {
    down = 0,
    moved = 1,
    up = 2,
    cancel = 3,
    pause = 4,
}

#[repr(C)]
pub struct touch_action {
    pub kind: touch_action_kind,
    pub target: string_view,
    pub position_kind: option_kind,
    pub position: point,
    pub duration_kind: option_kind,
    pub duration_ms: u64,
}

impl touch_action {
    pub unsafe fn read(&self) -> TouchAction {
        let position = match self.position_kind {
            option_kind::given => Some(self.position.into()),
            option_kind::absent => None,
        };

        match self.kind {
            touch_action_kind::down => TouchAction::Down {
                target: unsafe { self.target.read() },
                position,
            },
            touch_action_kind::moved => TouchAction::Move {
                position: self.position.into(),
            },
            touch_action_kind::up => TouchAction::Up,
            touch_action_kind::cancel => TouchAction::Cancel,
            touch_action_kind::pause => TouchAction::Pause {
                duration: match self.duration_kind {
                    option_kind::given => Some(Duration::from_millis(self.duration_ms)),
                    option_kind::absent => None,
                },
            },
        }
    }
}

#[repr(C)]
pub struct touch_pointer {
    pub id: u32,
    pub actions: *const touch_action,
    pub count: usize,
}

/// # Safety
/// `pointers` points to `count` pointers, each pointing to its `count` actions, whose texts view
/// their `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a live app
/// that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_touch(
    failure: sink,
    app: *mut headless_app,
    pointers: *const touch_pointer,
    count: usize,
) -> i32 {
    let fingers = unsafe { listed(pointers, count) }
        .iter()
        .map(|finger| {
            let actions = unsafe { listed(finger.actions, finger.count) }
                .iter()
                .map(|action| unsafe { action.read() })
                .collect();
            TouchPointer::new(finger.id, actions)
        })
        .collect::<Vec<_>>();

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| run.touch(&fingers).map_err(|text| (status::step, text)))
    })
}

/// # Safety
/// `selector` views `size` readable bytes and `out` is writable. Called from outside nsh's
/// callbacks, `app` is null or a live app that nothing else uses during the call; called from
/// inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_accessibility_state(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
    out: *mut accessibility_state,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            let state = run
                .screen()
                .accessibility_state(&selector)
                .map_err(|text| (status::step, text))?;

            unsafe { out.write(state.into()) };
            Ok(())
        })
    })
}

#[repr(C)]
pub struct accessibility_node {
    pub role_kind: option_kind,
    pub role: i32,
}

#[repr(i32)]
#[derive(Clone, Copy)]
pub enum accessibility_text {
    label = 0,
    name = 1,
    value = 2,
    description = 3,
}

#[repr(C)]
pub struct accessibility_sink {
    pub into: *mut c_void,
    pub write: unsafe extern "C" fn(*mut c_void, accessibility_text, string_view),
}

/// # Safety
/// `selector` views `size` readable bytes, `out` is writable and `texts` writes into storage that
/// lives during the call. Called from outside nsh's callbacks, `app` is null or a live app that
/// nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_accessibility(
    failure: sink,
    app: *mut headless_app,
    selector: string_view,
    out: *mut accessibility_node,
    texts: accessibility_sink,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            let node = run
                .screen()
                .accessibility(Some(&selector))
                .map_err(|text| (status::step, text))?
                .ok_or_else(|| (status::step, format!("no view matches `{selector}`")))?;

            let write = |field: accessibility_text, text: &str| unsafe {
                (texts.write)(texts.into, field, string_view::from(text));
            };
            write(accessibility_text::name, &node.name);
            if let Some(label) = &node.label {
                write(accessibility_text::label, label);
            }
            if let Some(value) = &node.value {
                write(accessibility_text::value, value);
            }
            if let Some(description) = &node.description {
                write(accessibility_text::description, description);
            }

            unsafe {
                out.write(accessibility_node {
                    role_kind: option_kind::of(&node.role),
                    role: role_index(node.role.unwrap_or_default()),
                })
            };
            Ok(())
        })
    })
}

#[repr(C)]
pub struct environment {
    pub dark: bool,
    pub reduce_motion: bool,
    pub screen_reader: bool,
    pub font_scale: f32,
}

/// # Safety
/// Called from outside nsh's callbacks, `app` is null or a live app that nothing else uses during
/// the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_set_environment(
    failure: sink,
    app: *mut headless_app,
    given: environment,
) -> i32 {
    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.set_environment("setEnvironment", |environment| {
                environment.color_scheme = match given.dark {
                    true => ColorScheme::Dark,
                    false => ColorScheme::Light,
                };
                environment.reduce_motion = given.reduce_motion;
                environment.screen_reader = given.screen_reader;
                environment.font_scale = given.font_scale;
            })
            .map_err(|text| (status::step, text))
        })
    })
}

#[repr(u8)]
#[derive(Clone, Copy)]
pub enum audio_command {
    load = 0,
    play = 1,
    stop = 2,
    unload = 3,
    open = 4,
    preload = 5,
    resume = 6,
    pause = 7,
    seek = 8,
    set = 9,
    close = 10,
}

impl audio_command {
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "load" => Some(Self::load),
            "play" => Some(Self::play),
            "stop" => Some(Self::stop),
            "unload" => Some(Self::unload),
            "open" => Some(Self::open),
            "preload" => Some(Self::preload),
            "resume" => Some(Self::resume),
            "pause" => Some(Self::pause),
            "seek" => Some(Self::seek),
            "set" => Some(Self::set),
            "close" => Some(Self::close),
            _ => None,
        }
    }
}

#[repr(C)]
pub struct number_option {
    pub kind: option_kind,
    pub number: f32,
}

impl From<Option<f32>> for number_option {
    fn from(number: Option<f32>) -> Self {
        Self {
            kind: option_kind::of(&number),
            number: number.unwrap_or_default(),
        }
    }
}

#[repr(C)]
pub struct audio_call {
    pub command: audio_command,
    pub source: string_view,
    pub volume: number_option,
    pub rate: number_option,
    pub position: time_option,
}

/// # Safety
/// `each` takes a pointer to an `audio_call` whose source is readable during that call, and does not
/// unwind. Called from outside nsh's callbacks, `app` is null or a live app that nothing else uses
/// during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_audio_calls(
    failure: sink,
    app: *mut headless_app,
    each: borrowed,
) -> i32 {
    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.settle();
            for call in run.audio_calls() {
                let command = audio_command::named(call.command).ok_or_else(|| {
                    let text = format!("the speaker heard an unknown `{}`", call.command);
                    (status::step, text)
                })?;
                let mut seen = audio_call {
                    command,
                    source: string_view::from(call.src.as_str()),
                    volume: number_option::from(call.volume),
                    rate: number_option::from(call.rate),
                    position: time_option::from(call.position),
                };
                unsafe { each.call((&raw mut seen).cast()) };
            }
            Ok(())
        })
    })
}

/// # Safety
/// Called from outside nsh's callbacks, `app` is null or a live app that nothing else uses during
/// the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_end_audio(failure: sink, app: *mut headless_app) -> i32 {
    guard(failure, || {
        unsafe { driver(app) }?.step(|run| run.end_audio().map_err(|text| (status::step, text)))
    })
}

/// # Safety
/// `app` is null or an app whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_free(app: *mut headless_app) {
    if !app.is_null() {
        let app = unsafe { Box::from_raw(app) };
        let _ = catch_unwind(AssertUnwindSafe(move || drop(app)));
    }
}

#[repr(C)]
pub struct text_list {
    pub into: *mut c_void,
    pub add: unsafe extern "C" fn(*mut c_void, string_view),
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum dialog_field {
    title = 0,
    message = 1,
    button = 2,
}

#[repr(C)]
pub struct dialog_sink {
    pub into: *mut c_void,
    pub write: unsafe extern "C" fn(*mut c_void, dialog_field, string_view),
}

/// # Safety
/// Called from outside nsh's callbacks, `app` is null or a live app that nothing else uses during
/// the call; `ids` adds into storage that lives during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_window_ids(
    failure: sink,
    app: *mut headless_app,
    ids: text_list,
) -> i32 {
    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            for id in run.window_ids().map_err(|text| (status::step, text))? {
                unsafe { (ids.add)(ids.into, string_view::from(id.as_str())) };
            }
            Ok(())
        })
    })
}

/// # Safety
/// As `rei_nsh_headless_window_ids`, and `id` views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_press_window_close(
    failure: sink,
    app: *mut headless_app,
    id: string_view,
) -> i32 {
    let id = unsafe { id.read() };
    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.press_window_close(&id)
                .map_err(|text| (status::step, text))
        })
    })
}

/// # Safety
/// As `rei_nsh_headless_window_ids`, `id` views `size` readable bytes, and `seen` takes a pointer
/// to a `window_attributes` whose title is readable during that call, and does not unwind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_window_attributes(
    failure: sink,
    app: *mut headless_app,
    id: string_view,
    seen: borrowed,
) -> i32 {
    let id = unsafe { id.read() };
    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.catch_up();

            let mut found: Option<(NodeId, WindowAttributes)> = None;
            for (node, command) in run.screen().commands() {
                let Command::Desktop(desktop) = command else {
                    continue;
                };

                match (&**desktop, &mut found) {
                    (DesktopCommand::OpenWindow(open), _) if open.options.id == id => {
                        found = Some((*node, open.options.attributes.clone()));
                    }
                    (DesktopCommand::SetAttributes(changed), Some((root, set))) if root == node => {
                        set.merge(changed);
                    }
                    _ => {}
                }
            }

            let (_, set) =
                found.ok_or_else(|| (status::step, format!("no window {id:?} was opened")))?;
            let mut shown = window_attributes::viewing(&set);
            unsafe { seen.call((&raw mut shown).cast()) };
            Ok(())
        })
    })
}

/// # Safety
/// As `rei_nsh_headless_window_ids`; `shown` is writable and `dialog` writes into storage that
/// lives during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_pending_dialog(
    failure: sink,
    app: *mut headless_app,
    shown: *mut bool,
    dialog: dialog_sink,
) -> i32 {
    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            let pending = run.pending_dialog();
            unsafe { shown.write(pending.is_some()) };
            let Some(pending) = pending else {
                return Ok(());
            };

            let write = |field: dialog_field, text: &str| unsafe {
                (dialog.write)(dialog.into, field, string_view::from(text));
            };
            if let Some(title) = &pending.title {
                write(dialog_field::title, title);
            }
            if let Some(message) = &pending.message {
                write(dialog_field::message, message);
            }
            for button in &pending.buttons {
                write(dialog_field::button, &button.text);
            }
            Ok(())
        })
    })
}

/// # Safety
/// As `rei_nsh_headless_window_ids`, `button` views `size` readable bytes, and `text` is absent or
/// views its readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_answer_dialog(
    failure: sink,
    app: *mut headless_app,
    button: string_view,
    text: text_option,
) -> i32 {
    let button = unsafe { button.read() };
    let answer = match unsafe { text.read() } {
        Some(text) => DialogAnswer::TypeAndPress { text, button },
        None => DialogAnswer::Press(button),
    };
    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.answer_dialog(answer)
                .map_err(|text| (status::step, text))
        })
    })
}

/// # Safety
/// As `rei_nsh_headless_window_ids`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_dismiss_dialog(
    failure: sink,
    app: *mut headless_app,
) -> i32 {
    guard(failure, || {
        unsafe { driver(app) }?.step(|run| {
            run.answer_dialog(DialogAnswer::Dismiss)
                .map_err(|text| (status::step, text))
        })
    })
}

/// # Safety
/// As `rei_nsh_headless_window_ids`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_back(failure: sink, app: *mut headless_app) -> i32 {
    guard(failure, || {
        unsafe { driver(app) }?.step(|run| run.back().map_err(|text| (status::step, text)))
    })
}
