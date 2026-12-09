use std::{
    cell::RefCell,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Mutex, PoisonError},
};

use log::{Level, LevelFilter, Log, Metadata, Record};
use nsh_core::geometry::{Point, Points};
use nsh_core::platform::Os;
use nsh_engine::EngineConfig;
use nsh_testing::{DragOptions, Headless, SCREEN_TEXT_LIMIT, screen_texts, windowed_root_with};

use crate::abi::{closure, depth, failure, guard, sink, status, string_view};
use crate::element::{bounds, closure_props, cpp_root, point, root_closure};

#[cfg(target_os = "macos")]
const host: Os = Os::MacOs;
#[cfg(target_os = "windows")]
const host: Os = Os::Windows;
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
const host: Os = Os::Linux;

const unknown_prefix: &str = "unknown classes: ";

type class_record = Arc<Mutex<Vec<String>>>;

thread_local! {
    static unknown_classes: RefCell<Option<class_record>> = const { RefCell::new(None) };
}

struct class_log;

impl Log for class_log {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.level() <= Level::Warn && metadata.target().starts_with("nsh_core")
    }

    fn log(&self, record: &Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }

        let text = record.args().to_string();
        if !text.starts_with(unknown_prefix) {
            return;
        }

        let _ = unknown_classes.try_with(|current| {
            if let Some(seen) = current.borrow().as_ref() {
                seen.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(text);
            }
        });
    }

    fn flush(&self) {}
}

static class_logger: class_log = class_log;

pub struct headless_app {
    m_driver: Headless,
    m_unknown: class_record,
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
) -> i32 {
    let root = Arc::new(root_closure(root));

    guard(failure, || {
        if depth.get() > 0 {
            return Err((status::on_engine_thread, String::new()));
        }

        if log::set_logger(&class_logger).is_ok() {
            log::set_max_level(LevelFilter::Warn);
        }

        let unknown = class_record::default();
        let record = unknown.clone();
        let made = windowed_root_with::<cpp_root>(move || {
            unknown_classes.set(Some(record.clone()));
            closure_props(Some(root.clone()))
        });
        let mut config = EngineConfig::new(made);
        config.environment.os = host;

        let started =
            Headless::start(config).map_err(|error| (status::failed, error.to_string()))?;
        let app = headless_app {
            m_driver: started,
            m_unknown: unknown,
        };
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
/// `app` is null or an app whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_free(app: *mut headless_app) {
    if !app.is_null() {
        let app = unsafe { Box::from_raw(app) };
        let _ = catch_unwind(AssertUnwindSafe(move || drop(app)));
    }
}
