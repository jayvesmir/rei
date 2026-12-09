use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Arc,
};

use nsh_core::platform::Os;
use nsh_engine::EngineConfig;
use nsh_testing::{Headless, SCREEN_TEXT_LIMIT, screen_texts, windowed_root_with};

use crate::abi::{closure, depth, failure, guard, sink, status, string_view};
use crate::element::{cpp_root, root_closure, root_props};

#[cfg(target_os = "macos")]
const host: Os = Os::MacOs;
#[cfg(target_os = "windows")]
const host: Os = Os::Windows;
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
const host: Os = Os::Linux;

unsafe fn driver<'a>(app: *mut Headless) -> Result<&'a mut Headless, failure> {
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
    out: *mut *mut Headless,
    root: closure,
) -> i32 {
    let root = Arc::new(root_closure(root));

    guard(failure, || {
        if depth.get() > 0 {
            return Err((status::on_engine_thread, String::new()));
        }

        let made = windowed_root_with::<cpp_root>(move || root_props(Some(root.clone())));
        let mut config = EngineConfig::new(made);
        config.environment.os = host;

        let app = Headless::start(config).map_err(|error| (status::failed, error.to_string()))?;
        unsafe { out.write(Box::into_raw(Box::new(app))) };
        Ok(())
    })
}

/// # Safety
/// Called from outside nsh's callbacks, `app` is null or a live app that nothing else uses during
/// the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_first_render(failure: sink, app: *mut Headless) -> i32 {
    guard(failure, || {
        unsafe { driver(app) }?
            .first_render()
            .map_err(|text| (status::step, text))
    })
}

/// # Safety
/// `selector` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a
/// live app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_wait_for(
    failure: sink,
    app: *mut Headless,
    selector: string_view,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?
            .wait_for(&selector)
            .map_err(|text| (status::step, text))
    })
}

/// # Safety
/// `selector` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a
/// live app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_press(
    failure: sink,
    app: *mut Headless,
    selector: string_view,
) -> i32 {
    let selector = unsafe { selector.read() };

    guard(failure, || {
        unsafe { driver(app) }?
            .press(&selector)
            .map_err(|text| (status::step, text))
    })
}

/// # Safety
/// `text` views `size` readable bytes. Called from outside nsh's callbacks, `app` is null or a live
/// app that nothing else uses during the call; called from inside one, `app` is not read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_shows(
    failure: sink,
    app: *mut Headless,
    text: string_view,
) -> i32 {
    let text = unsafe { text.read() };

    guard(failure, || {
        let app = unsafe { driver(app) }?;
        if app.shows(&text) {
            return Ok(());
        }

        let shown = screen_texts(&app.screen().texts(), Some(SCREEN_TEXT_LIMIT));
        Err((
            status::step,
            format!("`{text}` is not on screen; on screen: [{shown}]"),
        ))
    })
}

/// # Safety
/// `app` is null or an app whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_headless_free(app: *mut Headless) {
    if !app.is_null() {
        let app = unsafe { Box::from_raw(app) };
        let _ = catch_unwind(AssertUnwindSafe(move || drop(app)));
    }
}
