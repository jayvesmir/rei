#![allow(non_camel_case_types, non_upper_case_globals)]

mod appkit_surface;
mod surfaces;
mod targets;

use std::process::ExitCode;

use nsh_core::desktop::MainWindowOptions;
use nsh_core::element::Root;
use nsh_platform_macos::{AppOptions, AppSource, run_app, set_components};

use appkit_surface::native;

pub use surfaces::{surface, surface_name, take_surface};
pub use targets::{layer, target, target_kind};

pub enum refusal {
    no_backend(String),
    not_main_thread(String),
    platform(String),
}

pub struct launch {
    pub title: Option<String>,
    pub app_id: Option<String>,
    pub size: Option<(i32, i32)>,
}

pub const player_has_rate: bool = true;

pub fn missing_sound_library() -> Option<&'static str> {
    None
}

pub fn run(root: Root, given: launch) -> Result<(), refusal> {
    if unsafe { libc::pthread_main_np() == 0 } {
        return Err(refusal::not_main_thread(
            "AppKit runs on the process's main thread".to_owned(),
        ));
    }

    let mut root = root.application_json(r#"{"quitMode":"lastWindowClosed"}"#);
    let mut options = AppOptions::default();
    if let Some(id) = given.app_id {
        root = root.app_id(id.clone());
        options.app_id = id;
    }
    if let Some(title) = given.title {
        options.title = title;
    }
    if let Some(size) = given.size {
        options.size = size;
    }

    let mut window = MainWindowOptions::default();
    window.attributes.title = Some(options.title.clone());
    root = root.main_window(window);

    set_components(appkit_surface::register);
    if run_app(AppSource::Rust(root), options) != ExitCode::SUCCESS {
        return Err(refusal::platform("AppKit's run failed".to_owned()));
    }

    Ok(())
}

pub fn run_in_memory(_: Root, _: u16, _: u16) -> Result<String, refusal> {
    Err(refusal::no_backend(
        "an in-memory run needs the terminal backend, --@rei//rei/nsh:backend=tui".to_owned(),
    ))
}

pub fn restore() {}
