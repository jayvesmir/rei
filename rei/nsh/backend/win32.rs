#![allow(non_camel_case_types, non_upper_case_globals)]

mod surfaces;
mod targets;
mod win32_surface;

use std::process::ExitCode;

use nsh_core::element::Root;
use nsh_platform_windows::{AppOptions, AppSource, run_app, set_components};

use win32_surface::native;

pub use surfaces::{surface, surface_name, take_surface};
pub use targets::{layer, target, target_kind};

pub enum refusal {
    no_backend(String),
    #[allow(dead_code)]
    not_main_thread(String),
    platform(String),
}

pub struct launch {
    pub title: Option<String>,
    pub app_id: Option<String>,
    pub size: Option<(i32, i32)>,
}

pub fn run(root: Root, given: launch) -> Result<(), refusal> {
    let mut options = AppOptions::default();
    if let Some(id) = given.app_id {
        options.app_id = id;
    }
    if let Some(title) = given.title {
        options.title = title;
    }
    if let Some(size) = given.size {
        options.size = size;
    }

    set_components(win32_surface::register);
    if run_app(AppSource::Rust(root), options) != ExitCode::SUCCESS {
        return Err(refusal::platform(
            "the window's thread could not start".to_owned(),
        ));
    }

    Ok(())
}

pub fn run_in_memory(_: Root, _: u16, _: u16) -> Result<String, refusal> {
    Err(refusal::no_backend(
        "an in-memory run needs the terminal backend, --@rei//rei/nsh:backend=tui".to_owned(),
    ))
}

pub fn restore() {}
