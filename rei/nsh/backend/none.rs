#![allow(non_camel_case_types, non_upper_case_globals)]

mod surfaceless;
mod targets;

use nsh_core::element::Root;

pub use surfaceless::{surface, surface_name, take_surface};
pub use targets::{layer, target, target_kind};

pub enum refusal {
    no_backend(String),
    #[allow(dead_code)]
    not_main_thread(String),
    #[allow(dead_code)]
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

fn missing() -> refusal {
    refusal::no_backend(
        "choose one with --@rei//rei/nsh:backend: tui for a terminal, gtk for a window on Linux"
            .to_owned(),
    )
}

pub fn run(_: Root, _: launch) -> Result<(), refusal> {
    Err(missing())
}

pub fn run_in_memory(_: Root, _: u16, _: u16) -> Result<String, refusal> {
    Err(missing())
}

pub fn restore() {}
