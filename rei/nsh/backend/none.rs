#![allow(non_camel_case_types)]

use nsh_core::element::Root;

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
