#![allow(non_camel_case_types)]

use nsh_core::element::Root;

pub enum refusal {
    no_backend(String),
    #[allow(dead_code)]
    platform(String),
}

fn missing() -> refusal {
    refusal::no_backend("choose one with --@rei//rei/nsh:backend, tui for a terminal".to_owned())
}

pub fn run(_: Root) -> Result<(), refusal> {
    Err(missing())
}

pub fn run_in_memory(_: Root, _: u16, _: u16) -> Result<String, refusal> {
    Err(missing())
}

pub fn restore() {}
