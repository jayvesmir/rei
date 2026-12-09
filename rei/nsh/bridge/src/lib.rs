#![allow(non_camel_case_types, non_upper_case_globals)]

#[cfg(panic = "abort")]
compile_error!("the bridge needs panic = \"unwind\": a failed callback reaches nsh as a panic");

mod abi;
mod app;
mod base;
mod element;
mod flow;
mod journal;
mod reactive;
mod style;
mod testing;
