#![allow(non_camel_case_types, non_upper_case_globals)]

mod surfaceless;
mod targets;

use std::{slice, sync::OnceLock};

use nsh_base::parts::Part;
use nsh_core::desktop::MainWindowOptions;
use nsh_core::element::Root;
use nsh_core::time::Instant;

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

pub fn run(_: Root, _: launch) -> Result<(), refusal> {
    Err(refusal::no_backend(
        "on the web the page starts the app: define rei::nsh::make_app() and link //rei/nsh:main"
            .to_owned(),
    ))
}

pub fn run_in_memory(_: Root, _: u16, _: u16) -> Result<String, refusal> {
    Err(refusal::no_backend(
        "an in-memory run needs the terminal backend, --@rei//rei/nsh:backend=tui".to_owned(),
    ))
}

pub fn restore() {}

pub fn serve(make: impl Fn() -> Root + 'static, given: launch) {
    nsh_platform_web::set_ui_sets(vec![nsh_base::registry_of([nsh_base::parts::core as Part])]);
    nsh_platform_web::set_root(move || {
        let mut made = make();
        if let Some(id) = &given.app_id {
            made = made.app_id(id.clone());
        }
        if let Some(title) = &given.title {
            let mut window = MainWindowOptions::default();
            window.attributes.title = Some(title.clone());
            made = made.main_window(window);
        }

        made
    });
}

unsafe extern "C" {
    fn __wasm_call_ctors();
    fn rei_nsh_web_main();
}

/// # Safety
/// The page calls it once, after the module is instantiated and before it starts the app.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsh_app_init() {
    unsafe {
        __wasm_call_ctors();
        rei_nsh_web_main();
    }
}

const bad_descriptor: i32 = 8;

const standard_output: i32 = 1;

#[repr(C)]
pub struct ciovec {
    pub buf: *const u8,
    pub buf_len: usize,
}

/// # Safety
/// `pieces` points to `count` readable views of readable bytes, and `written` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __imported_wasi_snapshot_preview1_fd_write(
    descriptor: i32,
    pieces: *const ciovec,
    count: usize,
    written: *mut usize,
) -> i32 {
    let mut text = Vec::new();
    for index in 0..count {
        let piece = unsafe { &*pieces.add(index) };
        if piece.buf_len > 0 {
            text.extend_from_slice(unsafe { slice::from_raw_parts(piece.buf, piece.buf_len) });
        }
    }

    let line = String::from_utf8_lossy(&text);
    match descriptor {
        standard_output => log::info!(target: "rei_nsh", "{}", line.trim_end()),
        _ => log::warn!(target: "rei_nsh", "{}", line.trim_end()),
    }
    unsafe { written.write(text.len()) };
    0
}

/// # Safety
/// No requirement: it ends the module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __imported_wasi_snapshot_preview1_proc_exit(_: i32) -> ! {
    std::process::abort()
}

/// # Safety
/// `count` and `size` are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __imported_wasi_snapshot_preview1_environ_sizes_get(
    count: *mut usize,
    size: *mut usize,
) -> i32 {
    unsafe {
        count.write(0);
        size.write(0);
    }
    0
}

/// # Safety
/// No requirement: the environment is empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __imported_wasi_snapshot_preview1_environ_get(_: i32, _: i32) -> i32 {
    0
}

static started: OnceLock<Instant> = OnceLock::new();

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __imported_wasi_snapshot_preview1_clock_time_get(
    clock: i32,
    _: i64,
    out: *mut u64,
) -> i32 {
    let nanoseconds = match clock {
        0 => (nsh_core::time::unix_ms() * 1e6) as u64,
        _ => started.get_or_init(Instant::now).elapsed().as_nanos() as u64,
    };

    unsafe { out.write(nanoseconds) };
    0
}

/// # Safety
/// No requirement: there is no file to close.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __imported_wasi_snapshot_preview1_fd_close(_: i32) -> i32 {
    bad_descriptor
}

/// # Safety
/// No requirement: there is no file to seek in.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __imported_wasi_snapshot_preview1_fd_seek(
    _: i32,
    _: i64,
    _: i32,
    _: *mut u64,
) -> i32 {
    bad_descriptor
}
