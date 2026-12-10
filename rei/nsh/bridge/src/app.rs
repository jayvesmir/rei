#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    ptr::null_mut,
    sync::Arc,
};

use nsh_core::element::{Root, desktop::quit};
use nsh_core::prelude::spawn;
use nsh_testing::windowed_root_with;
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};

#[cfg(not(target_arch = "wasm32"))]
use crate::abi::install_hook;
use crate::abi::{closure, depth, failure, guard, sink, status, string_view};
use crate::element::{closure_props, cpp_root, root_closure, size};
#[cfg(not(target_arch = "wasm32"))]
use crate::journal::run_journal;
use crate::reactive::engine_thread;

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum log_kind {
    temporary = 0,
    file = 1,
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum option_kind {
    absent = 0,
    given = 1,
}

#[repr(C)]
pub struct text_option {
    pub kind: option_kind,
    pub text: string_view,
}

impl text_option {
    pub unsafe fn read(&self) -> Option<String> {
        match self.kind {
            option_kind::absent => None,
            option_kind::given => Some(unsafe { self.text.read() }),
        }
    }
}

#[repr(C)]
pub struct size_option {
    pub kind: option_kind,
    pub size: size,
}

#[repr(C)]
pub struct app_options {
    pub log_kind: log_kind,
    pub log_file: string_view,
    pub title: text_option,
    pub app_id: text_option,
    pub size: size_option,
}

pub struct posted(pub closure);

unsafe impl Send for posted {}

pub type queue = UnboundedSender<posted>;

fn refused(refusal: rei_nsh_backend::refusal) -> failure {
    match refusal {
        rei_nsh_backend::refusal::no_backend(text) => (status::no_backend, text),
        rei_nsh_backend::refusal::not_main_thread(text) => (status::not_main_thread, text),
        rei_nsh_backend::refusal::platform(text) => (status::platform, text),
    }
}

unsafe fn launch_of(options: &app_options) -> rei_nsh_backend::launch {
    let given = &options.size;
    rei_nsh_backend::launch {
        title: unsafe { options.title.read() },
        app_id: unsafe { options.app_id.read() },
        size: match given.kind {
            option_kind::absent => None,
            option_kind::given => Some((
                given.size.width.round() as i32,
                given.size.height.round() as i32,
            )),
        },
    }
}

fn app_root(root: &Arc<root_closure>) -> Root {
    let root = root.clone();
    windowed_root_with::<cpp_root>(move || closure_props(Some(root.clone())))
}

#[cfg(unix)]
fn native_path(bytes: &[u8]) -> PathBuf {
    use std::os::unix::ffi::OsStrExt;
    PathBuf::from(std::ffi::OsStr::from_bytes(bytes))
}

#[cfg(not(any(unix, target_arch = "wasm32")))]
fn native_path(bytes: &[u8]) -> PathBuf {
    PathBuf::from(String::from_utf8_lossy(bytes).into_owned())
}

#[cfg(not(target_arch = "wasm32"))]
unsafe fn log_path(options: &app_options) -> PathBuf {
    match options.log_kind {
        log_kind::temporary => {
            std::env::temp_dir().join(format!("rei-nsh-{}.log", std::process::id()))
        }
        log_kind::file => native_path(unsafe { options.log_file.bytes() }),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn running<T>(
    made: Root,
    log: PathBuf,
    run: impl FnOnce(Root) -> Result<T, rei_nsh_backend::refusal>,
) -> Result<T, failure> {
    outside_callbacks()?;
    install_hook();
    let _journal = run_journal::begin(log)?;
    run(made).map_err(refused)
}

/// # Safety
/// `root` is a closure whose argument is a writable `*mut el_box` and which may be sent to and
/// shared with the engine's thread, and a `file` log and each `given` text of `options` view their
/// `size` readable bytes.
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_run_app(
    failure: sink,
    root: closure,
    options: app_options,
) -> i32 {
    let made = app_root(&Arc::new(root_closure(root)));
    let log = unsafe { log_path(&options) };
    let window = unsafe { launch_of(&options) };

    guard(failure, || {
        running(made, log, |given| rei_nsh_backend::run(given, window))
    })
}

/// # Safety
/// As `rei_nsh_run_app`, and `shown` is a sink for the last frame's text.
#[cfg(not(target_arch = "wasm32"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_run_in_memory(
    failure: sink,
    root: closure,
    options: app_options,
    columns: u16,
    rows: u16,
    shown: sink,
) -> i32 {
    let made = app_root(&Arc::new(root_closure(root)));
    let log = unsafe { log_path(&options) };

    guard(failure, || {
        let frame = running(made, log, |given| {
            rei_nsh_backend::run_in_memory(given, columns, rows)
        })?;
        unsafe { (shown.append)(shown.data, string_view::from(frame.as_str())) };
        Ok(())
    })
}

fn outside_callbacks() -> Result<(), failure> {
    if depth.get() > 0 {
        return Err((status::on_engine_thread, String::new()));
    }

    Ok(())
}

/// # Safety
/// As `rei_nsh_run_app` off the web.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_run_app(
    failure: sink,
    root: closure,
    options: app_options,
) -> i32 {
    let made = app_root(&Arc::new(root_closure(root)));
    let window = unsafe { launch_of(&options) };

    guard(failure, || {
        outside_callbacks()?;
        rei_nsh_backend::run(made, window).map_err(refused)
    })
}

/// # Safety
/// As `rei_nsh_run_in_memory` off the web.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_run_in_memory(
    failure: sink,
    root: closure,
    _: app_options,
    columns: u16,
    rows: u16,
    _: sink,
) -> i32 {
    let made = app_root(&Arc::new(root_closure(root)));

    guard(failure, || {
        outside_callbacks()?;
        rei_nsh_backend::run_in_memory(made, columns, rows)
            .map(drop)
            .map_err(refused)
    })
}

/// # Safety
/// `root` is a closure whose argument is a writable `*mut el_box`, and each `given` text of
/// `options` views its `size` readable bytes.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_serve(failure: sink, root: closure, options: app_options) -> i32 {
    let root = Arc::new(root_closure(root));
    let window = unsafe { launch_of(&options) };

    guard(failure, || {
        outside_callbacks()?;
        rei_nsh_backend::serve(move || app_root(&root), window);
        Ok(())
    })
}

/// # Safety
/// No requirement: off the engine thread it fails.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_quit(failure: sink) -> i32 {
    guard(failure, || {
        engine_thread()?;
        quit();
        Ok(())
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_dispatcher(failure: sink, out: *mut *mut queue) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let (sender, mut receiver) = unbounded_channel::<posted>();
        spawn(async move {
            while let Some(next) = receiver.recv().await {
                if let Err(text) = unsafe { next.0.attempt(null_mut()) } {
                    log::error!(target: "rei_nsh", "a posted callable failed: {text}");
                }
            }
        });

        unsafe { out.write(Box::into_raw(Box::new(sender))) };
        Ok(())
    })
}

/// # Safety
/// `queue` is null or a live dispatcher queue, and `run` is a closure that takes no argument and
/// may be sent to the engine's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_post(failure: sink, queue: *mut queue, run: closure) -> i32 {
    let queue = unsafe { queue.as_ref() };
    let run = posted(run);

    guard(failure, || {
        let queue = queue.ok_or((status::failed, "no dispatcher".to_owned()))?;
        queue.send(run).map_err(|_| (status::closed, String::new()))
    })
}

/// # Safety
/// `queue` is null or a queue whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_queue_free(queue: *mut queue) {
    if !queue.is_null() {
        let queue = unsafe { Box::from_raw(queue) };
        let _ = catch_unwind(AssertUnwindSafe(move || drop(queue)));
    }
}

/// # Safety
/// `text` views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_log_failure(text: string_view) {
    let text = unsafe { text.read() };
    log::error!(target: "rei_nsh", "{text}");
}
