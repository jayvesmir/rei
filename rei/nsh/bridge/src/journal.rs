use std::{
    any::type_name,
    cell::{Cell, RefCell},
    fs::{File, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
};

use log::{Level, LevelFilter, Log, Metadata, Record};

use crate::abi::{failure, status, string_view};
use crate::app::{app_handler, app_options, log_kind};
use crate::element::cpp_root;

const unknown_prefix: &str = "unknown classes: ";

const app_code_failed: [&str; 2] = [" failed: ", " failed in its cleanup: "];

fn app_code_failure<'a>(target: &str, line: &'a str) -> Option<&'a str> {
    if target != "js" {
        return None;
    }

    app_code_failed
        .iter()
        .filter_map(|marker| line.find(marker).map(|at| (at, at + marker.len())))
        .min()
        .map(|(_, from)| &line[from..])
}

pub type class_record = Arc<Mutex<Vec<String>>>;

thread_local! {
    pub static unknown_classes: RefCell<Option<class_record>> = const { RefCell::new(None) };
    static telling: Cell<bool> = const { Cell::new(false) };
}

#[repr(C)]
struct message {
    level: i32,
    text: string_view,
}

struct journal {
    m_path: PathBuf,
    m_file: Option<File>,
    m_lines: usize,
    m_takes_all: bool,
    m_handler: Option<Arc<app_handler>>,
}

impl journal {
    fn _write(&mut self, line: &str) {
        if self.m_file.is_none() {
            self.m_file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.m_path)
                .ok();
        }

        if let Some(file) = self.m_file.as_mut()
            && writeln!(file, "{line}").is_ok()
        {
            self.m_lines += 1;
        }
    }
}

static running: Mutex<Option<journal>> = Mutex::new(None);
static handler_left: Condvar = Condvar::new();

fn current() -> MutexGuard<'static, Option<journal>> {
    running.lock().unwrap_or_else(PoisonError::into_inner)
}

fn handler_refused(level: Level, text: &str) -> bool {
    let Some(handler) = current().as_ref().and_then(|open| open.m_handler.clone()) else {
        return false;
    };
    if telling.replace(true) {
        return true;
    }

    let mut given = message {
        level: level as i32,
        text: string_view::from(text),
    };
    let told = unsafe { handler.0.attempt((&raw mut given).cast()) };
    if let Err(failed) = &told {
        log::error!(target: "rei_nsh", "the message handler failed: {failed}");
    }
    telling.set(false);
    told.is_err()
}

struct bridge_log;

impl Log for bridge_log {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.level() <= Level::Warn
    }

    fn log(&self, record: &Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }

        let text = record.args().to_string();
        if let Some(failed) = app_code_failure(record.target(), &text) {
            crate::app::heard(failed);
        }
        if record.target().starts_with("nsh_core") && text.starts_with(unknown_prefix) {
            let _ = unknown_classes.try_with(|current| {
                if let Some(seen) = current.borrow().as_ref() {
                    seen.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(text.clone());
                }
            });
        }

        let said = match record.target() {
            "js" => text
                .strip_prefix(type_name::<cpp_root>())
                .map_or(text.clone(), |rest| format!("a callback{rest}")),
            target => format!("{target}: {text}"),
        };
        let refused = handler_refused(record.level(), &said);

        if let Some(open) = current().as_mut()
            && (open.m_takes_all || refused)
        {
            let mark = if record.target() == "js" { ":" } else { "" };
            open._write(&format!("{}{mark} {said}", record.level()));
        }
        handler_left.notify_all();
    }

    fn flush(&self) {}
}

static logger: bridge_log = bridge_log;

pub fn install() {
    if log::set_logger(&logger).is_ok() {
        log::set_max_level(LevelFilter::Warn);
    }
}

pub struct run_journal;

impl run_journal {
    pub fn begin(path: PathBuf, options: &mut app_options) -> Result<Self, failure> {
        install();

        let mut open = current();
        if open.is_some() {
            return Err((
                status::platform,
                "an app is already running in this process".to_owned(),
            ));
        }

        let handler = unsafe { options.on_message.take() };
        *open = Some(journal {
            m_path: path,
            m_file: None,
            m_lines: 0,
            m_takes_all: handler.is_none() || matches!(options.log_kind, log_kind::file),
            m_handler: handler,
        });
        Ok(Self)
    }
}

impl Drop for run_journal {
    fn drop(&mut self) {
        let mut open = current();
        let ended = open.take();
        let handler = ended.as_ref().and_then(|ended| ended.m_handler.as_ref());
        while handler.is_some_and(|held| Arc::strong_count(held) > 1) {
            open = handler_left
                .wait(open)
                .unwrap_or_else(PoisonError::into_inner);
        }
        drop(open);

        if let Some(ended) = ended
            && ended.m_lines > 0
        {
            eprintln!(
                "rei::nsh: {} lines logged to {}",
                ended.m_lines,
                ended.m_path.display()
            );
        }
    }
}
