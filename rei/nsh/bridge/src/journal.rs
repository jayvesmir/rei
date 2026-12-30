use std::{
    any::type_name,
    cell::RefCell,
    fs::{File, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::{Arc, Mutex, PoisonError},
};

use log::{Level, LevelFilter, Log, Metadata, Record};

use crate::abi::{failure, status};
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
}

struct journal {
    m_path: PathBuf,
    m_file: Option<File>,
    m_lines: usize,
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

        if let Some(open) = running
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_mut()
        {
            let line = match record.target() {
                "js" => {
                    let said = text
                        .strip_prefix(type_name::<cpp_root>())
                        .map_or(text.clone(), |rest| format!("a callback{rest}"));
                    format!("{}: {said}", record.level())
                }
                target => format!("{} {target}: {text}", record.level()),
            };
            open._write(&line);
        }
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
    pub fn begin(path: PathBuf) -> Result<Self, failure> {
        install();

        let mut open = running.lock().unwrap_or_else(PoisonError::into_inner);
        if open.is_some() {
            return Err((
                status::platform,
                "an app is already running in this process".to_owned(),
            ));
        }

        *open = Some(journal {
            m_path: path,
            m_file: None,
            m_lines: 0,
        });
        Ok(Self)
    }
}

impl Drop for run_journal {
    fn drop(&mut self) {
        let ended = running
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();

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
