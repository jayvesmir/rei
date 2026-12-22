#![allow(non_camel_case_types, non_upper_case_globals)]

mod convert;
mod session;
#[path = "../surfaceless.rs"]
mod surfaceless;
#[path = "../targets.rs"]
mod targets;

use std::{cell::Cell, fmt::Display, io, rc::Rc, time::Duration};

use nsh_core::element::Root;
use nsh_platform_tui::{AppOptions, AppView, CursorStyle, RunEvent, run_app};
use ratatui_core::{
    backend::{Backend, TestBackend},
    buffer::Buffer,
    terminal::Terminal,
};
use ratatui_crossterm::CrosstermBackend;

pub use surfaceless::{surface, surface_name, take_surface};
pub use targets::{layer, target, target_kind};

pub enum refusal {
    #[allow(dead_code)]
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

pub const player_has_rate: bool = true;

pub fn missing_sound_library() -> Option<&'static str> {
    None
}

fn platform(failed: impl Display) -> refusal {
    refusal::platform(failed.to_string())
}

fn drive<B: Backend>(
    terminal: &mut Terminal<B>,
    view: &mut AppView,
    root: Root,
    poll: impl FnMut(Duration) -> Result<RunEvent, B::Error>,
) -> Result<(), refusal>
where
    B::Error: Display,
{
    terminal
        .draw(|frame| view.render(frame, frame.area()))
        .map_err(platform)?;
    view.load(root).map_err(platform)?;
    run_app(terminal, view, poll).map_err(platform)
}

pub fn run(root: Root, _: launch) -> Result<(), refusal> {
    let open = session::session::enter().map_err(platform)?;

    let mut options = AppOptions::default();
    options.capabilities = open.capabilities();
    let mut view = AppView::new(options);
    let wanted = Rc::new(Cell::new(CursorStyle::default()));
    let changed = wanted.clone();
    view.on_cursor_style_changed(move |style| changed.set(style));

    let backend = CrosstermBackend::new(io::BufWriter::new(session::screen_writer));
    let mut terminal = Terminal::new(backend).map_err(platform)?;
    let mut shown = CursorStyle::default();
    drive(&mut terminal, &mut view, root, |wait| {
        if wanted.get() != shown {
            shown = wanted.get();
            session::set_cursor(shown)?;
        }

        open.poll(wait)
    })
}

fn frame_text(frame: &Buffer) -> String {
    let width = usize::from(frame.area.width.max(1));
    frame
        .content()
        .chunks(width)
        .map(|row| {
            let line = row.iter().map(|cell| cell.symbol()).collect::<String>();
            line.trim_end().to_owned()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn run_in_memory(root: Root, columns: u16, rows: u16) -> Result<String, refusal> {
    let mut view = AppView::new(AppOptions::default());
    let mut terminal = Terminal::new(TestBackend::new(columns, rows)).map_err(platform)?;

    drive(&mut terminal, &mut view, root, |_| Ok(RunEvent::Idle))?;
    Ok(frame_text(terminal.backend().buffer()))
}

pub fn restore() {
    session::restore();
}
