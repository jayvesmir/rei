#![allow(non_camel_case_types, non_upper_case_globals)]

mod gtk_surface;
mod surfaces;
mod targets;
mod wayland;
mod x11;

use nsh_core::element::Root;
use nsh_platform_linux::gtk4::gdk;
use nsh_platform_linux::{AppOptions, AppSource, gtk4, run_app, set_components};

use gtk_surface::native;

pub use surfaces::{surface, surface_name, take_surface};
pub use targets::{layer, target, target_kind};

pub enum refusal {
    no_backend(String),
    not_main_thread(String),
    platform(String),
}

pub struct launch {
    pub title: Option<String>,
    pub app_id: Option<String>,
    pub size: Option<(i32, i32)>,
}

pub const player_has_rate: bool = false;

pub fn missing_sound_library() -> Option<&'static str> {
    None
}

const transparent_rule: &str = "window.nsh-transparent, window.nsh-transparent .nsh-light, \
     window.nsh-transparent .nsh-dark { background: none; }";

fn clear_transparent_windows() {
    let Some(display) = gdk::Display::default() else {
        return;
    };

    let provider = gtk4::CssProvider::new();
    provider.load_from_string(transparent_rule);
    // nsh 0.8.1 adds its theme's background after its transparent rule, at the same priority.
    gtk4::style_context_add_provider_for_display(
        &display,
        &provider,
        gtk4::STYLE_PROVIDER_PRIORITY_APPLICATION + 1,
    );
}

pub fn run(root: Root, given: launch) -> Result<(), refusal> {
    if unsafe { libc::gettid() != libc::getpid() } {
        return Err(refusal::not_main_thread(
            "GTK runs on the process's main thread".to_owned(),
        ));
    }

    let mut options = AppOptions::default();
    if let Some(id) = given.app_id {
        if !gtk4::gio::Application::id_is_valid(&id) {
            return Err(refusal::platform(format!(
                "`{id}` is not an application id GTK takes"
            )));
        }

        options.app_id = id;
    }
    if let Some(title) = given.title {
        options.title = title;
    }
    if let Some(size) = given.size {
        options.size = size;
    }

    gtk4::init().map_err(|_| refusal::platform("GTK cannot open a display".to_owned()))?;
    clear_transparent_windows();
    set_components(gtk_surface::register);
    let ended = run_app(AppSource::Rust(root), options);
    if ended != gtk4::glib::ExitCode::SUCCESS {
        return Err(refusal::platform(format!(
            "GTK's run ended with exit status {}",
            ended.get()
        )));
    }

    Ok(())
}

pub fn run_in_memory(_: Root, _: u16, _: u16) -> Result<String, refusal> {
    Err(refusal::no_backend(
        "an in-memory run needs the terminal backend, --@rei//rei/nsh:backend=tui".to_owned(),
    ))
}

pub fn restore() {}
