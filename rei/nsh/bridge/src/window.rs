use std::cell::RefCell;

use nsh_core::desktop::{
    Backdrop, ProgressState, ResizeEdge, SizeToContent, TitleBarOptions, TitleBarStyle,
    WindowAttributes, WindowCloseCause, WindowControl, WindowFrame, WindowFrameStyle, WindowKind,
    WindowLevel, WindowMode, WindowProgress, WindowState, Workspaces,
};
use nsh_core::element::desktop::{OpenChange, Window, WindowRef, window};
use nsh_core::geometry::{Percentage, Points, point as point_of, px, size as size_of};
use nsh_core::prelude::{
    AnyElement, Interactive, IntoElement, cleanup, pixel_ratio, untracked, use_context, when,
};

use crate::abi::{change, closure, failure, guard, prop, read_value, sink, status, string_view};
use crate::app::option_kind;
use crate::element::{
    bounds, build, el, el_box, empty, hear, hear_nothing, interactive, or_empty, point, read_text,
    size,
};
use crate::events::edge_insets;
use crate::reactive::{engine_thread, handle, slab};

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum window_kind {
    normal = 0,
    dialog = 1,
    panel = 2,
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum close_cause {
    close_press = 0,
    escape = 1,
    blur = 2,
    parent_close = 3,
    close = 4,
}

#[repr(C)]
pub struct open_change {
    pub open: bool,
    pub reason: close_cause,
}

fn cause_of(cause: WindowCloseCause) -> close_cause {
    match cause {
        WindowCloseCause::Escape => close_cause::escape,
        WindowCloseCause::Blur => close_cause::blur,
        WindowCloseCause::ParentClose => close_cause::parent_close,
        WindowCloseCause::Close => close_cause::close,
        _ => close_cause::close_press,
    }
}

pub type window_box = Option<Window>;

pub unsafe fn hand_region(out: *mut *mut el_box, made: AnyElement, levels: usize) {
    unsafe { out.write(Box::into_raw(Box::new(el_box::region(made, levels)))) };
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_new(failure: sink, out: *mut *mut window_box) -> i32 {
    guard(failure, || {
        unsafe { out.write(Box::into_raw(Box::new(Some(window())))) };
        Ok(())
    })
}

/// # Safety
/// `made` is null or a live window, and `id` views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_id(
    failure: sink,
    made: *mut window_box,
    id: string_view,
) -> i32 {
    let id = unsafe { id.read() };
    guard(failure, || {
        change(made, "no window", |built| Ok(built.id(id)))
    })
}

/// # Safety
/// `made` is null or a live window.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_set_kind(
    failure: sink,
    made: *mut window_box,
    kind: window_kind,
) -> i32 {
    let kind = match kind {
        window_kind::normal => WindowKind::Normal,
        window_kind::dialog => WindowKind::Dialog,
        window_kind::panel => WindowKind::Panel,
    };
    guard(failure, || {
        change(made, "no window", |built| Ok(built.kind(kind)))
    })
}

/// # Safety
/// `made` is null or a live window, and `title` reads a `*mut std::string`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_title(
    failure: sink,
    made: *mut window_box,
    title: prop,
) -> i32 {
    guard(failure, || {
        let value = title.reactive(read_text)?;
        change(made, "no window", |built| Ok(built.title(value)))
    })
}

/// # Safety
/// `made` is null or a live window, and `open` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_open(
    failure: sink,
    made: *mut window_box,
    open: prop,
) -> i32 {
    guard(failure, || {
        let value = open.reactive(read_value::<bool>)?;
        change(made, "no window", |built| Ok(built.open(value)))
    })
}

/// # Safety
/// `made` is null or a live window, and `id` views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_parent(
    failure: sink,
    made: *mut window_box,
    id: string_view,
) -> i32 {
    let id = unsafe { id.read() };
    guard(failure, || {
        change(made, "no window", |built| Ok(built.parent(id)))
    })
}

/// # Safety
/// `made` is null or a live window.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_modal(
    failure: sink,
    made: *mut window_box,
    modal: bool,
) -> i32 {
    guard(failure, || {
        change(made, "no window", |built| Ok(built.modal(modal)))
    })
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum toggle {
    unset = 0,
    off = 1,
    on = 2,
}

impl toggle {
    fn set(self) -> Option<bool> {
        match self {
            toggle::unset => None,
            toggle::off => Some(false),
            toggle::on => Some(true),
        }
    }
}

impl From<Option<bool>> for toggle {
    fn from(set: Option<bool>) -> Self {
        match set {
            None => toggle::unset,
            Some(false) => toggle::off,
            Some(true) => toggle::on,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum attribute_kind {
    unset = 0,
    cleared = 1,
    given = 2,
}

impl attribute_kind {
    fn set<T>(self, value: T) -> Option<Option<T>> {
        match self {
            attribute_kind::unset => None,
            attribute_kind::cleared => Some(None),
            attribute_kind::given => Some(Some(value)),
        }
    }
}

impl<T> From<&Option<Option<T>>> for attribute_kind {
    fn from(set: &Option<Option<T>>) -> Self {
        match set {
            None => attribute_kind::unset,
            Some(None) => attribute_kind::cleared,
            Some(Some(_)) => attribute_kind::given,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum title_bar_style {
    system = 0,
    hidden = 1,
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum window_frame {
    system = 0,
    none = 1,
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum size_to_content {
    off = 0,
    both = 1,
    width = 2,
    height = 3,
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum window_level {
    normal = 0,
    floating = 1,
    above_dock = 2,
    desktop_icon = 3,
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum workspaces {
    current = 0,
    all = 1,
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum window_backdrop {
    none = 0,
    window = 1,
    sidebar = 2,
    popover = 3,
    hud = 4,
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum progress_state {
    normal = 0,
    indeterminate = 1,
    paused = 2,
    error = 3,
}

#[repr(C)]
pub struct window_attributes {
    pub title_kind: option_kind,
    pub title: string_view,
    pub title_bar_kind: option_kind,
    pub title_bar_style: title_bar_style,
    pub title_bar_height_kind: option_kind,
    pub title_bar_height: f32,
    pub controls_offset_kind: option_kind,
    pub controls_offset: point,
    pub frame_kind: option_kind,
    pub frame: window_frame,
    pub min_size_kind: attribute_kind,
    pub min_size: size,
    pub max_size_kind: attribute_kind,
    pub max_size: size,
    pub aspect_ratio_kind: attribute_kind,
    pub aspect_ratio: f32,
    pub size_to_content_kind: option_kind,
    pub size_to_content: size_to_content,
    pub resizable: toggle,
    pub movable: toggle,
    pub minimizable: toggle,
    pub maximizable: toggle,
    pub closable: toggle,
    pub focusable: toggle,
    pub activate: toggle,
    pub close_on_press: toggle,
    pub close_on_escape: toggle,
    pub close_on_blur: toggle,
    pub level_kind: option_kind,
    pub level: window_level,
    pub taskbar: toggle,
    pub workspaces_kind: option_kind,
    pub workspaces: workspaces,
    pub transparent: toggle,
    pub backdrop_kind: option_kind,
    pub backdrop: window_backdrop,
    pub shadow: toggle,
    pub progress_kind: attribute_kind,
    pub progress_value_kind: option_kind,
    pub progress_value: f32,
    pub progress_state: progress_state,
}

impl window_attributes {
    unsafe fn read(&self) -> WindowAttributes {
        let mut title_bar = TitleBarOptions::default();
        title_bar.style = match self.title_bar_style {
            title_bar_style::system => TitleBarStyle::Default,
            title_bar_style::hidden => TitleBarStyle::Hidden,
        };
        title_bar.height = self
            .title_bar_height_kind
            .then(Points(self.title_bar_height));
        title_bar.controls_offset = self.controls_offset_kind.then(point_of(
            px(self.controls_offset.x),
            px(self.controls_offset.y),
        ));

        let mut progress = WindowProgress::default();
        progress.value = self
            .progress_value_kind
            .then(Percentage(self.progress_value));
        progress.state = match self.progress_state {
            progress_state::normal => ProgressState::Normal,
            progress_state::indeterminate => ProgressState::Indeterminate,
            progress_state::paused => ProgressState::Paused,
            progress_state::error => ProgressState::Error,
        };

        let mut read = WindowAttributes::default();
        read.title =
            matches!(self.title_kind, option_kind::given).then(|| unsafe { self.title.read() });
        read.title_bar = self.title_bar_kind.then(title_bar);
        read.frame = self.frame_kind.then(match self.frame {
            window_frame::system => WindowFrameStyle::Default,
            window_frame::none => WindowFrameStyle::None,
        });
        read.min_size = self
            .min_size_kind
            .set(size_of(px(self.min_size.width), px(self.min_size.height)));
        read.max_size = self
            .max_size_kind
            .set(size_of(px(self.max_size.width), px(self.max_size.height)));
        read.aspect_ratio = self.aspect_ratio_kind.set(self.aspect_ratio);
        read.size_to_content = self.size_to_content_kind.then(match self.size_to_content {
            size_to_content::off => SizeToContent::Off,
            size_to_content::both => SizeToContent::Both,
            size_to_content::width => SizeToContent::Width,
            size_to_content::height => SizeToContent::Height,
        });
        read.resizable = self.resizable.set();
        read.movable = self.movable.set();
        read.minimizable = self.minimizable.set();
        read.maximizable = self.maximizable.set();
        read.closable = self.closable.set();
        read.focusable = self.focusable.set();
        read.activate = self.activate.set();
        read.close_on_press = self.close_on_press.set();
        read.close_on_escape = self.close_on_escape.set();
        read.close_on_blur = self.close_on_blur.set();
        read.level = self.level_kind.then(match self.level {
            window_level::normal => WindowLevel::Normal,
            window_level::floating => WindowLevel::Floating,
            window_level::above_dock => WindowLevel::AboveDock,
            window_level::desktop_icon => WindowLevel::DesktopIcon,
        });
        read.taskbar = self.taskbar.set();
        read.workspaces = self.workspaces_kind.then(match self.workspaces {
            workspaces::current => Workspaces::Current,
            workspaces::all => Workspaces::All,
        });
        read.transparent = self.transparent.set();
        read.backdrop = self.backdrop_kind.then(match self.backdrop {
            window_backdrop::none => Backdrop::None,
            window_backdrop::window => Backdrop::Window,
            window_backdrop::sidebar => Backdrop::Sidebar,
            window_backdrop::popover => Backdrop::Popover,
            window_backdrop::hud => Backdrop::Hud,
        });
        read.shadow = self.shadow.set();
        read.progress = self.progress_kind.set(progress);
        read
    }
}

impl window_attributes {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn viewing(set: &WindowAttributes) -> Self {
        let title_bar = set.title_bar.unwrap_or_default();
        let offset = title_bar.controls_offset.unwrap_or_default();
        let min_size = set.min_size.flatten().unwrap_or_default();
        let max_size = set.max_size.flatten().unwrap_or_default();
        let progress = set.progress.flatten().unwrap_or_default();

        Self {
            title_kind: option_kind::of(&set.title),
            title: string_view::from(set.title.as_deref().unwrap_or_default()),
            title_bar_kind: option_kind::of(&set.title_bar),
            title_bar_style: match title_bar.style {
                TitleBarStyle::Default => title_bar_style::system,
                TitleBarStyle::Hidden => title_bar_style::hidden,
            },
            title_bar_height_kind: option_kind::of(&title_bar.height),
            title_bar_height: title_bar.height.unwrap_or_default().0,
            controls_offset_kind: option_kind::of(&title_bar.controls_offset),
            controls_offset: point {
                x: offset.x.0,
                y: offset.y.0,
            },
            frame_kind: option_kind::of(&set.frame),
            frame: match set.frame.unwrap_or_default() {
                WindowFrameStyle::Default => window_frame::system,
                WindowFrameStyle::None => window_frame::none,
            },
            min_size_kind: (&set.min_size).into(),
            min_size: size {
                width: min_size.width.0,
                height: min_size.height.0,
            },
            max_size_kind: (&set.max_size).into(),
            max_size: size {
                width: max_size.width.0,
                height: max_size.height.0,
            },
            aspect_ratio_kind: (&set.aspect_ratio).into(),
            aspect_ratio: set.aspect_ratio.flatten().unwrap_or_default(),
            size_to_content_kind: option_kind::of(&set.size_to_content),
            size_to_content: match set.size_to_content.unwrap_or_default() {
                SizeToContent::Off => size_to_content::off,
                SizeToContent::Both => size_to_content::both,
                SizeToContent::Width => size_to_content::width,
                SizeToContent::Height => size_to_content::height,
            },
            resizable: set.resizable.into(),
            movable: set.movable.into(),
            minimizable: set.minimizable.into(),
            maximizable: set.maximizable.into(),
            closable: set.closable.into(),
            focusable: set.focusable.into(),
            activate: set.activate.into(),
            close_on_press: set.close_on_press.into(),
            close_on_escape: set.close_on_escape.into(),
            close_on_blur: set.close_on_blur.into(),
            level_kind: option_kind::of(&set.level),
            level: match set.level.unwrap_or_default() {
                WindowLevel::Normal => window_level::normal,
                WindowLevel::Floating => window_level::floating,
                WindowLevel::AboveDock => window_level::above_dock,
                WindowLevel::DesktopIcon => window_level::desktop_icon,
            },
            taskbar: set.taskbar.into(),
            workspaces_kind: option_kind::of(&set.workspaces),
            workspaces: match set.workspaces.unwrap_or_default() {
                Workspaces::Current => workspaces::current,
                Workspaces::All => workspaces::all,
            },
            transparent: set.transparent.into(),
            backdrop_kind: option_kind::of(&set.backdrop),
            backdrop: match set.backdrop.unwrap_or_default() {
                Backdrop::None => window_backdrop::none,
                Backdrop::Window => window_backdrop::window,
                Backdrop::Sidebar => window_backdrop::sidebar,
                Backdrop::Popover => window_backdrop::popover,
                Backdrop::Hud => window_backdrop::hud,
            },
            shadow: set.shadow.into(),
            progress_kind: (&set.progress).into(),
            progress_value_kind: option_kind::of(&progress.value),
            progress_value: progress.value.unwrap_or_default().0,
            progress_state: match progress.state {
                ProgressState::Normal => progress_state::normal,
                ProgressState::Indeterminate => progress_state::indeterminate,
                ProgressState::Paused => progress_state::paused,
                ProgressState::Error => progress_state::error,
            },
        }
    }
}

/// # Safety
/// `out` is the pointer a read of window attributes was called with, and `given` points to
/// attributes whose title views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_attributes_put(
    out: *mut WindowAttributes,
    given: *const window_attributes,
) {
    unsafe { *out = (*given).read() };
}

/// # Safety
/// `made` is null or a live window, and `attributes` reads a pointer it hands to
/// `rei_nsh_window_attributes_put`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_set_attributes(
    failure: sink,
    made: *mut window_box,
    attributes: prop,
) -> i32 {
    guard(failure, || {
        let value = attributes.reactive(read_value::<WindowAttributes>)?;
        change(made, "no window", |built| Ok(built.attributes(value)))
    })
}

/// # Safety
/// `made` is null or a live window.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_default_size(
    failure: sink,
    made: *mut window_box,
    given: size,
) -> i32 {
    guard(failure, || {
        change(made, "no window", |built| {
            Ok(built.default_size(size_of(px(given.width), px(given.height))))
        })
    })
}

/// # Safety
/// `made` is null or a live window, and `listener` is a closure whose argument is a
/// `*mut open_change`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_on_open_change(
    failure: sink,
    made: *mut window_box,
    listener: closure,
) -> i32 {
    guard(failure, || {
        change(made, "no window", |built| {
            Ok(built.on_open_change(move |changed: &OpenChange| {
                hear(
                    &listener,
                    open_change {
                        open: changed.open,
                        reason: cause_of(changed.reason),
                    },
                );
            }))
        })
    })
}

/// # Safety
/// `made` is null or a live window, and `listener` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_on_close_press(
    failure: sink,
    made: *mut window_box,
    listener: closure,
) -> i32 {
    guard(failure, || {
        change(made, "no window", |built| {
            Ok(built.on_close_press(move |_| hear_nothing(&listener)))
        })
    })
}

/// # Safety
/// `made` is null or a live window, and `builder` is a closure whose argument is a writable
/// `*mut el_box` it hands an element to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_content(
    failure: sink,
    made: *mut window_box,
    builder: closure,
) -> i32 {
    guard(failure, || {
        change(made, "no window", |built| {
            Ok(built.content(move || or_empty(build(&builder))))
        })
    })
}

/// # Safety
/// `out` is writable, and `made` is null or a window whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_element(
    failure: sink,
    out: *mut *mut el_box,
    made: *mut window_box,
) -> i32 {
    let made = (!made.is_null()).then(|| unsafe { Box::from_raw(made) });

    guard(failure, || {
        let built = made
            .and_then(|made| *made)
            .ok_or((status::failed, "no window".to_owned()))?;
        unsafe { hand_region(out, built.into_element(), 1) };
        Ok(())
    })
}

/// # Safety
/// `made` is null or a window whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_free(made: *mut window_box) {
    if !made.is_null() {
        drop(unsafe { Box::from_raw(made) });
    }
}

/// # Safety
/// `out` is writable, and `windows` views `count` element pointers whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_windows(
    failure: sink,
    out: *mut *mut el_box,
    windows: *const *mut el_box,
    count: usize,
) -> i32 {
    let given: Vec<Box<el_box>> = (0..count)
        .filter_map(|at| {
            let made = unsafe { windows.add(at).read() };
            (!made.is_null()).then(|| unsafe { Box::from_raw(made) })
        })
        .collect();

    guard(failure, || {
        let mut made = Vec::with_capacity(given.len());
        for each in given {
            made.push(each.give_away()?);
        }

        let taken = RefCell::new(Some(made));
        let shown = when(true, move || taken.borrow_mut().take().unwrap_or_default());
        unsafe { hand_region(out, shown.into_element(), 1) };
        Ok(())
    })
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum window_mode {
    normal = 0,
    maximized = 1,
    full_screen = 2,
}

#[repr(C)]
pub struct window_state {
    pub mode: window_mode,
    pub minimized: bool,
    pub visible: bool,
    pub focused: bool,
    pub bounds: bounds,
    pub content_bounds: bounds,
    pub scale_factor: f32,
}

impl From<&WindowState> for window_state {
    fn from(seen: &WindowState) -> Self {
        Self {
            mode: match seen.mode {
                WindowMode::Normal => window_mode::normal,
                WindowMode::Maximized => window_mode::maximized,
                WindowMode::FullScreen => window_mode::full_screen,
            },
            minimized: seen.minimized,
            visible: seen.visible,
            focused: seen.focused,
            bounds: bounds::from(&seen.bounds),
            content_bounds: bounds::from(&seen.content_bounds),
            scale_factor: seen.scale_factor,
        }
    }
}

#[repr(C)]
pub struct window_state_option {
    pub kind: option_kind,
    pub state: window_state,
}

thread_local! {
    static window_refs: RefCell<slab<WindowRef>> = const { RefCell::new(slab::new()) };
}

fn window_of(kept: handle) -> Result<WindowRef, failure> {
    engine_thread()?;
    window_refs
        .with(|table| table.borrow().get(kept).cloned())
        .ok_or((status::disposed, String::new()))
}

fn request(kept: handle, send: impl FnOnce(&WindowRef)) -> Result<(), failure> {
    send(&window_of(kept)?);
    Ok(())
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_current_window(failure: sink, out: *mut handle) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let found = use_context::<WindowRef>().ok_or_else(|| {
            (
                status::failed,
                "current_window is asked outside a declared window".to_owned(),
            )
        })?;

        let kept = window_refs.with(|table| table.borrow_mut().insert(found));
        cleanup(move || {
            let _ = window_refs.try_with(|table| table.borrow_mut().take(kept));
        });
        unsafe { out.write(kept) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable; any handle may be given: it is looked up in this thread's windows before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_ref_state(
    failure: sink,
    window: handle,
    out: *mut window_state_option,
) -> i32 {
    guard(failure, || {
        let seen = window_of(window)?.state();
        match seen {
            Some(state) => unsafe {
                out.write(window_state_option {
                    kind: option_kind::given,
                    state: window_state::from(&state),
                })
            },
            None => unsafe { (&raw mut (*out).kind).write(option_kind::absent) },
        }
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's windows before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_ref_resize(
    failure: sink,
    window: handle,
    given: size,
) -> i32 {
    guard(failure, || {
        request(window, |found| {
            let (around_width, around_height) =
                untracked(|| found.state()).map_or((0.0, 0.0), |seen| {
                    let (frame, content) = (seen.bounds.size, seen.content_bounds.size);
                    (
                        frame.width.0 - content.width.0,
                        frame.height.0 - content.height.0,
                    )
                });
            found.set_bounds(WindowFrame {
                width: Some(Points(given.width + around_width)),
                height: Some(Points(given.height + around_height)),
                ..WindowFrame::default()
            })
        })
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's windows before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_ref_minimize(failure: sink, window: handle) -> i32 {
    guard(failure, || request(window, WindowRef::minimize))
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's windows before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_ref_restore(failure: sink, window: handle) -> i32 {
    guard(failure, || request(window, WindowRef::restore))
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's windows before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_ref_set_mode(
    failure: sink,
    window: handle,
    mode: window_mode,
) -> i32 {
    let mode = match mode {
        window_mode::normal => WindowMode::Normal,
        window_mode::maximized => WindowMode::Maximized,
        window_mode::full_screen => WindowMode::FullScreen,
    };

    guard(failure, || request(window, |found| found.set_mode(mode)))
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's windows before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_ref_show(failure: sink, window: handle) -> i32 {
    guard(failure, || request(window, WindowRef::show))
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's windows before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_ref_hide(failure: sink, window: handle) -> i32 {
    guard(failure, || request(window, WindowRef::hide))
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's windows before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_ref_focus(failure: sink, window: handle) -> i32 {
    guard(failure, || request(window, WindowRef::focus))
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's windows before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_ref_close(failure: sink, window: handle) -> i32 {
    guard(failure, || request(window, WindowRef::close))
}

/// # Safety
/// `given` points to attributes whose title views `size` readable bytes; any handle may be given:
/// it is looked up in this thread's windows before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_ref_set(
    failure: sink,
    window: handle,
    given: *const window_attributes,
) -> i32 {
    let attributes = unsafe { (*given).read() };

    guard(failure, || request(window, |found| found.set(attributes)))
}

/// # Safety
/// `out` is writable; any handle may be given: it is looked up in this thread's windows before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_ref_title_bar(
    failure: sink,
    window: handle,
    out: *mut edge_insets,
) -> i32 {
    guard(failure, || {
        let area = window_of(window)?.title_bar();
        unsafe {
            out.write(edge_insets {
                top: area.top.0,
                right: area.right.0,
                bottom: area.bottom.0,
                left: area.left.0,
            })
        };
        Ok(())
    })
}

/// # Safety
/// `element` is null or a live element, and `drags` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_drag(
    failure: sink,
    element: *mut el_box,
    drags: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = drags.reactive(read_value::<bool>)?;
        element
            .ok_or(empty)?
            .change(|built| interactive!(built, "window_drag", |made| made.window_drag(value)))
    })
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum window_control {
    minimize = 0,
    maximize = 1,
    close = 2,
}

/// # Safety
/// `element` is null or a live element.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_control_of(
    failure: sink,
    element: *mut el_box,
    control: window_control,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let control = match control {
        window_control::minimize => WindowControl::Minimize,
        window_control::maximize => WindowControl::Maximize,
        window_control::close => WindowControl::Close,
    };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            interactive!(built, "window_control", |made| made.window_control(control))
        })
    })
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum resize_edge {
    top = 0,
    bottom = 1,
    left = 2,
    right = 3,
    top_left = 4,
    top_right = 5,
    bottom_left = 6,
    bottom_right = 7,
}

/// # Safety
/// `element` is null or a live element.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_resize(
    failure: sink,
    element: *mut el_box,
    edge: resize_edge,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let edge = match edge {
        resize_edge::top => ResizeEdge::Top,
        resize_edge::bottom => ResizeEdge::Bottom,
        resize_edge::left => ResizeEdge::Left,
        resize_edge::right => ResizeEdge::Right,
        resize_edge::top_left => ResizeEdge::TopLeft,
        resize_edge::top_right => ResizeEdge::TopRight,
        resize_edge::bottom_left => ResizeEdge::BottomLeft,
        resize_edge::bottom_right => ResizeEdge::BottomRight,
    };

    guard(failure, || {
        element
            .ok_or(empty)?
            .change(|built| interactive!(built, "window_resize", |made| made.window_resize(edge)))
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_pixel_ratio(failure: sink, out: *mut f32) -> i32 {
    guard(failure, || {
        engine_thread()?;
        unsafe { out.write(pixel_ratio()) };
        Ok(())
    })
}
