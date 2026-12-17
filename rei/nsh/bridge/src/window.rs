use std::cell::RefCell;

use nsh_core::desktop::{
    WindowAttributes, WindowCloseCause, WindowFrame, WindowKind, WindowMode, WindowState,
};
use nsh_core::element::desktop::{OpenChange, Window, WindowRef, window};
use nsh_core::geometry::{Points, px, size as size_of};
use nsh_core::prelude::{AnyElement, IntoElement, cleanup, pixel_ratio, use_context, when};

use crate::abi::{change, closure, failure, guard, prop, read_value, sink, status, string_view};
use crate::app::option_kind;
use crate::element::{bounds, build, el_box, hear, hear_nothing, or_empty, read_text, size};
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

pub unsafe fn hand_region(out: *mut *mut el_box, made: AnyElement) {
    unsafe { out.write(Box::into_raw(Box::new(el_box::region(made)))) };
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

/// # Safety
/// `made` is null or a live window.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_close_on_press(
    failure: sink,
    made: *mut window_box,
    close: bool,
) -> i32 {
    guard(failure, || {
        let mut attributes = WindowAttributes::default();
        attributes.close_on_press = Some(close);
        change(made, "no window", |built| Ok(built.attributes(attributes)))
    })
}

/// # Safety
/// `made` is null or a live window.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_transparent(
    failure: sink,
    made: *mut window_box,
    transparent: bool,
) -> i32 {
    guard(failure, || {
        let mut attributes = WindowAttributes::default();
        attributes.transparent = Some(transparent);
        change(made, "no window", |built| Ok(built.attributes(attributes)))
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
        unsafe { hand_region(out, built.into_element()) };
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
        unsafe { hand_region(out, shown.into_element()) };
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
            found.set_bounds(WindowFrame {
                width: Some(Points(given.width)),
                height: Some(Points(given.height)),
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
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_pixel_ratio(failure: sink, out: *mut f32) -> i32 {
    guard(failure, || {
        engine_thread()?;
        unsafe { out.write(pixel_ratio()) };
        Ok(())
    })
}
