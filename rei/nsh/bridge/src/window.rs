use std::cell::RefCell;

use nsh_core::desktop::{WindowCloseCause, WindowKind};
use nsh_core::element::desktop::{OpenChange, Window, window};
use nsh_core::geometry::{px, size as size_of};
use nsh_core::prelude::{AnyElement, IntoElement, when};

use crate::abi::{closure, failure, guard, prop, read_value, sink, status, string_view};
use crate::element::{build, el_box, hear, hear_nothing, or_empty, read_text, size};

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

fn change(made: *mut window_box, apply: impl FnOnce(Window) -> Window) -> Result<(), failure> {
    let made = unsafe { made.as_mut() }.ok_or((status::failed, "no window".to_owned()))?;
    let built = made
        .take()
        .ok_or((status::failed, "no window".to_owned()))?;
    *made = Some(apply(built));
    Ok(())
}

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
    guard(failure, || change(made, |built| built.id(id)))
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
    guard(failure, || change(made, |built| built.kind(kind)))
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
        change(made, |built| built.title(value))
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
        change(made, |built| built.open(value))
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
    guard(failure, || change(made, |built| built.parent(id)))
}

/// # Safety
/// `made` is null or a live window.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_window_modal(
    failure: sink,
    made: *mut window_box,
    modal: bool,
) -> i32 {
    guard(failure, || change(made, |built| built.modal(modal)))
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
        change(made, |built| {
            built.default_size(size_of(px(given.width), px(given.height)))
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
        change(made, |built| {
            built.on_open_change(move |changed: &OpenChange| {
                hear(
                    &listener,
                    open_change {
                        open: changed.open,
                        reason: cause_of(changed.reason),
                    },
                );
            })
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
        change(made, |built| {
            built.on_close_press(move |_| hear_nothing(&listener))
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
        change(made, |built| {
            built.content(move || or_empty(build(&builder)))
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
