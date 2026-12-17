use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use nsh_core::JsonValue;
use nsh_core::prelude::{NativeEvent, ParentElement, Styled, native, view};
use rei_nsh_backend::{layer, surface, take_surface, target};

use crate::abi::{closure, guard, sink, status};
use crate::app::uncaught;
use crate::element::{el, el_box, hand_out, hear};

#[repr(C)]
pub struct extent {
    pub width: u32,
    pub height: u32,
}

fn heard(listener: &closure, event: &NativeEvent) {
    if let Some(text) = event.data.get("error").and_then(JsonValue::as_str) {
        uncaught("a surface", text);
        return;
    }

    let made = event
        .data
        .get("id")
        .and_then(JsonValue::as_u64)
        .and_then(take_surface);
    if let Some(made) = made {
        hear(listener, Arc::as_ptr(&made));
    }
}

/// # Safety
/// `out` is writable, and `listener` is a closure whose argument is a `*mut *const
/// rei_nsh_surface`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_surface_view(
    failure: sink,
    out: *mut *mut el_box,
    listener: closure,
    placed: layer,
) -> i32 {
    guard(failure, || {
        let name =
            rei_nsh_backend::surface_name(placed).map_err(|text| (status::no_backend, text))?;
        let hosted = native(name)
            .absolute()
            .size_full()
            .on_native_event(move |event: &NativeEvent| heard(&listener, event));
        unsafe { hand_out(out, el::view(view().child(hosted))) };
        Ok(())
    })
}

/// # Safety
/// `shared` is null or a surface handle that is still held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_surface_clone(shared: *const surface) -> *mut surface {
    if !shared.is_null() {
        unsafe { Arc::increment_strong_count(shared) };
    }

    shared.cast_mut()
}

/// # Safety
/// `shared` is null or a surface handle whose hold passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_surface_free(shared: *const surface) {
    if !shared.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            Arc::decrement_strong_count(shared)
        }));
    }
}

/// # Safety
/// `shared` is a surface handle that is still held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_surface_extent(shared: *const surface) -> extent {
    let (width, height) = unsafe { &*shared }.extent();
    extent { width, height }
}

/// # Safety
/// `shared` is a surface handle that is still held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_surface_open(shared: *const surface) -> bool {
    unsafe { &*shared }.open()
}

/// # Safety
/// `shared` is a surface handle that is still held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_surface_target(shared: *const surface) -> target {
    unsafe { &*shared }.target()
}
