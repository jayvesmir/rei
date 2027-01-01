use std::{ffi::c_void, ptr::null_mut, rc::Rc};

use nsh_core::element::{NoEvent, Owner, Reset, Scope};
use nsh_core::prelude::{
    AnyElement, Component, ComponentError, IntoElement, ReadSignal, catch_error, dynamic, each,
    when,
};

use crate::abi::{closure, guard, sink, status, steady, string_view};
use crate::element::{build, closure_props, el_box, handed_over, or_empty};
use crate::reactive::{cpp_value, find, handle, keep, node, shared_value, value_vt};

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum key_kind {
    number = 0,
    text = 1,
}

#[repr(C)]
pub struct key {
    pub kind: key_kind,
    pub number: i64,
    pub text: string_view,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub enum item_key {
    number(i64),
    text(Rc<str>),
}

impl key {
    pub unsafe fn read(&self) -> item_key {
        match self.kind {
            key_kind::number => item_key::number(self.number),
            key_kind::text => {
                let text = String::from_utf8_lossy(unsafe { self.text.bytes() });
                item_key::text(Rc::from(text))
            }
        }
    }
}

#[derive(Clone)]
pub struct each_item {
    pub key: item_key,
    pub value: shared_value,
}

impl PartialEq for each_item {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

type item_list = Vec<each_item>;

#[repr(C)]
pub struct row_args {
    pub item: handle,
    pub index: handle,
    pub out: *mut *mut el_box,
}

#[repr(C)]
pub struct fallback_args {
    pub message: string_view,
    pub out: *mut *mut el_box,
    pub reset: handle,
}

pub struct cpp_part;

impl Component for cpp_part {
    type Props = closure_props<Rc<closure>>;
    type Event = NoEvent;

    fn view(props: Self::Props, _: Scope<NoEvent>) -> impl IntoElement {
        or_empty(build(&props.0.expect("the part's props carry its closure")))
    }
}

fn holds(condition: &closure) -> Result<bool, String> {
    let mut held = false;
    unsafe { condition.attempt((&raw mut held).cast()) }.map(|()| held)
}

#[cfg(panic = "unwind")]
pub fn failed_later(text: String) {
    nsh_core::prelude::effect(move || crate::abi::raise(text.clone()));
}

#[cfg(panic = "abort")]
pub fn failed_later(text: String) {
    crate::abi::failed(text);
}

fn region_into(out: *mut *mut el_box, made: AnyElement) {
    unsafe { out.write(Box::into_raw(Box::new(el_box::region(made, 1)))) };
}

/// # Safety
/// `out` is writable, `condition` is a closure whose argument is a writable `*mut bool`, and `then`
/// is a closure whose argument is a writable `*mut el_box` it hands an element to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_when(
    failure: sink,
    out: *mut *mut el_box,
    condition: closure,
    then: closure,
) -> i32 {
    guard(failure, || {
        let made = when(steady(move || holds(&condition)), move || {
            or_empty(build(&then))
        });
        region_into(out, made.into_element());
        Ok(())
    })
}

/// # Safety
/// As `rei_nsh_when`, and `otherwise` is a closure like `then`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_when_otherwise(
    failure: sink,
    out: *mut *mut el_box,
    condition: closure,
    then: closure,
    otherwise: closure,
) -> i32 {
    guard(failure, || {
        let made = when(steady(move || holds(&condition)), move || {
            or_empty(build(&then))
        })
        .otherwise(move || or_empty(build(&otherwise)));
        region_into(out, made.into_element());
        Ok(())
    })
}

/// # Safety
/// `out` is writable, and `builder` is a closure whose argument is a writable `*mut el_box` it
/// hands an element to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_dynamic(
    failure: sink,
    out: *mut *mut el_box,
    builder: closure,
) -> i32 {
    guard(failure, || {
        region_into(out, dynamic(move || or_empty(build(&builder))));
        Ok(())
    })
}

/// # Safety
/// `out` is writable, `view` is a closure whose argument is a writable `*mut el_box` it hands an
/// element to, and `fallback` is a closure whose argument is a `*mut fallback_args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_catch_error(
    failure: sink,
    out: *mut *mut el_box,
    view: closure,
    fallback: closure,
) -> i32 {
    let view = Rc::new(view);

    guard(failure, || {
        let made = catch_error(
            move || cpp_part::element(closure_props(Some(view.clone()))),
            move |error: ComponentError, again: Reset| {
                let mut shown: *mut el_box = null_mut();
                let mut given = fallback_args {
                    message: string_view {
                        data: error.message.as_ptr(),
                        size: error.message.len(),
                    },
                    out: &raw mut shown,
                    reset: keep(node::reset(again, Owner::current())),
                };
                let made = unsafe { fallback.attempt((&raw mut given).cast()) };
                or_empty(made.map(|()| handed_over(shown)))
            },
        );
        region_into(out, made);
        Ok(())
    })
}

/// # Safety
/// `out` is writable, `items` is a closure whose argument is the item list it hands items to
/// through `rei_nsh_item`, and `row` is a closure whose argument is a `*mut row_args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_each(
    failure: sink,
    out: *mut *mut el_box,
    items: closure,
    row: closure,
) -> i32 {
    guard(failure, || {
        let made = each(
            steady(move || {
                let mut listed = item_list::new();
                unsafe { items.attempt((&raw mut listed).cast()) }.map(|()| listed)
            }),
            |held: &each_item| held.key.clone(),
            move |item: ReadSignal<each_item>, index: ReadSignal<usize>| {
                let mut shown: *mut el_box = null_mut();
                let mut given = row_args {
                    item: keep(node::item(item)),
                    index: keep(node::index(index)),
                    out: &raw mut shown,
                };
                match unsafe { row.attempt((&raw mut given).cast()) } {
                    Ok(()) => vec![handed_over(shown)],
                    Err(text) => {
                        failed_later(text);
                        Vec::new()
                    }
                }
            },
        );
        region_into(out, made);
        Ok(())
    })
}

/// # Safety
/// `items` is null or the item list an `items` closure was called with, `value` is a value `vtable`
/// drops, `vtable` lives as long as the program, and a text `keyed` views its `size` readable
/// bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_item(
    failure: sink,
    items: *mut c_void,
    value: *mut c_void,
    vtable: &'static value_vt,
    keyed: key,
) -> i32 {
    let held = unsafe { cpp_value::new(value, vtable) };
    let items = unsafe { items.cast::<item_list>().as_mut() };
    let keyed = unsafe { keyed.read() };

    guard(failure, || {
        let items = items.ok_or_else(|| (status::failed, "no item list".to_owned()))?;
        items.push(each_item {
            key: keyed,
            value: Rc::new(held),
        });
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is checked before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_reset(failure: sink, kept: handle) -> i32 {
    guard(failure, || {
        let node::reset(again, owner) = find(kept)? else {
            return Err((status::failed, "not a boundary's reset".to_owned()));
        };
        if !owner.is_live() {
            return Err((status::disposed, String::new()));
        }

        again.reset();
        Ok(())
    })
}
