use std::{
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr::null_mut,
    sync::Arc,
};

use nsh_core::element::{
    AnyValue, Children, Component, NoEvent, PropError, PropSpec, Props, Scope, Slot, TsTypes,
};
use nsh_core::prelude::{
    AnyElement, Interactive, IntoElement, ParentElement, Text, View, text, view,
};

use crate::abi::{closure, failure, guard, sink, status, string_view};

const empty: failure = (status::empty_element, String::new());

pub enum el {
    view(View),
    text(Text),
}

impl el {
    pub fn into_any(self) -> AnyElement {
        match self {
            el::view(view) => view.into_element(),
            el::text(text) => text.into_element(),
        }
    }
}

pub type el_box = Option<el>;

fn apply(element: Option<&mut el_box>, change: impl FnOnce(el) -> el) -> Result<(), failure> {
    let element = element.ok_or(empty)?;
    let taken = element.take().ok_or(empty)?;
    *element = Some(change(taken));
    Ok(())
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_view(failure: sink, out: *mut *mut el_box) -> i32 {
    guard(failure, || {
        let made = Box::new(Some(el::view(view())));
        unsafe { out.write(Box::into_raw(made)) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable and `content` views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_text(
    failure: sink,
    out: *mut *mut el_box,
    content: string_view,
) -> i32 {
    let content = unsafe { content.read() };

    guard(failure, || {
        let made = Box::new(Some(el::text(text(content))));
        unsafe { out.write(Box::into_raw(made)) };
        Ok(())
    })
}

unsafe extern "C" fn append_text(data: *mut c_void, piece: string_view) {
    let out = unsafe { &mut *data.cast::<String>() };
    out.push_str(&unsafe { piece.read() });
}

pub fn read_text(read: &closure) -> String {
    let mut out = String::new();
    let mut into = sink {
        data: (&raw mut out).cast(),
        append: append_text,
    };
    unsafe { read.call((&raw mut into).cast()) };
    out
}

/// # Safety
/// `out` is writable, and `content` is a closure whose argument is a `*mut sink` it appends the text
/// to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_text_bound(
    failure: sink,
    out: *mut *mut el_box,
    content: closure,
) -> i32 {
    guard(failure, || {
        let made = Box::new(Some(el::text(text(move || read_text(&content)))));
        unsafe { out.write(Box::into_raw(made)) };
        Ok(())
    })
}

/// # Safety
/// `element` is null or a live element, and `child` is null or an element whose ownership passes
/// here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_child(
    failure: sink,
    element: *mut el_box,
    child: *mut el_box,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let child = (!child.is_null()).then(|| unsafe { Box::from_raw(child) });

    guard(failure, || {
        let child = child.and_then(|child| *child).ok_or(empty)?.into_any();
        apply(element, |parent| match parent {
            el::view(view) => el::view(view.child(child)),
            el::text(text) => el::text(text.child(child)),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_press(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        apply(element, |pressed| {
            let listener = move || unsafe { listener.call(null_mut()) };
            match pressed {
                el::view(view) => el::view(view.on_press(listener)),
                el::text(text) => el::text(text.on_press(listener)),
            }
        })
    })
}

/// # Safety
/// `element` is null or an element whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_element_free(element: *mut el_box) {
    if !element.is_null() {
        let element = unsafe { Box::from_raw(element) };
        let _ = catch_unwind(AssertUnwindSafe(move || drop(element)));
    }
}

pub struct root_closure(pub closure);

unsafe impl Send for root_closure {}
unsafe impl Sync for root_closure {}

#[derive(Clone)]
pub struct root_props(pub Option<Arc<root_closure>>);

impl PartialEq for root_props {
    fn eq(&self, other: &Self) -> bool {
        self.0.as_ref().map(Arc::as_ptr) == other.0.as_ref().map(Arc::as_ptr)
    }
}

impl Props for root_props {
    fn spec(_: &mut TsTypes) -> Vec<PropSpec> {
        Vec::new()
    }

    fn initial() -> Self {
        Self(None)
    }

    fn set(&mut self, _: &str, _: Option<AnyValue>) -> Result<bool, PropError> {
        Ok(false)
    }

    fn set_slot(&mut self, _: &str, _: Option<Slot>) -> bool {
        false
    }

    fn set_children(&mut self, _: Children) -> bool {
        false
    }
}

pub struct cpp_root;

impl Component for cpp_root {
    type Props = root_props;
    type Event = NoEvent;

    fn view(props: root_props, _: Scope<NoEvent>) -> impl IntoElement {
        let root = props.0.expect("the root's props carry its closure");

        let mut out: *mut el_box = null_mut();
        unsafe { root.0.call((&raw mut out).cast()) };

        let made = (!out.is_null()).then(|| unsafe { Box::from_raw(out) });
        made.and_then(|made| *made)
            .expect("the root handed over an element")
            .into_any()
    }
}
