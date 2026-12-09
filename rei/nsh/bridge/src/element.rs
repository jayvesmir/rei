use std::{
    ffi::c_void,
    ops::Deref,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr::null_mut,
    sync::Arc,
};

use nsh_core::element::{
    AnyValue, Children, Component, NoEvent, PropError, PropSpec, Props, Scope, Slot, TsTypes,
};
use nsh_core::prelude::{
    AnyElement, Bounds, Interactive, IntoElement, MouseEvent, ParentElement, Points, PressEvent,
    Text, View, text, view,
};
use nsh_core::{Point, keymap::Modifiers};

use crate::abi::{closure, failure, guard, sink, status, string_view};
use crate::style::{style_part, styled};

pub const empty: failure = (status::empty_element, String::new());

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

enum content {
    builder(el),
    region(AnyElement),
}

fn region_misuse() -> failure {
    (
        status::failed,
        "a region of `when`, `each`, `dynamic` or `catch_error` takes no classes, styles, \
         children or listeners"
            .to_owned(),
    )
}

pub struct el_box {
    m_content: Option<content>,
    m_styles: Vec<style_part>,
}

impl el_box {
    pub fn new(built: el) -> Self {
        Self {
            m_content: Some(content::builder(built)),
            m_styles: Vec::new(),
        }
    }

    pub fn region(made: AnyElement) -> Self {
        Self {
            m_content: Some(content::region(made)),
            m_styles: Vec::new(),
        }
    }

    pub fn change(&mut self, change: impl FnOnce(el) -> el) -> Result<(), failure> {
        match self.m_content.take().ok_or(empty)? {
            content::builder(taken) => {
                self.m_content = Some(content::builder(change(taken)));
                Ok(())
            }
            content::region(_) => Err(region_misuse()),
        }
    }

    pub fn add_style(&mut self, part: style_part) -> Result<(), failure> {
        match self.m_content {
            Some(content::builder(_)) => {
                self.m_styles.push(part);
                Ok(())
            }
            Some(content::region(_)) => {
                self.m_content = None;
                Err(region_misuse())
            }
            None => Err(empty),
        }
    }

    pub fn give_away(self) -> Result<AnyElement, failure> {
        match self.m_content.ok_or(empty)? {
            content::builder(built) => Ok(styled(built, self.m_styles).into_any()),
            content::region(made) => Ok(made),
        }
    }
}

pub fn handed_over(out: *mut el_box) -> AnyElement {
    let made = (!out.is_null()).then(|| unsafe { Box::from_raw(out) });
    made.and_then(|made| made.give_away().ok())
        .expect("a builder that succeeded handed over an element")
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct point {
    pub x: f32,
    pub y: f32,
}

impl From<Point<Points>> for point {
    fn from(at: Point<Points>) -> Self {
        Self {
            x: at.x.0,
            y: at.y.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct modifiers {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub cmd: bool,
    pub alt_graph: bool,
}

impl From<Modifiers> for modifiers {
    fn from(held: Modifiers) -> Self {
        Self {
            ctrl: held.ctrl,
            alt: held.alt,
            shift: held.shift,
            cmd: held.cmd,
            alt_graph: held.alt_graph,
        }
    }
}

#[repr(C)]
pub struct press_event {
    pub position: point,
    pub page_position: point,
    pub modifiers: modifiers,
    pub clicks: u32,
}

impl From<&PressEvent> for press_event {
    fn from(event: &PressEvent) -> Self {
        Self {
            position: event.position.into(),
            page_position: event.page_position.into(),
            modifiers: event.modifiers.into(),
            clicks: event.clicks,
        }
    }
}

#[repr(C)]
pub struct mouse_event {
    pub position: point,
    pub page_position: point,
    pub modifiers: modifiers,
}

impl From<&MouseEvent> for mouse_event {
    fn from(event: &MouseEvent) -> Self {
        Self {
            position: event.position.into(),
            page_position: event.page_position.into(),
            modifiers: event.modifiers.into(),
        }
    }
}

#[repr(C)]
pub struct bounds {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl From<&Bounds<Points>> for bounds {
    fn from(placed: &Bounds<Points>) -> Self {
        Self {
            x: placed.origin.x.0,
            y: placed.origin.y.0,
            width: placed.size.width.0,
            height: placed.size.height.0,
        }
    }
}

fn hear<Event>(listener: &closure, mut event: Event) {
    unsafe { listener.call((&raw mut event).cast()) }
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_view(failure: sink, out: *mut *mut el_box) -> i32 {
    guard(failure, || {
        let made = Box::new(el_box::new(el::view(view())));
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
        let made = Box::new(el_box::new(el::text(text(content))));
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
        let made = Box::new(el_box::new(el::text(text(move || read_text(&content)))));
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
        let child = child.ok_or(empty)?.give_away()?;
        element.ok_or(empty)?.change(|parent| match parent {
            el::view(view) => el::view(view.child(child)),
            el::text(text) => el::text(text.child(child)),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// press_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_press(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &PressEvent| hear(&listener, press_event::from(event));
            match built {
                el::view(view) => el::view(view.on_press(heard)),
                el::text(text) => el::text(text.on_press(heard)),
            }
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// press_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_long_press(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &PressEvent| hear(&listener, press_event::from(event));
            match built {
                el::view(view) => el::view(view.on_long_press(heard)),
                el::text(text) => el::text(text.on_long_press(heard)),
            }
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// press_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_press_down(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &PressEvent| hear(&listener, press_event::from(event));
            match built {
                el::view(view) => el::view(view.on_press_down(heard)),
                el::text(text) => el::text(text.on_press_down(heard)),
            }
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// press_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_press_up(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &PressEvent| hear(&listener, press_event::from(event));
            match built {
                el::view(view) => el::view(view.on_press_up(heard)),
                el::text(text) => el::text(text.on_press_up(heard)),
            }
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// mouse_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_mouse_enter(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &MouseEvent| hear(&listener, mouse_event::from(event));
            match built {
                el::view(view) => el::view(view.on_mouse_enter(heard)),
                el::text(text) => el::text(text.on_mouse_enter(heard)),
            }
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// mouse_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_mouse_leave(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &MouseEvent| hear(&listener, mouse_event::from(event));
            match built {
                el::view(view) => el::view(view.on_mouse_leave(heard)),
                el::text(text) => el::text(text.on_mouse_leave(heard)),
            }
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// bounds`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_layout(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &Bounds<Points>| hear(&listener, bounds::from(event));
            match built {
                el::view(view) => el::view(view.on_layout(heard)),
                el::text(text) => el::text(text.on_layout(heard)),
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
pub struct closure_props<Shared>(pub Option<Shared>);

pub type root_props = closure_props<Arc<root_closure>>;

impl<Shared: Deref<Target: Sized>> PartialEq for closure_props<Shared> {
    fn eq(&self, other: &Self) -> bool {
        self.0.as_deref().map(std::ptr::from_ref) == other.0.as_deref().map(std::ptr::from_ref)
    }
}

impl<Shared: Clone + Deref<Target: Sized> + 'static> Props for closure_props<Shared> {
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
        handed_over(out)
    }
}
