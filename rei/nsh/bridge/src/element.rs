use std::{
    ffi::c_void,
    ops::Deref,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr::null_mut,
    sync::Arc,
};

use nsh_base::{ButtonElement, CheckboxElement, ProgressElement, SliderElement, SwitchElement};
use nsh_core::element::{
    AnyValue, Children, Component, ComponentBuilder, Element, Image, ImageSrc, NoEvent, PropError,
    PropSpec, Props, Scope, Scrollable, Slot, TsTypes, input,
};
use nsh_core::prelude::{
    AnyElement, Bounds, ElementRef, Input, Interactive, IntoElement, KeyEvent, ListLayout,
    ListScrollPosition, Measurement, MouseEvent, ParentElement, Percentage, Points, PressEvent,
    RevealOptions, Scroll, ScrollAlignment, ScrollEvent, Selection, Text, View, VirtualList, image,
    scroll, spawn, text, view,
};
use nsh_core::{Point, Size, SubmitBehavior, keymap::Modifiers};

use crate::abi::{
    closure, failed, failure, guard, prop, read_value, sink, status, steady, string_view,
};
use crate::app::{hand_to, option_kind};
use crate::events::{button_option, pointer_type};
use crate::reactive::{carried_by, carrier, find, handle, node};
use crate::style::{style_part, styled};

pub const empty: failure = (status::empty_element, String::new());

pub enum el {
    view(View),
    text(Text),
    image(Image),
    scroll(Scroll),
    input(Input),
    button(ButtonElement),
    switch(SwitchElement),
    checkbox(CheckboxElement),
    slider(SliderElement),
    progress(ProgressElement),
    virtual_list(VirtualList),
}

macro_rules! every {
    ($built:expr, |$made:ident| $apply:expr) => {
        match $built {
            el::view($made) => el::view($apply),
            el::text($made) => el::text($apply),
            el::image($made) => el::image($apply),
            el::scroll($made) => el::scroll($apply),
            el::input($made) => el::input($apply),
            el::button($made) => el::button($apply),
            el::switch($made) => el::switch($apply),
            el::checkbox($made) => el::checkbox($apply),
            el::slider($made) => el::slider($apply),
            el::progress($made) => el::progress($apply),
            el::virtual_list($made) => el::virtual_list($apply),
        }
    };
}

macro_rules! interactive {
    ($built:expr, $call:literal, |$made:ident| $apply:expr) => {
        match $built {
            el::view($made) => Ok(el::view($apply)),
            el::text($made) => Ok(el::text($apply)),
            el::image($made) => Ok(el::image($apply)),
            el::scroll($made) => Ok(el::scroll($apply)),
            el::input($made) => Ok(el::input($apply)),
            el::virtual_list($made) => Ok(el::virtual_list($apply)),
            _ => Err(crate::element::refused($call)),
        }
    };
}

pub(crate) use every;
pub(crate) use interactive;

pub fn refused(call: &str) -> failure {
    (
        status::failed,
        format!("this kind of element takes no `{call}`"),
    )
}

impl el {
    pub fn into_any(self) -> AnyElement {
        match self {
            el::view(made) => made.into_element(),
            el::text(made) => made.into_element(),
            el::image(made) => made.into_element(),
            el::scroll(made) => made.into_element(),
            el::input(made) => made.into_element(),
            el::button(made) => made.into_element(),
            el::switch(made) => made.into_element(),
            el::checkbox(made) => made.into_element(),
            el::slider(made) => made.into_element(),
            el::progress(made) => made.into_element(),
            el::virtual_list(made) => made.into_element(),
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

// nsh 0.8.1 mounts an element by recursion: a debug build overflows the engine's 8 MiB stack past
// 198 levels.
const level_limit: usize = 128;

pub fn nested(levels: usize) -> Result<usize, failure> {
    if levels > level_limit {
        return Err((
            status::limit_exceeded,
            format!(
                "an element nests at most {level_limit} levels deep, and what a `dynamic` builds \
                 counts anew"
            ),
        ));
    }

    Ok(levels)
}

pub struct el_box {
    m_content: Option<content>,
    m_styles: Vec<style_part>,
    m_levels: usize,
}

impl el_box {
    pub fn new(built: el) -> Self {
        Self {
            m_content: Some(content::builder(built)),
            m_styles: Vec::new(),
            m_levels: 1,
        }
    }

    pub fn region(made: AnyElement, levels: usize) -> Self {
        Self {
            m_content: Some(content::region(made)),
            m_styles: Vec::new(),
            m_levels: levels,
        }
    }

    pub fn levels(&self) -> usize {
        self.m_levels
    }

    pub fn change(
        &mut self,
        change: impl FnOnce(el) -> Result<el, failure>,
    ) -> Result<(), failure> {
        match self.m_content.take().ok_or(empty)? {
            content::builder(taken) => {
                self.m_content = Some(content::builder(change(taken)?));
                Ok(())
            }
            content::region(_) => Err(region_misuse()),
        }
    }

    pub fn adopt(
        &mut self,
        kid: Option<Box<el_box>>,
        added: usize,
        place: impl FnOnce(el, AnyElement) -> Result<el, failure>,
    ) -> Result<(), failure> {
        let kid = kid.ok_or(empty)?;
        let levels = nested(kid.m_levels + added)?;
        let given = kid.give_away()?;
        self.change(|built| place(built, given))?;
        self.m_levels = self.m_levels.max(levels);
        Ok(())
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

pub fn build(builder: &closure) -> Result<AnyElement, String> {
    let mut out: *mut el_box = null_mut();
    unsafe { builder.attempt((&raw mut out).cast()) }.map(|()| handed_over(out))
}

pub fn or_empty(made: Result<AnyElement, String>) -> AnyElement {
    made.unwrap_or_else(|text| {
        failed(text);
        view().into_element()
    })
}

pub unsafe fn hand_out(out: *mut *mut el_box, built: el) {
    unsafe { out.write(Box::into_raw(Box::new(el_box::new(built)))) };
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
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

impl From<point> for Point<Points> {
    fn from(at: point) -> Self {
        Self {
            x: Points(at.x),
            y: Points(at.y),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct size {
    pub width: f32,
    pub height: f32,
}

impl From<Size<Points>> for size {
    fn from(extent: Size<Points>) -> Self {
        Self {
            width: extent.width.0,
            height: extent.height.0,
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
    pub pressed_button: button_option,
    pub button: button_option,
    pub pointer_type: pointer_type,
    pub pressure: f32,
    pub tilt_x: f32,
    pub tilt_y: f32,
}

impl From<&MouseEvent> for mouse_event {
    fn from(event: &MouseEvent) -> Self {
        Self {
            position: event.position.into(),
            page_position: event.page_position.into(),
            modifiers: event.modifiers.into(),
            pressed_button: event.pressed_button.into(),
            button: event.button.into(),
            pointer_type: event.pointer_type.into(),
            pressure: event.pressure,
            tilt_x: event.tilt_x,
            tilt_y: event.tilt_y,
        }
    }
}

#[repr(C)]
pub struct key_event {
    pub key: string_view,
    pub code: string_view,
    pub modifiers: modifiers,
    pub repeat: bool,
}

impl From<&KeyEvent> for key_event {
    fn from(event: &KeyEvent) -> Self {
        Self {
            key: string_view::from(event.key.as_ref()),
            code: string_view::from(event.code.as_ref()),
            modifiers: event.modifiers.into(),
            repeat: event.repeat,
        }
    }
}

#[repr(C)]
pub struct scroll_event {
    pub offset: point,
    pub content_size: size,
    pub size: size,
}

impl From<&ScrollEvent> for scroll_event {
    fn from(event: &ScrollEvent) -> Self {
        Self {
            offset: event.offset.into(),
            content_size: event.content_size.into(),
            size: event.size.into(),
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

pub fn hear<Event>(listener: &closure, mut event: Event) {
    unsafe { listener.call((&raw mut event).cast()) }
}

pub fn hear_nothing(listener: &closure) {
    unsafe { listener.call(null_mut()) }
}

pub fn hear_text(listener: &closure, said: &str) {
    hear(listener, string_view::from(said))
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_view(failure: sink, out: *mut *mut el_box) -> i32 {
    guard(failure, || {
        unsafe { hand_out(out, el::view(view())) };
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
        unsafe { hand_out(out, el::text(text(content))) };
        Ok(())
    })
}

unsafe extern "C" fn append_text(data: *mut c_void, piece: string_view) {
    let out = unsafe { &mut *data.cast::<String>() };
    out.push_str(&unsafe { piece.read() });
}

pub fn read_text(read: &closure) -> Result<String, String> {
    let mut out = String::new();
    let mut into = sink {
        data: (&raw mut out).cast(),
        append: append_text,
    };
    unsafe { read.attempt((&raw mut into).cast()) }.map(|()| out)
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
        unsafe { hand_out(out, el::text(text(steady(move || read_text(&content))))) };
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
        element
            .ok_or(empty)?
            .adopt(child, 1, |parent, child| match parent {
                el::view(made) => Ok(el::view(made.child(child))),
                el::text(made) => Ok(el::text(made.child(child))),
                el::scroll(made) => Ok(el::scroll(made.child(child))),
                el::button(made) => Ok(el::button(made.child(child))),
                el::switch(made) => Ok(el::switch(made.child(child))),
                el::checkbox(made) => Ok(el::checkbox(made.child(child))),
                el::slider(made) => Ok(el::slider(made.child(child))),
                el::progress(made) => Ok(el::progress(made.child(child))),
                el::image(_) | el::input(_) | el::virtual_list(_) => Err(refused("child")),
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
            interactive!(built, "on_press", |made| made.on_press(heard))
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
            interactive!(built, "on_long_press", |made| made.on_long_press(heard))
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
            interactive!(built, "on_press_down", |made| made.on_press_down(heard))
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
            interactive!(built, "on_press_up", |made| made.on_press_up(heard))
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
            Ok(every!(built, |made| made.on_mouse_enter(heard)))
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
            Ok(every!(built, |made| made.on_mouse_leave(heard)))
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
            Ok(every!(built, |made| made.on_layout(heard)))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_focus(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move || hear_nothing(&listener);
            interactive!(built, "on_focus", |made| made.on_focus(heard))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_blur(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move || hear_nothing(&listener);
            interactive!(built, "on_blur", |made| made.on_blur(heard))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// key_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_key_down(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &KeyEvent| hear(&listener, key_event::from(event));
            interactive!(built, "on_key_down", |made| made.on_key_down(heard))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// key_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_key_up(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &KeyEvent| hear(&listener, key_event::from(event));
            interactive!(built, "on_key_up", |made| made.on_key_up(heard))
        })
    })
}

/// # Safety
/// `element` is null or a live element; any handle may be given as `kept`: it is checked before
/// use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_attach_ref(
    failure: sink,
    element: *mut el_box,
    kept: handle,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let element = element.ok_or(empty)?;
        element.change(|built| {
            let kind = match built {
                el::scroll(_) => carrier::scroll,
                el::virtual_list(_) => carrier::list,
                _ => carrier::other,
            };
            let carried = carried_by(kept, kind)?;
            Ok(every!(built, |made| made.element_ref(&carried)))
        })
    })
}

fn carried(kept: handle, takes: &[carrier], call: &str) -> Result<ElementRef, failure> {
    let node::element(made, kind) = find(kept)? else {
        return Err((status::failed, "not an element reference".to_owned()));
    };
    if made.node().is_none() {
        return Err((
            status::disposed,
            "no element on screen carries the reference".to_owned(),
        ));
    }
    if !takes.is_empty() && !takes.contains(&kind) {
        return Err((
            status::failed,
            format!("the element carrying the reference takes no `{call}`"),
        ));
    }

    Ok(made)
}

const any_carrier: &[carrier] = &[];
const scrolling: &[carrier] = &[carrier::scroll, carrier::list];
const listing: &[carrier] = &[carrier::list];

/// # Safety
/// Any handle may be given: it is checked before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_focus(failure: sink, kept: handle) -> i32 {
    guard(failure, || {
        carried(kept, any_carrier, "focus")?.focus();
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is checked before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_blur(failure: sink, kept: handle) -> i32 {
    guard(failure, || {
        carried(kept, any_carrier, "blur")?.blur();
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is checked before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_scroll_to(
    failure: sink,
    kept: handle,
    offset: point,
    animated: bool,
) -> i32 {
    guard(failure, || {
        carried(kept, scrolling, "scroll_to")?.scroll_to(offset.into(), animated);
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is checked before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_scroll_to_end(failure: sink, kept: handle, animated: bool) -> i32 {
    guard(failure, || {
        carried(kept, scrolling, "scroll_to_end")?.scroll_to_end(animated);
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is checked before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_scroll_to_index(
    failure: sink,
    kept: handle,
    index: u32,
    view_position: f32,
    view_offset: f32,
    animated: bool,
) -> i32 {
    guard(failure, || {
        carried(kept, listing, "scroll_to_index")?.scroll_to_index(
            index,
            Percentage(view_position),
            Points(view_offset),
            animated,
        );
        Ok(())
    })
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum scroll_alignment {
    start = 0,
    center = 1,
    end = 2,
    nearest = 3,
}

impl From<scroll_alignment> for ScrollAlignment {
    fn from(alignment: scroll_alignment) -> Self {
        match alignment {
            scroll_alignment::start => ScrollAlignment::Start,
            scroll_alignment::center => ScrollAlignment::Center,
            scroll_alignment::end => ScrollAlignment::End,
            scroll_alignment::nearest => ScrollAlignment::Nearest,
        }
    }
}

#[repr(C)]
pub struct reveal_options {
    pub vertical: scroll_alignment,
    pub horizontal: scroll_alignment,
    pub animated: bool,
}

/// # Safety
/// Any handle may be given: it is checked before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_reveal(
    failure: sink,
    kept: handle,
    options: reveal_options,
) -> i32 {
    let options = RevealOptions::default()
        .vertical(options.vertical.into())
        .horizontal(options.horizontal.into())
        .animated(options.animated);

    guard(failure, || {
        carried(kept, any_carrier, "reveal")?.reveal(options);
        Ok(())
    })
}

#[repr(C)]
pub struct measurement {
    pub frame: bounds,
    pub page: point,
}

#[repr(C)]
pub struct measured {
    pub kind: option_kind,
    pub measurement: measurement,
}

impl From<Option<Measurement>> for measured {
    fn from(found: Option<Measurement>) -> Self {
        match found {
            Some(laid) => Self {
                kind: option_kind::given,
                measurement: measurement {
                    frame: bounds::from(&laid.frame),
                    page: laid.page.into(),
                },
            },
            None => Self {
                kind: option_kind::absent,
                measurement: measurement {
                    frame: bounds {
                        x: 0.0,
                        y: 0.0,
                        width: 0.0,
                        height: 0.0,
                    },
                    page: point { x: 0.0, y: 0.0 },
                },
            },
        }
    }
}

#[repr(C)]
pub struct list_scroll_position {
    pub index: u32,
    pub offset: f32,
}

#[repr(C)]
pub struct scroll_position_measured {
    pub kind: option_kind,
    pub position: list_scroll_position,
}

impl From<Option<ListScrollPosition>> for scroll_position_measured {
    fn from(found: Option<ListScrollPosition>) -> Self {
        match found {
            Some(at) => Self {
                kind: option_kind::given,
                position: list_scroll_position {
                    index: at.index,
                    offset: at.offset.0,
                },
            },
            None => Self {
                kind: option_kind::absent,
                position: list_scroll_position {
                    index: 0,
                    offset: 0.0,
                },
            },
        }
    }
}

/// # Safety
/// Any handle may be given: it is checked before use. `done` is a closure whose argument is a
/// `*mut measured`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_measure(failure: sink, kept: handle, done: closure) -> i32 {
    guard(failure, || {
        let answer = carried(kept, any_carrier, "measure")?.measure();
        spawn(async move { hand_to(done, "a callback of a task", measured::from(answer.await)) });
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is checked before use. `done` is a closure whose argument is a
/// `*mut scroll_position_measured`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_measure_scroll_position(
    failure: sink,
    kept: handle,
    done: closure,
) -> i32 {
    guard(failure, || {
        let answer = carried(kept, listing, "measure_scroll_position")?.measure_scroll_position();
        spawn(async move {
            hand_to(
                done,
                "a callback of a task",
                scroll_position_measured::from(answer.await),
            )
        });
        Ok(())
    })
}

/// # Safety
/// `out` is writable, and `source` reads a `*mut sink` it appends the image's URI to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_image(failure: sink, out: *mut *mut el_box, source: prop) -> i32 {
    guard(failure, || {
        let source = source.reactive_into(read_text, ImageSrc::from)?;
        unsafe { hand_out(out, el::image(image(source))) };
        Ok(())
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// string_view`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_image_on_error(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::image(made) => Ok(el::image(
                made.on_error(move |said: &str| hear_text(&listener, said)),
            )),
            _ => Err(refused("on_error")),
        })
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_scroll(failure: sink, out: *mut *mut el_box) -> i32 {
    guard(failure, || {
        unsafe { hand_out(out, el::scroll(scroll())) };
        Ok(())
    })
}

/// # Safety
/// `element` is null or a live element.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_scroll_horizontal(failure: sink, element: *mut el_box) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::scroll(made) => Ok(el::scroll(made.horizontal())),
            el::virtual_list(made) => Ok(el::virtual_list(made.horizontal())),
            _ => Err(refused("horizontal")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// scroll_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_scroll_on_scroll(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &ScrollEvent| hear(&listener, scroll_event::from(event));
            match built {
                el::scroll(made) => Ok(el::scroll(made.on_scroll(heard))),
                el::virtual_list(made) => Ok(el::virtual_list(made.on_scroll(heard))),
                _ => Err(refused("on_scroll")),
            }
        })
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input(failure: sink, out: *mut *mut el_box) -> i32 {
    guard(failure, || {
        unsafe { hand_out(out, el::input(input())) };
        Ok(())
    })
}

/// # Safety
/// `element` is null or a live element, and `text` reads a `*mut sink` it appends the text to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_value(
    failure: sink,
    element: *mut el_box,
    text: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = text.reactive(read_text)?;
        element.ok_or(empty)?.change(|built| match built {
            el::input(made) => Ok(el::input(made.value(value))),
            _ => Err(refused("value")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `text` reads a `*mut sink` it appends the text to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_placeholder(
    failure: sink,
    element: *mut el_box,
    text: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = text.reactive(read_text)?;
        element.ok_or(empty)?.change(|built| match built {
            el::input(made) => Ok(el::input(made.placeholder(value))),
            _ => Err(refused("placeholder")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `length` reads a `*mut u32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_max_length(
    failure: sink,
    element: *mut el_box,
    length: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = length.reactive(read_value::<u32>)?;
        element.ok_or(empty)?.change(|built| match built {
            el::input(made) => Ok(el::input(made.max_length(value))),
            _ => Err(refused("max_length")),
        })
    })
}

#[repr(i32)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub enum submit_behavior {
    submit = 0,
    #[default]
    blur_and_submit = 1,
    newline = 2,
}

impl From<submit_behavior> for SubmitBehavior {
    fn from(behavior: submit_behavior) -> Self {
        match behavior {
            submit_behavior::submit => SubmitBehavior::Submit,
            submit_behavior::blur_and_submit => SubmitBehavior::BlurAndSubmit,
            submit_behavior::newline => SubmitBehavior::Newline,
        }
    }
}

/// # Safety
/// `element` is null or a live element, and `behavior` reads a `*mut submit_behavior`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_submit_behavior(
    failure: sink,
    element: *mut el_box,
    behavior: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = behavior.reactive_into(read_value::<submit_behavior>, SubmitBehavior::from)?;
        element.ok_or(empty)?.change(|built| match built {
            el::input(made) => Ok(el::input(made.submit_behavior(value))),
            _ => Err(refused("submit_behavior")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// string_view`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_on_change(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::input(made) => Ok(el::input(
                made.on_change(move |said: &str| hear_text(&listener, said)),
            )),
            _ => Err(refused("on_change")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// string_view`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_on_submit(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::input(made) => Ok(el::input(
                made.on_submit(move |said: &str| hear_text(&listener, said)),
            )),
            _ => Err(refused("on_submit")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// string_view`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_on_key_press(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::input(made) => {
                Ok(el::input(made.on_key_press(move |said: &str| {
                    hear_text(&listener, said)
                })))
            }
            _ => Err(refused("on_key_press")),
        })
    })
}

fn change_input(
    element: Option<&mut el_box>,
    call: &str,
    apply: impl FnOnce(Input) -> Input,
) -> Result<(), failure> {
    element.ok_or(empty)?.change(|built| match built {
        el::input(made) => Ok(el::input(apply(made))),
        _ => Err(refused(call)),
    })
}

/// # Safety
/// `element` is null or a live element, and `text` reads a `*mut sink` it appends the text to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_default_value(
    failure: sink,
    element: *mut el_box,
    text: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = text.reactive(read_text)?;
        change_input(element, "default_value", |made| made.default_value(value))
    })
}

/// # Safety
/// `element` is null or a live element, and `masked` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_masked(
    failure: sink,
    element: *mut el_box,
    masked: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = masked.reactive(read_value::<bool>)?;
        change_input(element, "masked", |made| made.masked(value))
    })
}

/// # Safety
/// `element` is null or a live element, and `multiline` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_multiline(
    failure: sink,
    element: *mut el_box,
    multiline: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = multiline.reactive(read_value::<bool>)?;
        change_input(element, "multiline", |made| made.multiline(value))
    })
}

/// # Safety
/// `element` is null or a live element, and `readonly` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_readonly(
    failure: sink,
    element: *mut el_box,
    readonly: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = readonly.reactive(read_value::<bool>)?;
        change_input(element, "readonly", |made| made.readonly(value))
    })
}

/// # Safety
/// `element` is null or a live element, and `auto_focus` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_auto_focus(
    failure: sink,
    element: *mut el_box,
    auto_focus: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = auto_focus.reactive(read_value::<bool>)?;
        change_input(element, "auto_focus", |made| made.auto_focus(value))
    })
}

/// # Safety
/// `element` is null or a live element, and `select_text_on_focus` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_select_text_on_focus(
    failure: sink,
    element: *mut el_box,
    select_text_on_focus: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = select_text_on_focus.reactive(read_value::<bool>)?;
        change_input(element, "select_text_on_focus", |made| {
            made.select_text_on_focus(value)
        })
    })
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct text_range {
    pub start: u32,
    pub end: u32,
}

fn ends_of(range: text_range) -> (u32, u32) {
    (range.start, range.end)
}

/// # Safety
/// `element` is null or a live element, and `range` reads a `*mut text_range`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_selected_range(
    failure: sink,
    element: *mut el_box,
    range: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = range.reactive_into(read_value::<text_range>, ends_of)?;
        change_input(element, "selected_range", |made| made.selected_range(value))
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// text_range`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_on_selection_change(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        change_input(element, "on_selection_change", |made| {
            made.on_selection_change(move |picked: &Selection| {
                hear(
                    &listener,
                    text_range {
                        start: picked.start,
                        end: picked.end,
                    },
                )
            })
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut size`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_input_on_content_size_change(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        change_input(element, "on_content_size_change", |made| {
            made.on_content_size_change(move |extent: &Size<Points>| {
                hear(&listener, size::from(*extent))
            })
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
        or_empty(build(&root.0))
    }
}
