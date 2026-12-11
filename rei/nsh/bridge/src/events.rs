use nsh_core::element::ComponentBuilder;
use nsh_core::prelude::{
    ContextMenuEvent, Edges, FileDropEvent, Interactive, MouseButton, MouseEvent, PanEvent,
    PanGesture, PointerType, Points, ResponderEvent, TouchClaim, WheelDelta, WheelEvent,
};
use nsh_core::{TouchEvent, TouchPhase, TouchPoint};

use crate::abi::{closure, guard, prop, read_value, sink, string_view};
use crate::app::option_kind;
use crate::element::{
    el, el_box, empty, every, hear, interactive, modifiers, mouse_event, point, refused,
};

#[repr(i32)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub enum pointer_type {
    #[default]
    mouse = 0,
    pen = 1,
    touch = 2,
}

impl From<PointerType> for pointer_type {
    fn from(pointer: PointerType) -> Self {
        match pointer {
            PointerType::Pen => pointer_type::pen,
            PointerType::Touch => pointer_type::touch,
            _ => pointer_type::mouse,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub enum mouse_button {
    #[default]
    left = 0,
    right = 1,
    middle = 2,
    back = 3,
    forward = 4,
}

#[repr(C)]
pub struct button_option {
    pub kind: option_kind,
    pub button: mouse_button,
}

impl From<Option<MouseButton>> for button_option {
    fn from(button: Option<MouseButton>) -> Self {
        let Some(button) = button else {
            return Self {
                kind: option_kind::absent,
                button: mouse_button::default(),
            };
        };

        Self {
            kind: option_kind::given,
            button: match button {
                MouseButton::Left => mouse_button::left,
                MouseButton::Right => mouse_button::right,
                MouseButton::Middle => mouse_button::middle,
                MouseButton::Back => mouse_button::back,
                MouseButton::Forward => mouse_button::forward,
            },
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum wheel_mode {
    points = 0,
    lines = 1,
}

#[repr(C)]
pub struct wheel_event {
    pub position: point,
    pub page_position: point,
    pub delta: point,
    pub mode: wheel_mode,
    pub modifiers: modifiers,
}

impl From<&WheelEvent> for wheel_event {
    fn from(event: &WheelEvent) -> Self {
        let (delta, mode) = match event.delta {
            WheelDelta::Points(moved) => (moved.into(), wheel_mode::points),
            WheelDelta::Lines(moved) => (
                point {
                    x: moved.x,
                    y: moved.y,
                },
                wheel_mode::lines,
            ),
        };

        Self {
            position: event.position.into(),
            page_position: event.page_position.into(),
            delta,
            mode,
            modifiers: event.modifiers.into(),
        }
    }
}

#[repr(C)]
pub struct context_menu_event {
    pub position: point,
    pub page_position: point,
    pub modifiers: modifiers,
    pub pointer_kind: option_kind,
    pub pointer_type: pointer_type,
}

impl From<&ContextMenuEvent> for context_menu_event {
    fn from(event: &ContextMenuEvent) -> Self {
        let (pointer_kind, pointer) = match event.pointer_type {
            Some(given) => (option_kind::given, given.into()),
            None => (option_kind::absent, pointer_type::default()),
        };

        Self {
            position: event.position.into(),
            page_position: event.page_position.into(),
            modifiers: event.modifiers.into(),
            pointer_kind,
            pointer_type: pointer,
        }
    }
}

#[repr(C)]
pub struct file_drop_event {
    pub uris: *const string_view,
    pub uri_count: usize,
    pub mime_types: *const string_view,
    pub mime_type_count: usize,
    pub page_kind: option_kind,
    pub page_position: point,
}

fn hear_drop(listener: &closure, event: &FileDropEvent) {
    let uris = event
        .uris
        .iter()
        .map(|uri| string_view::from(uri.as_str()))
        .collect::<Vec<_>>();
    let mime_types = event
        .mime_types
        .iter()
        .map(|kind| string_view::from(kind.as_str()))
        .collect::<Vec<_>>();
    let (page_kind, page_position) = match event.page_position {
        Some(at) => (option_kind::given, at.into()),
        None => (option_kind::absent, point { x: 0.0, y: 0.0 }),
    };

    hear(
        listener,
        file_drop_event {
            uris: uris.as_ptr(),
            uri_count: uris.len(),
            mime_types: mime_types.as_ptr(),
            mime_type_count: mime_types.len(),
            page_kind,
            page_position,
        },
    )
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum touch_phase {
    start = 0,
    moved = 1,
    end = 2,
    cancel = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct touch_point {
    pub id: u32,
    pub page: point,
    pub location: point,
    pub changed: bool,
    pub pointer_type: pointer_type,
    pub pressure: f32,
    pub tilt_x: f32,
    pub tilt_y: f32,
}

impl From<&TouchPoint> for touch_point {
    fn from(finger: &TouchPoint) -> Self {
        Self {
            id: finger.id,
            page: finger.page.into(),
            location: finger.location.into(),
            changed: finger.changed,
            pointer_type: finger.pointer_type.into(),
            pressure: finger.pressure,
            tilt_x: finger.tilt_x,
            tilt_y: finger.tilt_y,
        }
    }
}

#[repr(C)]
pub struct touch_event {
    pub phase: touch_phase,
    pub timestamp: f64,
    pub points: *const touch_point,
    pub count: usize,
    pub modifiers: modifiers,
}

const fingers_on_the_stack: usize = 10;

fn hear_touch(listener: &closure, event: &TouchEvent) {
    let phase = match event.phase {
        TouchPhase::Start => touch_phase::start,
        TouchPhase::Move => touch_phase::moved,
        TouchPhase::End => touch_phase::end,
        TouchPhase::Cancel => touch_phase::cancel,
    };

    let mut few = [touch_point::default(); fingers_on_the_stack];
    let many: Vec<touch_point>;
    let points: &[touch_point] = if event.points.len() <= fingers_on_the_stack {
        for (into, finger) in few.iter_mut().zip(&event.points) {
            *into = finger.into();
        }
        &few[..event.points.len()]
    } else {
        many = event.points.iter().map(touch_point::from).collect();
        &many
    };

    hear(
        listener,
        touch_event {
            phase,
            timestamp: event.timestamp,
            points: points.as_ptr(),
            count: points.len(),
            modifiers: event.modifiers.into(),
        },
    )
}

#[repr(C)]
pub struct pan_event {
    pub cancelled: bool,
    pub origin: point,
    pub translation: point,
    pub velocity_x: f32,
    pub velocity_y: f32,
}

impl From<&PanEvent> for pan_event {
    fn from(event: &PanEvent) -> Self {
        Self {
            cancelled: event.cancelled,
            origin: event.origin.into(),
            translation: event.translation.into(),
            velocity_x: event.velocity_x,
            velocity_y: event.velocity_y,
        }
    }
}

#[repr(C)]
pub struct pan_gesture {
    pub position: point,
    pub origin: point,
    pub delta: point,
    pub vx: f32,
    pub vy: f32,
    pub active_touches: u32,
}

impl From<&PanGesture> for pan_gesture {
    fn from(gesture: &PanGesture) -> Self {
        Self {
            position: gesture.position.into(),
            origin: gesture.origin.into(),
            delta: gesture.delta.into(),
            vx: gesture.vx,
            vy: gesture.vy,
            active_touches: gesture.active_touches,
        }
    }
}

#[repr(C)]
pub struct responder_event {
    pub location: point,
    pub page: point,
    pub timestamp: f64,
    pub gesture: pan_gesture,
    pub modifiers: modifiers,
}

impl From<&ResponderEvent> for responder_event {
    fn from(event: &ResponderEvent) -> Self {
        Self {
            location: event.location.into(),
            page: event.page.into(),
            timestamp: event.timestamp,
            gesture: (&event.gesture).into(),
            modifiers: event.modifiers.into(),
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum responder_phase {
    grant = 0,
    reject = 1,
    start = 2,
    moved = 3,
    end = 4,
    release = 5,
    terminate = 6,
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum claim_phase {
    on_start = 0,
    on_move = 1,
}

#[repr(C)]
pub struct touch_claim {
    pub phase: claim_phase,
    pub capture: bool,
    pub block_native: bool,
}

impl From<touch_claim> for TouchClaim {
    fn from(given: touch_claim) -> Self {
        let claim = match given.phase {
            claim_phase::on_start => TouchClaim::on_start(),
            claim_phase::on_move => TouchClaim::on_move(),
        };
        let claim = match given.capture {
            true => claim.capture(),
            false => claim,
        };

        claim.block_native(given.block_native)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct edge_insets {
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub left: f32,
}

fn edges_of(insets: edge_insets) -> Edges<Points> {
    Edges {
        top: Points(insets.top),
        right: Points(insets.right),
        bottom: Points(insets.bottom),
        left: Points(insets.left),
    }
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// mouse_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_mouse_move(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &MouseEvent| hear(&listener, mouse_event::from(event));
            Ok(every!(built, |made| made.on_mouse_move(heard)))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// mouse_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_mouse_up(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &MouseEvent| hear(&listener, mouse_event::from(event));
            Ok(every!(built, |made| made.on_mouse_up(heard)))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// wheel_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_wheel(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &WheelEvent| hear(&listener, wheel_event::from(event));
            interactive!(built, "on_wheel", |made| made.on_wheel(heard))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// context_menu_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_context_menu(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard =
                move |event: &ContextMenuEvent| hear(&listener, context_menu_event::from(event));
            Ok(every!(built, |made| made.on_context_menu(heard)))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// file_drop_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_file_drop(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &FileDropEvent| hear_drop(&listener, event);
            Ok(every!(built, |made| made.on_file_drop(heard)))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// touch_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_touch(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &TouchEvent| hear_touch(&listener, event);
            interactive!(built, "on_touch", |made| made.on_touch(heard))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// pan_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_pan_start(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &PanEvent| hear(&listener, pan_event::from(event));
            interactive!(built, "on_pan_start", |made| made.on_pan_start(heard))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// pan_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_pan_end(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &PanEvent| hear(&listener, pan_event::from(event));
            interactive!(built, "on_pan_end", |made| made.on_pan_end(heard))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// responder_event`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_on_responder(
    failure: sink,
    element: *mut el_box,
    phase: responder_phase,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |event: &ResponderEvent| hear(&listener, responder_event::from(event));
            match phase {
                responder_phase::grant => {
                    interactive!(built, "on_responder_grant", |made| made
                        .on_responder_grant(heard))
                }
                responder_phase::reject => {
                    interactive!(built, "on_responder_reject", |made| made
                        .on_responder_reject(heard))
                }
                responder_phase::start => {
                    interactive!(built, "on_responder_start", |made| made
                        .on_responder_start(heard))
                }
                responder_phase::moved => {
                    interactive!(built, "on_responder_move", |made| made
                        .on_responder_move(heard))
                }
                responder_phase::end => {
                    interactive!(built, "on_responder_end", |made| made
                        .on_responder_end(heard))
                }
                responder_phase::release => {
                    interactive!(built, "on_responder_release", |made| made
                        .on_responder_release(heard))
                }
                responder_phase::terminate => {
                    interactive!(built, "on_responder_terminate", |made| made
                        .on_responder_terminate(heard))
                }
            }
        })
    })
}

/// # Safety
/// `element` is null or a live element.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_claim_touches(
    failure: sink,
    element: *mut el_box,
    claim: touch_claim,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let claim = TouchClaim::from(claim);

    guard(failure, || {
        element
            .ok_or(empty)?
            .change(|built| interactive!(built, "claim_touches", |made| made.claim_touches(claim)))
    })
}

/// # Safety
/// `element` is null or a live element.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_keep_touches(
    failure: sink,
    element: *mut el_box,
    keep: bool,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element
            .ok_or(empty)?
            .change(|built| interactive!(built, "keep_touches", |made| made.keep_touches(keep)))
    })
}

/// # Safety
/// `element` is null or a live element, and `insets` reads a `*mut edge_insets`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_hit_slop(
    failure: sink,
    element: *mut el_box,
    insets: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = insets.reactive_into(read_value::<edge_insets>, edges_of)?;
        element.ok_or(empty)?.change(|built| match built {
            el::button(made) => Ok(el::button(made.hit_slop(value))),
            el::switch(made) => Ok(el::switch(made.hit_slop(value))),
            el::checkbox(made) => Ok(el::checkbox(made.hit_slop(value))),
            el::slider(_) | el::progress(_) => Err(refused("hit_slop")),
            other => interactive!(other, "hit_slop", |made| made.hit_slop(value)),
        })
    })
}
