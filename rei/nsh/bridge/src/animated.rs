use std::mem::MaybeUninit;

use nsh_core::TransformKind;
use nsh_core::animation::Output;
use nsh_core::element::AnimationEnd;
use nsh_core::prelude::{
    AnimatedNode, AnimatedValue, Easing, Element, Extrapolate, Interpolation, Spring, Timing,
    animated_value, spawn,
};

use crate::abi::{closure, failure, guard, sink, status};
use crate::app::{hand_to, option_kind};
use crate::element::{el, el_box, empty, every};
use crate::reactive::{engine_thread, find, handle, keep, node};

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum easing_kind {
    linear = 0,
    ease_in = 1,
    ease_out = 2,
    ease_in_out = 3,
    bezier = 4,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct easing {
    pub kind: easing_kind,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl From<easing> for Easing {
    fn from(curve: easing) -> Self {
        match curve.kind {
            easing_kind::linear => Easing::Linear,
            easing_kind::ease_in => Easing::EaseIn,
            easing_kind::ease_out => Easing::EaseOut,
            easing_kind::ease_in_out => Easing::EaseInOut,
            easing_kind::bezier => Easing::Bezier(curve.x1, curve.y1, curve.x2, curve.y2),
        }
    }
}

#[repr(C)]
pub struct timing {
    pub duration_ms: i64,
    pub easing: easing,
    pub delay_ms: i64,
}

impl From<timing> for Timing {
    fn from(how: timing) -> Self {
        Timing {
            duration_ms: how.duration_ms as f32,
            easing: how.easing.into(),
            delay_ms: how.delay_ms as f32,
            frame_rate: None,
        }
    }
}

#[repr(C)]
pub struct spring {
    pub stiffness: f32,
    pub damping: f32,
    pub mass: f32,
    pub velocity_kind: option_kind,
    pub velocity: f32,
}

impl From<spring> for Spring {
    fn from(how: spring) -> Self {
        Spring {
            stiffness: how.stiffness,
            damping: how.damping,
            mass: how.mass,
            velocity: match how.velocity_kind {
                option_kind::absent => None,
                option_kind::given => Some(how.velocity),
            },
            frame_rate: None,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum extrapolate {
    extend = 0,
    clamp = 1,
    identity = 2,
}

impl From<extrapolate> for Extrapolate {
    fn from(side: extrapolate) -> Self {
        match side {
            extrapolate::extend => Extrapolate::Extend,
            extrapolate::clamp => Extrapolate::Clamp,
            extrapolate::identity => Extrapolate::Identity,
        }
    }
}

#[repr(C)]
pub struct interpolation {
    pub extrapolate_left: extrapolate,
    pub extrapolate_right: extrapolate,
    pub easing: easing,
}

impl From<interpolation> for Interpolation {
    fn from(how: interpolation) -> Self {
        Interpolation {
            extrapolate_left: how.extrapolate_left.into(),
            extrapolate_right: how.extrapolate_right.into(),
            easing: how.easing.into(),
        }
    }
}

#[repr(C)]
pub struct floats {
    pub data: *const f32,
    pub size: usize,
}

impl floats {
    pub unsafe fn read(&self) -> Vec<f32> {
        if self.size == 0 {
            return Vec::new();
        }

        unsafe { std::slice::from_raw_parts(self.data, self.size) }.to_vec()
    }
}

#[repr(C)]
pub struct ended {
    pub kind: option_kind,
    pub listener: MaybeUninit<closure>,
}

impl ended {
    pub unsafe fn take(self) -> Option<closure> {
        match self.kind {
            option_kind::absent => None,
            option_kind::given => Some(unsafe { self.listener.assume_init() }),
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum transform_kind {
    translate_x = 0,
    translate_y = 1,
    scale = 2,
    scale_x = 3,
    scale_y = 4,
    rotate = 5,
    rotate_x = 6,
    rotate_y = 7,
    skew_x = 8,
    skew_y = 9,
    perspective = 10,
}

impl From<transform_kind> for TransformKind {
    fn from(kind: transform_kind) -> Self {
        match kind {
            transform_kind::translate_x => TransformKind::TranslateX,
            transform_kind::translate_y => TransformKind::TranslateY,
            transform_kind::scale => TransformKind::Scale,
            transform_kind::scale_x => TransformKind::ScaleX,
            transform_kind::scale_y => TransformKind::ScaleY,
            transform_kind::rotate => TransformKind::Rotate,
            transform_kind::rotate_x => TransformKind::RotateX,
            transform_kind::rotate_y => TransformKind::RotateY,
            transform_kind::skew_x => TransformKind::SkewX,
            transform_kind::skew_y => TransformKind::SkewY,
            transform_kind::perspective => TransformKind::Perspective,
        }
    }
}

fn value_of(kept: handle) -> Result<AnimatedValue, failure> {
    match find(kept)? {
        node::animated(value) => Ok(value),
        _ => Err((status::failed, "not an animated value".to_owned())),
    }
}

fn node_of(kept: handle) -> Result<AnimatedNode, failure> {
    match find(kept)? {
        node::animated(value) => Ok(*value.node()),
        node::derived(made) => Ok(made),
        _ => Err((status::failed, "not an animated value or node".to_owned())),
    }
}

fn follow(end: AnimationEnd, ended: Option<closure>) {
    if let Some(listener) = ended {
        spawn(async move {
            let finished: bool = end.await;
            hand_to(listener, "an animation's end", finished);
        });
    }
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_animated_value(
    failure: sink,
    out: *mut handle,
    value: f32,
) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let made = keep(node::animated(animated_value(value)));
        unsafe { out.write(made) };
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is checked before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_animated_set(failure: sink, kept: handle, value: f32) -> i32 {
    guard(failure, || {
        value_of(kept)?.set(value);
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is checked before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_animated_stop(failure: sink, kept: handle) -> i32 {
    guard(failure, || {
        value_of(kept)?.stop();
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is checked before use. A `given` `ended` holds a closure whose
/// argument is a `*mut bool`, and an `absent` one holds nothing that is read.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_animated_timing(
    failure: sink,
    kept: handle,
    target: f32,
    how: timing,
    ended: ended,
) -> i32 {
    let ended = unsafe { ended.take() };

    guard(failure, || {
        let end = value_of(kept)?.timing_with(target, how.into());
        follow(end, ended);
        Ok(())
    })
}

/// # Safety
/// As `rei_nsh_animated_timing`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_animated_spring(
    failure: sink,
    kept: handle,
    target: f32,
    how: spring,
    ended: ended,
) -> i32 {
    let ended = unsafe { ended.take() };

    guard(failure, || {
        let end = value_of(kept)?.spring(target, how.into());
        follow(end, ended);
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is checked before use. `reader` is a closure whose argument is a
/// `*mut f32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_animated_read(
    failure: sink,
    kept: handle,
    reader: closure,
) -> i32 {
    guard(failure, || {
        let answer = value_of(kept)?.value();
        spawn(async move {
            let now: f32 = answer.await;
            hand_to(reader, "an animated value's read", now);
        });
        Ok(())
    })
}

/// # Safety
/// `out` is writable, any handle may be given as `kept`: it is checked before use, and `input` and
/// `output` view their `size` readable numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_interpolate(
    failure: sink,
    out: *mut handle,
    kept: handle,
    input: floats,
    output: floats,
    how: interpolation,
) -> i32 {
    let input = unsafe { input.read() };
    let output = unsafe { output.read() };

    guard(failure, || {
        let made = node_of(kept)?.interpolate_with(&input, Output::Numbers(output), how.into());
        unsafe { out.write(keep(node::derived(made))) };
        Ok(())
    })
}

/// # Safety
/// `element` is null or a live element; any handle may be given as `kept`: it is checked before
/// use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_bind_opacity(
    failure: sink,
    element: *mut el_box,
    kept: handle,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let element = element.ok_or(empty)?;
        let bound = node_of(kept)?;
        element.change(|built| Ok(every!(built, |made| made.bind_opacity(&bound))))
    })
}

/// # Safety
/// `element` is null or a live element; any handle may be given as `kept`: it is checked before
/// use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_bind_transform(
    failure: sink,
    element: *mut el_box,
    kind: transform_kind,
    kept: handle,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let kind = TransformKind::from(kind);

    guard(failure, || {
        let element = element.ok_or(empty)?;
        let bound = node_of(kept)?;
        element.change(|built| Ok(every!(built, |made| made.bind_transform(kind, &bound))))
    })
}
