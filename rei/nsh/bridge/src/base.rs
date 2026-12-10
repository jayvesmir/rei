use nsh_base::{SliderScale, SliderValue, button, checkbox, progress, slider, switch};
use nsh_core::element::SharedString;
use nsh_core::geometry::Axis;

use crate::abi::{closure, guard, prop, read_value, sink};
use crate::element::{el, el_box, empty, hand_out, hear, hear_nothing, read_text, refused};
use crate::reactive::engine_thread;

#[repr(i32)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub enum slider_kind {
    #[default]
    single = 0,
    range = 1,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct slider_ends {
    pub kind: slider_kind,
    pub start: f64,
    pub end: f64,
}

impl From<slider_ends> for SliderValue {
    fn from(given: slider_ends) -> Self {
        match given.kind {
            slider_kind::single => SliderValue::Single(given.start),
            slider_kind::range => SliderValue::Range(given.start, given.end),
        }
    }
}

impl From<SliderValue> for slider_ends {
    fn from(value: SliderValue) -> Self {
        match value {
            SliderValue::Single(single) => Self {
                kind: slider_kind::single,
                start: single,
                end: single,
            },
            SliderValue::Range(start, end) => Self {
                kind: slider_kind::range,
                start,
                end,
            },
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub enum scale {
    #[default]
    linear = 0,
    logarithmic = 1,
}

#[repr(i32)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub enum axis {
    #[default]
    horizontal = 0,
    vertical = 1,
}

fn read_text_prop(read: &closure) -> Result<Option<SharedString>, String> {
    read_text(read).map(|text| Some(SharedString::from(text)))
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_button(failure: sink, out: *mut *mut el_box) -> i32 {
    guard(failure, || {
        engine_thread()?;
        unsafe { hand_out(out, el::button(button())) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_switch(failure: sink, out: *mut *mut el_box) -> i32 {
    guard(failure, || {
        engine_thread()?;
        unsafe { hand_out(out, el::switch(switch())) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_checkbox(failure: sink, out: *mut *mut el_box) -> i32 {
    guard(failure, || {
        engine_thread()?;
        unsafe { hand_out(out, el::checkbox(checkbox())) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_slider(failure: sink, out: *mut *mut el_box) -> i32 {
    guard(failure, || {
        engine_thread()?;
        unsafe { hand_out(out, el::slider(slider())) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_progress(failure: sink, out: *mut *mut el_box) -> i32 {
    guard(failure, || {
        engine_thread()?;
        unsafe { hand_out(out, el::progress(progress())) };
        Ok(())
    })
}

/// # Safety
/// `element` is null or a live element, and `disabled` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_disabled(
    failure: sink,
    element: *mut el_box,
    disabled: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = disabled.reactive(read_value::<bool>)?;
        element.ok_or(empty)?.change(|built| match built {
            el::button(made) => Ok(el::button(made.disabled(value))),
            el::switch(made) => Ok(el::switch(made.disabled(value))),
            el::checkbox(made) => Ok(el::checkbox(made.disabled(value))),
            el::slider(made) => Ok(el::slider(made.disabled(value))),
            _ => Err(refused("disabled")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `label` reads a `*mut sink` it appends the label to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_accessibility_label(
    failure: sink,
    element: *mut el_box,
    label: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = label.reactive(read_text_prop)?;
        element.ok_or(empty)?.change(|built| match built {
            el::button(made) => Ok(el::button(made.accessibility_label(value))),
            el::switch(made) => Ok(el::switch(made.accessibility_label(value))),
            el::checkbox(made) => Ok(el::checkbox(made.accessibility_label(value))),
            el::slider(made) => Ok(el::slider(made.accessibility_label(value))),
            el::progress(made) => Ok(el::progress(made.accessibility_label(value))),
            _ => Err(refused("accessibility_label")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `checked` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_checked(
    failure: sink,
    element: *mut el_box,
    checked: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = checked.reactive(read_value::<bool>)?;
        element.ok_or(empty)?.change(|built| match built {
            el::switch(made) => Ok(el::switch(made.checked(value))),
            el::checkbox(made) => Ok(el::checkbox(made.checked(value))),
            _ => Err(refused("checked")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `indeterminate` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_indeterminate(
    failure: sink,
    element: *mut el_box,
    indeterminate: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = indeterminate.reactive(read_value::<bool>)?;
        element.ok_or(empty)?.change(|built| match built {
            el::checkbox(made) => Ok(el::checkbox(made.indeterminate(value))),
            el::progress(made) => Ok(el::progress(made.indeterminate(value))),
            _ => Err(refused("indeterminate")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `classes` reads a `*mut sink` it appends the classes
/// to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_track_class(
    failure: sink,
    element: *mut el_box,
    classes: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = classes.reactive(read_text_prop)?;
        element.ok_or(empty)?.change(|built| match built {
            el::switch(made) => Ok(el::switch(made.track_class(value))),
            el::slider(made) => Ok(el::slider(made.track_class(value))),
            el::progress(made) => Ok(el::progress(made.track_class(value))),
            _ => Err(refused("track_class")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `classes` reads a `*mut sink` it appends the classes
/// to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_thumb_class(
    failure: sink,
    element: *mut el_box,
    classes: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = classes.reactive(read_text_prop)?;
        element.ok_or(empty)?.change(|built| match built {
            el::switch(made) => Ok(el::switch(made.thumb_class(value))),
            el::slider(made) => Ok(el::slider(made.thumb_class(value))),
            _ => Err(refused("thumb_class")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `classes` reads a `*mut sink` it appends the classes
/// to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_indicator_class(
    failure: sink,
    element: *mut el_box,
    classes: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = classes.reactive(read_text_prop)?;
        element.ok_or(empty)?.change(|built| match built {
            el::checkbox(made) => Ok(el::checkbox(made.indicator_class(value))),
            el::slider(made) => Ok(el::slider(made.indicator_class(value))),
            el::progress(made) => Ok(el::progress(made.indicator_class(value))),
            _ => Err(refused("indicator_class")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_checked_on_change(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let heard = move |checked: &bool| hear(&listener, *checked);
            match built {
                el::switch(made) => Ok(el::switch(made.on_change(heard))),
                el::checkbox(made) => Ok(el::checkbox(made.on_change(heard))),
                _ => Err(refused("on_change")),
            }
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `selected` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_button_selected(
    failure: sink,
    element: *mut el_box,
    selected: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = selected.reactive(read_value::<bool>)?;
        element.ok_or(empty)?.change(|built| match built {
            el::button(made) => Ok(el::button(made.selected(value))),
            _ => Err(refused("selected")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_button_on_press(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::button(made) => Ok(el::button(made.on_press(move || hear_nothing(&listener)))),
            _ => Err(refused("on_press")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_button_on_press_down(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::button(made) => Ok(el::button(
                made.on_press_down(move || hear_nothing(&listener)),
            )),
            _ => Err(refused("on_press_down")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_button_on_press_up(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::button(made) => Ok(el::button(
                made.on_press_up(move || hear_nothing(&listener)),
            )),
            _ => Err(refused("on_press_up")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `mark` is null or an element whose ownership passes
/// here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_checkbox_indicator(
    failure: sink,
    element: *mut el_box,
    mark: *mut el_box,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let mark = (!mark.is_null()).then(|| unsafe { Box::from_raw(mark) });

    guard(failure, || {
        let mark = mark.ok_or(empty)?.give_away()?;
        element.ok_or(empty)?.change(|built| match built {
            el::checkbox(made) => Ok(el::checkbox(made.indicator(mark))),
            _ => Err(refused("indicator")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `value` reads a `*mut slider_ends`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_slider_value(
    failure: sink,
    element: *mut el_box,
    value: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let given = value.reactive_into(read_value::<slider_ends>, |ends| {
            Some(SliderValue::from(ends))
        })?;
        element.ok_or(empty)?.change(|built| match built {
            el::slider(made) => Ok(el::slider(made.value(given))),
            _ => Err(refused("value")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `value` reads a `*mut slider_ends`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_slider_default_value(
    failure: sink,
    element: *mut el_box,
    value: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let given = value.reactive_into(read_value::<slider_ends>, SliderValue::from)?;
        element.ok_or(empty)?.change(|built| match built {
            el::slider(made) => Ok(el::slider(made.default_value(given))),
            _ => Err(refused("default_value")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `min` reads a `*mut f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_slider_min(failure: sink, element: *mut el_box, min: prop) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = min.reactive(read_value::<f64>)?;
        element.ok_or(empty)?.change(|built| match built {
            el::slider(made) => Ok(el::slider(made.min(value))),
            _ => Err(refused("min")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `max` reads a `*mut f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_slider_max(failure: sink, element: *mut el_box, max: prop) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = max.reactive(read_value::<f64>)?;
        element.ok_or(empty)?.change(|built| match built {
            el::slider(made) => Ok(el::slider(made.max(value))),
            _ => Err(refused("max")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `step` reads a `*mut f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_slider_step(
    failure: sink,
    element: *mut el_box,
    step: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = step.reactive(read_value::<f64>)?;
        element.ok_or(empty)?.change(|built| match built {
            el::slider(made) => Ok(el::slider(made.step(value))),
            _ => Err(refused("step")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `given` reads a `*mut scale`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_slider_scale(
    failure: sink,
    element: *mut el_box,
    given: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = given.reactive_into(read_value::<scale>, |chosen| match chosen {
            scale::linear => SliderScale::Linear,
            scale::logarithmic => SliderScale::Logarithmic,
        })?;
        element.ok_or(empty)?.change(|built| match built {
            el::slider(made) => Ok(el::slider(made.scale(value))),
            _ => Err(refused("scale")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `given` reads a `*mut axis`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_slider_axis(
    failure: sink,
    element: *mut el_box,
    given: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = given.reactive_into(read_value::<axis>, |chosen| match chosen {
            axis::horizontal => Axis::Horizontal,
            axis::vertical => Axis::Vertical,
        })?;
        element.ok_or(empty)?.change(|built| match built {
            el::slider(made) => Ok(el::slider(made.axis(value))),
            _ => Err(refused("axis")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `label` reads a `*mut sink` it appends the label to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_slider_start_accessibility_label(
    failure: sink,
    element: *mut el_box,
    label: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = label.reactive(read_text_prop)?;
        element.ok_or(empty)?.change(|built| match built {
            el::slider(made) => Ok(el::slider(made.start_accessibility_label(value))),
            _ => Err(refused("start_accessibility_label")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `classes` reads a `*mut sink` it appends the classes
/// to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_slider_range_class(
    failure: sink,
    element: *mut el_box,
    classes: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = classes.reactive(read_text_prop)?;
        element.ok_or(empty)?.change(|built| match built {
            el::slider(made) => Ok(el::slider(made.range_class(value))),
            _ => Err(refused("range_class")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// slider_ends`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_slider_on_change(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::slider(made) => Ok(el::slider(made.on_change(move |value: &SliderValue| {
                hear(&listener, slider_ends::from(*value))
            }))),
            _ => Err(refused("on_change")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// slider_ends`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_slider_on_change_end(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::slider(made) => Ok(el::slider(made.on_change_end(
                move |value: &SliderValue| hear(&listener, slider_ends::from(*value)),
            ))),
            _ => Err(refused("on_change_end")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `value` reads a `*mut f32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_progress_value(
    failure: sink,
    element: *mut el_box,
    value: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let given = value.reactive(read_value::<f32>)?;
        element.ok_or(empty)?.change(|built| match built {
            el::progress(made) => Ok(el::progress(made.value(given))),
            _ => Err(refused("value")),
        })
    })
}
