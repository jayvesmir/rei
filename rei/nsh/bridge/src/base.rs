use std::ptr::null_mut;

use nsh_base::{
    SliderScale, SliderThumbContext, SliderValue, button, checkbox, progress, slider, switch,
};
use nsh_core::element::{
    Component, ComponentBuilder, IntoProp, Prop, Reactive, SharedString, Style,
};
use nsh_core::geometry::Axis;
use nsh_core::prelude::{Accessible, Interactive};

use crate::abi::{closure, guard, prop, read_value, sink, status};
use crate::element::{
    el, el_box, empty, hand_out, handed_over, hear, hear_nothing, interactive, or_empty, read_text,
    refused,
};
use crate::reactive::engine_thread;
use crate::style::styles_box;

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
            other => interactive!(other, "disabled", |made| made.disabled(value)),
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
            other => interactive!(other, "accessibility_label", |made| made
                .optional_label(value)),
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

/// # Safety
/// `element` is null or a live element, and `busy` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_button_busy(
    failure: sink,
    element: *mut el_box,
    busy: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = busy.reactive(read_value::<bool>)?;
        element.ok_or(empty)?.change(|built| match built {
            el::button(made) => Ok(el::button(made.busy(value))),
            _ => Err(refused("busy")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `has_popup` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_button_has_popup(
    failure: sink,
    element: *mut el_box,
    has_popup: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = has_popup.reactive(read_value::<bool>)?;
        element.ok_or(empty)?.change(|built| match built {
            el::button(made) => Ok(el::button(made.has_popup(value))),
            _ => Err(refused("has_popup")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `invalid` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_checkbox_invalid(
    failure: sink,
    element: *mut el_box,
    invalid: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = invalid.reactive(read_value::<bool>)?;
        element.ok_or(empty)?.change(|built| match built {
            el::checkbox(made) => Ok(el::checkbox(made.invalid(value))),
            _ => Err(refused("invalid")),
        })
    })
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum control_part {
    selected = 0,
    checked = 1,
    indeterminate = 2,
    track = 3,
    thumb = 4,
    indicator = 5,
    range = 6,
}

impl control_part {
    pub fn call(self) -> &'static str {
        match self {
            control_part::selected => "selected_style",
            control_part::checked => "checked_style",
            control_part::indeterminate => "indeterminate_style",
            control_part::track => "track_style",
            control_part::thumb => "thumb_style",
            control_part::indicator => "indicator_style",
            control_part::range => "range_style",
        }
    }
}

fn with_part_style<Control: ComponentBuilder>(
    mut made: Control,
    field: fn(&mut <Control::Component as Component>::Props) -> &mut Prop<Style>,
    style: Reactive<Style>,
) -> Control {
    *field(made.__element().__props_mut()) = Prop::from(IntoProp::into_prop(style));
    made
}

/// # Safety
/// `element` is null or a live element, and `styles` is null or a style object whose ownership
/// passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_part_style(
    failure: sink,
    element: *mut el_box,
    part: control_part,
    styles: *mut styles_box,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let styles = (!styles.is_null()).then(|| unsafe { Box::from_raw(styles) });

    guard(failure, || {
        let style = styles
            .ok_or((status::failed, "no style object".to_owned()))?
            .into_style();
        element.ok_or(empty)?.change(|built| match (built, part) {
            (el::button(made), control_part::selected) => Ok(el::button(with_part_style(
                made,
                |props| &mut props.selected_style,
                style,
            ))),
            (el::switch(made), control_part::checked) => Ok(el::switch(with_part_style(
                made,
                |props| &mut props.checked_style,
                style,
            ))),
            (el::switch(made), control_part::track) => Ok(el::switch(with_part_style(
                made,
                |props| &mut props.track_style,
                style,
            ))),
            (el::switch(made), control_part::thumb) => Ok(el::switch(with_part_style(
                made,
                |props| &mut props.thumb_style,
                style,
            ))),
            (el::checkbox(made), control_part::checked) => Ok(el::checkbox(with_part_style(
                made,
                |props| &mut props.checked_style,
                style,
            ))),
            (el::checkbox(made), control_part::indeterminate) => Ok(el::checkbox(with_part_style(
                made,
                |props| &mut props.indeterminate_style,
                style,
            ))),
            (el::checkbox(made), control_part::indicator) => Ok(el::checkbox(with_part_style(
                made,
                |props| &mut props.indicator_style,
                style,
            ))),
            (el::slider(made), control_part::track) => Ok(el::slider(with_part_style(
                made,
                |props| &mut props.track_style,
                style,
            ))),
            (el::slider(made), control_part::indicator) => Ok(el::slider(with_part_style(
                made,
                |props| &mut props.indicator_style,
                style,
            ))),
            (el::slider(made), control_part::range) => Ok(el::slider(with_part_style(
                made,
                |props| &mut props.range_style,
                style,
            ))),
            (el::slider(made), control_part::thumb) => Ok(el::slider(with_part_style(
                made,
                |props| &mut props.thumb_style,
                style,
            ))),
            (el::progress(made), control_part::track) => Ok(el::progress(with_part_style(
                made,
                |props| &mut props.track_style,
                style,
            ))),
            (el::progress(made), control_part::indicator) => Ok(el::progress(with_part_style(
                made,
                |props| &mut props.indicator_style,
                style,
            ))),
            (_, part) => Err(refused(part.call())),
        })
    })
}

#[repr(C)]
pub struct slider_thumb {
    pub start: bool,
}

#[repr(C)]
pub struct rendered_thumb {
    pub thumb: slider_thumb,
    pub out: *mut *mut el_box,
}

/// # Safety
/// `element` is null or a live element, and `render` is a closure whose argument is a `*mut
/// rendered_thumb` it hands an element to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_slider_render_thumb(
    failure: sink,
    element: *mut el_box,
    render: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::slider(made) => {
                let rendered = move |thumb: &SliderThumbContext| {
                    let mut shown: *mut el_box = null_mut();
                    let mut given = rendered_thumb {
                        thumb: slider_thumb { start: thumb.start },
                        out: &raw mut shown,
                    };
                    or_empty(
                        unsafe { render.attempt((&raw mut given).cast()) }
                            .map(|()| handed_over(shown)),
                    )
                };
                Ok(el::slider(made.render_thumb(rendered)))
            }
            _ => Err(refused("render_thumb")),
        })
    })
}
