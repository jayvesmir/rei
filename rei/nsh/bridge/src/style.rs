use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    rc::Rc,
};

use nsh_core::element::{IntoReactive, Reactive, Style};
use nsh_core::prelude::{Element, SharedString};
use nsh_core::{StyleDecl, StyleKey, StyleValue};

use crate::abi::{closure, failure, guard, sink, status, steady, string_view};
use crate::element::{el, el_box, empty, every, read_text};

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum style_kind {
    number = 0,
    text = 1,
}

#[repr(C)]
pub struct style_value {
    pub kind: style_kind,
    pub number: f32,
    pub text: string_view,
}

pub enum style_part {
    fixed(StyleDecl),
    bound(StyleKey, closure),
}

impl style_part {
    pub fn current(&self) -> Result<Option<StyleDecl>, String> {
        match self {
            style_part::fixed(decl) => Ok(Some(decl.clone())),
            style_part::bound(key, read) => {
                let mut slot = style_slot::new(*key);
                unsafe { read.attempt((&raw mut slot).cast()) }.map(|()| slot.taken())
            }
        }
    }
}

fn style_of(parts: &[style_part]) -> Result<Style, String> {
    let decls = parts
        .iter()
        .map(style_part::current)
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Style::from_decls(decls.into_iter().flatten()))
}

pub struct style_slot {
    m_key: StyleKey,
    m_decl: Option<StyleDecl>,
}

impl style_slot {
    pub fn new(key: StyleKey) -> Self {
        Self {
            m_key: key,
            m_decl: None,
        }
    }

    pub unsafe fn put(&mut self, value: &style_value) -> Result<(), failure> {
        self.m_decl = Some(unsafe { declare(self.m_key, value) }?);
        Ok(())
    }

    pub fn taken(self) -> Option<StyleDecl> {
        self.m_decl
    }
}

fn key_of(name: &str) -> Result<StyleKey, failure> {
    StyleKey::parse(name)
        .ok_or_else(|| (status::invalid_style, format!("unknown style key `{name}`")))
}

unsafe fn declare(key: StyleKey, value: &style_value) -> Result<StyleDecl, failure> {
    let parsed = match value.kind {
        style_kind::number => key
            .parse_value(StyleValue::Number(value.number))
            .map_err(|_| format!("`{}` does not take {}", key.name(), value.number)),
        style_kind::text => {
            let given = unsafe { value.text.read() };
            key.parse_value(StyleValue::Str(&given))
                .map_err(|_| format!("`{}` does not take `{given}`", key.name()))
        }
    };

    let parsed = parsed.map_err(|text| (status::invalid_style, text))?;
    Ok(StyleDecl::Set(key, parsed))
}

fn with_style(built: el, style: impl IntoReactive<Style>) -> el {
    every!(built, |made| made.inline_style(style))
}

pub fn styled(built: el, parts: Vec<style_part>) -> el {
    if parts.is_empty() {
        return built;
    }
    if parts
        .iter()
        .all(|part| matches!(part, style_part::fixed(_)))
    {
        let fixed = parts.iter().filter_map(|part| match part {
            style_part::fixed(decl) => Some(decl.clone()),
            style_part::bound(..) => None,
        });
        return with_style(built, Style::from_decls(fixed));
    }

    with_style(built, steady(move || style_of(&parts)))
}

/// # Safety
/// `element` is null or a live element, and `classes` views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_tw(
    failure: sink,
    element: *mut el_box,
    classes: string_view,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let classes = unsafe { classes.read() };

    guard(failure, || {
        element
            .ok_or(empty)?
            .change(|built| Ok(every!(built, |made| made.app_class(classes))))
    })
}

/// # Safety
/// `element` is null or a live element, and `classes` is a closure whose argument is a `*mut sink` it
/// appends the class string to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_tw_bound(
    failure: sink,
    element: *mut el_box,
    classes: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| {
            let bound =
                steady(move || read_text(&classes).map(|text| Some(SharedString::from(text))));
            Ok(every!(built, |made| made.app_class(bound)))
        })
    })
}

/// # Safety
/// `element` is null or a live element, `key` views `size` readable bytes, and a text `value` views
/// its `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_style(
    failure: sink,
    element: *mut el_box,
    key: string_view,
    value: style_value,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let key = unsafe { key.read() };

    guard(failure, || {
        let element = element.ok_or(empty)?;
        let decl = unsafe { declare(key_of(&key)?, &value) }?;
        element.add_style(style_part::fixed(decl))
    })
}

/// # Safety
/// `element` is null or a live element, `key` views `size` readable bytes, and `value` is a closure
/// whose argument is a `*mut style_slot` it hands to `rei_nsh_style_put`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_style_bound(
    failure: sink,
    element: *mut el_box,
    key: string_view,
    value: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let key = unsafe { key.read() };

    guard(failure, || {
        let element = element.ok_or(empty)?;
        element.add_style(style_part::bound(key_of(&key)?, value))
    })
}

/// # Safety
/// `slot` is null or the slot a bound style's closure was called with, and a text `value` views its
/// `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_style_put(
    failure: sink,
    slot: *mut style_slot,
    value: style_value,
) -> i32 {
    let slot = unsafe { slot.as_mut() };

    guard(failure, || {
        let slot = slot.ok_or((status::failed, "no style slot".to_owned()))?;
        unsafe { slot.put(&value) }
    })
}

pub struct styles_box {
    m_parts: Vec<style_part>,
}

impl styles_box {
    pub fn into_style(self) -> Reactive<Style> {
        if self
            .m_parts
            .iter()
            .all(|part| matches!(part, style_part::fixed(_)))
        {
            let fixed = self.m_parts.into_iter().filter_map(|part| match part {
                style_part::fixed(decl) => Some(decl),
                style_part::bound(..) => None,
            });
            return Reactive::Static(Style::from_decls(fixed));
        }

        let parts = self.m_parts;
        Reactive::Bound(Rc::new(steady(move || style_of(&parts))))
    }
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_styles_new(failure: sink, out: *mut *mut styles_box) -> i32 {
    guard(failure, || {
        let made = styles_box {
            m_parts: Vec::new(),
        };
        unsafe { out.write(Box::into_raw(Box::new(made))) };
        Ok(())
    })
}

/// # Safety
/// `styles` is null or a live style object, `key` views `size` readable bytes, and a text `value`
/// views its `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_styles_put(
    failure: sink,
    styles: *mut styles_box,
    key: string_view,
    value: style_value,
) -> i32 {
    let styles = unsafe { styles.as_mut() };
    let key = unsafe { key.read() };

    guard(failure, || {
        let styles = styles.ok_or((status::failed, "no style object".to_owned()))?;
        let decl = unsafe { declare(key_of(&key)?, &value) }?;
        styles.m_parts.push(style_part::fixed(decl));
        Ok(())
    })
}

/// # Safety
/// `styles` is null or a live style object, `key` views `size` readable bytes, and `value` is a
/// closure whose argument is a `*mut style_slot` it hands to `rei_nsh_style_put`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_styles_bound(
    failure: sink,
    styles: *mut styles_box,
    key: string_view,
    value: closure,
) -> i32 {
    let styles = unsafe { styles.as_mut() };
    let key = unsafe { key.read() };

    guard(failure, || {
        let styles = styles.ok_or((status::failed, "no style object".to_owned()))?;
        styles.m_parts.push(style_part::bound(key_of(&key)?, value));
        Ok(())
    })
}

/// # Safety
/// `styles` is null or a style object whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_styles_free(styles: *mut styles_box) {
    if !styles.is_null() {
        let styles = unsafe { Box::from_raw(styles) };
        let _ = catch_unwind(AssertUnwindSafe(move || drop(styles)));
    }
}
