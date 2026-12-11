use nsh_base::{nav_page, nav_stack};
use nsh_core::element::{NavPage, NavStack};
use nsh_core::prelude::{IntoElement, ParentElement, SharedString, Styled};

use crate::abi::{closure, failure, guard, prop, read_value, sink, status};
use crate::element::{el_box, hear_nothing, read_text};
use crate::window::hand_region;

pub enum navigation {
    stack(NavStack),
    page(NavPage),
}

pub type navigation_box = Option<navigation>;

fn change(
    made: *mut navigation_box,
    apply: impl FnOnce(navigation) -> Result<navigation, failure>,
) -> Result<(), failure> {
    let made = unsafe { made.as_mut() }.ok_or((status::failed, "no navigation".to_owned()))?;
    let built = made
        .take()
        .ok_or((status::failed, "no navigation".to_owned()))?;
    *made = Some(apply(built)?);
    Ok(())
}

fn on_page(
    made: *mut navigation_box,
    call: &str,
    apply: impl FnOnce(NavPage) -> NavPage,
) -> Result<(), failure> {
    change(made, |built| match built {
        navigation::page(page) => Ok(navigation::page(apply(page))),
        navigation::stack(_) => Err((
            status::failed,
            format!("a navigation stack takes no `{call}`"),
        )),
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_navigation_new(
    failure: sink,
    out: *mut *mut navigation_box,
    page: bool,
) -> i32 {
    guard(failure, || {
        let made = if page {
            navigation::page(nav_page())
        } else {
            navigation::stack(nav_stack().flex_1())
        };
        unsafe { out.write(Box::into_raw(Box::new(Some(made)))) };
        Ok(())
    })
}

/// # Safety
/// `made` is null or a live stack or page, and `kid` is null or an element whose ownership passes
/// here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_navigation_child(
    failure: sink,
    made: *mut navigation_box,
    kid: *mut el_box,
) -> i32 {
    let kid = (!kid.is_null()).then(|| unsafe { Box::from_raw(kid) });

    guard(failure, || {
        let kid = kid
            .ok_or((status::empty_element, String::new()))?
            .give_away()?;
        change(made, |built| {
            Ok(match built {
                navigation::stack(stack) => navigation::stack(stack.child(kid)),
                navigation::page(page) => navigation::page(page.child(kid)),
            })
        })
    })
}

/// # Safety
/// `out` is writable, and `made` is null or a stack or page whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_navigation_element(
    failure: sink,
    out: *mut *mut el_box,
    made: *mut navigation_box,
) -> i32 {
    let made = (!made.is_null()).then(|| unsafe { Box::from_raw(made) });

    guard(failure, || {
        let built = made
            .and_then(|made| *made)
            .ok_or((status::failed, "no navigation".to_owned()))?;
        let element = match built {
            navigation::stack(stack) => stack.into_element(),
            navigation::page(page) => page.into_element(),
        };
        unsafe { hand_region(out, element) };
        Ok(())
    })
}

/// # Safety
/// `made` is null or a stack or page whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_navigation_free(made: *mut navigation_box) {
    if !made.is_null() {
        drop(unsafe { Box::from_raw(made) });
    }
}

/// # Safety
/// `made` is null or a live page, and `title` reads a `*mut std::string`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_nav_page_title(
    failure: sink,
    made: *mut navigation_box,
    title: prop,
) -> i32 {
    guard(failure, || {
        let value = title.reactive_into(read_text, SharedString::from)?;
        on_page(made, "title", |page| page.title(value))
    })
}

/// # Safety
/// `made` is null or a live page, and `visible` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_nav_page_header_back_visible(
    failure: sink,
    made: *mut navigation_box,
    visible: prop,
) -> i32 {
    guard(failure, || {
        let value = visible.reactive(read_value::<bool>)?;
        on_page(made, "header_back_visible", |page| {
            page.header_back_visible(value)
        })
    })
}

/// # Safety
/// `made` is null or a live page, and `pops` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_nav_page_pop_on_back(
    failure: sink,
    made: *mut navigation_box,
    pops: prop,
) -> i32 {
    guard(failure, || {
        let value = pops.reactive(read_value::<bool>)?;
        on_page(made, "pop_on_back", |page| page.pop_on_back(value))
    })
}

/// # Safety
/// `made` is null or a live page, and `listener` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_nav_page_on_dismiss(
    failure: sink,
    made: *mut navigation_box,
    listener: closure,
) -> i32 {
    guard(failure, || {
        on_page(made, "on_dismiss", |page| {
            page.on_dismiss(move || hear_nothing(&listener))
        })
    })
}
