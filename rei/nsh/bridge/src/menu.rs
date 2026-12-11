use nsh_core::desktop::{MenuRole, Shortcut};
use nsh_core::element::desktop::{MenuItem, set_application_menu};

use crate::abi::{closure, failure, guard, sink, status, string_view};
use crate::element::hear_nothing;
use crate::reactive::engine_thread;

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum menu_role {
    about = 0,
    hide = 1,
    hide_others = 2,
    show_all = 3,
    quit = 4,
    undo = 5,
    redo = 6,
    cut = 7,
    copy = 8,
    paste = 9,
    select_all = 10,
    minimize = 11,
    zoom = 12,
    toggle_full_screen = 13,
    close = 14,
}

pub type menu_box = Option<MenuItem>;

fn role_of(role: menu_role) -> MenuRole {
    match role {
        menu_role::about => MenuRole::About,
        menu_role::hide => MenuRole::Hide,
        menu_role::hide_others => MenuRole::HideOthers,
        menu_role::show_all => MenuRole::ShowAll,
        menu_role::quit => MenuRole::Quit,
        menu_role::undo => MenuRole::Undo,
        menu_role::redo => MenuRole::Redo,
        menu_role::cut => MenuRole::Cut,
        menu_role::copy => MenuRole::Copy,
        menu_role::paste => MenuRole::Paste,
        menu_role::select_all => MenuRole::SelectAll,
        menu_role::minimize => MenuRole::Minimize,
        menu_role::zoom => MenuRole::Zoom,
        menu_role::toggle_full_screen => MenuRole::ToggleFullScreen,
        menu_role::close => MenuRole::Close,
    }
}

fn change(made: *mut menu_box, apply: impl FnOnce(MenuItem) -> MenuItem) -> Result<(), failure> {
    let made = unsafe { made.as_mut() }.ok_or((status::failed, "no menu item".to_owned()))?;
    let built = made
        .take()
        .ok_or((status::failed, "no menu item".to_owned()))?;
    *made = Some(apply(built));
    Ok(())
}

unsafe fn hand_out(out: *mut *mut menu_box, made: MenuItem) {
    unsafe { out.write(Box::into_raw(Box::new(Some(made)))) };
}

unsafe fn taken(items: *const *mut menu_box, count: usize) -> Result<Vec<MenuItem>, failure> {
    let given: Vec<Box<menu_box>> = (0..count)
        .filter_map(|at| {
            let made = unsafe { items.add(at).read() };
            (!made.is_null()).then(|| unsafe { Box::from_raw(made) })
        })
        .collect();

    given
        .into_iter()
        .map(|made| made.ok_or((status::failed, "no menu item".to_owned())))
        .collect()
}

/// # Safety
/// `out` is writable, and `label` views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_menu_item_new(
    failure: sink,
    out: *mut *mut menu_box,
    label: string_view,
) -> i32 {
    let label = unsafe { label.read() };
    guard(failure, || {
        unsafe { hand_out(out, MenuItem::new(label)) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_menu_separator(failure: sink, out: *mut *mut menu_box) -> i32 {
    guard(failure, || {
        unsafe { hand_out(out, MenuItem::separator()) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_menu_role_item(
    failure: sink,
    out: *mut *mut menu_box,
    role: menu_role,
) -> i32 {
    guard(failure, || {
        unsafe { hand_out(out, MenuItem::role(role_of(role))) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable, `label` views `size` readable bytes, and `items` views `count` item pointers
/// whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_menu_submenu(
    failure: sink,
    out: *mut *mut menu_box,
    label: string_view,
    items: *const *mut menu_box,
    count: usize,
) -> i32 {
    let label = unsafe { label.read() };
    let items = unsafe { taken(items, count) };

    guard(failure, || {
        unsafe { hand_out(out, MenuItem::submenu(label, items?)) };
        Ok(())
    })
}

/// # Safety
/// `made` is null or a live item, and `keystroke` views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_menu_item_shortcut(
    failure: sink,
    made: *mut menu_box,
    keystroke: string_view,
) -> i32 {
    let keystroke = unsafe { keystroke.read() };

    guard(failure, || {
        Shortcut::parse(&keystroke, false).map_err(|refused| (status::failed, refused.0))?;
        change(made, |built| built.shortcut(&keystroke))
    })
}

/// # Safety
/// `made` is null or a live item.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_menu_item_disabled(
    failure: sink,
    made: *mut menu_box,
    disabled: bool,
) -> i32 {
    guard(failure, || change(made, |built| built.disabled(disabled)))
}

/// # Safety
/// `made` is null or a live item.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_menu_item_checked(
    failure: sink,
    made: *mut menu_box,
    checked: bool,
) -> i32 {
    guard(failure, || change(made, |built| built.checked(checked)))
}

/// # Safety
/// `made` is null or a live item, and `listener` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_menu_item_on_select(
    failure: sink,
    made: *mut menu_box,
    listener: closure,
) -> i32 {
    guard(failure, || {
        change(made, |built| {
            built.on_select(move || hear_nothing(&listener))
        })
    })
}

/// # Safety
/// `made` is null or an item whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_menu_item_free(made: *mut menu_box) {
    if !made.is_null() {
        drop(unsafe { Box::from_raw(made) });
    }
}

/// # Safety
/// `items` views `count` item pointers whose ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_set_application_menu(
    failure: sink,
    items: *const *mut menu_box,
    count: usize,
) -> i32 {
    let items = unsafe { taken(items, count) };

    guard(failure, || {
        engine_thread()?;
        set_application_menu(items?);
        Ok(())
    })
}
