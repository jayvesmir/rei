use nsh_core::element::{ComponentBuilder, SharedString};
use nsh_core::prelude::{Accessible, Interactive};
use nsh_core::{
    AccessibilityCurrent, AccessibilityRole, AccessibilityState, AccessibilityValue, Checked,
};

use crate::abi::{closure, guard, prop, read_value, sink, string_view};
use crate::app::option_kind;
use crate::element::{el, el_box, empty, every, interactive, read_text};

const roles: [AccessibilityRole; 47] = [
    AccessibilityRole::None,
    AccessibilityRole::Button,
    AccessibilityRole::Link,
    AccessibilityRole::Search,
    AccessibilityRole::Textbox,
    AccessibilityRole::Image,
    AccessibilityRole::ImageButton,
    AccessibilityRole::KeyboardKey,
    AccessibilityRole::Text,
    AccessibilityRole::Adjustable,
    AccessibilityRole::Header,
    AccessibilityRole::Summary,
    AccessibilityRole::Alert,
    AccessibilityRole::Checkbox,
    AccessibilityRole::Combobox,
    AccessibilityRole::Menu,
    AccessibilityRole::Menubar,
    AccessibilityRole::Menuitem,
    AccessibilityRole::Progressbar,
    AccessibilityRole::Radio,
    AccessibilityRole::Radiogroup,
    AccessibilityRole::Scrollbar,
    AccessibilityRole::Spinbutton,
    AccessibilityRole::Switch,
    AccessibilityRole::Tab,
    AccessibilityRole::Tablist,
    AccessibilityRole::Timer,
    AccessibilityRole::Toolbar,
    AccessibilityRole::List,
    AccessibilityRole::Grid,
    AccessibilityRole::Table,
    AccessibilityRole::Row,
    AccessibilityRole::Cell,
    AccessibilityRole::ColumnHeader,
    AccessibilityRole::RowGroup,
    AccessibilityRole::Listbox,
    AccessibilityRole::Option,
    AccessibilityRole::Group,
    AccessibilityRole::Region,
    AccessibilityRole::Navigation,
    AccessibilityRole::Tree,
    AccessibilityRole::TreeItem,
    AccessibilityRole::MenuItemCheckbox,
    AccessibilityRole::MenuItemRadio,
    AccessibilityRole::Dialog,
    AccessibilityRole::AlertDialog,
    AccessibilityRole::TabPanel,
];

fn role_of(index: i32) -> AccessibilityRole {
    usize::try_from(index)
        .ok()
        .and_then(|at| roles.get(at))
        .copied()
        .unwrap_or_default()
}

#[cfg(not(target_arch = "wasm32"))]
pub fn role_index(role: AccessibilityRole) -> i32 {
    roles.iter().position(|each| *each == role).unwrap_or(0) as i32
}

#[repr(i32)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub enum tristate {
    #[default]
    off = 0,
    on = 1,
    mixed = 2,
}

impl From<tristate> for Checked {
    fn from(given: tristate) -> Self {
        match given {
            tristate::off => Checked::False,
            tristate::on => Checked::True,
            tristate::mixed => Checked::Mixed,
        }
    }
}

impl From<Checked> for tristate {
    fn from(given: Checked) -> Self {
        match given {
            Checked::False => tristate::off,
            Checked::True => tristate::on,
            Checked::Mixed => tristate::mixed,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub enum current {
    #[default]
    item = 0,
    page = 1,
    step = 2,
    location = 3,
    date = 4,
    time = 5,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct accessibility_state {
    pub disabled: bool,
    pub selected: bool,
    pub busy: bool,
    pub has_popup: bool,
    pub invalid: bool,
    pub checked_kind: option_kind,
    pub checked: tristate,
    pub expanded_kind: option_kind,
    pub expanded: bool,
    pub pressed_kind: option_kind,
    pub pressed: tristate,
    pub current_kind: option_kind,
    pub current: current,
}

impl From<accessibility_state> for AccessibilityState {
    fn from(given: accessibility_state) -> Self {
        Self {
            disabled: given.disabled,
            selected: given.selected,
            checked: given.checked_kind.then(given.checked.into()),
            busy: given.busy,
            expanded: given.expanded_kind.then(given.expanded),
            pressed: given.pressed_kind.then(given.pressed.into()),
            current: given.current_kind.then(match given.current {
                current::item => AccessibilityCurrent::True,
                current::page => AccessibilityCurrent::Page,
                current::step => AccessibilityCurrent::Step,
                current::location => AccessibilityCurrent::Location,
                current::date => AccessibilityCurrent::Date,
                current::time => AccessibilityCurrent::Time,
            }),
            has_popup: given.has_popup,
            invalid: given.invalid,
        }
    }
}

impl From<AccessibilityState> for accessibility_state {
    fn from(seen: AccessibilityState) -> Self {
        Self {
            disabled: seen.disabled,
            selected: seen.selected,
            busy: seen.busy,
            has_popup: seen.has_popup,
            invalid: seen.invalid,
            checked_kind: option_kind::of(&seen.checked),
            checked: seen.checked.map(tristate::from).unwrap_or_default(),
            expanded_kind: option_kind::of(&seen.expanded),
            expanded: seen.expanded.unwrap_or_default(),
            pressed_kind: option_kind::of(&seen.pressed),
            pressed: seen.pressed.map(tristate::from).unwrap_or_default(),
            current_kind: option_kind::of(&seen.current),
            current: match seen.current {
                None | Some(AccessibilityCurrent::True) => current::item,
                Some(AccessibilityCurrent::Page) => current::page,
                Some(AccessibilityCurrent::Step) => current::step,
                Some(AccessibilityCurrent::Location) => current::location,
                Some(AccessibilityCurrent::Date) => current::date,
                Some(AccessibilityCurrent::Time) => current::time,
            },
        }
    }
}

#[repr(C)]
pub struct accessibility_value {
    pub kind: option_kind,
    pub min_kind: option_kind,
    pub min: f32,
    pub max_kind: option_kind,
    pub max: f32,
    pub now_kind: option_kind,
    pub now: f32,
    pub text_kind: option_kind,
    pub text: string_view,
}

fn read_shared(read: &closure) -> Result<SharedString, String> {
    read_text(read).map(SharedString::from)
}

fn read_optional(read: &closure) -> Result<Option<SharedString>, String> {
    read_shared(read).map(Some)
}

/// # Safety
/// `element` is null or a live element, and `id` views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_test_id(
    failure: sink,
    element: *mut el_box,
    id: string_view,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let id = unsafe { id.read() };

    guard(failure, || {
        element
            .ok_or(empty)?
            .change(|built| Ok(every!(built, |made| made.test_id(&id))))
    })
}

/// # Safety
/// `element` is null or a live element, and `focusable` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_focusable(
    failure: sink,
    element: *mut el_box,
    focusable: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = focusable.reactive(read_value::<bool>)?;
        element
            .ok_or(empty)?
            .change(|built| Ok(every!(built, |made| made.focusable(value))))
    })
}

/// # Safety
/// `element` is null or a live element, and `tip` is null or an element whose ownership passes
/// here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_tooltip(
    failure: sink,
    element: *mut el_box,
    tip: *mut el_box,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let tip = (!tip.is_null()).then(|| unsafe { Box::from_raw(tip) });

    guard(failure, || {
        let tip = tip.ok_or(empty)?.give_away()?;
        element
            .ok_or(empty)?
            .change(|built| Ok(every!(built, |made| made.tooltip(tip))))
    })
}

/// # Safety
/// `element` is null or a live element, and `description` reads a `*mut sink` it appends the
/// description to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_accessibility_description(
    failure: sink,
    element: *mut el_box,
    description: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = description.reactive(read_shared)?;
        element
            .ok_or(empty)?
            .change(|built| Ok(every!(built, |made| made.accessibility_description(value))))
    })
}

/// # Safety
/// `out` is the pointer a read of an accessibility value was called with, and `given` points to
/// a value whose text views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_accessibility_value_put(
    out: *mut Option<AccessibilityValue>,
    given: *const accessibility_value,
) {
    let given = unsafe { &*given };
    let value = given.kind.then(AccessibilityValue {
        min: given.min_kind.then(given.min),
        max: given.max_kind.then(given.max),
        now: given.now_kind.then(given.now),
        text: matches!(given.text_kind, option_kind::given)
            .then(|| unsafe { given.text.read() }.into()),
    });

    unsafe { *out = value };
}

/// # Safety
/// `element` is null or a live element, and `value` reads a pointer it hands to
/// `rei_nsh_accessibility_value_put`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_accessibility_value_of(
    failure: sink,
    element: *mut el_box,
    value: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = value.reactive(read_value::<Option<AccessibilityValue>>)?;
        element
            .ok_or(empty)?
            .change(|built| Ok(every!(built, |made| made.accessibility_value(value))))
    })
}

/// # Safety
/// `element` is null or a live element, and `accessible` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_accessible(
    failure: sink,
    element: *mut el_box,
    accessible: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = accessible.reactive(read_value::<bool>)?;
        element
            .ok_or(empty)?
            .change(|built| interactive!(built, "accessible", |made| made.accessible(value)))
    })
}

/// # Safety
/// `element` is null or a live element, and `hint` reads a `*mut sink` it appends the hint to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_accessibility_hint(
    failure: sink,
    element: *mut el_box,
    hint: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = hint.reactive(read_optional)?;
        element.ok_or(empty)?.change(|built| {
            interactive!(built, "accessibility_hint", |made| made
                .optional_hint(value))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `role` reads a `*mut i32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_accessibility_role_of(
    failure: sink,
    element: *mut el_box,
    role: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = role.reactive_into(read_value::<i32>, role_of)?;
        element
            .ok_or(empty)?
            .change(|built| interactive!(built, "accessibility_role", |made| made.role(value)))
    })
}

/// # Safety
/// `element` is null or a live element, and `state` reads a `*mut accessibility_state`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_accessibility_state_of(
    failure: sink,
    element: *mut el_box,
    state: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value =
            state.reactive_into(read_value::<accessibility_state>, AccessibilityState::from)?;
        element.ok_or(empty)?.change(|built| {
            interactive!(built, "accessibility_state", |made| made
                .accessibility_state(value))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `hidden` reads a `*mut bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_accessibility_hidden(
    failure: sink,
    element: *mut el_box,
    hidden: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = hidden.reactive(read_value::<bool>)?;
        element.ok_or(empty)?.change(|built| {
            interactive!(built, "accessibility_hidden", |made| made
                .accessibility_elements_hidden(value))
        })
    })
}
