use std::{
    cell::RefCell,
    ffi::c_void,
    hash::{DefaultHasher, Hash, Hasher},
    ptr::null_mut,
    rc::Rc,
};

use nsh_core::element::{Owner, Reactive};
use nsh_core::prelude::{ListAlignment, ListLayout, Points, Position, ViewableItems, virtual_list};

use crate::abi::{closure, failure, guard, prop, prop_kind, read_value, sink, status};
use crate::app::option_kind;
use crate::element::{
    el, el_box, empty, hand_out, handed_over, hear, hear_nothing, or_empty, refused,
};
use crate::flow::{failed_later, key, key_kind};
use crate::reactive::{engine_thread, find, handle, keep, node};

#[repr(C)]
pub struct list_row {
    pub at: handle,
    pub out: *mut *mut el_box,
}

#[derive(Clone, Copy, Hash)]
enum list_key {
    number(i64),
    text(u64),
}

type key_list = Rc<[list_key]>;

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum list_alignment {
    top = 0,
    bottom = 1,
}

#[repr(C)]
pub struct row_range {
    pub kind: option_kind,
    pub first: usize,
    pub last: usize,
}

impl From<Option<(usize, usize)>> for row_range {
    fn from(rows: Option<(usize, usize)>) -> Self {
        match rows {
            Some((first, last)) => Self {
                kind: option_kind::given,
                first,
                last,
            },
            None => Self {
                kind: option_kind::absent,
                first: 0,
                last: 0,
            },
        }
    }
}

#[repr(C)]
pub struct viewable_items {
    pub viewable: row_range,
    pub previous: row_range,
}

impl From<&ViewableItems> for viewable_items {
    fn from(items: &ViewableItems) -> Self {
        Self {
            viewable: items.viewable.into(),
            previous: items.previous.into(),
        }
    }
}

fn held<T: Clone + Default + 'static>(
    read: impl Fn() -> Result<T, String> + 'static,
) -> impl Fn() -> T + 'static {
    let last = RefCell::new(T::default());
    move || match read() {
        Ok(made) => {
            last.replace(made.clone());
            made
        }
        Err(text) => {
            failed_later(text);
            last.borrow().clone()
        }
    }
}

fn count_of(count: prop) -> Result<Reactive<usize>, failure> {
    match count.kind {
        prop_kind::fixed => read_value::<usize>(&count.read)
            .map(Reactive::Static)
            .map_err(|text| (status::failed, text)),
        prop_kind::bound => {
            let given = count.read;
            Ok(Reactive::Bound(Rc::new(held(move || {
                read_value::<usize>(&given)
            }))))
        }
    }
}

unsafe fn list_key_of(keyed: &key) -> list_key {
    match keyed.kind {
        key_kind::number => list_key::number(keyed.number),
        key_kind::text => {
            let mut hasher = DefaultHasher::new();
            String::from_utf8_lossy(unsafe { keyed.text.bytes() }).hash(&mut hasher);
            list_key::text(hasher.finish())
        }
    }
}

fn read_keys(keys: &closure) -> Result<key_list, String> {
    let mut listed: Option<key_list> = None;
    unsafe { keys.attempt((&raw mut listed).cast()) }.map(|()| listed.unwrap_or_default())
}

/// # Safety
/// `out` is writable, `count` reads a `*mut usize`, and `row` is a closure whose argument is a
/// `*mut list_row`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_virtual_list(
    failure: sink,
    out: *mut *mut el_box,
    count: prop,
    row: closure,
) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let count = count_of(count)?;
        let made = virtual_list(count, move |at: Position| {
            let mut shown: *mut el_box = null_mut();
            let mut given = list_row {
                at: keep(node::position(at, Owner::current())),
                out: &raw mut shown,
            };
            or_empty(unsafe { row.attempt((&raw mut given).cast()) }.map(|()| handed_over(shown)))
        });
        unsafe { hand_out(out, el::virtual_list(made)) };
        Ok(())
    })
}

fn position_of(kept: handle) -> Result<Position, failure> {
    let node::position(at, owner) = find(kept)? else {
        return Err((status::failed, "not a row's position".to_owned()));
    };
    if !owner.is_live() {
        return Err((status::disposed, String::new()));
    }

    Ok(at)
}

/// # Safety
/// Any handle may be given: it is checked before use. `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_position_index(
    failure: sink,
    kept: handle,
    out: *mut usize,
) -> i32 {
    guard(failure, || {
        let index = position_of(kept)?.index();
        unsafe { out.write(index) };
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is checked before use. `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_position_count(
    failure: sink,
    kept: handle,
    out: *mut usize,
) -> i32 {
    guard(failure, || {
        let count = position_of(kept)?.count();
        unsafe { out.write(count) };
        Ok(())
    })
}

/// # Safety
/// `element` is null or a live element, and `keys` is a closure whose argument is the key list it
/// hands its keys to through `rei_nsh_keys_put`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_virtual_list_keys(
    failure: sink,
    element: *mut el_box,
    keys: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::virtual_list(made) => {
                let current = held(move || read_keys(&keys));
                Ok(el::virtual_list(made.keys(move || {
                    let kept = current();
                    (0..kept.len()).map(move |at| kept[at])
                })))
            }
            _ => Err(refused("keys")),
        })
    })
}

/// # Safety
/// `keys` is null or the key list a `keys` closure was called with, `given` views `count` keys, and
/// a text key views its `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_keys_put(
    failure: sink,
    keys: *mut c_void,
    given: *const key,
    count: usize,
) -> i32 {
    let keys = unsafe { keys.cast::<Option<key_list>>().as_mut() };
    let given: &[key] = match count {
        0 => &[],
        _ => unsafe { std::slice::from_raw_parts(given, count) },
    };

    guard(failure, || {
        let keys = keys.ok_or_else(|| (status::failed, "no key list".to_owned()))?;
        let listed = given.iter().map(|keyed| unsafe { list_key_of(keyed) });
        *keys = Some(listed.collect());
        Ok(())
    })
}

/// # Safety
/// `element` is null or a live element.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_virtual_list_alignment(
    failure: sink,
    element: *mut el_box,
    alignment: list_alignment,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let alignment = match alignment {
        list_alignment::top => ListAlignment::Top,
        list_alignment::bottom => ListAlignment::Bottom,
    };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::virtual_list(made) => Ok(el::virtual_list(made.alignment(alignment))),
            _ => Err(refused("alignment")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `threshold` reads a `*mut f32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_virtual_list_follow_end(
    failure: sink,
    element: *mut el_box,
    threshold: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = threshold.reactive_into(read_value::<f32>, Points)?;
        element.ok_or(empty)?.change(|built| match built {
            el::virtual_list(made) => Ok(el::virtual_list(made.follow_end(value))),
            _ => Err(refused("follow_end")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `size` reads a `*mut f32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_virtual_list_estimated_item_size(
    failure: sink,
    element: *mut el_box,
    size: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = size.reactive_into(read_value::<f32>, Points)?;
        element.ok_or(empty)?.change(|built| match built {
            el::virtual_list(made) => Ok(el::virtual_list(made.estimated_item_size(value))),
            _ => Err(refused("estimated_item_size")),
        })
    })
}

#[derive(Clone, Copy)]
enum extra {
    header,
    footer,
    empty,
}

fn add_extra(
    element: Option<&mut el_box>,
    given: Option<Box<el_box>>,
    which: extra,
) -> Result<(), failure> {
    element
        .ok_or(empty)?
        .adopt(given, 2, |built, content| match (built, which) {
            (el::virtual_list(made), extra::header) => Ok(el::virtual_list(made.header(content))),
            (el::virtual_list(made), extra::footer) => Ok(el::virtual_list(made.footer(content))),
            (el::virtual_list(made), extra::empty) => Ok(el::virtual_list(made.empty(content))),
            (_, extra::header) => Err(refused("header")),
            (_, extra::footer) => Err(refused("footer")),
            (_, extra::empty) => Err(refused("empty")),
        })
}

/// # Safety
/// `element` is null or a live element, and `header` is null or an element whose ownership passes
/// here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_virtual_list_header(
    failure: sink,
    element: *mut el_box,
    header: *mut el_box,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let header = (!header.is_null()).then(|| unsafe { Box::from_raw(header) });

    guard(failure, || add_extra(element, header, extra::header))
}

/// # Safety
/// `element` is null or a live element, and `footer` is null or an element whose ownership passes
/// here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_virtual_list_footer(
    failure: sink,
    element: *mut el_box,
    footer: *mut el_box,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let footer = (!footer.is_null()).then(|| unsafe { Box::from_raw(footer) });

    guard(failure, || add_extra(element, footer, extra::footer))
}

/// # Safety
/// `element` is null or a live element, and `shown` is null or an element whose ownership passes
/// here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_virtual_list_empty(
    failure: sink,
    element: *mut el_box,
    shown: *mut el_box,
) -> i32 {
    let element = unsafe { element.as_mut() };
    let shown = (!shown.is_null()).then(|| unsafe { Box::from_raw(shown) });

    guard(failure, || add_extra(element, shown, extra::empty))
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_virtual_list_on_load_more(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::virtual_list(made) => Ok(el::virtual_list(
                made.on_load_more(move || hear_nothing(&listener)),
            )),
            _ => Err(refused("on_load_more")),
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// viewable_items`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_virtual_list_on_viewable_items_change(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::virtual_list(made) => Ok(el::virtual_list(made.on_viewable_items_change(
                move |items: &ViewableItems| hear(&listener, viewable_items::from(items)),
            ))),
            _ => Err(refused("on_viewable_items_change")),
        })
    })
}
