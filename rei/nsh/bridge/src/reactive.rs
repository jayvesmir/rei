use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::c_void,
    ptr::null_mut,
    rc::Rc,
    sync::atomic::{AtomicU32, Ordering},
};

use nsh_core::element::{ElementRef, Reset};
use nsh_core::prelude::{
    AnimatedNode, AnimatedValue, Memo, Owner, Position, ReadSignal, Signal, SignalEquals, batch,
    cleanup, computed, effect, element_ref, global, provide_context, signal, signal_with,
    untracked, use_context,
};

use crate::abi::{borrowed, closure, depth, failure, guard, sink, status};
use crate::flow::each_item;

#[repr(C)]
pub struct value_vt {
    pub eq: Option<unsafe extern "C" fn(*const c_void, *const c_void) -> i32>,
    pub drop: unsafe extern "C" fn(*mut c_void),
}

pub struct cpp_value {
    m_pointer: *mut c_void,
    m_vtable: &'static value_vt,
}

impl cpp_value {
    pub unsafe fn new(pointer: *mut c_void, vtable: &'static value_vt) -> Self {
        Self {
            m_pointer: pointer,
            m_vtable: vtable,
        }
    }

    pub fn pointer(&self) -> *mut c_void {
        self.m_pointer
    }
}

impl PartialEq for cpp_value {
    fn eq(&self, other: &Self) -> bool {
        self.m_vtable
            .eq
            .is_some_and(|eq| unsafe { eq(self.m_pointer, other.m_pointer) } != 0)
    }
}

impl Drop for cpp_value {
    fn drop(&mut self) {
        unsafe { (self.m_vtable.drop)(self.m_pointer) }
    }
}

pub type shared_value = Rc<cpp_value>;

#[derive(Clone, Copy)]
pub enum node {
    signal(Signal<shared_value>),
    memo(Memo<shared_value>),
    item(ReadSignal<each_item>),
    index(ReadSignal<usize>),
    element(ElementRef, carrier),
    animated(AnimatedValue),
    derived(AnimatedNode),
    position(Position, Owner),
    reset(Reset, Owner),
}

#[derive(Clone, Copy, PartialEq)]
pub enum carrier {
    scroll,
    other,
    list,
}

enum seen {
    value(shared_value),
    index(usize),
}

fn seen_now(found: node) -> Option<seen> {
    match found {
        node::signal(source) => source.try_get().map(seen::value),
        node::memo(source) => source.try_get().map(seen::value),
        node::item(source) => source.try_get().map(|held| seen::value(held.value)),
        node::index(source) => source.try_get().map(seen::index),
        node::element(..) => None,
        node::animated(_) => None,
        node::derived(_) => None,
        node::position(..) => None,
        node::reset(..) => None,
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct handle {
    pub index: u32,
    pub generation: u32,
}

struct slot {
    pub generation: u32,
    pub node: Option<node>,
}

struct slab {
    m_slots: Vec<slot>,
    m_free: Vec<u32>,
}

static generations: AtomicU32 = AtomicU32::new(0);

impl slab {
    pub fn insert(&mut self, made: node) -> handle {
        let generation = generations.fetch_add(1, Ordering::Relaxed);
        let index = match self.m_free.pop() {
            Some(index) => {
                self.m_slots[index as usize] = slot {
                    generation,
                    node: Some(made),
                };
                index
            }
            None => {
                self.m_slots.push(slot {
                    generation,
                    node: Some(made),
                });
                (self.m_slots.len() - 1) as u32
            }
        };

        handle { index, generation }
    }

    pub fn find(&self, kept: handle) -> Option<node> {
        self.m_slots
            .get(kept.index as usize)
            .filter(|found| found.generation == kept.generation)
            .and_then(|found| found.node)
    }

    pub fn replace(&mut self, kept: handle, made: node) {
        if let Some(found) = self
            .m_slots
            .get_mut(kept.index as usize)
            .filter(|found| found.generation == kept.generation && found.node.is_some())
        {
            found.node = Some(made);
        }
    }

    pub fn free(&mut self, kept: handle) {
        let Some(found) = self.m_slots.get_mut(kept.index as usize) else {
            return;
        };
        if found.generation != kept.generation || found.node.is_none() {
            return;
        }

        found.node = None;
        self.m_free.push(kept.index);
    }
}

thread_local! {
    static nodes: RefCell<slab> = const {
        RefCell::new(slab {
            m_slots: Vec::new(),
            m_free: Vec::new(),
        })
    };
}

pub fn engine_thread() -> Result<(), failure> {
    if depth.get() == 0 {
        return Err((status::off_engine_thread, String::new()));
    }

    Ok(())
}

pub fn keep(made: node) -> handle {
    let kept = nodes.with(|table| table.borrow_mut().insert(made));
    cleanup(move || {
        let _ = nodes.try_with(|table| table.borrow_mut().free(kept));
    });
    kept
}

pub fn find(kept: handle) -> Result<node, failure> {
    engine_thread()?;
    nodes
        .with(|table| table.borrow().find(kept))
        .ok_or((status::disposed, String::new()))
}

fn read(kept: handle, reader: &borrowed, tracked: bool) -> Result<(), failure> {
    let found = find(kept)?;
    let current = match tracked {
        true => seen_now(found),
        false => untracked(|| seen_now(found)),
    };

    match current.ok_or((status::disposed, String::new()))? {
        seen::value(value) => unsafe { reader.call(value.pointer()) },
        seen::index(mut index) => unsafe { reader.call((&raw mut index).cast()) },
    }
    Ok(())
}

/// # Safety
/// `out` is writable, `value` is a value `vtable` drops, and `vtable` lives as long as the program.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_signal(
    failure: sink,
    out: *mut handle,
    value: *mut c_void,
    vtable: &'static value_vt,
) -> i32 {
    let made = unsafe { cpp_value::new(value, vtable) };

    guard(failure, || {
        engine_thread()?;
        let shared = Rc::new(made);
        let source = match vtable.eq {
            Some(_) => signal(shared),
            None => signal_with(shared, SignalEquals::Never),
        };
        unsafe { out.write(keep(node::signal(source))) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable, `compute` is a closure whose argument is a writable `*mut c_void` it sets to a
/// new value `vtable` drops, and `vtable` lives as long as the program.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_computed(
    failure: sink,
    out: *mut handle,
    compute: closure,
    vtable: &'static value_vt,
) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let source = computed(move || {
            let mut made: *mut c_void = null_mut();
            unsafe { compute.call((&raw mut made).cast()) };
            Rc::new(unsafe { cpp_value::new(made, vtable) })
        });
        unsafe { out.write(keep(node::memo(source))) };
        Ok(())
    })
}

/// # Safety
/// `reader` takes a pointer to the value and must not unwind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_read(failure: sink, kept: handle, reader: borrowed) -> i32 {
    guard(failure, || read(kept, &reader, true))
}

/// # Safety
/// `reader` takes a pointer to the value and must not unwind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_read_untracked(
    failure: sink,
    kept: handle,
    reader: borrowed,
) -> i32 {
    guard(failure, || read(kept, &reader, false))
}

/// # Safety
/// `value` is a value `vtable` drops, and `vtable` lives as long as the program.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_write(
    failure: sink,
    kept: handle,
    value: *mut c_void,
    vtable: &'static value_vt,
) -> i32 {
    let written = unsafe { cpp_value::new(value, vtable) };

    guard(failure, || {
        let node::signal(source) = find(kept)? else {
            return Err((status::failed, "only a signal is written".to_owned()));
        };
        if !source.try_set(Rc::new(written)) {
            return Err((status::disposed, String::new()));
        }

        Ok(())
    })
}

/// # Safety
/// `run` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_effect(failure: sink, run: closure) -> i32 {
    guard(failure, || {
        engine_thread()?;
        effect(move || unsafe { run.call(null_mut()) });
        Ok(())
    })
}

/// # Safety
/// `run` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_cleanup(failure: sink, run: closure) -> i32 {
    guard(failure, || {
        engine_thread()?;
        cleanup(move || unsafe { run.call(null_mut()) });
        Ok(())
    })
}

/// # Safety
/// `run` takes no argument and must not unwind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_batch(failure: sink, run: borrowed) -> i32 {
    guard(failure, || {
        engine_thread()?;
        batch(|| unsafe { run.call(null_mut()) });
        Ok(())
    })
}

/// # Safety
/// `run` takes no argument and must not unwind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_untracked(failure: sink, run: borrowed) -> i32 {
    guard(failure, || {
        engine_thread()?;
        untracked(|| unsafe { run.call(null_mut()) });
        Ok(())
    })
}

struct context_frame {
    pub key: *const c_void,
    pub value: shared_value,
    pub parent: Option<Rc<context_frame>>,
}

/// # Safety
/// `key` is the address that names the value's type, `value` is a value `vtable` drops, and
/// `vtable` lives as long as the program.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_provide_context(
    failure: sink,
    key: *const c_void,
    value: *mut c_void,
    vtable: &'static value_vt,
) -> i32 {
    let provided = unsafe { cpp_value::new(value, vtable) };

    guard(failure, || {
        engine_thread()?;
        let frame = context_frame {
            key,
            value: Rc::new(provided),
            parent: use_context::<Rc<context_frame>>(),
        };
        provide_context(Rc::new(frame));
        Ok(())
    })
}

/// # Safety
/// `key` is the address that names the value's type, and `reader` takes a pointer to the value and
/// must not unwind.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_use_context(
    failure: sink,
    key: *const c_void,
    reader: borrowed,
) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let mut frame = use_context::<Rc<context_frame>>();
        while let Some(at) = frame {
            if std::ptr::eq(at.key, key) {
                unsafe { reader.call(at.value.pointer()) };
                return Ok(());
            }
            frame = at.parent.clone();
        }

        Ok(())
    })
}

#[derive(Default)]
struct cpp_globals {
    m_kept: RefCell<HashMap<usize, handle>>,
}

/// # Safety
/// `out` and `present` are writable, and `key` is the address that names the value's type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_global(
    failure: sink,
    out: *mut handle,
    present: *mut bool,
    key: *const c_void,
) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let found = global::<cpp_globals>()
            .with_untracked(|all| all.m_kept.borrow().get(&key.addr()).copied());

        unsafe { present.write(found.is_some()) };
        if let Some(kept) = found {
            unsafe { out.write(kept) };
        }
        Ok(())
    })
}

/// # Safety
/// `out` is writable, `key` is the address that names the value's type and `rei_nsh_global` found
/// nothing for it, `value` is a value `vtable` drops, and `vtable` lives as long as the program.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_global_make(
    failure: sink,
    out: *mut handle,
    key: *const c_void,
    value: *mut c_void,
    vtable: &'static value_vt,
) -> i32 {
    let made = unsafe { cpp_value::new(value, vtable) };

    guard(failure, || {
        engine_thread()?;
        let source = Owner::detached().run(|| signal_with(Rc::new(made), SignalEquals::Never));
        let kept = nodes.with(|table| table.borrow_mut().insert(node::signal(source)));
        global::<cpp_globals>()
            .with_untracked(|all| all.m_kept.borrow_mut().insert(key.addr(), kept));

        unsafe { out.write(kept) };
        Ok(())
    })
}

pub fn carried_by(kept: handle, kind: carrier) -> Result<ElementRef, failure> {
    let node::element(made, _) = find(kept)? else {
        return Err((status::failed, "not an element reference".to_owned()));
    };

    nodes.with(|table| table.borrow_mut().replace(kept, node::element(made, kind)));
    Ok(made)
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_element_ref(failure: sink, out: *mut handle) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let made = keep(node::element(element_ref(), carrier::other));
        unsafe { out.write(made) };
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is checked before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_scroll_to_end(failure: sink, kept: handle, animated: bool) -> i32 {
    guard(failure, || {
        let node::element(made, kind) = find(kept)? else {
            return Err((status::failed, "not an element reference".to_owned()));
        };
        if made.node().is_none() {
            return Err((
                status::disposed,
                "no element on screen carries the reference".to_owned(),
            ));
        }
        if kind == carrier::other {
            return Err((
                status::failed,
                "the element carrying the reference is not a scroll".to_owned(),
            ));
        }

        made.scroll_to_end(animated);
        Ok(())
    })
}
