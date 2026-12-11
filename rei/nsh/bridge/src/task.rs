use std::{
    cell::RefCell,
    ffi::c_void,
    future::Future,
    panic::{AssertUnwindSafe, catch_unwind},
    pin::Pin,
    ptr::null_mut,
    sync::atomic::{AtomicU32, Ordering},
    task::{Context, Poll, Waker},
    time::Duration,
};

use nsh_core::prelude::{Spawned, cleanup, next_frame, set_interval, set_timeout, spawn, timer};

use nsh_base::{AlertDialogInput, AlertDialogOptions, alert_dialog};

use crate::abi::{closure, depth, failure, guard, sink, status, string_view};
use crate::app::{option_kind, text_option, uncaught};
use crate::reactive::{engine_thread, handle};

struct slot<T> {
    generation: u32,
    value: Option<T>,
}

struct slab<T> {
    m_slots: Vec<slot<T>>,
    m_free: Vec<u32>,
}

static generations: AtomicU32 = AtomicU32::new(0);

impl<T> slab<T> {
    pub const fn new() -> Self {
        Self {
            m_slots: Vec::new(),
            m_free: Vec::new(),
        }
    }

    pub fn insert(&mut self, made: T) -> handle {
        let generation = generations.fetch_add(1, Ordering::Relaxed);
        let given = slot {
            generation,
            value: Some(made),
        };
        let index = match self.m_free.pop() {
            Some(index) => {
                self.m_slots[index as usize] = given;
                index
            }
            None => {
                self.m_slots.push(given);
                (self.m_slots.len() - 1) as u32
            }
        };

        handle { index, generation }
    }

    pub fn get_mut(&mut self, kept: handle) -> Option<&mut T> {
        self.m_slots
            .get_mut(kept.index as usize)
            .filter(|found| found.generation == kept.generation)?
            .value
            .as_mut()
    }

    pub fn take(&mut self, kept: handle) -> Option<T> {
        let found = self
            .m_slots
            .get_mut(kept.index as usize)
            .filter(|found| found.generation == kept.generation)?;
        let taken = found.value.take()?;

        self.m_free.push(kept.index);
        Some(taken)
    }
}

thread_local! {
    static spawned_tasks: RefCell<slab<Spawned<()>>> = const { RefCell::new(slab::new()) };
}

fn keep_task(made: Spawned<()>) -> handle {
    let kept = spawned_tasks.with(|table| table.borrow_mut().insert(made));
    cleanup(move || {
        let gone = spawned_tasks
            .try_with(|table| table.borrow_mut().take(kept))
            .ok()
            .flatten();
        drop(gone);
    });
    kept
}

fn taken_task(kept: handle) -> Result<Spawned<()>, failure> {
    let taken = spawned_tasks
        .try_with(|table| table.borrow_mut().take(kept))
        .ok()
        .flatten();

    match taken {
        Some(running) => Ok(running),
        None if depth.get() == 0 => Err((status::off_engine_thread, String::new())),
        None => Err((status::disposed, String::new())),
    }
}

fn ring(run: &closure) {
    if let Err(text) = unsafe { run.attempt(null_mut()) } {
        uncaught("a timer", &text);
    }
}

/// # Safety
/// `out` is writable, and `run` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_set_timeout(
    failure: sink,
    out: *mut handle,
    milliseconds: u64,
    run: closure,
) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let made = set_timeout(Duration::from_millis(milliseconds), move || ring(&run));
        unsafe { out.write(keep_task(made)) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable, and `run` is a closure that takes no argument.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_set_interval(
    failure: sink,
    out: *mut handle,
    milliseconds: u64,
    run: closure,
) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let made = set_interval(Duration::from_millis(milliseconds), move || ring(&run));
        unsafe { out.write(keep_task(made)) };
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's tasks before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_spawned_cancel(failure: sink, kept: handle) -> i32 {
    guard(failure, || {
        taken_task(kept)?.cancel();
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's tasks before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_spawned_detach(failure: sink, kept: handle) -> i32 {
    guard(failure, || {
        drop(taken_task(kept)?);
        Ok(())
    })
}

type waiting = Option<Pin<Box<dyn Future<Output = bool>>>>;

#[repr(C)]
pub struct task_step {
    pub waiting: *mut waiting,
    pub done: bool,
    pub abandoned: bool,
}

struct cpp_task {
    m_waiting: waiting,
    m_resume: closure,
}

impl Future for cpp_task {
    type Output = ();

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<()> {
        let this = self.get_mut();
        let mut answered = true;
        loop {
            if let Some(waited) = this.m_waiting.as_mut() {
                let Poll::Ready(given) = waited.as_mut().poll(context) else {
                    return Poll::Pending;
                };

                answered = given;
                this.m_waiting = None;
            }

            let mut step = task_step {
                waiting: &raw mut this.m_waiting,
                done: false,
                abandoned: !answered,
            };
            if let Err(text) = unsafe { this.m_resume.attempt((&raw mut step).cast()) } {
                uncaught("a task", &text);
                return Poll::Ready(());
            }
            if step.done || this.m_waiting.is_none() {
                return Poll::Ready(());
            }
        }
    }
}

/// # Safety
/// `out` is writable, and `resume` is a closure whose argument is a `*mut task_step` while it
/// runs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_spawn(failure: sink, out: *mut handle, resume: closure) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let made = spawn(cpp_task {
            m_waiting: None,
            m_resume: resume,
        });
        unsafe { out.write(keep_task(made)) };
        Ok(())
    })
}

unsafe fn wait_for(
    step: *mut task_step,
    waited: impl Future<Output = bool> + 'static,
) -> Result<(), failure> {
    engine_thread()?;
    let step = unsafe { step.as_mut() }.ok_or((status::failed, "no task step".to_owned()))?;
    unsafe { step.waiting.write(Some(Box::pin(waited))) };
    Ok(())
}

/// # Safety
/// `step` is null or the step a task's `resume` closure is running with.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_await_delay(
    failure: sink,
    step: *mut task_step,
    milliseconds: u64,
) -> i32 {
    let delay = Duration::from_millis(milliseconds);

    guard(failure, || unsafe {
        wait_for(step, async move {
            timer(delay).await;
            true
        })
    })
}

/// # Safety
/// `step` is null or the step a task's `resume` closure is running with.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_await_frame(failure: sink, step: *mut task_step) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let frame = next_frame();
        unsafe {
            wait_for(step, async move {
                frame.await;
                true
            })
        }
    })
}

#[derive(Default)]
struct pending_call {
    m_ended: Option<bool>,
    m_waker: Option<Waker>,
}

thread_local! {
    static pending_calls: RefCell<slab<pending_call>> = const { RefCell::new(slab::new()) };
}

fn end_call(kept: handle, answered: bool) -> Option<()> {
    let woken = pending_calls
        .try_with(|calls| {
            let mut calls = calls.borrow_mut();
            let call = calls.get_mut(kept).filter(|call| call.m_ended.is_none())?;
            call.m_ended = Some(answered);
            Some(call.m_waker.take())
        })
        .ok()
        .flatten()?;

    if let Some(woken) = woken {
        woken.wake();
    }
    Some(())
}

struct call_answer(handle);

impl Future for call_answer {
    type Output = bool;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<bool> {
        pending_calls.with(|calls| {
            let mut calls = calls.borrow_mut();
            let Some(call) = calls.get_mut(self.0) else {
                return Poll::Ready(false);
            };
            if let Some(answered) = call.m_ended {
                calls.take(self.0);
                return Poll::Ready(answered);
            }

            call.m_waker = Some(context.waker().clone());
            Poll::Pending
        })
    }
}

impl Drop for call_answer {
    fn drop(&mut self) {
        let gone = pending_calls
            .try_with(|calls| calls.borrow_mut().take(self.0))
            .ok()
            .flatten();
        drop(gone);
    }
}

/// # Safety
/// `step` is null or the step a task's `resume` closure is running with, and `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_await_call(
    failure: sink,
    step: *mut task_step,
    out: *mut handle,
) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let kept = pending_calls.with(|calls| calls.borrow_mut().insert(pending_call::default()));
        unsafe { wait_for(step, call_answer(kept)) }?;
        unsafe { out.write(kept) };
        Ok(())
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's calls before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_call_answer(failure: sink, call: handle) -> i32 {
    guard(failure, || {
        engine_thread()?;
        end_call(call, true).ok_or((status::disposed, String::new()))
    })
}

/// # Safety
/// Any handle may be given: it is looked up in this thread's calls before use.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_call_free(call: handle) {
    let _ = catch_unwind(AssertUnwindSafe(|| end_call(call, false)));
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum alert_role {
    regular = 0,
    cancel = 1,
    destructive = 2,
}

#[repr(C)]
pub struct alert_action {
    pub id: string_view,
    pub label: string_view,
    pub role: alert_role,
}

#[repr(C)]
pub struct alert_input {
    pub default_value: string_view,
    pub placeholder: text_option,
    pub select_text_on_focus: bool,
    pub required: bool,
}

#[repr(C)]
pub struct alert {
    pub title: text_option,
    pub description: text_option,
    pub actions: *const alert_action,
    pub count: usize,
    pub input_kind: option_kind,
    pub input: alert_input,
    pub sheet: bool,
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum alert_field {
    action = 0,
    value = 1,
}

#[repr(C)]
pub struct alert_sink {
    pub into: *mut c_void,
    pub write: unsafe extern "C" fn(*mut c_void, alert_field, string_view),
}

unsafe fn alert_options(given: &alert) -> Result<AlertDialogOptions, failure> {
    let input = match given.input_kind {
        option_kind::absent => None,
        option_kind::given => Some(&given.input),
    };

    if given.count == 0 || given.actions.is_null() {
        return Err((status::failed, "an alert dialog needs an action".to_owned()));
    }
    if given.sheet && input.is_some() {
        return Err((status::failed, "an action sheet takes no input".to_owned()));
    }

    let actions = unsafe { std::slice::from_raw_parts(given.actions, given.count) };
    let mut options = alert_dialog();
    if let Some(title) = unsafe { given.title.read() } {
        options = options.title(title);
    }
    if let Some(description) = unsafe { given.description.read() } {
        options = options.description(description);
    }
    for action in actions {
        let id = unsafe { action.id.read() };
        let label = unsafe { action.label.read() };
        options = match action.role {
            alert_role::regular => options.action(id, label),
            alert_role::cancel => options.cancel(id, label),
            alert_role::destructive => options.destructive(id, label),
        };
    }
    if let Some(input) = input {
        let mut field = AlertDialogInput::new()
            .default_value(unsafe { input.default_value.read() })
            .select_text_on_focus(input.select_text_on_focus)
            .required(input.required);
        if let Some(placeholder) = unsafe { input.placeholder.read() } {
            field = field.placeholder(placeholder);
        }
        options = options.input(field);
    }
    if given.sheet {
        options = options.action_sheet();
    }

    Ok(options)
}

/// # Safety
/// `step` is null or the step a task's `resume` closure is running with, `given` is a readable
/// alert whose texts and actions are readable during the call, and `answer` writes into storage
/// that lives while the task waits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_await_alert(
    failure: sink,
    step: *mut task_step,
    given: *const alert,
    answer: alert_sink,
) -> i32 {
    guard(failure, || {
        engine_thread()?;
        let given = unsafe { given.as_ref() }.ok_or((status::failed, "no alert".to_owned()))?;
        let shown = unsafe { alert_options(given) }?.show();

        unsafe {
            wait_for(step, async move {
                let Ok(result) = shown.await else {
                    return false;
                };

                let fields = [
                    (alert_field::action, result.action),
                    (alert_field::value, result.value),
                ];
                for (field, text) in fields {
                    if let Some(text) = text {
                        (answer.write)(answer.into, field, string_view::from(text.as_ref()));
                    }
                }
                true
            })
        }
    })
}
