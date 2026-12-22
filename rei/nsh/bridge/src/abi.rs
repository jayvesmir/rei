#[cfg(panic = "abort")]
use std::cell::RefCell;
#[cfg(any(panic = "unwind", not(target_arch = "wasm32")))]
use std::sync::Once;
use std::{
    cell::Cell,
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind},
    rc::Rc,
};

use nsh_core::element::Reactive;

const message_limit: usize = 8192;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct string_view {
    pub data: *const u8,
    pub size: usize,
}

impl string_view {
    pub unsafe fn bytes<'a>(self) -> &'a [u8] {
        if self.size == 0 {
            return &[];
        }

        unsafe { std::slice::from_raw_parts(self.data, self.size) }
    }

    pub unsafe fn read(self) -> String {
        String::from_utf8_lossy(unsafe { self.bytes() }).into_owned()
    }
}

impl From<&str> for string_view {
    fn from(text: &str) -> Self {
        Self {
            data: text.as_ptr(),
            size: text.len(),
        }
    }
}

#[repr(C)]
pub struct sink {
    pub data: *mut c_void,
    pub append: unsafe extern "C" fn(*mut c_void, string_view),
}

#[repr(C)]
pub struct closure {
    m_data: *mut c_void,
    m_call: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
    m_drop: unsafe extern "C" fn(*mut c_void),
}

impl closure {
    pub unsafe fn attempt(&self, arg: *mut c_void) -> Result<(), String> {
        depth.set(depth.get() + 1);
        let failed = unsafe { (self.m_call)(self.m_data, arg) } != 0;
        depth.set(depth.get() - 1);

        if failed {
            return Err(reported.take().unwrap_or_default());
        }

        Ok(())
    }

    pub unsafe fn call(&self, arg: *mut c_void) {
        if let Err(text) = unsafe { self.attempt(arg) } {
            failed(text);
        }
    }
}

#[cfg(panic = "unwind")]
pub fn failed(text: String) {
    raise(text)
}

#[cfg(panic = "abort")]
pub fn failed(text: String) {
    crate::app::uncaught("a callback", &text);
}

#[cfg(panic = "unwind")]
pub fn steady<T: Clone + Default + 'static>(
    read: impl Fn() -> Result<T, String> + 'static,
) -> impl Fn() -> T + 'static {
    move || read().unwrap_or_else(|text| raise(text))
}

#[cfg(panic = "abort")]
pub fn steady<T: Clone + Default + 'static>(
    read: impl Fn() -> Result<T, String> + 'static,
) -> impl Fn() -> T + 'static {
    let last = RefCell::new(None);
    move || match read() {
        Ok(made) => {
            last.replace(Some(made.clone()));
            made
        }
        Err(text) => {
            failed(text);
            last.borrow().clone().unwrap_or_default()
        }
    }
}

#[cfg(any(panic = "unwind", not(target_arch = "wasm32")))]
static quiet_hook: Once = Once::new();

#[cfg(any(panic = "unwind", not(target_arch = "wasm32")))]
pub fn install_hook() {
    quiet_hook.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let own = raising
                .try_with(|flag| flag.replace(false))
                .unwrap_or(false);
            if !own {
                rei_nsh_backend::restore();
                previous(info);
            }
        }));
    });
}

#[cfg(panic = "unwind")]
pub fn raise(text: String) -> ! {
    install_hook();
    raising.set(true);
    std::panic::panic_any(text)
}

impl Drop for closure {
    fn drop(&mut self) {
        unsafe { (self.m_drop)(self.m_data) }
    }
}

thread_local! {
    pub static depth: Cell<u32> = const { Cell::new(0) };
    static reported: Cell<Option<String>> = const { Cell::new(None) };
    #[cfg(any(panic = "unwind", not(target_arch = "wasm32")))]
    static raising: Cell<bool> = const { Cell::new(false) };
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum prop_kind {
    fixed = 0,
    bound = 1,
}

#[repr(C)]
pub struct prop {
    pub kind: prop_kind,
    pub read: closure,
}

impl prop {
    pub fn reactive<T: Clone + Default + 'static>(
        self,
        read: fn(&closure) -> Result<T, String>,
    ) -> Result<Reactive<T>, failure> {
        self.reactive_into(read, |value| value)
    }

    pub fn reactive_into<Read: Clone + Default + 'static, T: 'static>(
        self,
        read: fn(&closure) -> Result<Read, String>,
        convert: fn(Read) -> T,
    ) -> Result<Reactive<T>, failure> {
        match self.kind {
            prop_kind::fixed => read(&self.read)
                .map(|value| Reactive::Static(convert(value)))
                .map_err(|text| (status::failed, text)),
            prop_kind::bound => {
                let given = self.read;
                let current = steady(move || read(&given));
                Ok(Reactive::Bound(Rc::new(move || convert(current()))))
            }
        }
    }
}

pub fn read_value<T: Default>(read: &closure) -> Result<T, String> {
    let mut out = T::default();
    unsafe { read.attempt((&raw mut out).cast()) }.map(|()| out)
}

#[repr(C)]
pub struct borrowed {
    m_data: *mut c_void,
    m_call: unsafe extern "C" fn(*mut c_void, *mut c_void),
}

impl borrowed {
    pub unsafe fn call(&self, arg: *mut c_void) {
        unsafe { (self.m_call)(self.m_data, arg) }
    }
}

#[repr(i32)]
#[derive(Clone, Copy)]
pub enum status {
    no_backend = 1,
    not_main_thread = 2,
    platform = 3,
    disposed = 4,
    off_engine_thread = 5,
    on_engine_thread = 6,
    closed = 7,
    empty_element = 8,
    invalid_style = 9,
    failed = 11,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    step = 12,
    not_allowed = 13,
    network = 14,
    decode = 15,
    not_supported = 16,
    limit_exceeded = 17,
    unavailable = 18,
}

pub type failure = (status, String);

pub fn guard(failure: sink, run: impl FnOnce() -> Result<(), failure>) -> i32 {
    let (code, mut message) = match catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(())) => return 0,
        Ok(Err(failed)) => failed,
        Err(panic) => match panic.downcast::<String>() {
            Ok(text) => (status::failed, *text),
            Err(panic) => match panic.downcast_ref::<&str>() {
                Some(text) => (status::failed, (*text).to_owned()),
                None => (status::failed, "a panic".to_owned()),
            },
        },
    };

    message.truncate(message.floor_char_boundary(message_limit));
    let text = string_view {
        data: message.as_ptr(),
        size: message.len(),
    };
    unsafe { (failure.append)(failure.data, text) };

    code as i32
}

pub fn change<T>(
    made: *mut Option<T>,
    missing: &str,
    apply: impl FnOnce(T) -> Result<T, failure>,
) -> Result<(), failure> {
    let made = unsafe { made.as_mut() }.ok_or_else(|| (status::failed, missing.to_owned()))?;
    let built = made
        .take()
        .ok_or_else(|| (status::failed, missing.to_owned()))?;
    *made = Some(apply(built)?);
    Ok(())
}

/// # Safety
/// `text` views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_fail(text: string_view) {
    reported.set(Some(unsafe { text.read() }));
}
