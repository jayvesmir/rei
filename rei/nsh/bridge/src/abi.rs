use std::{
    cell::Cell,
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind},
};

const message_limit: usize = 8192;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct string_view {
    pub data: *const u8,
    pub size: usize,
}

impl string_view {
    pub unsafe fn read(self) -> String {
        if self.size == 0 {
            return String::new();
        }

        let bytes = unsafe { std::slice::from_raw_parts(self.data, self.size) };
        String::from_utf8_lossy(bytes).into_owned()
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
    pub unsafe fn call(&self, arg: *mut c_void) {
        depth.set(depth.get() + 1);
        let failed = unsafe { (self.m_call)(self.m_data, arg) } != 0;
        depth.set(depth.get() - 1);

        if failed {
            std::panic::panic_any(reported.take().unwrap_or_default());
        }
    }
}

impl Drop for closure {
    fn drop(&mut self) {
        unsafe { (self.m_drop)(self.m_data) }
    }
}

thread_local! {
    pub static depth: Cell<u32> = const { Cell::new(0) };
    static reported: Cell<Option<String>> = const { Cell::new(None) };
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
    disposed = 4,
    off_engine_thread = 5,
    on_engine_thread = 6,
    empty_element = 8,
    invalid_style = 9,
    failed = 11,
    step = 12,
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

/// # Safety
/// `text` views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_fail(text: string_view) {
    reported.set(Some(unsafe { text.read() }));
}
