use std::ffi::c_void;

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum target_kind {
    wayland = 0,
    x11 = 1,
    win32 = 2,
    metal = 3,
}

#[repr(i32)]
#[derive(Clone, Copy, PartialEq)]
#[allow(dead_code)]
pub enum layer {
    over_content = 0,
    under_content = 1,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct target {
    pub kind: target_kind,
    pub display: *mut c_void,
    pub surface: *mut c_void,
    pub window: u32,
}
