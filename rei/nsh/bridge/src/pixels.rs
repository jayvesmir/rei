use std::ffi::c_void;

use nsh_core::Size;
use nsh_core::element::ImageSrc;
use nsh_core::geometry::DevicePixels;
use nsh_core::prelude::image;

use crate::abi::{closure, guard, prop, sink, status};
use crate::element::{el, el_box, empty, hand_out, hear, refused};

#[repr(C)]
pub struct pixel_bytes {
    m_data: *const u8,
    m_size: usize,
    m_owner: *mut c_void,
    m_drop: unsafe extern "C" fn(*mut c_void),
}

unsafe impl Send for pixel_bytes {}
unsafe impl Sync for pixel_bytes {}

impl AsRef<[u8]> for pixel_bytes {
    fn as_ref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.m_data, self.m_size) }
    }
}

impl Drop for pixel_bytes {
    fn drop(&mut self) {
        unsafe { (self.m_drop)(self.m_owner) }
    }
}

pub struct pixels {
    m_source: ImageSrc,
}

/// # Safety
/// `out` is writable, and `bytes` views `size` readable bytes until its `drop` is called with its
/// `owner`, which happens once, on success or failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_pixels_make(
    failure: sink,
    out: *mut *mut pixels,
    width: u32,
    height: u32,
    bytes: pixel_bytes,
) -> i32 {
    guard(failure, || {
        let size = bytes.as_ref().len() as u64;
        let filled = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|count| count.checked_mul(4));
        if size == 0 || filled != Some(size) {
            return Err((
                status::failed,
                format!("{size} bytes do not fill a {width}x{height} RGBA picture"),
            ));
        }

        let made = pixels {
            m_source: ImageSrc::rgba(width, height, bytes),
        };
        unsafe { out.write(Box::into_raw(Box::new(made))) };
        Ok(())
    })
}

/// # Safety
/// `made` is null or came from `rei_nsh_pixels_make` and is not used after; any thread may free it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_pixels_free(made: *mut pixels) {
    if !made.is_null() {
        drop(unsafe { Box::from_raw(made) });
    }
}

#[repr(C)]
pub struct pixels_sink {
    m_data: *mut c_void,
    m_take: unsafe extern "C" fn(*mut c_void, *const pixels),
}

unsafe extern "C" fn take_pixels(data: *mut c_void, given: *const pixels) {
    let out = unsafe { &mut *data.cast::<Option<ImageSrc>>() };
    *out = unsafe { given.as_ref() }.map(|made| made.m_source.clone());
}

fn read_pixels(read: &closure) -> Result<Option<ImageSrc>, String> {
    let mut out = None;
    let mut into = pixels_sink {
        m_data: (&raw mut out).cast(),
        m_take: take_pixels,
    };
    unsafe { read.attempt((&raw mut into).cast()) }.map(|()| out)
}

/// # Safety
/// `out` is writable, and `source` reads a `*mut pixels_sink`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_image_pixels(
    failure: sink,
    out: *mut *mut el_box,
    source: prop,
) -> i32 {
    guard(failure, || {
        let source = source.reactive_into(read_pixels, |read: Option<ImageSrc>| {
            read.unwrap_or_else(|| ImageSrc::from(""))
        })?;
        unsafe { hand_out(out, el::image(image(source))) };
        Ok(())
    })
}

#[repr(C)]
pub struct pixel_size {
    pub width: i32,
    pub height: i32,
}

/// # Safety
/// `element` is null or a live element, and `listener` is a closure whose argument is a `*mut
/// pixel_size`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_image_on_load(
    failure: sink,
    element: *mut el_box,
    listener: closure,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        element.ok_or(empty)?.change(|built| match built {
            el::image(made) => Ok(el::image(made.on_load(
                move |loaded: &Size<DevicePixels>| {
                    let size = pixel_size {
                        width: loaded.width.0,
                        height: loaded.height.0,
                    };
                    hear(&listener, size);
                },
            ))),
            _ => Err(refused("on_load")),
        })
    })
}
