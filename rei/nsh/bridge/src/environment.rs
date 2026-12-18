use nsh_base::Theme;
use nsh_core::platform::Appearance;
use nsh_core::prelude::{
    dark, font_scale, reduce_motion, screen_reader, set_color_scheme, set_tokens,
};

use crate::abi::{guard, sink, status, string_view};
use crate::reactive::engine_thread;

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_dark(failure: sink, out: *mut bool) -> i32 {
    guard(failure, || {
        engine_thread()?;
        unsafe { out.write(dark()) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_reduce_motion(failure: sink, out: *mut bool) -> i32 {
    guard(failure, || {
        engine_thread()?;
        unsafe { out.write(reduce_motion()) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_screen_reader(failure: sink, out: *mut bool) -> i32 {
    guard(failure, || {
        engine_thread()?;
        unsafe { out.write(screen_reader()) };
        Ok(())
    })
}

/// # Safety
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_font_scale(failure: sink, out: *mut f32) -> i32 {
    guard(failure, || {
        engine_thread()?;
        unsafe { out.write(font_scale()) };
        Ok(())
    })
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum color_scheme {
    system = 0,
    light = 1,
    dark = 2,
}

#[unsafe(no_mangle)]
pub extern "C" fn rei_nsh_set_color_scheme(failure: sink, scheme: color_scheme) -> i32 {
    guard(failure, || {
        engine_thread()?;
        set_color_scheme(match scheme {
            color_scheme::system => Appearance::System,
            color_scheme::light => Appearance::Light,
            color_scheme::dark => Appearance::Dark,
        });
        Ok(())
    })
}

/// # Safety
/// `theme` views `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_set_tokens(failure: sink, theme: string_view) -> i32 {
    let theme = unsafe { theme.read() };

    guard(failure, || {
        engine_thread()?;
        let read = Theme::from_json(&theme).map_err(|error| (status::failed, error.to_string()))?;
        set_tokens(read);
        Ok(())
    })
}
