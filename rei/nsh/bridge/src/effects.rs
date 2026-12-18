use nsh_core::prelude::Interactive;
use nsh_core::{
    MacOsBackdrop, MacOsBackdropBlending, MacOsBackdropMaterial, MacOsBackdropState,
    WindowsBackdrop, WindowsBackdropMaterial,
};

use crate::abi::{guard, prop, read_value, sink};
use crate::app::option_kind;
use crate::element::{el, el_box, empty, interactive};

#[repr(i32)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub enum macos_material {
    titlebar = 0,
    selection = 1,
    menu = 2,
    #[default]
    popover = 3,
    sidebar = 4,
    header_view = 5,
    sheet = 6,
    window_background = 7,
    hud_window = 8,
    full_screen_ui = 9,
    tool_tip = 10,
    content_background = 11,
    under_window_background = 12,
    under_page_background = 13,
}

#[repr(i32)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub enum macos_blending {
    #[default]
    within_window = 0,
    behind_window = 1,
}

#[repr(i32)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub enum macos_backdrop_state {
    follows_window = 0,
    #[default]
    active = 1,
    inactive = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct macos_backdrop {
    pub material: macos_material,
    pub blending: macos_blending,
    pub state: macos_backdrop_state,
}

impl From<macos_backdrop> for MacOsBackdrop {
    fn from(given: macos_backdrop) -> Self {
        let mut made = MacOsBackdrop::default();
        made.material = match given.material {
            macos_material::titlebar => MacOsBackdropMaterial::Titlebar,
            macos_material::selection => MacOsBackdropMaterial::Selection,
            macos_material::menu => MacOsBackdropMaterial::Menu,
            macos_material::popover => MacOsBackdropMaterial::Popover,
            macos_material::sidebar => MacOsBackdropMaterial::Sidebar,
            macos_material::header_view => MacOsBackdropMaterial::HeaderView,
            macos_material::sheet => MacOsBackdropMaterial::Sheet,
            macos_material::window_background => MacOsBackdropMaterial::WindowBackground,
            macos_material::hud_window => MacOsBackdropMaterial::HudWindow,
            macos_material::full_screen_ui => MacOsBackdropMaterial::FullScreenUI,
            macos_material::tool_tip => MacOsBackdropMaterial::ToolTip,
            macos_material::content_background => MacOsBackdropMaterial::ContentBackground,
            macos_material::under_window_background => MacOsBackdropMaterial::UnderWindowBackground,
            macos_material::under_page_background => MacOsBackdropMaterial::UnderPageBackground,
        };
        made.blending = match given.blending {
            macos_blending::within_window => MacOsBackdropBlending::WithinWindow,
            macos_blending::behind_window => MacOsBackdropBlending::BehindWindow,
        };
        made.state = match given.state {
            macos_backdrop_state::follows_window => MacOsBackdropState::FollowsWindowActiveState,
            macos_backdrop_state::active => MacOsBackdropState::Active,
            macos_backdrop_state::inactive => MacOsBackdropState::Inactive,
        };
        made
    }
}

impl From<&MacOsBackdrop> for macos_backdrop {
    fn from(given: &MacOsBackdrop) -> Self {
        Self {
            material: match given.material {
                MacOsBackdropMaterial::Titlebar => macos_material::titlebar,
                MacOsBackdropMaterial::Selection => macos_material::selection,
                MacOsBackdropMaterial::Menu => macos_material::menu,
                MacOsBackdropMaterial::Popover => macos_material::popover,
                MacOsBackdropMaterial::Sidebar => macos_material::sidebar,
                MacOsBackdropMaterial::HeaderView => macos_material::header_view,
                MacOsBackdropMaterial::Sheet => macos_material::sheet,
                MacOsBackdropMaterial::WindowBackground => macos_material::window_background,
                MacOsBackdropMaterial::HudWindow => macos_material::hud_window,
                MacOsBackdropMaterial::FullScreenUI => macos_material::full_screen_ui,
                MacOsBackdropMaterial::ToolTip => macos_material::tool_tip,
                MacOsBackdropMaterial::ContentBackground => macos_material::content_background,
                MacOsBackdropMaterial::UnderWindowBackground => {
                    macos_material::under_window_background
                }
                MacOsBackdropMaterial::UnderPageBackground => macos_material::under_page_background,
            },
            blending: match given.blending {
                MacOsBackdropBlending::WithinWindow => macos_blending::within_window,
                MacOsBackdropBlending::BehindWindow => macos_blending::behind_window,
            },
            state: match given.state {
                MacOsBackdropState::FollowsWindowActiveState => {
                    macos_backdrop_state::follows_window
                }
                MacOsBackdropState::Active => macos_backdrop_state::active,
                MacOsBackdropState::Inactive => macos_backdrop_state::inactive,
            },
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct macos_backdrop_option {
    pub kind: option_kind,
    pub backdrop: macos_backdrop,
}

impl From<Option<&MacOsBackdrop>> for macos_backdrop_option {
    fn from(given: Option<&MacOsBackdrop>) -> Self {
        Self {
            kind: option_kind::of(&given),
            backdrop: given.map(macos_backdrop::from).unwrap_or_default(),
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub enum windows_material {
    #[default]
    blur = 0,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct windows_backdrop_option {
    pub kind: option_kind,
    pub backdrop: windows_material,
}

impl From<Option<&WindowsBackdrop>> for windows_backdrop_option {
    fn from(given: Option<&WindowsBackdrop>) -> Self {
        Self {
            kind: option_kind::of(&given),
            backdrop: windows_material::blur,
        }
    }
}

fn macos_of(given: macos_backdrop_option) -> Option<MacOsBackdrop> {
    given.kind.then(given.backdrop.into())
}

fn windows_of(given: windows_backdrop_option) -> Option<WindowsBackdrop> {
    let mut made = WindowsBackdrop::default();
    made.material = match given.backdrop {
        windows_material::blur => WindowsBackdropMaterial::Blur,
    };

    given.kind.then(made)
}

/// # Safety
/// `element` is null or a live element, and `backdrop` reads a `*mut macos_backdrop_option`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_backdrop_macos(
    failure: sink,
    element: *mut el_box,
    backdrop: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = backdrop.reactive_into(read_value::<macos_backdrop_option>, macos_of)?;
        element.ok_or(empty)?.change(|built| {
            interactive!(built, "macos_backdrop", |made| made.macos_backdrop(value))
        })
    })
}

/// # Safety
/// `element` is null or a live element, and `backdrop` reads a `*mut windows_backdrop_option`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rei_nsh_backdrop_windows(
    failure: sink,
    element: *mut el_box,
    backdrop: prop,
) -> i32 {
    let element = unsafe { element.as_mut() };

    guard(failure, || {
        let value = backdrop.reactive_into(read_value::<windows_backdrop_option>, windows_of)?;
        element.ok_or(empty)?.change(|built| {
            interactive!(built, "windows_backdrop", |made| made
                .windows_backdrop(value))
        })
    })
}
