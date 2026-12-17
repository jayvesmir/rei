use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::{Arc, Mutex, Once};

use nsh_core::JsonValue;
use nsh_platform_windows::windows::Win32::Foundation::{
    HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM,
};
use nsh_platform_windows::windows::Win32::System::LibraryLoader::GetModuleHandleW;
use nsh_platform_windows::windows::Win32::System::Threading::GetCurrentThreadId;
use nsh_platform_windows::windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, GA_ROOT, GWL_STYLE, GetAncestor, GetClientRect,
    GetWindowLongPtrW, GetWindowThreadProcessId, HTTRANSPARENT, IsIconic, IsWindowVisible,
    PostMessageW, RegisterClassExW, SW_HIDE, SetParent, SetWindowLongPtrW, ShowWindow,
    WINDOW_EX_STYLE, WM_APP, WM_ERASEBKGND, WM_NCDESTROY, WM_NCHITTEST, WM_PAINT,
    WM_WINDOWPOSCHANGED, WNDCLASSEXW, WS_CHILD, WS_CLIPSIBLINGS, WS_POPUP,
};
use nsh_platform_windows::windows::core::{PCWSTR, w};
use nsh_platform_windows::{ComponentContext, Components, NativeComponent};

use crate::surfaces::{self, surface};
use crate::targets::{target, target_kind};

const class_name: PCWSTR = w!("rei.nsh.surface");

const destroy_message: u32 = WM_APP + 0x5e1;

static registered: Once = Once::new();

static live: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

static hosts: Mutex<BTreeMap<usize, (Arc<surface>, ComponentContext)>> =
    Mutex::new(BTreeMap::new());

fn is_live(window: usize) -> bool {
    live.lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .contains(&window)
}

fn offer(window: HWND) {
    let host = hosts
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&(window.0 as usize))
        .cloned();
    if let Some((shared, context)) = host
        && let Some(event) = surfaces::offer(&shared)
    {
        context.emit(surfaces::event_name, event);
    }
}

unsafe extern "system" fn procedure(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match message {
        WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize),
        WM_ERASEBKGND => LRESULT(1),
        WM_NCDESTROY => {
            live.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .remove(&(window.0 as usize));
            unsafe { DefWindowProcW(window, message, wparam, lparam) }
        }
        WM_WINDOWPOSCHANGED | WM_PAINT => {
            offer(window);
            unsafe { DefWindowProcW(window, message, wparam, lparam) }
        }
        _ if message == destroy_message => {
            let _ = unsafe { DestroyWindow(window) };
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(window, message, wparam, lparam) },
    }
}

pub struct native {
    m_window: usize,
    m_instance: usize,
}

impl native {
    fn _window(&self) -> HWND {
        HWND(self.m_window as *mut _)
    }

    pub fn make() -> Result<Self, String> {
        let instance: HINSTANCE = unsafe { GetModuleHandleW(None) }
            .map_err(|failed| failed.to_string())?
            .into();
        registered.call_once(|| {
            let class = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(procedure),
                hInstance: instance,
                lpszClassName: class_name,
                ..Default::default()
            };
            unsafe { RegisterClassExW(&class) };
        });

        let window = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE::default(),
                class_name,
                None,
                WS_POPUP | WS_CLIPSIBLINGS,
                0,
                0,
                1,
                1,
                None,
                None,
                Some(instance),
                None,
            )
        }
        .map_err(|failed| format!("creating the surface's window: {failed}"))?;
        live.lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(window.0 as usize);

        Ok(native {
            m_window: window.0 as usize,
            m_instance: instance.0 as usize,
        })
    }

    pub fn target(&self) -> target {
        target {
            kind: target_kind::win32,
            display: self.m_instance as *mut _,
            surface: self.m_window as *mut _,
            window: 0,
        }
    }

    pub fn extent(&self) -> (u32, u32) {
        if !is_live(self.m_window) {
            return (0, 0);
        }

        let window = self._window();
        let mut area = RECT::default();
        let seen = unsafe {
            IsWindowVisible(window).as_bool() && !IsIconic(GetAncestor(window, GA_ROOT)).as_bool()
        };
        if !seen || unsafe { GetClientRect(window, &mut area) }.is_err() {
            return (0, 0);
        }

        let span = |low: i32, high: i32| u32::try_from(high - low).unwrap_or(0);
        (span(area.left, area.right), span(area.top, area.bottom))
    }

    fn _release(&self) {
        if !is_live(self.m_window) {
            return;
        }

        let window = self._window();
        unsafe {
            let _ = ShowWindow(window, SW_HIDE);
            let _ = SetParent(window, None);
            let style = GetWindowLongPtrW(window, GWL_STYLE) as u32;
            let style = (style & !WS_CHILD.0) | WS_POPUP.0;
            SetWindowLongPtrW(window, GWL_STYLE, style as isize);
        }
    }
}

impl Drop for native {
    fn drop(&mut self) {
        if !is_live(self.m_window) {
            return;
        }

        let window = self._window();
        let owner = unsafe { GetWindowThreadProcessId(window, None) };
        if owner == unsafe { GetCurrentThreadId() } {
            let _ = unsafe { DestroyWindow(window) };
        } else {
            let _ = unsafe { PostMessageW(Some(window), destroy_message, WPARAM(0), LPARAM(0)) };
        }
    }
}

struct hosted {
    m_shared: Option<Arc<surface>>,
}

impl NativeComponent for hosted {
    fn window(&self) -> Option<HWND> {
        self.m_shared
            .as_ref()
            .map(|shared| shared.native()._window())
    }

    fn set_prop(&mut self, _: &str, _: Option<&JsonValue>) {}
}

impl Drop for hosted {
    fn drop(&mut self) {
        if let Some(shared) = &self.m_shared {
            hosts
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .remove(&(shared.native()._window().0 as usize));
            shared.native()._release();
            shared.close();
        }
    }
}

fn host(context: ComponentContext) -> Box<dyn NativeComponent> {
    let made = match native::make() {
        Ok(made) => made,
        Err(text) => {
            context.emit(surfaces::event_name, surfaces::failure(&text));
            return Box::new(hosted { m_shared: None });
        }
    };

    let shared = Arc::new(surface::new(made));
    hosts
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(
            shared.native()._window().0 as usize,
            (shared.clone(), context),
        );
    Box::new(hosted {
        m_shared: Some(shared),
    })
}

pub fn register(components: &Components) {
    components.register(surfaces::component_name, Rc::new(host));
}
