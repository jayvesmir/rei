use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::{Arc, Mutex, Once};

use nsh_core::JsonValue;
use nsh_platform_windows::windows::Win32::Foundation::{
    COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM,
};
use nsh_platform_windows::windows::Win32::Graphics::DirectComposition::{
    IDCompositionDesktopDevice, IDCompositionVisual2, IDCompositionVisual3,
};
use nsh_platform_windows::windows::Win32::Graphics::Dwm::{DWMWA_CLOAK, DwmSetWindowAttribute};
use nsh_platform_windows::windows::Win32::System::LibraryLoader::GetModuleHandleW;
use nsh_platform_windows::windows::Win32::System::Threading::GetCurrentThreadId;
use nsh_platform_windows::windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, GA_ROOT, GWL_STYLE, GetAncestor, GetClientRect,
    GetWindowLongPtrW, GetWindowThreadProcessId, HTTRANSPARENT, IsIconic, IsWindowVisible,
    LWA_ALPHA, PostMessageW, RegisterClassExW, SW_HIDE, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOZORDER,
    SWP_SHOWWINDOW, SetLayeredWindowAttributes, SetParent, SetWindowLongPtrW, SetWindowPos,
    ShowWindow, WINDOW_EX_STYLE, WM_APP, WM_ERASEBKGND, WM_NCDESTROY, WM_NCHITTEST, WM_PAINT,
    WM_WINDOWPOSCHANGED, WNDCLASSEXW, WS_CHILD, WS_CLIPSIBLINGS, WS_EX_LAYERED, WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW, WS_POPUP,
};
use nsh_platform_windows::windows::core::{Interface, PCWSTR, Result as com_result, w};
use nsh_platform_windows::{ComponentContext, Components, NativeComponent, Placement};

use crate::surfaces::{self, surface};
use crate::targets::{layer, target, target_kind};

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

    pub fn make(under: bool) -> Result<Self, String> {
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

        let styles = if under {
            WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        } else {
            WINDOW_EX_STYLE::default()
        };
        let window = unsafe {
            CreateWindowExW(
                styles,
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

        let made = native {
            m_window: window.0 as usize,
            m_instance: instance.0 as usize,
        };
        if under {
            let cloaked = 1i32;
            unsafe {
                SetLayeredWindowAttributes(window, COLORREF(0), 255, LWA_ALPHA).and_then(|()| {
                    DwmSetWindowAttribute(
                        window,
                        DWMWA_CLOAK,
                        (&raw const cloaked).cast(),
                        size_of::<i32>() as u32,
                    )
                })
            }
            .map_err(|failed| format!("keeping the surface's window off the screen: {failed}"))?;
        }

        Ok(made)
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

struct stacked {
    m_outer: IDCompositionVisual2,
    m_inner: IDCompositionVisual2,
}

impl stacked {
    fn _make(device: &IDCompositionDesktopDevice, window: HWND) -> com_result<Self> {
        unsafe {
            let outer = device.CreateVisual()?;
            let inner = device.CreateVisual()?;
            inner.SetContent(&device.CreateSurfaceFromHwnd(window)?)?;
            outer.AddVisual(&inner, true, None)?;
            Ok(stacked {
                m_outer: outer,
                m_inner: inner,
            })
        }
    }

    fn _place(&self, at: &Placement) {
        unsafe {
            let _ = self.m_inner.SetTransform2(&at.matrix);
            let _ = self.m_outer.SetClip2(&at.clip);
            if let Ok(faded) = self.m_outer.cast::<IDCompositionVisual3>() {
                let _ = faded.SetOpacity2(at.alpha.clamp(0.0, 1.0));
            }
        }
    }
}

struct hosted {
    m_shared: Option<Arc<surface>>,
    m_context: ComponentContext,
    m_under: bool,
    m_stacked: Option<stacked>,
}

impl NativeComponent for hosted {
    fn window(&self) -> Option<HWND> {
        self.m_shared
            .as_ref()
            .filter(|_| !self.m_under)
            .map(|shared| shared.native()._window())
    }

    fn composed(&self) -> bool {
        self.m_under && self.m_shared.is_some()
    }

    fn visual(&mut self, device: &IDCompositionDesktopDevice) -> Option<IDCompositionVisual2> {
        let window = self.m_shared.as_ref()?.native()._window();
        match stacked::_make(device, window) {
            Ok(made) => {
                let outer = made.m_outer.clone();
                self.m_stacked = Some(made);
                Some(outer)
            }
            Err(failed) => {
                self.m_context.emit(
                    surfaces::event_name,
                    surfaces::failure(&format!(
                        "composing the surface's window under the content: {failed}"
                    )),
                );
                None
            }
        }
    }

    fn placed(&mut self, at: Option<Placement>) {
        let (Some(shared), Some(made)) = (&self.m_shared, &self.m_stacked) else {
            return;
        };

        let window = shared.native()._window();
        let Some(at) = at else {
            let _ = unsafe { ShowWindow(window, SW_HIDE) };
            return;
        };
        made._place(&at);
        let size = (
            u32::try_from(at.size.0).unwrap_or(0),
            u32::try_from(at.size.1).unwrap_or(0),
        );
        if shared.native().extent() == size {
            return;
        }

        let _ = unsafe {
            SetWindowPos(
                window,
                None,
                0,
                0,
                at.size.0,
                at.size.1,
                SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOZORDER | SWP_SHOWWINDOW,
            )
        };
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

fn host(context: ComponentContext, placed: layer) -> Box<dyn NativeComponent> {
    let under = placed == layer::under_content;
    let shared = match native::make(under) {
        Ok(made) => Some(Arc::new(surface::new(made))),
        Err(text) => {
            context.emit(surfaces::event_name, surfaces::failure(&text));
            None
        }
    };

    if let Some(shared) = &shared {
        hosts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                shared.native()._window().0 as usize,
                (shared.clone(), context.clone()),
            );
    }
    Box::new(hosted {
        m_shared: shared,
        m_context: context,
        m_under: under,
        m_stacked: None,
    })
}

pub fn register(components: &Components) {
    components.register(
        surfaces::component_name,
        Rc::new(|context| host(context, layer::over_content)),
    );
    components.register(
        surfaces::under_component_name,
        Rc::new(|context| host(context, layer::under_content)),
    );
}
