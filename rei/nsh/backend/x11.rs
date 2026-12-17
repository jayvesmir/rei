use std::ffi::CString;
use std::ptr::null_mut;
use std::sync::Mutex;

use x11rb::connection::Connection;
use x11rb::cookie::VoidCookie;
use x11rb::errors::ConnectionError;
use x11rb::protocol::shape::{self, ConnectionExt as _};
use x11rb::protocol::xproto::{
    ClipOrdering, ConfigureWindowAux, ConnectionExt as _, CreateWindowAux, WindowClass,
};
use x11rb::xcb_ffi::XCBConnection;

use crate::gtk_surface::placement;
use crate::targets::{target, target_kind};

pub struct native {
    m_connection: XCBConnection,
    m_window: u32,
    m_root: u32,
    m_shown: Mutex<Option<shown>>,
}

struct shown {
    m_parent: u32,
    m_extent: (u32, u32),
}

fn checked(
    sent: Result<VoidCookie<'_, XCBConnection>, ConnectionError>,
    what: &str,
) -> Result<(), String> {
    sent.map_err(|wrong| wrong.to_string())
        .and_then(|made| made.check().map_err(|wrong| wrong.to_string()))
        .map_err(|text| format!("{what}: {text}"))
}

impl native {
    pub fn make(display_name: &str) -> Result<Self, String> {
        let name = CString::new(display_name).map_err(|wrong| wrong.to_string())?;
        let (connection, screen) = XCBConnection::connect(Some(&name))
            .map_err(|wrong| format!("connecting to X: {wrong}"))?;
        let root = connection
            .setup()
            .roots
            .get(screen)
            .ok_or_else(|| format!("the X server has no screen {screen}"))?
            .root;
        let window = connection
            .generate_id()
            .map_err(|wrong| format!("an X window id: {wrong}"))?;

        let attributes = CreateWindowAux::new().override_redirect(1);
        checked(
            connection.create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                window,
                root,
                0,
                0,
                1,
                1,
                0,
                WindowClass::INPUT_OUTPUT,
                x11rb::COPY_FROM_PARENT,
                &attributes,
            ),
            "creating the X window",
        )?;
        checked(
            connection.shape_rectangles(
                shape::SO::SET,
                shape::SK::INPUT,
                ClipOrdering::UNSORTED,
                window,
                0,
                0,
                &[],
            ),
            "emptying the X window's input shape",
        )?;

        Ok(native {
            m_connection: connection,
            m_window: window,
            m_root: root,
            m_shown: Mutex::new(None),
        })
    }

    pub fn target(&self) -> target {
        target {
            kind: target_kind::x11,
            display: self.m_connection.get_raw_xcb_connection(),
            surface: null_mut(),
            window: self.m_window,
        }
    }

    pub fn extent(&self) -> (u32, u32) {
        self.m_shown
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .map_or((0, 0), |now| now.m_extent)
    }

    pub fn show(&self, parent: u32, sync: impl FnOnce(), at: &placement) -> Result<(), String> {
        let mut current = self
            .m_shown
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if current.as_ref().is_none_or(|now| now.m_parent != parent) {
            sync();
            checked(
                self.m_connection
                    .reparent_window(self.m_window, parent, 0, 0),
                "moving the X window into the toplevel",
            )?;
            *current = Some(shown {
                m_parent: parent,
                m_extent: (0, 0),
            });
        }

        let (width, height) = at.pixels();
        let geometry = ConfigureWindowAux::new()
            .x((f64::from(at.x) * at.scale).round() as i32)
            .y((f64::from(at.y) * at.scale).round() as i32)
            .width(width)
            .height(height);
        self.m_connection
            .configure_window(self.m_window, &geometry)
            .and_then(|_| self.m_connection.map_window(self.m_window))
            .and_then(|_| self.m_connection.flush())
            .map_err(|wrong| format!("placing the X window: {wrong}"))?;
        if let Some(now) = current.as_mut() {
            now.m_extent = (width, height);
        }
        Ok(())
    }

    pub fn hide(&self) -> Result<(), String> {
        let mut current = self
            .m_shown
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if current.take().is_none() {
            return Ok(());
        }

        let _ = self.m_connection.unmap_window(self.m_window);
        checked(
            self.m_connection
                .reparent_window(self.m_window, self.m_root, 0, 0),
            "moving the X window out of the toplevel",
        )
    }
}

impl Drop for native {
    fn drop(&mut self) {
        let _ = self.hide();
        let _ = self.m_connection.destroy_window(self.m_window);
        let _ = self.m_connection.flush();
    }
}
