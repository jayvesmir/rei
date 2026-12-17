use std::ffi::CString;
use std::ptr::null_mut;
use std::sync::Mutex;

use x11rb::connection::Connection;
use x11rb::cookie::VoidCookie;
use x11rb::errors::{ConnectionError, ReplyError};
use x11rb::protocol::Event;
use x11rb::protocol::composite::{self, ConnectionExt as _};
use x11rb::protocol::damage::{self, ConnectionExt as _};
use x11rb::protocol::shape::{self, ConnectionExt as _};
use x11rb::protocol::xproto::{
    ClipOrdering, ConfigureWindowAux, ConnectionExt as _, CreateWindowAux, ImageFormat, ImageOrder,
    WindowClass,
};
use x11rb::xcb_ffi::XCBConnection;

use crate::gtk_surface::placement;
use crate::targets::{target, target_kind};

pub struct native {
    m_connection: XCBConnection,
    m_window: u32,
    m_root: u32,
    m_under: bool,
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

fn connect(display_name: &str) -> Result<(XCBConnection, usize), String> {
    let name = CString::new(display_name).map_err(|wrong| wrong.to_string())?;
    XCBConnection::connect(Some(&name)).map_err(|wrong| format!("connecting to X: {wrong}"))
}

impl native {
    pub fn make(display_name: &str, under: bool) -> Result<Self, String> {
        let (connection, screen) = connect(display_name)?;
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
        if under {
            connection
                .composite_query_version(0, 4)
                .map_err(|wrong| wrong.to_string())
                .and_then(|asked| asked.reply().map_err(|wrong| wrong.to_string()))
                .map_err(|text| format!("asking X for Composite: {text}"))?;
            checked(
                connection.composite_redirect_window(window, composite::Redirect::AUTOMATIC),
                "giving the X window storage of its own",
            )?;
        }

        Ok(native {
            m_connection: connection,
            m_window: window,
            m_root: root,
            m_under: under,
            m_shown: Mutex::new(None),
        })
    }

    pub fn window(&self) -> u32 {
        self.m_window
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
        let scaled = |points: i32| (f64::from(points) * at.scale).round() as i32;
        let (x, y) = if self.m_under {
            (-(width as i32), -(height as i32))
        } else {
            (scaled(at.x), scaled(at.y))
        };
        let geometry = ConfigureWindowAux::new()
            .x(x)
            .y(y)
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

pub struct frame {
    pub data: Vec<u8>,
    pub alpha: bool,
}

pub struct frames {
    m_connection: XCBConnection,
    m_window: u32,
    m_damage: u32,
}

impl frames {
    pub fn watch(display_name: &str, window: u32) -> Result<Self, String> {
        let (connection, _) = connect(display_name)?;
        connection
            .damage_query_version(1, 1)
            .map_err(|wrong| wrong.to_string())
            .and_then(|asked| asked.reply().map_err(|wrong| wrong.to_string()))
            .map_err(|text| format!("asking X for DAMAGE: {text}"))?;
        let made = connection
            .generate_id()
            .map_err(|wrong| format!("an X damage id: {wrong}"))?;
        checked(
            connection.damage_create(made, window, damage::ReportLevel::NON_EMPTY),
            "watching the X window's frames",
        )?;

        Ok(frames {
            m_connection: connection,
            m_window: window,
            m_damage: made,
        })
    }

    pub fn changed(&self) -> Result<bool, String> {
        let mut seen = false;
        while let Some(event) = self
            .m_connection
            .poll_for_event()
            .map_err(|wrong| format!("reading X events: {wrong}"))?
        {
            seen |= matches!(event, Event::DamageNotify(_));
        }
        Ok(seen)
    }

    pub fn take(&self, (width, height): (u32, u32)) -> Result<Option<frame>, String> {
        let failed = |wrong: ConnectionError| format!("reading the X window's frame: {wrong}");
        self.m_connection
            .damage_subtract(self.m_damage, x11rb::NONE, x11rb::NONE)
            .map_err(failed)?;
        let asked = self
            .m_connection
            .get_image(
                ImageFormat::Z_PIXMAP,
                self.m_window,
                0,
                0,
                width as u16,
                height as u16,
                !0,
            )
            .map_err(failed)?;
        let shot = match asked.reply() {
            Ok(shot) => shot,
            Err(ReplyError::X11Error(_)) => return Ok(None),
            Err(ReplyError::ConnectionError(wrong)) => return Err(failed(wrong)),
        };

        let setup = self.m_connection.setup();
        let packed = setup
            .pixmap_formats
            .iter()
            .any(|format| format.depth == shot.depth && format.bits_per_pixel == 32);
        if !packed
            || setup.image_byte_order != ImageOrder::LSB_FIRST
            || !matches!(shot.depth, 24 | 32)
            || shot.data.len() < width as usize * height as usize * 4
        {
            return Err(format!(
                "an X window of depth {} cannot be shown under the window's content",
                shot.depth
            ));
        }

        Ok(Some(frame {
            data: shot.data,
            alpha: shot.depth == 32,
        }))
    }
}

impl Drop for frames {
    fn drop(&mut self) {
        let _ = self.m_connection.damage_destroy(self.m_damage);
        let _ = self.m_connection.flush();
    }
}
