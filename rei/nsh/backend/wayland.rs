use std::cell::RefCell;
use std::sync::Mutex;

use gdk4_wayland::{WaylandDisplay, WaylandSurface, prelude::WaylandSurfaceExtManual};
use nsh_platform_linux::gtk4::{gdk, prelude::*};
use wayland_client::{
    Connection, Dispatch, EventQueue, Proxy, QueueHandle, delegate_noop,
    globals::{GlobalListContents, registry_queue_init},
    protocol::{
        wl_compositor::WlCompositor,
        wl_region::WlRegion,
        wl_registry::{self, WlRegistry},
        wl_subcompositor::WlSubcompositor,
        wl_subsurface::WlSubsurface,
        wl_surface::WlSurface,
    },
};
use wayland_protocols::wp::viewporter::client::{
    wp_viewport::WpViewport, wp_viewporter::WpViewporter,
};

use crate::gtk_surface::placement;
use crate::targets::{target, target_kind};

pub struct events;

impl Dispatch<WlRegistry, GlobalListContents> for events {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

delegate_noop!(events: WlCompositor);
delegate_noop!(events: WlSubcompositor);
delegate_noop!(events: WlSubsurface);
delegate_noop!(events: WlRegion);
delegate_noop!(events: WpViewporter);
delegate_noop!(events: WpViewport);
delegate_noop!(events: ignore WlSurface);

struct globals {
    m_connection: Connection,
    m_queue: EventQueue<events>,
    m_compositor: WlCompositor,
    m_subcompositor: WlSubcompositor,
    m_viewporter: WpViewporter,
}

thread_local! {
    static bound: RefCell<Option<globals>> = const { RefCell::new(None) };
}

fn bind(display: &WaylandDisplay) -> Result<globals, String> {
    let backend = display
        .wl_display()
        .ok_or_else(|| "GDK has no Wayland display".to_owned())?
        .backend()
        .upgrade()
        .ok_or_else(|| "GDK's Wayland connection is gone".to_owned())?;
    let connection = Connection::from_backend(backend);
    let (listed, queue) =
        registry_queue_init::<events>(&connection).map_err(|failed| failed.to_string())?;

    let handle = queue.handle();
    let missing = |name: &str| format!("the compositor has no {name}");
    let compositor = listed
        .bind::<WlCompositor, _, _>(&handle, 1..=4, ())
        .map_err(|_| missing("wl_compositor"))?;
    let subcompositor = listed
        .bind::<WlSubcompositor, _, _>(&handle, 1..=1, ())
        .map_err(|_| missing("wl_subcompositor"))?;
    let viewporter = listed
        .bind::<WpViewporter, _, _>(&handle, 1..=1, ())
        .map_err(|_| missing("wp_viewporter"))?;

    Ok(globals {
        m_connection: connection,
        m_queue: queue,
        m_compositor: compositor,
        m_subcompositor: subcompositor,
        m_viewporter: viewporter,
    })
}

fn with_globals<T>(
    display: &WaylandDisplay,
    run: impl FnOnce(&mut globals) -> Result<T, String>,
) -> Result<T, String> {
    bound.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            *slot = Some(bind(display)?);
        }

        let made = slot
            .as_mut()
            .ok_or_else(|| "no Wayland globals".to_owned())?;
        made.m_queue
            .dispatch_pending(&mut events)
            .map_err(|failed| failed.to_string())?;
        run(made)
    })
}

pub struct native {
    m_connection: Connection,
    m_surface: WlSurface,
    m_viewport: WpViewport,
    m_under: bool,
    m_shown: Mutex<Option<shown>>,
}

struct shown {
    m_subsurface: WlSubsurface,
    m_parent: WlSurface,
    m_extent: (u32, u32),
}

impl native {
    pub fn make(display: &WaylandDisplay, under: bool) -> Result<Self, String> {
        with_globals(display, |made| {
            let handle = made.m_queue.handle();
            let surface = made.m_compositor.create_surface(&handle, ());
            let region = made.m_compositor.create_region(&handle, ());
            surface.set_input_region(Some(&region));
            region.destroy();
            let viewport = made.m_viewporter.get_viewport(&surface, &handle, ());
            made.m_connection
                .flush()
                .map_err(|failed| failed.to_string())?;

            Ok(native {
                m_connection: made.m_connection.clone(),
                m_surface: surface,
                m_viewport: viewport,
                m_under: under,
                m_shown: Mutex::new(None),
            })
        })
    }

    pub fn target(&self) -> target {
        target {
            kind: target_kind::wayland,
            display: self.m_connection.backend().display_ptr().cast(),
            surface: self.m_surface.id().as_ptr().cast(),
            window: 0,
        }
    }

    pub fn extent(&self) -> (u32, u32) {
        self.m_shown
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .map_or((0, 0), |now| now.m_extent)
    }

    pub fn show(&self, toplevel: &gdk::Surface, at: &placement) -> Result<(), String> {
        let parent = toplevel
            .downcast_ref::<WaylandSurface>()
            .and_then(WaylandSurface::wl_surface)
            .ok_or_else(|| "the window has no Wayland surface".to_owned())?;
        let display = toplevel
            .display()
            .downcast::<WaylandDisplay>()
            .map_err(|_| "the window is not on a Wayland display".to_owned())?;

        with_globals(&display, |made| {
            let mut current = self
                .m_shown
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(old) = current.take_if(|now| now.m_parent != parent) {
                old.m_subsurface.destroy();
            }
            let now = current.get_or_insert_with(|| {
                let subsurface = made.m_subcompositor.get_subsurface(
                    &self.m_surface,
                    &parent,
                    &made.m_queue.handle(),
                    (),
                );
                subsurface.set_desync();
                if self.m_under {
                    subsurface.place_below(&parent);
                }

                shown {
                    m_subsurface: subsurface,
                    m_parent: parent.clone(),
                    m_extent: (0, 0),
                }
            });

            now.m_subsurface.set_position(at.x, at.y);
            self.m_viewport.set_destination(at.width, at.height);
            now.m_extent = at.pixels();
            made.m_connection
                .flush()
                .map_err(|failed| failed.to_string())
        })
    }

    pub fn hide(&self) {
        let current = self
            .m_shown
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(old) = current {
            old.m_subsurface.destroy();
            let _ = self.m_connection.flush();
        }
    }
}

impl Drop for native {
    fn drop(&mut self) {
        self.hide();
        self.m_viewport.destroy();
        self.m_surface.destroy();
        let _ = self.m_connection.flush();
    }
}
