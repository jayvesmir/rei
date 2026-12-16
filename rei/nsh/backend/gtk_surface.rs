use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use gdk4_wayland::WaylandDisplay;
use gdk4_x11::{X11Display, X11Surface};
use nsh_core::JsonValue;
use nsh_platform_linux::gtk4::{self, gdk, glib, graphene, prelude::*};
use nsh_platform_linux::{ComponentContext, Components, NativeComponent};

use crate::surfaces::{self, surface};
use crate::targets::target;
use crate::{wayland, x11};

pub enum native {
    wayland(wayland::native),
    x11(x11::native),
}

impl native {
    pub fn target(&self) -> target {
        match self {
            native::wayland(made) => made.target(),
            native::x11(made) => made.target(),
        }
    }

    pub fn extent(&self) -> (u32, u32) {
        match self {
            native::wayland(made) => made.extent(),
            native::x11(made) => made.extent(),
        }
    }

    fn _show(&self, toplevel: &gdk::Surface, at: &placement) -> Result<(), String> {
        match self {
            native::wayland(made) => made.show(toplevel, at),
            native::x11(made) => match toplevel.downcast_ref::<X11Surface>() {
                Some(window) => made.show(window.xid() as u32, || toplevel.display().sync(), at),
                None => Err("the window is not on an X11 display".to_owned()),
            },
        }
    }

    fn _hide(&self) -> Result<(), String> {
        match self {
            native::wayland(made) => {
                made.hide();
                Ok(())
            }
            native::x11(made) => made.hide(),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct placement {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub scale: f64,
}

impl placement {
    pub fn pixels(&self) -> (u32, u32) {
        let scaled = |points: i32| (f64::from(points) * self.scale).round() as u32;
        (scaled(self.width), scaled(self.height))
    }
}

struct watch {
    m_shared: Arc<surface>,
    m_context: ComponentContext,
    m_shown: Cell<Option<placement>>,
    m_failed: Cell<bool>,
    m_followed: RefCell<Vec<(glib::Object, glib::SignalHandlerId)>>,
}

impl watch {
    fn _fail(&self, text: &str) {
        self.m_failed.set(true);
        self.m_context
            .emit(surfaces::event_name, surfaces::failure(text));
    }

    pub fn hide(&self) {
        self.m_shown.set(None);
        if let Err(text) = self.m_shared.native()._hide() {
            self._fail(&text);
        }
    }

    pub fn place(&self, widget: &gtk4::Widget) {
        if self.m_failed.get() {
            return;
        }

        let Some((at, toplevel, holder)) = placement_of(widget) else {
            self.hide();
            return;
        };
        if self.m_shown.get() == Some(at) {
            return;
        }

        if let Err(text) = self.m_shared.native()._show(&toplevel, &at) {
            self.hide();
            self._fail(&text);
            return;
        }

        self.m_shown.set(Some(at));
        holder.queue_draw();
    }

    pub fn follow(self: &Rc<Self>, widget: &gtk4::Widget) {
        self.unfollow();
        let mut followed = Vec::new();
        if let Some(clock) = widget.frame_clock() {
            let (weak, held) = (Rc::downgrade(self), widget.downgrade());
            let id = clock.connect_layout(move |_| {
                if let (Some(kept), Some(widget)) = (weak.upgrade(), held.upgrade()) {
                    kept.place(&widget);
                }
            });
            followed.push((clock.upcast(), id));
        }
        if let Some(toplevel) = widget.native().and_then(|holder| holder.surface()) {
            for property in ["state", "scale"] {
                let (weak, held) = (Rc::downgrade(self), widget.downgrade());
                let id = toplevel.connect_notify_local(Some(property), move |_, _| {
                    if let (Some(kept), Some(widget)) = (weak.upgrade(), held.upgrade()) {
                        kept.place(&widget);
                    }
                });
                followed.push((toplevel.clone().upcast(), id));
            }
        }

        self.m_followed.replace(followed);
        self.place(widget);
    }

    pub fn unfollow(&self) {
        for (object, id) in self.m_followed.take() {
            object.disconnect(id);
        }
    }

    pub fn close(&self) {
        self.unfollow();
        self.hide();
        self.m_shared.close();
    }
}

fn placement_of(widget: &gtk4::Widget) -> Option<(placement, gdk::Surface, gtk4::Native)> {
    let holder = widget.native()?;
    let toplevel = holder.surface()?;
    let hidden = gdk::ToplevelState::MINIMIZED | gdk::ToplevelState::SUSPENDED;
    if toplevel
        .downcast_ref::<gdk::Toplevel>()
        .is_some_and(|level| level.state().intersects(hidden))
    {
        return None;
    }

    let (width, height) = (widget.width(), widget.height());
    if !widget.is_mapped() || width < 1 || height < 1 {
        return None;
    }

    let origin = widget.compute_point(&holder, &graphene::Point::new(0.0, 0.0))?;
    let (left, top) = holder.surface_transform();
    let at = placement {
        x: (f64::from(origin.x()) + left).round() as i32,
        y: (f64::from(origin.y()) + top).round() as i32,
        width,
        height,
        scale: toplevel.scale(),
    };
    Some((at, toplevel, holder))
}

struct hosted {
    m_widget: gtk4::Widget,
    m_offer: Option<u64>,
    m_watch: Option<Rc<watch>>,
    m_handlers: Vec<glib::SignalHandlerId>,
}

impl NativeComponent for hosted {
    fn widget(&self) -> gtk4::Widget {
        self.m_widget.clone()
    }

    fn set_prop(&mut self, _: &str, _: Option<&JsonValue>) {}
}

impl Drop for hosted {
    fn drop(&mut self) {
        if let Some(id) = self.m_offer {
            drop(surfaces::take_surface(id));
        }
        for id in self.m_handlers.drain(..) {
            self.m_widget.disconnect(id);
        }
        if let Some(kept) = &self.m_watch {
            kept.close();
        }
    }
}

fn native_for(widget: &gtk4::Widget) -> Result<native, String> {
    let display = widget.display();
    if let Some(wayland) = display.downcast_ref::<WaylandDisplay>() {
        return wayland::native::make(wayland).map(native::wayland);
    }
    if display.is::<X11Display>() {
        return x11::native::make(&display.name()).map(native::x11);
    }

    Err(format!(
        "GDK's display `{}` is neither Wayland nor X11",
        display.name()
    ))
}

fn host(context: ComponentContext) -> Box<dyn NativeComponent> {
    let widget: gtk4::Widget = gtk4::Box::new(gtk4::Orientation::Vertical, 0).upcast();
    widget.set_can_target(false);

    let made = match native_for(&widget) {
        Ok(made) => made,
        Err(text) => {
            context.emit(surfaces::event_name, surfaces::failure(&text));
            return Box::new(hosted {
                m_widget: widget,
                m_offer: None,
                m_watch: None,
                m_handlers: Vec::new(),
            });
        }
    };

    let shared = Arc::new(surface::new(made));
    let (offer, event) = surfaces::offer(&shared);
    context.emit(surfaces::event_name, event);

    let kept = Rc::new(watch {
        m_shared: shared,
        m_context: context,
        m_shown: Cell::new(None),
        m_failed: Cell::new(false),
        m_followed: RefCell::new(Vec::new()),
    });
    let mapped = {
        let weak = Rc::downgrade(&kept);
        widget.connect_map(move |widget| {
            if let Some(kept) = weak.upgrade() {
                kept.follow(widget);
            }
        })
    };
    let unmapped = {
        let weak = Rc::downgrade(&kept);
        widget.connect_unmap(move |_| {
            if let Some(kept) = weak.upgrade() {
                kept.unfollow();
                kept.hide();
            }
        })
    };

    Box::new(hosted {
        m_widget: widget,
        m_offer: Some(offer),
        m_watch: Some(kept),
        m_handlers: vec![mapped, unmapped],
    })
}

pub fn register(components: &Components) {
    components.register(surfaces::component_name, Rc::new(host));
}
