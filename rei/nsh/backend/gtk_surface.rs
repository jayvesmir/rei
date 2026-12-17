use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use gdk4_wayland::WaylandDisplay;
use gdk4_x11::{X11Display, X11Surface};
use nsh_core::JsonValue;
use nsh_platform_linux::gtk4::{self, gdk, glib, graphene, prelude::*};
use nsh_platform_linux::{ComponentContext, Components, NativeComponent};

use crate::surfaces::{self, surface};
use crate::targets::{layer, target};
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

struct mirror {
    m_frames: x11::frames,
    m_shared: Arc<surface>,
    m_context: ComponentContext,
}

impl mirror {
    fn _show(&self, picture: &gtk4::Picture) -> Result<(), String> {
        let (width, height) = self.m_shared.extent();
        if width == 0 || height == 0 {
            return Ok(());
        }
        let Some(taken) = self.m_frames.take((width, height))? else {
            return Ok(());
        };

        let format = if taken.alpha {
            gdk::MemoryFormat::B8g8r8a8Premultiplied
        } else {
            gdk::MemoryFormat::B8g8r8x8
        };
        let texture = gdk::MemoryTexture::new(
            width as i32,
            height as i32,
            format,
            &glib::Bytes::from_owned(taken.data),
            width as usize * 4,
        );
        picture.set_paintable(Some(&texture));
        Ok(())
    }

    fn _tick(&self, picture: &gtk4::Picture) -> glib::ControlFlow {
        let shown = match self.m_frames.changed() {
            Ok(true) => self._show(picture),
            seen => seen.map(|_| ()),
        };
        match shown {
            Ok(()) => glib::ControlFlow::Continue,
            Err(text) => {
                self.m_context
                    .emit(surfaces::event_name, surfaces::failure(&text));
                glib::ControlFlow::Break
            }
        }
    }

    fn start(
        holder: &gtk4::Box,
        shared: &Arc<surface>,
        context: &ComponentContext,
    ) -> Result<(), String> {
        let native::x11(made) = shared.native() else {
            return Ok(());
        };
        let kept = mirror {
            m_frames: x11::frames::watch(&holder.display().name(), made.window())?,
            m_shared: shared.clone(),
            m_context: context.clone(),
        };

        let picture = gtk4::Picture::new();
        picture.set_can_shrink(true);
        picture.set_content_fit(gtk4::ContentFit::Fill);
        picture.set_hexpand(true);
        picture.set_vexpand(true);
        picture.set_can_target(false);
        picture.add_tick_callback(move |picture, _| kept._tick(picture));
        holder.append(&picture);
        Ok(())
    }
}

struct watch {
    m_shared: Arc<surface>,
    m_context: ComponentContext,
    m_shown: Cell<Option<placement>>,
    m_failed: Cell<bool>,
    m_followed: RefCell<Vec<(glib::Object, glib::SignalHandlerId)>>,
    m_under: bool,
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
        if self.m_under
            && matches!(self.m_shared.native(), native::wayland(_))
            && !holder.has_css_class("nsh-transparent")
        {
            self.hide();
            self._fail(
                "a surface under the window's content needs a transparent window on Wayland",
            );
            return;
        }

        if let Err(text) = self.m_shared.native()._show(&toplevel, &at) {
            self.hide();
            self._fail(&text);
            return;
        }

        self.m_shown.set(Some(at));
        if let Some(event) = surfaces::offer(&self.m_shared) {
            self.m_context.emit(surfaces::event_name, event);
        }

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
        for id in self.m_handlers.drain(..) {
            self.m_widget.disconnect(id);
        }
        if let Some(kept) = &self.m_watch {
            kept.close();
        }
    }
}

fn native_for(widget: &gtk4::Widget, under: bool) -> Result<native, String> {
    let display = widget.display();
    if let Some(wayland) = display.downcast_ref::<WaylandDisplay>() {
        return wayland::native::make(wayland, under).map(native::wayland);
    }
    if display.is::<X11Display>() {
        return x11::native::make(&display.name(), under).map(native::x11);
    }

    Err(format!(
        "GDK's display `{}` is neither Wayland nor X11",
        display.name()
    ))
}

fn host(context: ComponentContext, placed: layer) -> Box<dyn NativeComponent> {
    let holder = gtk4::Box::new(gtk4::Orientation::Vertical, 0);
    let widget: gtk4::Widget = holder.clone().upcast();
    widget.set_can_target(false);

    let under = placed == layer::under_content;
    let made = native_for(&widget, under).and_then(|made| {
        let shared = Arc::new(surface::new(made));
        if under {
            mirror::start(&holder, &shared, &context)?;
        }
        Ok(shared)
    });
    let shared = match made {
        Ok(shared) => shared,
        Err(text) => {
            context.emit(surfaces::event_name, surfaces::failure(&text));
            return Box::new(hosted {
                m_widget: widget,
                m_watch: None,
                m_handlers: Vec::new(),
            });
        }
    };

    let kept = Rc::new(watch {
        m_shared: shared,
        m_context: context,
        m_shown: Cell::new(None),
        m_failed: Cell::new(false),
        m_followed: RefCell::new(Vec::new()),
        m_under: under,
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
        m_watch: Some(kept),
        m_handlers: vec![mapped, unmapped],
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
