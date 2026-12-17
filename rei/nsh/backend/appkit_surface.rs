use std::cell::OnceCell;
use std::ptr::null_mut;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use nsh_core::JsonValue;
use nsh_platform_macos::objc2::rc::Retained;
use nsh_platform_macos::objc2::runtime::{AnyClass, AnyObject};
use nsh_platform_macos::objc2::{
    ClassType, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send,
};
use nsh_platform_macos::objc2_app_kit::NSView;
use nsh_platform_macos::objc2_foundation::{NSPoint, NSRect, NSSize};
use nsh_platform_macos::{ComponentContext, Components, NativeComponent};

use crate::surfaces::{self, surface};
use crate::targets::{target, target_kind};

type extent_cell = Arc<Mutex<(u32, u32)>>;

pub struct held {
    m_layer: Retained<AnyObject>,
    m_extent: extent_cell,
    m_told: OnceCell<(Arc<surface>, ComponentContext)>,
}

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "ReiNshSurfaceView"]
    #[ivars = held]
    pub struct surface_view;

    impl surface_view {
        #[unsafe(method(setFrameSize:))]
        fn _set_frame_size(&self, size: NSSize) {
            let _: () = unsafe { msg_send![super(self), setFrameSize: size] };
            self._measure();
        }

        #[unsafe(method(viewDidMoveToWindow))]
        fn _moved_to_window(&self) {
            self._measure();
        }

        #[unsafe(method(viewDidChangeBackingProperties))]
        fn _backing_changed(&self) {
            self._measure();
        }

        #[unsafe(method(viewDidHide))]
        fn _hidden(&self) {
            self._measure();
        }

        #[unsafe(method(viewDidUnhide))]
        fn _unhidden(&self) {
            self._measure();
        }

        #[unsafe(method(hitTest:))]
        fn _hit_test(&self, _: NSPoint) -> *mut NSView {
            null_mut()
        }
    }
);

impl surface_view {
    fn _make(marker: MainThreadMarker, kept: held) -> Retained<Self> {
        let layer = kept.m_layer.clone();
        let made = Self::alloc(marker).set_ivars(kept);
        let view: Retained<Self> = unsafe { msg_send![super(made), initWithFrame: NSRect::ZERO] };
        let _: () = unsafe { msg_send![&*view, setLayer: &*layer] };
        view.setWantsLayer(true);
        view
    }

    fn _measure(&self) {
        let window = self.window();
        let scale = window
            .as_ref()
            .map_or(1.0, |shown| shown.backingScaleFactor());
        let _: () = unsafe { msg_send![&*self.ivars().m_layer, setContentsScale: scale] };

        let seen = window.is_some() && !self.isHiddenOrHasHiddenAncestor();
        let size = self.convertSizeToBacking(self.bounds().size);
        *self
            .ivars()
            .m_extent
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = if seen {
            (size.width.round() as u32, size.height.round() as u32)
        } else {
            (0, 0)
        };

        if let Some((shared, context)) = self.ivars().m_told.get()
            && let Some(event) = surfaces::offer(shared)
        {
            context.emit(surfaces::event_name, event);
        }
    }
}

pub struct native {
    m_layer: usize,
    m_extent: extent_cell,
}

impl native {
    fn _make(marker: MainThreadMarker) -> Result<(Self, Retained<surface_view>), String> {
        let class = AnyClass::get(c"CAMetalLayer")
            .ok_or_else(|| "the process has no CAMetalLayer class".to_owned())?;
        let layer: Retained<AnyObject> = unsafe { msg_send![class, layer] };
        let extent = extent_cell::default();
        let view = surface_view::_make(
            marker,
            held {
                m_layer: layer.clone(),
                m_extent: extent.clone(),
                m_told: OnceCell::new(),
            },
        );

        let made = native {
            m_layer: Retained::into_raw(layer) as usize,
            m_extent: extent,
        };
        Ok((made, view))
    }

    pub fn target(&self) -> target {
        target {
            kind: target_kind::metal,
            display: null_mut(),
            surface: self.m_layer as *mut _,
            window: 0,
        }
    }

    pub fn extent(&self) -> (u32, u32) {
        *self
            .m_extent
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl Drop for native {
    fn drop(&mut self) {
        drop(unsafe { Retained::from_raw(self.m_layer as *mut AnyObject) });
    }
}

struct hosted {
    m_view: Retained<NSView>,
    m_shared: Option<Arc<surface>>,
}

impl NativeComponent for hosted {
    fn view(&self) -> Retained<NSView> {
        self.m_view.clone()
    }

    fn set_prop(&mut self, _: &str, _: Option<&JsonValue>) {}
}

impl Drop for hosted {
    fn drop(&mut self) {
        if let Some(shared) = &self.m_shared {
            shared.close();
        }
    }
}

fn host(context: ComponentContext) -> Box<dyn NativeComponent> {
    let Some(marker) = MainThreadMarker::new() else {
        context.emit(
            surfaces::event_name,
            surfaces::failure("a surface is made on the main thread"),
        );
        return Box::new(hosted {
            m_view: unsafe { msg_send![NSView::class(), new] },
            m_shared: None,
        });
    };

    let (made, view) = match native::_make(marker) {
        Ok(made) => made,
        Err(text) => {
            context.emit(surfaces::event_name, surfaces::failure(&text));
            return Box::new(hosted {
                m_view: NSView::new(marker),
                m_shared: None,
            });
        }
    };

    let shared = Arc::new(surface::new(made));
    let _ = view.ivars().m_told.set((shared.clone(), context));
    Box::new(hosted {
        m_view: Retained::into_super(view),
        m_shared: Some(shared),
    })
}

pub fn register(components: &Components) {
    for name in [surfaces::component_name, surfaces::under_component_name] {
        components.register(name, Rc::new(host));
    }
}
