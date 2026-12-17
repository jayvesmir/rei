use std::collections::BTreeMap;
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use nsh_core::JsonValue;

use crate::native;
use crate::targets::{layer, target};

pub const component_name: &str = "rei/surface";

pub const under_component_name: &str = "rei/surface/under";

pub const event_name: &str = "surface";

pub struct surface {
    m_open: AtomicBool,
    m_offer: OnceLock<u64>,
    m_native: native,
}

impl surface {
    pub fn new(made: native) -> Self {
        Self {
            m_open: AtomicBool::new(true),
            m_offer: OnceLock::new(),
            m_native: made,
        }
    }

    pub fn extent(&self) -> (u32, u32) {
        if self.open() {
            self.m_native.extent()
        } else {
            (0, 0)
        }
    }

    pub fn open(&self) -> bool {
        self.m_open.load(Ordering::Acquire)
    }

    pub fn target(&self) -> target {
        self.m_native.target()
    }

    pub fn native(&self) -> &native {
        &self.m_native
    }

    pub fn close(&self) {
        if let Some(id) = self.m_offer.get() {
            drop(take_surface(*id));
        }

        self.m_open.store(false, Ordering::Release);
    }
}

static offered: Mutex<BTreeMap<u64, Arc<surface>>> = Mutex::new(BTreeMap::new());

static last_offer: AtomicU64 = AtomicU64::new(0);

pub fn offer(made: &Arc<surface>) -> Option<JsonValue> {
    if made.m_offer.get().is_some() {
        return None;
    }

    let (width, height) = made.extent();
    if width == 0 || height == 0 {
        return None;
    }

    let id = last_offer.fetch_add(1, Ordering::Relaxed) + 1;
    made.m_offer.set(id).ok()?;
    offered
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(id, made.clone());
    Some(JsonValue::from_iter([(
        "id".to_owned(),
        JsonValue::from(id),
    )]))
}

pub fn failure(text: &str) -> JsonValue {
    JsonValue::from_iter([("error".to_owned(), JsonValue::from(text))])
}

pub fn take_surface(id: u64) -> Option<Arc<surface>> {
    offered
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .remove(&id)
}

pub fn surface_name(placed: layer) -> Result<&'static str, String> {
    Ok(match placed {
        layer::over_content => component_name,
        layer::under_content => under_component_name,
    })
}
