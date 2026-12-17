use std::sync::Arc;

use crate::targets::{layer, target};

pub enum surface {}

impl surface {
    pub fn extent(&self) -> (u32, u32) {
        match *self {}
    }

    pub fn open(&self) -> bool {
        match *self {}
    }

    pub fn target(&self) -> target {
        match *self {}
    }
}

pub fn surface_name(_: layer) -> Result<&'static str, String> {
    Err(
        "a surface needs a desktop backend: gtk on Linux (--@rei//rei/nsh:backend=gtk), \
         or the default on macOS and Windows"
            .to_owned(),
    )
}

pub fn take_surface(_: u64) -> Option<Arc<surface>> {
    None
}
