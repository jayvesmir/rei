use std::{
    collections::HashMap,
    sync::{Arc, Mutex, PoisonError},
};

use nsh_core::animation::Animator;
use nsh_core::time::{Clock, Instant};
use nsh_core::{Command, EdgeInsets, Filter, MountBatch, MountItem, NodeId, TransformKind};

use crate::animated::transform_kind;
use crate::app::option_kind;
use crate::effects::{macos_backdrop_option, windows_backdrop_option};

#[repr(C)]
pub struct transform_step {
    pub kind: transform_kind,
    pub value: f32,
}

impl From<TransformKind> for transform_kind {
    fn from(kind: TransformKind) -> Self {
        match kind {
            TransformKind::TranslateX | TransformKind::TranslateXFraction => {
                transform_kind::translate_x
            }
            TransformKind::TranslateY | TransformKind::TranslateYFraction => {
                transform_kind::translate_y
            }
            TransformKind::Scale => transform_kind::scale,
            TransformKind::ScaleX => transform_kind::scale_x,
            TransformKind::ScaleY => transform_kind::scale_y,
            TransformKind::Rotate => transform_kind::rotate,
            TransformKind::RotateX => transform_kind::rotate_x,
            TransformKind::RotateY => transform_kind::rotate_y,
            TransformKind::SkewX => transform_kind::skew_x,
            TransformKind::SkewY => transform_kind::skew_y,
            TransformKind::Perspective => transform_kind::perspective,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum filter_kind {
    blur = 0,
    brightness = 1,
    contrast = 2,
    grayscale = 3,
    hue_rotate = 4,
    invert = 5,
    opacity = 6,
    saturate = 7,
    sepia = 8,
    drop_shadow = 9,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct filter {
    pub kind: filter_kind,
    pub amount: f32,
    pub offset_x: f32,
    pub offset_y: f32,
    pub color: u32,
}

impl From<&Filter> for filter {
    fn from(given: &Filter) -> Self {
        let (kind, amount) = match *given {
            Filter::Blur(radius) => (filter_kind::blur, radius.0),
            Filter::Brightness(amount) => (filter_kind::brightness, amount),
            Filter::Contrast(amount) => (filter_kind::contrast, amount),
            Filter::Grayscale(amount) => (filter_kind::grayscale, amount),
            Filter::HueRotate(angle) => (filter_kind::hue_rotate, angle.0.to_degrees()),
            Filter::Invert(amount) => (filter_kind::invert, amount),
            Filter::Opacity(amount) => (filter_kind::opacity, amount),
            Filter::Saturate(amount) => (filter_kind::saturate, amount),
            Filter::Sepia(amount) => (filter_kind::sepia, amount),
            Filter::DropShadow {
                offset_x,
                offset_y,
                blur,
                color,
            } => {
                return Self {
                    kind: filter_kind::drop_shadow,
                    amount: blur.0,
                    offset_x: offset_x.0,
                    offset_y: offset_y.0,
                    color: color.0,
                };
            }
        };

        Self {
            kind,
            amount,
            offset_x: 0.0,
            offset_y: 0.0,
            color: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct drawn_look {
    pub opacity: f32,
    pub background: u32,
    pub border_width: f32,
    pub border_color: u32,
    pub radius: f32,
    pub text_color: u32,
    pub text_size: f32,
    pub effective_opacity: f32,
    pub hit_slop_top: f32,
    pub hit_slop_right: f32,
    pub hit_slop_bottom: f32,
    pub hit_slop_left: f32,
    pub selection_kind: option_kind,
    pub selection_start: u32,
    pub selection_end: u32,
    pub macos_backdrop: macos_backdrop_option,
    pub windows_backdrop: windows_backdrop_option,
}

impl Default for drawn_look {
    fn default() -> Self {
        Self {
            opacity: 1.0,
            background: 0,
            border_width: 0.0,
            border_color: 0,
            radius: 0.0,
            text_color: 0,
            text_size: 0.0,
            effective_opacity: 1.0,
            hit_slop_top: 0.0,
            hit_slop_right: 0.0,
            hit_slop_bottom: 0.0,
            hit_slop_left: 0.0,
            selection_kind: option_kind::absent,
            selection_start: 0,
            selection_end: 0,
            macos_backdrop: macos_backdrop_option::default(),
            windows_backdrop: windows_backdrop_option::default(),
        }
    }
}

struct styled {
    pub look: drawn_look,
    pub transform: Vec<(TransformKind, f32)>,
    pub filters: Vec<filter>,
    pub backdrop_filters: Vec<filter>,
}

pub struct drawing {
    m_animator: Animator,
    m_styles: HashMap<NodeId, styled>,
    m_texts: HashMap<NodeId, (u32, f32)>,
    m_slops: HashMap<NodeId, EdgeInsets>,
    m_selections: HashMap<NodeId, (u32, u32)>,
    m_clock: Clock,
    m_epoch: Instant,
}

pub type drawn_record = Arc<Mutex<drawing>>;

impl drawing {
    pub fn record(clock: &Clock) -> drawn_record {
        Arc::new(Mutex::new(Self {
            m_animator: Animator::default(),
            m_styles: HashMap::new(),
            m_texts: HashMap::new(),
            m_slops: HashMap::new(),
            m_selections: HashMap::new(),
            m_clock: clock.clone(),
            m_epoch: clock.now(),
        }))
    }

    pub fn watch(record: &drawn_record) -> impl FnMut(&str, &MountBatch) + Send + 'static {
        let record = record.clone();
        move |_, batch| {
            record
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                ._seen(batch)
        }
    }

    fn _tick(&mut self) {
        let now = self
            .m_clock
            .now()
            .duration_since(self.m_epoch)
            .as_secs_f64();
        self.m_animator.tick(now);
        self.m_animator.finished.clear();
    }

    fn _seen(&mut self, batch: &MountBatch) {
        self._tick();
        for item in &batch.items {
            self.m_animator.apply(item);
            match item {
                MountItem::ViewStyle { id, style } => {
                    let transform = style
                        .transform
                        .ops()
                        .iter()
                        .map(|step| (step.kind, step.value))
                        .collect();
                    let look = drawn_look {
                        opacity: style.opacity,
                        background: style.background_color.0,
                        border_width: style.borders.widths.top.0,
                        border_color: style.borders.colors[0].0,
                        radius: style.border_radius.0,
                        macos_backdrop: style.macos_backdrop.as_ref().into(),
                        windows_backdrop: style.windows_backdrop.as_ref().into(),
                        ..drawn_look::default()
                    };
                    let effects = style.effects.as_deref();
                    let listed = |list: &[Filter]| list.iter().map(filter::from).collect();
                    self.m_styles.insert(
                        *id,
                        styled {
                            look,
                            transform,
                            filters: effects.map_or_else(Vec::new, |seen| listed(&seen.filters)),
                            backdrop_filters: effects
                                .map_or_else(Vec::new, |seen| listed(&seen.backdrop_filters)),
                        },
                    );
                }
                MountItem::Text { id, text, .. } => {
                    if let Some(first) = text.spans.first() {
                        self.m_texts
                            .insert(*id, (first.style.color.0, first.style.font_size.0));
                    }
                }
                MountItem::ViewProps { id, props } => {
                    self.m_slops.insert(*id, props.hit_slop);
                }
                MountItem::Command {
                    id,
                    command: Command::SetSelection { start, end },
                } => {
                    self.m_selections.insert(*id, (*start, *end));
                }
                MountItem::Delete { id } => {
                    self.m_styles.remove(id);
                    self.m_texts.remove(id);
                    self.m_slops.remove(id);
                    self.m_selections.remove(id);
                }
                _ => {}
            }
        }
        self._tick();
    }

    pub fn drawn(&mut self, id: NodeId, around: &[NodeId]) -> (drawn_look, Vec<transform_step>) {
        self._tick();

        let (mut look, transform) = self._applied(id);
        look.effective_opacity = around.iter().fold(look.opacity, |shown, outer| {
            shown * self._applied(*outer).0.opacity
        });

        let steps = transform
            .into_iter()
            .map(|(kind, value)| transform_step {
                kind: kind.into(),
                value,
            })
            .collect();
        (look, steps)
    }

    pub fn filters(&self, id: NodeId) -> (Vec<filter>, Vec<filter>) {
        match self.m_styles.get(&id) {
            Some(found) => (found.filters.clone(), found.backdrop_filters.clone()),
            None => (Vec::new(), Vec::new()),
        }
    }

    fn _applied(&mut self, id: NodeId) -> (drawn_look, Vec<(TransformKind, f32)>) {
        let (mut look, mut transform) = match self.m_styles.get(&id) {
            Some(found) => (found.look, found.transform.clone()),
            None => (drawn_look::default(), Vec::new()),
        };
        if let Some((color, size)) = self.m_texts.get(&id) {
            look.text_color = *color;
            look.text_size = *size;
        }
        if let Some(slop) = self.m_slops.get(&id) {
            look.hit_slop_top = slop.top.0;
            look.hit_slop_right = slop.right.0;
            look.hit_slop_bottom = slop.bottom.0;
            look.hit_slop_left = slop.left.0;
        }
        if let Some((start, end)) = self.m_selections.get(&id) {
            look.selection_kind = option_kind::given;
            look.selection_start = *start;
            look.selection_end = *end;
        }
        self.m_animator.write(
            |view| (view == id).then_some(()),
            |(), values, _| {
                look.opacity = values.opacity.unwrap_or(look.opacity);
                for (at, step) in transform.iter_mut().enumerate() {
                    if let Some(Some(moved)) = values.transform.get(at) {
                        step.1 = *moved;
                    }
                }
            },
        );
        (look, transform)
    }
}
