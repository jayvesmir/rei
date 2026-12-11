use std::{
    collections::HashMap,
    sync::{Arc, Mutex, PoisonError},
};

use nsh_core::animation::Animator;
use nsh_core::time::{Clock, Instant};
use nsh_core::{Command, EdgeInsets, MountBatch, MountItem, NodeId, TransformKind};

use crate::animated::transform_kind;
use crate::app::option_kind;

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
        }
    }
}

struct styled {
    pub look: drawn_look,
    pub transform: Vec<(TransformKind, f32)>,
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
                        ..drawn_look::default()
                    };
                    self.m_styles.insert(*id, styled { look, transform });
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
