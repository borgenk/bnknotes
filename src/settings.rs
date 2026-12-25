//! How notes are set, the sizes of their text and the padding around it, and the panel
//! under the header's settings button with a slider for each.
//!
//! A held knob follows the pointer while the value keeps to the slider's stops, and
//! eases onto the stop once it is let go of.

use std::time::{Duration, Instant};

use crate::markdown::TextSizes;
use crate::paint::{BarCtx, push_menu_panel, text_cmd};
use crate::platform::freetype::{FaceKey, FontStyle};
use crate::platform::geom::Rect;
use crate::platform::scroll::{RETRY, STEP_CAP};
use crate::platform::shape;
use crate::render::display::{DisplayList, DrawCmd, RoundedCorners};
use crate::theme::{
    FOREGROUND, LINK_COLOR, MARGIN, MENU_BORDER, SETTINGS_BAND, SETTINGS_GAP, SETTINGS_KNOB,
    SETTINGS_PAD, SETTINGS_TICK, SETTINGS_TRACK, SETTINGS_WIDTH, TAB_INACTIVE_TEXT,
};

/// The time in which a knob covers all but about a third of the way it still has to go.
const GLIDE: Duration = Duration::from_millis(45);
/// The part of the track, well under a pixel, at which a knob has arrived.
const ARRIVED: f32 = 0.0005;

/// How the text of every note is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoteStyle {
    /// The size of everything but headings, in percent of its built-in size.
    pub text_percent: u32,
    /// The size of headings, in percent of their built-in sizes.
    pub heading_percent: u32,
    /// The padding around a pane's text, in logical pixels. Above and below it goes no
    /// further than the built-in value.
    pub padding: u32,
}

impl Default for NoteStyle {
    fn default() -> Self {
        Self {
            text_percent: Slider::TextSize.span().default,
            heading_percent: Slider::HeadingSize.span().default,
            padding: Slider::Padding.span().default,
        }
    }
}

impl NoteStyle {
    /// Each value moved to the nearest one its slider stops at.
    pub(crate) fn sanitized(mut self) -> Self {
        for slider in Slider::ALL {
            self.set(slider, self.get(slider));
        }
        self
    }

    /// The sizes of a note's text where the built-in body size is `base` pixels.
    pub(crate) fn sizes(self, base: u32) -> TextSizes {
        let of = |percent: u32| (base * percent + 50) / 100;
        TextSizes {
            body: of(self.text_percent),
            heading: of(self.heading_percent),
        }
    }

    fn get(self, slider: Slider) -> u32 {
        match slider {
            Slider::TextSize => self.text_percent,
            Slider::HeadingSize => self.heading_percent,
            Slider::Padding => self.padding,
        }
    }

    /// Set what `slider` adjusts to the value nearest `value` that it stops at,
    /// reporting whether that changed it.
    pub(crate) fn set(&mut self, slider: Slider, value: u32) -> bool {
        let to = match slider {
            Slider::TextSize => &mut self.text_percent,
            Slider::HeadingSize => &mut self.heading_percent,
            Slider::Padding => &mut self.padding,
        };
        let value = slider.span().nearest(value);
        std::mem::replace(to, value) != value
    }
}

/// The values a slider stops at: every `step` from `min` to `max`.
struct Span {
    min: u32,
    max: u32,
    step: u32,
    default: u32,
}

impl Span {
    fn nearest(&self, value: u32) -> u32 {
        let over = value.clamp(self.min, self.max) - self.min;
        self.min + (over + self.step / 2) / self.step * self.step
    }

    /// How far along the track `value` is, from 0 at the least to 1 at the greatest.
    fn along(&self, value: u32) -> f32 {
        let over = value.clamp(self.min, self.max) - self.min;
        over as f32 / (self.max - self.min) as f32
    }

    /// The stop nearest `along`.
    fn at(&self, along: f32) -> u32 {
        let over = along.clamp(0.0, 1.0) * (self.max - self.min) as f32;
        self.nearest(self.min + over.round() as u32)
    }
}

/// A slider of the panel, by what it adjusts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slider {
    TextSize,
    HeadingSize,
    Padding,
}

impl Slider {
    /// Every slider, from the panel's top down.
    const ALL: [Slider; 3] = [Slider::TextSize, Slider::HeadingSize, Slider::Padding];

    /// The least heading size brings every level down to the built-in body size. The
    /// least padding still holds a heading's fold chevron at its smallest, and the
    /// resting scrollbar on the other side.
    const fn span(self) -> Span {
        match self {
            Slider::TextSize => Span {
                min: 80,
                max: 200,
                step: 10,
                default: 100,
            },
            Slider::HeadingSize => Span {
                min: 60,
                max: 200,
                step: 10,
                default: 100,
            },
            Slider::Padding => Span {
                min: 10,
                max: 240,
                step: 5,
                default: MARGIN as u32,
            },
        }
    }

    fn label(self) -> &'static str {
        match self {
            Slider::TextSize => "Text size",
            Slider::HeadingSize => "Heading size",
            Slider::Padding => "Padding",
        }
    }

    fn unit(self) -> &'static str {
        match self {
            Slider::TextSize | Slider::HeadingSize => "%",
            Slider::Padding => " px",
        }
    }
}

/// A slider being dragged.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SliderDrag {
    slider: Slider,
    /// How far right of the knob's middle the press took hold of it, in pixels.
    grab: f32,
    /// How far along the track the pointer has the knob, from 0 to 1.
    along: f32,
}

impl SliderDrag {
    /// Take the knob along to window x `px`.
    pub(crate) fn follow(&mut self, layout: &SettingsLayout, px: f32) {
        self.along = layout.along_at(px - self.grab);
    }

    /// The slider, and the stop nearest where its knob is.
    pub(crate) fn value(&self) -> (Slider, u32) {
        (self.slider, self.slider.span().at(self.along))
    }
}

/// One knob as it is drawn.
#[derive(Clone, Copy, Default)]
struct Knob {
    /// How far along the track it is, from 0 to 1.
    shown: f32,
    /// What is left of the way to where it belongs, taken from there.
    lag: f32,
    held: bool,
}

/// The knobs of the open panel. One goes with the pointer while it is held and rests at
/// its value's stop otherwise, and glides where a press or a release moves it.
#[derive(Default)]
pub(crate) struct Knobs {
    knobs: [Knob; Slider::ALL.len()],
    last_tick: Option<Instant>,
}

impl Knobs {
    /// Carry each knob a frame on. The first tick puts them at their stops, so the
    /// panel opens settled.
    pub(crate) fn tick(&mut self, style: NoteStyle, drag: Option<&SliderDrag>, now: Instant) {
        let opened = self.last_tick.is_none();
        // The frame that finds a knob taken or let go of starts the clock.
        let dt = match self.last_tick {
            Some(at) if self.animating() => now.saturating_duration_since(at).min(STEP_CAP),
            _ => Duration::ZERO,
        };
        self.last_tick = Some(now);
        let left = (-dt.as_secs_f32() / GLIDE.as_secs_f32()).exp();
        for (knob, slider) in self.knobs.iter_mut().zip(Slider::ALL) {
            let held = drag.filter(|drag| drag.slider == slider);
            let to = match held {
                Some(drag) => drag.along,
                None => slider.span().along(style.get(slider)),
            };
            if opened {
                knob.lag = 0.0;
            } else if held.is_some() != knob.held {
                knob.lag = knob.shown - to;
            } else {
                knob.lag *= left;
            }
            if knob.lag.abs() < ARRIVED {
                knob.lag = 0.0;
            }
            knob.held = held.is_some();
            knob.shown = (to + knob.lag).clamp(0.0, 1.0);
        }
    }

    /// Whether a knob is on its way, so the next compositor frame should carry it on.
    pub(crate) fn animating(&self) -> bool {
        self.knobs.iter().any(|knob| knob.lag != 0.0)
    }

    /// When the loop should next tick the knobs, None when they are settled.
    pub(crate) fn retry_at(&self) -> Option<Instant> {
        self.last_tick
            .filter(|_| self.animating())
            .map(|at| at + RETRY)
    }

    fn shown(&self, slider: Slider) -> f32 {
        self.knobs[slider as usize].shown
    }
}

/// Where one slider and the line that names it are.
#[derive(Clone, Copy)]
struct Row {
    slider: Slider,
    baseline: i32,
    /// The strip across the panel that takes a press, with the track down its middle.
    band: Rect,
}

/// Where the open panel's parts are. The painter and the pointer both read it.
#[derive(Clone, Copy)]
pub(crate) struct SettingsLayout {
    pub panel: Rect,
    /// The ends of every track, which the labels and the values line up with.
    left: i32,
    right: i32,
    /// The side of a knob.
    knob: i32,
    rows: [Row; Slider::ALL.len()],
}

impl SettingsLayout {
    /// Lay the panel out with its top-right corner at `at`, or as far right of it as
    /// keeps the panel's left edge in the window.
    pub(crate) fn new(ctx: &BarCtx, at: (i32, i32)) -> Self {
        let scale = ctx.scale;
        let m = ctx.metrics();
        let pad = scale.px(SETTINGS_PAD);
        let band_h = scale.px(SETTINGS_BAND);
        let row_h = m.ascent + m.descent + band_h;
        let step = row_h + scale.px(SETTINGS_GAP);
        let w = scale.px(SETTINGS_WIDTH);
        let count = Slider::ALL.len() as i32;
        let panel = Rect {
            x: (at.0 - w).max(0),
            y: at.1,
            w,
            h: 2 * pad + count * step - scale.px(SETTINGS_GAP),
        };
        let mut top = panel.y + pad;
        let rows = Slider::ALL.map(|slider| {
            let row = Row {
                slider,
                baseline: top + m.ascent,
                band: Rect {
                    x: panel.x,
                    y: top + row_h - band_h,
                    w,
                    h: band_h,
                },
            };
            top += step;
            row
        });
        Self {
            panel,
            left: panel.x + pad,
            right: panel.x + w - pad,
            knob: scale.px(SETTINGS_KNOB),
            rows,
        }
    }

    /// The slider a press at (px, py) takes hold of.
    pub(crate) fn slider_at(&self, px: f32, py: f32) -> Option<Slider> {
        let row = self.rows.iter().find(|row| row.band.contains(px, py))?;
        Some(row.slider)
    }

    /// Take hold of `slider` with a press at window x `px`. A press on the knob holds it
    /// where it was touched, and one beside it brings the knob's middle there.
    pub(crate) fn hold(&self, slider: Slider, knobs: &Knobs, px: f32) -> SliderDrag {
        let off = px - self.knob_x(knobs.shown(slider)) as f32;
        let on_knob = off.abs() <= self.knob as f32 / 2.0;
        let mut drag = SliderDrag {
            slider,
            grab: if on_knob { off } else { 0.0 },
            along: 0.0,
        };
        drag.follow(self, px);
        drag
    }

    /// How far along its track a knob is with its middle at window x `px`.
    fn along_at(&self, px: f32) -> f32 {
        let start = (self.left + self.knob / 2) as f32;
        ((px - start) / self.travel() as f32).clamp(0.0, 1.0)
    }

    /// The middle of a knob `along` its track. Its edge meets the end of the track at
    /// the least and the greatest value.
    fn knob_x(&self, along: f32) -> i32 {
        self.left + self.knob / 2 + (self.travel() as f32 * along).round() as i32
    }

    /// How far a knob goes from one end to the other.
    fn travel(&self) -> i32 {
        (self.right - self.left - self.knob).max(1)
    }
}

/// Draw the open panel: for each slider its name, its value, and its track, filled up
/// to the knob, with a tick where the built-in value is.
pub(crate) fn push_settings(
    list: &mut DisplayList,
    ctx: &BarCtx,
    layout: &SettingsLayout,
    style: NoteStyle,
    knobs: &Knobs,
) {
    let scale = ctx.scale;
    push_menu_panel(list, scale, layout.panel);
    let m = ctx.metrics();
    let key = FaceKey::Prose {
        size: ctx.body_size,
        style: FontStyle::Regular,
    };
    let face = ctx.fonts.face_for(key);
    let track_h = scale.px(SETTINGS_TRACK);
    let pill = |x: i32, y: i32, w: i32, h: i32, color: u32| DrawCmd::RoundRect {
        rect: Rect { x, y, w, h },
        color,
        radius: h / 2,
        corners: RoundedCorners::ALL,
    };
    for row in &layout.rows {
        let value = style.get(row.slider);
        let span = row.slider.span();
        let label = row.slider.label();
        let end = layout.left + shape::text_advance(face, label).ceil() as i32;
        let line = row.baseline;
        let text = label.to_string();
        list.push(text_cmd(key, layout.left, line, end, FOREGROUND, text, m));
        let text = format!("{value}{}", row.slider.unit());
        let x = layout.right - shape::text_advance(face, &text).ceil() as i32;
        let end = layout.right;
        list.push(text_cmd(key, x, line, end, TAB_INACTIVE_TEXT, text, m));

        let middle = row.band.y + row.band.h / 2;
        let (tick_w, tick_h) = (scale.px(1).max(1), scale.px(SETTINGS_TICK));
        list.push(DrawCmd::Fill {
            rect: Rect {
                x: layout.knob_x(span.along(span.default)) - tick_w / 2,
                y: middle - tick_h / 2,
                w: tick_w,
                h: tick_h,
            },
            color: TAB_INACTIVE_TEXT,
        });
        let knob = layout.knob_x(knobs.shown(row.slider));
        let (left, top) = (layout.left, middle - track_h / 2);
        list.push(pill(left, top, layout.right - left, track_h, MENU_BORDER));
        list.push(pill(left, top, knob - left, track_h, LINK_COLOR));
        let side = layout.knob;
        let (x, y) = (knob - side / 2, middle - side / 2);
        list.push(pill(x, y, side, side, FOREGROUND));
    }
}

#[cfg(test)]
mod tests {
    use crate::platform::freetype::Fonts;
    use crate::scale::Scale;
    use crate::settings::*;
    use crate::theme::FONT_SIZE;

    fn fonts() -> Fonts {
        Fonts::new(&crate::paint::font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font")
    }

    const SCALES: [u32; 3] = [120, 180, 240];

    #[test]
    fn a_slider_gives_back_the_value_its_knob_is_drawn_at() {
        let fonts = fonts();
        for scale in SCALES.map(Scale::from_120) {
            let layout = SettingsLayout::new(&BarCtx::new(&fonts, scale, FONT_SIZE), (900, 30));
            for slider in Slider::ALL {
                let span = slider.span();
                let mut drag = layout.hold(slider, &Knobs::default(), 0.0);
                for value in (span.min..=span.max).step_by(span.step as usize) {
                    drag.follow(&layout, layout.knob_x(span.along(value)) as f32);
                    assert_eq!(drag.value(), (slider, value));
                }
                // A drag past an end stays at it.
                drag.follow(&layout, -500.0);
                assert_eq!(drag.value(), (slider, span.min));
                drag.follow(&layout, 5000.0);
                assert_eq!(drag.value(), (slider, span.max));
            }
        }
    }

    #[test]
    fn a_press_takes_hold_of_the_slider_drawn_there() {
        let fonts = fonts();
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        let layout = SettingsLayout::new(&ctx, (900, 30));
        for row in &layout.rows {
            let y = (row.band.y + row.band.h / 2) as f32;
            for x in [layout.left, layout.right - 1] {
                assert_eq!(layout.slider_at(x as f32, y), Some(row.slider));
            }
            // The line above names the slider and takes no press.
            let label = (layout.left as f32, (row.baseline - 2) as f32);
            assert_eq!(layout.slider_at(label.0, label.1), None);
        }
    }

    /// A panel settled at `style`, and when.
    fn settled(style: NoteStyle) -> (Knobs, Instant) {
        let (mut knobs, now) = (Knobs::default(), Instant::now());
        knobs.tick(style, None, now);
        (knobs, now)
    }

    const FRAME: Duration = Duration::from_millis(16);

    #[test]
    fn a_held_knob_goes_with_the_pointer_between_the_stops_and_glides_onto_one_after() {
        let fonts = fonts();
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        let layout = SettingsLayout::new(&ctx, (900, 30));
        let slider = Slider::TextSize;
        let mut style = NoteStyle::default();
        let (mut knobs, mut now) = settled(style);
        assert!(!knobs.animating());

        // Touched off its middle, the knob stays where it is.
        let rest = layout.knob_x(knobs.shown(slider));
        let mut drag = layout.hold(slider, &knobs, (rest + 5) as f32);
        assert_eq!(drag.value(), (slider, style.text_percent));
        knobs.tick(style, Some(&drag), now);
        assert_eq!(layout.knob_x(knobs.shown(slider)), rest);

        // Every pixel the pointer goes, the knob goes, and the value goes by stops.
        let mut values = Vec::new();
        for by in 1..=40 {
            now += FRAME;
            drag.follow(&layout, (rest + 5 + by) as f32);
            values.push(drag.value().1);
            style.set(slider, drag.value().1);
            knobs.tick(style, Some(&drag), now);
            assert_eq!(layout.knob_x(knobs.shown(slider)), rest + by);
        }
        values.dedup();
        assert_eq!(values, [100, 110, 120]);

        // Let go of between two stops, it is seen on its way to the nearest.
        let stop = layout.knob_x(slider.span().along(120));
        let mut way = Vec::new();
        knobs.tick(style, None, now);
        assert_eq!(layout.knob_x(knobs.shown(slider)), rest + 40, "no jump");
        while knobs.animating() {
            assert_eq!(knobs.retry_at(), Some(now + RETRY));
            now += FRAME;
            knobs.tick(style, None, now);
            way.push(layout.knob_x(knobs.shown(slider)));
            assert!(way.len() < 40, "it arrives");
        }
        assert!(way.is_sorted_by(|a, b| a >= b) && way.len() > 4, "{way:?}");
        assert_eq!(way.last(), Some(&stop));
        assert_eq!(knobs.retry_at(), None, "a settled panel wakes nothing");
    }

    #[test]
    fn a_press_beside_the_knob_brings_it_there_without_a_jump() {
        let fonts = fonts();
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        let layout = SettingsLayout::new(&ctx, (900, 30));
        let mut style = NoteStyle::default();
        let (mut knobs, mut now) = settled(style);
        // An hour with the panel open is no part of the glide.
        now += Duration::from_secs(3600);
        let rest = layout.knob_x(knobs.shown(Slider::Padding));
        let to = layout.right - 60;
        let drag = layout.hold(Slider::Padding, &knobs, to as f32);
        style.set(Slider::Padding, drag.value().1);
        knobs.tick(style, Some(&drag), now);
        assert_eq!(layout.knob_x(knobs.shown(Slider::Padding)), rest);
        let still = knobs.shown(Slider::TextSize);
        let mut last = rest;
        while knobs.animating() {
            now += FRAME;
            knobs.tick(style, Some(&drag), now);
            let x = layout.knob_x(knobs.shown(Slider::Padding));
            assert!(x >= last && x <= to, "{last} to {x}");
            last = x;
        }
        assert_eq!(last, to, "it ends under the pointer, between the stops");
        assert_eq!(knobs.shown(Slider::TextSize), still);
    }

    #[test]
    fn everything_is_drawn_inside_the_panel_and_the_panel_in_the_window() {
        let fonts = fonts();
        for scale in SCALES.map(Scale::from_120) {
            let ctx = BarCtx::new(&fonts, scale, FONT_SIZE);
            for right in [scale.px(900), scale.px(60)] {
                let layout = SettingsLayout::new(&ctx, (right, 30));
                let p = layout.panel;
                assert!(p.x >= 0 && p.x + p.w <= right.max(p.w));
                for value in [0, 1000] {
                    let mut style = NoteStyle::default();
                    for slider in Slider::ALL {
                        style.set(slider, value);
                    }
                    let mut knobs = Knobs::default();
                    knobs.tick(style, None, Instant::now());
                    let mut list = DisplayList::new();
                    push_settings(&mut list, &ctx, &layout, style, &knobs);
                    for cmd in &list {
                        let (x, end) = match cmd {
                            // The bounds reach as far past the text on both sides.
                            DrawCmd::Text { bounds, x, .. } => (*x, 2 * bounds.x + bounds.w - *x),
                            DrawCmd::RoundRect { rect, .. } | DrawCmd::Fill { rect, .. } => {
                                assert!(rect.y >= p.y && rect.y + rect.h <= p.y + p.h);
                                (rect.x, rect.x + rect.w)
                            }
                            _ => continue,
                        };
                        assert!(x >= p.x && end <= p.x + p.w, "{x}..{end} in {p:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_style_no_slider_can_set_becomes_the_nearest_one_that_can() {
        let of = |text_percent, heading_percent, padding| {
            let style = NoteStyle {
                text_percent,
                heading_percent,
                padding,
            };
            Slider::ALL.map(|slider| style.sanitized().get(slider))
        };
        assert_eq!(NoteStyle::default().sanitized(), NoteStyle::default());
        assert_eq!(of(0, 0, 0), [80, 60, 10]);
        assert_eq!(of(u32::MAX, u32::MAX, u32::MAX), [200, 200, 240]);
        assert_eq!(of(114, 86, 47), [110, 90, 45]);
    }

    #[test]
    fn each_size_slider_sets_its_own_text_and_every_stop_differs() {
        for slider in [Slider::TextSize, Slider::HeadingSize] {
            let span = slider.span();
            let sizes: Vec<TextSizes> = (span.min..=span.max)
                .step_by(span.step as usize)
                .map(|value| {
                    let mut style = NoteStyle::default();
                    style.set(slider, value);
                    style.sizes(FONT_SIZE)
                })
                .collect();
            let (moved, still): (Vec<u32>, Vec<u32>) = sizes
                .iter()
                .map(|s| match slider {
                    Slider::HeadingSize => (s.heading, s.body),
                    _ => (s.body, s.heading),
                })
                .unzip();
            assert!(moved.is_sorted_by(|a, b| a < b), "{slider:?}: {moved:?}");
            assert!(moved.contains(&FONT_SIZE));
            assert!(still.iter().all(|&size| size == FONT_SIZE));
        }
    }
}
