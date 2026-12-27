//! The header: the line along the window's top, beside the rail. Over the sidebar a
//! button names the vault and lists the others, the one after it folds the sidebar, and
//! the rest shows where the open note is. The button at the end opens the settings.

use std::borrow::Cow;
use std::path::{Component, Path};

use crate::paint::{BarCtx, fit_label, header_font_size, push_button_light, text_cmd};
use crate::pane::{Columns, divider_line};
use crate::platform::freetype::{Face, FaceKey, FontStyle, Metrics};
use crate::platform::geom::Rect;
use crate::platform::{pixel, shape};
use crate::render::display::{DisplayList, DrawCmd, RoundedCorners};
use crate::scale::Scale;
use crate::theme::{
    FOREGROUND, HEADER_BUTTON, HEADER_BUTTON_PAD, HEADER_CHEVRON, HEADER_GAP, HEADER_ICON_H,
    HEADER_ICON_RADIUS, HEADER_ICON_W, HEADER_VPAD, SETTINGS_ICON_H, SETTINGS_ICON_KNOB,
    SETTINGS_ICON_W, TAB_ACTIVE_TEXT, TAB_BUTTON_HOVER_COVER, TAB_BUTTON_HOVER_INK,
    TAB_INACTIVE_TEXT, TAB_PAD_X, TAB_TOP_GAP, TOP_BAR_BG, TREE_PAD,
};

/// What stands between two folders of a path, and between the last and the note.
const SEPARATOR: &str = " / ";
/// What stands for the folders a narrow header leaves out.
const CUT: &str = "… / ";

/// A part of the header a press acts on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeaderPart {
    /// The vault's name: list the other vaults.
    Vault,
    /// Fold the sidebar away, or bring it back.
    Sidebar,
    /// Open the settings panel.
    Settings,
}

/// The pixel height of the header: the body line `m` with a little space above and
/// below, and at the top the gap that stands between the header and the tabs, so its
/// contents are as far from the window's edge as from the active tab.
pub(crate) fn height(m: Metrics, scale: Scale) -> i32 {
    scale.px(TAB_TOP_GAP) + m.line_height + 2 * scale.px(HEADER_VPAD)
}

/// Where the header's parts are. The painter and the pointer both read it.
#[derive(Clone, Copy)]
pub(crate) struct HeaderLayout {
    header: Rect,
    /// The button over the sidebar, None while the sidebar is folded away.
    vault: Option<Rect>,
    sidebar: Rect,
    /// The button at the header's end, empty in a header with no room for it.
    settings: Rect,
    path: Rect,
}

impl HeaderLayout {
    /// Lay the header out over `cols`. The button that folds the sidebar ends the
    /// sidebar's part of the line, and leads the path once the sidebar is folded.
    pub(crate) fn new(cols: &Columns, scale: Scale) -> Self {
        let header = cols.header;
        let top = scale.px(TAB_TOP_GAP).min(header.h);
        let row = Rect {
            y: header.y + top,
            h: header.h - top,
            ..header
        };
        let side = scale.px(HEADER_BUTTON).min(row.h);
        let y = row.y + (row.h - side) / 2;
        let end = header.x + header.w;
        let pad = scale.px(TREE_PAD);
        let gap = scale.px(HEADER_GAP);
        let x = header.x + pad;
        // With the sidebar shown the path starts where the label of the first tab does.
        let (vault, sidebar_x, path_x) = match cols.splitters[0] {
            Some(splitter) => {
                let sidebar_x = (splitter.x.min(end) - pad - side).max(x);
                let vault = Rect {
                    x,
                    y,
                    w: (sidebar_x - gap - x).max(0),
                    h: side,
                };
                let line = divider_line(splitter, scale);
                let path_x = line.x + line.w + scale.px(TAB_PAD_X);
                (Some(vault), sidebar_x, path_x)
            }
            None => (None, x, x + side + gap),
        };
        let sidebar = Rect {
            x: sidebar_x,
            y,
            w: side.min((end - sidebar_x).max(0)),
            h: side,
        };
        let settings_x = end - pad - side;
        let settings = Rect {
            x: settings_x,
            y,
            w: if settings_x >= path_x { side } else { 0 },
            h: side,
        };
        let path = Rect {
            x: path_x,
            w: (settings_x - gap - path_x).max(0),
            ..row
        };
        Self {
            header,
            vault,
            sidebar,
            settings,
            path,
        }
    }

    pub(crate) fn part_at(&self, px: f32, py: f32) -> Option<HeaderPart> {
        if self.sidebar.contains(px, py) {
            Some(HeaderPart::Sidebar)
        } else if self.settings.contains(px, py) {
            Some(HeaderPart::Settings)
        } else if self.vault.is_some_and(|r| r.contains(px, py)) {
            Some(HeaderPart::Vault)
        } else {
            None
        }
    }

    /// Where the list of vaults opens: under the button that names this one.
    pub(crate) fn menu_at(&self) -> Option<(i32, i32)> {
        let vault = self.vault?;
        Some((vault.x, self.header.y + self.header.h))
    }

    /// Where the settings panel's top-right corner goes: under the button that opens it.
    pub(crate) fn settings_at(&self) -> (i32, i32) {
        let right = self.settings.x + self.settings.w;
        (right, self.header.y + self.header.h)
    }
}

/// The note the path leads to.
pub(crate) struct NotePath<'a> {
    /// What it is in, outermost first, each followed by the separator.
    folders: String,
    name: &'a str,
}

impl<'a> NotePath<'a> {
    /// The path to `tab`, given as its label and its file, from the vault's `root`.
    /// `vault` is the vault's name where no button shows it: it leads the path, and is
    /// all of it with no tab open.
    pub(crate) fn new(
        tab: Option<(&'a str, Option<&Path>)>,
        root: Option<&Path>,
        vault: Option<&'a str>,
    ) -> Option<Self> {
        let Some((name, file)) = tab else {
            return vault.map(|name| Self {
                folders: String::new(),
                name,
            });
        };
        Some(Self {
            folders: folders(file, root, vault),
            name,
        })
    }
}

/// The folders `file` is in, each followed by the separator: from the vault's `root`,
/// after `vault`'s name if given, or from the file system's root for a file outside
/// the vault.
fn folders(file: Option<&Path>, root: Option<&Path>, vault: Option<&str>) -> String {
    let from_root = file
        .zip(root)
        .and_then(|(file, root)| file.strip_prefix(root).ok());
    let outside = file.is_some() && from_root.is_none();
    let mut out = String::new();
    if let Some(vault) = vault.filter(|_| !outside) {
        out.push_str(vault);
        out.push_str(SEPARATOR);
    }
    let parent = from_root.or(file).and_then(Path::parent);
    for part in parent.into_iter().flat_map(Path::components) {
        if part == Component::RootDir {
            out.push_str("/ ");
        } else {
            out.push_str(&part.as_os_str().to_string_lossy());
            out.push_str(SEPARATOR);
        }
    }
    out
}

/// `folders` in at most `max_w` pixels, leaving out the outermost ones first.
fn fit_folders<'a>(face: &Face, folders: &'a str, max_w: i32) -> Cow<'a, str> {
    let fits = |s: &str| shape::text_advance(face, s).ceil() as i32 <= max_w;
    if fits(folders) {
        return Cow::Borrowed(folders);
    }
    let mut rest = folders;
    while let Some((_, inner)) = rest.split_once(SEPARATOR) {
        rest = inner;
        let cut = format!("{CUT}{rest}");
        if fits(&cut) {
            return Cow::Owned(cut);
        }
    }
    Cow::Borrowed("")
}

/// What the header shows this frame.
pub(crate) struct HeaderView<'a> {
    pub layout: HeaderLayout,
    /// The open vault's name, None with no vault open.
    pub vault: Option<&'a str>,
    /// Whether there is another vault to go to.
    pub selectable: bool,
    pub hovered: Option<HeaderPart>,
    /// The path to the note in the pane used last, None when there is nothing to show.
    pub note: Option<NotePath<'a>>,
}

/// Draw the header over whatever a scrolled column left above its top.
pub(crate) fn push_header(list: &mut DisplayList, ctx: &BarCtx, view: &HeaderView) {
    let layout = &view.layout;
    list.push(DrawCmd::Fill {
        rect: layout.header,
        color: TOP_BAR_BG,
    });
    if let Some(rect) = layout.vault {
        push_vault_button(list, ctx, rect, view);
    }
    push_sidebar_button(
        list,
        ctx,
        layout.sidebar,
        view.hovered == Some(HeaderPart::Sidebar),
    );
    if layout.settings.w > 0 {
        let lit = view.hovered == Some(HeaderPart::Settings);
        push_settings_button(list, ctx, layout.settings, lit);
    }
    if let Some(note) = &view.note {
        push_path(list, ctx, layout.path, note);
    }
}

/// The vault's name, with a chevron while there is another vault to go to.
fn push_vault_button(list: &mut DisplayList, ctx: &BarCtx, rect: Rect, view: &HeaderView) {
    let scale = ctx.scale;
    if view.hovered == Some(HeaderPart::Vault) {
        push_button_light(list, ctx, rect, TOP_BAR_BG);
    }
    let pad = scale.px(HEADER_BUTTON_PAD);
    let x = rect.x + pad;
    let mut right = rect.x + rect.w - pad;
    if view.selectable {
        let side = scale.px(HEADER_CHEVRON);
        right -= side;
        list.push(DrawCmd::Chevron {
            rect: Rect {
                x: right,
                y: rect.y + (rect.h - side) / 2,
                w: side,
                h: side,
            },
            color: TAB_INACTIVE_TEXT,
            down: true,
        });
        right -= scale.px(HEADER_GAP);
    }
    let (name, color) = match view.vault {
        Some(name) => (name, FOREGROUND),
        None => ("No vault", TAB_INACTIVE_TEXT),
    };
    let at = (x, baseline(ctx, view.layout.path));
    push_label(list, ctx, at, right - x, color, name);
}

/// Draw the light of a lit icon button, and give the box in the middle of `rect` for an
/// icon of `size` logical pixels, the icon's color, and the color behind it.
fn push_icon_light(
    list: &mut DisplayList,
    ctx: &BarCtx,
    rect: Rect,
    size: (i32, i32),
    lit: bool,
) -> (Rect, u32, u32) {
    let (w, h) = (ctx.scale.px(size.0), ctx.scale.px(size.1));
    let icon = Rect {
        x: rect.x + (rect.w - w) / 2,
        y: rect.y + (rect.h - h) / 2,
        w,
        h,
    };
    if !lit {
        return (icon, TAB_INACTIVE_TEXT, TOP_BAR_BG);
    }
    push_button_light(list, ctx, rect, TOP_BAR_BG);
    let lift = pixel::tint(TOP_BAR_BG, TAB_BUTTON_HOVER_INK, TAB_BUTTON_HOVER_COVER);
    (icon, TAB_ACTIVE_TEXT, lift)
}

/// An outline `line` thick around `rect`, which it fills with `behind`.
fn push_outline(
    list: &mut DisplayList,
    rect: Rect,
    line: i32,
    radius: i32,
    (color, behind): (u32, u32),
) {
    list.push(DrawCmd::RoundRect {
        rect,
        color,
        radius,
        corners: RoundedCorners::ALL,
    });
    list.push(DrawCmd::RoundRect {
        rect: Rect {
            x: rect.x + line,
            y: rect.y + line,
            w: rect.w - 2 * line,
            h: rect.h - 2 * line,
        },
        color: behind,
        radius: (radius - line).max(0),
        corners: RoundedCorners::ALL,
    });
}

/// The button that folds the sidebar: a window with a column down its left side.
fn push_sidebar_button(list: &mut DisplayList, ctx: &BarCtx, rect: Rect, lit: bool) {
    let size = (HEADER_ICON_W, HEADER_ICON_H);
    let (icon, color, behind) = push_icon_light(list, ctx, rect, size, lit);
    let line = ctx.scale.px(1).max(1);
    let radius = ctx.scale.px(HEADER_ICON_RADIUS);
    push_outline(list, icon, line, radius, (color, behind));
    list.push(DrawCmd::Fill {
        rect: Rect {
            x: icon.x + icon.w / 3,
            w: line,
            ..icon
        },
        color,
    });
}

/// The button that opens the settings: two sliders, their knobs apart.
fn push_settings_button(list: &mut DisplayList, ctx: &BarCtx, rect: Rect, lit: bool) {
    let size = (SETTINGS_ICON_W, SETTINGS_ICON_H);
    let (icon, color, behind) = push_icon_light(list, ctx, rect, size, lit);
    let line = ctx.scale.px(1).max(1);
    let knob = ctx.scale.px(SETTINGS_ICON_KNOB);
    let from_end = icon.w / 8;
    let knobs = [
        (icon.x + icon.w - from_end - knob, icon.y),
        (icon.x + from_end, icon.y + icon.h - knob),
    ];
    for (x, y) in knobs {
        list.push(DrawCmd::Fill {
            rect: Rect {
                y: y + (knob - line) / 2,
                h: line,
                ..icon
            },
            color,
        });
        let knob = Rect {
            x,
            y,
            w: knob,
            h: knob,
        };
        push_outline(list, knob, line, knob.w / 2, (color, behind));
    }
}

/// The note's folders, muted, and its name. The name keeps its place in a narrow header
/// and the folders give way.
fn push_path(list: &mut DisplayList, ctx: &BarCtx, rect: Rect, note: &NotePath) {
    let face = ctx.fonts.face_for(text_face(ctx));
    let name_w = shape::text_advance(face, note.name).ceil() as i32;
    let folders = fit_folders(face, &note.folders, rect.w - name_w);
    let folders_w = shape::text_advance(face, &folders).ceil() as i32;
    let y = baseline(ctx, rect);
    if !folders.is_empty() {
        let at = (rect.x, y);
        push_label(list, ctx, at, folders_w, TAB_INACTIVE_TEXT, &folders);
    }
    let at = (rect.x + folders_w, y);
    push_label(list, ctx, at, rect.w - folders_w, FOREGROUND, note.name);
}

/// The face of every text in the header.
fn text_face(ctx: &BarCtx) -> FaceKey {
    FaceKey::Ui {
        size: header_font_size(ctx.body_size),
        style: FontStyle::Regular,
    }
}

/// The line every text in the header stands on, which centers it in `rect`.
fn baseline(ctx: &BarCtx, rect: Rect) -> i32 {
    let m = ctx.fonts.ui_metrics(text_face(ctx).size());
    rect.y + (rect.h - (m.ascent + m.descent)) / 2 + m.ascent
}

/// `text` from `x` on the baseline `y`, cut to `width`.
fn push_label(
    list: &mut DisplayList,
    ctx: &BarCtx,
    (x, y): (i32, i32),
    width: i32,
    color: u32,
    text: &str,
) {
    if width <= 0 {
        return;
    }
    let key = text_face(ctx);
    let text = fit_label(ctx.fonts.face_for(key), text, width).into_owned();
    let m = ctx.fonts.ui_metrics(key.size());
    list.push(text_cmd(key, x, y, x + width, color, text, m));
}

#[cfg(test)]
mod tests {
    use crate::header::*;
    use crate::pane::PaneLayout;
    use crate::platform::freetype::Fonts;
    use crate::theme::FONT_SIZE;

    fn fonts() -> Fonts {
        Fonts::at(&crate::paint::font_sizes(FONT_SIZE, FONT_SIZE)).expect("a default font")
    }

    /// The columns of a window `w` wide, with a header `h` high, in device pixels. The
    /// sidebar is 240 logical pixels wide when it is shown.
    fn columns(w: i32, h: i32, sidebar: bool, scale: Scale) -> Columns {
        let panes = PaneLayout {
            tree_width: 240,
            split_ratio: 0.5,
            tree_visible: sidebar,
            second_open: false,
        };
        panes.columns(w, scale.px(700), h, scale.px(35), scale, None)
    }

    fn drawn(ctx: &BarCtx, view: &HeaderView) -> DisplayList {
        let mut list = DisplayList::new();
        push_header(&mut list, ctx, view);
        list
    }

    fn chevrons(list: &DisplayList) -> usize {
        let is = |cmd: &&DrawCmd| matches!(cmd, DrawCmd::Chevron { .. });
        list.iter().filter(is).count()
    }

    /// The texts drawn, each with where it starts and its color.
    fn texts(list: &DisplayList) -> Vec<(&str, i32, u32)> {
        list.iter()
            .filter_map(|cmd| match cmd {
                DrawCmd::Text { text, x, color, .. } => Some((text.as_str(), *x, *color)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_path_runs_from_the_vaults_root_to_the_note() {
        let root = Some(Path::new("/home/user/notes"));
        let at = |path: &str| folders(Some(Path::new(path)), root, None);
        assert_eq!(at("/home/user/notes/Work/2026/plan.md"), "Work / 2026 / ");
        assert_eq!(at("/home/user/notes/plan.md"), "");
        // A file opened from elsewhere is named from the file system's root, a folder
        // whose name only starts like the vault's among them.
        assert_eq!(at("/srv/docs/plan.md"), "/ srv / docs / ");
        assert_eq!(at("/home/user/notes2/a.md"), "/ home / user / notes2 / ");
        let file = Some(Path::new("/srv/a.md"));
        assert_eq!(folders(file, None, None), "/ srv / ");
    }

    #[test]
    fn a_path_that_names_the_vault_starts_with_it() {
        let root = Some(Path::new("/home/user/notes"));
        let shown = |tab: Option<(&str, Option<&str>)>, vault: Option<&str>| {
            let tab = tab.map(|(label, file)| (label, file.map(Path::new)));
            NotePath::new(tab, root, vault).map(|p| format!("{}{}", p.folders, p.name))
        };
        let plan = Some(("plan", Some("/home/user/notes/Work/plan.md")));
        assert_eq!(shown(plan, Some("notes")).unwrap(), "notes / Work / plan");
        assert_eq!(shown(plan, None).unwrap(), "Work / plan");
        let new = Some(("New tab", None));
        assert_eq!(shown(new, Some("notes")).unwrap(), "notes / New tab");
        // A file from elsewhere is not in the vault.
        let outside = Some(("a", Some("/srv/a.md")));
        assert_eq!(shown(outside, Some("notes")).unwrap(), "/ srv / a");
        // With no tab open the vault is all there is to name.
        assert_eq!(shown(None, Some("notes")).unwrap(), "notes");
        assert_eq!(shown(None, None), None);
    }

    #[test]
    fn the_parts_stay_apart_and_inside_a_header_of_any_width() {
        for scale in [Scale::ONE, Scale::from_120(180), Scale::from_120(240)] {
            for w in [950, 350, 150, 60, 50, 20, 0] {
                for shown in [true, false] {
                    let cols = columns(scale.px(w), scale.px(31), shown, scale);
                    let layout = HeaderLayout::new(&cols, scale);
                    let vault = layout.vault.unwrap_or(layout.path);
                    let button = layout.sidebar;
                    let settings = layout.settings;
                    let parts = [vault, button, settings, layout.path];
                    assert!(parts.iter().all(|r| r.w >= 0 && r.h >= 0), "{w} {shown}");
                    assert_eq!(layout.vault.is_some(), shown);
                    if shown {
                        assert!(vault.w == 0 || vault.x + vault.w <= button.x, "{w}");
                    }
                    if w < 350 {
                        continue;
                    }
                    let end = cols.header.x + cols.header.w;
                    assert!(vault.x.min(button.x) >= cols.rail.x + cols.rail.w);
                    assert!(button.x + button.w <= layout.path.x);
                    assert!(layout.path.x + layout.path.w <= settings.x);
                    assert!(settings.w > 0 && settings.x + settings.w <= end);
                    if let Some(splitter) = cols.splitters[0] {
                        // The path starts on the line the first tab's label does.
                        assert!(button.x + button.w <= splitter.x);
                        let strip = cols.tab_strips[0].expect("the pane's tabs");
                        assert_eq!(layout.path.x, strip.x + scale.px(TAB_PAD_X));
                    }
                }
            }
        }
    }

    #[test]
    fn with_the_sidebar_folded_its_button_leads_a_path_that_names_the_vault() {
        let fonts = fonts();
        for scale in [Scale::ONE, Scale::from_120(180), Scale::from_120(240)] {
            let ctx = BarCtx::new(&fonts, scale, FONT_SIZE);
            let at = |sidebar: bool| {
                let cols = columns(scale.px(950), scale.px(31), sidebar, scale);
                let layout = HeaderLayout::new(&cols, scale);
                let file = Some(Path::new("/v/Work/plan.md"));
                let unnamed = (!sidebar).then_some("notes");
                let view = HeaderView {
                    layout,
                    vault: Some("notes"),
                    selectable: true,
                    hovered: None,
                    note: NotePath::new(Some(("plan", file)), Some(Path::new("/v")), unnamed),
                };
                (layout.sidebar, drawn(&ctx, &view))
            };
            let ((button, shown), (moved, folded)) = (at(true), at(false));
            let (name, x, _) = texts(&shown)[0];
            assert_eq!(name, "notes");
            assert!(x < button.x, "the button follows the vault's name");
            let (path, x, _) = texts(&folded)[0];
            assert_eq!(path, "notes / Work / ");
            assert!(moved.x + moved.w < x, "the button leads the path");
            assert_eq!((chevrons(&shown), chevrons(&folded)), (1, 0));
        }
    }

    #[test]
    fn a_narrow_header_gives_up_folders_before_the_note() {
        let fonts = fonts();
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        let file = Path::new("/v/Clients/Acme/Meetings/2026/plan.md");
        let path = folders(Some(file), Some(Path::new("/v")), None);
        let drawn = |w: i32| {
            let rect = Rect {
                x: 0,
                y: 0,
                w,
                h: 36,
            };
            let mut list = DisplayList::new();
            let note = NotePath {
                folders: path.clone(),
                name: "plan",
            };
            push_path(&mut list, &ctx, rect, &note);
            let face = ctx
                .fonts
                .ui_face(header_font_size(FONT_SIZE), FontStyle::Regular);
            for (text, x, _) in texts(&list) {
                let end = x + shape::text_advance(face, text) as i32;
                assert!(end <= w, "{text:?} ends at {end} of {w}");
            }
            let shown = texts(&list).into_iter().map(|(text, ..)| text);
            shown.collect::<String>()
        };
        assert_eq!(drawn(600), "Clients / Acme / Meetings / 2026 / plan");
        // Every narrower width shows the innermost folders, then the name alone.
        let mut before = drawn(600).chars().count();
        for w in (30..600).rev() {
            let shown = drawn(w);
            assert!(shown.ends_with("plan"), "{w}: {shown}");
            let whole = shown == "Clients / Acme / Meetings / 2026 / plan";
            assert!(
                whole || shown == "plan" || shown.starts_with(CUT),
                "{w}: {shown}"
            );
            assert!(shown.chars().count() <= before, "{w}: {shown}");
            before = shown.chars().count();
        }
        assert_eq!(drawn(30), "plan");
    }

    #[test]
    fn the_vaults_button_has_a_chevron_only_with_another_vault_to_go_to() {
        let fonts = fonts();
        let ctx = BarCtx::new(&fonts, Scale::ONE, FONT_SIZE);
        let cols = columns(950, 31, true, Scale::ONE);
        let drawn = |vault: Option<&str>, selectable: bool| {
            let view = HeaderView {
                layout: HeaderLayout::new(&cols, Scale::ONE),
                vault,
                selectable,
                hovered: None,
                note: None,
            };
            drawn(&ctx, &view)
        };
        let alone = drawn(Some("notes"), false);
        assert_eq!(chevrons(&alone), 0);
        let among = drawn(Some("notes"), true);
        assert_eq!(chevrons(&among), 1);
        let named = texts(&among);
        assert_eq!((named[0].0, named[0].2), ("notes", FOREGROUND));

        // With no vault open the button is what offers one.
        let none = drawn(None, true);
        assert_eq!(chevrons(&none), 1);
        let named = texts(&none);
        assert_eq!((named[0].0, named[0].2), ("No vault", TAB_INACTIVE_TEXT));
    }

    #[test]
    fn the_vaults_name_and_the_path_stand_on_one_line() {
        let fonts = fonts();
        for (scale, size) in [(120, 16), (150, 20), (180, 24), (240, 32)] {
            let scale = Scale::from_120(scale);
            let ctx = BarCtx::new(&fonts, scale, FONT_SIZE);
            for h in size * 2..size * 2 + 4 {
                let cols = columns(1900, h, true, scale);
                let view = HeaderView {
                    layout: HeaderLayout::new(&cols, scale),
                    vault: Some("notes"),
                    selectable: true,
                    hovered: None,
                    note: Some(NotePath {
                        folders: "Work / ".to_string(),
                        name: "plan",
                    }),
                };
                let list = drawn(&ctx, &view);
                let mut lines = list.iter().filter_map(|cmd| match cmd {
                    DrawCmd::Text { baseline, .. } => Some(*baseline),
                    _ => None,
                });
                let first = lines.next().expect("the vault's name");
                assert_eq!(lines.collect::<Vec<_>>(), [first, first], "height {h}");
            }
        }
    }

    #[test]
    fn the_text_is_as_far_from_the_windows_edge_as_from_the_active_tab() {
        for (scale, size) in [(120, 16), (150, 20), (180, 24), (240, 32)] {
            let scale = Scale::from_120(scale);
            let fonts = Fonts::at(&crate::paint::font_sizes(size, size)).expect("a default font");
            let ctx = BarCtx::new(&fonts, scale, size);
            let h = height(fonts.ui_metrics(size), scale);
            let layout = HeaderLayout::new(&columns(1900, h, true, scale), scale);
            let m = fonts.ui_metrics(header_font_size(size));
            let line = baseline(&ctx, layout.path);
            let (above, below) = (line - m.ascent, h - (line + m.descent));
            let below = below + scale.px(TAB_TOP_GAP);
            assert!((above - below).abs() <= 1, "{size}: {above} and {below}");
        }
    }

    #[test]
    fn a_press_lands_on_the_part_drawn_there() {
        let fonts = fonts();
        let h = height(fonts.ui_metrics(FONT_SIZE), Scale::ONE);
        let at = |layout: &HeaderLayout, rect: Rect| {
            let (x, y) = (rect.x + rect.w / 2, rect.y + rect.h / 2);
            layout.part_at(x as f32, y as f32)
        };
        let shown = HeaderLayout::new(&columns(950, h, true, Scale::ONE), Scale::ONE);
        let vault = shown.vault.expect("the button over the sidebar");
        assert_eq!(at(&shown, vault), Some(HeaderPart::Vault));
        assert_eq!(at(&shown, shown.sidebar), Some(HeaderPart::Sidebar));
        assert_eq!(at(&shown, shown.settings), Some(HeaderPart::Settings));
        assert_eq!(at(&shown, shown.path), None);
        assert!(shown.menu_at().is_some());
        // Folded, the vault's name is part of the path and no button.
        let folded = HeaderLayout::new(&columns(950, h, false, Scale::ONE), Scale::ONE);
        assert_eq!(at(&folded, vault), None);
        assert_eq!(at(&folded, folded.sidebar), Some(HeaderPart::Sidebar));
        assert_eq!(folded.menu_at(), None);
    }
}
