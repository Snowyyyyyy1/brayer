//! [INPUT]: depends on crate::device::{DeviceEvent, Matrix, PathCmd, StrokeState, TextEventKind}, crate::geom::{self, Point, Rect}, and serde_json
//! [OUTPUT]: provides DrawItem, Drawing, ImageInfo, BBoxEntry, drawings, bboxlog, images, and JSON serializers
//! [POS]: vector drawings, bboxlog, and image info extractor built on the DeviceEvent stream
//! [PROTOCOL]: Update this header on change, then check ../README.md

use crate::device::{DeviceEvent, Matrix, PathCmd, StrokeState, TextEventKind};
use crate::geom::{self, Point, Rect};
use serde_json::{Value, json};

const COORD_EPS: f32 = 1e-3;

#[derive(Clone, Debug, PartialEq)]
pub enum DrawItem {
    Line(Point, Point),
    Rect(Rect),
    Quad([Point; 4]),
    Curve(Point, Point, Point, Point),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Drawing {
    pub kind: &'static str,
    pub rect: Rect,
    pub items: Vec<DrawItem>,
    pub fill: Option<[f32; 3]>,
    pub fill_opacity: Option<f32>,
    pub color: Option<[f32; 3]>,
    pub stroke_opacity: Option<f32>,
    pub width: Option<f32>,
    pub even_odd: Option<bool>,
    pub close_path: Option<bool>,
    pub line_cap: Option<[i32; 3]>,
    pub line_join: Option<i32>,
    pub dashes: Option<String>,
    pub seqno: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ImageInfo {
    pub bbox: Rect,
    pub width: i32,
    pub height: i32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BBoxEntry {
    pub kind: &'static str,
    pub bbox: Rect,
}

/// Extracts vector drawings from painting events in PyMuPDF `get_drawings()` shape.
pub fn drawings(events: &[DeviceEvent], _page_rect: Rect) -> Vec<Drawing> {
    let mut out = Vec::new();
    for event in events {
        match event {
            DeviceEvent::FillPath { seqno, cmds, ctm, color, alpha, even_odd, .. } => {
                let (items, _) = convert_path(cmds, ctm, true);
                if items.is_empty() {
                    continue;
                }
                out.push(Drawing {
                    kind: "f",
                    rect: items_rect(&items),
                    items,
                    fill: *color,
                    fill_opacity: Some(*alpha),
                    color: None,
                    stroke_opacity: None,
                    width: None,
                    even_odd: Some(*even_odd),
                    close_path: None,
                    line_cap: None,
                    line_join: None,
                    dashes: None,
                    seqno: *seqno,
                });
            }
            DeviceEvent::StrokePath { seqno, cmds, ctm, color, alpha, stroke, .. } => {
                push_stroked(&mut out, "s", *seqno, cmds, ctm, None, None, None, *color, *alpha, stroke);
                // Match PyMuPDF JM_get_drawings: merge a fill immediately followed by a stroke of the
                // exact same path into a single `"fs"` drawing, preserving the fill's `seqno`.
                if out.len() >= 2 {
                    let last_idx = out.len() - 1;
                    let can_merge = out[last_idx - 1].kind == "f"
                        && out[last_idx].kind == "s"
                        && out[last_idx - 1].rect == out[last_idx].rect
                        && out[last_idx - 1].items == out[last_idx].items;
                    if can_merge {
                        let stroke_d = out.pop().unwrap();
                        let fill_d = out.last_mut().unwrap();
                        fill_d.kind = "fs";
                        fill_d.color = stroke_d.color;
                        fill_d.stroke_opacity = stroke_d.stroke_opacity;
                        fill_d.width = stroke_d.width;
                        fill_d.close_path = stroke_d.close_path;
                        fill_d.line_cap = stroke_d.line_cap;
                        fill_d.line_join = stroke_d.line_join;
                        fill_d.dashes = stroke_d.dashes;
                    }
                }
            }
            DeviceEvent::FillStrokePath {
                fill_seqno, cmds, ctm, fill_color, fill_alpha,
                stroke_color, stroke_alpha, even_odd, stroke, ..
            } => {
                push_stroked(
                    &mut out, "fs", *fill_seqno, cmds, ctm,
                    *fill_color, Some(*fill_alpha), Some(*even_odd),
                    *stroke_color, *stroke_alpha, stroke,
                );
            }
            DeviceEvent::FillShade { .. }
            | DeviceEvent::FillImage { .. }
            | DeviceEvent::TextObject { .. } => {}
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn push_stroked(
    out: &mut Vec<Drawing>,
    kind: &'static str,
    seqno: usize,
    cmds: &[(PathCmd, bool)],
    ctm: &Matrix,
    fill: Option<[f32; 3]>,
    fill_opacity: Option<f32>,
    even_odd: Option<bool>,
    color: Option<[f32; 3]>,
    stroke_alpha: f32,
    stroke: &StrokeState,
) {
    let (items, closed) = convert_path(cmds, ctm, false);
    if items.is_empty() {
        return;
    }
    let scale = ctm_scale(ctm);
    out.push(Drawing {
        kind,
        rect: items_rect(&items),
        items,
        fill,
        fill_opacity,
        color,
        stroke_opacity: Some(stroke_alpha),
        width: Some(stroke.width * scale),
        even_odd,
        close_path: Some(closed),
        line_cap: Some([stroke.cap, stroke.cap, stroke.cap]),
        line_join: Some(stroke.join),
        dashes: Some(format_dashes(stroke, scale)),
        seqno,
    });
}

/// Emits bounding-box log entries strictly aligned 1-to-1 with MuPDF `seqno` order.
pub fn bboxlog(events: &[DeviceEvent], _page_rect: Rect) -> Vec<BBoxEntry> {
    let mut keyed: Vec<(usize, BBoxEntry)> = Vec::with_capacity(events.len());
    for event in events {
        match event {
            DeviceEvent::FillPath { seqno, cmds, ctm, .. } => {
                keyed.push((*seqno, BBoxEntry { kind: "fill-path", bbox: bound_path(cmds, ctm) }));
            }
            DeviceEvent::StrokePath { seqno, cmds, ctm, stroke, .. } => {
                keyed.push((*seqno, BBoxEntry { kind: "stroke-path", bbox: bound_stroked_path(cmds, ctm, stroke) }));
            }
            DeviceEvent::FillStrokePath { fill_seqno, stroke_seqno, cmds, ctm, stroke, .. } => {
                keyed.push((*fill_seqno, BBoxEntry { kind: "fill-path", bbox: bound_path(cmds, ctm) }));
                keyed.push((*stroke_seqno, BBoxEntry { kind: "stroke-path", bbox: bound_stroked_path(cmds, ctm, stroke) }));
            }
            DeviceEvent::FillShade { seqno, bbox, .. } => {
                keyed.push((*seqno, BBoxEntry { kind: "fill-shade", bbox: *bbox }));
            }
            DeviceEvent::FillImage { seqno, ctm, is_mask, .. } => {
                let kind = if *is_mask { "fill-imgmask" } else { "fill-image" };
                keyed.push((*seqno, BBoxEntry { kind, bbox: geom::transform([0.0, 0.0, 1.0, 1.0], ctm) }));
            }
            DeviceEvent::TextObject { seqno, kind, bbox, .. } => {
                let name = match kind {
                    TextEventKind::Fill => "fill-text",
                    TextEventKind::Stroke => "stroke-text",
                    TextEventKind::Ignore => "ignore-text",
                };
                keyed.push((*seqno, BBoxEntry { kind: name, bbox: *bbox }));
            }
        }
    }
    keyed.sort_by_key(|(seqno, _)| *seqno);
    keyed.into_iter().map(|(_, entry)| entry).collect()
}

/// Extracts rasterized image blocks (both `FillImage` and `FillShade`) matching MuPDF stext.
pub fn images(events: &[DeviceEvent], page_rect: Rect) -> Vec<ImageInfo> {
    let mut out = Vec::new();
    for event in events {
        match event {
            DeviceEvent::FillImage { ctm, scissor, alpha, width, height, .. } if *alpha >= 0.5 => {
                let clipped = geom::intersect(geom::transform([0.0, 0.0, 1.0, 1.0], ctm), *scissor);
                if !geom::is_empty(clipped) {
                    out.push(ImageInfo { bbox: clipped, width: *width, height: *height });
                }
            }
            DeviceEvent::FillShade { bbox, scissor, alpha, .. } if *alpha >= 0.5 => {
                let clipped = geom::intersect(geom::intersect(*bbox, *scissor), page_rect);
                if geom::is_empty(clipped) || !clipped.iter().all(|v| v.is_finite()) {
                    continue;
                }
                let rounded = [clipped[0].floor(), clipped[1].floor(), clipped[2].ceil(), clipped[3].ceil()];
                let w = (rounded[2] - rounded[0]).clamp(0.0, i32::MAX as f32) as i32;
                let h = (rounded[3] - rounded[1]).clamp(0.0, i32::MAX as f32) as i32;
                if !geom::is_empty(rounded) && w > 0 && h > 0 {
                    out.push(ImageInfo { bbox: rounded, width: w, height: h });
                }
            }
            _ => {}
        }
    }
    out
}

/// Serializes drawings to a PyMuPDF-compatible JSON array.
pub fn drawings_to_json(items: &[Drawing]) -> Value {
    Value::Array(
        items
            .iter()
            .map(|d| {
                let draw_items: Vec<Value> = d.items.iter().map(draw_item_to_json).collect();
                json!({
                    "type": d.kind,
                    "rect": rect_to_json(d.rect),
                    "items": draw_items,
                    "fill": d.fill,
                    "fill_opacity": d.fill_opacity,
                    "color": d.color,
                    "stroke_opacity": d.stroke_opacity,
                    "width": d.width,
                    "even_odd": d.even_odd,
                    "closePath": d.close_path,
                    "lineCap": d.line_cap,
                    "lineJoin": d.line_join,
                    "dashes": d.dashes,
                    "seqno": d.seqno,
                })
            })
            .collect(),
    )
}

/// Serializes bboxlog entries as `[kind, [x0, y0, x1, y1]]` tuples.
pub fn bboxlog_to_json(items: &[BBoxEntry]) -> Value {
    Value::Array(items.iter().map(|e| json!([e.kind, rect_to_json(e.bbox)])).collect())
}

/// Serializes image blocks as `{"bbox": [x0, y0, x1, y1], "width": w, "height": h}`.
pub fn images_to_json(items: &[ImageInfo]) -> Value {
    Value::Array(
        items
            .iter()
            .map(|img| json!({ "bbox": rect_to_json(img.bbox), "width": img.width, "height": img.height }))
            .collect(),
    )
}

// --- Path transformation & rect/quad collapsing -------------------------------------------------

/// Converts `fz_path` commands into page-space `DrawItem`s, collapsing 4-line rectangles/quads.
fn convert_path(cmds: &[(PathCmd, bool)], ctm: &Matrix, implicit_close: bool) -> (Vec<DrawItem>, bool) {
    let mut out = Vec::new();
    let mut sub_items: Vec<DrawItem> = Vec::new();
    let mut any_closed = false;

    let origin = geom::point((0.0, 0.0), ctm);
    let mut begin = origin;
    let mut cur = origin;

    for &(cmd, closed) in cmds {
        match cmd {
            PathCmd::Move(p) => {
                flush_subpath(&mut sub_items, false, implicit_close, &mut out, &mut any_closed);
                let pt = geom::point(p, ctm);
                begin = pt;
                cur = pt;
            }
            PathCmd::Line(p) => {
                let pt = geom::point(p, ctm);
                sub_items.push(DrawItem::Line(cur, pt));
                cur = pt;
                if closed {
                    flush_subpath(&mut sub_items, true, implicit_close, &mut out, &mut any_closed);
                    cur = begin;
                }
            }
            PathCmd::Curve([c1, c2, end]) => {
                let p1 = geom::point(c1, ctm);
                let p2 = geom::point(c2, ctm);
                let p3 = geom::point(end, ctm);
                sub_items.push(DrawItem::Curve(cur, p1, p2, p3));
                cur = p3;
                if closed {
                    flush_subpath(&mut sub_items, true, implicit_close, &mut out, &mut any_closed);
                    cur = begin;
                }
            }
            PathCmd::Rect(a, b) => {
                flush_subpath(&mut sub_items, false, implicit_close, &mut out, &mut any_closed);
                let corners = [
                    geom::point((a.0, a.1), ctm),
                    geom::point((b.0, a.1), ctm),
                    geom::point((b.0, b.1), ctm),
                    geom::point((a.0, b.1), ctm),
                ];
                out.push(rect_or_quad(corners));
                begin = corners[0];
                cur = corners[0];
            }
        }
    }

    flush_subpath(&mut sub_items, false, implicit_close, &mut out, &mut any_closed);
    (out, any_closed)
}

/// Flushes one accumulated subpath, collapsing closed 4-edge straight subpaths into `Rect`/`Quad`.
fn flush_subpath(
    sub_items: &mut Vec<DrawItem>,
    sub_closed: bool,
    implicit_close: bool,
    out: &mut Vec<DrawItem>,
    any_closed: &mut bool,
) {
    if sub_items.is_empty() {
        return;
    }
    if sub_closed {
        *any_closed = true;
    }
    if let Some(collapsed) = try_collapse_quad_or_rect(sub_items, sub_closed || implicit_close) {
        out.push(collapsed);
        sub_items.clear();
    } else {
        out.append(sub_items);
    }
}

/// Matches PyMuPDF's `jm_checkrect`/`jm_checkquad`: collapses 3 lines + close or 4 closed lines.
fn try_collapse_quad_or_rect(sub_items: &[DrawItem], is_closed: bool) -> Option<DrawItem> {
    let pts: [Point; 4] = match sub_items {
        [DrawItem::Line(p0, p1), DrawItem::Line(_, p2), DrawItem::Line(_, p3)]
            if is_closed && !points_close(*p3, *p0, COORD_EPS) =>
        {
            [*p0, *p1, *p2, *p3]
        }
        [
            DrawItem::Line(p0, p1),
            DrawItem::Line(_, p2),
            DrawItem::Line(_, p3),
            DrawItem::Line(_, p4),
        ] if points_close(*p4, *p0, COORD_EPS) => [*p0, *p1, *p2, *p3],
        _ => return None,
    };

    if is_axis_aligned_rect(pts, COORD_EPS) {
        Some(DrawItem::Rect(rect_of_points(&pts)))
    } else if is_convex_quad(pts) {
        Some(DrawItem::Quad(pts))
    } else {
        None
    }
}

/// Emits an axis-aligned `Rect` when corners align with page axes within `COORD_EPS`, else `Quad`.
fn rect_or_quad(corners: [Point; 4]) -> DrawItem {
    if is_axis_aligned_rect(corners, COORD_EPS) {
        DrawItem::Rect(rect_of_points(&corners))
    } else {
        DrawItem::Quad(corners)
    }
}

/// Returns true when 4 cyclic corners form an axis-aligned rectangle (0/90/180/270 deg).
fn is_axis_aligned_rect(pts: [Point; 4], eps: f32) -> bool {
    let horiz_first = (pts[0].1 - pts[1].1).abs() <= eps
        && (pts[1].0 - pts[2].0).abs() <= eps
        && (pts[2].1 - pts[3].1).abs() <= eps
        && (pts[3].0 - pts[0].0).abs() <= eps;
    let vert_first = (pts[0].0 - pts[1].0).abs() <= eps
        && (pts[1].1 - pts[2].1).abs() <= eps
        && (pts[2].0 - pts[3].0).abs() <= eps
        && (pts[3].1 - pts[0].1).abs() <= eps;
    horiz_first || vert_first
}

/// Returns true when 4 cyclic points form a non-self-intersecting strictly convex quadrilateral.
fn is_convex_quad(pts: [Point; 4]) -> bool {
    let cross = |a: Point, b: Point, c: Point| -> f64 {
        let abx = f64::from(b.0) - f64::from(a.0);
        let aby = f64::from(b.1) - f64::from(a.1);
        let bcx = f64::from(c.0) - f64::from(b.0);
        let bcy = f64::from(c.1) - f64::from(b.1);
        abx * bcy - aby * bcx
    };
    let c = [
        cross(pts[0], pts[1], pts[2]),
        cross(pts[1], pts[2], pts[3]),
        cross(pts[2], pts[3], pts[0]),
        cross(pts[3], pts[0], pts[1]),
    ];
    c.iter().all(|&v| v > 0.0) || c.iter().all(|&v| v < 0.0)
}

fn points_close(a: Point, b: Point, eps: f32) -> bool {
    (a.0 - b.0).abs() <= eps && (a.1 - b.1).abs() <= eps
}

fn rect_of_points(pts: &[Point]) -> Rect {
    let (mut min_x, mut min_y) = (f32::INFINITY, f32::INFINITY);
    let (mut max_x, mut max_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &(x, y) in pts {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    if min_x.is_finite() { [min_x, min_y, max_x, max_y] } else { geom::EMPTY }
}

/// Computes the tight union of all vertices and Bezier control points across `items`.
fn items_rect(items: &[DrawItem]) -> Rect {
    let (mut min_x, mut min_y) = (f32::INFINITY, f32::INFINITY);
    let (mut max_x, mut max_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    let mut include = |p: Point| {
        min_x = min_x.min(p.0);
        min_y = min_y.min(p.1);
        max_x = max_x.max(p.0);
        max_y = max_y.max(p.1);
    };
    for item in items {
        match *item {
            DrawItem::Line(a, b) => {
                include(a);
                include(b);
            }
            DrawItem::Rect(r) => {
                include((r[0], r[1]));
                include((r[2], r[3]));
            }
            DrawItem::Quad(pts) => pts.into_iter().for_each(&mut include),
            DrawItem::Curve(p0, c1, c2, p3) => {
                [p0, c1, c2, p3].into_iter().for_each(&mut include);
            }
        }
    }
    if min_x.is_finite() { [min_x, min_y, max_x, max_y] } else { geom::EMPTY }
}

// --- Stroke scaling, dashes, and fz_bound_path --------------------------------------------------

/// `fz_matrix_expansion`: square root of absolute determinant.
fn ctm_scale(ctm: &Matrix) -> f32 {
    (ctm[0] * ctm[3] - ctm[1] * ctm[2]).abs().sqrt()
}

/// `fz_matrix_max_expansion`: max absolute entry of the 2x2 linear part.
fn matrix_max_expansion(ctm: &Matrix) -> f32 {
    ctm[0].abs().max(ctm[1].abs()).max(ctm[2].abs()).max(ctm[3].abs())
}

fn clean_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Formats dash pattern in PyMuPDF syntax: `"[ ] 0"` or `"[ d0 d1 ] phase"`.
fn format_dashes(stroke: &StrokeState, scale: f32) -> String {
    if stroke.dashes.is_empty() {
        return "[ ] 0".to_string();
    }
    let mut out = String::from("[ ");
    for &d in stroke.dashes.iter() {
        out.push_str(&format!("{} ", clean_zero(d * scale)));
    }
    out.push_str(&format!("] {}", clean_zero(stroke.dash_phase * scale)));
    out
}

/// `fz_bound_path` without stroke: bounds every drawn point and curve control point.
fn bound_path(cmds: &[(PathCmd, bool)], ctm: &Matrix) -> Rect {
    let at = |p: Point| geom::point(p, ctm);
    let mut rect = geom::EMPTY;
    let mut first = true;
    // A Move counts only when a drawing command follows it.
    let mut trailing: Option<Point> = None;
    let add = |rect: &mut Rect, first: &mut bool, trailing: &mut Option<Point>, points: &[Point]| {
        for (i, p) in points.iter().enumerate() {
            if i == 0 && *first {
                *rect = [p.0, p.1, p.0, p.1];
                *first = false;
            } else {
                *rect = [rect[0].min(p.0), rect[1].min(p.1), rect[2].max(p.0), rect[3].max(p.1)];
            }
        }
        if let Some(m) = trailing.take() {
            *rect = [rect[0].min(m.0), rect[1].min(m.1), rect[2].max(m.0), rect[3].max(m.1)];
        }
    };
    for (cmd, _) in cmds {
        match *cmd {
            PathCmd::Move(p) => trailing = Some(at(p)),
            PathCmd::Line(p) => add(&mut rect, &mut first, &mut trailing, &[at(p)]),
            PathCmd::Curve(points) => add(&mut rect, &mut first, &mut trailing, &points.map(at)),
            PathCmd::Rect(a, b) => {
                trailing = Some(at(a));
                for p in [(b.0, a.1), b, (a.0, b.1)] {
                    add(&mut rect, &mut first, &mut trailing, &[at(p)]);
                }
            }
        }
    }
    rect
}

/// Returns `true` when `cmds` contains a corner join that can produce a miter spike beyond
/// `0.5 * stroke_width` (single open segments have no joins, and axis-aligned rectangles under
/// axis-aligned transforms have 90-degree corners whose exact miter extent is `0.5 * stroke_width`).
fn path_has_miter_join(cmds: &[(PathCmd, bool)], ctm: &Matrix) -> bool {
    let axis_aligned_ctm = ctm[1].abs() <= COORD_EPS && ctm[2].abs() <= COORD_EPS;
    let mut segs_in_subpath = 0usize;
    for &(cmd, closed) in cmds {
        match cmd {
            PathCmd::Move(_) => segs_in_subpath = 0,
            PathCmd::Line(_) | PathCmd::Curve(_) => {
                segs_in_subpath += 1;
                if closed || segs_in_subpath >= 2 {
                    return true;
                }
            }
            PathCmd::Rect(_, _) => {
                if !axis_aligned_ctm {
                    return true;
                }
            }
        }
    }
    false
}

/// `fz_bound_path` with stroke: expands path bounds by half stroke width and miter factor when a
/// miter join is actually present.
fn bound_stroked_path(cmds: &[(PathCmd, bool)], ctm: &Matrix, stroke: &StrokeState) -> Rect {
    let r = bound_path(cmds, ctm);
    if r == geom::EMPTY {
        return r;
    }
    let base_width = if stroke.width <= 0.0 { 1.0 } else { stroke.width };
    let half = 0.5 * base_width * matrix_max_expansion(ctm);
    let factor = if stroke.join == 0 && path_has_miter_join(cmds, ctm) {
        (stroke.miter_limit * 0.5).max(1.0)
    } else {
        1.0
    };
    let expand = half * factor;
    [r[0] - expand, r[1] - expand, r[2] + expand, r[3] + expand]
}

// --- JSON helpers -------------------------------------------------------------------------------

fn rect_to_json(r: Rect) -> Value {
    json!([r[0], r[1], r[2], r[3]])
}

fn draw_item_to_json(item: &DrawItem) -> Value {
    match *item {
        DrawItem::Line(a, b) => json!(["l", [a.0, a.1], [b.0, b.1]]),
        DrawItem::Rect(r) => json!(["re", rect_to_json(r)]),
        DrawItem::Quad([p0, p1, p2, p3]) => {
            json!(["qu", [[p0.0, p0.1], [p1.0, p1.1], [p2.0, p2.1], [p3.0, p3.1]]])
        }
        DrawItem::Curve(p0, c1, c2, p3) => {
            json!(["c", [p0.0, p0.1], [c1.0, c1.1], [c2.0, c2.1], [p3.0, p3.1]])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: Matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    const PAGE: Rect = [0.0, 0.0, 612.0, 792.0];

    fn fill_ev(seqno: usize, cmds: Vec<(PathCmd, bool)>, ctm: Matrix) -> DeviceEvent {
        DeviceEvent::FillPath {
            seqno, cmds, ctm, scissor: geom::INFINITE,
            color: Some([0.0, 0.0, 0.0]), alpha: 1.0, even_odd: false,
        }
    }

    fn stroke_ev(seqno: usize, cmds: Vec<(PathCmd, bool)>, ctm: Matrix, stroke: StrokeState) -> DeviceEvent {
        DeviceEvent::StrokePath {
            seqno, cmds, ctm, scissor: geom::INFINITE,
            color: Some([0.0, 0.0, 0.0]), alpha: 1.0, stroke,
        }
    }

    #[test]
    fn rect_cmd_axis_aligned_and_rotated() {
        let y_flip: Matrix = [1.0, 0.0, 0.0, -1.0, 0.0, 792.0];
        let rot90: Matrix = [0.0, 1.0, -1.0, 0.0, 100.0, 0.0];
        let c45 = std::f32::consts::FRAC_1_SQRT_2;
        let rot45: Matrix = [c45, c45, -c45, c45, 0.0, 0.0];
        let events = vec![
            fill_ev(0, vec![(PathCmd::Rect((10.0, 20.0), (110.0, 22.0)), false)], y_flip),
            fill_ev(1, vec![(PathCmd::Rect((0.0, 0.0), (10.0, 2.0)), false)], rot90),
            fill_ev(2, vec![(PathCmd::Rect((0.0, 0.0), (10.0, 2.0)), false)], rot45),
        ];

        let out = drawings(&events, PAGE);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].items, vec![DrawItem::Rect([10.0, 770.0, 110.0, 772.0])]);
        assert_eq!(out[0].rect, [10.0, 770.0, 110.0, 772.0]);
        assert_eq!(out[1].items, vec![DrawItem::Rect([98.0, 0.0, 100.0, 10.0])]);
        assert!(matches!(out[2].items.as_slice(), [DrawItem::Quad(_)]));
    }

    fn poly(pts: &[(f32, f32)], closed: bool) -> Vec<(PathCmd, bool)> {
        let mut cmds = Vec::with_capacity(pts.len());
        if let Some((&first, rest)) = pts.split_first() {
            cmds.push((PathCmd::Move(first), false));
            for (i, &p) in rest.iter().enumerate() {
                cmds.push((PathCmd::Line(p), closed && i + 1 == rest.len()));
            }
        }
        cmds
    }

    #[test]
    fn collapse_four_lines_to_rect_and_quad() {
        let three_closed = poly(&[(10.0, 20.0), (110.0, 20.0), (110.0, 21.5), (10.0, 21.5)], true);
        let four_returning = poly(&[(10.0, 30.0), (110.0, 30.0), (110.0, 32.0), (10.0, 32.0), (10.0, 30.0)], false);
        let c45 = std::f32::consts::FRAC_1_SQRT_2;
        let rot45: Matrix = [c45, c45, -c45, c45, 50.0, 50.0];

        let events = vec![
            fill_ev(0, three_closed.clone(), ID),
            stroke_ev(1, four_returning, ID, StrokeState::default()),
            fill_ev(2, three_closed, rot45),
        ];
        let out = drawings(&events, PAGE);
        assert_eq!(out[0].items, vec![DrawItem::Rect([10.0, 20.0, 110.0, 21.5])]);
        assert_eq!(out[1].items, vec![DrawItem::Rect([10.0, 30.0, 110.0, 32.0])]);
        assert!(matches!(out[2].items.as_slice(), [DrawItem::Quad(_)]));
    }

    #[test]
    fn open_u_collapses_on_fill_but_not_stroke_and_triangles_or_bowties_stay_lines() {
        let open_u = poly(&[(0.0, 0.0), (100.0, 0.0), (100.0, 2.0), (0.0, 2.0)], false);
        let tri_short = poly(&[(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)], true);
        let tri_explicit = poly(&[(0.0, 0.0), (10.0, 0.0), (5.0, 10.0), (0.0, 0.0)], true);
        let bowtie = poly(&[(0.0, 0.0), (10.0, 10.0), (10.0, 0.0), (0.0, 10.0), (0.0, 0.0)], false);
        let events = vec![
            fill_ev(0, open_u.clone(), ID),
            stroke_ev(1, open_u, ID, StrokeState::default()),
            stroke_ev(2, tri_short, ID, StrokeState::default()),
            stroke_ev(3, tri_explicit, ID, StrokeState::default()),
            stroke_ev(4, bowtie, ID, StrokeState::default()),
        ];

        let out = drawings(&events, PAGE);
        assert_eq!(out[0].items, vec![DrawItem::Rect([0.0, 0.0, 100.0, 2.0])]);
        assert_eq!(out[1].items.len(), 3);
        assert_eq!(out[1].close_path, Some(false));
        assert_eq!(out[2].items.len(), 2);
        assert_eq!(out[2].close_path, Some(true));
        assert_eq!(out[3].items.len(), 3);
        assert_eq!(out[3].close_path, Some(true));
        assert_eq!(out[4].items.len(), 4);
    }

    #[test]
    fn fill_stroke_fs_fields_curves_dashes_and_empty_skipped() {
        let scale2: Matrix = [2.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let dashed = StrokeState {
            width: 1.5, cap: 2, join: 1, miter_limit: 4.0,
            dashes: std::sync::Arc::from([3.0f32, 2.0]), dash_phase: 1.0,
        };
        let events = vec![
            DeviceEvent::FillPath {
                seqno: 10,
                cmds: vec![(PathCmd::Rect((0.0, 0.0), (5.0, 5.0)), false)],
                ctm: ID, scissor: geom::INFINITE,
                color: Some([0.1, 0.2, 0.3]), alpha: 0.8, even_odd: true,
            },
            DeviceEvent::StrokePath {
                seqno: 11,
                cmds: vec![
                    (PathCmd::Move((0.0, 0.0)), false),
                    (PathCmd::Curve([(2.0, 10.0), (8.0, -4.0), (10.0, 0.0)]), false),
                ],
                ctm: ID, scissor: geom::INFINITE,
                color: Some([0.4, 0.5, 0.6]), alpha: 0.9, stroke: StrokeState::default(),
            },
            DeviceEvent::FillStrokePath {
                fill_seqno: 12, stroke_seqno: 13,
                cmds: vec![(PathCmd::Rect((0.0, 0.0), (5.0, 5.0)), false)],
                ctm: scale2, scissor: geom::INFINITE,
                fill_color: Some([1.0, 1.0, 0.0]), fill_alpha: 0.7,
                stroke_color: Some([0.0, 0.0, 1.0]), stroke_alpha: 0.6,
                even_odd: false, stroke: dashed,
            },
            fill_ev(14, vec![(PathCmd::Move((5.0, 5.0)), false)], ID),
        ];

        let out = drawings(&events, PAGE);
        assert_eq!(out.len(), 3);

        // Fill-only ("f")
        assert_eq!(out[0].kind, "f");
        assert_eq!(out[0].fill, Some([0.1, 0.2, 0.3]));
        assert_eq!(out[0].fill_opacity, Some(0.8));
        assert_eq!(out[0].even_odd, Some(true));
        assert!(out[0].color.is_none() && out[0].stroke_opacity.is_none() && out[0].width.is_none());
        assert!(out[0].line_cap.is_none() && out[0].line_join.is_none() && out[0].dashes.is_none() && out[0].close_path.is_none());

        // Stroke-only ("s") with curve control points included in rect
        assert_eq!(out[1].kind, "s");
        assert!(out[1].fill.is_none() && out[1].fill_opacity.is_none() && out[1].even_odd.is_none());
        assert_eq!(out[1].rect, [0.0, -4.0, 10.0, 10.0]);
        assert_eq!(out[1].line_cap, Some([0, 0, 0]));
        assert_eq!(out[1].dashes.as_deref(), Some("[ ] 0"));
        assert_eq!(out[1].close_path, Some(false));

        // Fill+stroke ("fs")
        assert_eq!(out[2].kind, "fs");
        assert_eq!(out[2].seqno, 12);
        assert_eq!(out[2].width, Some(3.0));
        assert_eq!(out[2].line_cap, Some([2, 2, 2]));
        assert_eq!(out[2].line_join, Some(1));
        assert_eq!(out[2].dashes.as_deref(), Some("[ 6 4 ] 2"));
        assert_eq!(out[2].fill, Some([1.0, 1.0, 0.0]));
        assert_eq!(out[2].color, Some([0.0, 0.0, 1.0]));
    }

    #[test]
    fn bboxlog_seqno_order_all_callbacks_and_stroke_expansion() {
        let line = vec![(PathCmd::Move((0.0, 10.0)), false), (PathCmd::Line((20.0, 10.0)), false)];
        let events = vec![
            DeviceEvent::TextObject { seqno: 7, kind: TextEventKind::Ignore, bbox: [1.0, 2.0, 3.0, 4.0], glyphs: 0..1 },
            DeviceEvent::FillPath {
                seqno: 0, cmds: vec![(PathCmd::Rect((10.0, 10.0), (50.0, 20.0)), false)],
                ctm: ID, scissor: [15.0, 15.0, 20.0, 18.0], color: None, alpha: 1.0, even_odd: false,
            },
            DeviceEvent::FillStrokePath {
                fill_seqno: 1, stroke_seqno: 2, cmds: line.clone(), ctm: ID, scissor: geom::INFINITE,
                fill_color: None, fill_alpha: 1.0, stroke_color: None, stroke_alpha: 1.0, even_odd: false,
                stroke: StrokeState { width: 2.0, join: 1, ..StrokeState::default() },
            },
            DeviceEvent::FillShade { seqno: 3, bbox: geom::INFINITE, scissor: geom::INFINITE, alpha: 1.0 },
            DeviceEvent::FillImage {
                seqno: 4, ctm: [100.0, 0.0, 0.0, 50.0, 10.0, 20.0],
                scissor: geom::INFINITE, alpha: 1.0, width: 200, height: 100, is_mask: false,
            },
            DeviceEvent::FillImage {
                seqno: 5, ctm: [10.0, 0.0, 0.0, 10.0, 0.0, 0.0],
                scissor: geom::INFINITE, alpha: 1.0, width: 10, height: 10, is_mask: true,
            },
            DeviceEvent::TextObject { seqno: 6, kind: TextEventKind::Fill, bbox: [5.0, 6.0, 7.0, 8.0], glyphs: 0..2 },
            DeviceEvent::TextObject { seqno: 8, kind: TextEventKind::Stroke, bbox: [9.0, 10.0, 11.0, 12.0], glyphs: 2..3 },
            stroke_ev(9, line.clone(), ID, StrokeState { width: 2.0, join: 0, miter_limit: 10.0, ..StrokeState::default() }),
            stroke_ev(10, line, [2.0, 0.0, 0.0, 2.0, 0.0, 0.0], StrokeState { width: 0.0, join: 2, ..StrokeState::default() }),
            stroke_ev(
                11,
                vec![
                    (PathCmd::Move((0.0, 10.0)), false),
                    (PathCmd::Line((20.0, 10.0)), false),
                    (PathCmd::Line((0.0, 12.0)), false),
                ],
                ID,
                StrokeState { width: 2.0, join: 0, miter_limit: 10.0, ..StrokeState::default() },
            ),
            stroke_ev(
                12,
                vec![(PathCmd::Rect((10.0, 10.0), (50.0, 20.0)), false)],
                ID,
                StrokeState { width: 4.0, join: 0, miter_limit: 10.0, ..StrokeState::default() },
            ),
        ];

        let log = bboxlog(&events, PAGE);
        let kinds: Vec<&str> = log.iter().map(|e| e.kind).collect();
        assert_eq!(kinds, vec![
            "fill-path", "fill-path", "stroke-path", "fill-shade", "fill-image",
            "fill-imgmask", "fill-text", "ignore-text", "stroke-text",
            "stroke-path", "stroke-path", "stroke-path", "stroke-path",
        ]);
        assert_eq!(log[0].bbox, [10.0, 10.0, 50.0, 20.0]);
        assert_eq!(log[1].bbox, [0.0, 10.0, 20.0, 10.0]);
        assert_eq!(log[2].bbox, [-1.0, 9.0, 21.0, 11.0]);
        assert_eq!(log[3].bbox, geom::INFINITE);
        assert_eq!(log[4].bbox, [10.0, 20.0, 110.0, 70.0]);
        // Single open segment has no joins, so default miter_limit=10 must not inflate by 5x.
        assert_eq!(log[9].bbox, [-1.0, 9.0, 21.0, 11.0]);
        // Hairline (0 -> 1.0) * 0.5 * scale(2.0) = 1.0
        assert_eq!(log[10].bbox, [-1.0, 19.0, 41.0, 21.0]);
        // Multi-segment polyline with miter join: half(1.0) * (10.0 / 2.0) = 5.0
        assert_eq!(log[11].bbox, [-5.0, 5.0, 25.0, 17.0]);
        // Axis-aligned Rect has 90-degree corners: exact half-width(2.0) expansion.
        assert_eq!(log[12].bbox, [8.0, 8.0, 52.0, 22.0]);
    }

    #[test]
    fn images_includes_fill_image_and_fill_shade_skips_low_alpha_and_empty() {
        let ctm_box = [100.0, 0.0, 0.0, 50.0, 10.0, 20.0];
        let img = |seqno, ctm, scissor, alpha, width, height, is_mask| DeviceEvent::FillImage {
            seqno, ctm, scissor, alpha, width, height, is_mask,
        };
        let shade = |seqno, bbox, scissor, alpha| DeviceEvent::FillShade { seqno, bbox, scissor, alpha };
        let events = vec![
            img(0, ctm_box, geom::INFINITE, 1.0, 400, 200, false),
            img(1, ctm_box, [0.0, 0.0, 60.0, 45.0], 0.5, 400, 200, true),
            img(2, ctm_box, geom::INFINITE, 0.49, 400, 200, false),
            img(3, [10.0, 0.0, 0.0, 10.0, 0.0, 0.0], [50.0, 50.0, 100.0, 100.0], 1.0, 10, 10, false),
            shade(4, geom::INFINITE, [10.2, 20.8, 100.1, 200.3], 0.9),
            shade(5, [0.0, 0.0, 50.0, 50.0], geom::INFINITE, 0.2),
            shade(6, [10.4, 10.0, 20.0, 20.0], [0.0, 0.0, 10.2, 20.0], 1.0),
        ];

        assert_eq!(images(&events, PAGE), vec![
            ImageInfo { bbox: [10.0, 20.0, 110.0, 70.0], width: 400, height: 200 },
            ImageInfo { bbox: [10.0, 20.0, 60.0, 45.0], width: 400, height: 200 },
            ImageInfo { bbox: [10.0, 20.0, 101.0, 201.0], width: 91, height: 181 },
        ]);
    }

    #[test]
    fn json_roundtrip_shapes() {
        let d = Drawing {
            kind: "fs", rect: [0.0, 0.0, 10.0, 20.0],
            items: vec![
                DrawItem::Line((0.0, 0.0), (10.0, 0.0)),
                DrawItem::Rect([0.0, 1.0, 10.0, 2.0]),
                DrawItem::Quad([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]),
                DrawItem::Curve((0.0, 0.0), (1.0, 2.0), (3.0, 4.0), (5.0, 6.0)),
            ],
            fill: Some([1.0, 0.0, 0.0]), fill_opacity: Some(1.0),
            color: Some([0.0, 0.0, 0.0]), stroke_opacity: Some(0.5),
            width: Some(2.0), even_odd: Some(false), close_path: Some(true),
            line_cap: Some([1, 1, 1]), line_join: Some(2),
            dashes: Some("[ ] 0".to_string()), seqno: 42,
        };

        let dj = drawings_to_json(&[d]);
        assert_eq!(dj[0]["type"], "fs");
        assert_eq!(dj[0]["rect"], json!([0.0, 0.0, 10.0, 20.0]));
        assert_eq!(dj[0]["items"][0], json!(["l", [0.0, 0.0], [10.0, 0.0]]));
        assert_eq!(dj[0]["items"][1], json!(["re", [0.0, 1.0, 10.0, 2.0]]));
        assert_eq!(dj[0]["items"][2], json!(["qu", [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]]));
        assert_eq!(dj[0]["items"][3], json!(["c", [0.0, 0.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]));
        assert_eq!(dj[0]["closePath"], true);
        assert_eq!(dj[0]["lineCap"], json!([1, 1, 1]));
        assert_eq!(dj[0]["lineJoin"], 2);
        assert_eq!(dj[0]["dashes"], "[ ] 0");
        assert_eq!(dj[0]["seqno"], 42);

        let bj = bboxlog_to_json(&[BBoxEntry { kind: "fill-path", bbox: [1.0, 2.0, 3.0, 4.0] }]);
        assert_eq!(bj, json!([["fill-path", [1.0, 2.0, 3.0, 4.0]]]));

        let ij = images_to_json(&[ImageInfo { bbox: [1.0, 2.0, 3.0, 4.0], width: 100, height: 200 }]);
        assert_eq!(ij, json!([{"bbox": [1.0, 2.0, 3.0, 4.0], "width": 100, "height": 200}]));
    }
}
