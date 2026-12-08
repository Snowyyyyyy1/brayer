//! [INPUT]: depends on `tiny-skia`, `crate::content`, `crate::encoding`, `crate::font`,
//!          `crate::interp::page_box`, `crate::pdf::{Dictionary, Document, Object, ObjectId, Stream}`,
//!          `crate::pdf::lexer`, and sibling render modules `color`, `glyph`, `image`, `shade`
//! [OUTPUT]: provides `render_page_to_pixmap` and `render_page_to_pixmap_with_cache` (pure-Rust PDF page canvas executing content
//!           streams, graphics state, ExtGState `/SMask`, paths, rect-fast-path clipping, horizontal/vertical
//!           text, cached XObjects, inline images, sub-bbox shadings, patterns, budgeted transparency groups,
//!           optional content, and visible annotations onto a `tiny_skia::Pixmap`)
//! [POS]: core rendering engine of `src/render/`; called by `crate::render::render_page_rgb` and
//!        `render_page_png` to replace PyMuPDF `page.get_pixmap`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use tiny_skia::{
    BlendMode, Color, FillRule, FilterQuality, LineCap, LineJoin, Mask, Paint, Path, PathBuilder,
    Pattern, Pixmap, PixmapPaint, Point, SpreadMode, Stroke, StrokeDash, Transform,
};

use crate::content::{self, Arg};
use crate::encoding::REPLACEMENT;
use crate::font::{self, Font};
use crate::interp::page_box;
use crate::pdf::lexer::{Parser, is_whitespace};
use crate::pdf::{Dictionary, Document, Object, ObjectId, Stream};
use crate::render::color::{PdfColorSpace, PdfFunction};
use crate::render::glyph::{RenderFontCache, ResolvedGlyph};
use crate::render::image::{decode_image_xobject, decode_inline_image};
use crate::render::shade::paint_shading_in_bounds;
use crate::render::{
    MAX_IMAGE_PIXELS, MAX_RENDER_DEPTH, MAX_RENDER_OPS, MAX_RENDER_PIXELS, RenderError,
};

// ============================================================================
// Constants & Safety Limits
// ============================================================================

/// Maximum graphics state stack depth (`q`/`Q`).
const MAX_GSTATE_DEPTH: usize = 256;

/// Maximum pixel dimension (width or height) for a single Tiling Pattern offscreen tile.
const MAX_TILE_DIM: f32 = 1024.0;

/// Maximum visible annotations rendered on one page.
const MAX_ANNOTATIONS: usize = 4096;

/// Maximum marked-content stack depth (`BMC`/`BDC`/`EMC`).
const MAX_MC_DEPTH: usize = 512;

/// Maximum cumulative decoded image pixels cached per page (~256 MiB RGBA8888).
const MAX_IMAGE_CACHE_PIXELS: usize = 64_000_000;

/// Maximum cached failed/empty image entries per page.
const MAX_IMAGE_CACHE_ENTRIES: usize = 4096;

/// Maximum cumulative offscreen transparency-group / soft-mask pixels allocated per page.
const MAX_GROUP_PIXELS: usize = 64 * 1024 * 1024;

/// Maximum intersection area for tiny sub-pixmap rect clipping before lazily materializing a full `Mask`.
const MAX_SUB_CLIP_PIXELS: u64 = 256 * 256;

// ============================================================================
// Matrix Helpers
// ============================================================================

/// Concatenates two affine transforms in PDF row-vector order: apply `first`, then `second`.
///
/// In `tiny_skia`, `Transform::from_row(a, b, c, d, e, f)` maps `(x, y)` to
/// `(a*x + c*y + e, b*x + d*y + f)` and `second.pre_concat(first)` computes `second(first(p))`.
#[inline]
fn pdf_concat(first: Transform, second: Transform) -> Transform {
    second.pre_concat(first)
}

/// Computes the page-space to top-down displayed page-point transform matching `interp.rs` & MuPDF.
fn page_to_display_transform(rect: [f32; 4], rotate: i64) -> (Transform, f32, f32) {
    let [x0, y0, x1, y1] = rect;
    let w = (x1 - x0).max(0.0);
    let h = (y1 - y0).max(0.0);
    match rotate {
        90 => (Transform::from_row(0.0, 1.0, 1.0, 0.0, -y0, -x0), h, w),
        180 => (Transform::from_row(-1.0, 0.0, 0.0, 1.0, x1, -y0), w, h),
        270 => (Transform::from_row(0.0, -1.0, -1.0, 0.0, y1, x1), h, w),
        _ => (Transform::from_row(1.0, 0.0, 0.0, -1.0, -x0, y1), w, h),
    }
}

/// Maps the 4 corners of `[x0, y0, x1, y1]` through `t` and returns their axis-aligned bounding box.
fn transform_rect_bounds(rect: [f32; 4], t: Transform) -> [f32; 4] {
    let mut pts = [
        Point::from_xy(rect[0], rect[1]),
        Point::from_xy(rect[2], rect[1]),
        Point::from_xy(rect[2], rect[3]),
        Point::from_xy(rect[0], rect[3]),
    ];
    t.map_points(&mut pts);
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in pts {
        if p.x < min_x {
            min_x = p.x;
        }
        if p.y < min_y {
            min_y = p.y;
        }
        if p.x > max_x {
            max_x = p.x;
        }
        if p.y > max_y {
            max_y = p.y;
        }
    }
    [min_x, min_y, max_x, max_y]
}

// ============================================================================
// Public Entry Point
// ============================================================================

/// Renders 0-based `page_index` of `doc` at `dpi` (optionally cropped to top-down `clip`
/// `[x0, y0, x1, y1]` in displayed page points) onto an opaque white `Pixmap`, returning
/// `(pixmap, origin_x, origin_y)` matching MuPDF's `page.get_pixmap(dpi=..., clip=...)`.
pub fn render_page_to_pixmap(
    doc: &Document,
    page_index: usize,
    dpi: f32,
    clip: Option<[f32; 4]>,
) -> Result<(Pixmap, i32, i32), RenderError> {
    let mut font_cache = RenderFontCache::new();
    render_page_to_pixmap_with_cache(doc, page_index, dpi, clip, &mut font_cache)
}

/// Same as [`render_page_to_pixmap`], reusing a caller-provided [`RenderFontCache`] across
/// pages of the same immutable `doc` so embedded font programs and glyph outlines are parsed once.
pub fn render_page_to_pixmap_with_cache(
    doc: &Document,
    page_index: usize,
    dpi: f32,
    clip: Option<[f32; 4]>,
    font_cache: &mut RenderFontCache,
) -> Result<(Pixmap, i32, i32), RenderError> {
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(RenderError(format!("invalid DPI: {dpi}")));
    }

    let pages = doc.get_pages();
    let page_id = pages
        .values()
        .nth(page_index)
        .copied()
        .ok_or_else(|| {
            RenderError(format!(
                "page index {page_index} out of range (document has {} pages)",
                pages.len()
            ))
        })?;

    let (pbox, rotate) = page_box(doc, page_id);
    if !pbox.iter().all(|v| v.is_finite()) {
        return Err(RenderError("page box contains non-finite coordinates".to_string()));
    }

    let (to_display, disp_w, disp_h) = page_to_display_transform(pbox, rotate);
    if disp_w <= 0.0 || disp_h <= 0.0 {
        return Err(RenderError(format!(
            "degenerate page dimensions {disp_w}x{disp_h}"
        )));
    }

    let scale_f64 = f64::from(dpi) / 72.0;
    let scale = scale_f64 as f32;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(RenderError(format!("invalid render scale from DPI {dpi}")));
    }

    let (ix0, iy0, ix1, iy1) = match clip {
        None => {
            // Match MuPDF's `fz_round_rect` (`ceil(dim * scale - 1e-3)`), so A4 595x842 at 150 DPI
            // produces 1240x1755 rather than 1240x1754 and 1:1 scanned images do not resample.
            let w_px = (f64::from(disp_w) * scale_f64 - 1e-3).ceil().max(1.0);
            let h_px = (f64::from(disp_h) * scale_f64 - 1e-3).ceil().max(1.0);
            if !w_px.is_finite()
                || !h_px.is_finite()
                || w_px > f64::from(i32::MAX)
                || h_px > f64::from(i32::MAX)
                || w_px * h_px > MAX_RENDER_PIXELS as f64
            {
                return Err(RenderError(format!(
                    "rendered pixmap exceeds MAX_RENDER_PIXELS ({MAX_RENDER_PIXELS})"
                )));
            }
            (0i32, 0i32, w_px as i32, h_px as i32)
        }
        Some([cx0, cy0, cx1, cy1]) => {
            if ![cx0, cy0, cx1, cy1].iter().all(|v| v.is_finite()) {
                return Err(RenderError("clip rectangle contains non-finite values".to_string()));
            }
            let rx0 = cx0.min(cx1).clamp(0.0, disp_w);
            let ry0 = cy0.min(cy1).clamp(0.0, disp_h);
            let rx1 = cx0.max(cx1).clamp(0.0, disp_w);
            let ry1 = cy0.max(cy1).clamp(0.0, disp_h);
            if rx1 <= rx0 || ry1 <= ry0 {
                return Err(RenderError("clip rectangle does not intersect page".to_string()));
            }
            let fx0 = (f64::from(rx0) * scale_f64 + 1e-3).floor();
            let fy0 = (f64::from(ry0) * scale_f64 + 1e-3).floor();
            let fx1 = (f64::from(rx1) * scale_f64 - 1e-3).ceil().max(fx0 + 1.0);
            let fy1 = (f64::from(ry1) * scale_f64 - 1e-3).ceil().max(fy0 + 1.0);
            if !fx0.is_finite()
                || !fy0.is_finite()
                || !fx1.is_finite()
                || !fy1.is_finite()
                || fx0 < f64::from(i32::MIN)
                || fy0 < f64::from(i32::MIN)
                || fx1 > f64::from(i32::MAX)
                || fy1 > f64::from(i32::MAX)
            {
                return Err(RenderError("clip pixel bounds overflow i32".to_string()));
            }
            let ix0 = fx0 as i32;
            let iy0 = fy0 as i32;
            let ix1 = (fx1 as i32).max(ix0.saturating_add(1));
            let iy1 = (fy1 as i32).max(iy0.saturating_add(1));
            (ix0, iy0, ix1, iy1)
        }
    };

    let width_i64 = i64::from(ix1) - i64::from(ix0);
    let height_i64 = i64::from(iy1) - i64::from(iy0);
    if width_i64 <= 0 || height_i64 <= 0 || width_i64 > i64::from(u32::MAX) || height_i64 > i64::from(u32::MAX) {
        return Err(RenderError(format!(
            "invalid rendered pixmap dimensions {width_i64}x{height_i64}"
        )));
    }
    let width = width_i64 as u32;
    let height = height_i64 as u32;
    let total_pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| RenderError("rendered pixel count overflow".to_string()))?;
    if total_pixels > MAX_RENDER_PIXELS {
        return Err(RenderError(format!(
            "rendered pixmap {width}x{height} ({total_pixels} px) exceeds MAX_RENDER_PIXELS ({MAX_RENDER_PIXELS})"
        )));
    }

    let mut pixmap = Pixmap::new(width, height).ok_or_else(|| {
        RenderError(format!("failed to allocate {width}x{height} Pixmap"))
    })?;
    pixmap.fill(Color::WHITE);

    // Match MuPDF's `fz_round_rect` pixmap origin for inverted display axes on /Rotate 180 & 270
    // (where fractional slack `ceil(dim * scale) - dim * scale` sits on the top/left edge).
    let (rot_dx, rot_dy) = if clip.is_none() {
        let sx_slack = (width as f64 - f64::from(disp_w) * scale_f64).max(0.0) as f32;
        let sy_slack = (height as f64 - f64::from(disp_h) * scale_f64).max(0.0) as f32;
        match rotate {
            180 => (sx_slack, 0.0),
            270 => (sx_slack, sy_slack),
            _ => (0.0, 0.0),
        }
    } else {
        (0.0, 0.0)
    };
    let to_pixel = Transform::from_row(
        scale,
        0.0,
        0.0,
        scale,
        -(ix0 as f32) + rot_dx,
        -(iy0 as f32) + rot_dy,
    );
    let base_ctm = pdf_concat(to_display, to_pixel);

    let (direct, indirect) = doc.get_page_resources(page_id).unwrap_or((None, Vec::new()));
    let mut resources: Vec<&Dictionary> = direct.into_iter().collect();
    resources.extend(indirect.iter().filter_map(|id| doc.get_dictionary(*id).ok()));

    let content = doc.get_page_content(page_id);

    let mut renderer = PageRenderer::with_font_cache(doc, font_cache);
    let initial_state = renderer.default_state(base_ctm);
    renderer.exec_stream(&content, &resources, initial_state, base_ctm, 0, &mut pixmap)?;
    renderer.render_annotations(page_id, &resources, base_ctm, &mut pixmap)?;

    Ok((pixmap, ix0, iy0))
}

// ============================================================================
// Graphics State & Path Construction
// ============================================================================

#[derive(Clone)]
struct FontRef {
    font: Rc<Font>,
    dict: Rc<Dictionary>,
    font_key: usize,
}

#[derive(Clone)]
struct GraphicsState {
    ctm: Transform,
    fill_cs: Arc<PdfColorSpace>,
    stroke_cs: Arc<PdfColorSpace>,
    fill_color: Vec<f32>,
    stroke_color: Vec<f32>,
    fill_pattern: Option<Vec<u8>>,
    stroke_pattern: Option<Vec<u8>>,
    fill_alpha: f32,
    stroke_alpha: f32,
    blend_mode: BlendMode,
    line_width: f32,
    line_cap: LineCap,
    line_join: LineJoin,
    miter_limit: f32,
    dash_array: Vec<f32>,
    dash_phase: f32,
    // Text state
    font: Option<FontRef>,
    font_size: f32,
    char_space: f32,
    word_space: f32,
    horiz_scale: f32,
    leading: f32,
    render_mode: i64,
    rise: f32,
    // Tight axis-aligned outer clip bounds `[x0, y0, x1, y1]` in device pixels (`None` = unclipped).
    // Empty (`x0 >= x1 || y0 >= y1`) means completely clipped out.
    clip_rect: Option<[f32; 4]>,
    // True while `clip_rect` has not yet been rasterized into `clip_mask`.
    clip_rect_pending: bool,
    // Copy-on-write non-rectangular (or lazily materialized) clip mask (`None` = unclipped).
    clip_mask: Option<Arc<Mask>>,
    // Copy-on-write ExtGState `/SMask` soft mask (`None` = `/SMask /None`).
    soft_mask: Option<Arc<Mask>>,
    // Cached pixelwise product of `clip_mask` and `soft_mask` when both are active.
    effective_mask: Option<Arc<Mask>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClipStatus {
    Outside,
    Inside,
    Straddling,
}

impl GraphicsState {
    #[inline]
    fn is_clipped_out(&self) -> bool {
        matches!(self.clip_rect, Some([x0, y0, x1, y1]) if x0 >= x1 || y0 >= y1)
    }

    fn clip_pixel_bounds(&self, pw: u32, ph: u32) -> [i32; 4] {
        let pw_i = pw as i32;
        let ph_i = ph as i32;
        match self.clip_rect {
            None => [0, 0, pw_i, ph_i],
            Some([x0, y0, x1, y1]) => {
                if !x0.is_finite()
                    || !y0.is_finite()
                    || !x1.is_finite()
                    || !y1.is_finite()
                    || x0 >= x1
                    || y0 >= y1
                {
                    return [0, 0, 0, 0];
                }
                [
                    (x0.floor() as i32).clamp(0, pw_i),
                    (y0.floor() as i32).clamp(0, ph_i),
                    (x1.ceil() as i32).clamp(0, pw_i),
                    (y1.ceil() as i32).clamp(0, ph_i),
                ]
            }
        }
    }

    fn rect_clip_status(&self, dev_bbox: [f32; 4]) -> ClipStatus {
        if !dev_bbox.iter().all(|v| v.is_finite()) {
            return ClipStatus::Outside;
        }
        match self.clip_rect {
            None => ClipStatus::Inside,
            Some([cx0, cy0, cx1, cy1]) => {
                if cx0 >= cx1
                    || cy0 >= cy1
                    || dev_bbox[2] <= cx0
                    || dev_bbox[0] >= cx1
                    || dev_bbox[3] <= cy0
                    || dev_bbox[1] >= cy1
                {
                    ClipStatus::Outside
                } else if !self.clip_rect_pending {
                    ClipStatus::Inside
                } else if dev_bbox[0] >= cx0.ceil() + 1.0
                    && dev_bbox[1] >= cy0.ceil() + 1.0
                    && dev_bbox[2] <= cx1.floor() - 1.0
                    && dev_bbox[3] <= cy1.floor() - 1.0
                {
                    ClipStatus::Inside
                } else {
                    ClipStatus::Straddling
                }
            }
        }
    }

    /// Lazily materializes a pending axis-aligned `clip_rect` into `clip_mask`.
    fn materialize_clip_rect(&mut self, pw: u32, ph: u32) {
        if !self.clip_rect_pending {
            return;
        }
        self.clip_rect_pending = false;
        self.effective_mask = None;
        let Some(r) = self.clip_rect else {
            return;
        };
        if r[0] >= r[2] || r[1] >= r[3] {
            if let Some(m) = Mask::new(pw, ph) {
                self.clip_mask = Some(Arc::new(m));
            }
            return;
        }
        if r[0] <= 0.0 && r[1] <= 0.0 && r[2] >= pw as f32 && r[3] >= ph as f32 {
            return;
        }
        if let Some(rpath) = rect_to_path(r) {
            match &mut self.clip_mask {
                None => {
                    if let Some(mut m) = Mask::new(pw, ph) {
                        m.fill_path(&rpath, FillRule::Winding, true, Transform::identity());
                        self.clip_mask = Some(Arc::new(m));
                    }
                }
                Some(arc_m) => {
                    Arc::make_mut(arc_m).intersect_path(
                        &rpath,
                        FillRule::Winding,
                        true,
                        Transform::identity(),
                    );
                }
            }
        }
    }

    /// Returns the combined `clip_mask * soft_mask` (optionally materializing pending `clip_rect`).
    fn ensure_combined_mask(
        &mut self,
        pw: u32,
        ph: u32,
        materialize_rect: bool,
    ) -> Option<Arc<Mask>> {
        if materialize_rect && self.clip_rect_pending {
            self.materialize_clip_rect(pw, ph);
        }
        match (&self.clip_mask, &self.soft_mask) {
            (None, None) => None,
            (Some(c), None) => Some(Arc::clone(c)),
            (None, Some(s)) => Some(Arc::clone(s)),
            (Some(c), Some(s)) => {
                if self.effective_mask.is_none() {
                    let mut combined = (**c).clone();
                    multiply_mask_in_place(&mut combined, s);
                    self.effective_mask = Some(Arc::new(combined));
                }
                self.effective_mask.clone()
            }
        }
    }

    fn color_rgb(cs: &PdfColorSpace, components: &[f32]) -> [f32; 3] {
        let rgb = if cs.is_pattern() {
            match cs.pattern_base() {
                Some(base) => base.to_rgb(components),
                None => [0.0, 0.0, 0.0],
            }
        } else {
            cs.to_rgb(components)
        };
        [
            sanitize_unit(rgb[0]),
            sanitize_unit(rgb[1]),
            sanitize_unit(rgb[2]),
        ]
    }

    fn fill_rgb(&self) -> [f32; 3] {
        Self::color_rgb(&self.fill_cs, &self.fill_color)
    }

    fn stroke_rgb(&self) -> [f32; 3] {
        Self::color_rgb(&self.stroke_cs, &self.stroke_color)
    }

    fn make_solid_paint(&self, rgb: [f32; 3], alpha: f32) -> Paint<'static> {
        let mut paint = Paint {
            blend_mode: self.blend_mode,
            anti_alias: true,
            ..Paint::default()
        };
        let a = sanitize_unit(alpha);
        if let Some(c) = Color::from_rgba(rgb[0], rgb[1], rgb[2], a) {
            paint.set_color(c);
        }
        paint
    }

    fn fill_paint(&self) -> Paint<'static> {
        self.make_solid_paint(self.fill_rgb(), self.fill_alpha)
    }

    fn stroke_paint(&self) -> Paint<'static> {
        self.make_solid_paint(self.stroke_rgb(), self.stroke_alpha)
    }

    fn build_stroke(&self) -> Stroke {
        let dash = if !self.dash_array.is_empty() {
            let mut arr: Vec<f32> = self
                .dash_array
                .iter()
                .copied()
                .map(|v| if v.is_finite() && v >= 0.0 { v } else { 0.0 })
                .collect();
            if arr.len() % 2 == 1 {
                let copy = arr.clone();
                arr.extend(copy);
            }
            let phase = if self.dash_phase.is_finite() {
                self.dash_phase
            } else {
                0.0
            };
            StrokeDash::new(arr, phase)
        } else {
            None
        };
        Stroke {
            width: if self.line_width.is_finite() && self.line_width >= 0.0 {
                self.line_width
            } else {
                1.0
            },
            miter_limit: if self.miter_limit.is_finite() && self.miter_limit >= 1.0 {
                self.miter_limit
            } else {
                10.0
            },
            line_cap: self.line_cap,
            line_join: self.line_join,
            dash,
        }
    }
}

#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Incremental PDF path builder with current-point tracking and single-rect fast path for clips.
struct CurrentPath {
    builder: PathBuilder,
    cur: Option<(f32, f32)>,
    subpath_start: Option<(f32, f32)>,
    /// Tracks whether the entire path consists of exactly one `re` rectangle `[x0, y0, x1, y1]`.
    single_rect: Option<[f32; 4]>,
    op_count: usize,
}

impl CurrentPath {
    fn new() -> Self {
        Self {
            builder: PathBuilder::new(),
            cur: None,
            subpath_start: None,
            single_rect: None,
            op_count: 0,
        }
    }

    fn move_to(&mut self, x: f32, y: f32) {
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        self.builder.move_to(x, y);
        self.cur = Some((x, y));
        self.subpath_start = Some((x, y));
        self.single_rect = None;
        self.op_count += 1;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        if self.cur.is_some() {
            self.builder.line_to(x, y);
        } else {
            self.builder.move_to(x, y);
            self.subpath_start = Some((x, y));
        }
        self.cur = Some((x, y));
        self.single_rect = None;
        self.op_count += 1;
    }

    fn cubic_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x3: f32, y3: f32) {
        if ![x1, y1, x2, y2, x3, y3].iter().all(|v| v.is_finite()) {
            return;
        }
        if self.cur.is_none() {
            self.builder.move_to(x1, y1);
            self.subpath_start = Some((x1, y1));
        }
        self.builder.cubic_to(x1, y1, x2, y2, x3, y3);
        self.cur = Some((x3, y3));
        self.single_rect = None;
        self.op_count += 1;
    }

    fn close(&mut self) {
        if self.subpath_start.is_some() {
            self.builder.close();
            self.cur = self.subpath_start;
        }
    }

    fn rect(&mut self, x: f32, y: f32, w: f32, h: f32) {
        if ![x, y, w, h].iter().all(|v| v.is_finite()) {
            return;
        }
        let x2 = x + w;
        let y2 = y + h;
        if !x2.is_finite() || !y2.is_finite() {
            return;
        }
        // Per ISO 32000-1 §8.5.2.1: `x y w h re` appends a closed rectangle subpath,
        // supporting negative widths/heights identically to `m l l l h`.
        self.builder.move_to(x, y);
        self.builder.line_to(x2, y);
        self.builder.line_to(x2, y2);
        self.builder.line_to(x, y2);
        self.builder.close();
        self.cur = Some((x, y));
        self.subpath_start = Some((x, y));
        if self.op_count == 0 {
            self.single_rect = Some([x.min(x2), y.min(y2), x.max(x2), y.max(y2)]);
        } else {
            self.single_rect = None;
        }
        self.op_count += 1;
    }

    fn take(&mut self) -> (Option<Path>, Option<[f32; 4]>) {
        let single_rect = self.single_rect.take();
        let builder = std::mem::replace(&mut self.builder, PathBuilder::new());
        self.cur = None;
        self.subpath_start = None;
        self.op_count = 0;
        (builder.finish(), single_rect)
    }
}

/// Cache key for page-local decoded image XObjects (includes quantized fill RGB for stencil masks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ImageCacheKey {
    id: ObjectId,
    stencil_rgb: Option<[u8; 3]>,
}

// ============================================================================
// Page Renderer
// ============================================================================

enum FontCacheSlot<'a> {
    Owned(RenderFontCache),
    Borrowed(&'a mut RenderFontCache),
}

impl std::ops::Deref for FontCacheSlot<'_> {
    type Target = RenderFontCache;
    fn deref(&self) -> &Self::Target {
        match self {
            FontCacheSlot::Owned(c) => c,
            FontCacheSlot::Borrowed(c) => c,
        }
    }
}

impl std::ops::DerefMut for FontCacheSlot<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            FontCacheSlot::Owned(c) => c,
            FontCacheSlot::Borrowed(c) => c,
        }
    }
}

struct PageRenderer<'a> {
    doc: &'a Document,
    font_cache: FontCacheSlot<'a>,
    loaded_fonts: HashMap<ObjectId, FontRef>,
    next_inline_font_key: usize,
    stream_cache: HashMap<ObjectId, Rc<Vec<u8>>>,
    image_cache: HashMap<ImageCacheKey, Option<Arc<Pixmap>>>,
    image_cache_pixels: usize,
    device_gray: Arc<PdfColorSpace>,
    device_rgb: Arc<PdfColorSpace>,
    device_cmyk: Arc<PdfColorSpace>,
    // Recursion, cycle, operator, and offscreen group budgets
    active_forms: Vec<ObjectId>,
    active_patterns: Vec<ObjectId>,
    ops_executed: usize,
    max_ops: usize,
    budget_exhausted: bool,
    group_pixels_used: usize,
    max_group_pixels: usize,
    // Optional Content (/OCProperties /D)
    oc_base_off: bool,
    oc_off: HashSet<u32>,
    oc_on: HashSet<u32>,
    oc_hidden_depth: usize,
}

impl<'a> PageRenderer<'a> {
    #[allow(dead_code)]
    fn new(doc: &'a Document) -> Self {
        Self::new_with_slot(doc, FontCacheSlot::Owned(RenderFontCache::new()))
    }

    fn with_font_cache(doc: &'a Document, font_cache: &'a mut RenderFontCache) -> Self {
        Self::new_with_slot(doc, FontCacheSlot::Borrowed(font_cache))
    }

    fn new_with_slot(doc: &'a Document, font_cache: FontCacheSlot<'a>) -> Self {
        let (oc_base_off, oc_off, oc_on) = load_oc_state(doc);
        let device_gray = Arc::new(PdfColorSpace::parse(
            doc,
            &Object::Name(b"DeviceGray".to_vec()),
            &[],
        ));
        let device_rgb = Arc::new(PdfColorSpace::parse(
            doc,
            &Object::Name(b"DeviceRGB".to_vec()),
            &[],
        ));
        let device_cmyk = Arc::new(PdfColorSpace::parse(
            doc,
            &Object::Name(b"DeviceCMYK".to_vec()),
            &[],
        ));
        Self {
            doc,
            font_cache,
            loaded_fonts: HashMap::new(),
            next_inline_font_key: 2,
            stream_cache: HashMap::new(),
            image_cache: HashMap::new(),
            image_cache_pixels: 0,
            device_gray,
            device_rgb,
            device_cmyk,
            active_forms: Vec::new(),
            active_patterns: Vec::new(),
            ops_executed: 0,
            max_ops: MAX_RENDER_OPS,
            budget_exhausted: false,
            group_pixels_used: 0,
            max_group_pixels: MAX_GROUP_PIXELS,
            oc_base_off,
            oc_off,
            oc_on,
            oc_hidden_depth: 0,
        }
    }

    #[inline]
    fn consume_op(&mut self) -> bool {
        self.ops_executed = self.ops_executed.saturating_add(1);
        if self.ops_executed > self.max_ops {
            self.budget_exhausted = true;
            false
        } else {
            true
        }
    }

    fn default_state(&self, ctm: Transform) -> GraphicsState {
        GraphicsState {
            ctm,
            fill_cs: Arc::clone(&self.device_gray),
            stroke_cs: Arc::clone(&self.device_gray),
            fill_color: vec![0.0],
            stroke_color: vec![0.0],
            fill_pattern: None,
            stroke_pattern: None,
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
            blend_mode: BlendMode::SourceOver,
            line_width: 1.0,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            miter_limit: 10.0,
            dash_array: Vec::new(),
            dash_phase: 0.0,
            font: None,
            font_size: 0.0,
            char_space: 0.0,
            word_space: 0.0,
            horiz_scale: 1.0,
            leading: 0.0,
            render_mode: 0,
            rise: 0.0,
            clip_rect: None,
            clip_rect_pending: false,
            clip_mask: None,
            soft_mask: None,
            effective_mask: None,
        }
    }

    // ------------------------------------------------------------------------
    // Content Stream Execution
    // ------------------------------------------------------------------------

    fn exec_stream<'r>(
        &mut self,
        content: &[u8],
        resources: &[&'r Dictionary],
        mut state: GraphicsState,
        initial_ctm: Transform,
        depth: usize,
        pixmap: &mut Pixmap,
    ) -> Result<(), RenderError> {
        if depth > MAX_RENDER_DEPTH || self.budget_exhausted {
            return Ok(());
        }

        let ops = content::parse(content);
        let mut stack: Vec<GraphicsState> = Vec::new();
        let mut overflow_q: usize = 0;
        let mut mc_stack: Vec<bool> = Vec::new();
        let mut path = CurrentPath::new();
        let mut pending_clip: Option<FillRule> = None;

        let mut tm = Transform::identity();
        let mut tlm = Transform::identity();
        let mut text_clip_mask: Option<Mask> = None;

        for op in &ops {
            if self.budget_exhausted || !self.consume_op() {
                break;
            }

            let args = &op.args;
            let num = |i: usize| -> f32 {
                match args.get(i) {
                    Some(Arg::Num(v)) if v.is_finite() => *v as f32,
                    _ => 0.0,
                }
            };

            match op.name.as_str() {
                // ---- Graphics State Stack ----
                "q" => {
                    if stack.len() < MAX_GSTATE_DEPTH {
                        stack.push(state.clone());
                    } else {
                        overflow_q = overflow_q.saturating_add(1);
                    }
                }
                "Q" => {
                    if overflow_q > 0 {
                        overflow_q -= 1;
                    } else if let Some(saved) = stack.pop() {
                        state = saved;
                    }
                }
                "cm" => {
                    if args.len() >= 6 {
                        let m = Transform::from_row(
                            num(0),
                            num(1),
                            num(2),
                            num(3),
                            num(4),
                            num(5),
                        );
                        if m.is_finite() {
                            state.ctm = pdf_concat(m, state.ctm);
                        }
                    }
                }
                "w" => {
                    let lw = num(0);
                    if lw.is_finite() && lw >= 0.0 {
                        state.line_width = lw;
                    }
                }
                "J" => {
                    state.line_cap = match num(0) as i32 {
                        1 => LineCap::Round,
                        2 => LineCap::Square,
                        _ => LineCap::Butt,
                    };
                }
                "j" => {
                    state.line_join = match num(0) as i32 {
                        1 => LineJoin::Round,
                        2 => LineJoin::Bevel,
                        _ => LineJoin::Miter,
                    };
                }
                "M" => {
                    let ml = num(0);
                    if ml.is_finite() && ml > 0.0 {
                        state.miter_limit = ml;
                    }
                }
                "d" => {
                    if let Some(Arg::Arr(items)) = args.first() {
                        state.dash_array = items
                            .iter()
                            .filter_map(|a| match a {
                                Arg::Num(v) if v.is_finite() => Some((*v as f32).max(0.0)),
                                _ => None,
                            })
                            .collect();
                    }
                    state.dash_phase = num(1);
                }
                "gs" => {
                    if let Some(Arg::Name(name)) = args.first() {
                        self.apply_ext_gstate(
                            resources,
                            name,
                            &mut state,
                            depth,
                            pixmap.width(),
                            pixmap.height(),
                        );
                    }
                }

                // ---- Colors ----
                "g" => {
                    state.fill_cs = Arc::clone(&self.device_gray);
                    state.fill_color = vec![num(0)];
                    state.fill_pattern = None;
                }
                "G" => {
                    state.stroke_cs = Arc::clone(&self.device_gray);
                    state.stroke_color = vec![num(0)];
                    state.stroke_pattern = None;
                }
                "rg" => {
                    state.fill_cs = Arc::clone(&self.device_rgb);
                    state.fill_color = vec![num(0), num(1), num(2)];
                    state.fill_pattern = None;
                }
                "RG" => {
                    state.stroke_cs = Arc::clone(&self.device_rgb);
                    state.stroke_color = vec![num(0), num(1), num(2)];
                    state.stroke_pattern = None;
                }
                "k" => {
                    state.fill_cs = Arc::clone(&self.device_cmyk);
                    state.fill_color = vec![num(0), num(1), num(2), num(3)];
                    state.fill_pattern = None;
                }
                "K" => {
                    state.stroke_cs = Arc::clone(&self.device_cmyk);
                    state.stroke_color = vec![num(0), num(1), num(2), num(3)];
                    state.stroke_pattern = None;
                }
                "cs" | "CS" => {
                    if let Some(Arg::Name(name)) = args.first() {
                        let cs = self.resolve_colorspace(resources, name);
                        let init = cs.initial_color();
                        if op.name == "cs" {
                            state.fill_cs = cs;
                            state.fill_color = init;
                            state.fill_pattern = None;
                        } else {
                            state.stroke_cs = cs;
                            state.stroke_color = init;
                            state.stroke_pattern = None;
                        }
                    }
                }
                "sc" | "scn" | "SC" | "SCN" => {
                    let is_fill = op.name.starts_with('s');
                    let numbers: Vec<f32> = args
                        .iter()
                        .filter_map(|a| match a {
                            Arg::Num(v) if v.is_finite() => Some(*v as f32),
                            _ => None,
                        })
                        .collect();
                    let pat_name = args.iter().rev().find_map(|a| match a {
                        Arg::Name(nm) => Some(nm.clone()),
                        _ => None,
                    });
                    if is_fill {
                        if state.fill_cs.is_pattern() {
                            state.fill_pattern = pat_name;
                            if !numbers.is_empty() {
                                state.fill_color = numbers;
                            }
                        } else {
                            state.fill_pattern = None;
                            if !numbers.is_empty() {
                                state.fill_color = numbers;
                            }
                        }
                    } else if state.stroke_cs.is_pattern() {
                        state.stroke_pattern = pat_name;
                        if !numbers.is_empty() {
                            state.stroke_color = numbers;
                        }
                    } else {
                        state.stroke_pattern = None;
                        if !numbers.is_empty() {
                            state.stroke_color = numbers;
                        }
                    }
                }

                // ---- Path Construction ----
                "m" => path.move_to(num(0), num(1)),
                "l" => path.line_to(num(0), num(1)),
                "c" => path.cubic_to(num(0), num(1), num(2), num(3), num(4), num(5)),
                "v" => {
                    let (cx, cy) = path.cur.unwrap_or((num(0), num(1)));
                    path.cubic_to(cx, cy, num(0), num(1), num(2), num(3));
                }
                "y" => path.cubic_to(num(0), num(1), num(2), num(3), num(2), num(3)),
                "h" => path.close(),
                "re" => path.rect(num(0), num(1), num(2), num(3)),

                // ---- Clipping ----
                "W" => pending_clip = Some(FillRule::Winding),
                "W*" => pending_clip = Some(FillRule::EvenOdd),

                // ---- Path Painting ----
                "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "n" => {
                    if matches!(op.name.as_str(), "s" | "b" | "b*") {
                        path.close();
                    }
                    let (built_path, single_rect) = path.take();
                    let do_fill = matches!(
                        op.name.as_str(),
                        "f" | "F" | "f*" | "B" | "B*" | "b" | "b*"
                    );
                    let do_stroke =
                        matches!(op.name.as_str(), "S" | "s" | "B" | "B*" | "b" | "b*");
                    let fill_rule = if matches!(op.name.as_str(), "f*" | "B*" | "b*") {
                        FillRule::EvenOdd
                    } else {
                        FillRule::Winding
                    };

                    if self.oc_hidden_depth == 0
                        && !state.is_clipped_out()
                        && state.ctm.is_finite()
                        && let Some(ref p) = built_path
                    {
                        if do_fill {
                            self.paint_fill_path(
                                p,
                                fill_rule,
                                &mut state,
                                resources,
                                initial_ctm,
                                depth,
                                pixmap,
                            )?;
                        }
                        if do_stroke {
                            self.paint_stroke_path(
                                p,
                                &mut state,
                                resources,
                                initial_ctm,
                                depth,
                                pixmap,
                            )?;
                        }
                    }

                    if let Some(clip_rule) = pending_clip.take() {
                        let clip_ctm = state.ctm;
                        apply_clip_state(
                            &mut state,
                            built_path.as_ref(),
                            single_rect,
                            clip_rule,
                            clip_ctm,
                            pixmap.width(),
                            pixmap.height(),
                        );
                    }
                }

                // ---- Text Object & State ----
                "BT" => {
                    tm = Transform::identity();
                    tlm = Transform::identity();
                    text_clip_mask = None;
                }
                "ET" => {
                    if let Some(tmask) = text_clip_mask.take() {
                        if state.clip_rect_pending {
                            state.materialize_clip_rect(pixmap.width(), pixmap.height());
                        }
                        intersect_masks(&mut state.clip_mask, tmask);
                        state.effective_mask = None;
                    }
                }
                "Tc" => state.char_space = num(0),
                "Tw" => state.word_space = num(0),
                "Tz" => {
                    let tz = num(0);
                    if tz.is_finite() {
                        state.horiz_scale = tz / 100.0;
                    }
                }
                "TL" => state.leading = num(0),
                "Tr" => state.render_mode = num(0) as i64,
                "Ts" => state.rise = num(0),
                "Tf" => {
                    if let Some(Arg::Name(name)) = args.first() {
                        state.font = self.resolve_font(resources, name);
                    }
                    state.font_size = num(1);
                }
                "Tm" => {
                    if args.len() >= 6 {
                        let m = Transform::from_row(
                            num(0),
                            num(1),
                            num(2),
                            num(3),
                            num(4),
                            num(5),
                        );
                        if m.is_finite() {
                            tlm = m;
                            tm = m;
                        }
                    }
                }
                "Td" => {
                    tlm = tlm.pre_translate(num(0), num(1));
                    tm = tlm;
                }
                "TD" => {
                    let ty = num(1);
                    state.leading = -ty;
                    tlm = tlm.pre_translate(num(0), ty);
                    tm = tlm;
                }
                "T*" => {
                    tlm = tlm.pre_translate(0.0, -state.leading);
                    tm = tlm;
                }
                "Tj" => {
                    if let Some(Arg::Str(bytes)) = args.first() {
                        self.show_string(
                            bytes,
                            &mut state,
                            resources,
                            initial_ctm,
                            depth,
                            &mut tm,
                            &mut text_clip_mask,
                            pixmap,
                        )?;
                    }
                }
                "'" => {
                    tlm = tlm.pre_translate(0.0, -state.leading);
                    tm = tlm;
                    if let Some(Arg::Str(bytes)) = args.first() {
                        self.show_string(
                            bytes,
                            &mut state,
                            resources,
                            initial_ctm,
                            depth,
                            &mut tm,
                            &mut text_clip_mask,
                            pixmap,
                        )?;
                    }
                }
                "\"" => {
                    state.word_space = num(0);
                    state.char_space = num(1);
                    tlm = tlm.pre_translate(0.0, -state.leading);
                    tm = tlm;
                    if let Some(Arg::Str(bytes)) = args.get(2) {
                        self.show_string(
                            bytes,
                            &mut state,
                            resources,
                            initial_ctm,
                            depth,
                            &mut tm,
                            &mut text_clip_mask,
                            pixmap,
                        )?;
                    }
                }
                "TJ" => {
                    if let Some(Arg::Arr(items)) = args.first() {
                        let is_vertical = state
                            .font
                            .as_ref()
                            .is_some_and(|f| f.font.is_vertical());
                        for item in items {
                            if self.budget_exhausted {
                                break;
                            }
                            match item {
                                Arg::Str(bytes) => {
                                    self.show_string(
                                        bytes,
                                        &mut state,
                                        resources,
                                        initial_ctm,
                                        depth,
                                        &mut tm,
                                        &mut text_clip_mask,
                                        pixmap,
                                    )?;
                                }
                                Arg::Num(v) if v.is_finite() => {
                                    if !self.consume_op() {
                                        break;
                                    }
                                    let delta = -(*v as f32) * 0.001 * state.font_size;
                                    if is_vertical {
                                        tm = tm.pre_translate(0.0, delta);
                                    } else {
                                        tm = tm.pre_translate(delta * state.horiz_scale, 0.0);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }

                // ---- XObjects & Inline Images ----
                "Do" => {
                    if let Some(Arg::Name(name)) = args.first() {
                        self.exec_xobject(
                            resources,
                            name,
                            &mut state,
                            depth,
                            pixmap,
                        )?;
                    }
                }
                "BI" => {
                    if self.oc_hidden_depth == 0
                        && !state.is_clipped_out()
                        && state.ctm.is_finite()
                        && let Some((dict, raw_data)) = parse_inline_image(&content[op.span.clone()])
                    {
                        // Never let a single corrupt/oversized inline image fail the entire page.
                        if let Ok(Some(img_pix)) = decode_inline_image(
                            self.doc,
                            &dict,
                            raw_data,
                            resources,
                            state.fill_rgb(),
                            1.0,
                        ) {
                            draw_image_pixmap(&img_pix, &mut state, pixmap);
                        }
                    }
                }

                // ---- Shadings ----
                "sh" => {
                    if self.oc_hidden_depth == 0
                        && !state.is_clipped_out()
                        && state.ctm.is_finite()
                        && let Some(Arg::Name(name)) = args.first()
                    {
                        if let Some((_, shade_obj)) =
                            find_resource(self.doc, resources, b"Shading", name)
                        {
                            if matches!(shade_obj, Object::Dictionary(_) | Object::Stream(_)) {
                                self.paint_shading_op(shade_obj, resources, &mut state, pixmap)?;
                            }
                        }
                    }
                }

                // ---- Marked Content & Optional Content ----
                "BMC" => {
                    if mc_stack.len() < MAX_MC_DEPTH {
                        mc_stack.push(false);
                    }
                }
                "BDC" => {
                    let mut hid = false;
                    if matches!(args.first(), Some(Arg::Name(tag)) if tag == b"OC") {
                        if let Some(Arg::Name(prop_name)) = args.get(1) {
                            if let Some((prop_id, prop_obj)) =
                                find_resource(self.doc, resources, b"Properties", prop_name)
                            {
                                if self.is_oc_hidden(prop_id, prop_obj) {
                                    hid = true;
                                    self.oc_hidden_depth += 1;
                                }
                            }
                        }
                    }
                    if mc_stack.len() < MAX_MC_DEPTH {
                        mc_stack.push(hid);
                    }
                }
                "EMC" => {
                    if let Some(hid) = mc_stack.pop() {
                        if hid {
                            self.oc_hidden_depth = self.oc_hidden_depth.saturating_sub(1);
                        }
                    }
                }

                // Type 3 glyph metrics (`d0`, `d1`) and unsupported/non-rendering ops (`ri`, `i`, `BX`, `EX`, `MP`, `DP`)
                _ => {}
            }
        }

        // Unwind any unclosed hidden OC frames left by malformed sub-streams.
        for hid in mc_stack {
            if hid {
                self.oc_hidden_depth = self.oc_hidden_depth.saturating_sub(1);
            }
        }

        Ok(())
    }

    // ------------------------------------------------------------------------
    // ExtGState & ColorSpace Resolution
    // ------------------------------------------------------------------------

    fn resolve_colorspace<'r>(
        &self,
        resources: &[&'r Dictionary],
        name: &[u8],
    ) -> Arc<PdfColorSpace> {
        match name {
            b"DeviceGray" | b"G" => return Arc::clone(&self.device_gray),
            b"DeviceRGB" | b"RGB" => return Arc::clone(&self.device_rgb),
            b"DeviceCMYK" | b"CMYK" => return Arc::clone(&self.device_cmyk),
            _ => {}
        }
        if let Some((_, found)) = find_resource(self.doc, resources, b"ColorSpace", name) {
            Arc::new(PdfColorSpace::parse(self.doc, found, resources))
        } else {
            Arc::new(PdfColorSpace::parse(
                self.doc,
                &Object::Name(name.to_vec()),
                resources,
            ))
        }
    }

    fn apply_ext_gstate<'r>(
        &mut self,
        resources: &[&'r Dictionary],
        name: &[u8],
        state: &mut GraphicsState,
        depth: usize,
        pix_w: u32,
        pix_h: u32,
    ) {
        let doc = self.doc;
        let Some((_, Object::Dictionary(gs))) = find_resource(doc, resources, b"ExtGState", name)
        else {
            return;
        };

        let get_f32 = |key: &[u8]| -> Option<f32> {
            gs.get(key)
                .ok()
                .and_then(|o| doc.dereference(o).ok())
                .and_then(|(_, o)| o.as_float().ok())
                .filter(|v| v.is_finite())
        };

        if let Some(ca) = get_f32(b"ca") {
            state.fill_alpha = ca.clamp(0.0, 1.0);
        }
        if let Some(ca) = get_f32(b"CA") {
            state.stroke_alpha = ca.clamp(0.0, 1.0);
        }
        if let Some(lw) = get_f32(b"LW") {
            if lw >= 0.0 {
                state.line_width = lw;
            }
        }
        if let Some(lc) = get_f32(b"LC") {
            state.line_cap = match lc as i32 {
                1 => LineCap::Round,
                2 => LineCap::Square,
                _ => LineCap::Butt,
            };
        }
        if let Some(lj) = get_f32(b"LJ") {
            state.line_join = match lj as i32 {
                1 => LineJoin::Round,
                2 => LineJoin::Bevel,
                _ => LineJoin::Miter,
            };
        }
        if let Some(ml) = get_f32(b"ML") {
            if ml > 0.0 {
                state.miter_limit = ml;
            }
        }
        if let Some((_, Object::Array(d))) = gs.get(b"D").ok().and_then(|o| doc.dereference(o).ok())
        {
            if let Some((_, Object::Array(arr))) =
                d.first().and_then(|o| doc.dereference(o).ok())
            {
                state.dash_array = arr
                    .iter()
                    .filter_map(|item| {
                        doc.dereference(item)
                            .ok()
                            .and_then(|(_, o)| o.as_float().ok())
                            .filter(|v| v.is_finite())
                            .map(|v| v.max(0.0))
                    })
                    .collect();
            }
            if let Some(phase) = d
                .get(1)
                .and_then(|o| doc.dereference(o).ok())
                .and_then(|(_, o)| o.as_float().ok())
                .filter(|v| v.is_finite())
            {
                state.dash_phase = phase;
            }
        }
        if let Some((_, bm_obj)) = gs.get(b"BM").ok().and_then(|o| doc.dereference(o).ok()) {
            if let Some(mode) = parse_blend_mode(doc, bm_obj) {
                state.blend_mode = mode;
            }
        }
        if let Some((_, Object::Array(font_arr))) =
            gs.get(b"Font").ok().and_then(|o| doc.dereference(o).ok())
        {
            if let Some((fid, Object::Dictionary(fdict))) =
                font_arr.first().and_then(|o| doc.dereference(o).ok())
            {
                state.font = Some(self.load_font_dict(fid, fdict));
            }
            if let Some(sz) = font_arr
                .get(1)
                .and_then(|o| doc.dereference(o).ok())
                .and_then(|(_, o)| o.as_float().ok())
                .filter(|v| v.is_finite())
            {
                state.font_size = sz;
            }
        }
        if let Some((_, smask_obj)) = gs.get(b"SMask").ok().and_then(|o| doc.dereference(o).ok()) {
            match smask_obj {
                Object::Name(nm) if nm == b"None" => {
                    state.soft_mask = None;
                    state.effective_mask = None;
                }
                Object::Dictionary(sm_dict) => {
                    if let Some(mask) =
                        self.build_soft_mask(sm_dict, resources, state, depth, pix_w, pix_h)
                    {
                        state.soft_mask = Some(Arc::new(mask));
                        state.effective_mask = None;
                    }
                }
                _ => {}
            }
        }
    }

    /// Evaluates an ExtGState `/SMask` dictionary (`/Alpha` or `/Luminosity` with `/G`, `/BC`, `/TR`)
    /// into a device-space `tiny_skia::Mask` per ISO 32000-1 §11.6.5.2.
    fn build_soft_mask<'r>(
        &mut self,
        sm_dict: &Dictionary,
        resources: &[&'r Dictionary],
        state: &GraphicsState,
        depth: usize,
        pix_w: u32,
        pix_h: u32,
    ) -> Option<Mask> {
        if depth >= MAX_RENDER_DEPTH || self.budget_exhausted || !state.ctm.is_finite() {
            return None;
        }
        let doc = self.doc;
        let subtype = sm_dict
            .get(b"S")
            .ok()
            .and_then(|o| doc.dereference(o).ok())
            .and_then(|(_, o)| o.as_name().ok())?;
        let is_luminosity = match subtype {
            b"Alpha" => false,
            b"Luminosity" => true,
            _ => return None,
        };

        let (g_id, Object::Stream(g_stream)) = sm_dict
            .get(b"G")
            .ok()
            .and_then(|o| doc.dereference(o).ok())?
        else {
            return None;
        };
        if let Some(id) = g_id {
            if self.active_forms.contains(&id) {
                return None;
            }
        }

        let g_mat = read_matrix(doc, &g_stream.dict, b"Matrix").unwrap_or_else(Transform::identity);
        let group_ctm = pdf_concat(g_mat, state.ctm);
        if !group_ctm.is_finite() {
            return None;
        }
        let bbox = read_rect(doc, &g_stream.dict, b"BBox");

        // Build 256-entry `/TR` transfer LUT (default identity).
        let mut tr_lut = [0u8; 256];
        for (i, slot) in tr_lut.iter_mut().enumerate() {
            *slot = i as u8;
        }
        if let Some((_, tr_obj)) = sm_dict.get(b"TR").ok().and_then(|o| doc.dereference(o).ok()) {
            let is_identity = matches!(tr_obj, Object::Name(n) if n == b"Identity");
            if !is_identity {
                if let Some(func) = PdfFunction::parse(doc, tr_obj) {
                    for (i, slot) in tr_lut.iter_mut().enumerate() {
                        let out = func.eval(&[i as f32 / 255.0]);
                        let v = sanitize_unit(out.first().copied().unwrap_or(i as f32 / 255.0));
                        *slot = (v * 255.0 + 0.5) as u8;
                    }
                }
            }
        }

        // Resolve backdrop color `/BC` in the group's color space for `/Luminosity` (default black).
        let mut bc_rgb = [0.0f32; 3];
        if is_luminosity {
            if let Some((_, Object::Array(bc_arr))) =
                sm_dict.get(b"BC").ok().and_then(|o| doc.dereference(o).ok())
            {
                let comps: Vec<f32> = bc_arr
                    .iter()
                    .filter_map(|o| {
                        doc.dereference(o)
                            .ok()
                            .and_then(|(_, r)| r.as_float().ok())
                            .filter(|v| v.is_finite())
                    })
                    .collect();
                if !comps.is_empty() {
                    let group_cs = g_stream
                        .dict
                        .get(b"Group")
                        .ok()
                        .and_then(|o| doc.dereference(o).ok())
                        .and_then(|(_, o)| o.as_dict().ok())
                        .and_then(|g| g.get(b"CS").ok())
                        .map(|cs_obj| PdfColorSpace::parse(doc, cs_obj, resources));
                    let rgb = match group_cs {
                        Some(cs) => cs.to_rgb(&comps),
                        None => match comps.len() {
                            1 => self.device_gray.to_rgb(&comps),
                            4 => self.device_cmyk.to_rgb(&comps),
                            _ => self.device_rgb.to_rgb(&comps),
                        },
                    };
                    bc_rgb = [
                        sanitize_unit(rgb[0]),
                        sanitize_unit(rgb[1]),
                        sanitize_unit(rgb[2]),
                    ];
                }
            }
        }

        // Outside-BBox default mask value per ISO 32000-1 §11.6.5.2.
        let default_raw = if is_luminosity {
            let lum = (0.30 * bc_rgb[0] + 0.59 * bc_rgb[1] + 0.11 * bc_rgb[2]).clamp(0.0, 1.0);
            (lum * 255.0 + 0.5) as usize
        } else {
            0usize
        };
        let default_byte = tr_lut[default_raw.min(255)];

        let mut mask = Mask::new(pix_w, pix_h)?;
        mask.data_mut().fill(default_byte);

        // Intersect group BBox with current clip bounds and canvas bounds.
        let [cx0, cy0, cx1, cy1] = state.clip_pixel_bounds(pix_w, pix_h);
        if cx1 <= cx0 || cy1 <= cy0 {
            return Some(mask);
        }
        let (gx0, gy0, gx1, gy1) = match bbox {
            Some(b) => {
                let tb = transform_rect_bounds(b, group_ctm);
                if !tb.iter().all(|v| v.is_finite()) {
                    return Some(mask);
                }
                (
                    (tb[0].floor() as i32).clamp(cx0, cx1),
                    (tb[1].floor() as i32).clamp(cy0, cy1),
                    (tb[2].ceil() as i32).clamp(cx0, cx1),
                    (tb[3].ceil() as i32).clamp(cy0, cy1),
                )
            }
            None => (cx0, cy0, cx1, cy1),
        };
        if gx1 <= gx0 || gy1 <= gy0 {
            return Some(mask);
        }

        let gw = (gx1 - gx0) as u32;
        let gh = (gy1 - gy0) as u32;
        let group_px = (gw as usize).saturating_mul(gh as usize);
        if u64::from(gw).saturating_mul(u64::from(gh)) > MAX_RENDER_PIXELS
            || self.group_pixels_used.saturating_add(group_px) > self.max_group_pixels
        {
            return None;
        }
        let content = self.decode_stream_cached(g_id, g_stream)?;
        let mut group_pix = Pixmap::new(gw, gh)?;
        self.group_pixels_used = self.group_pixels_used.saturating_add(group_px);

        let mut inner_res: Vec<&Dictionary> = Vec::new();
        if let Some((_, Object::Dictionary(own))) = g_stream
            .dict
            .get(b"Resources")
            .ok()
            .and_then(|o| doc.dereference(o).ok())
        {
            inner_res.push(own);
        }
        inner_res.extend_from_slice(resources);

        let off_ctm = pdf_concat(
            group_ctm,
            Transform::from_translate(-(gx0 as f32), -(gy0 as f32)),
        );
        let mut inner_state = self.default_state(off_ctm);
        if let Some(b) = bbox {
            if let Some(bpath) = rect_to_path(b) {
                apply_clip_state(
                    &mut inner_state,
                    Some(&bpath),
                    Some(b),
                    FillRule::Winding,
                    off_ctm,
                    gw,
                    gh,
                );
            }
        }

        if let Some(id) = g_id {
            self.active_forms.push(id);
        }
        let _ = self.exec_stream(
            &content,
            &inner_res,
            inner_state,
            off_ctm,
            depth + 1,
            &mut group_pix,
        );
        if g_id.is_some() {
            self.active_forms.pop();
        }

        // Convert rendered group pixels into soft mask bytes.
        let src_pixels = group_pix.pixels();
        let dst_data = mask.data_mut();
        let pw_usize = pix_w as usize;
        let gw_usize = gw as usize;
        for row in 0..gh as usize {
            let dst_row_off = (gy0 as usize + row) * pw_usize + gx0 as usize;
            let src_row_off = row * gw_usize;
            for col in 0..gw_usize {
                let px = src_pixels[src_row_off + col];
                let raw_idx = if is_luminosity {
                    // Composite premultiplied group pixel over opaque backdrop `/BC`.
                    let a = f32::from(px.alpha()) / 255.0;
                    let inv_a = 1.0 - a;
                    let r = f32::from(px.red()) / 255.0 + bc_rgb[0] * inv_a;
                    let g = f32::from(px.green()) / 255.0 + bc_rgb[1] * inv_a;
                    let b = f32::from(px.blue()) / 255.0 + bc_rgb[2] * inv_a;
                    let lum = (0.30 * r + 0.59 * g + 0.11 * b).clamp(0.0, 1.0);
                    (lum * 255.0 + 0.5) as usize
                } else {
                    usize::from(px.alpha())
                };
                dst_data[dst_row_off + col] = tr_lut[raw_idx.min(255)];
            }
        }

        Some(mask)
    }

    // ------------------------------------------------------------------------
    // Path Painting, Shadings & Patterns
    // ------------------------------------------------------------------------

    fn paint_shading_op<'r>(
        &mut self,
        shade_obj: &Object,
        resources: &[&'r Dictionary],
        state: &mut GraphicsState,
        pixmap: &mut Pixmap,
    ) -> Result<(), RenderError> {
        let pw = pixmap.width();
        let ph = pixmap.height();
        let [bx0, by0, bx1, by1] = state.clip_pixel_bounds(pw, ph);
        if bx1 <= bx0 || by1 <= by0 {
            return Ok(());
        }
        let bounds = Some((bx0 as u32, by0 as u32, bx1 as u32, by1 as u32));
        if state.soft_mask.is_none() {
            let mask = state.ensure_combined_mask(pw, ph, true);
            paint_shading_in_bounds(
                self.doc,
                shade_obj,
                resources,
                state.ctm,
                state.fill_alpha,
                state.blend_mode,
                mask.as_deref(),
                bounds,
                pixmap,
            )?;
            return Ok(());
        }

        let bw = (bx1 - bx0) as u32;
        let bh = (by1 - by0) as u32;
        if u64::from(bw).saturating_mul(u64::from(bh)) > MAX_RENDER_PIXELS {
            return Ok(());
        }
        let Some(mut sub_pix) = Pixmap::new(bw, bh) else {
            return Ok(());
        };
        let shift = Transform::from_translate(-(bx0 as f32), -(by0 as f32));
        let shifted_ctm = pdf_concat(state.ctm, shift);
        paint_shading_in_bounds(
            self.doc,
            shade_obj,
            resources,
            shifted_ctm,
            1.0,
            BlendMode::SourceOver,
            None,
            None,
            &mut sub_pix,
        )?;
        draw_sub_pixmap(
            &sub_pix,
            bx0,
            by0,
            state.fill_alpha,
            state.blend_mode,
            state,
            pixmap,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_fill_path<'r>(
        &mut self,
        path: &Path,
        fill_rule: FillRule,
        state: &mut GraphicsState,
        resources: &[&'r Dictionary],
        initial_ctm: Transform,
        depth: usize,
        pixmap: &mut Pixmap,
    ) -> Result<(), RenderError> {
        let pb = path.bounds();
        let dev_bbox = transform_rect_bounds([pb.left(), pb.top(), pb.right(), pb.bottom()], state.ctm);
        let clip_status = state.rect_clip_status(dev_bbox);
        if clip_status == ClipStatus::Outside {
            return Ok(());
        }

        if state.fill_cs.is_pattern() {
            if let Some(pat_name) = state.fill_pattern.clone() {
                if let Some(dev_path) = path.clone().transform(state.ctm) {
                    let fill_rgb = state.fill_rgb();
                    let fill_alpha = state.fill_alpha;
                    let blend_mode = state.blend_mode;
                    return self.paint_pattern_dev_path(
                        &dev_path,
                        fill_rule,
                        &pat_name,
                        fill_rgb,
                        fill_alpha,
                        blend_mode,
                        state,
                        resources,
                        initial_ctm,
                        depth,
                        pixmap,
                    );
                }
            }
            return Ok(());
        }

        let paint = state.fill_paint();
        let ctm = state.ctm;
        if clip_status == ClipStatus::Straddling
            && state.clip_mask.is_none()
            && state.soft_mask.is_none()
            && let Some(cr) = state.clip_rect
        {
            if with_straddling_rect_clip(pixmap, cr, dev_bbox, |sub, shift, sub_mask| {
                sub.fill_path(path, &paint, fill_rule, pdf_concat(ctm, shift), sub_mask);
            }) {
                return Ok(());
            }
        }
        let mask = state.ensure_combined_mask(
            pixmap.width(),
            pixmap.height(),
            clip_status == ClipStatus::Straddling,
        );
        pixmap.fill_path(path, &paint, fill_rule, ctm, mask.as_deref());
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_stroke_path<'r>(
        &mut self,
        path: &Path,
        state: &mut GraphicsState,
        resources: &[&'r Dictionary],
        initial_ctm: Transform,
        depth: usize,
        pixmap: &mut Pixmap,
    ) -> Result<(), RenderError> {
        let stroke = state.build_stroke();
        let pb = path.bounds();
        let (sx, sy) = state.ctm.get_scale();
        let pad = (stroke.width * sx.max(sy) * stroke.miter_limit.min(4.0)).max(2.0);
        let raw_bbox = transform_rect_bounds([pb.left(), pb.top(), pb.right(), pb.bottom()], state.ctm);
        let dev_bbox = [
            raw_bbox[0] - pad,
            raw_bbox[1] - pad,
            raw_bbox[2] + pad,
            raw_bbox[3] + pad,
        ];
        let clip_status = state.rect_clip_status(dev_bbox);
        if clip_status == ClipStatus::Outside {
            return Ok(());
        }

        if state.stroke_cs.is_pattern() {
            if let Some(pat_name) = state.stroke_pattern.clone() {
                let res_scale = tiny_skia::PathStroker::compute_resolution_scale(&state.ctm);
                let dashed;
                let src = if let Some(ref dash) = stroke.dash {
                    match path.dash(dash, res_scale) {
                        Some(d) => {
                            dashed = d;
                            &dashed
                        }
                        None => path,
                    }
                } else {
                    path
                };
                let mut eff_stroke = stroke.clone();
                if eff_stroke.width == 0.0 {
                    let avg = ((sx + sy) * 0.5).max(1e-4);
                    eff_stroke.width = 1.0 / avg;
                }
                if let Some(stroked) = src.stroke(&eff_stroke, res_scale) {
                    if let Some(dev_path) = stroked.transform(state.ctm) {
                        let stroke_rgb = state.stroke_rgb();
                        let stroke_alpha = state.stroke_alpha;
                        let blend_mode = state.blend_mode;
                        return self.paint_pattern_dev_path(
                            &dev_path,
                            FillRule::Winding,
                            &pat_name,
                            stroke_rgb,
                            stroke_alpha,
                            blend_mode,
                            state,
                            resources,
                            initial_ctm,
                            depth,
                            pixmap,
                        );
                    }
                }
            }
            return Ok(());
        }

        let paint = state.stroke_paint();
        let ctm = state.ctm;
        if clip_status == ClipStatus::Straddling
            && state.clip_mask.is_none()
            && state.soft_mask.is_none()
            && let Some(cr) = state.clip_rect
        {
            if with_straddling_rect_clip(pixmap, cr, dev_bbox, |sub, shift, sub_mask| {
                sub.stroke_path(path, &paint, &stroke, pdf_concat(ctm, shift), sub_mask);
            }) {
                return Ok(());
            }
        }
        let mask = state.ensure_combined_mask(
            pixmap.width(),
            pixmap.height(),
            clip_status == ClipStatus::Straddling,
        );
        pixmap.stroke_path(path, &paint, &stroke, ctm, mask.as_deref());
        Ok(())
    }

    /// Fills an already device-space path `dev_path` with a `/Pattern` resource (Type 1 or Type 2).
    #[allow(clippy::too_many_arguments)]
    fn paint_pattern_dev_path<'r>(
        &mut self,
        dev_path: &Path,
        fill_rule: FillRule,
        pat_name: &[u8],
        base_rgb: [f32; 3],
        alpha: f32,
        blend_mode: BlendMode,
        state: &mut GraphicsState,
        resources: &[&'r Dictionary],
        initial_ctm: Transform,
        depth: usize,
        pixmap: &mut Pixmap,
    ) -> Result<(), RenderError> {
        let doc = self.doc;
        let Some((pat_id, pat_obj)) = find_resource(doc, resources, b"Pattern", pat_name) else {
            return Ok(());
        };
        let (dict, stream_opt) = match pat_obj {
            Object::Dictionary(d) => (d, None),
            Object::Stream(s) => (&s.dict, Some(s)),
            _ => return Ok(()),
        };
        let pat_type = dict.get_int(b"PatternType").unwrap_or(0);
        let pat_mat = read_matrix(doc, dict, b"Matrix").unwrap_or_else(Transform::identity);
        let pat_to_dev = pdf_concat(pat_mat, initial_ctm);
        if !pat_to_dev.is_finite() {
            return Ok(());
        }

        match pat_type {
            // Shading Pattern (Type 2): evaluate on a path-bbox-cropped sub-pixmap + sub-mask
            // instead of allocating a full-page Mask or evaluating full-page shading pixels.
            2 => {
                let Some((_, shade_obj)) =
                    dict.get(b"Shading").ok().and_then(|o| doc.dereference(o).ok())
                else {
                    return Ok(());
                };
                if !matches!(shade_obj, Object::Dictionary(_) | Object::Stream(_)) {
                    return Ok(());
                }
                let mut eff_alpha = alpha;
                if let Some((_, Object::Dictionary(ext_gs))) =
                    dict.get(b"ExtGState").ok().and_then(|o| doc.dereference(o).ok())
                {
                    if let Some(ca) = ext_gs
                        .get(b"ca")
                        .ok()
                        .and_then(|o| doc.dereference(o).ok())
                        .and_then(|(_, o)| o.as_float().ok())
                        .filter(|v| v.is_finite())
                    {
                        eff_alpha *= ca.clamp(0.0, 1.0);
                    }
                }
                let pb = dev_path.bounds();
                if !pb.left().is_finite()
                    || !pb.top().is_finite()
                    || !pb.right().is_finite()
                    || !pb.bottom().is_finite()
                {
                    return Ok(());
                }
                let [cx0, cy0, cx1, cy1] = state.clip_pixel_bounds(pixmap.width(), pixmap.height());
                let bx0 = (pb.left().floor() as i32).clamp(cx0, cx1);
                let by0 = (pb.top().floor() as i32).clamp(cy0, cy1);
                let bx1 = (pb.right().ceil() as i32).clamp(cx0, cx1);
                let by1 = (pb.bottom().ceil() as i32).clamp(cy0, cy1);
                if bx1 <= bx0 || by1 <= by0 {
                    return Ok(());
                }
                let bw = (bx1 - bx0) as u32;
                let bh = (by1 - by0) as u32;
                if u64::from(bw).saturating_mul(u64::from(bh)) > MAX_RENDER_PIXELS {
                    return Ok(());
                }
                let (Some(mut sub_pixmap), Some(mut sub_mask)) =
                    (Pixmap::new(bw, bh), Mask::new(bw, bh))
                else {
                    return Ok(());
                };
                let shift = Transform::from_translate(-(bx0 as f32), -(by0 as f32));
                sub_mask.fill_path(dev_path, fill_rule, true, shift);
                let shifted_ctm = pdf_concat(pat_to_dev, shift);
                paint_shading_in_bounds(
                    doc,
                    shade_obj,
                    resources,
                    shifted_ctm,
                    1.0,
                    BlendMode::SourceOver,
                    Some(&sub_mask),
                    None,
                    &mut sub_pixmap,
                )?;
                draw_sub_pixmap(
                    &sub_pixmap,
                    bx0,
                    by0,
                    eff_alpha,
                    blend_mode,
                    state,
                    pixmap,
                );
            }

            // Tiling Pattern (Type 1)
            1 => {
                if depth >= MAX_RENDER_DEPTH || self.budget_exhausted {
                    return Ok(());
                }
                if let Some(id) = pat_id {
                    if self.active_patterns.contains(&id) {
                        return Ok(());
                    }
                }
                let Some(stream) = stream_opt else {
                    return Ok(());
                };
                let Some(bbox) = read_rect(doc, dict, b"BBox") else {
                    return Ok(());
                };
                let xstep = dict
                    .get(b"XStep")
                    .ok()
                    .and_then(|o| doc.dereference(o).ok())
                    .and_then(|(_, o)| o.as_float().ok())
                    .filter(|v| v.is_finite())
                    .map(f32::abs)
                    .unwrap_or(bbox[2] - bbox[0]);
                let ystep = dict
                    .get(b"YStep")
                    .ok()
                    .and_then(|o| doc.dereference(o).ok())
                    .and_then(|(_, o)| o.as_float().ok())
                    .filter(|v| v.is_finite())
                    .map(f32::abs)
                    .unwrap_or(bbox[3] - bbox[1]);
                if xstep <= 1e-4 || ystep <= 1e-4 {
                    return Ok(());
                }

                let step_px_x = (xstep * pat_to_dev.sx).hypot(xstep * pat_to_dev.ky);
                let step_px_y = (ystep * pat_to_dev.kx).hypot(ystep * pat_to_dev.sy);
                if !step_px_x.is_finite()
                    || !step_px_y.is_finite()
                    || step_px_x < 1e-3
                    || step_px_y < 1e-3
                {
                    return Ok(());
                }
                let tile_w = step_px_x.round().clamp(1.0, MAX_TILE_DIM) as u32;
                let tile_h = step_px_y.round().clamp(1.0, MAX_TILE_DIM) as u32;
                let Some(mut tile_pix) = Pixmap::new(tile_w, tile_h) else {
                    return Ok(());
                };

                let sx = tile_w as f32 / xstep;
                let sy = tile_h as f32 / ystep;
                let tile_ctm =
                    Transform::from_row(sx, 0.0, 0.0, sy, -bbox[0] * sx, -bbox[1] * sy);

                let Some(content) = self.decode_stream_cached(pat_id, stream) else {
                    return Ok(());
                };
                let mut inner_res: Vec<&Dictionary> = Vec::new();
                if let Some((_, Object::Dictionary(own))) =
                    dict.get(b"Resources").ok().and_then(|o| doc.dereference(o).ok())
                {
                    inner_res.push(own);
                }
                inner_res.extend_from_slice(resources);

                let mut tile_state = self.default_state(tile_ctm);
                let paint_type = dict.get_int(b"PaintType").unwrap_or(1);
                if paint_type == 2 {
                    // Uncolored tiling pattern inherits the outer pattern's base color.
                    tile_state.fill_cs = Arc::clone(&self.device_rgb);
                    tile_state.fill_color = base_rgb.to_vec();
                    tile_state.stroke_cs = Arc::clone(&self.device_rgb);
                    tile_state.stroke_color = base_rgb.to_vec();
                }

                // Clip tile rendering to pattern `/BBox`.
                if let Some(bbox_path) = rect_to_path(bbox) {
                    apply_clip_state(
                        &mut tile_state,
                        Some(&bbox_path),
                        Some(bbox),
                        FillRule::Winding,
                        tile_ctm,
                        tile_w,
                        tile_h,
                    );
                }

                if let Some(id) = pat_id {
                    self.active_patterns.push(id);
                }
                let res = self.exec_stream(
                    &content,
                    &inner_res,
                    tile_state,
                    tile_ctm,
                    depth + 1,
                    &mut tile_pix,
                );
                if pat_id.is_some() {
                    self.active_patterns.pop();
                }
                res?;

                let tile_to_pat =
                    Transform::from_row(1.0 / sx, 0.0, 0.0, 1.0 / sy, bbox[0], bbox[1]);
                let tile_to_dev = pdf_concat(tile_to_pat, pat_to_dev);
                if !tile_to_dev.is_finite() || tile_to_dev.invert().is_none() {
                    return Ok(());
                }

                let paint = Paint {
                    shader: Pattern::new(
                        tile_pix.as_ref(),
                        SpreadMode::Repeat,
                        FilterQuality::Bilinear,
                        sanitize_unit(alpha),
                        tile_to_dev,
                    ),
                    blend_mode,
                    anti_alias: true,
                    ..Paint::default()
                };
                let pb = dev_path.bounds();
                let dev_bbox = [pb.left(), pb.top(), pb.right(), pb.bottom()];
                let clip_status = state.rect_clip_status(dev_bbox);
                if clip_status == ClipStatus::Outside {
                    return Ok(());
                }
                let mask = state.ensure_combined_mask(
                    pixmap.width(),
                    pixmap.height(),
                    clip_status == ClipStatus::Straddling,
                );
                pixmap.fill_path(
                    dev_path,
                    &paint,
                    fill_rule,
                    Transform::identity(),
                    mask.as_deref(),
                );
            }
            _ => {}
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Text Rendering
    // ------------------------------------------------------------------------

    fn resolve_font<'r>(&mut self, resources: &[&'r Dictionary], name: &[u8]) -> Option<FontRef> {
        let doc = self.doc;
        let (fid, Object::Dictionary(dict)) = find_resource(doc, resources, b"Font", name)? else {
            return None;
        };
        Some(self.load_font_dict(fid, dict))
    }

    fn load_font_dict(&mut self, fid: Option<ObjectId>, dict: &Dictionary) -> FontRef {
        if let Some(id) = fid {
            if let Some(cached) = self.loaded_fonts.get(&id) {
                return cached.clone();
            }
            let font_key = ((id.0 as usize) << 1) | 1;
            let loaded = FontRef {
                font: Rc::new(font::load(self.doc, dict)),
                dict: Rc::new(dict.clone()),
                font_key,
            };
            self.loaded_fonts.insert(id, loaded.clone());
            return loaded;
        }
        let font_key = self.next_inline_font_key;
        self.next_inline_font_key = self.next_inline_font_key.wrapping_add(2);
        FontRef {
            font: Rc::new(font::load(self.doc, dict)),
            dict: Rc::new(dict.clone()),
            font_key,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn show_string<'r>(
        &mut self,
        bytes: &[u8],
        state: &mut GraphicsState,
        resources: &[&'r Dictionary],
        initial_ctm: Transform,
        depth: usize,
        tm: &mut Transform,
        text_clip_mask: &mut Option<Mask>,
        pixmap: &mut Pixmap,
    ) -> Result<(), RenderError> {
        let Some(ref font_ref) = state.font else {
            return Ok(());
        };
        let font = Rc::clone(&font_ref.font);
        let font_dict = Rc::clone(&font_ref.dict);
        let font_key = font_ref.font_key;
        let code_len = font.code_len.max(1);
        let is_vertical = font.is_vertical();

        let mode = state.render_mode;
        let do_fill = matches!(mode, 0 | 2 | 4 | 6);
        let do_stroke = matches!(mode, 1 | 2 | 5 | 6);
        let do_clip = matches!(mode, 4..=7);
        let hidden = self.oc_hidden_depth > 0 || state.is_clipped_out();

        let text_scale = Transform::from_row(
            state.font_size * state.horiz_scale,
            0.0,
            0.0,
            state.font_size,
            0.0,
            state.rise,
        );

        for chunk in bytes.chunks(code_len) {
            if self.budget_exhausted || !self.consume_op() {
                break;
            }
            let code = chunk
                .iter()
                .fold(0u32, |acc, &b| (acc << 8) | u32::from(b));
            let (width_1000, width_guessed) = font.width(code);
            let advance_em = width_1000 as f32 * 0.001;
            let (w1y, vx, vy) = if is_vertical {
                font.vertical_metrics(code, width_1000 as f32)
            } else {
                (0.0, 0.0, 0.0)
            };

            let glyph_origin = if is_vertical {
                Transform::from_translate(-vx * 0.001, -vy * 0.001)
            } else {
                Transform::identity()
            };
            let local_base = pdf_concat(pdf_concat(glyph_origin, text_scale), *tm);
            let trm_base = pdf_concat(local_base, state.ctm);

            if !hidden && trm_base.is_finite() && (do_fill || do_stroke || do_clip) {
                let unicode = font
                    .unicode(code)
                    .first()
                    .copied()
                    .filter(|&cp| cp != 0 && cp != REPLACEMENT)
                    .and_then(char::from_u32);

                let pdf_width_opt = (!width_guessed && !is_vertical).then_some(width_1000 as f32);
                let (resolved, x_scale) = self.font_cache.glyph_outline_fitted(
                    self.doc,
                    &font_dict,
                    font_key,
                    code,
                    unicode,
                    pdf_width_opt,
                );

                let (local, trm) = if (x_scale - 1.0).abs() > 1e-4 {
                    let sx = Transform::from_scale(x_scale, 1.0);
                    let l = pdf_concat(sx, local_base);
                    (l, pdf_concat(l, state.ctm))
                } else {
                    (local_base, trm_base)
                };

                match resolved {
                    ResolvedGlyph::Path(glyph_path) => {
                        let gb = glyph_path.bounds();
                        let dev_bbox =
                            transform_rect_bounds([gb.left(), gb.top(), gb.right(), gb.bottom()], trm);
                        let clip_status = state.rect_clip_status(dev_bbox);

                        if do_fill && clip_status != ClipStatus::Outside {
                            if state.fill_cs.is_pattern() {
                                if let Some(pat_name) = state.fill_pattern.clone() {
                                    if let Some(dev_path) = glyph_path.clone().transform(trm) {
                                        let fill_rgb = state.fill_rgb();
                                        let fill_alpha = state.fill_alpha;
                                        let blend_mode = state.blend_mode;
                                        self.paint_pattern_dev_path(
                                            &dev_path,
                                            FillRule::Winding,
                                            &pat_name,
                                            fill_rgb,
                                            fill_alpha,
                                            blend_mode,
                                            state,
                                            resources,
                                            initial_ctm,
                                            depth,
                                            pixmap,
                                        )?;
                                    }
                                }
                            } else {
                                let paint = state.fill_paint();
                                let mut drew_sub = false;
                                if clip_status == ClipStatus::Straddling
                                    && state.clip_mask.is_none()
                                    && state.soft_mask.is_none()
                                    && let Some(cr) = state.clip_rect
                                {
                                    drew_sub = with_straddling_rect_clip(
                                        pixmap,
                                        cr,
                                        dev_bbox,
                                        |sub, shift, sub_mask| {
                                            sub.fill_path(
                                                &glyph_path,
                                                &paint,
                                                FillRule::Winding,
                                                pdf_concat(trm, shift),
                                                sub_mask,
                                            );
                                        },
                                    );
                                }
                                if !drew_sub {
                                    let mask = state.ensure_combined_mask(
                                        pixmap.width(),
                                        pixmap.height(),
                                        clip_status == ClipStatus::Straddling,
                                    );
                                    pixmap.fill_path(
                                        &glyph_path,
                                        &paint,
                                        FillRule::Winding,
                                        trm,
                                        mask.as_deref(),
                                    );
                                }
                            }
                        }
                        if do_stroke {
                            // Stroke width is defined in user space (scaled by CTM, not font size).
                            if let Some(user_glyph) = glyph_path.clone().transform(local) {
                                self.paint_stroke_path(
                                    &user_glyph,
                                    state,
                                    resources,
                                    initial_ctm,
                                    depth,
                                    pixmap,
                                )?;
                            }
                        }
                        if do_clip {
                            if text_clip_mask.is_none() {
                                *text_clip_mask = Mask::new(pixmap.width(), pixmap.height());
                            }
                            if let Some(mask) = text_clip_mask.as_mut() {
                                mask.fill_path(&glyph_path, FillRule::Winding, true, trm);
                            }
                        }
                    }
                    ResolvedGlyph::Type3 {
                        charproc,
                        font_matrix,
                        resources: t3_res,
                    } => {
                        if depth < MAX_RENDER_DEPTH && (do_fill || do_stroke) {
                            let fm = Transform::from_row(
                                font_matrix[0],
                                font_matrix[1],
                                font_matrix[2],
                                font_matrix[3],
                                font_matrix[4],
                                font_matrix[5],
                            );
                            let t3_ctm = pdf_concat(fm, trm);
                            if t3_ctm.is_finite() {
                                if let Some(cp_bytes) = self.extract_charproc_bytes(&charproc) {
                                    let mut inner_state = state.clone();
                                    inner_state.ctm = t3_ctm;
                                    let mut inner_res: Vec<&Dictionary> = Vec::new();
                                    if let Some(ref own) = t3_res {
                                        inner_res.push(own);
                                    }
                                    inner_res.extend_from_slice(resources);
                                    self.exec_stream(
                                        &cp_bytes,
                                        &inner_res,
                                        inner_state,
                                        initial_ctm,
                                        depth + 1,
                                        pixmap,
                                    )?;
                                }
                            }
                        }
                    }
                    ResolvedGlyph::Empty => {}
                }
            }

            // Advance text matrix per ISO 32000-1 §9.4.4.
            if is_vertical {
                let mut dy = (w1y * 0.001) * state.font_size + state.char_space;
                if code_len == 1 && code == 32 {
                    dy += state.word_space;
                }
                if dy.is_finite() {
                    *tm = tm.pre_translate(0.0, dy);
                }
            } else {
                let mut dx = (advance_em * state.font_size + state.char_space) * state.horiz_scale;
                if code_len == 1 && code == 32 {
                    dx += state.word_space * state.horiz_scale;
                }
                if dx.is_finite() {
                    *tm = tm.pre_translate(dx, 0.0);
                }
            }
        }

        Ok(())
    }

    fn extract_charproc_bytes(&self, obj: &Object) -> Option<Vec<u8>> {
        let (_, resolved) = self.doc.dereference(obj).ok()?;
        match resolved {
            Object::Stream(s) => s.decompressed_content().ok(),
            Object::Array(items) => {
                let mut out = Vec::new();
                for item in items {
                    if let Ok((_, Object::Stream(s))) = self.doc.dereference(item) {
                        if let Ok(bytes) = s.decompressed_content() {
                            out.extend_from_slice(&bytes);
                            out.push(b'\n');
                        }
                    }
                }
                Some(out)
            }
            _ => None,
        }
    }

    // ------------------------------------------------------------------------
    // XObjects (Image & Form)
    // ------------------------------------------------------------------------

    fn exec_xobject<'r>(
        &mut self,
        resources: &[&'r Dictionary],
        name: &[u8],
        state: &mut GraphicsState,
        depth: usize,
        pixmap: &mut Pixmap,
    ) -> Result<(), RenderError> {
        let doc = self.doc;
        let Some((xobj_id, Object::Stream(stream))) =
            find_resource(doc, resources, b"XObject", name)
        else {
            return Ok(());
        };

        // Honor Optional Content `/OC` attached directly to the XObject.
        if let Some((oc_id, oc_obj)) = stream
            .dict
            .get(b"OC")
            .ok()
            .and_then(|o| doc.dereference(o).ok())
        {
            if self.is_oc_hidden(oc_id, oc_obj) {
                return Ok(());
            }
        }

        let subtype = stream
            .dict
            .get(b"Subtype")
            .ok()
            .and_then(|o| doc.dereference(o).ok())
            .and_then(|(_, o)| o.as_name().ok());

        match subtype {
            Some(b"Image") => {
                if self.oc_hidden_depth > 0 || state.is_clipped_out() || !state.ctm.is_finite() {
                    return Ok(());
                }
                let unit_bbox = transform_rect_bounds([0.0, 0.0, 1.0, 1.0], state.ctm);
                if state.rect_clip_status(unit_bbox) == ClipStatus::Outside {
                    return Ok(());
                }
                if let Some(img_pix) =
                    self.decode_image_xobject_cached(xobj_id, stream, resources, state.fill_rgb())
                {
                    draw_image_pixmap(&img_pix, state, pixmap);
                }
            }
            Some(b"Form") => {
                if depth >= MAX_RENDER_DEPTH || self.budget_exhausted {
                    return Ok(());
                }
                if let Some(id) = xobj_id {
                    if self.active_forms.contains(&id) {
                        return Ok(());
                    }
                }

                let form_mat =
                    read_matrix(doc, &stream.dict, b"Matrix").unwrap_or_else(Transform::identity);
                let form_ctm = pdf_concat(form_mat, state.ctm);
                if !form_ctm.is_finite() {
                    return Ok(());
                }
                let bbox = read_rect(doc, &stream.dict, b"BBox");

                let Some(content) = self.decode_stream_cached(xobj_id, stream) else {
                    return Ok(());
                };

                let mut inner_res: Vec<&Dictionary> = Vec::new();
                if let Some((_, Object::Dictionary(own))) = stream
                    .dict
                    .get(b"Resources")
                    .ok()
                    .and_then(|o| doc.dereference(o).ok())
                {
                    inner_res.push(own);
                }
                inner_res.extend_from_slice(resources);

                let is_transparency_group = stream
                    .dict
                    .get(b"Group")
                    .ok()
                    .and_then(|o| doc.dereference(o).ok())
                    .and_then(|(_, o)| o.as_dict().ok())
                    .and_then(|g| g.get(b"S").ok())
                    .and_then(|o| doc.dereference(o).ok())
                    .is_some_and(|(_, o)| matches!(o, Object::Name(n) if n == b"Transparency"));

                if let Some(id) = xobj_id {
                    self.active_forms.push(id);
                }

                let res = if is_transparency_group {
                    self.exec_transparency_group(
                        &content,
                        &inner_res,
                        state,
                        form_ctm,
                        bbox,
                        depth,
                        pixmap,
                    )
                } else {
                    let mut inner_state = state.clone();
                    inner_state.ctm = form_ctm;
                    if let Some(b) = bbox {
                        if let Some(bpath) = rect_to_path(b) {
                            apply_clip_state(
                                &mut inner_state,
                                Some(&bpath),
                                Some(b),
                                FillRule::Winding,
                                form_ctm,
                                pixmap.width(),
                                pixmap.height(),
                            );
                        }
                    }
                    self.exec_stream(
                        &content,
                        &inner_res,
                        inner_state,
                        form_ctm,
                        depth + 1,
                        pixmap,
                    )
                };

                if xobj_id.is_some() {
                    self.active_forms.pop();
                }
                res?;
            }
            _ => {}
        }

        Ok(())
    }

    /// Decodes an Image XObject using the page-local cache, swallowing per-image decode or
    /// over-budget errors so a single corrupt or oversized image never fails the whole page.
    fn decode_image_xobject_cached<'r>(
        &mut self,
        xobj_id: Option<ObjectId>,
        stream: &Stream,
        resources: &[&'r Dictionary],
        fill_rgb: [f32; 3],
    ) -> Option<Arc<Pixmap>> {
        let is_image_mask = stream
            .dict
            .get(b"ImageMask")
            .ok()
            .and_then(|o| self.doc.dereference(o).ok())
            .and_then(|(_, r)| r.as_bool().ok())
            .unwrap_or(false);

        let cache_key = xobj_id.map(|id| ImageCacheKey {
            id,
            stencil_rgb: is_image_mask.then(|| {
                [
                    (sanitize_unit(fill_rgb[0]) * 255.0 + 0.5) as u8,
                    (sanitize_unit(fill_rgb[1]) * 255.0 + 0.5) as u8,
                    (sanitize_unit(fill_rgb[2]) * 255.0 + 0.5) as u8,
                ]
            }),
        });

        if let Some(key) = cache_key {
            if let Some(hit) = self.image_cache.get(&key) {
                return hit.clone();
            }
        }

        let decoded = match decode_image_xobject(self.doc, stream, resources, fill_rgb, 1.0) {
            Ok(Some(pm)) => Some(Arc::new(pm)),
            Ok(None) | Err(_) => None,
        };

        if let Some(key) = cache_key {
            match &decoded {
                Some(arc_pm) => {
                    let px = (arc_pm.width() as usize).saturating_mul(arc_pm.height() as usize);
                    let fits = (self.image_cache_pixels == 0 && px <= MAX_IMAGE_PIXELS as usize)
                        || self.image_cache_pixels.saturating_add(px) <= MAX_IMAGE_CACHE_PIXELS;
                    if fits && self.image_cache.len() < MAX_IMAGE_CACHE_ENTRIES {
                        self.image_cache_pixels = self.image_cache_pixels.saturating_add(px);
                        self.image_cache.insert(key, Some(Arc::clone(arc_pm)));
                    }
                }
                None => {
                    if self.image_cache.len() < MAX_IMAGE_CACHE_ENTRIES {
                        self.image_cache.insert(key, None);
                    }
                }
            }
        }

        decoded
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_transparency_group<'r>(
        &mut self,
        content: &[u8],
        inner_res: &[&'r Dictionary],
        outer_state: &mut GraphicsState,
        form_ctm: Transform,
        bbox: Option<[f32; 4]>,
        depth: usize,
        pixmap: &mut Pixmap,
    ) -> Result<(), RenderError> {
        let [cx0, cy0, cx1, cy1] = outer_state.clip_pixel_bounds(pixmap.width(), pixmap.height());
        if cx1 <= cx0 || cy1 <= cy0 {
            return Ok(());
        }
        let (gx0, gy0, gx1, gy1) = match bbox {
            Some(b) => {
                let tb = transform_rect_bounds(b, form_ctm);
                if !tb.iter().all(|v| v.is_finite()) {
                    return Ok(());
                }
                let x0 = (tb[0].floor() as i32).clamp(cx0, cx1);
                let y0 = (tb[1].floor() as i32).clamp(cy0, cy1);
                let x1 = (tb[2].ceil() as i32).clamp(cx0, cx1);
                let y1 = (tb[3].ceil() as i32).clamp(cy0, cy1);
                (x0, y0, x1, y1)
            }
            None => (cx0, cy0, cx1, cy1),
        };
        if gx1 <= gx0 || gy1 <= gy0 {
            return Ok(());
        }
        let gw = (gx1 - gx0) as u32;
        let gh = (gy1 - gy0) as u32;
        let group_px = (gw as usize).saturating_mul(gh as usize);

        // If offscreen allocation would exceed page group pixel budget, fall back to direct
        // rendering into the parent pixmap without allocating a new offscreen buffer.
        if u64::from(gw).saturating_mul(u64::from(gh)) > MAX_RENDER_PIXELS
            || self.group_pixels_used.saturating_add(group_px) > self.max_group_pixels
        {
            let mut fallback_state = outer_state.clone();
            fallback_state.ctm = form_ctm;
            if let Some(b) = bbox {
                if let Some(bpath) = rect_to_path(b) {
                    apply_clip_state(
                        &mut fallback_state,
                        Some(&bpath),
                        Some(b),
                        FillRule::Winding,
                        form_ctm,
                        pixmap.width(),
                        pixmap.height(),
                    );
                }
            }
            return self.exec_stream(
                content,
                inner_res,
                fallback_state,
                form_ctm,
                depth + 1,
                pixmap,
            );
        }

        let Some(mut group_pix) = Pixmap::new(gw, gh) else {
            return Ok(());
        };
        self.group_pixels_used = self.group_pixels_used.saturating_add(group_px);

        let off_ctm = pdf_concat(
            form_ctm,
            Transform::from_translate(-(gx0 as f32), -(gy0 as f32)),
        );
        let mut inner_state = outer_state.clone();
        inner_state.ctm = off_ctm;
        inner_state.clip_rect = None;
        inner_state.clip_rect_pending = false;
        inner_state.clip_mask = None;
        inner_state.soft_mask = None;
        inner_state.effective_mask = None;
        // Group alpha, blend mode, and soft mask apply when compositing the group onto the parent.
        inner_state.fill_alpha = 1.0;
        inner_state.stroke_alpha = 1.0;
        inner_state.blend_mode = BlendMode::SourceOver;

        if let Some(b) = bbox {
            if let Some(bpath) = rect_to_path(b) {
                apply_clip_state(
                    &mut inner_state,
                    Some(&bpath),
                    Some(b),
                    FillRule::Winding,
                    off_ctm,
                    gw,
                    gh,
                );
            }
        }

        self.exec_stream(
            content,
            inner_res,
            inner_state,
            off_ctm,
            depth + 1,
            &mut group_pix,
        )?;

        if self.oc_hidden_depth == 0 {
            draw_sub_pixmap(
                &group_pix,
                gx0,
                gy0,
                outer_state.fill_alpha,
                outer_state.blend_mode,
                outer_state,
                pixmap,
            );
        }

        Ok(())
    }

    // ------------------------------------------------------------------------
    // Visible Annotations (/Annots)
    // ------------------------------------------------------------------------

    fn render_annotations<'r>(
        &mut self,
        page_id: ObjectId,
        page_resources: &[&'r Dictionary],
        base_ctm: Transform,
        pixmap: &mut Pixmap,
    ) -> Result<(), RenderError> {
        if self.budget_exhausted {
            return Ok(());
        }
        let doc = self.doc;
        let Ok(page_dict) = doc.get_dictionary(page_id) else {
            return Ok(());
        };
        let Ok(annots_obj) = page_dict.get(b"Annots") else {
            return Ok(());
        };
        let Ok((_, Object::Array(annots))) = doc.dereference(annots_obj) else {
            return Ok(());
        };

        for annot_ref in annots.iter().take(MAX_ANNOTATIONS) {
            if self.budget_exhausted {
                break;
            }
            let Ok((_, Object::Dictionary(annot))) = doc.dereference(annot_ref) else {
                continue;
            };
            let flags = annot.get_int(b"F").unwrap_or(0);
            // Skip Hidden (bit 2, 0x02) and NoView (bit 6, 0x20) annotations.
            if (flags & 0x02) != 0 || (flags & 0x20) != 0 {
                continue;
            }
            // Honor Optional Content `/OC` on the annotation if present.
            if let Some((oc_id, oc_obj)) = annot
                .get(b"OC")
                .ok()
                .and_then(|o| doc.dereference(o).ok())
            {
                if self.is_oc_hidden(oc_id, oc_obj) {
                    continue;
                }
            }
            let Some(rect) = read_rect(doc, annot, b"Rect") else {
                continue;
            };
            if rect[2] <= rect[0] || rect[3] <= rect[1] {
                continue;
            }

            let Ok((_, Object::Dictionary(ap))) =
                annot.get(b"AP").and_then(|o| doc.dereference(o))
            else {
                continue;
            };
            let Ok(n_obj) = ap.get(b"N") else { continue };
            let ap_stream = match doc.dereference(n_obj) {
                Ok((id, Object::Stream(s))) => Some((id, s)),
                Ok((_, Object::Dictionary(states))) => {
                    let as_name = annot
                        .get(b"AS")
                        .ok()
                        .and_then(|o| doc.dereference(o).ok())
                        .and_then(|(_, o)| o.as_name().ok());
                    as_name
                        .and_then(|nm| states.get(nm).ok())
                        .and_then(|o| doc.dereference(o).ok())
                        .and_then(|(id, o)| match o {
                            Object::Stream(s) => Some((id, s)),
                            _ => None,
                        })
                }
                _ => None,
            };
            let Some((ap_id, stream)) = ap_stream else {
                continue;
            };

            let ap_mat =
                read_matrix(doc, &stream.dict, b"Matrix").unwrap_or_else(Transform::identity);
            let bbox = read_rect(doc, &stream.dict, b"BBox")
                .unwrap_or([0.0, 0.0, rect[2] - rect[0], rect[3] - rect[1]]);
            let tb = transform_rect_bounds(bbox, ap_mat);
            let tw = tb[2] - tb[0];
            let th = tb[3] - tb[1];
            if !tw.is_finite() || !th.is_finite() || tw <= 1e-6 || th <= 1e-6 {
                continue;
            }
            let sx = (rect[2] - rect[0]) / tw;
            let sy = (rect[3] - rect[1]) / th;
            let fit = Transform::from_row(
                sx,
                0.0,
                0.0,
                sy,
                rect[0] - tb[0] * sx,
                rect[1] - tb[1] * sy,
            );
            let annot_ctm = pdf_concat(pdf_concat(ap_mat, fit), base_ctm);
            if !annot_ctm.is_finite() {
                continue;
            }

            let Some(content) = self.decode_stream_cached(ap_id, stream) else {
                continue;
            };
            let mut inner_res: Vec<&Dictionary> = Vec::new();
            if let Some((_, Object::Dictionary(own))) = stream
                .dict
                .get(b"Resources")
                .ok()
                .and_then(|o| doc.dereference(o).ok())
            {
                inner_res.push(own);
            }
            inner_res.extend_from_slice(page_resources);

            let mut ap_state = self.default_state(annot_ctm);
            if let Some(rpath) = rect_to_path(rect) {
                apply_clip_state(
                    &mut ap_state,
                    Some(&rpath),
                    Some(rect),
                    FillRule::Winding,
                    base_ctm,
                    pixmap.width(),
                    pixmap.height(),
                );
            }
            self.exec_stream(&content, &inner_res, ap_state, annot_ctm, 1, pixmap)?;
        }

        Ok(())
    }

    // ------------------------------------------------------------------------
    // Optional Content & Stream Cache Helpers
    // ------------------------------------------------------------------------

    fn is_oc_hidden(&self, id: Option<ObjectId>, obj: &Object) -> bool {
        let Object::Dictionary(dict) = obj else {
            return false;
        };
        match dict.get(b"Type").and_then(Object::as_name).ok() {
            Some(b"OCG") => {
                let Some(id) = id else { return false };
                if self.oc_base_off {
                    !self.oc_on.contains(&id.0)
                } else {
                    self.oc_off.contains(&id.0)
                }
            }
            Some(b"OCMD") => {
                let policy = dict.get(b"P").and_then(Object::as_name).unwrap_or(b"AnyOn");
                let ocgs: Vec<u32> = match dict
                    .get(b"OCGs")
                    .ok()
                    .and_then(|o| self.doc.dereference(o).ok())
                {
                    Some((Some(single), Object::Dictionary(_))) => vec![single.0],
                    Some((_, Object::Array(arr))) => arr
                        .iter()
                        .filter_map(|o| o.as_reference().ok().map(|r| r.0))
                        .collect(),
                    _ => Vec::new(),
                };
                if ocgs.is_empty() {
                    return false;
                }
                let is_on = |num: u32| {
                    if self.oc_base_off {
                        self.oc_on.contains(&num)
                    } else {
                        !self.oc_off.contains(&num)
                    }
                };
                let visible = match policy {
                    b"AllOn" => ocgs.iter().all(|&n| is_on(n)),
                    b"AnyOff" => ocgs.iter().any(|&n| !is_on(n)),
                    b"AllOff" => ocgs.iter().all(|&n| !is_on(n)),
                    _ => ocgs.iter().any(|&n| is_on(n)),
                };
                !visible
            }
            _ => false,
        }
    }

    fn decode_stream_cached(&mut self, id: Option<ObjectId>, stream: &Stream) -> Option<Rc<Vec<u8>>> {
        if let Some(oid) = id {
            if let Some(cached) = self.stream_cache.get(&oid) {
                return Some(Rc::clone(cached));
            }
            let bytes = stream.decompressed_content().ok()?;
            let rc = Rc::new(bytes);
            self.stream_cache.insert(oid, Rc::clone(&rc));
            return Some(rc);
        }
        stream.decompressed_content().ok().map(Rc::new)
    }
}

// ============================================================================
// Drawing, Clipping & Parsing Helpers
// ============================================================================

/// Composites a decoded image `Pixmap` into PDF's unit square `[0, 0]..[1, 1]` transformed by `ctm`.
fn draw_image_pixmap(img_pix: &Pixmap, state: &mut GraphicsState, pixmap: &mut Pixmap) {
    let iw = img_pix.width() as f32;
    let ih = img_pix.height() as f32;
    if iw <= 0.0 || ih <= 0.0 {
        return;
    }
    // PDF unit square has (0, 0) at bottom-left, whereas Pixmap has (0, 0) at top-left.
    let img_to_unit = Transform::from_row(1.0 / iw, 0.0, 0.0, -1.0 / ih, 0.0, 1.0);
    let img_to_dev = pdf_concat(img_to_unit, state.ctm);
    if !img_to_dev.is_finite() {
        return;
    }
    let dev_bbox = transform_rect_bounds([0.0, 0.0, 1.0, 1.0], state.ctm);
    let clip_status = state.rect_clip_status(dev_bbox);
    if clip_status == ClipStatus::Outside {
        return;
    }
    let paint = PixmapPaint {
        opacity: sanitize_unit(state.fill_alpha),
        blend_mode: state.blend_mode,
        quality: FilterQuality::Bilinear,
    };
    if clip_status == ClipStatus::Straddling
        && state.clip_mask.is_none()
        && state.soft_mask.is_none()
        && let Some(cr) = state.clip_rect
    {
        if with_straddling_rect_clip(pixmap, cr, dev_bbox, |sub, shift, sub_mask| {
            sub.draw_pixmap(0, 0, img_pix.as_ref(), &paint, pdf_concat(img_to_dev, shift), sub_mask);
        }) {
            return;
        }
    }
    let mask = state.ensure_combined_mask(
        pixmap.width(),
        pixmap.height(),
        clip_status == ClipStatus::Straddling,
    );
    pixmap.draw_pixmap(0, 0, img_pix.as_ref(), &paint, img_to_dev, mask.as_deref());
}

/// Composites an axis-aligned device-pixel `sub_pix` at `(x, y)` onto `pixmap`, respecting
/// `state`'s clip rect, clip mask, and soft mask without unnecessary full-page mask allocation.
fn draw_sub_pixmap(
    sub_pix: &Pixmap,
    x: i32,
    y: i32,
    alpha: f32,
    blend_mode: BlendMode,
    state: &mut GraphicsState,
    pixmap: &mut Pixmap,
) {
    let dev_bbox = [
        x as f32,
        y as f32,
        (x + sub_pix.width() as i32) as f32,
        (y + sub_pix.height() as i32) as f32,
    ];
    let clip_status = state.rect_clip_status(dev_bbox);
    if clip_status == ClipStatus::Outside {
        return;
    }
    let paint = PixmapPaint {
        opacity: sanitize_unit(alpha),
        blend_mode,
        quality: FilterQuality::Nearest,
    };
    if clip_status == ClipStatus::Straddling
        && state.clip_mask.is_none()
        && state.soft_mask.is_none()
        && let Some(cr) = state.clip_rect
    {
        // Fast path when `sub_pix` already lies inside integer-aligned `clip_rect`:
        let is_int_aligned = cr.iter().all(|v| (v - v.round()).abs() < 1e-3);
        if is_int_aligned
            && dev_bbox[0] >= cr[0].round()
            && dev_bbox[1] >= cr[1].round()
            && dev_bbox[2] <= cr[2].round()
            && dev_bbox[3] <= cr[3].round()
        {
            pixmap.draw_pixmap(x, y, sub_pix.as_ref(), &paint, Transform::identity(), None);
            return;
        }
        if with_straddling_rect_clip(pixmap, cr, dev_bbox, |sub, shift, sub_mask| {
            let sx = x + shift.tx.round() as i32;
            let sy = y + shift.ty.round() as i32;
            sub.draw_pixmap(sx, sy, sub_pix.as_ref(), &paint, Transform::identity(), sub_mask);
        }) {
            return;
        }
    }
    let mask = state.ensure_combined_mask(
        pixmap.width(),
        pixmap.height(),
        clip_status == ClipStatus::Straddling,
    );
    pixmap.draw_pixmap(
        x,
        y,
        sub_pix.as_ref(),
        &paint,
        Transform::identity(),
        mask.as_deref(),
    );
}

/// Renders a single primitive that straddles an axis-aligned `clip_rect` into a tiny
/// intersection-sized sub-pixmap (copy -> draw -> copy back) so we avoid allocating a
/// full-page `Mask`. Returns `false` if the intersection exceeds `MAX_SUB_CLIP_PIXELS`.
fn with_straddling_rect_clip(
    pixmap: &mut Pixmap,
    clip_rect: [f32; 4],
    obj_bbox: [f32; 4],
    draw_fn: impl FnOnce(&mut Pixmap, Transform, Option<&Mask>),
) -> bool {
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let ix0 = (obj_bbox[0].floor() as i32 - 1)
        .max(clip_rect[0].floor() as i32)
        .clamp(0, pw);
    let iy0 = (obj_bbox[1].floor() as i32 - 1)
        .max(clip_rect[1].floor() as i32)
        .clamp(0, ph);
    let ix1 = (obj_bbox[2].ceil() as i32 + 1)
        .min(clip_rect[2].ceil() as i32)
        .clamp(0, pw);
    let iy1 = (obj_bbox[3].ceil() as i32 + 1)
        .min(clip_rect[3].ceil() as i32)
        .clamp(0, ph);
    if ix1 <= ix0 || iy1 <= iy0 {
        return true;
    }
    let bw = (ix1 - ix0) as u32;
    let bh = (iy1 - iy0) as u32;
    if u64::from(bw).saturating_mul(u64::from(bh)) > MAX_SUB_CLIP_PIXELS {
        return false;
    }
    let Some(mut sub) = Pixmap::new(bw, bh) else {
        return false;
    };

    let pw_usize = pixmap.width() as usize;
    let bw_usize = bw as usize;
    let bh_usize = bh as usize;
    let x0_usize = ix0 as usize;
    let y0_usize = iy0 as usize;

    // Copy background pixels from `pixmap` into `sub` so any blend mode composites accurately.
    {
        let src_bytes = pixmap.data();
        let dst_bytes = sub.data_mut();
        let row_len = bw_usize * 4;
        for row in 0..bh_usize {
            let src_off = ((y0_usize + row) * pw_usize + x0_usize) * 4;
            let dst_off = row * row_len;
            dst_bytes[dst_off..dst_off + row_len]
                .copy_from_slice(&src_bytes[src_off..src_off + row_len]);
        }
    }

    let shift = Transform::from_translate(-(ix0 as f32), -(iy0 as f32));
    let is_int_aligned = clip_rect.iter().all(|v| (v - v.round()).abs() < 1e-3);
    let sub_mask = if !is_int_aligned {
        let mut m = Mask::new(bw, bh);
        if let (Some(mask), Some(rpath)) = (m.as_mut(), rect_to_path(clip_rect)) {
            mask.fill_path(&rpath, FillRule::Winding, true, shift);
        }
        m
    } else {
        None
    };

    draw_fn(&mut sub, shift, sub_mask.as_ref());

    // Copy rendered pixels back from `sub` into `pixmap`.
    {
        let src_bytes = sub.data();
        let dst_bytes = pixmap.data_mut();
        let row_len = bw_usize * 4;
        for row in 0..bh_usize {
            let dst_off = ((y0_usize + row) * pw_usize + x0_usize) * 4;
            let src_off = row * row_len;
            dst_bytes[dst_off..dst_off + row_len]
                .copy_from_slice(&src_bytes[src_off..src_off + row_len]);
        }
    }
    true
}

fn rect_to_path(r: [f32; 4]) -> Option<Path> {
    let mut pb = PathBuilder::new();
    pb.move_to(r[0], r[1]);
    pb.line_to(r[2], r[1]);
    pb.line_to(r[2], r[3]);
    pb.line_to(r[0], r[3]);
    pb.close();
    pb.finish()
}

fn intersect_f32_rects(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = a[2].min(b[2]);
    let y1 = a[3].min(b[3]);
    if x0 >= x1 || y0 >= y1 {
        [0.0, 0.0, 0.0, 0.0]
    } else {
        [x0, y0, x1, y1]
    }
}

/// Applies a pending clip path to `state`, using the zero-allocation `clip_rect` fast path
/// for axis-aligned rectangles and lazily materializing `clip_mask` only for non-rectangular clips.
fn apply_clip_state(
    state: &mut GraphicsState,
    path: Option<&Path>,
    single_rect: Option<[f32; 4]>,
    rule: FillRule,
    ctm: Transform,
    pix_w: u32,
    pix_h: u32,
) {
    if !ctm.is_finite() {
        return;
    }
    let canvas = [0.0f32, 0.0, pix_w as f32, pix_h as f32];
    let axis_aligned = (ctm.kx.abs() < 1e-5 && ctm.ky.abs() < 1e-5)
        || (ctm.sx.abs() < 1e-5 && ctm.sy.abs() < 1e-5);

    if let Some(r) = single_rect
        && axis_aligned
    {
        let tb = transform_rect_bounds(r, ctm);
        if !tb.iter().all(|v| v.is_finite()) {
            return;
        }
        let clamped = intersect_f32_rects(tb, canvas);
        if clamped[0] <= 0.0
            && clamped[1] <= 0.0
            && clamped[2] >= pix_w as f32
            && clamped[3] >= pix_h as f32
        {
            return;
        }
        state.clip_rect = Some(match state.clip_rect {
            Some(cur) => intersect_f32_rects(cur, clamped),
            None => clamped,
        });
        state.clip_rect_pending = true;
        return;
    }

    match path {
        Some(p) => {
            let pb = p.bounds();
            let tb = transform_rect_bounds([pb.left(), pb.top(), pb.right(), pb.bottom()], ctm);
            let clamped = intersect_f32_rects(tb, canvas);
            let next_rect = match state.clip_rect {
                Some(cur) => intersect_f32_rects(cur, clamped),
                None => clamped,
            };
            if next_rect[0] >= next_rect[2] || next_rect[1] >= next_rect[3] {
                state.clip_rect = Some([0.0, 0.0, 0.0, 0.0]);
                state.clip_rect_pending = true;
                state.clip_mask = None;
                state.effective_mask = None;
                return;
            }
            if state.clip_rect_pending {
                state.materialize_clip_rect(pix_w, pix_h);
            }
            state.clip_rect = Some(next_rect);
            match &mut state.clip_mask {
                None => {
                    if let Some(mut mask) = Mask::new(pix_w, pix_h) {
                        mask.fill_path(p, rule, true, ctm);
                        state.clip_mask = Some(Arc::new(mask));
                    }
                }
                Some(arc_mask) => {
                    Arc::make_mut(arc_mask).intersect_path(p, rule, true, ctm);
                }
            }
            state.effective_mask = None;
        }
        None => {
            // Empty clip path masks out everything without allocating a Mask.
            state.clip_rect = Some([0.0, 0.0, 0.0, 0.0]);
            state.clip_rect_pending = true;
            state.clip_mask = None;
            state.effective_mask = None;
        }
    }
}

/// Multiplies `dst` alpha bytes in place by `src` alpha bytes.
fn multiply_mask_in_place(dst: &mut Mask, src: &Mask) {
    for (a, &b) in dst.data_mut().iter_mut().zip(src.data().iter()) {
        *a = ((u16::from(*a) * u16::from(b) + 127) / 255) as u8;
    }
}

/// Intersects `other` (e.g. a text clipping mask accumulated over `BT..ET`) into `clip_mask`.
fn intersect_masks(clip_mask: &mut Option<Arc<Mask>>, other: Mask) {
    match clip_mask {
        None => *clip_mask = Some(Arc::new(other)),
        Some(arc_mask) => {
            let existing = Arc::make_mut(arc_mask);
            multiply_mask_in_place(existing, &other);
        }
    }
}

fn find_resource<'r>(
    doc: &'r Document,
    resources: &[&'r Dictionary],
    kind: &[u8],
    name: &[u8],
) -> Option<(Option<ObjectId>, &'r Object)> {
    for dict in resources {
        let Ok(cat_obj) = dict.get(kind) else {
            continue;
        };
        let Ok((_, Object::Dictionary(entries))) = doc.dereference(cat_obj) else {
            continue;
        };
        if let Ok(entry) = entries.get(name) {
            if let Ok(found) = doc.dereference(entry) {
                return Some(found);
            }
        }
    }
    None
}

fn read_matrix(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<Transform> {
    let (_, Object::Array(arr)) = dict.get(key).ok().and_then(|o| doc.dereference(o).ok())? else {
        return None;
    };
    if arr.len() != 6 {
        return None;
    }
    let mut v = [0.0f32; 6];
    for (slot, item) in v.iter_mut().zip(arr.iter()) {
        let f = doc
            .dereference(item)
            .ok()
            .and_then(|(_, o)| o.as_float().ok())?;
        if !f.is_finite() {
            return None;
        }
        *slot = f;
    }
    Some(Transform::from_row(v[0], v[1], v[2], v[3], v[4], v[5]))
}

fn read_rect(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<[f32; 4]> {
    let (_, Object::Array(arr)) = dict.get(key).ok().and_then(|o| doc.dereference(o).ok())? else {
        return None;
    };
    if arr.len() != 4 {
        return None;
    }
    let mut v = [0.0f32; 4];
    for (slot, item) in v.iter_mut().zip(arr.iter()) {
        let f = doc
            .dereference(item)
            .ok()
            .and_then(|(_, o)| o.as_float().ok())?;
        if !f.is_finite() {
            return None;
        }
        *slot = f;
    }
    Some([v[0].min(v[2]), v[1].min(v[3]), v[0].max(v[2]), v[1].max(v[3])])
}

fn parse_blend_mode(doc: &Document, obj: &Object) -> Option<BlendMode> {
    match obj {
        Object::Name(name) => blend_mode_from_name(name),
        Object::Array(items) => {
            for item in items {
                if let Ok((_, Object::Name(name))) = doc.dereference(item) {
                    if let Some(bm) = blend_mode_from_name(name) {
                        return Some(bm);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn blend_mode_from_name(name: &[u8]) -> Option<BlendMode> {
    match name {
        b"Normal" | b"Compatible" => Some(BlendMode::SourceOver),
        b"Multiply" => Some(BlendMode::Multiply),
        b"Screen" => Some(BlendMode::Screen),
        b"Overlay" => Some(BlendMode::Overlay),
        b"Darken" => Some(BlendMode::Darken),
        b"Lighten" => Some(BlendMode::Lighten),
        b"ColorDodge" => Some(BlendMode::ColorDodge),
        b"ColorBurn" => Some(BlendMode::ColorBurn),
        b"HardLight" => Some(BlendMode::HardLight),
        b"SoftLight" => Some(BlendMode::SoftLight),
        b"Difference" => Some(BlendMode::Difference),
        b"Exclusion" => Some(BlendMode::Exclusion),
        b"Hue" => Some(BlendMode::Hue),
        b"Saturation" => Some(BlendMode::Saturation),
        b"Color" => Some(BlendMode::Color),
        b"Luminosity" => Some(BlendMode::Luminosity),
        _ => None,
    }
}

fn load_oc_state(doc: &Document) -> (bool, HashSet<u32>, HashSet<u32>) {
    let mut off = HashSet::new();
    let mut on = HashSet::new();
    let Ok(root_ref) = doc.trailer.get(b"Root") else {
        return (false, off, on);
    };
    let Ok((_, Object::Dictionary(catalog))) = doc.dereference(root_ref) else {
        return (false, off, on);
    };
    let Ok((_, Object::Dictionary(oc_props))) =
        catalog.get(b"OCProperties").and_then(|o| doc.dereference(o))
    else {
        return (false, off, on);
    };
    let Ok((_, Object::Dictionary(d_dict))) = oc_props.get(b"D").and_then(|o| doc.dereference(o))
    else {
        return (false, off, on);
    };
    let base_off = d_dict
        .get(b"BaseState")
        .ok()
        .and_then(|o| doc.dereference(o).ok())
        .is_some_and(|(_, o)| matches!(o, Object::Name(n) if n == b"OFF"));
    if let Some((_, Object::Array(arr))) =
        d_dict.get(b"OFF").ok().and_then(|o| doc.dereference(o).ok())
    {
        for item in arr {
            if let Ok(r) = item.as_reference() {
                off.insert(r.0);
            }
        }
    }
    if let Some((_, Object::Array(arr))) =
        d_dict.get(b"ON").ok().and_then(|o| doc.dereference(o).ok())
    {
        for item in arr {
            if let Ok(r) = item.as_reference() {
                on.insert(r.0);
            }
        }
    }
    (base_off, off, on)
}

// ============================================================================
// Inline Image (`BI` ... `ID` ... `EI`) Parsing
// ============================================================================

/// Parses a `BI ... ID <bytes> EI` slice emitted by `crate::content::parse` into an expanded
/// image `Dictionary` (ISO 32000-1 Tables 93 & 94) and the raw image payload bytes.
fn parse_inline_image(slice: &[u8]) -> Option<(Dictionary, &[u8])> {
    let mut p = Parser::new(slice, 0);
    if p.read_word() != b"BI" {
        return None;
    }

    let mut dict = Dictionary::new();
    let data_start: usize;

    loop {
        p.skip_ws();
        if p.is_eof() {
            return None;
        }
        if p.peek_byte() == Some(b'/') {
            let Object::Name(raw_key) = p.parse_object().ok()? else {
                return None;
            };
            let val = p.parse_object().ok()?;
            let key = expand_inline_key(&raw_key);
            let val = expand_inline_value(&key, val);
            dict.set(key, val);
        } else {
            let kw = p.read_word();
            if kw == b"ID" {
                // ISO 32000-1 §8.9.7: single whitespace byte separates `ID` from image bytes.
                let pos = p.pos();
                data_start = if pos < slice.len() && is_whitespace(slice[pos]) {
                    pos + 1
                } else {
                    pos
                };
                break;
            }
            if kw.is_empty() {
                return None;
            }
        }
    }

    let mut data_end = slice.len();
    if data_end >= data_start + 2 && &slice[data_end - 2..data_end] == b"EI" {
        data_end -= 2;
        // Strip the single whitespace delimiter preceding `EI` (CR+LF or single whitespace byte).
        if data_end > data_start && is_whitespace(slice[data_end - 1]) {
            if slice[data_end - 1] == b'\n'
                && data_end >= data_start + 2
                && slice[data_end - 2] == b'\r'
            {
                data_end -= 2;
            } else {
                data_end -= 1;
            }
        }
    }

    if data_end < data_start {
        return None;
    }
    Some((dict, &slice[data_start..data_end]))
}

fn expand_inline_key(key: &[u8]) -> Vec<u8> {
    match key {
        b"BPC" => b"BitsPerComponent".to_vec(),
        b"CS" => b"ColorSpace".to_vec(),
        b"D" => b"Decode".to_vec(),
        b"DP" => b"DecodeParms".to_vec(),
        b"F" => b"Filter".to_vec(),
        b"H" => b"Height".to_vec(),
        b"IM" => b"ImageMask".to_vec(),
        b"I" => b"Interpolate".to_vec(),
        b"W" => b"Width".to_vec(),
        other => other.to_vec(),
    }
}

fn expand_inline_name(key: &[u8], name: &[u8]) -> Vec<u8> {
    if key == b"ColorSpace" {
        return match name {
            b"G" => b"DeviceGray".to_vec(),
            b"RGB" => b"DeviceRGB".to_vec(),
            b"CMYK" => b"DeviceCMYK".to_vec(),
            b"I" => b"Indexed".to_vec(),
            other => other.to_vec(),
        };
    }
    if key == b"Filter" {
        return match name {
            b"AHx" => b"ASCIIHexDecode".to_vec(),
            b"A85" => b"ASCII85Decode".to_vec(),
            b"LZW" => b"LZWDecode".to_vec(),
            b"Fl" => b"FlateDecode".to_vec(),
            b"RL" => b"RunLengthDecode".to_vec(),
            b"CCF" => b"CCITTFaxDecode".to_vec(),
            b"DCT" => b"DCTDecode".to_vec(),
            other => other.to_vec(),
        };
    }
    name.to_vec()
}

fn expand_inline_value(key: &[u8], val: Object) -> Object {
    match val {
        Object::Name(n) => Object::Name(expand_inline_name(key, &n)),
        Object::Array(items) if key == b"Filter" || key == b"ColorSpace" => Object::Array(
            items
                .into_iter()
                .map(|item| match item {
                    Object::Name(n) => Object::Name(expand_inline_name(key, &n)),
                    other => other,
                })
                .collect(),
        ),
        other => other,
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a minimal single-page in-memory PDF document with custom media/crop boxes,
    /// rotation, optional resources, optional annotations, and content stream bytes.
    fn make_test_doc(
        media_box: [f32; 4],
        crop_box: Option<[f32; 4]>,
        rotate: i64,
        content: &[u8],
        resources: Option<Dictionary>,
    ) -> Document {
        let mut doc = Document::new();
        let content_id = doc.add_object(Stream::new(Dictionary::new(), content.to_vec()));

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference((1, 0)));
        page.set(
            "MediaBox",
            Object::Array(media_box.into_iter().map(Object::from).collect()),
        );
        if let Some(cb) = crop_box {
            page.set(
                "CropBox",
                Object::Array(cb.into_iter().map(Object::from).collect()),
            );
        }
        if rotate != 0 {
            page.set("Rotate", Object::Integer(rotate));
        }
        page.set("Contents", Object::Reference(content_id));
        if let Some(res) = resources {
            page.set("Resources", Object::Dictionary(res));
        }

        let page_id = doc.add_object(page);
        let pages_dict = doc.get_dictionary_mut((1, 0)).unwrap();
        pages_dict.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
        pages_dict.set("Count", 1i64);
        doc
    }

    fn pixel_rgba(pix: &Pixmap, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y * pix.width() + x) * 4) as usize;
        let d = pix.data();
        [d[idx], d[idx + 1], d[idx + 2], d[idx + 3]]
    }

    #[test]
    fn blank_page_dimensions_at_72_144_150_dpi() {
        let doc = make_test_doc([0.0, 0.0, 612.0, 792.0], None, 0, b"", None);

        for (dpi, exp_w, exp_h) in [(72.0, 612, 792), (144.0, 1224, 1584), (150.0, 1275, 1650)] {
            let (pix, ox, oy) = render_page_to_pixmap(&doc, 0, dpi, None).unwrap();
            assert_eq!((pix.width(), pix.height(), ox, oy), (exp_w, exp_h, 0, 0));
            assert_eq!(pixel_rgba(&pix, 0, 0), [255, 255, 255, 255]);
            assert_eq!(
                pixel_rgba(&pix, exp_w - 1, exp_h - 1),
                [255, 255, 255, 255]
            );
        }
    }

    #[test]
    fn rotated_pages_90_180_270_place_marker_in_expected_corner() {
        // Draw a red 20x20 square at PDF bottom-left (0, 0) .. (20, 20) on a 100x200 page.
        let content = b"1 0 0 rg 0 0 20 20 re f";

        // Rotate 0: disp 100x200; PDF bottom-left (0..20, 0..20) -> display bottom-left (0..20, 180..200).
        let doc0 = make_test_doc([0.0, 0.0, 100.0, 200.0], None, 0, content, None);
        let (pix0, _, _) = render_page_to_pixmap(&doc0, 0, 72.0, None).unwrap();
        assert_eq!((pix0.width(), pix0.height()), (100, 200));
        assert_eq!(pixel_rgba(&pix0, 10, 190), [255, 0, 0, 255]);
        assert_eq!(pixel_rgba(&pix0, 10, 10), [255, 255, 255, 255]);

        // Rotate 90 CW: disp 200x100; PDF bottom-left becomes display top-left (0..20, 0..20).
        let doc90 = make_test_doc([0.0, 0.0, 100.0, 200.0], None, 90, content, None);
        let (pix90, _, _) = render_page_to_pixmap(&doc90, 0, 72.0, None).unwrap();
        assert_eq!((pix90.width(), pix90.height()), (200, 100));
        assert_eq!(pixel_rgba(&pix90, 10, 10), [255, 0, 0, 255]);
        assert_eq!(pixel_rgba(&pix90, 190, 90), [255, 255, 255, 255]);

        // Rotate 180: disp 100x200; PDF bottom-left becomes display top-right (80..100, 0..20).
        let doc180 = make_test_doc([0.0, 0.0, 100.0, 200.0], None, 180, content, None);
        let (pix180, _, _) = render_page_to_pixmap(&doc180, 0, 72.0, None).unwrap();
        assert_eq!((pix180.width(), pix180.height()), (100, 200));
        assert_eq!(pixel_rgba(&pix180, 90, 10), [255, 0, 0, 255]);
        assert_eq!(pixel_rgba(&pix180, 10, 190), [255, 255, 255, 255]);

        // Rotate 270 CW: disp 200x100; PDF bottom-left becomes display bottom-right (180..200, 80..100).
        let doc270 = make_test_doc([0.0, 0.0, 100.0, 200.0], None, 270, content, None);
        let (pix270, _, _) = render_page_to_pixmap(&doc270, 0, 72.0, None).unwrap();
        assert_eq!((pix270.width(), pix270.height()), (200, 100));
        assert_eq!(pixel_rgba(&pix270, 190, 90), [255, 0, 0, 255]);
        assert_eq!(pixel_rgba(&pix270, 10, 10), [255, 255, 255, 255]);
    }

    #[test]
    fn clipped_subregion_origin_and_pixels_match_full_render() {
        // Blue rectangle at PDF (30..70, 40..80) on 100x100 page -> display (30..70, 20..60).
        let content = b"0 0 1 rg 30 40 40 40 re f";
        let doc = make_test_doc([0.0, 0.0, 100.0, 100.0], None, 0, content, None);

        let (full, _, _) = render_page_to_pixmap(&doc, 0, 144.0, None).unwrap();
        let (sub, ox, oy) =
            render_page_to_pixmap(&doc, 0, 144.0, Some([25.0, 15.0, 75.0, 65.0])).unwrap();

        assert_eq!((ox, oy), (50, 30));
        assert_eq!((sub.width(), sub.height()), (100, 100));

        // Center of the clipped region must be pure blue and match the full render pixel-for-pixel.
        assert_eq!(pixel_rgba(&sub, 50, 50), [0, 0, 255, 255]);
        for y in 0..sub.height() {
            for x in 0..sub.width() {
                assert_eq!(
                    pixel_rgba(&sub, x, y),
                    pixel_rgba(&full, x + ox as u32, y + oy as u32)
                );
            }
        }
    }

    #[test]
    fn filled_and_stroked_rects_with_extgstate_alpha() {
        let mut gs_dict = Dictionary::new();
        gs_dict.set("ca", 0.5f32);
        gs_dict.set("CA", 1.0f32);

        let mut ext_gs = Dictionary::new();
        ext_gs.set("GS1", Object::Dictionary(gs_dict));

        let mut resources = Dictionary::new();
        resources.set("ExtGState", Object::Dictionary(ext_gs));

        // Fill a red rect at 50% alpha over white -> ~(255, 128, 128); stroke with opaque black 4pt border.
        let content = b"/GS1 gs 1 0 0 rg 0 0 0 RG 4 w 20 20 60 60 re B";
        let doc = make_test_doc([0.0, 0.0, 100.0, 100.0], None, 0, content, Some(resources));

        let (pix, _, _) = render_page_to_pixmap(&doc, 0, 72.0, None).unwrap();
        // Interior pixel at (50, 50): 50% red over white => R=255, G≈128, B≈128.
        let interior = pixel_rgba(&pix, 50, 50);
        assert_eq!(interior[0], 255);
        assert!((interior[1] as i32 - 128).abs() <= 2, "got {:?}", interior);
        assert!((interior[2] as i32 - 128).abs() <= 2, "got {:?}", interior);
        assert_eq!(interior[3], 255);

        // Border pixel at top edge of rect (display y = 100 - 80 = 20, x = 50): opaque black stroke.
        assert_eq!(pixel_rgba(&pix, 50, 20), [0, 0, 0, 255]);
        // Outside pixel stays white.
        assert_eq!(pixel_rgba(&pix, 5, 5), [255, 255, 255, 255]);
    }

    #[test]
    fn clipping_path_w_n_and_q_restore() {
        // Clip to [20..50, 20..50], fill entire page green, then Q and fill [70..90, 70..90] blue.
        let content = b"q 20 20 30 30 re W n 0 1 0 rg 0 0 100 100 re f Q 0 0 1 rg 70 70 20 20 re f";
        let doc = make_test_doc([0.0, 0.0, 100.0, 100.0], None, 0, content, None);

        let (pix, _, _) = render_page_to_pixmap(&doc, 0, 72.0, None).unwrap();
        // Inside clip: PDF (35, 35) -> display (35, 65) is green.
        assert_eq!(pixel_rgba(&pix, 35, 65), [0, 255, 0, 255]);
        // Outside clip: PDF (10, 10) -> display (10, 90) remains white.
        assert_eq!(pixel_rgba(&pix, 10, 90), [255, 255, 255, 255]);
        // After Q restored unclipped state: PDF (80, 80) -> display (80, 20) is blue.
        assert_eq!(pixel_rgba(&pix, 80, 20), [0, 0, 255, 255]);
    }

    #[test]
    fn crop_box_offset_and_negative_rect_and_odd_dash() {
        // CropBox [50, 50, 150, 150] on 200x200 MediaBox; draw negative-size rect and dashed line.
        let content = b"0 1 0 rg 110 110 -20 -20 re f 0 0 0 RG 2 w [4] 0 d 60 60 m 140 60 l S";
        let doc = make_test_doc(
            [0.0, 0.0, 200.0, 200.0],
            Some([50.0, 50.0, 150.0, 150.0]),
            0,
            content,
            None,
        );
        let (pix, ox, oy) = render_page_to_pixmap(&doc, 0, 72.0, None).unwrap();
        assert_eq!((pix.width(), pix.height(), ox, oy), (100, 100, 0, 0));
        // PDF (100, 100) maps to display (100 - 50, 150 - 100) = (50, 50).
        assert_eq!(pixel_rgba(&pix, 50, 50), [0, 255, 0, 255]);
        // Dashed stroke at display y = 150 - 60 = 90 should have alternating black and white pixels.
        let mut dark = 0;
        let mut light = 0;
        for x in 12..88 {
            if pixel_rgba(&pix, x, 90)[0] < 64 {
                dark += 1;
            } else if pixel_rgba(&pix, x, 90)[0] > 200 {
                light += 1;
            }
        }
        assert!(dark > 10 && light > 10, "expected dashed stroke, dark={dark}, light={light}");
    }

    #[test]
    fn oom_guard_and_invalid_inputs_rejected() {
        let doc = make_test_doc([0.0, 0.0, 612.0, 792.0], None, 0, b"", None);

        // Huge DPI exceeding MAX_RENDER_PIXELS (64M px).
        assert!(render_page_to_pixmap(&doc, 0, 72_000.0, None).is_err());
        // Invalid DPI values.
        assert!(render_page_to_pixmap(&doc, 0, 0.0, None).is_err());
        assert!(render_page_to_pixmap(&doc, 0, -72.0, None).is_err());
        assert!(render_page_to_pixmap(&doc, 0, f32::NAN, None).is_err());
        assert!(render_page_to_pixmap(&doc, 0, f32::INFINITY, None).is_err());
        // Out-of-range page index.
        assert!(render_page_to_pixmap(&doc, 1, 72.0, None).is_err());
        // Non-finite clip.
        assert!(render_page_to_pixmap(&doc, 0, 72.0, Some([0.0, 0.0, f32::NAN, 10.0])).is_err());
    }

    #[test]
    fn recursive_form_xobject_and_deep_q_stack_do_not_crash() {
        let mut doc = Document::new();
        let form_id = doc.reserve_object_id();

        let mut xobjs = Dictionary::new();
        xobjs.set("Self", Object::Reference(form_id));
        let mut res = Dictionary::new();
        res.set("XObject", Object::Dictionary(xobjs));

        let mut form_dict = Dictionary::new();
        form_dict.set("Type", Object::Name(b"XObject".to_vec()));
        form_dict.set("Subtype", Object::Name(b"Form".to_vec()));
        form_dict.set(
            "BBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(100.0),
                Object::Real(100.0),
            ]),
        );
        form_dict.set("Resources", Object::Dictionary(res.clone()));
        doc.set_object(
            form_id,
            Stream::new(form_dict, b"/Self Do 1 0 0 rg 10 10 20 20 re f".to_vec()),
        );

        let mut content = Vec::new();
        for _ in 0..300 {
            content.extend_from_slice(b"q ");
        }
        content.extend_from_slice(b"/Self Do ");
        for _ in 0..300 {
            content.extend_from_slice(b"Q ");
        }
        let content_id = doc.add_object(Stream::new(Dictionary::new(), content));

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference((1, 0)));
        page.set(
            "MediaBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(100.0),
                Object::Real(100.0),
            ]),
        );
        page.set("Contents", Object::Reference(content_id));
        page.set("Resources", Object::Dictionary(res));
        let page_id = doc.add_object(page);
        let pages_dict = doc.get_dictionary_mut((1, 0)).unwrap();
        pages_dict.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
        pages_dict.set("Count", 1i64);

        let (pix, _, _) = render_page_to_pixmap(&doc, 0, 72.0, None).unwrap();
        // Self-recursion stops cleanly and the non-recursive paint inside Form still executes.
        assert_eq!(pixel_rgba(&pix, 20, 80), [255, 0, 0, 255]);
    }

    #[test]
    fn parse_inline_image_expands_abbreviations_and_extracts_payload() {
        let raw = b"BI /W 2 /H 2 /BPC 8 /CS /RGB /F /Fl ID \x01\x02\x03\x04\nEI";
        let (dict, data) = parse_inline_image(raw).expect("valid inline image");
        assert_eq!(dict.get_int(b"Width"), Some(2));
        assert_eq!(dict.get_int(b"Height"), Some(2));
        assert_eq!(dict.get_int(b"BitsPerComponent"), Some(8));
        assert_eq!(
            dict.get(b"ColorSpace").and_then(Object::as_name).ok(),
            Some(&b"DeviceRGB"[..])
        );
        assert_eq!(
            dict.get(b"Filter").and_then(Object::as_name).ok(),
            Some(&b"FlateDecode"[..])
        );
        assert_eq!(data, b"\x01\x02\x03\x04");
    }

    #[test]
    fn transparency_group_form_composites_alpha_once() {
        let mut doc = Document::new();
        let mut group = Dictionary::new();
        group.set("S", Object::Name(b"Transparency".to_vec()));
        group.set("I", Object::Boolean(true));

        let mut form_dict = Dictionary::new();
        form_dict.set("Type", Object::Name(b"XObject".to_vec()));
        form_dict.set("Subtype", Object::Name(b"Form".to_vec()));
        form_dict.set(
            "BBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(100.0),
                Object::Real(100.0),
            ]),
        );
        form_dict.set("Group", Object::Dictionary(group));
        // Two overlapping opaque red rects inside the group: composited together at group ca=0.5,
        // the overlap region should still be 50% red (not 75% red!).
        let form_id = doc.add_object(Stream::new(
            form_dict,
            b"1 0 0 rg 10 10 60 60 re f 1 0 0 rg 30 30 60 60 re f".to_vec(),
        ));

        let mut xobjs = Dictionary::new();
        xobjs.set("G1", Object::Reference(form_id));
        let mut gs = Dictionary::new();
        gs.set("ca", 0.5f32);
        let mut ext_gs = Dictionary::new();
        ext_gs.set("Half", Object::Dictionary(gs));
        let mut res = Dictionary::new();
        res.set("XObject", Object::Dictionary(xobjs));
        res.set("ExtGState", Object::Dictionary(ext_gs));

        let content_id = doc.add_object(Stream::new(
            Dictionary::new(),
            b"/Half gs /G1 Do".to_vec(),
        ));
        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference((1, 0)));
        page.set(
            "MediaBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(100.0),
                Object::Real(100.0),
            ]),
        );
        page.set("Contents", Object::Reference(content_id));
        page.set("Resources", Object::Dictionary(res));
        let page_id = doc.add_object(page);
        let pages_dict = doc.get_dictionary_mut((1, 0)).unwrap();
        pages_dict.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
        pages_dict.set("Count", 1i64);

        let (pix, _, _) = render_page_to_pixmap(&doc, 0, 72.0, None).unwrap();
        // Overlap at (50, 50) must be 50% red over white (~255, 128, 128), NOT 75% (~255, 64, 64).
        let overlap = pixel_rgba(&pix, 50, 50);
        assert_eq!(overlap[0], 255);
        assert!((overlap[1] as i32 - 128).abs() <= 2, "got {:?}", overlap);
        assert!((overlap[2] as i32 - 128).abs() <= 2, "got {:?}", overlap);
    }

    #[test]
    fn visible_annotation_rendered_and_hidden_skipped() {
        let mut doc = Document::new();
        let mut ap_dict = Dictionary::new();
        ap_dict.set("Type", Object::Name(b"XObject".to_vec()));
        ap_dict.set("Subtype", Object::Name(b"Form".to_vec()));
        ap_dict.set(
            "BBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(20.0),
                Object::Real(20.0),
            ]),
        );
        let ap_vis_id = doc.add_object(Stream::new(
            ap_dict.clone(),
            b"0 1 0 rg 0 0 20 20 re f".to_vec(),
        ));
        let ap_hid_id = doc.add_object(Stream::new(
            ap_dict,
            b"1 0 0 rg 0 0 20 20 re f".to_vec(),
        ));

        let mut ap_vis = Dictionary::new();
        ap_vis.set("N", Object::Reference(ap_vis_id));
        let mut annot_vis = Dictionary::new();
        annot_vis.set("Type", Object::Name(b"Annot".to_vec()));
        annot_vis.set(
            "Rect",
            Object::Array(vec![
                Object::Real(10.0),
                Object::Real(10.0),
                Object::Real(30.0),
                Object::Real(30.0),
            ]),
        );
        annot_vis.set("AP", Object::Dictionary(ap_vis));

        let mut ap_hid = Dictionary::new();
        ap_hid.set("N", Object::Reference(ap_hid_id));
        let mut annot_hid = Dictionary::new();
        annot_hid.set("Type", Object::Name(b"Annot".to_vec()));
        annot_hid.set("F", 2i64); // Hidden flag
        annot_hid.set(
            "Rect",
            Object::Array(vec![
                Object::Real(60.0),
                Object::Real(60.0),
                Object::Real(80.0),
                Object::Real(80.0),
            ]),
        );
        annot_hid.set("AP", Object::Dictionary(ap_hid));

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference((1, 0)));
        page.set(
            "MediaBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(100.0),
                Object::Real(100.0),
            ]),
        );
        page.set(
            "Annots",
            Object::Array(vec![
                Object::Dictionary(annot_vis),
                Object::Dictionary(annot_hid),
            ]),
        );
        let page_id = doc.add_object(page);
        let pages_dict = doc.get_dictionary_mut((1, 0)).unwrap();
        pages_dict.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
        pages_dict.set("Count", 1i64);

        let (pix, _, _) = render_page_to_pixmap(&doc, 0, 72.0, None).unwrap();
        // Visible annot at PDF (20, 20) -> display (20, 80) is green.
        assert_eq!(pixel_rgba(&pix, 20, 80), [0, 255, 0, 255]);
        // Hidden annot at PDF (70, 70) -> display (70, 30) stays white.
        assert_eq!(pixel_rgba(&pix, 70, 30), [255, 255, 255, 255]);
    }

    #[test]
    fn bad_jpeg_unknown_filter_and_oversized_images_skip_without_failing_page() {
        let mut doc = Document::new();

        // 1. Corrupt DCTDecode JPEG XObject.
        let mut bad_jpg_dict = Dictionary::new();
        bad_jpg_dict.set("Type", Object::Name(b"XObject".to_vec()));
        bad_jpg_dict.set("Subtype", Object::Name(b"Image".to_vec()));
        bad_jpg_dict.set("Width", 4i64);
        bad_jpg_dict.set("Height", 4i64);
        bad_jpg_dict.set("BitsPerComponent", 8i64);
        bad_jpg_dict.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        bad_jpg_dict.set("Filter", Object::Name(b"DCTDecode".to_vec()));
        let bad_jpg_id = doc.add_object(Stream::new(bad_jpg_dict, vec![0xDE, 0xAD, 0xBE, 0xEF]));

        // 2. Unknown image filter XObject.
        let mut unk_dict = Dictionary::new();
        unk_dict.set("Type", Object::Name(b"XObject".to_vec()));
        unk_dict.set("Subtype", Object::Name(b"Image".to_vec()));
        unk_dict.set("Width", 2i64);
        unk_dict.set("Height", 2i64);
        unk_dict.set("BitsPerComponent", 8i64);
        unk_dict.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        unk_dict.set("Filter", Object::Name(b"FutureCodecDecode".to_vec()));
        let unk_id = doc.add_object(Stream::new(unk_dict, vec![1, 2, 3]));

        // 3. Oversized 8-bit RGB bomb XObject.
        let mut bomb_dict = Dictionary::new();
        bomb_dict.set("Type", Object::Name(b"XObject".to_vec()));
        bomb_dict.set("Subtype", Object::Name(b"Image".to_vec()));
        bomb_dict.set("Width", 20_000i64);
        bomb_dict.set("Height", 20_000i64);
        bomb_dict.set("BitsPerComponent", 8i64);
        bomb_dict.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        let bomb_id = doc.add_object(Stream::new(bomb_dict, vec![]));

        let mut xobjs = Dictionary::new();
        xobjs.set("BadJpg", Object::Reference(bad_jpg_id));
        xobjs.set("UnkFlt", Object::Reference(unk_id));
        xobjs.set("BombImg", Object::Reference(bomb_id));
        let mut res = Dictionary::new();
        res.set("XObject", Object::Dictionary(xobjs));

        // Draw all three bad XObjects, plus a corrupt inline JPEG image, then draw a green square.
        let content = b"q 20 0 0 20 0 0 cm /BadJpg Do Q \
                        q 20 0 0 20 20 0 cm /UnkFlt Do Q \
                        q 20 0 0 20 40 0 cm /BombImg Do Q \
                        q 20 0 0 20 60 0 cm BI /W 4 /H 4 /BPC 8 /CS /RGB /F /DCT ID \xDE\xAD\xBE\xEF EI Q \
                        0 1 0 rg 40 40 20 20 re f";
        let content_id = doc.add_object(Stream::new(Dictionary::new(), content.to_vec()));

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference((1, 0)));
        page.set(
            "MediaBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(100.0),
                Object::Real(100.0),
            ]),
        );
        page.set("Contents", Object::Reference(content_id));
        page.set("Resources", Object::Dictionary(res));
        let page_id = doc.add_object(page);
        let pages_dict = doc.get_dictionary_mut((1, 0)).unwrap();
        pages_dict.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
        pages_dict.set("Count", 1i64);

        let (pix, _, _) = render_page_to_pixmap(&doc, 0, 72.0, None)
            .expect("corrupt/oversized images must not fail page rendering");
        // Green square drawn AFTER all failing images must still render!
        assert_eq!(pixel_rgba(&pix, 50, 50), [0, 255, 0, 255]);
    }

    #[test]
    fn operator_budget_returns_partial_render_and_counts_tj_glyphs() {
        let doc = make_test_doc([0.0, 0.0, 100.0, 100.0], None, 0, b"", None);
        let mut pixmap = Pixmap::new(100, 100).unwrap();
        pixmap.fill(Color::WHITE);
        let base_ctm = Transform::from_row(1.0, 0.0, 0.0, -1.0, 0.0, 100.0);

        // 1. Direct operator budget exhaustion stops gracefully and preserves earlier drawing.
        let mut renderer = PageRenderer::new(&doc);
        renderer.max_ops = 10;
        let state = renderer.default_state(base_ctm);
        // First 3 ops paint a red square; subsequent ops exceed max_ops=10 and must be skipped.
        let content = b"1 0 0 rg 10 10 20 20 re f \
                        0 0 1 rg 0 0 1 1 re f 0 0 1 rg 0 0 1 1 re f 0 0 1 rg 0 0 1 1 re f \
                        0 1 0 rg 60 60 20 20 re f";
        renderer
            .exec_stream(content, &[], state, base_ctm, 0, &mut pixmap)
            .expect("budget exhaustion must return Ok partial render");
        assert!(renderer.budget_exhausted);
        // Red square drawn before budget limit is preserved.
        assert_eq!(pixel_rgba(&pixmap, 20, 80), [255, 0, 0, 255]);
        // Green square after budget limit was not drawn.
        assert_eq!(pixel_rgba(&pixmap, 70, 30), [255, 255, 255, 255]);

        // 2. Single TJ with many glyphs counts each glyph against operator budget.
        let mut helv = Dictionary::new();
        helv.set("Type", Object::Name(b"Font".to_vec()));
        helv.set("Subtype", Object::Name(b"Type1".to_vec()));
        helv.set("BaseFont", Object::Name(b"Helvetica".to_vec()));
        let mut fonts = Dictionary::new();
        fonts.set("F1", Object::Dictionary(helv));
        let mut res = Dictionary::new();
        res.set("Font", Object::Dictionary(fonts));

        let mut pix2 = Pixmap::new(100, 100).unwrap();
        pix2.fill(Color::WHITE);
        let mut r2 = PageRenderer::new(&doc);
        r2.max_ops = 25;
        let s2 = r2.default_state(base_ctm);
        // A single TJ with 100 spaces must exhaust max_ops=25 before the trailing blue square.
        let mut tj_stream = b"BT /F1 12 Tf [( ".to_vec();
        tj_stream.extend(std::iter::repeat_n(b' ', 100));
        tj_stream.extend_from_slice(b")] TJ ET 0 0 1 rg 60 60 20 20 re f");
        r2.exec_stream(&tj_stream, &[&res], s2, base_ctm, 0, &mut pix2)
            .expect("TJ glyph budget exhaustion must return Ok");
        assert!(r2.budget_exhausted);
        assert_eq!(pixel_rgba(&pix2, 70, 30), [255, 255, 255, 255]);
    }

    /// Minimal embedded TrueType font (upem=1000) with GID 1 = filled 1000x1000 box at (0,0)..(1000,1000).
    fn build_unit_box_ttf() -> Vec<u8> {
        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        head[50..52].copy_from_slice(&1u16.to_be_bytes());

        let mut maxp = vec![0u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&2u16.to_be_bytes());

        let mut g1 = Vec::new();
        g1.extend_from_slice(&1i16.to_be_bytes());
        g1.extend_from_slice(&0i16.to_be_bytes());
        g1.extend_from_slice(&0i16.to_be_bytes());
        g1.extend_from_slice(&1000i16.to_be_bytes());
        g1.extend_from_slice(&1000i16.to_be_bytes());
        g1.extend_from_slice(&3u16.to_be_bytes());
        g1.extend_from_slice(&0u16.to_be_bytes());
        g1.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]);
        for dx in [0i16, 1000, 0, -1000] {
            g1.extend_from_slice(&dx.to_be_bytes());
        }
        for dy in [0i16, 0, 1000, 0] {
            g1.extend_from_slice(&dy.to_be_bytes());
        }
        while g1.len() % 4 != 0 {
            g1.push(0);
        }
        let loca: Vec<u8> = [0u32, 0, g1.len() as u32]
            .iter()
            .flat_map(|o| o.to_be_bytes())
            .collect();

        let tables: &[(&[u8; 4], Vec<u8>)] = &[
            (b"glyf", g1),
            (b"head", head),
            (b"loca", loca),
            (b"maxp", maxp),
        ];
        let mut out = vec![0, 1, 0, 0, 0, tables.len() as u8, 0, 0, 0, 0, 0, 0];
        let mut off = 12 + tables.len() * 16;
        for (tag, data) in tables {
            out.extend_from_slice(*tag);
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&(off as u32).to_be_bytes());
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            off += (data.len() + 3) & !3;
        }
        for (_, data) in tables {
            out.extend_from_slice(data);
            while out.len() % 4 != 0 {
                out.push(0);
            }
        }
        out
    }

    #[test]
    fn vertical_identity_v_glyph_origin_and_w2_advance() {
        let mut doc = Document::new();
        let ttf_id = doc.add_object(Stream::new(Dictionary::new(), build_unit_box_ttf()));
        let mut fd = Dictionary::new();
        fd.set("Type", Object::Name(b"FontDescriptor".to_vec()));
        fd.set("FontFile2", Object::Reference(ttf_id));
        let fd_id = doc.add_object(fd);

        // Descendant CIDFont with DW=1000, DW2=[880 -1000] (default: vx=500, vy=880, w1y=-1000).
        let mut cid = Dictionary::new();
        cid.set("Type", Object::Name(b"Font".to_vec()));
        cid.set("Subtype", Object::Name(b"CIDFontType2".to_vec()));
        cid.set("BaseFont", Object::Name(b"VertTest".to_vec()));
        cid.set("DW", 1000i64);
        cid.set("DW2", Object::Array(vec![Object::Integer(880), Object::Integer(-1000)]));
        cid.set("CIDToGIDMap", Object::Name(b"Identity".to_vec()));
        cid.set("FontDescriptor", Object::Reference(fd_id));
        let cid_id = doc.add_object(cid);

        let mut type0 = Dictionary::new();
        type0.set("Type", Object::Name(b"Font".to_vec()));
        type0.set("Subtype", Object::Name(b"Type0".to_vec()));
        type0.set("BaseFont", Object::Name(b"VertTest".to_vec()));
        type0.set("Encoding", Object::Name(b"Identity-V".to_vec()));
        type0.set("DescendantFonts", Object::Array(vec![Object::Reference(cid_id)]));
        let font_id = doc.add_object(type0);

        let mut fonts = Dictionary::new();
        fonts.set("FV", Object::Reference(font_id));
        let mut res = Dictionary::new();
        res.set("Font", Object::Dictionary(fonts));

        // Page 100x100. Place vertical text at PDF (50, 80) with font size 20:
        // Glyph 1 (CID 1): shifted by (-vx/1000, -vy/1000)*20 = (-10, -17.6),
        //   so PDF box [40..60, 62.4..82.4] -> display [40..60, 17.6..37.6].
        // TJ adjustment +500 subtracts 0.5*20 = 10 from ty -> next glyph at PDF y = 80 - 20 - 10 = 50:
        // Glyph 2 (CID 1): PDF box [40..60, 32.4..52.4] -> display [40..60, 47.6..67.6].
        let content = b"0 0 0 rg BT /FV 20 Tf 50 80 Td [<0001> 500 <0001>] TJ ET";
        let content_id = doc.add_object(Stream::new(Dictionary::new(), content.to_vec()));
        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference((1, 0)));
        page.set(
            "MediaBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(100.0),
                Object::Real(100.0),
            ]),
        );
        page.set("Contents", Object::Reference(content_id));
        page.set("Resources", Object::Dictionary(res));
        let page_id = doc.add_object(page);
        let pages_dict = doc.get_dictionary_mut((1, 0)).unwrap();
        pages_dict.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
        pages_dict.set("Count", 1i64);

        let (pix, _, _) = render_page_to_pixmap(&doc, 0, 72.0, None).unwrap();
        // Glyph 1 is centered horizontally at x=50 (spilling left of origin to x=45, NOT shifted right to x=65!).
        assert_eq!(pixel_rgba(&pix, 45, 28), [0, 0, 0, 255]);
        assert_eq!(pixel_rgba(&pix, 55, 28), [0, 0, 0, 255]);
        assert_eq!(pixel_rgba(&pix, 65, 28), [255, 255, 255, 255]);
        // Gap created by TJ 500 at display y=42 stays white!
        assert_eq!(pixel_rgba(&pix, 50, 42), [255, 255, 255, 255]);
        // Glyph 2 is stacked vertically below glyph 1 at display y=58, x=50.
        assert_eq!(pixel_rgba(&pix, 50, 58), [0, 0, 0, 255]);
    }

    #[test]
    fn extgstate_smask_luminosity_alpha_and_none_clearing() {
        let mut doc = Document::new();

        // Luminosity mask Form: left half white (lum=1.0), right half 50% gray (lum=0.5).
        let mut lum_form_dict = Dictionary::new();
        lum_form_dict.set("Type", Object::Name(b"XObject".to_vec()));
        lum_form_dict.set("Subtype", Object::Name(b"Form".to_vec()));
        lum_form_dict.set(
            "BBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(100.0),
                Object::Real(100.0),
            ]),
        );
        let lum_form_id = doc.add_object(Stream::new(
            lum_form_dict,
            b"1 g 0 0 50 100 re f 0.5 g 50 0 50 100 re f".to_vec(),
        ));

        let mut sm_lum = Dictionary::new();
        sm_lum.set("Type", Object::Name(b"Mask".to_vec()));
        sm_lum.set("S", Object::Name(b"Luminosity".to_vec()));
        sm_lum.set("G", Object::Reference(lum_form_id));
        let mut gs_lum = Dictionary::new();
        gs_lum.set("SMask", Object::Dictionary(sm_lum));

        // Alpha mask Form: paints an opaque rect only in bottom-left [0..40, 0..40] (display y=60..100).
        let mut alpha_form_dict = Dictionary::new();
        alpha_form_dict.set("Type", Object::Name(b"XObject".to_vec()));
        alpha_form_dict.set("Subtype", Object::Name(b"Form".to_vec()));
        alpha_form_dict.set(
            "BBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(100.0),
                Object::Real(100.0),
            ]),
        );
        let alpha_form_id = doc.add_object(Stream::new(
            alpha_form_dict,
            b"0 g 0 0 40 40 re f".to_vec(),
        ));
        let mut sm_alpha = Dictionary::new();
        sm_alpha.set("Type", Object::Name(b"Mask".to_vec()));
        sm_alpha.set("S", Object::Name(b"Alpha".to_vec()));
        sm_alpha.set("G", Object::Reference(alpha_form_id));
        let mut gs_alpha = Dictionary::new();
        gs_alpha.set("SMask", Object::Dictionary(sm_alpha));

        // Clear SMask (`/SMask /None`).
        let mut gs_none = Dictionary::new();
        gs_none.set("SMask", Object::Name(b"None".to_vec()));

        let mut ext_gs = Dictionary::new();
        ext_gs.set("GSLum", Object::Dictionary(gs_lum));
        ext_gs.set("GSAlpha", Object::Dictionary(gs_alpha));
        ext_gs.set("GSNone", Object::Dictionary(gs_none));
        let mut res = Dictionary::new();
        res.set("ExtGState", Object::Dictionary(ext_gs));

        // 1. Apply luminosity mask and paint red across top half (PDF y=50..100 -> display y=0..50).
        // 2. Apply alpha mask and paint green across bottom half (PDF y=0..50 -> display y=50..100).
        // 3. Clear SMask with /GSNone and paint blue in [70..90, 10..30] (display y=70..90).
        let content = b"q /GSLum gs 1 0 0 rg 0 50 100 50 re f Q \
                        /GSAlpha gs 0 1 0 rg 0 0 100 50 re f \
                        /GSNone gs 0 0 1 rg 70 10 20 20 re f";
        let content_id = doc.add_object(Stream::new(Dictionary::new(), content.to_vec()));

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference((1, 0)));
        page.set(
            "MediaBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(100.0),
                Object::Real(100.0),
            ]),
        );
        page.set("Contents", Object::Reference(content_id));
        page.set("Resources", Object::Dictionary(res));
        let page_id = doc.add_object(page);
        let pages_dict = doc.get_dictionary_mut((1, 0)).unwrap();
        pages_dict.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
        pages_dict.set("Count", 1i64);

        let (pix, _, _) = render_page_to_pixmap(&doc, 0, 72.0, None).unwrap();
        // Top-left (x=25, y=25): lum=1.0 -> full red.
        assert_eq!(pixel_rgba(&pix, 25, 25), [255, 0, 0, 255]);
        // Top-right (x=75, y=25): lum=0.5 -> 50% red over white (~255, 128, 128).
        let tr = pixel_rgba(&pix, 75, 25);
        assert_eq!(tr[0], 255);
        assert!((i32::from(tr[1]) - 128).abs() <= 2, "got {tr:?}");
        // Bottom-left (x=20, y=80): inside alpha mask -> full green.
        assert_eq!(pixel_rgba(&pix, 20, 80), [0, 255, 0, 255]);
        // Bottom-middle (x=55, y=80): outside alpha mask -> untouched white.
        assert_eq!(pixel_rgba(&pix, 55, 80), [255, 255, 255, 255]);
        // Bottom-right (x=80, y=80): after /GSNone cleared mask -> full blue.
        assert_eq!(pixel_rgba(&pix, 80, 80), [0, 0, 255, 255]);
    }

    #[test]
    fn axis_aligned_rect_clip_fast_path_avoids_mask_allocation() {
        let doc = make_test_doc([0.0, 0.0, 100.0, 100.0], None, 0, b"", None);
        let mut renderer = PageRenderer::new(&doc);
        let base_ctm = Transform::from_row(1.0, 0.0, 0.0, -1.0, 0.0, 100.0);
        let mut state = renderer.default_state(base_ctm);
        let mut pix = Pixmap::new(100, 100).unwrap();
        pix.fill(Color::WHITE);

        // Intersect two axis-aligned rects: [10..70, 10..70] ∩ [30..90, 30..90] = [30..70, 30..70].
        let r1 = [10.0, 10.0, 70.0, 70.0];
        let r2 = [30.0, 30.0, 90.0, 90.0];
        apply_clip_state(
            &mut state,
            rect_to_path(r1).as_ref(),
            Some(r1),
            FillRule::Winding,
            base_ctm,
            100,
            100,
        );
        apply_clip_state(
            &mut state,
            rect_to_path(r2).as_ref(),
            Some(r2),
            FillRule::Winding,
            base_ctm,
            100,
            100,
        );
        // Must NOT have allocated a full-page Mask!
        assert!(state.clip_mask.is_none());
        assert!(state.clip_rect_pending);
        assert_eq!(state.clip_pixel_bounds(100, 100), [30, 30, 70, 70]);

        // Fill a small straddling rect covering [0..100, 0..100]: intersection is 40x40 (<= 256x256),
        // so even drawing does NOT allocate a full-page Mask!
        let full_path = rect_to_path([0.0, 0.0, 100.0, 100.0]).unwrap();
        state.fill_cs = Arc::clone(&renderer.device_rgb);
        state.fill_color = vec![1.0, 0.0, 0.0];
        renderer
            .paint_fill_path(&full_path, FillRule::Winding, &mut state, &[], base_ctm, 0, &mut pix)
            .unwrap();
        assert!(state.clip_mask.is_none());
        assert_eq!(pixel_rgba(&pix, 50, 50), [255, 0, 0, 255]);
        assert_eq!(pixel_rgba(&pix, 20, 50), [255, 255, 255, 255]);
        assert_eq!(pixel_rgba(&pix, 80, 50), [255, 255, 255, 255]);
    }

    #[test]
    fn nested_transparency_group_budget_cap_and_clip_shrinking() {
        let mut doc = Document::new();
        let mut group_dict = Dictionary::new();
        group_dict.set("S", Object::Name(b"Transparency".to_vec()));

        let mut form_dict = Dictionary::new();
        form_dict.set("Type", Object::Name(b"XObject".to_vec()));
        form_dict.set("Subtype", Object::Name(b"Form".to_vec()));
        form_dict.set(
            "BBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(100.0),
                Object::Real(100.0),
            ]),
        );
        form_dict.set("Group", Object::Dictionary(group_dict));
        let form_id = doc.add_object(Stream::new(
            form_dict,
            b"0 1 0 rg 10 10 80 80 re f".to_vec(),
        ));

        let mut xobjs = Dictionary::new();
        xobjs.set("TG", Object::Reference(form_id));
        let mut res = Dictionary::new();
        res.set("XObject", Object::Dictionary(xobjs));

        let mut pix = Pixmap::new(100, 100).unwrap();
        pix.fill(Color::WHITE);
        let base_ctm = Transform::from_row(1.0, 0.0, 0.0, -1.0, 0.0, 100.0);

        // Cap group budget to 500 pixels:
        // 1. Clipped to 20x20 (400 px <= 500): shrinks offscreen buffer to 20x20 and allocates 400 px.
        // 2. Unclipped 100x100 (10_000 px > remaining 100 px): falls back to direct rendering into
        //    parent pixmap without increasing `group_pixels_used`!
        let mut renderer = PageRenderer::new(&doc);
        renderer.max_group_pixels = 500;
        let state = renderer.default_state(base_ctm);
        let content = b"q 20 20 20 20 re W n /TG Do Q /TG Do";
        renderer
            .exec_stream(content, &[&res], state, base_ctm, 0, &mut pix)
            .unwrap();

        assert_eq!(renderer.group_pixels_used, 400);
        // Direct-rendered second call still painted green at (50, 50)!
        assert_eq!(pixel_rgba(&pix, 50, 50), [0, 255, 0, 255]);
    }

    #[test]
    fn shading_pattern_sub_bbox_and_image_cache_reuse() {
        let mut doc = Document::new();

        // Axial shading from red to blue across [0..20, 0..20].
        let mut func = Dictionary::new();
        func.set("FunctionType", 2i64);
        func.set("Domain", Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
        func.set("C0", Object::Array(vec![Object::Real(1.0), Object::Real(0.0), Object::Real(0.0)]));
        func.set("C1", Object::Array(vec![Object::Real(0.0), Object::Real(0.0), Object::Real(1.0)]));
        func.set("N", Object::Real(1.0));

        let mut shade = Dictionary::new();
        shade.set("ShadingType", 2i64);
        shade.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        shade.set(
            "Coords",
            Object::Array(vec![
                Object::Real(10.0),
                Object::Real(10.0),
                Object::Real(30.0),
                Object::Real(10.0),
            ]),
        );
        shade.set("Function", Object::Dictionary(func));

        let mut pat = Dictionary::new();
        pat.set("Type", Object::Name(b"Pattern".to_vec()));
        pat.set("PatternType", 2i64);
        pat.set("Shading", Object::Dictionary(shade));

        // 1x1 green RGB image XObject invoked twice via `Do`.
        let mut img_dict = Dictionary::new();
        img_dict.set("Type", Object::Name(b"XObject".to_vec()));
        img_dict.set("Subtype", Object::Name(b"Image".to_vec()));
        img_dict.set("Width", 1i64);
        img_dict.set("Height", 1i64);
        img_dict.set("BitsPerComponent", 8i64);
        img_dict.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        let img_id = doc.add_object(Stream::new(img_dict, vec![0, 255, 0]));

        let mut patterns = Dictionary::new();
        patterns.set("PShade", Object::Dictionary(pat));
        let mut xobjs = Dictionary::new();
        xobjs.set("Img1", Object::Reference(img_id));
        let mut res = Dictionary::new();
        res.set("Pattern", Object::Dictionary(patterns));
        res.set("XObject", Object::Dictionary(xobjs));

        let mut pix = Pixmap::new(100, 100).unwrap();
        pix.fill(Color::WHITE);
        let base_ctm = Transform::from_row(1.0, 0.0, 0.0, -1.0, 0.0, 100.0);
        let mut renderer = PageRenderer::new(&doc);
        let state = renderer.default_state(base_ctm);
        let content = b"/Pattern cs /PShade scn 10 10 20 20 re f \
                        q 10 0 0 10 50 50 cm /Img1 Do Q \
                        q 10 0 0 10 70 50 cm /Img1 Do Q";
        renderer
            .exec_stream(content, &[&res], state, base_ctm, 0, &mut pix)
            .unwrap();

        // Shading pattern fills [10..30, display 70..90] from red (left) to blue (right).
        let left_px = pixel_rgba(&pix, 12, 80);
        let right_px = pixel_rgba(&pix, 28, 80);
        assert!(left_px[0] > 200 && left_px[2] < 60, "left={left_px:?}");
        assert!(right_px[2] > 200 && right_px[0] < 60, "right={right_px:?}");
        // Outside path stays white.
        assert_eq!(pixel_rgba(&pix, 5, 80), [255, 255, 255, 255]);
        // Both repeated Do calls rendered green and hit the page-local image cache (1 entry, 1 px).
        assert_eq!(pixel_rgba(&pix, 55, 45), [0, 255, 0, 255]);
        assert_eq!(pixel_rgba(&pix, 75, 45), [0, 255, 0, 255]);
        assert_eq!(renderer.image_cache.len(), 1);
        assert_eq!(renderer.image_cache_pixels, 1);
    }
}
