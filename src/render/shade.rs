//! [INPUT]: depends on `tiny_skia`, `crate::pdf::{Dictionary, Document, Object, Stream}`,
//!          `crate::render::RenderError`, and `crate::render::color::{PdfColorSpace, PdfFunction}`
//! [OUTPUT]: provides `paint_shading` and `paint_shading_in_bounds` to rasterize PDF Shading
//!           objects (Types 1-7: Function-based, Axial, Radial, Free-Form/Lattice Gouraud,
//!           Coons Patch, and Tensor-Product Patch) onto a `tiny_skia::Pixmap` with CTM,
//!           `/BBox`, `/Background`, `BlendMode`, alpha, clip mask, and clip pixel bounds
//! [POS]: shading rasterizer (ISO 32000-1 §8.7.4) invoked by `canvas` for the `sh` operator
//!        and Type 2 shading patterns
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use tiny_skia::{BlendMode, Mask, Pixmap, Point, Transform};

use crate::pdf::{Dictionary, Document, Object, Stream};
use crate::render::RenderError;
use crate::render::color::{PdfColorSpace, PdfFunction};

// ============================================================================
// Constants & Safety Limits
// ============================================================================

/// Resolution of the pre-sampled 1D color lookup table for Axial, Radial, and Mesh functions.
const LUT_LEN: usize = 256;

/// Grid intervals per axis for Type 1 Function-Based shading (65x65 = 4,225 evaluations max).
const TYPE1_GRID_STEPS: usize = 64;
const TYPE1_GRID_SIDE: usize = TYPE1_GRID_STEPS + 1;

/// Pixel-area threshold at or below which Type 1 evaluates `Function` directly per pixel.
const TYPE1_DIRECT_PIXEL_THRESHOLD: usize = 4096;

/// Maximum color components per mesh vertex (covers Gray, RGB, CMYK, and DeviceN).
const MAX_MESH_COMPONENTS: usize = 16;

/// Maximum triangles rasterized from a single mesh shading stream (OOM / CPU guard).
const MAX_MESH_TRIANGLES: usize = 200_000;

/// Maximum `VerticesPerRow` accepted for Type 5 lattice meshes.
const MAX_VERTICES_PER_ROW: usize = 65_536;

/// Maximum per-axis subdivision for Type 6 / Type 7 bicubic patches (16x16 = 512 triangles).
const MAX_PATCH_SUBDIV: usize = 16;

/// Maximum pixel count for an offscreen mesh scratch buffer (64 MB cap).
const MAX_MESH_SCRATCH_PIXELS: usize = 16_000_000;

// ============================================================================
// Internal Lookup Tables & Geometry Types
// ============================================================================

/// Pre-sampled RGB lookup table over normalized shading parameter `s in [0.0, 1.0]`.
struct ColorLut {
    entries: [[f32; 3]; LUT_LEN],
}

impl ColorLut {
    fn build(
        funcs: &ShadingFunctions,
        color_space: &PdfColorSpace,
        domain: (f32, f32),
    ) -> Self {
        let mut entries = [[0.0f32; 3]; LUT_LEN];
        let denom = (LUT_LEN - 1) as f32;
        let span = domain.1 - domain.0;
        for (i, slot) in entries.iter_mut().enumerate() {
            let s = i as f32 / denom;
            let t = domain.0 + s * span;
            let comps = funcs.eval(&[t]);
            *slot = color_space.to_rgb(&comps);
        }
        Self { entries }
    }

    #[inline]
    fn sample(&self, s: f32) -> [f32; 3] {
        let clamped = if s.is_finite() { s.clamp(0.0, 1.0) } else { 0.0 };
        let scaled = clamped * (LUT_LEN - 1) as f32;
        let idx = (scaled as usize).min(LUT_LEN - 1);
        let next = (idx + 1).min(LUT_LEN - 1);
        let frac = scaled - idx as f32;
        let a = self.entries[idx];
        let b = self.entries[next];
        [
            a[0] + frac * (b[0] - a[0]),
            a[1] + frac * (b[1] - a[1]),
            a[2] + frac * (b[2] - a[2]),
        ]
    }
}

/// 65x65 pre-sampled RGB grid over a 2D domain rectangle for Type 1 Function-Based shading.
struct GridLut2D {
    entries: Vec<[f32; 3]>,
    u_min: f32,
    v_min: f32,
    inv_u_span: f32,
    inv_v_span: f32,
}

impl GridLut2D {
    fn build(
        funcs: &ShadingFunctions,
        color_space: &PdfColorSpace,
        u_min: f32,
        u_max: f32,
        v_min: f32,
        v_max: f32,
    ) -> Self {
        let mut entries = Vec::with_capacity(TYPE1_GRID_SIDE * TYPE1_GRID_SIDE);
        let u_span = u_max - u_min;
        let v_span = v_max - v_min;
        let denom = TYPE1_GRID_STEPS as f32;

        for iy in 0..TYPE1_GRID_SIDE {
            let v = v_min + (iy as f32 / denom) * v_span;
            for ix in 0..TYPE1_GRID_SIDE {
                let u = u_min + (ix as f32 / denom) * u_span;
                let comps = funcs.eval(&[u, v]);
                entries.push(color_space.to_rgb(&comps));
            }
        }

        let inv_u_span = if u_span > 1e-12 && u_span.is_finite() {
            denom / u_span
        } else {
            0.0
        };
        let inv_v_span = if v_span > 1e-12 && v_span.is_finite() {
            denom / v_span
        } else {
            0.0
        };

        Self {
            entries,
            u_min,
            v_min,
            inv_u_span,
            inv_v_span,
        }
    }

    #[inline]
    fn sample(&self, u: f32, v: f32) -> [f32; 3] {
        let max_f = TYPE1_GRID_STEPS as f32;
        let fx = ((u - self.u_min) * self.inv_u_span).clamp(0.0, max_f);
        let fy = ((v - self.v_min) * self.inv_v_span).clamp(0.0, max_f);

        let x0 = (fx as usize).min(TYPE1_GRID_STEPS);
        let y0 = (fy as usize).min(TYPE1_GRID_STEPS);
        let x1 = (x0 + 1).min(TYPE1_GRID_STEPS);
        let y1 = (y0 + 1).min(TYPE1_GRID_STEPS);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let row0 = y0 * TYPE1_GRID_SIDE;
        let row1 = y1 * TYPE1_GRID_SIDE;
        let c00 = self.entries[row0 + x0];
        let c10 = self.entries[row0 + x1];
        let c01 = self.entries[row1 + x0];
        let c11 = self.entries[row1 + x1];

        let top0 = c00[0] + tx * (c10[0] - c00[0]);
        let top1 = c00[1] + tx * (c10[1] - c00[1]);
        let top2 = c00[2] + tx * (c10[2] - c00[2]);
        let bot0 = c01[0] + tx * (c11[0] - c01[0]);
        let bot1 = c01[1] + tx * (c11[1] - c01[1]);
        let bot2 = c01[2] + tx * (c11[2] - c01[2]);

        [
            top0 + ty * (bot0 - top0),
            top1 + ty * (bot1 - top1),
            top2 + ty * (bot2 - top2),
        ]
    }
}

/// Either a single N-output `PdfFunction` or an array of N 1-output `PdfFunction`s.
struct ShadingFunctions(Vec<PdfFunction>);

impl ShadingFunctions {
    fn parse(doc: &Document, obj: &Object) -> Option<Self> {
        let resolved = deref(doc, obj)?;
        match resolved {
            Object::Array(items) => {
                if items.is_empty() {
                    return None;
                }
                let mut fns = Vec::with_capacity(items.len());
                for item in items {
                    fns.push(PdfFunction::parse(doc, item)?);
                }
                Some(Self(fns))
            }
            _ => Some(Self(vec![PdfFunction::parse(doc, resolved)?])),
        }
    }

    fn eval(&self, inputs: &[f32]) -> Vec<f32> {
        if self.0.len() == 1 {
            return self.0[0].eval(inputs);
        }
        let mut out = Vec::with_capacity(self.0.len());
        for f in &self.0 {
            let res = f.eval(inputs);
            out.push(res.first().copied().unwrap_or(0.0));
        }
        out
    }
}

/// Normalized shading-space bounding box `[xmin, ymin, xmax, ymax]`.
#[derive(Debug, Clone, Copy)]
struct ShadingBBox {
    xmin: f32,
    ymin: f32,
    xmax: f32,
    ymax: f32,
}

impl ShadingBBox {
    #[inline]
    fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.xmin && x <= self.xmax && y >= self.ymin && y <= self.ymax
    }
}

/// Integer pixel-space iteration rectangle `[x0, x1) x [y0, y1)`.
#[derive(Debug, Clone, Copy)]
struct PixelBounds {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

impl PixelBounds {
    #[inline]
    fn is_empty(&self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }

    #[inline]
    fn width(&self) -> usize {
        self.x1.saturating_sub(self.x0)
    }

    #[inline]
    fn height(&self) -> usize {
        self.y1.saturating_sub(self.y0)
    }
}

/// Inverse affine transform stored in `f64` for drift-free per-pixel shading coordinates.
#[derive(Debug, Clone, Copy)]
struct InvMatrix {
    sx: f64,
    kx: f64,
    ky: f64,
    sy: f64,
    tx: f64,
    ty: f64,
}

impl InvMatrix {
    fn from_transform(t: Transform) -> Option<Self> {
        if !t.is_finite() {
            return None;
        }
        let inv = t.invert()?;
        if !inv.is_finite() {
            return None;
        }
        Some(Self {
            sx: f64::from(inv.sx),
            kx: f64::from(inv.kx),
            ky: f64::from(inv.ky),
            sy: f64::from(inv.sy),
            tx: f64::from(inv.tx),
            ty: f64::from(inv.ty),
        })
    }

    /// Composes `self(first(x, y))` into a single affine matrix.
    fn then(&self, after: &InvMatrix) -> InvMatrix {
        InvMatrix {
            sx: after.sx * self.sx + after.kx * self.ky,
            kx: after.sx * self.kx + after.kx * self.sy,
            ky: after.ky * self.sx + after.sy * self.ky,
            sy: after.ky * self.kx + after.sy * self.sy,
            tx: after.sx * self.tx + after.kx * self.ty + after.tx,
            ty: after.ky * self.tx + after.sy * self.ty + after.ty,
        }
    }

    #[inline]
    fn map(&self, x: f64, y: f64) -> (f64, f64) {
        (
            x * self.sx + y * self.kx + self.tx,
            x * self.ky + y * self.sy + self.ty,
        )
    }
}

// ============================================================================
// Public Entry Points
// ============================================================================

/// Rasterizes a PDF Shading dictionary (`shade_dict`) onto `pixmap`, honoring `ctm`,
/// optional `/BBox`, optional `/Background`, graphics state `alpha`, and optional `clip_mask`.
pub fn paint_shading(
    doc: &Document,
    shade_dict: &Dictionary,
    resources: &[&Dictionary],
    ctm: Transform,
    alpha: f32,
    clip_mask: Option<&Mask>,
    pixmap: &mut Pixmap,
) -> Result<(), RenderError> {
    paint_shading_core(
        doc,
        shade_dict,
        None,
        resources,
        ctm,
        alpha,
        BlendMode::SourceOver,
        clip_mask,
        None,
        pixmap,
    )
}

/// Rasterizes any PDF Shading object (`Dictionary`, `Stream`, or indirect `Reference`) onto
/// `pixmap`, restricting all pixel loops and `/Background` fills to `clip_bounds`
/// `(min_x, min_y, max_x, max_y)` (inclusive-exclusive, clamped to pixmap dimensions).
///
/// Passing the full `Object` (rather than `&Dictionary` alone) provides the stream bytes
/// required for mesh shadings (Types 4, 5, 6, and 7) as well as blend mode support.
#[allow(clippy::too_many_arguments)]
pub fn paint_shading_in_bounds(
    doc: &Document,
    shade_obj: &Object,
    resources: &[&Dictionary],
    ctm: Transform,
    alpha: f32,
    blend_mode: BlendMode,
    clip_mask: Option<&Mask>,
    clip_bounds: Option<(u32, u32, u32, u32)>,
    pixmap: &mut Pixmap,
) -> Result<(), RenderError> {
    let Some(resolved) = deref(doc, shade_obj) else {
        return Ok(());
    };
    let (shade_dict, shade_stream) = match resolved {
        Object::Dictionary(d) => (d, None),
        Object::Stream(s) => (&s.dict, Some(s)),
        _ => return Ok(()),
    };
    paint_shading_core(
        doc,
        shade_dict,
        shade_stream,
        resources,
        ctm,
        alpha,
        blend_mode,
        clip_mask,
        clip_bounds,
        pixmap,
    )
}

#[allow(clippy::too_many_arguments)]
fn paint_shading_core(
    doc: &Document,
    shade_dict: &Dictionary,
    shade_stream: Option<&Stream>,
    resources: &[&Dictionary],
    ctm: Transform,
    alpha: f32,
    blend_mode: BlendMode,
    clip_mask: Option<&Mask>,
    clip_bounds: Option<(u32, u32, u32, u32)>,
    pixmap: &mut Pixmap,
) -> Result<(), RenderError> {
    if !alpha.is_finite() || alpha <= 0.0 {
        return Ok(());
    }
    let alpha = alpha.clamp(0.0, 1.0);

    let Some(inv_ctm) = InvMatrix::from_transform(ctm) else {
        return Ok(());
    };

    let Some(shading_type) =
        dict_get(doc, shade_dict, b"ShadingType").and_then(Object::as_int_lenient)
    else {
        return Ok(());
    };

    let color_space = match shade_dict.get(b"ColorSpace").ok() {
        Some(cs_obj) => PdfColorSpace::parse(doc, cs_obj, resources),
        None => return Ok(()),
    };

    let bbox = match dict_get(doc, shade_dict, b"BBox") {
        Some(obj) => match parse_bbox(doc, obj) {
            Some(b) => Some(b),
            None => return Ok(()),
        },
        None => None,
    };

    let background = dict_get(doc, shade_dict, b"Background")
        .and_then(|o| parse_f32_array(doc, o))
        .map(|comps| color_space.to_rgb(&comps));

    let pix_w = pixmap.width() as usize;
    let pix_h = pixmap.height() as usize;
    let mut screen_bounds = compute_screen_bounds(pix_w, pix_h, ctm, bbox);
    if let Some((cx0, cy0, cx1, cy1)) = clip_bounds {
        let clip_px = PixelBounds {
            x0: (cx0 as usize).min(pix_w),
            y0: (cy0 as usize).min(pix_h),
            x1: (cx1 as usize).min(pix_w),
            y1: (cy1 as usize).min(pix_h),
        };
        screen_bounds = intersect_bounds(screen_bounds, clip_px);
    }
    if screen_bounds.is_empty() {
        return Ok(());
    }

    match shading_type {
        1 => paint_function_based(
            doc,
            shade_dict,
            &color_space,
            ctm,
            inv_ctm,
            bbox,
            background,
            alpha,
            blend_mode,
            clip_mask,
            screen_bounds,
            pixmap,
        ),
        2 => paint_axial(
            doc,
            shade_dict,
            &color_space,
            inv_ctm,
            bbox,
            background,
            alpha,
            blend_mode,
            clip_mask,
            screen_bounds,
            pixmap,
        ),
        3 => paint_radial(
            doc,
            shade_dict,
            &color_space,
            inv_ctm,
            bbox,
            background,
            alpha,
            blend_mode,
            clip_mask,
            screen_bounds,
            pixmap,
        ),
        4..=7 => paint_mesh(
            shading_type,
            doc,
            shade_dict,
            shade_stream,
            &color_space,
            ctm,
            inv_ctm,
            bbox,
            background,
            alpha,
            blend_mode,
            clip_mask,
            screen_bounds,
            pixmap,
        ),
        _ => {}
    }

    Ok(())
}

// ============================================================================
// Shading Type 1: Function-Based (ISO 32000-1 §8.7.4.5.2)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn paint_function_based(
    doc: &Document,
    shade_dict: &Dictionary,
    color_space: &PdfColorSpace,
    ctm: Transform,
    inv_ctm: InvMatrix,
    bbox: Option<ShadingBBox>,
    background: Option<[f32; 3]>,
    alpha: f32,
    blend_mode: BlendMode,
    clip_mask: Option<&Mask>,
    mut bounds: PixelBounds,
    pixmap: &mut Pixmap,
) {
    let Some(func_obj) = shade_dict.get(b"Function").ok() else {
        return;
    };
    let Some(funcs) = ShadingFunctions::parse(doc, func_obj) else {
        return;
    };

    let domain = dict_get(doc, shade_dict, b"Domain")
        .and_then(|o| parse_f32_array(doc, o))
        .filter(|v| v.len() == 4)
        .map(|v| [v[0], v[1], v[2], v[3]])
        .unwrap_or([0.0, 1.0, 0.0, 1.0]);
    let (xmin, xmax) = (domain[0].min(domain[1]), domain[0].max(domain[1]));
    let (ymin, ymax) = (domain[2].min(domain[3]), domain[2].max(domain[3]));

    let matrix = dict_get(doc, shade_dict, b"Matrix")
        .and_then(|o| parse_f32_array(doc, o))
        .filter(|v| v.len() == 6)
        .map(|m| Transform::from_row(m[0], m[1], m[2], m[3], m[4], m[5]))
        .unwrap_or_else(Transform::identity);

    let Some(inv_matrix) = InvMatrix::from_transform(matrix) else {
        if let Some(bg) = background {
            fill_background_only(
                inv_ctm,
                bbox,
                bg,
                alpha,
                blend_mode,
                clip_mask,
                bounds,
                pixmap,
            );
        }
        return;
    };

    // If there is no background, shrink iteration bounds to the transformed domain rect.
    if background.is_none() {
        let domain_to_px = ctm.pre_concat(matrix);
        let dom_bbox = ShadingBBox {
            xmin,
            ymin,
            xmax,
            ymax,
        };
        let dom_bounds = compute_screen_bounds(
            pixmap.width() as usize,
            pixmap.height() as usize,
            domain_to_px,
            Some(dom_bbox),
        );
        bounds = intersect_bounds(bounds, dom_bounds);
        if bounds.is_empty() {
            return;
        }
    }

    let inv_total = inv_ctm.then(&inv_matrix);

    // Map the 4 corners of `bounds` into domain space so grid sampling focuses on the visible area.
    let corners_px = [
        (bounds.x0 as f64, bounds.y0 as f64),
        (bounds.x1 as f64, bounds.y0 as f64),
        (bounds.x0 as f64, bounds.y1 as f64),
        (bounds.x1 as f64, bounds.y1 as f64),
    ];
    let mut vis_umin = f64::INFINITY;
    let mut vis_umax = f64::NEG_INFINITY;
    let mut vis_vmin = f64::INFINITY;
    let mut vis_vmax = f64::NEG_INFINITY;
    for (px, py) in corners_px {
        let (u, v) = inv_total.map(px, py);
        if u.is_finite() && v.is_finite() {
            vis_umin = vis_umin.min(u);
            vis_umax = vis_umax.max(u);
            vis_vmin = vis_vmin.min(v);
            vis_vmax = vis_vmax.max(v);
        }
    }

    let sample_umin = (vis_umin as f32).max(xmin);
    let sample_umax = (vis_umax as f32).min(xmax);
    let sample_vmin = (vis_vmin as f32).max(ymin);
    let sample_vmax = (vis_vmax as f32).min(ymax);

    if sample_umin > sample_umax || sample_vmin > sample_vmax {
        if let Some(bg) = background {
            fill_background_only(
                inv_ctm,
                bbox,
                bg,
                alpha,
                blend_mode,
                clip_mask,
                bounds,
                pixmap,
            );
        }
        return;
    }

    let pixel_area = bounds.width().saturating_mul(bounds.height());
    let grid = if pixel_area > TYPE1_DIRECT_PIXEL_THRESHOLD {
        Some(GridLut2D::build(
            &funcs,
            color_space,
            sample_umin,
            sample_umax,
            sample_vmin,
            sample_vmax,
        ))
    } else {
        None
    };

    let pix_w = pixmap.width() as usize;
    let mask_info = clip_mask.map(|m| (m.data(), m.width() as usize, m.height() as usize));
    let data = pixmap.data_mut();

    for y in bounds.y0..bounds.y1 {
        let py = y as f64 + 0.5;
        let row_offset = y * pix_w;
        for x in bounds.x0..bounds.x1 {
            let cov = mask_coverage(mask_info, x, y);
            if cov == 0 {
                continue;
            }
            let px = x as f64 + 0.5;
            if let Some(b) = bbox {
                let (sx, sy) = inv_ctm.map(px, py);
                if !b.contains(sx as f32, sy as f32) {
                    continue;
                }
            }
            let (u, v) = inv_total.map(px, py);
            let uf = u as f32;
            let vf = v as f32;
            let rgb = if uf >= xmin && uf <= xmax && vf >= ymin && vf <= ymax {
                match &grid {
                    Some(g) => Some(g.sample(uf, vf)),
                    None => {
                        let comps = funcs.eval(&[uf, vf]);
                        Some(color_space.to_rgb(&comps))
                    }
                }
            } else {
                background
            };
            if let Some(rgb) = rgb {
                let idx = (row_offset + x) * 4;
                composite_pixel(&mut data[idx..idx + 4], rgb, alpha, cov, blend_mode);
            }
        }
    }
}

// ============================================================================
// Shading Type 2: Axial / Linear (ISO 32000-1 §8.7.4.5.3)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn paint_axial(
    doc: &Document,
    shade_dict: &Dictionary,
    color_space: &PdfColorSpace,
    inv_ctm: InvMatrix,
    bbox: Option<ShadingBBox>,
    background: Option<[f32; 3]>,
    alpha: f32,
    blend_mode: BlendMode,
    clip_mask: Option<&Mask>,
    bounds: PixelBounds,
    pixmap: &mut Pixmap,
) {
    let Some(coords) = dict_get(doc, shade_dict, b"Coords")
        .and_then(|o| parse_f32_array(doc, o))
        .filter(|v| v.len() == 4)
    else {
        return;
    };
    let Some(func_obj) = shade_dict.get(b"Function").ok() else {
        return;
    };
    let Some(funcs) = ShadingFunctions::parse(doc, func_obj) else {
        return;
    };

    let domain = parse_domain_1d(doc, shade_dict);
    let (ext0, ext1) = parse_extend(doc, shade_dict);

    let x0 = f64::from(coords[0]);
    let y0 = f64::from(coords[1]);
    let dx = f64::from(coords[2]) - x0;
    let dy = f64::from(coords[3]) - y0;
    let denom = dx * dx + dy * dy;

    if !denom.is_finite() || denom <= 1e-12 {
        if let Some(bg) = background {
            fill_background_only(
                inv_ctm,
                bbox,
                bg,
                alpha,
                blend_mode,
                clip_mask,
                bounds,
                pixmap,
            );
        }
        return;
    }

    let inv_denom = 1.0 / denom;
    let lut = ColorLut::build(&funcs, color_space, domain);

    let pix_w = pixmap.width() as usize;
    let mask_info = clip_mask.map(|m| (m.data(), m.width() as usize, m.height() as usize));
    let data = pixmap.data_mut();

    for y in bounds.y0..bounds.y1 {
        let py = y as f64 + 0.5;
        let row_offset = y * pix_w;
        for x in bounds.x0..bounds.x1 {
            let cov = mask_coverage(mask_info, x, y);
            if cov == 0 {
                continue;
            }
            let px = x as f64 + 0.5;
            let (sx, sy) = inv_ctm.map(px, py);
            if let Some(b) = bbox {
                if !b.contains(sx as f32, sy as f32) {
                    continue;
                }
            }

            let s = ((sx - x0) * dx + (sy - y0) * dy) * inv_denom;
            let rgb = if s < 0.0 {
                if ext0 {
                    Some(lut.entries[0])
                } else {
                    background
                }
            } else if s > 1.0 {
                if ext1 {
                    Some(lut.entries[LUT_LEN - 1])
                } else {
                    background
                }
            } else {
                Some(lut.sample(s as f32))
            };

            if let Some(rgb) = rgb {
                let idx = (row_offset + x) * 4;
                composite_pixel(&mut data[idx..idx + 4], rgb, alpha, cov, blend_mode);
            }
        }
    }
}

// ============================================================================
// Shading Type 3: Analytical Two-Circle Radial (ISO 32000-1 §8.7.4.5.4)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn paint_radial(
    doc: &Document,
    shade_dict: &Dictionary,
    color_space: &PdfColorSpace,
    inv_ctm: InvMatrix,
    bbox: Option<ShadingBBox>,
    background: Option<[f32; 3]>,
    alpha: f32,
    blend_mode: BlendMode,
    clip_mask: Option<&Mask>,
    bounds: PixelBounds,
    pixmap: &mut Pixmap,
) {
    let Some(coords) = dict_get(doc, shade_dict, b"Coords")
        .and_then(|o| parse_f32_array(doc, o))
        .filter(|v| v.len() == 6)
    else {
        return;
    };
    let Some(func_obj) = shade_dict.get(b"Function").ok() else {
        return;
    };
    let Some(funcs) = ShadingFunctions::parse(doc, func_obj) else {
        return;
    };

    let x0 = f64::from(coords[0]);
    let y0 = f64::from(coords[1]);
    let r0 = f64::from(coords[2]);
    let x1 = f64::from(coords[3]);
    let y1 = f64::from(coords[4]);
    let r1 = f64::from(coords[5]);
    if r0 < 0.0 || r1 < 0.0 {
        return;
    }

    let domain = parse_domain_1d(doc, shade_dict);
    let (ext0, ext1) = parse_extend(doc, shade_dict);
    let lut = ColorLut::build(&funcs, color_space, domain);

    let dx = x1 - x0;
    let dy = y1 - y0;
    let dr = r1 - r0;
    let a = dx * dx + dy * dy - dr * dr;
    let r0_sq = r0 * r0;
    let r0_dr = r0 * dr;

    let pix_w = pixmap.width() as usize;
    let mask_info = clip_mask.map(|m| (m.data(), m.width() as usize, m.height() as usize));
    let data = pixmap.data_mut();

    for y in bounds.y0..bounds.y1 {
        let py = y as f64 + 0.5;
        let row_offset = y * pix_w;
        for x in bounds.x0..bounds.x1 {
            let cov = mask_coverage(mask_info, x, y);
            if cov == 0 {
                continue;
            }
            let px = x as f64 + 0.5;
            let (sx, sy) = inv_ctm.map(px, py);
            if let Some(b) = bbox {
                if !b.contains(sx as f32, sy as f32) {
                    continue;
                }
            }

            let rx = sx - x0;
            let ry = sy - y0;
            let b = rx * dx + ry * dy + r0_dr;
            let c = rx * rx + ry * ry - r0_sq;

            let solved_s = solve_radial_s(a, b, c, r0, dr, ext0, ext1);
            let rgb = match solved_s {
                Some(s) => Some(lut.sample(s.clamp(0.0, 1.0) as f32)),
                None => background,
            };

            if let Some(rgb) = rgb {
                let idx = (row_offset + x) * 4;
                composite_pixel(&mut data[idx..idx + 4], rgb, alpha, cov, blend_mode);
            }
        }
    }
}

/// Solves `a * s^2 - 2*b*s + c = 0` for the largest valid parameter `s` such that
/// `r(s) = r0 + s * dr >= 0` and `s` is permitted by `[0, 1]` / `(ext0, ext1)`.
#[inline]
fn solve_radial_s(
    a: f64,
    b: f64,
    c: f64,
    r0: f64,
    dr: f64,
    ext0: bool,
    ext1: bool,
) -> Option<f64> {
    let is_valid = |s: f64| -> bool {
        if !s.is_finite() {
            return false;
        }
        if r0 + s * dr < -1e-9 {
            return false;
        }
        (0.0..=1.0).contains(&s) || (s < 0.0 && ext0) || (s > 1.0 && ext1)
    };

    if a.abs() <= 1e-12 {
        // Linear degenerate case (tangent circles): -2*b*s + c = 0.
        if b.abs() <= 1e-12 {
            return None;
        }
        let s = c / (2.0 * b);
        return if is_valid(s) { Some(s) } else { None };
    }

    let disc = b * b - a * c;
    if disc < 0.0 {
        return None;
    }
    let sqrt_disc = disc.sqrt();
    let inv_a = 1.0 / a;
    let s1 = (b + sqrt_disc) * inv_a;
    let s2 = (b - sqrt_disc) * inv_a;

    // ISO 32000-1 §8.7.4.5.4: larger valid `s` is painted on top.
    let (s_hi, s_lo) = if s1 >= s2 { (s1, s2) } else { (s2, s1) };
    if is_valid(s_hi) {
        Some(s_hi)
    } else if is_valid(s_lo) {
        Some(s_lo)
    } else {
        None
    }
}

// ============================================================================
// Shading Types 4-7: Mesh Shadings (ISO 32000-1 §8.7.4.5.5 - §8.7.4.5.8)
// ============================================================================

/// MSB-first continuous bit reader for PDF mesh shading streams.
struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            total_bits: data.len().saturating_mul(8),
        }
    }

    /// Reads `n` bits (`1..=32`) MSB-first as an unsigned `u32`, returning `None` on EOF.
    #[inline]
    fn read_bits(&mut self, n: u8) -> Option<u32> {
        let count = n as usize;
        if count == 0 || count > 32 {
            return None;
        }
        if self.bit_pos.checked_add(count)? > self.total_bits {
            return None;
        }
        let mut acc: u64 = 0;
        let mut remaining = count;
        while remaining > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_in_byte = self.bit_pos & 7;
            let avail = 8 - bit_in_byte;
            let take = remaining.min(avail);
            let shift = avail - take;
            let mask = ((1u16 << take) - 1) as u8;
            let bits = (self.data[byte_idx] >> shift) & mask;
            acc = (acc << take) | u64::from(bits);
            self.bit_pos += take;
            remaining -= take;
        }
        Some(acc as u32)
    }
}

/// Decodes a `bits`-wide unsigned integer `raw` into `[min, max]`.
#[inline]
fn decode_sample(raw: u32, bits: u8, min: f32, max: f32) -> f32 {
    let max_int = ((1u64 << bits) - 1) as f64;
    let t = f64::from(raw) / max_int;
    (f64::from(min) + t * (f64::from(max) - f64::from(min))) as f32
}

/// Validated mesh decoding parameters shared across Types 4, 5, 6, and 7.
struct MeshParams {
    bits_per_coord: u8,
    bits_per_comp: u8,
    bits_per_flag: u8,
    vertices_per_row: usize,
    n_comp: usize,
    x_range: (f32, f32),
    y_range: (f32, f32),
    c_ranges: [(f32, f32); MAX_MESH_COMPONENTS],
}

impl MeshParams {
    fn parse(
        shading_type: i64,
        doc: &Document,
        shade_dict: &Dictionary,
        color_space: &PdfColorSpace,
    ) -> Option<(Self, Option<ShadingFunctions>)> {
        let bpc_coord = dict_get(doc, shade_dict, b"BitsPerCoordinate")
            .and_then(Object::as_int_lenient)?;
        if !matches!(bpc_coord, 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32) {
            return None;
        }

        let bpc_comp = dict_get(doc, shade_dict, b"BitsPerComponent")
            .and_then(Object::as_int_lenient)?;
        if !matches!(bpc_comp, 1 | 2 | 4 | 8 | 12 | 16) {
            return None;
        }

        let bits_per_flag = if shading_type == 5 {
            0u8
        } else {
            let bpf = dict_get(doc, shade_dict, b"BitsPerFlag")
                .and_then(Object::as_int_lenient)?;
            if !matches!(bpf, 2 | 4 | 8) {
                return None;
            }
            bpf as u8
        };

        let vertices_per_row = if shading_type == 5 {
            let vpr = dict_get(doc, shade_dict, b"VerticesPerRow")
                .and_then(Object::as_int_lenient)?;
            if !(2..=MAX_VERTICES_PER_ROW as i64).contains(&vpr) {
                return None;
            }
            vpr as usize
        } else {
            0
        };

        let funcs = match shade_dict.get(b"Function").ok() {
            Some(f_obj) => Some(ShadingFunctions::parse(doc, f_obj)?),
            None => None,
        };

        let n_comp = if funcs.is_some() {
            1
        } else {
            color_space.num_components()
        };
        if n_comp == 0 || n_comp > MAX_MESH_COMPONENTS {
            return None;
        }

        let decode = dict_get(doc, shade_dict, b"Decode")
            .and_then(|o| parse_f32_array(doc, o))?;
        if decode.len() < 4 + 2 * n_comp {
            return None;
        }

        let mut c_ranges = [(0.0f32, 1.0f32); MAX_MESH_COMPONENTS];
        for (i, slot) in c_ranges.iter_mut().take(n_comp).enumerate() {
            *slot = (decode[4 + 2 * i], decode[5 + 2 * i]);
        }

        Some((
            Self {
                bits_per_coord: bpc_coord as u8,
                bits_per_comp: bpc_comp as u8,
                bits_per_flag,
                vertices_per_row,
                n_comp,
                x_range: (decode[0], decode[1]),
                y_range: (decode[2], decode[3]),
                c_ranges,
            },
            funcs,
        ))
    }

    #[inline]
    fn read_point(&self, reader: &mut BitReader<'_>) -> Option<(f32, f32)> {
        let rx = reader.read_bits(self.bits_per_coord)?;
        let ry = reader.read_bits(self.bits_per_coord)?;
        let x = decode_sample(rx, self.bits_per_coord, self.x_range.0, self.x_range.1);
        let y = decode_sample(ry, self.bits_per_coord, self.y_range.0, self.y_range.1);
        Some((x, y))
    }

    #[inline]
    fn read_color(&self, reader: &mut BitReader<'_>) -> Option<[f32; MAX_MESH_COMPONENTS]> {
        let mut comps = [0.0f32; MAX_MESH_COMPONENTS];
        for (i, slot) in comps.iter_mut().take(self.n_comp).enumerate() {
            let rc = reader.read_bits(self.bits_per_comp)?;
            let (cmin, cmax) = self.c_ranges[i];
            *slot = decode_sample(rc, self.bits_per_comp, cmin, cmax);
        }
        Some(comps)
    }

    #[inline]
    fn read_flag(&self, reader: &mut BitReader<'_>) -> Option<u8> {
        let raw = reader.read_bits(self.bits_per_flag)?;
        // ISO 32000-1 Table 81/83/84: only the least significant 2 bits are used.
        Some((raw & 0x3) as u8)
    }

    #[inline]
    fn read_vertex(&self, reader: &mut BitReader<'_>, ctm: Transform) -> Option<MeshVertex> {
        let (sx, sy) = self.read_point(reader)?;
        let comps = self.read_color(reader)?;
        Some(MeshVertex::from_shading(sx, sy, comps, ctm))
    }
}

/// A mesh vertex with device-space pixel coordinates and decoded color/parameter components.
#[derive(Clone, Copy)]
struct MeshVertex {
    x: f32,
    y: f32,
    comps: [f32; MAX_MESH_COMPONENTS],
}

impl MeshVertex {
    #[inline]
    fn from_shading(sx: f32, sy: f32, comps: [f32; MAX_MESH_COMPONENTS], ctm: Transform) -> Self {
        let mut p = Point::from_xy(sx, sy);
        ctm.map_point(&mut p);
        Self {
            x: p.x,
            y: p.y,
            comps,
        }
    }
}

/// Evaluates interpolated vertex components (or 1D function scalar) into linear sRGB `[0, 1]^3`.
enum MeshColorEval<'a> {
    Function {
        lut: ColorLut,
        t_min: f32,
        inv_span: f32,
    },
    DirectRgb,
    DirectGray,
    ColorSpace {
        cs: &'a PdfColorSpace,
        n_comp: usize,
    },
}

impl<'a> MeshColorEval<'a> {
    fn new(
        params: &MeshParams,
        funcs: Option<&ShadingFunctions>,
        color_space: &'a PdfColorSpace,
    ) -> Self {
        if let Some(f) = funcs {
            let (t_min, t_max) = params.c_ranges[0];
            let lut = ColorLut::build(f, color_space, (t_min, t_max));
            let span = t_max - t_min;
            let inv_span = if span.abs() > 1e-12 && span.is_finite() {
                1.0 / span
            } else {
                0.0
            };
            return Self::Function {
                lut,
                t_min,
                inv_span,
            };
        }
        match color_space {
            PdfColorSpace::DeviceRGB => Self::DirectRgb,
            PdfColorSpace::DeviceGray => Self::DirectGray,
            _ => Self::ColorSpace {
                cs: color_space,
                n_comp: params.n_comp,
            },
        }
    }

    #[inline]
    fn eval_bary(
        &self,
        c0: &[f32; MAX_MESH_COMPONENTS],
        c1: &[f32; MAX_MESH_COMPONENTS],
        c2: &[f32; MAX_MESH_COMPONENTS],
        w0: f32,
        w1: f32,
        w2: f32,
    ) -> [f32; 3] {
        match self {
            Self::Function {
                lut,
                t_min,
                inv_span,
            } => {
                let t = w0 * c0[0] + w1 * c1[0] + w2 * c2[0];
                let s = (t - *t_min) * *inv_span;
                lut.sample(s)
            }
            Self::DirectRgb => [
                w0 * c0[0] + w1 * c1[0] + w2 * c2[0],
                w0 * c0[1] + w1 * c1[1] + w2 * c2[1],
                w0 * c0[2] + w1 * c1[2] + w2 * c2[2],
            ],
            Self::DirectGray => {
                let g = w0 * c0[0] + w1 * c1[0] + w2 * c2[0];
                [g, g, g]
            }
            Self::ColorSpace { cs, n_comp } => {
                let mut interp = [0.0f32; MAX_MESH_COMPONENTS];
                for i in 0..*n_comp {
                    interp[i] = w0 * c0[i] + w1 * c1[i] + w2 * c2[i];
                }
                cs.to_rgb(&interp[..*n_comp])
            }
        }
    }
}

/// Output target for mesh triangle rasterization: either direct onto `pixmap` (zero allocation
/// for opaque `SourceOver`) or into a tight `bounds`-sized scratch buffer composited once
/// (preventing double-blending on overlapping triangles, `/Background`, or `alpha < 1`).
enum MeshBuffer<'a> {
    Direct {
        data: &'a mut [u8],
        pix_w: usize,
        alpha: f32,
        blend_mode: BlendMode,
        mask_info: Option<(&'a [u8], usize, usize)>,
    },
    Scratch {
        /// Tight `bounds.width() * bounds.height() * 4` buffer storing `[r_u8, g_u8, b_u8, painted]`.
        buf: Vec<u8>,
        stride: usize,
        x0: usize,
        y0: usize,
    },
}

struct GouraudRasterizer<'a> {
    target: MeshBuffer<'a>,
    bounds: PixelBounds,
    inv_ctm: InvMatrix,
    bbox: Option<ShadingBBox>,
    color_eval: MeshColorEval<'a>,
    triangles_drawn: usize,
}

impl<'a> GouraudRasterizer<'a> {
    #[inline]
    fn budget_exhausted(&self) -> bool {
        self.triangles_drawn >= MAX_MESH_TRIANGLES
    }

    fn rasterize_triangle(&mut self, v0: MeshVertex, mut v1: MeshVertex, mut v2: MeshVertex) {
        if self.triangles_drawn >= MAX_MESH_TRIANGLES {
            return;
        }
        self.triangles_drawn += 1;

        if !(v0.x.is_finite()
            && v0.y.is_finite()
            && v1.x.is_finite()
            && v1.y.is_finite()
            && v2.x.is_finite()
            && v2.y.is_finite())
        {
            return;
        }

        let x0 = f64::from(v0.x);
        let y0 = f64::from(v0.y);
        let mut x1 = f64::from(v1.x);
        let mut y1 = f64::from(v1.y);
        let mut x2 = f64::from(v2.x);
        let mut y2 = f64::from(v2.y);

        let mut area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if !area.is_finite() || area.abs() <= 1e-9 {
            return;
        }
        if area < 0.0 {
            std::mem::swap(&mut v1, &mut v2);
            std::mem::swap(&mut x1, &mut x2);
            std::mem::swap(&mut y1, &mut y2);
            area = -area;
        }

        let min_x = x0.min(x1).min(x2).floor().max(self.bounds.x0 as f64);
        let min_y = y0.min(y1).min(y2).floor().max(self.bounds.y0 as f64);
        let max_x = x0.max(x1).max(x2).ceil().min(self.bounds.x1 as f64);
        let max_y = y0.max(y1).max(y2).ceil().min(self.bounds.y1 as f64);
        if min_x >= max_x || min_y >= max_y {
            return;
        }

        let ix0 = min_x as usize;
        let iy0 = min_y as usize;
        let ix1 = max_x as usize;
        let iy1 = max_y as usize;

        let inv_area = 1.0 / area;
        // Tiny negative tolerance eliminates hairline seams along shared triangle edges.
        let neg_eps = -1e-9 * area;

        let dx0 = x2 - x1;
        let dy0 = y2 - y1;
        let dx1 = x0 - x2;
        let dy1 = y0 - y2;
        let dx2 = x1 - x0;
        let dy2 = y1 - y0;

        let start_px = ix0 as f64 + 0.5;
        for y in iy0..iy1 {
            let py = y as f64 + 0.5;
            let mut e0 = dx0 * (py - y1) - dy0 * (start_px - x1);
            let mut e1 = dx1 * (py - y2) - dy1 * (start_px - x2);
            let mut e2 = dx2 * (py - y0) - dy2 * (start_px - x0);

            for x in ix0..ix1 {
                if e0 >= neg_eps && e1 >= neg_eps && e2 >= neg_eps {
                    let bbox_ok = match self.bbox {
                        Some(b) => {
                            let (sx, sy) = self.inv_ctm.map(x as f64 + 0.5, py);
                            b.contains(sx as f32, sy as f32)
                        }
                        None => true,
                    };
                    if bbox_ok {
                        let w0 = (e0 * inv_area).clamp(0.0, 1.0) as f32;
                        let w1 = (e1 * inv_area).clamp(0.0, 1.0) as f32;
                        let w2 = (1.0 - w0 - w1).max(0.0);
                        let rgb = self
                            .color_eval
                            .eval_bary(&v0.comps, &v1.comps, &v2.comps, w0, w1, w2);

                        match &mut self.target {
                            MeshBuffer::Direct {
                                data,
                                pix_w,
                                alpha,
                                blend_mode,
                                mask_info,
                            } => {
                                let cov = mask_coverage(*mask_info, x, y);
                                if cov > 0 {
                                    let idx = (y * *pix_w + x) * 4;
                                    composite_pixel(
                                        &mut data[idx..idx + 4],
                                        rgb,
                                        *alpha,
                                        cov,
                                        *blend_mode,
                                    );
                                }
                            }
                            MeshBuffer::Scratch {
                                buf,
                                stride,
                                x0: bx0,
                                y0: by0,
                            } => {
                                let idx = ((y - *by0) * *stride + (x - *bx0)) * 4;
                                buf[idx] = unit_to_u8(rgb[0]);
                                buf[idx + 1] = unit_to_u8(rgb[1]);
                                buf[idx + 2] = unit_to_u8(rgb[2]);
                                buf[idx + 3] = 255;
                            }
                        }
                    }
                }
                e0 -= dy0;
                e1 -= dy1;
                e2 -= dy2;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_mesh(
    shading_type: i64,
    doc: &Document,
    shade_dict: &Dictionary,
    shade_stream: Option<&Stream>,
    color_space: &PdfColorSpace,
    ctm: Transform,
    inv_ctm: InvMatrix,
    bbox: Option<ShadingBBox>,
    background: Option<[f32; 3]>,
    alpha: f32,
    blend_mode: BlendMode,
    clip_mask: Option<&Mask>,
    bounds: PixelBounds,
    pixmap: &mut Pixmap,
) {
    let raw_bytes = shade_stream.and_then(|s| s.decompressed_content().ok());
    let parsed = raw_bytes
        .as_deref()
        .and_then(|bytes| MeshParams::parse(shading_type, doc, shade_dict, color_space).map(|p| (bytes, p)));

    let Some((stream_bytes, (params, funcs))) = parsed else {
        // Missing stream or malformed mesh parameters: still honor /Background if present.
        if let Some(bg) = background {
            fill_background_only(
                inv_ctm,
                bbox,
                bg,
                alpha,
                blend_mode,
                clip_mask,
                bounds,
                pixmap,
            );
        }
        return;
    };

    let color_eval = MeshColorEval::new(&params, funcs.as_ref(), color_space);
    let area = bounds.width().saturating_mul(bounds.height());
    let needs_scratch = (alpha < 1.0 - 1e-6
        || blend_mode != BlendMode::SourceOver
        || (background.is_some() && clip_mask.is_some()))
        && area <= MAX_MESH_SCRATCH_PIXELS;

    if needs_scratch {
        let bw = bounds.width();
        let bh = bounds.height();
        let mut buf = vec![0u8; bw * bh * 4];
        if let Some(bg) = background {
            let r = unit_to_u8(bg[0]);
            let g = unit_to_u8(bg[1]);
            let b = unit_to_u8(bg[2]);
            for ly in 0..bh {
                let py = (bounds.y0 + ly) as f64 + 0.5;
                let row = ly * bw;
                for lx in 0..bw {
                    if let Some(bb) = bbox {
                        let (sx, sy) = inv_ctm.map((bounds.x0 + lx) as f64 + 0.5, py);
                        if !bb.contains(sx as f32, sy as f32) {
                            continue;
                        }
                    }
                    let idx = (row + lx) * 4;
                    buf[idx] = r;
                    buf[idx + 1] = g;
                    buf[idx + 2] = b;
                    buf[idx + 3] = 255;
                }
            }
        }

        let mut rast = GouraudRasterizer {
            target: MeshBuffer::Scratch {
                buf,
                stride: bw,
                x0: bounds.x0,
                y0: bounds.y0,
            },
            bounds,
            inv_ctm,
            bbox,
            color_eval,
            triangles_drawn: 0,
        };
        dispatch_mesh(shading_type, &params, stream_bytes, ctm, &mut rast);

        if let MeshBuffer::Scratch { buf, stride, x0, y0 } = rast.target {
            let pix_w = pixmap.width() as usize;
            let mask_info = clip_mask.map(|m| (m.data(), m.width() as usize, m.height() as usize));
            let data = pixmap.data_mut();
            for ly in 0..bh {
                let y = y0 + ly;
                let dst_row = y * pix_w;
                let src_row = ly * stride;
                for lx in 0..bw {
                    let sidx = (src_row + lx) * 4;
                    if buf[sidx + 3] == 0 {
                        continue;
                    }
                    let x = x0 + lx;
                    let cov = mask_coverage(mask_info, x, y);
                    if cov == 0 {
                        continue;
                    }
                    let rgb = [
                        f32::from(buf[sidx]) / 255.0,
                        f32::from(buf[sidx + 1]) / 255.0,
                        f32::from(buf[sidx + 2]) / 255.0,
                    ];
                    let didx = (dst_row + x) * 4;
                    composite_pixel(&mut data[didx..didx + 4], rgb, alpha, cov, blend_mode);
                }
            }
        }
    } else {
        if let Some(bg) = background {
            fill_background_only(
                inv_ctm,
                bbox,
                bg,
                alpha,
                blend_mode,
                clip_mask,
                bounds,
                pixmap,
            );
        }
        let pix_w = pixmap.width() as usize;
        let mask_info = clip_mask.map(|m| (m.data(), m.width() as usize, m.height() as usize));
        let data = pixmap.data_mut();
        let mut rast = GouraudRasterizer {
            target: MeshBuffer::Direct {
                data,
                pix_w,
                alpha,
                blend_mode,
                mask_info,
            },
            bounds,
            inv_ctm,
            bbox,
            color_eval,
            triangles_drawn: 0,
        };
        dispatch_mesh(shading_type, &params, stream_bytes, ctm, &mut rast);
    }
}

fn dispatch_mesh(
    shading_type: i64,
    params: &MeshParams,
    stream_bytes: &[u8],
    ctm: Transform,
    rast: &mut GouraudRasterizer<'_>,
) {
    let mut reader = BitReader::new(stream_bytes);
    match shading_type {
        4 => decode_type4_gouraud(params, &mut reader, ctm, rast),
        5 => decode_type5_lattice(params, &mut reader, ctm, rast),
        6 => decode_type6_or_7_patches(false, params, &mut reader, ctm, rast),
        7 => decode_type6_or_7_patches(true, params, &mut reader, ctm, rast),
        _ => {}
    }
}

/// Type 4: Free-Form Gouraud-Shaded Triangle Mesh (ISO 32000-1 §8.7.4.5.5).
fn decode_type4_gouraud(
    params: &MeshParams,
    reader: &mut BitReader<'_>,
    ctm: Transform,
    rast: &mut GouraudRasterizer<'_>,
) {
    let mut prev: Option<(MeshVertex, MeshVertex, MeshVertex)> = None;

    while !rast.budget_exhausted() {
        let Some(flag) = params.read_flag(reader) else {
            break;
        };
        let Some(v) = params.read_vertex(reader, ctm) else {
            break;
        };

        match flag {
            0 => {
                // New triangle: consume 2 more flagged vertices (flags ignored per spec).
                let Some(_) = params.read_flag(reader) else {
                    break;
                };
                let Some(v1) = params.read_vertex(reader, ctm) else {
                    break;
                };
                let Some(_) = params.read_flag(reader) else {
                    break;
                };
                let Some(v2) = params.read_vertex(reader, ctm) else {
                    break;
                };
                rast.rasterize_triangle(v, v1, v2);
                prev = Some((v, v1, v2));
            }
            1 => {
                let Some((_, vb, vc)) = prev else {
                    break;
                };
                rast.rasterize_triangle(vb, vc, v);
                prev = Some((vb, vc, v));
            }
            2 => {
                let Some((va, _, vc)) = prev else {
                    break;
                };
                rast.rasterize_triangle(va, vc, v);
                prev = Some((va, vc, v));
            }
            _ => break,
        }
    }
}

/// Type 5: Lattice-Form Gouraud-Shaded Triangle Mesh (ISO 32000-1 §8.7.4.5.6).
fn decode_type5_lattice(
    params: &MeshParams,
    reader: &mut BitReader<'_>,
    ctm: Transform,
    rast: &mut GouraudRasterizer<'_>,
) {
    let m = params.vertices_per_row;
    let mut prev_row: Vec<MeshVertex> = Vec::with_capacity(m);
    let mut curr_row: Vec<MeshVertex> = Vec::with_capacity(m);

    // Read the first row.
    for _ in 0..m {
        let Some(v) = params.read_vertex(reader, ctm) else {
            return;
        };
        prev_row.push(v);
    }

    while !rast.budget_exhausted() {
        curr_row.clear();
        for _ in 0..m {
            let Some(v) = params.read_vertex(reader, ctm) else {
                return;
            };
            curr_row.push(v);
        }

        for j in 0..(m - 1) {
            if rast.budget_exhausted() {
                return;
            }
            let v00 = prev_row[j];
            let v01 = prev_row[j + 1];
            let v10 = curr_row[j];
            let v11 = curr_row[j + 1];
            rast.rasterize_triangle(v00, v01, v10);
            rast.rasterize_triangle(v01, v10, v11);
        }

        std::mem::swap(&mut prev_row, &mut curr_row);
    }
}

/// Type 6 (Coons Patch Mesh, §8.7.4.5.7) and Type 7 (Tensor-Product Patch Mesh, §8.7.4.5.8).
fn decode_type6_or_7_patches(
    is_tensor: bool,
    params: &MeshParams,
    reader: &mut BitReader<'_>,
    ctm: Transform,
    rast: &mut GouraudRasterizer<'_>,
) {
    let mut prev_pts: Option<[(f32, f32); 12]> = None;
    let mut prev_cols: Option<[[f32; MAX_MESH_COMPONENTS]; 4]> = None;
    let mut grid_buf: Vec<MeshVertex> =
        Vec::with_capacity((MAX_PATCH_SUBDIV + 1) * (MAX_PATCH_SUBDIV + 1));

    while !rast.budget_exhausted() {
        let Some(flag) = params.read_flag(reader) else {
            break;
        };

        let mut boundary = [(0.0f32, 0.0f32); 12];
        let mut interior = [(0.0f32, 0.0f32); 4];
        let mut colors = [[0.0f32; MAX_MESH_COMPONENTS]; 4];

        match flag {
            0 => {
                for slot in &mut boundary {
                    let Some(pt) = params.read_point(reader) else {
                        return;
                    };
                    *slot = pt;
                }
                if is_tensor {
                    for slot in &mut interior {
                        let Some(pt) = params.read_point(reader) else {
                            return;
                        };
                        *slot = pt;
                    }
                }
                for slot in &mut colors {
                    let Some(c) = params.read_color(reader) else {
                        return;
                    };
                    *slot = c;
                }
            }
            1..=3 => {
                let (Some(pp), Some(pc)) = (prev_pts, prev_cols) else {
                    break;
                };
                match flag {
                    1 => {
                        boundary[0] = pp[3];
                        boundary[1] = pp[4];
                        boundary[2] = pp[5];
                        boundary[3] = pp[6];
                        colors[0] = pc[1];
                        colors[1] = pc[2];
                    }
                    2 => {
                        boundary[0] = pp[6];
                        boundary[1] = pp[7];
                        boundary[2] = pp[8];
                        boundary[3] = pp[9];
                        colors[0] = pc[2];
                        colors[1] = pc[3];
                    }
                    3 => {
                        boundary[0] = pp[9];
                        boundary[1] = pp[10];
                        boundary[2] = pp[11];
                        boundary[3] = pp[0];
                        colors[0] = pc[3];
                        colors[1] = pc[0];
                    }
                    _ => unreachable!(),
                }
                for slot in &mut boundary[4..12] {
                    let Some(pt) = params.read_point(reader) else {
                        return;
                    };
                    *slot = pt;
                }
                if is_tensor {
                    for slot in &mut interior {
                        let Some(pt) = params.read_point(reader) else {
                            return;
                        };
                        *slot = pt;
                    }
                }
                let Some(c2) = params.read_color(reader) else {
                    return;
                };
                let Some(c3) = params.read_color(reader) else {
                    return;
                };
                colors[2] = c2;
                colors[3] = c3;
            }
            _ => break,
        }

        prev_pts = Some(boundary);
        prev_cols = Some(colors);

        // Assemble the 4x4 bicubic Bezier control net P[u_idx][v_idx].
        let p = &boundary;
        if !is_tensor {
            // ISO 32000-1 §8.7.4.5.8: implicit Coons interior control points.
            interior[0] = coons_interior(p[0], p[11], p[1], p[9], p[3], p[4], p[8], p[6]);
            interior[1] = coons_interior(p[3], p[2], p[4], p[0], p[6], p[11], p[7], p[9]);
            interior[2] = coons_interior(p[6], p[5], p[7], p[3], p[9], p[2], p[10], p[0]);
            interior[3] = coons_interior(p[9], p[8], p[10], p[6], p[0], p[5], p[1], p[3]);
        }

        // Control net indexed by [i (u: 0..3)][j (v: 0..3)].
        let mut net = [[(0.0f32, 0.0f32); 4]; 4];
        net[0][0] = p[0];
        net[0][1] = p[1];
        net[0][2] = p[2];
        net[0][3] = p[3];
        net[1][3] = p[4];
        net[2][3] = p[5];
        net[3][3] = p[6];
        net[3][2] = p[7];
        net[3][1] = p[8];
        net[3][0] = p[9];
        net[2][0] = p[10];
        net[1][0] = p[11];
        net[1][1] = interior[0];
        net[1][2] = interior[1];
        net[2][2] = interior[2];
        net[2][1] = interior[3];

        tessellate_bicubic_patch(&net, &colors, params.n_comp, ctm, rast, &mut grid_buf);
    }
}

/// Computes an implicit interior Coons control point from its 8 surrounding boundary points.
#[inline]
#[allow(clippy::too_many_arguments)]
fn coons_interior(
    corner: (f32, f32),
    adj_a: (f32, f32),
    adj_b: (f32, f32),
    opp_a: (f32, f32),
    opp_b: (f32, f32),
    far_a: (f32, f32),
    far_b: (f32, f32),
    diag: (f32, f32),
) -> (f32, f32) {
    let x = (-4.0 * corner.0
        + 6.0 * (adj_a.0 + adj_b.0)
        - 2.0 * (opp_a.0 + opp_b.0)
        + 3.0 * (far_a.0 + far_b.0)
        - diag.0)
        / 9.0;
    let y = (-4.0 * corner.1
        + 6.0 * (adj_a.1 + adj_b.1)
        - 2.0 * (opp_a.1 + opp_b.1)
        + 3.0 * (far_a.1 + far_b.1)
        - diag.1)
        / 9.0;
    (x, y)
}

#[inline]
fn bernstein3(t: f32) -> [f32; 4] {
    let omt = 1.0 - t;
    let omt2 = omt * omt;
    let t2 = t * t;
    [omt2 * omt, 3.0 * t * omt2, 3.0 * t2 * omt, t2 * t]
}

/// Transforms a 4x4 bicubic control net to pixel space, culls against `rast.bounds`,
/// adaptively tessellates into an `n x n` quad grid, and rasterizes `2 * n * n` Gouraud triangles.
fn tessellate_bicubic_patch(
    net_shading: &[[(f32, f32); 4]; 4],
    colors: &[[f32; MAX_MESH_COMPONENTS]; 4],
    n_comp: usize,
    ctm: Transform,
    rast: &mut GouraudRasterizer<'_>,
    grid_buf: &mut Vec<MeshVertex>,
) {
    let mut net_px = [[(0.0f32, 0.0f32); 4]; 4];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for i in 0..4 {
        for j in 0..4 {
            let (sx, sy) = net_shading[i][j];
            if !sx.is_finite() || !sy.is_finite() {
                return;
            }
            let mut p = Point::from_xy(sx, sy);
            ctm.map_point(&mut p);
            if !p.x.is_finite() || !p.y.is_finite() {
                return;
            }
            net_px[i][j] = (p.x, p.y);
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
    }

    // Convex hull culling against active pixel bounds.
    if max_x < rast.bounds.x0 as f32
        || min_x > rast.bounds.x1 as f32
        || max_y < rast.bounds.y0 as f32
        || min_y > rast.bounds.y1 as f32
    {
        return;
    }

    let max_span = (max_x - min_x).max(max_y - min_y);
    let n = if max_span <= 4.0 {
        2
    } else if max_span <= 16.0 {
        4
    } else if max_span <= 48.0 {
        8
    } else if max_span <= 128.0 {
        12
    } else {
        MAX_PATCH_SUBDIV
    };
    let side = n + 1;

    let mut basis = [[0.0f32; 4]; MAX_PATCH_SUBDIV + 1];
    let inv_n = 1.0 / n as f32;
    for (k, slot) in basis.iter_mut().take(side).enumerate() {
        *slot = bernstein3(k as f32 * inv_n);
    }

    grid_buf.clear();
    for iu in 0..side {
        let u = iu as f32 * inv_n;
        let omu = 1.0 - u;
        let bu = basis[iu];

        // Collapse u-direction once per row: curve_v[j] = sum_i bu[i] * net_px[i][j].
        let mut curve_v = [(0.0f32, 0.0f32); 4];
        for j in 0..4 {
            curve_v[j] = (
                bu[0] * net_px[0][j].0
                    + bu[1] * net_px[1][j].0
                    + bu[2] * net_px[2][j].0
                    + bu[3] * net_px[3][j].0,
                bu[0] * net_px[0][j].1
                    + bu[1] * net_px[1][j].1
                    + bu[2] * net_px[2][j].1
                    + bu[3] * net_px[3][j].1,
            );
        }

        for iv in 0..side {
            let v = iv as f32 * inv_n;
            let omv = 1.0 - v;
            let bv = basis[iv];

            let px = bv[0] * curve_v[0].0
                + bv[1] * curve_v[1].0
                + bv[2] * curve_v[2].0
                + bv[3] * curve_v[3].0;
            let py = bv[0] * curve_v[0].1
                + bv[1] * curve_v[1].1
                + bv[2] * curve_v[2].1
                + bv[3] * curve_v[3].1;

            let w00 = omu * omv;
            let w01 = omu * v;
            let w11 = u * v;
            let w10 = u * omv;
            let mut comps = [0.0f32; MAX_MESH_COMPONENTS];
            for c in 0..n_comp {
                comps[c] = w00 * colors[0][c]
                    + w01 * colors[1][c]
                    + w11 * colors[2][c]
                    + w10 * colors[3][c];
            }

            grid_buf.push(MeshVertex {
                x: px,
                y: py,
                comps,
            });
        }
    }

    for iu in 0..n {
        let row0 = iu * side;
        let row1 = (iu + 1) * side;
        for iv in 0..n {
            if rast.budget_exhausted() {
                return;
            }
            let v00 = grid_buf[row0 + iv];
            let v01 = grid_buf[row0 + iv + 1];
            let v10 = grid_buf[row1 + iv];
            let v11 = grid_buf[row1 + iv + 1];
            rast.rasterize_triangle(v00, v10, v11);
            rast.rasterize_triangle(v00, v11, v01);
        }
    }
}

// ============================================================================
// Compositing, Blend Modes & Geometry Helpers
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn fill_background_only(
    inv_ctm: InvMatrix,
    bbox: Option<ShadingBBox>,
    bg: [f32; 3],
    alpha: f32,
    blend_mode: BlendMode,
    clip_mask: Option<&Mask>,
    bounds: PixelBounds,
    pixmap: &mut Pixmap,
) {
    let pix_w = pixmap.width() as usize;
    let mask_info = clip_mask.map(|m| (m.data(), m.width() as usize, m.height() as usize));
    let data = pixmap.data_mut();

    for y in bounds.y0..bounds.y1 {
        let py = y as f64 + 0.5;
        let row_offset = y * pix_w;
        for x in bounds.x0..bounds.x1 {
            let cov = mask_coverage(mask_info, x, y);
            if cov == 0 {
                continue;
            }
            if let Some(b) = bbox {
                let px = x as f64 + 0.5;
                let (sx, sy) = inv_ctm.map(px, py);
                if !b.contains(sx as f32, sy as f32) {
                    continue;
                }
            }
            let idx = (row_offset + x) * 4;
            composite_pixel(&mut data[idx..idx + 4], bg, alpha, cov, blend_mode);
        }
    }
}

#[inline]
fn unit_to_u8(v: f32) -> u8 {
    if v.is_finite() {
        (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    } else {
        0
    }
}

#[inline]
fn mask_coverage(mask_info: Option<(&[u8], usize, usize)>, x: usize, y: usize) -> u8 {
    match mask_info {
        None => 255,
        Some((data, w, h)) => {
            if x < w && y < h {
                data.get(y * w + x).copied().unwrap_or(0)
            } else {
                0
            }
        }
    }
}

/// Premultiplied RGBA8888 compositing onto a `tiny_skia::Pixmap` pixel with PDF blend modes.
#[inline]
fn composite_pixel(
    dst: &mut [u8],
    rgb: [f32; 3],
    alpha: f32,
    mask_cov: u8,
    blend_mode: BlendMode,
) {
    let sa = alpha * (f32::from(mask_cov) / 255.0);
    if !sa.is_finite() || sa <= 0.0 {
        return;
    }
    let sr = if rgb[0].is_finite() { rgb[0].clamp(0.0, 1.0) } else { 0.0 };
    let sg = if rgb[1].is_finite() { rgb[1].clamp(0.0, 1.0) } else { 0.0 };
    let sb = if rgb[2].is_finite() { rgb[2].clamp(0.0, 1.0) } else { 0.0 };

    if blend_mode == BlendMode::SourceOver {
        if sa >= 1.0 - 1e-6 {
            dst[0] = (sr * 255.0 + 0.5) as u8;
            dst[1] = (sg * 255.0 + 0.5) as u8;
            dst[2] = (sb * 255.0 + 0.5) as u8;
            dst[3] = 255;
            return;
        }
        let sa_255 = sa * 255.0;
        let inv_sa = 1.0 - sa;
        let out_a = (sa_255 + f32::from(dst[3]) * inv_sa).clamp(0.0, 255.0);
        let out_r = (sr * sa_255 + f32::from(dst[0]) * inv_sa).clamp(0.0, out_a);
        let out_g = (sg * sa_255 + f32::from(dst[1]) * inv_sa).clamp(0.0, out_a);
        let out_b = (sb * sa_255 + f32::from(dst[2]) * inv_sa).clamp(0.0, out_a);

        let a_u8 = (out_a + 0.5).clamp(0.0, 255.0) as u8;
        dst[0] = ((out_r + 0.5).clamp(0.0, 255.0) as u8).min(a_u8);
        dst[1] = ((out_g + 0.5).clamp(0.0, 255.0) as u8).min(a_u8);
        dst[2] = ((out_b + 0.5).clamp(0.0, 255.0) as u8).min(a_u8);
        dst[3] = a_u8;
        return;
    }

    // PDF ISO 32000-1 §11.3.3 general compositing with premultiplied backdrop.
    let da = f32::from(dst[3]) / 255.0;
    let src = [sr, sg, sb];
    let dr_p = f32::from(dst[0]) / 255.0;
    let dg_p = f32::from(dst[1]) / 255.0;
    let db_p = f32::from(dst[2]) / 255.0;

    let blended = if da > 1e-6 {
        let cb = [
            (dr_p / da).clamp(0.0, 1.0),
            (dg_p / da).clamp(0.0, 1.0),
            (db_p / da).clamp(0.0, 1.0),
        ];
        apply_blend_mode(blend_mode, cb, src)
    } else {
        src
    };

    let out_a = (sa + da * (1.0 - sa)).clamp(0.0, 1.0);
    let k_src = (1.0 - da) * sa;
    let k_dst = 1.0 - sa;
    let k_bld = da * sa;

    let out_r = (k_src * src[0] + k_dst * dr_p + k_bld * blended[0]).clamp(0.0, out_a);
    let out_g = (k_src * src[1] + k_dst * dg_p + k_bld * blended[1]).clamp(0.0, out_a);
    let out_b = (k_src * src[2] + k_dst * db_p + k_bld * blended[2]).clamp(0.0, out_a);

    let a_u8 = (out_a * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    dst[0] = ((out_r * 255.0 + 0.5).clamp(0.0, 255.0) as u8).min(a_u8);
    dst[1] = ((out_g * 255.0 + 0.5).clamp(0.0, 255.0) as u8).min(a_u8);
    dst[2] = ((out_b * 255.0 + 0.5).clamp(0.0, 255.0) as u8).min(a_u8);
    dst[3] = a_u8;
}

/// Evaluates ISO 32000-1 §11.3.5 separable and non-separable blend functions `B(cb, cs)`.
#[inline]
fn apply_blend_mode(mode: BlendMode, cb: [f32; 3], cs: [f32; 3]) -> [f32; 3] {
    match mode {
        BlendMode::Multiply => [cb[0] * cs[0], cb[1] * cs[1], cb[2] * cs[2]],
        BlendMode::Screen => [
            cb[0] + cs[0] - cb[0] * cs[0],
            cb[1] + cs[1] - cb[1] * cs[1],
            cb[2] + cs[2] - cb[2] * cs[2],
        ],
        BlendMode::Darken => [cb[0].min(cs[0]), cb[1].min(cs[1]), cb[2].min(cs[2])],
        BlendMode::Lighten => [cb[0].max(cs[0]), cb[1].max(cs[1]), cb[2].max(cs[2])],
        BlendMode::Overlay => [
            hard_light_ch(cs[0], cb[0]),
            hard_light_ch(cs[1], cb[1]),
            hard_light_ch(cs[2], cb[2]),
        ],
        BlendMode::HardLight => [
            hard_light_ch(cb[0], cs[0]),
            hard_light_ch(cb[1], cs[1]),
            hard_light_ch(cb[2], cs[2]),
        ],
        BlendMode::ColorDodge => [
            color_dodge_ch(cb[0], cs[0]),
            color_dodge_ch(cb[1], cs[1]),
            color_dodge_ch(cb[2], cs[2]),
        ],
        BlendMode::ColorBurn => [
            color_burn_ch(cb[0], cs[0]),
            color_burn_ch(cb[1], cs[1]),
            color_burn_ch(cb[2], cs[2]),
        ],
        BlendMode::SoftLight => [
            soft_light_ch(cb[0], cs[0]),
            soft_light_ch(cb[1], cs[1]),
            soft_light_ch(cb[2], cs[2]),
        ],
        BlendMode::Difference => [
            (cb[0] - cs[0]).abs(),
            (cb[1] - cs[1]).abs(),
            (cb[2] - cs[2]).abs(),
        ],
        BlendMode::Exclusion => [
            cb[0] + cs[0] - 2.0 * cb[0] * cs[0],
            cb[1] + cs[1] - 2.0 * cb[1] * cs[1],
            cb[2] + cs[2] - 2.0 * cb[2] * cs[2],
        ],
        BlendMode::Hue => set_lum(set_sat(cs, sat(cb)), lum(cb)),
        BlendMode::Saturation => set_lum(set_sat(cb, sat(cs)), lum(cb)),
        BlendMode::Color => set_lum(cs, lum(cb)),
        BlendMode::Luminosity => set_lum(cb, lum(cs)),
        _ => cs,
    }
}

#[inline]
fn hard_light_ch(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        2.0 * b * s
    } else {
        1.0 - 2.0 * (1.0 - b) * (1.0 - s)
    }
}

#[inline]
fn color_dodge_ch(b: f32, s: f32) -> f32 {
    if b <= 0.0 {
        0.0
    } else if s >= 1.0 {
        1.0
    } else {
        (b / (1.0 - s)).min(1.0)
    }
}

#[inline]
fn color_burn_ch(b: f32, s: f32) -> f32 {
    if b >= 1.0 {
        1.0
    } else if s <= 0.0 {
        0.0
    } else {
        1.0 - ((1.0 - b) / s).min(1.0)
    }
}

#[inline]
fn soft_light_ch(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        b - (1.0 - 2.0 * s) * b * (1.0 - b)
    } else {
        let d = if b <= 0.25 {
            ((16.0 * b - 12.0) * b + 4.0) * b
        } else {
            b.sqrt()
        };
        b + (2.0 * s - 1.0) * (d - b)
    }
}

#[inline]
fn lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

#[inline]
fn sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

#[inline]
fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    let mut r = c[0] + d;
    let mut g = c[1] + d;
    let mut b = c[2] + d;
    let lo = r.min(g).min(b);
    let hi = r.max(g).max(b);
    if lo < 0.0 && (l - lo).abs() > 1e-6 {
        let scale = l / (l - lo);
        r = l + (r - l) * scale;
        g = l + (g - l) * scale;
        b = l + (b - l) * scale;
    }
    if hi > 1.0 && (hi - l).abs() > 1e-6 {
        let scale = (1.0 - l) / (hi - l);
        r = l + (r - l) * scale;
        g = l + (g - l) * scale;
        b = l + (b - l) * scale;
    }
    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
}

#[inline]
fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let mut idx = [0usize, 1, 2];
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    if c[idx[1]] > c[idx[2]] {
        idx.swap(1, 2);
    }
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    let mut out = [0.0f32; 3];
    let span = c[idx[2]] - c[idx[0]];
    if span > 1e-6 {
        out[idx[1]] = ((c[idx[1]] - c[idx[0]]) * s) / span;
        out[idx[2]] = s;
    }
    out
}

fn compute_screen_bounds(
    pix_w: usize,
    pix_h: usize,
    ctm: Transform,
    bbox: Option<ShadingBBox>,
) -> PixelBounds {
    let Some(b) = bbox else {
        return PixelBounds {
            x0: 0,
            y0: 0,
            x1: pix_w,
            y1: pix_h,
        };
    };

    let mut corners = [
        Point::from_xy(b.xmin, b.ymin),
        Point::from_xy(b.xmax, b.ymin),
        Point::from_xy(b.xmin, b.ymax),
        Point::from_xy(b.xmax, b.ymax),
    ];
    ctm.map_points(&mut corners);

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in corners {
        if !p.x.is_finite() || !p.y.is_finite() {
            return PixelBounds {
                x0: 0,
                y0: 0,
                x1: 0,
                y1: 0,
            };
        }
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }

    let x0 = (min_x.floor() - 1.0).clamp(0.0, pix_w as f32) as usize;
    let y0 = (min_y.floor() - 1.0).clamp(0.0, pix_h as f32) as usize;
    let x1 = (max_x.ceil() + 1.0).clamp(0.0, pix_w as f32) as usize;
    let y1 = (max_y.ceil() + 1.0).clamp(0.0, pix_h as f32) as usize;

    PixelBounds { x0, y0, x1, y1 }
}

fn intersect_bounds(a: PixelBounds, b: PixelBounds) -> PixelBounds {
    PixelBounds {
        x0: a.x0.max(b.x0),
        y0: a.y0.max(b.y0),
        x1: a.x1.min(b.x1),
        y1: a.y1.min(b.y1),
    }
}

fn parse_bbox(doc: &Document, obj: &Object) -> Option<ShadingBBox> {
    let vals = parse_f32_array(doc, obj)?;
    if vals.len() != 4 {
        return None;
    }
    let xmin = vals[0].min(vals[2]);
    let xmax = vals[0].max(vals[2]);
    let ymin = vals[1].min(vals[3]);
    let ymax = vals[1].max(vals[3]);
    if xmax <= xmin || ymax <= ymin {
        return None;
    }
    Some(ShadingBBox {
        xmin,
        ymin,
        xmax,
        ymax,
    })
}

fn parse_domain_1d(doc: &Document, shade_dict: &Dictionary) -> (f32, f32) {
    dict_get(doc, shade_dict, b"Domain")
        .and_then(|o| parse_f32_array(doc, o))
        .filter(|v| v.len() == 2)
        .map(|v| (v[0], v[1]))
        .unwrap_or((0.0, 1.0))
}

fn parse_extend(doc: &Document, shade_dict: &Dictionary) -> (bool, bool) {
    let Some(arr) = dict_get(doc, shade_dict, b"Extend").and_then(|o| o.as_array().ok()) else {
        return (false, false);
    };
    let e0 = arr
        .first()
        .and_then(|o| deref(doc, o))
        .and_then(|o| o.as_bool().ok())
        .unwrap_or(false);
    let e1 = arr
        .get(1)
        .and_then(|o| deref(doc, o))
        .and_then(|o| o.as_bool().ok())
        .unwrap_or(false);
    (e0, e1)
}

fn deref<'a>(doc: &'a Document, obj: &'a Object) -> Option<&'a Object> {
    doc.dereference(obj).ok().map(|(_, o)| o)
}

fn dict_get<'a>(doc: &'a Document, dict: &'a Dictionary, key: &[u8]) -> Option<&'a Object> {
    let val = dict.get(key).ok()?;
    deref(doc, val)
}

fn parse_f32_array(doc: &Document, obj: &Object) -> Option<Vec<f32>> {
    let arr = deref(doc, obj)?.as_array().ok()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let v = deref(doc, item)?.as_float().ok()?;
        if !v.is_finite() {
            return None;
        }
        out.push(v);
    }
    Some(out)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use tiny_skia::{Color, FillRule, PathBuilder, Rect};

    fn nums(vals: &[f32]) -> Object {
        Object::Array(vals.iter().map(|&v| Object::Real(v)).collect())
    }

    fn linear_rgb_fn(c0: [f32; 3], c1: [f32; 3]) -> Object {
        let mut f = Dictionary::new();
        f.set("FunctionType", 2i64);
        f.set("Domain", nums(&[0.0, 1.0]));
        f.set("C0", nums(&c0));
        f.set("C1", nums(&c1));
        f.set("N", Object::Real(1.0));
        Object::Dictionary(f)
    }

    fn pixel_rgba(pixmap: &Pixmap, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y * pixmap.width() + x) * 4) as usize;
        let d = pixmap.data();
        [d[idx], d[idx + 1], d[idx + 2], d[idx + 3]]
    }

    /// MSB-first bit packer for constructing mesh shading test streams.
    struct BitWriter {
        bytes: Vec<u8>,
        cur: u8,
        bits_in_cur: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                bits_in_cur: 0,
            }
        }

        fn write_bits(&mut self, val: u32, n: u8) {
            for shift in (0..n).rev() {
                let bit = ((val >> shift) & 1) as u8;
                self.cur = (self.cur << 1) | bit;
                self.bits_in_cur += 1;
                if self.bits_in_cur == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.bits_in_cur = 0;
                }
            }
        }

        fn finish(mut self) -> Vec<u8> {
            if self.bits_in_cur > 0 {
                self.cur <<= 8 - self.bits_in_cur;
                self.bytes.push(self.cur);
            }
            self.bytes
        }
    }

    #[test]
    fn axial_shading_gradient_and_extend_behavior() {
        let doc = Document::new();
        let mut shade = Dictionary::new();
        shade.set("ShadingType", 2i64);
        shade.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        // Gradient from x=10 (red) to x=30 (blue) on a 40x10 canvas
        shade.set("Coords", nums(&[10.0, 0.0, 30.0, 0.0]));
        shade.set("Function", linear_rgb_fn([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]));
        shade.set(
            "Extend",
            Object::Array(vec![Object::Boolean(false), Object::Boolean(true)]),
        );

        let mut pixmap = Pixmap::new(40, 10).unwrap();
        pixmap.fill(Color::WHITE);

        paint_shading(&doc, &shade, &[], Transform::identity(), 1.0, None, &mut pixmap).unwrap();

        // Left of x=10: Extend[0]=false -> untouched white
        assert_eq!(pixel_rgba(&pixmap, 2, 5), [255, 255, 255, 255]);
        // At x=10 (center 10.5): almost pure red
        let p_start = pixel_rgba(&pixmap, 10, 5);
        assert!(p_start[0] > 240 && p_start[1] == 0 && p_start[2] < 15);
        // Midpoint x=20 (center 20.5): ~50/50 purple
        let p_mid = pixel_rgba(&pixmap, 20, 5);
        assert!((p_mid[0] as i32 - 121).abs() <= 10);
        assert!((p_mid[2] as i32 - 134).abs() <= 10);
        // Right of x=30: Extend[1]=true -> solid blue
        assert_eq!(pixel_rgba(&pixmap, 35, 5), [0, 0, 255, 255]);
    }

    #[test]
    fn radial_shading_non_concentric_and_extend() {
        let doc = Document::new();
        let mut shade = Dictionary::new();
        shade.set("ShadingType", 3i64);
        shade.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        // Non-concentric two-circle cone: c0=(15,20,2) red -> c1=(25,20,10) green
        shade.set("Coords", nums(&[15.0, 20.0, 2.0, 25.0, 20.0, 10.0]));
        shade.set("Function", linear_rgb_fn([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]));
        shade.set(
            "Extend",
            Object::Array(vec![Object::Boolean(true), Object::Boolean(false)]),
        );

        let mut pixmap = Pixmap::new(50, 40).unwrap();
        pixmap.fill(Color::WHITE);

        paint_shading(&doc, &shade, &[], Transform::identity(), 1.0, None, &mut pixmap).unwrap();

        let p_inner = pixel_rgba(&pixmap, 15, 20);
        assert_eq!(p_inner[3], 255);
        assert_eq!(p_inner[2], 0);

        let p_outer = pixel_rgba(&pixmap, 34, 20);
        assert!(p_outer[1] > 200 && p_outer[0] < 55);

        assert_eq!(pixel_rgba(&pixmap, 48, 20), [255, 255, 255, 255]);
    }

    #[test]
    fn singular_ctm_and_clip_mask_and_bbox() {
        let doc = Document::new();
        let mut shade = Dictionary::new();
        shade.set("ShadingType", 2i64);
        shade.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        shade.set("Coords", nums(&[0.0, 0.0, 20.0, 0.0]));
        shade.set("Function", linear_rgb_fn([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]));
        shade.set("BBox", nums(&[5.0, 5.0, 15.0, 15.0]));
        shade.set("Background", nums(&[0.0, 1.0, 0.0]));

        let mut pixmap = Pixmap::new(20, 20).unwrap();
        pixmap.fill(Color::WHITE);

        // Singular CTM must safely no-op without error or panic.
        let singular = Transform::from_row(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        paint_shading(&doc, &shade, &[], singular, 1.0, None, &mut pixmap).unwrap();
        assert_eq!(pixel_rgba(&pixmap, 10, 10), [255, 255, 255, 255]);

        // Clip mask restricting to right half (x >= 10) + 50% alpha + BBox [5..15, 5..15].
        let mut mask = Mask::new(20, 20).unwrap();
        let path = PathBuilder::from_rect(Rect::from_xywh(10.0, 0.0, 10.0, 20.0).unwrap());
        mask.fill_path(&path, FillRule::Winding, false, Transform::identity());

        paint_shading(
            &doc,
            &shade,
            &[],
            Transform::identity(),
            0.5,
            Some(&mask),
            &mut pixmap,
        )
        .unwrap();

        assert_eq!(pixel_rgba(&pixmap, 7, 10), [255, 255, 255, 255]);
        assert_eq!(pixel_rgba(&pixmap, 18, 10), [255, 255, 255, 255]);
        let p_hit = pixel_rgba(&pixmap, 10, 10);
        assert!(p_hit[0] > 170 && p_hit[0] < 215 && p_hit[0] == p_hit[1] && p_hit[1] == p_hit[2]);
    }

    #[test]
    fn type1_function_based_and_type4_mesh_fallback() {
        let doc = Document::new();
        // Type 1 shading: f(x, y) = (x, y, 0) via Type 4 PS function
        let mut ps_dict = Dictionary::new();
        ps_dict.set("FunctionType", 4i64);
        ps_dict.set("Domain", nums(&[0.0, 1.0, 0.0, 1.0]));
        ps_dict.set("Range", nums(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]));
        let ps_fn = Object::Stream(Stream::new(ps_dict, b"{ 0 }".to_vec()));

        let mut shade1 = Dictionary::new();
        shade1.set("ShadingType", 1i64);
        shade1.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        shade1.set("Domain", nums(&[0.0, 1.0, 0.0, 1.0]));
        shade1.set("Matrix", nums(&[10.0, 0.0, 0.0, 10.0, 0.0, 0.0]));
        shade1.set("Function", ps_fn);

        let mut pixmap = Pixmap::new(10, 10).unwrap();
        pixmap.fill(Color::WHITE);
        paint_shading(&doc, &shade1, &[], Transform::identity(), 1.0, None, &mut pixmap).unwrap();

        let p = pixel_rgba(&pixmap, 9, 0);
        assert!(p[0] > 230 && p[1] < 25 && p[2] == 0);

        // Type 4 mesh shading without stream bytes falls back gracefully to /Background.
        let mut shade4 = Dictionary::new();
        shade4.set("ShadingType", 4i64);
        shade4.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        shade4.set("Background", nums(&[0.0, 0.0, 1.0]));
        paint_shading(&doc, &shade4, &[], Transform::identity(), 1.0, None, &mut pixmap).unwrap();
        assert_eq!(pixel_rgba(&pixmap, 5, 5), [0, 0, 255, 255]);
    }

    #[test]
    fn radial_shrinking_tangent_and_function_array_with_flipped_ctm() {
        let doc = Document::new();

        // Shrinking concentric circles: r0=12 (red) -> r1=4 (blue), Extend=[false, true].
        let mut shade = Dictionary::new();
        shade.set("ShadingType", 3i64);
        shade.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        shade.set("Coords", nums(&[20.0, 20.0, 12.0, 20.0, 20.0, 4.0]));
        shade.set("Function", linear_rgb_fn([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]));
        shade.set(
            "Extend",
            Object::Array(vec![Object::Boolean(false), Object::Boolean(true)]),
        );

        let mut pixmap = Pixmap::new(40, 40).unwrap();
        pixmap.fill(Color::WHITE);
        paint_shading(&doc, &shade, &[], Transform::identity(), 1.0, None, &mut pixmap).unwrap();

        assert_eq!(pixel_rgba(&pixmap, 20, 20), [0, 0, 255, 255]);
        assert_eq!(pixel_rgba(&pixmap, 2, 2), [255, 255, 255, 255]);

        // Tangent radial circles (dx=10, dy=0, dr=10 => a=0 linear branch)
        let mut tangent = Dictionary::new();
        tangent.set("ShadingType", 3i64);
        tangent.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        tangent.set("Coords", nums(&[10.0, 20.0, 0.0, 20.0, 20.0, 10.0]));
        tangent.set("Function", linear_rgb_fn([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]));
        let mut pix_t = Pixmap::new(40, 40).unwrap();
        pix_t.fill(Color::WHITE);
        paint_shading(&doc, &tangent, &[], Transform::identity(), 1.0, None, &mut pix_t).unwrap();
        let p_edge = pixel_rgba(&pix_t, 29, 20);
        assert!(p_edge[1] > 200 && p_edge[2] == 0);

        // Axial shading with array of 3 1D functions + flipped-Y PDF-to-pixel CTM.
        let mut f_r = Dictionary::new();
        f_r.set("FunctionType", 2i64);
        f_r.set("Domain", nums(&[0.0, 1.0]));
        f_r.set("C0", nums(&[1.0]));
        f_r.set("C1", nums(&[0.0]));
        f_r.set("N", Object::Real(1.0));
        let mut f_g = Dictionary::new();
        f_g.set("FunctionType", 2i64);
        f_g.set("Domain", nums(&[0.0, 1.0]));
        f_g.set("C0", nums(&[0.0]));
        f_g.set("C1", nums(&[1.0]));
        f_g.set("N", Object::Real(1.0));
        let mut f_b = Dictionary::new();
        f_b.set("FunctionType", 2i64);
        f_b.set("Domain", nums(&[0.0, 1.0]));
        f_b.set("C0", nums(&[0.0]));
        f_b.set("C1", nums(&[0.0]));
        f_b.set("N", Object::Real(1.0));

        let mut axial_arr = Dictionary::new();
        axial_arr.set("ShadingType", 2i64);
        axial_arr.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        axial_arr.set("Coords", nums(&[0.0, 0.0, 0.0, 10.0]));
        axial_arr.set(
            "Function",
            Object::Array(vec![
                Object::Dictionary(f_r),
                Object::Dictionary(f_g),
                Object::Dictionary(f_b),
            ]),
        );
        let ctm_flip = Transform::from_row(2.0, 0.0, 0.0, -2.0, 0.0, 20.0);
        let mut pix_f = Pixmap::new(20, 20).unwrap();
        pix_f.fill(Color::WHITE);
        paint_shading(&doc, &axial_arr, &[], ctm_flip, 1.0, None, &mut pix_f).unwrap();

        let top = pixel_rgba(&pix_f, 10, 0);
        let bot = pixel_rgba(&pix_f, 10, 19);
        assert!(top[1] > 235 && top[0] < 20);
        assert!(bot[0] > 235 && bot[1] < 20);
    }

    #[test]
    fn paint_shading_in_bounds_restricts_painting_and_applies_blend_mode() {
        let doc = Document::new();
        let mut shade = Dictionary::new();
        shade.set("ShadingType", 2i64);
        shade.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        shade.set("Coords", nums(&[0.0, 0.0, 40.0, 0.0]));
        shade.set("Function", linear_rgb_fn([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]));
        shade.set("Background", nums(&[0.0, 1.0, 0.0]));
        shade.set(
            "Extend",
            Object::Array(vec![Object::Boolean(true), Object::Boolean(true)]),
        );
        let shade_obj = Object::Dictionary(shade);

        let mut pixmap = Pixmap::new(40, 40).unwrap();
        // Cyan backdrop (0, 255, 255) to verify Multiply blend mode too.
        pixmap.fill(Color::from_rgba8(0, 255, 255, 255));

        paint_shading_in_bounds(
            &doc,
            &shade_obj,
            &[],
            Transform::identity(),
            1.0,
            BlendMode::Multiply,
            None,
            Some((10, 12, 30, 28)),
            &mut pixmap,
        )
        .unwrap();

        // Pixels outside clip_bounds remain untouched cyan.
        assert_eq!(pixel_rgba(&pixmap, 9, 20), [0, 255, 255, 255]);
        assert_eq!(pixel_rgba(&pixmap, 30, 20), [0, 255, 255, 255]);
        assert_eq!(pixel_rgba(&pixmap, 20, 11), [0, 255, 255, 255]);
        assert_eq!(pixel_rgba(&pixmap, 20, 28), [0, 255, 255, 255]);

        // Inside clip_bounds at x=20 (src ≈ (0.49, 0, 0.51)) multiplied with cyan (0, 1, 1):
        // result ≈ (0, 0, 130).
        let p_in = pixel_rgba(&pixmap, 20, 20);
        assert_eq!(p_in[0], 0);
        assert_eq!(p_in[1], 0);
        assert!((p_in[2] as i32 - 130).abs() <= 10);

        // Inverted / out-of-range clip_bounds must cleanly no-op.
        paint_shading_in_bounds(
            &doc,
            &shade_obj,
            &[],
            Transform::identity(),
            1.0,
            BlendMode::SourceOver,
            None,
            Some((30, 20, 10, 25)),
            &mut pixmap,
        )
        .unwrap();
        assert_eq!(pixel_rgba(&pixmap, 5, 5), [0, 255, 255, 255]);
    }

    #[test]
    fn type1_complex_ps_function_uses_grid_lut_and_is_fast() {
        let doc = Document::new();
        // Build a 500+ operator Type 4 PostScript function computing smooth RGB(u, v, (u+v)/2)
        // after 125 no-op `dup pop dup pop` iterations (500+ ops per call).
        let mut ps_code = String::from("{ ");
        for _ in 0..130 {
            ps_code.push_str("dup pop dup pop ");
        }
        // Stack has [u, v]. Compute [u, v, (u + v) * 0.5].
        ps_code.push_str("2 copy add 0.5 mul }");

        let mut ps_dict = Dictionary::new();
        ps_dict.set("FunctionType", 4i64);
        ps_dict.set("Domain", nums(&[0.0, 1.0, 0.0, 1.0]));
        ps_dict.set("Range", nums(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]));
        let ps_fn = Object::Stream(Stream::new(ps_dict, ps_code.into_bytes()));

        let mut shade1 = Dictionary::new();
        shade1.set("ShadingType", 1i64);
        shade1.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        shade1.set("Domain", nums(&[0.0, 1.0, 0.0, 1.0]));
        shade1.set("Matrix", nums(&[1000.0, 0.0, 0.0, 1000.0, 0.0, 0.0]));
        shade1.set("Function", ps_fn);
        let shade_obj = Object::Dictionary(shade1);

        let mut pixmap = Pixmap::new(1000, 1000).unwrap();
        pixmap.fill(Color::WHITE);

        let start = Instant::now();
        paint_shading_in_bounds(
            &doc,
            &shade_obj,
            &[],
            Transform::identity(),
            1.0,
            BlendMode::SourceOver,
            None,
            None,
            &mut pixmap,
        )
        .unwrap();
        let elapsed = start.elapsed();

        // Without grid sampling, 1,000,000 * 520 PS ops takes many seconds.
        // With 65x65 grid sampling, even unoptimized debug builds finish in a small fraction of a second,
        // and release builds finish well under 50ms.
        let budget_ms: u128 = if cfg!(debug_assertions) { 500 } else { 50 };
        assert!(
            elapsed.as_millis() < budget_ms,
            "Type 1 1000x1000 shading took {:?} (budget {}ms)",
            elapsed,
            budget_ms
        );

        // Verify smooth, accurate RGB values across the 1000x1000 surface:
        // (100, 200) -> u≈0.10, v≈0.20, b≈0.15 -> RGB ≈ (26, 51, 38)
        let p1 = pixel_rgba(&pixmap, 100, 200);
        assert!((p1[0] as i32 - 26).abs() <= 3, "p1={p1:?}");
        assert!((p1[1] as i32 - 51).abs() <= 3, "p1={p1:?}");
        assert!((p1[2] as i32 - 38).abs() <= 3, "p1={p1:?}");

        // (750, 500) -> u≈0.75, v≈0.50, b≈0.625 -> RGB ≈ (191, 128, 159)
        let p2 = pixel_rgba(&pixmap, 750, 500);
        assert!((p2[0] as i32 - 191).abs() <= 3, "p2={p2:?}");
        assert!((p2[1] as i32 - 128).abs() <= 3, "p2={p2:?}");
        assert!((p2[2] as i32 - 159).abs() <= 3, "p2={p2:?}");
    }

    #[test]
    fn type4_free_form_gouraud_strip_and_bit_packing() {
        let mut doc = Document::new();
        // Use non-byte-aligned bit widths (2-bit flag, 12-bit coords, 8-bit RGB) to test BitReader.
        // Triangle 1 (flag 0): v0=(0,0) red, v1=(40,0) green, v2=(0,40) blue
        // Triangle 2 (flag 1 -> v1, v2, v3): v3=(40,40) white -> completes [0..40]^2 square
        // Triangle 3 (flag 2 -> v1, v3, v4): v4=(60,20) yellow -> extends right to x=60
        let enc_x = |v: f32| ((v / 60.0) * 4095.0).round() as u32;
        let enc_y = |v: f32| ((v / 40.0) * 4095.0).round() as u32;
        let mut bw = BitWriter::new();
        let verts: &[(u32, f32, f32, u32, u32, u32)] = &[
            (0, 0.0, 0.0, 255, 0, 0),
            (0, 40.0, 0.0, 0, 255, 0),
            (0, 0.0, 40.0, 0, 0, 255),
            (1, 40.0, 40.0, 255, 255, 255),
            (2, 60.0, 20.0, 255, 255, 0),
        ];
        for &(f, x, y, r, g, b) in verts {
            bw.write_bits(f, 2);
            bw.write_bits(enc_x(x), 12);
            bw.write_bits(enc_y(y), 12);
            bw.write_bits(r, 8);
            bw.write_bits(g, 8);
            bw.write_bits(b, 8);
        }

        let mut dict = Dictionary::new();
        dict.set("ShadingType", 4i64);
        dict.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        dict.set("BitsPerFlag", 2i64);
        dict.set("BitsPerCoordinate", 12i64);
        dict.set("BitsPerComponent", 8i64);
        dict.set(
            "Decode",
            nums(&[0.0, 60.0, 0.0, 40.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        );
        // Store as indirect stream object to also verify Reference dereferencing.
        let shade_id = doc.add_object(Object::Stream(Stream::new(dict, bw.finish())));
        let shade_ref = Object::Reference(shade_id);

        let mut pixmap = Pixmap::new(60, 40).unwrap();
        pixmap.fill(Color::BLACK);

        paint_shading_in_bounds(
            &doc,
            &shade_ref,
            &[],
            Transform::identity(),
            1.0,
            BlendMode::SourceOver,
            None,
            None,
            &mut pixmap,
        )
        .unwrap();

        // Inside triangle 1 at (10, 10): w0=0.5, w1=0.25, w2=0.25 -> RGB ≈ (124, 67, 67)
        let p_tri1 = pixel_rgba(&pixmap, 10, 10);
        assert!((p_tri1[0] as i32 - 124).abs() <= 10, "p_tri1={p_tri1:?}");
        assert!((p_tri1[1] as i32 - 67).abs() <= 10, "p_tri1={p_tri1:?}");
        assert!((p_tri1[2] as i32 - 67).abs() <= 10, "p_tri1={p_tri1:?}");

        // Inside triangle 2 (flag=1) at (30, 30): v1=(40,0)G, v2=(0,40)B, v3=(40,40)W
        let p_tri2 = pixel_rgba(&pixmap, 30, 30);
        assert!((p_tri2[0] as i32 - 134).abs() <= 12, "p_tri2={p_tri2:?}");
        assert!((p_tri2[1] as i32 - 194).abs() <= 12, "p_tri2={p_tri2:?}");
        assert!((p_tri2[2] as i32 - 194).abs() <= 12, "p_tri2={p_tri2:?}");

        // Inside triangle 3 (flag=2) at (50, 20): v1=(40,0)G, v3=(40,40)W, v4=(60,20)Y
        // w_v1≈0.24, w_v3≈0.24, w_v4≈0.52 -> RGB ≈ (194, 255, 61)
        let p_tri3 = pixel_rgba(&pixmap, 50, 20);
        assert!((p_tri3[0] as i32 - 194).abs() <= 12, "p_tri3={p_tri3:?}");
        assert!(p_tri3[1] > 245, "p_tri3={p_tri3:?}");
        assert!((p_tri3[2] as i32 - 61).abs() <= 12, "p_tri3={p_tri3:?}");
    }

    #[test]
    fn type5_lattice_gouraud_mesh_and_function_mode() {
        let doc = Document::new();
        // 2x2 lattice grid covering [0..40, 0..40] with 1D Function mapping t in [0,1] from red to blue.
        // Row 0: (0,0, t=0), (40,0, t=1)
        // Row 1: (0,40, t=0), (40,40, t=1)
        let mut bw = BitWriter::new();
        let grid: &[(u32, u32, u32)] = &[
            (0, 0, 0),
            (255, 0, 255),
            (0, 255, 0),
            (255, 255, 255),
        ];
        for &(x, y, t) in grid {
            bw.write_bits(x, 8);
            bw.write_bits(y, 8);
            bw.write_bits(t, 8);
        }

        let mut dict = Dictionary::new();
        dict.set("ShadingType", 5i64);
        dict.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        dict.set("BitsPerCoordinate", 8i64);
        dict.set("BitsPerComponent", 8i64);
        dict.set("VerticesPerRow", 2i64);
        dict.set("Decode", nums(&[0.0, 40.0, 0.0, 40.0, 0.0, 1.0]));
        dict.set("Function", linear_rgb_fn([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]));
        let shade_obj = Object::Stream(Stream::new(dict, bw.finish()));

        let mut pixmap = Pixmap::new(40, 40).unwrap();
        pixmap.fill(Color::WHITE);

        paint_shading_in_bounds(
            &doc,
            &shade_obj,
            &[],
            Transform::identity(),
            1.0,
            BlendMode::SourceOver,
            None,
            Some((0, 0, 35, 40)),
            &mut pixmap,
        )
        .unwrap();

        // Left side (x=2) -> near red
        let p_left = pixel_rgba(&pixmap, 2, 20);
        assert!(p_left[0] > 230 && p_left[2] < 25, "p_left={p_left:?}");
        // Middle (x=20) -> ~50/50 purple
        let p_mid = pixel_rgba(&pixmap, 20, 20);
        assert!((p_mid[0] as i32 - 125).abs() <= 10, "p_mid={p_mid:?}");
        assert!((p_mid[2] as i32 - 130).abs() <= 10, "p_mid={p_mid:?}");
        // Outside clip_bounds (x=37) -> untouched white
        assert_eq!(pixel_rgba(&pixmap, 37, 20), [255, 255, 255, 255]);
    }

    #[test]
    fn type6_coons_patch_and_type7_tensor_patch_with_edge_sharing() {
        let doc = Document::new();
        let enc = |v: f32| ((v / 100.0) * 255.0).round() as u32;

        // Patch 0 (flag=0): square [0..50, 0..50] with c0=red, c1=green, c2=blue, c3=black.
        // Patch 1 (flag=1): attached to top edge of Patch 0 -> [0..50, 50..100], c2=white, c3=yellow.
        let mut bw = BitWriter::new();
        bw.write_bits(0, 8);
        let p0_pts: &[(f32, f32)] = &[
            (0.0, 0.0),
            (0.0, 17.0),
            (0.0, 33.0),
            (0.0, 50.0),
            (17.0, 50.0),
            (33.0, 50.0),
            (50.0, 50.0),
            (50.0, 33.0),
            (50.0, 17.0),
            (50.0, 0.0),
            (33.0, 0.0),
            (17.0, 0.0),
        ];
        for &(x, y) in p0_pts {
            bw.write_bits(enc(x), 8);
            bw.write_bits(enc(y), 8);
        }
        for &(r, g, b) in &[(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0)] {
            bw.write_bits(r, 8);
            bw.write_bits(g, 8);
            bw.write_bits(b, 8);
        }
        // Attached patch (flag=1)
        bw.write_bits(1, 8);
        let p1_pts: &[(f32, f32)] = &[
            (50.0, 67.0),
            (50.0, 83.0),
            (50.0, 100.0),
            (33.0, 100.0),
            (17.0, 100.0),
            (0.0, 100.0),
            (0.0, 83.0),
            (0.0, 67.0),
        ];
        for &(x, y) in p1_pts {
            bw.write_bits(enc(x), 8);
            bw.write_bits(enc(y), 8);
        }
        for &(r, g, b) in &[(255, 255, 255), (255, 255, 0)] {
            bw.write_bits(r, 8);
            bw.write_bits(g, 8);
            bw.write_bits(b, 8);
        }

        let mut dict6 = Dictionary::new();
        dict6.set("ShadingType", 6i64);
        dict6.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        dict6.set("BitsPerFlag", 8i64);
        dict6.set("BitsPerCoordinate", 8i64);
        dict6.set("BitsPerComponent", 8i64);
        dict6.set(
            "Decode",
            nums(&[0.0, 100.0, 0.0, 100.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        );
        let shade6 = Object::Stream(Stream::new(dict6, bw.finish()));

        let mut pix6 = Pixmap::new(100, 100).unwrap();
        pix6.fill(Color::WHITE);
        paint_shading_in_bounds(
            &doc,
            &shade6,
            &[],
            Transform::identity(),
            1.0,
            BlendMode::SourceOver,
            None,
            None,
            &mut pix6,
        )
        .unwrap();

        // Patch 0 center (25, 25): average of R, G, B, K = (64, 64, 64)
        let c0 = pixel_rgba(&pix6, 25, 25);
        assert!((c0[0] as i32 - 64).abs() <= 8, "c0={c0:?}");
        assert!((c0[1] as i32 - 64).abs() <= 8, "c0={c0:?}");
        assert!((c0[2] as i32 - 64).abs() <= 8, "c0={c0:?}");

        // Patch 1 center (25, 75): average of G, B, W, Y = (128, 191, 128)
        let c1 = pixel_rgba(&pix6, 25, 75);
        assert!((c1[0] as i32 - 128).abs() <= 10, "c1={c1:?}");
        assert!((c1[1] as i32 - 191).abs() <= 10, "c1={c1:?}");
        assert!((c1[2] as i32 - 128).abs() <= 10, "c1={c1:?}");

        // Uncovered region (80, 50) stays white
        assert_eq!(pixel_rgba(&pix6, 80, 50), [255, 255, 255, 255]);

        // Type 7 Tensor-Product patch with explicit interior points on [0..50, 0..50].
        let mut bw7 = BitWriter::new();
        bw7.write_bits(0, 8);
        for &(x, y) in p0_pts {
            bw7.write_bits(enc(x), 8);
            bw7.write_bits(enc(y), 8);
        }
        // 4 interior control points (P11, P12, P22, P21)
        for &(x, y) in &[(17.0, 17.0), (17.0, 33.0), (33.0, 33.0), (33.0, 17.0)] {
            bw7.write_bits(enc(x), 8);
            bw7.write_bits(enc(y), 8);
        }
        for &(r, g, b) in &[(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0)] {
            bw7.write_bits(r, 8);
            bw7.write_bits(g, 8);
            bw7.write_bits(b, 8);
        }

        let mut dict7 = Dictionary::new();
        dict7.set("ShadingType", 7i64);
        dict7.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
        dict7.set("BitsPerFlag", 8i64);
        dict7.set("BitsPerCoordinate", 8i64);
        dict7.set("BitsPerComponent", 8i64);
        dict7.set(
            "Decode",
            nums(&[0.0, 100.0, 0.0, 100.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        );
        let shade7 = Object::Stream(Stream::new(dict7, bw7.finish()));

        let mut pix7 = Pixmap::new(100, 100).unwrap();
        pix7.fill(Color::WHITE);
        paint_shading_in_bounds(
            &doc,
            &shade7,
            &[],
            Transform::identity(),
            0.5,
            BlendMode::SourceOver,
            None,
            None,
            &mut pix7,
        )
        .unwrap();

        // Center (25, 25) is (64,64,64) blended 50% over white (255,255,255) -> ~(160, 160, 160)
        let c7 = pixel_rgba(&pix7, 25, 25);
        assert!((c7[0] as i32 - 160).abs() <= 10, "c7={c7:?}");
        assert!((c7[1] as i32 - 160).abs() <= 10, "c7={c7:?}");
        assert!((c7[2] as i32 - 160).abs() <= 10, "c7={c7:?}");
    }

    #[test]
    fn malformed_mesh_streams_do_not_panic() {
        let doc = Document::new();
        let mut pixmap = Pixmap::new(20, 20).unwrap();
        pixmap.fill(Color::WHITE);

        // Zero bit-width, invalid flag, truncated stream, invalid VerticesPerRow.
        for (sh_type, bpc, comp, bpf, vpr, data) in [
            (4i64, 0i64, 8i64, 8i64, 0i64, vec![0u8; 16]),
            (4, 8, 0, 8, 0, vec![0u8; 16]),
            (4, 8, 8, 3, 0, vec![0u8; 16]),
            (4, 8, 8, 8, 0, vec![1, 2, 3]), // flag=1 with no prior triangle + truncated
            (5, 8, 8, 0, 1, vec![0u8; 16]), // VerticesPerRow < 2
            (6, 8, 8, 8, 0, vec![0, 1, 2]), // truncated Coons patch
            (7, 8, 8, 8, 0, vec![2, 0, 0]), // flag=2 with no prior Tensor patch
        ] {
            let mut d = Dictionary::new();
            d.set("ShadingType", sh_type);
            d.set("ColorSpace", Object::Name(b"DeviceRGB".to_vec()));
            d.set("BitsPerCoordinate", bpc);
            d.set("BitsPerComponent", comp);
            if sh_type != 5 {
                d.set("BitsPerFlag", bpf);
            } else {
                d.set("VerticesPerRow", vpr);
            }
            d.set("Decode", nums(&[0.0, 20.0, 0.0, 20.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]));
            let obj = Object::Stream(Stream::new(d, data));
            paint_shading_in_bounds(
                &doc,
                &obj,
                &[],
                Transform::identity(),
                1.0,
                BlendMode::SourceOver,
                None,
                None,
                &mut pixmap,
            )
            .unwrap();
        }
        assert_eq!(pixel_rgba(&pixmap, 10, 10), [255, 255, 255, 255]);
    }
}
