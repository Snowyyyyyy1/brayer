//! [INPUT]: depends on `tiny-skia`, `png`, `crate::pdf::{Document, PdfError}`, and submodules
//!          `color`, `image`, `glyph`, `shade`, `canvas`
//! [OUTPUT]: provides `RenderError`, `RenderedImage`, `RenderedPng`, `render_page_rgb`,
//!           `render_page_rgb_with_cache`, `render_page_png`, `render_page_png_with_cache`, `encode_rgb_png`, and OOM/recursion safety constants
//! [POS]: pure-Rust PDF page rasterizer (Phase B2) replacing all remaining PyMuPDF `get_pixmap`
//!        calls (preview PNG, 150 DPI layout/OCR full-page RGB, and clipped figure/region RGB)
//! [PROTOCOL]: Update this header on change, then check ../../README.md

pub mod canvas;
pub mod color;
pub mod glyph;
pub mod image;
pub mod shade;

use std::fmt;

use crate::pdf::{Document, PdfError};

// ============================================================================
// Safety Limits (OOM & Recursion Guards)
// ============================================================================

/// Maximum rendered output pixels per page/clip (~256 MB RGBA8888).
pub const MAX_RENDER_PIXELS: u64 = 64_000_000;

/// Maximum decoded image XObject / inline image pixels before allocation (~400 MB RGBA).
pub const MAX_IMAGE_PIXELS: u64 = 100_000_000;

/// Maximum nesting depth for Form XObjects, Tiling Patterns, and Type 3 CharProcs.
pub const MAX_RENDER_DEPTH: usize = 32;

/// Maximum total PDF content-stream operators executed during one page render.
pub const MAX_RENDER_OPS: usize = 2_000_000;

// ============================================================================
// Public Types
// ============================================================================

#[derive(Debug)]
pub struct RenderError(pub String);

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RenderError {}

impl From<PdfError> for RenderError {
    fn from(e: PdfError) -> Self {
        Self(format!("PDF error: {e}"))
    }
}

/// Rendered RGB888 image (contiguous HWC `u8`, `rgb.len() == width * height * 3`)
/// plus pixel-grid origin `(origin_x, origin_y)` matching MuPDF's `Pixmap.x` / `Pixmap.y`.
#[derive(Debug, Clone)]
pub struct RenderedImage {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub origin_x: i32,
    pub origin_y: i32,
}

/// Encoded PNG preview for one page along with its pixel dimensions and document page count.
#[derive(Debug, Clone)]
pub struct RenderedPng {
    pub png: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub total_pages: usize,
}

// ============================================================================
// Public Entry Points
// ============================================================================

/// Renders 0-based `page_index` of `doc` at `dpi` (optionally cropped to top-down `clip`
/// `[x0, y0, x1, y1]` in displayed page points) onto an opaque white background and returns RGB888.
pub fn render_page_rgb(
    doc: &Document,
    page_index: usize,
    dpi: f32,
    clip: Option<[f32; 4]>,
) -> Result<RenderedImage, RenderError> {
    let mut font_cache = glyph::RenderFontCache::new();
    render_page_rgb_with_cache(doc, page_index, dpi, clip, &mut font_cache)
}

/// Same as [`render_page_rgb`], reusing a caller-provided [`glyph::RenderFontCache`] across
/// pages of the same immutable `doc`.
pub fn render_page_rgb_with_cache(
    doc: &Document,
    page_index: usize,
    dpi: f32,
    clip: Option<[f32; 4]>,
    font_cache: &mut glyph::RenderFontCache,
) -> Result<RenderedImage, RenderError> {
    let (pixmap, origin_x, origin_y) =
        canvas::render_page_to_pixmap_with_cache(doc, page_index, dpi, clip, font_cache)?;
    let width = pixmap.width();
    let height = pixmap.height();
    let rgba = pixmap.data();
    let px_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| RenderError("rendered pixmap dimensions overflow".to_string()))?;
    let mut rgb = vec![0u8; px_count * 3];
    // Pixmap background is opaque white (alpha = 255), so premultiplied RGB equals straight RGB.
    for (dst, src) in rgb.chunks_exact_mut(3).zip(rgba.chunks_exact(4)) {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
    Ok(RenderedImage {
        rgb,
        width,
        height,
        origin_x,
        origin_y,
    })
}

/// Renders 0-based `page_index` of `doc` at `dpi` and encodes it as an RGB PNG for the preview UI.
pub fn render_page_png(
    doc: &Document,
    page_index: usize,
    dpi: f32,
) -> Result<RenderedPng, RenderError> {
    let mut font_cache = glyph::RenderFontCache::new();
    render_page_png_with_cache(doc, page_index, dpi, &mut font_cache)
}

/// Same as [`render_page_png`], reusing a caller-provided [`glyph::RenderFontCache`] across pages.
pub fn render_page_png_with_cache(
    doc: &Document,
    page_index: usize,
    dpi: f32,
    font_cache: &mut glyph::RenderFontCache,
) -> Result<RenderedPng, RenderError> {
    let total_pages = doc.get_pages().len();
    let rendered = render_page_rgb_with_cache(doc, page_index, dpi, None, font_cache)?;
    let png = encode_rgb_png(&rendered.rgb, rendered.width, rendered.height)?;
    Ok(RenderedPng {
        png,
        width: rendered.width,
        height: rendered.height,
        total_pages,
    })
}

/// Encodes a contiguous RGB888 buffer (`width * height * 3` bytes) as a standard PNG.
pub fn encode_rgb_png(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>, RenderError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| RenderError("PNG dimensions overflow".to_string()))?;
    if rgb.len() != expected || width == 0 || height == 0 {
        return Err(RenderError(format!(
            "invalid RGB buffer length {} for {width}x{height}",
            rgb.len()
        )));
    }
    let mut out = Vec::with_capacity(expected / 4 + 256);
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder
            .write_header()
            .map_err(|e| RenderError(format!("PNG header error: {e}")))?;
        writer
            .write_image_data(rgb)
            .map_err(|e| RenderError(format!("PNG encode error: {e}")))?;
    }
    Ok(out)
}
