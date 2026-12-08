//! [INPUT]: depends on std::collections::{HashMap, HashSet}; depends on crate::content and crate::pdf::{Dictionary, Document, Object, ObjectId, PdfError}
//! [OUTPUT]: provides PageCanvas, PathItem, PathStyle, format_num, and parse_pdf_dashes
//! [POS]: top-down pure-Rust PDF vector and text drawing layer replacing PyMuPDF Shape, draw_rect, and insert_text
//! [PROTOCOL]: Update this header on change, then check ../README.md

use std::collections::{HashMap, HashSet};
use std::io::Write;

use crate::content;
use crate::pdf::{Dictionary, Document, Object, ObjectId, PdfError};

const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
const PEN_EPS: f32 = 1e-4;

// ============================================================================
// Float validation & PDF syntax formatting
// ============================================================================

/// Formats a finite `f32` in clean PDF decimal syntax without scientific notation or `-0`.
/// Rejects `NaN` and `+/-inf` with `PdfError::Syntax` rather than silently emitting `0`.
pub fn format_num(v: f32) -> Result<String, PdfError> {
    if !v.is_finite() {
        return Err(PdfError::Syntax {
            offset: 0,
            message: format!("non-finite float in PDF content stream: {v}"),
        });
    }
    if v == 0.0 {
        return Ok("0".to_string());
    }
    // Rust's `Display` for finite `f32` always formats in shortest round-trip decimal without `e`/`E`.
    Ok(format!("{v}"))
}

fn validate_finite(v: f32, label: &str) -> Result<f32, PdfError> {
    if !v.is_finite() {
        return Err(PdfError::Syntax {
            offset: 0,
            message: format!("non-finite {label}: {v}"),
        });
    }
    Ok(if v == 0.0 { 0.0 } else { v })
}

fn validate_unit_interval(v: f32, label: &str) -> Result<f32, PdfError> {
    let finite = validate_finite(v, label)?;
    Ok(finite.clamp(0.0, 1.0))
}

fn validate_rgb(rgb: [f32; 3], label: &str) -> Result<[f32; 3], PdfError> {
    Ok([
        validate_unit_interval(rgb[0], label)?,
        validate_unit_interval(rgb[1], label)?,
        validate_unit_interval(rgb[2], label)?,
    ])
}

fn push_num(buf: &mut Vec<u8>, v: f32) -> Result<(), PdfError> {
    let formatted = format_num(v)?;
    buf.extend_from_slice(formatted.as_bytes());
    Ok(())
}

fn is_pdf_delimiter(b: u8) -> bool {
    matches!(b, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
}

fn write_pdf_name(buf: &mut Vec<u8>, name: &[u8]) {
    buf.push(b'/');
    for &b in name {
        if !(0x21..=0x7E).contains(&b) || b == b'#' || is_pdf_delimiter(b) {
            buf.push(b'#');
            buf.push(HEX_UPPER[(b >> 4) as usize]);
            buf.push(HEX_UPPER[(b & 0x0F) as usize]);
        } else {
            buf.push(b);
        }
    }
}

fn write_hex_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.push(b'<');
    for &b in bytes {
        buf.push(HEX_UPPER[(b >> 4) as usize]);
        buf.push(HEX_UPPER[(b & 0x0F) as usize]);
    }
    buf.push(b'>');
}

fn write_literal_or_hex_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    if bytes.iter().any(|&b| !(0x20..=0x7E).contains(&b)) {
        write_hex_bytes(buf, bytes);
        return;
    }
    buf.push(b'(');
    for &b in bytes {
        match b {
            b'\\' => buf.extend_from_slice(b"\\\\"),
            b'(' => buf.extend_from_slice(b"\\("),
            b')' => buf.extend_from_slice(b"\\)"),
            _ => buf.push(b),
        }
    }
    buf.push(b')');
}

/// Parses a PyMuPDF / PDF dash specification string such as `"[3 2] 0"`, `"[ 6 4 ] 2"`, or `"[ ] 0"`.
/// Returns `None` on malformed syntax, non-finite numbers, or negative dash lengths.
pub fn parse_pdf_dashes(s: &str) -> Option<(Vec<f32>, f32)> {
    let trimmed = s.trim();
    let rest = trimmed.strip_prefix('[')?;
    let (array_part, phase_part) = rest.split_once(']')?;

    let mut pattern = Vec::new();
    for token in array_part.split_whitespace() {
        let v: f32 = token.parse().ok()?;
        if !v.is_finite() || v < 0.0 {
            return None;
        }
        pattern.push(if v == 0.0 { 0.0 } else { v });
    }

    let phase_tokens: Vec<&str> = phase_part.split_whitespace().collect();
    let phase = match phase_tokens.as_slice() {
        [] => 0.0,
        [only] => {
            let p: f32 = only.parse().ok()?;
            if !p.is_finite() {
                return None;
            }
            if p == 0.0 { 0.0 } else { p }
        }
        _ => return None,
    };

    Some((pattern, phase))
}

// ============================================================================
// Public geometry and style types
// ============================================================================

/// A single geometric primitive in PyMuPDF top-down page coordinates (`y` increases downward).
#[derive(Debug, Clone, PartialEq)]
pub enum PathItem {
    /// Line segment from `p0` to `p1` (PyMuPDF `"l"`).
    Line([f32; 2], [f32; 2]),
    /// Axis-aligned rectangle `[x0, y0, x1, y1]` in top-down coordinates (PyMuPDF `"re"`).
    Rect([f32; 4]),
    /// Quadrilateral with 4 corners `[ul, ur, ll, lr]` in PyMuPDF `Quad` order (PyMuPDF `"qu"`).
    /// Drawn as a closed polygon `ul -> ur -> lr -> ll -> close`.
    Quad([[f32; 2]; 4]),
    /// Cubic Bezier curve `p1 -> p4` with control points `p2`, `p3` (PyMuPDF `"c"`).
    Bezier([f32; 2], [f32; 2], [f32; 2], [f32; 2]),
}

/// Paint and stroke attributes for `PageCanvas::draw_path`.
#[derive(Debug, Clone, PartialEq)]
pub struct PathStyle {
    /// Fill RGB color in `0.0..=1.0`.
    pub fill: Option<[f32; 3]>,
    /// Stroke RGB color in `0.0..=1.0`.
    pub stroke: Option<[f32; 3]>,
    /// Stroke width in points (`>= 0.0`; `0.0` emits hairline width).
    pub width: f32,
    /// When true, uses the even-odd winding rule (`f*` / `B*`) instead of non-zero (`f` / `B`).
    pub even_odd: bool,
    /// When true, emits `h` before painting an open subpath.
    pub close_path: bool,
    /// PDF line cap style: `0` butt, `1` round, `2` projecting square.
    pub line_cap: u8,
    /// PDF line join style: `0` miter, `1` round, `2` bevel.
    pub line_join: u8,
    /// Optional PDF dash pattern `(dash_array, phase)`.
    pub dashes: Option<(Vec<f32>, f32)>,
    /// Fill opacity in `0.0..=1.0` (default `1.0`).
    pub fill_opacity: f32,
    /// Stroke opacity in `0.0..=1.0` (default `1.0`).
    pub stroke_opacity: f32,
}

impl Default for PathStyle {
    fn default() -> Self {
        PathStyle {
            fill: None,
            stroke: None,
            width: 1.0,
            even_odd: false,
            close_path: false,
            line_cap: 0,
            line_join: 0,
            dashes: None,
            fill_opacity: 1.0,
            stroke_opacity: 1.0,
        }
    }
}

// ============================================================================
// PageCanvas
// ============================================================================

/// Pure-Rust PDF drawing canvas operating in PyMuPDF top-down page coordinates
/// (`origin = (0, 0)` at top-left of the page's CropBox/MediaBox, `y` increasing downward)
/// and emitting ISO 32000-1 bottom-up content operators (`(box.x0 + x, box.y1 - y)`).
#[derive(Debug, Clone)]
pub struct PageCanvas {
    page_box: [f32; 4],
    width: f32,
    height: f32,
    buf: Vec<u8>,
    ext_gstates: Vec<(String, f32, f32)>,
    ext_gstate_index: HashMap<(u32, u32), String>,
    uses_transparency: bool,
    used_fonts: Vec<String>,
    used_font_set: HashSet<String>,
}

impl PageCanvas {
    /// Creates a new canvas for a page of size `(width, height)` with box `[0, 0, width, height]`.
    pub fn new(width: f32, height: f32) -> Result<Self, PdfError> {
        Self::with_box([0.0, 0.0, width, height])
    }

    /// Creates a new canvas for a page whose PDF CropBox/MediaBox is `[x0, y0, x1, y1]`.
    /// Rejects non-finite bounds with `PdfError::Syntax` and non-positive dimensions with `PdfError::InvalidPage`.
    pub fn with_box(page_box: [f32; 4]) -> Result<Self, PdfError> {
        let x0 = validate_finite(page_box[0], "page box x0")?;
        let y0 = validate_finite(page_box[1], "page box y0")?;
        let x1 = validate_finite(page_box[2], "page box x1")?;
        let y1 = validate_finite(page_box[3], "page box y1")?;
        let w = validate_finite(x1 - x0, "page width")?;
        let h = validate_finite(y1 - y0, "page height")?;
        if w <= 0.0 || h <= 0.0 {
            return Err(PdfError::InvalidPage(format!(
                "page dimensions must be positive, got {w}x{h}"
            )));
        }
        Ok(PageCanvas {
            page_box: [x0, y0, x1, y1],
            width: w,
            height: h,
            buf: Vec::new(),
            ext_gstates: Vec::new(),
            ext_gstate_index: HashMap::new(),
            uses_transparency: false,
            used_fonts: Vec::new(),
            used_font_set: HashSet::new(),
        })
    }

    /// Page width in points.
    pub fn width(&self) -> f32 {
        self.width
    }

    /// Page height in points.
    pub fn height(&self) -> f32 {
        self.height
    }

    /// True if any drawing registered a transparent `/ExtGState` (`ca < 1.0` or `CA < 1.0`).
    pub fn uses_transparency(&self) -> bool {
        self.uses_transparency
    }

    /// PDF font resource names (without leading `/`) referenced by text calls, in order of first use.
    pub fn used_fonts(&self) -> &[String] {
        &self.used_fonts
    }

    /// Returns the accumulated PDF content stream bytes for inspection or testing.
    pub fn into_bytes(&self) -> &[u8] {
        &self.buf
    }

    /// Draws an axis-aligned rectangle `[x0, y0, x1, y1]` in top-down coordinates.
    pub fn draw_rect(
        &mut self,
        rect: [f32; 4],
        fill: Option<[f32; 3]>,
        stroke: Option<[f32; 3]>,
        width: f32,
        fill_opacity: f32,
        stroke_opacity: f32,
    ) -> Result<(), PdfError> {
        let style = PathStyle {
            fill,
            stroke,
            width,
            fill_opacity,
            stroke_opacity,
            ..PathStyle::default()
        };
        self.draw_path(&[PathItem::Rect(rect)], &style)
    }

    /// Draws a compound vector path wrapped in `q ... Q` with validated style and geometry.
    pub fn draw_path(&mut self, items: &[PathItem], style: &PathStyle) -> Result<(), PdfError> {
        // Validate every numeric parameter upfront so an error never mutates canvas state.
        let fill_rgb = match style.fill {
            Some(rgb) => Some(validate_rgb(rgb, "fill RGB")?),
            None => None,
        };
        let stroke_rgb = match style.stroke {
            Some(rgb) => Some(validate_rgb(rgb, "stroke RGB")?),
            None => None,
        };
        let width = validate_finite(style.width, "stroke width")?;
        if width < 0.0 {
            return Err(PdfError::Syntax {
                offset: 0,
                message: format!("negative stroke width: {width}"),
            });
        }
        let fill_opacity = validate_unit_interval(style.fill_opacity, "fill opacity")?;
        let stroke_opacity = validate_unit_interval(style.stroke_opacity, "stroke opacity")?;

        let validated_dashes = match &style.dashes {
            Some((arr, phase)) => {
                let mut clean_arr = Vec::with_capacity(arr.len());
                for &d in arr {
                    let df = validate_finite(d, "dash length")?;
                    if df < 0.0 {
                        return Err(PdfError::Syntax {
                            offset: 0,
                            message: format!("negative dash length: {df}"),
                        });
                    }
                    clean_arr.push(df);
                }
                let clean_phase = validate_finite(*phase, "dash phase")?;
                Some((clean_arr, clean_phase))
            }
            None => None,
        };

        // Pre-validate and convert all geometry into PDF bottom-up coordinates before mutating state.
        let mut geom_buf = Vec::new();
        let mut pen: Option<[f32; 2]> = None;
        let mut has_open_subpath = false;

        for item in items {
            match *item {
                PathItem::Line(p0, p1) => {
                    let a = self.to_pdf_point(p0)?;
                    let b = self.to_pdf_point(p1)?;
                    if !pen_matches(pen, a) {
                        emit_point_op(&mut geom_buf, a, b"m")?;
                    }
                    emit_point_op(&mut geom_buf, b, b"l")?;
                    pen = Some(b);
                    has_open_subpath = true;
                }
                PathItem::Bezier(p1, p2, p3, p4) => {
                    let a = self.to_pdf_point(p1)?;
                    let b = self.to_pdf_point(p2)?;
                    let c = self.to_pdf_point(p3)?;
                    let d = self.to_pdf_point(p4)?;
                    if !pen_matches(pen, a) {
                        emit_point_op(&mut geom_buf, a, b"m")?;
                    }
                    push_num(&mut geom_buf, b[0])?;
                    geom_buf.push(b' ');
                    push_num(&mut geom_buf, b[1])?;
                    geom_buf.push(b' ');
                    push_num(&mut geom_buf, c[0])?;
                    geom_buf.push(b' ');
                    push_num(&mut geom_buf, c[1])?;
                    geom_buf.push(b' ');
                    push_num(&mut geom_buf, d[0])?;
                    geom_buf.push(b' ');
                    push_num(&mut geom_buf, d[1])?;
                    geom_buf.extend_from_slice(b" c\n");
                    pen = Some(d);
                    has_open_subpath = true;
                }
                PathItem::Rect([x0, y0, x1, y1]) => {
                    let x0 = validate_finite(x0, "rect x0")?;
                    let y0 = validate_finite(y0, "rect y0")?;
                    let x1 = validate_finite(x1, "rect x1")?;
                    let y1 = validate_finite(y1, "rect y1")?;
                    let x_min = x0.min(x1);
                    let x_max = x0.max(x1);
                    let y_min = y0.min(y1);
                    let y_max = y0.max(y1);
                    let pdf_x = self.to_pdf_x(x_min)?;
                    let pdf_y = self.to_pdf_y(y_max)?;
                    let w = validate_finite(x_max - x_min, "rect width")?;
                    let h = validate_finite(y_max - y_min, "rect height")?;
                    push_num(&mut geom_buf, pdf_x)?;
                    geom_buf.push(b' ');
                    push_num(&mut geom_buf, pdf_y)?;
                    geom_buf.push(b' ');
                    push_num(&mut geom_buf, w)?;
                    geom_buf.push(b' ');
                    push_num(&mut geom_buf, h)?;
                    geom_buf.extend_from_slice(b" re\n");
                    pen = None;
                    has_open_subpath = false;
                }
                PathItem::Quad([ul, ur, ll, lr]) => {
                    // PyMuPDF Quad(ul, ur, ll, lr) boundary polygon is ul -> ur -> lr -> ll -> close.
                    let p_ul = self.to_pdf_point(ul)?;
                    let p_ur = self.to_pdf_point(ur)?;
                    let p_lr = self.to_pdf_point(lr)?;
                    let p_ll = self.to_pdf_point(ll)?;
                    emit_point_op(&mut geom_buf, p_ul, b"m")?;
                    emit_point_op(&mut geom_buf, p_ur, b"l")?;
                    emit_point_op(&mut geom_buf, p_lr, b"l")?;
                    emit_point_op(&mut geom_buf, p_ll, b"l")?;
                    geom_buf.extend_from_slice(b"h\n");
                    pen = None;
                    has_open_subpath = false;
                }
            }
        }

        if items.is_empty() || (fill_rgb.is_none() && stroke_rgb.is_none()) {
            return Ok(());
        }

        let paint_op: &[u8] = match (fill_rgb.is_some(), stroke_rgb.is_some(), style.even_odd) {
            (true, true, false) => b"B",
            (true, true, true) => b"B*",
            (true, false, false) => b"f",
            (true, false, true) => b"f*",
            (false, true, _) => b"S",
            (false, false, _) => unreachable!(),
        };

        let mut local = Vec::with_capacity(geom_buf.len() + 96);
        local.extend_from_slice(b"q\n");

        let need_gs = fill_opacity < 1.0 || stroke_opacity < 1.0;
        let gs_name = if need_gs {
            Some(self.register_ext_gstate(fill_opacity, stroke_opacity))
        } else {
            None
        };
        if let Some(ref name) = gs_name {
            write_pdf_name(&mut local, name.as_bytes());
            local.extend_from_slice(b" gs\n");
        }

        if let Some([r, g, b]) = fill_rgb {
            emit_rgb_op(&mut local, [r, g, b], b"rg")?;
        }
        if let Some([r, g, b]) = stroke_rgb {
            emit_rgb_op(&mut local, [r, g, b], b"RG")?;
            push_num(&mut local, width)?;
            local.extend_from_slice(b" w\n");
            let cap = style.line_cap.min(2);
            let join = style.line_join.min(2);
            let _ = writeln!(local, "{cap} J\n{join} j");
            if let Some((arr, phase)) = validated_dashes {
                if arr.is_empty() || arr.iter().all(|&d| d == 0.0) {
                    local.extend_from_slice(b"[] 0 d\n");
                } else {
                    local.push(b'[');
                    for (i, d) in arr.iter().enumerate() {
                        if i > 0 {
                            local.push(b' ');
                        }
                        push_num(&mut local, *d)?;
                    }
                    local.extend_from_slice(b"] ");
                    push_num(&mut local, phase)?;
                    local.extend_from_slice(b" d\n");
                }
            }
        }

        local.extend_from_slice(&geom_buf);
        if style.close_path && has_open_subpath {
            local.extend_from_slice(b"h\n");
        }
        local.extend_from_slice(paint_op);
        local.extend_from_slice(b"\nQ\n");

        self.buf.extend_from_slice(&local);
        Ok(())
    }

    /// Draws pre-encoded CID/GID bytes as a PDF hex string `<HEX> Tj` at top-down `baseline_origin`.
    /// Omits `Tr` when `render_mode == 0` and omits `rg` when `render_mode == 3`.
    pub fn draw_text_hex(
        &mut self,
        baseline_origin: [f32; 2],
        pdf_font_name: &str,
        encoded_cids: &[u8],
        size: f32,
        rgb: [f32; 3],
        render_mode: u8,
    ) -> Result<(), PdfError> {
        self.draw_text_inner(baseline_origin, pdf_font_name, encoded_cids, size, rgb, render_mode, true)
    }

    /// Draws single-byte font text (e.g. WinAnsi Standard-14 `/Helvetica`) at top-down `baseline_origin`,
    /// escaping `(`, `)`, `\` in printable ASCII literal strings and falling back to hex for non-ASCII/control bytes.
    pub fn draw_text_literal(
        &mut self,
        baseline_origin: [f32; 2],
        pdf_font_name: &str,
        bytes: &[u8],
        size: f32,
        rgb: [f32; 3],
        render_mode: u8,
    ) -> Result<(), PdfError> {
        self.draw_text_inner(baseline_origin, pdf_font_name, bytes, size, rgb, render_mode, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_text_inner(
        &mut self,
        baseline_origin: [f32; 2],
        pdf_font_name: &str,
        bytes: &[u8],
        size: f32,
        rgb: [f32; 3],
        render_mode: u8,
        force_hex: bool,
    ) -> Result<(), PdfError> {
        if pdf_font_name.is_empty() {
            return Err(PdfError::Syntax {
                offset: 0,
                message: "empty PDF font name in text draw call".to_string(),
            });
        }
        if render_mode > 7 {
            return Err(PdfError::Syntax {
                offset: 0,
                message: format!("invalid PDF text render mode: {render_mode}"),
            });
        }
        let origin = self.to_pdf_point(baseline_origin)?;
        let size = validate_finite(size, "font size")?;
        if size < 0.0 {
            return Err(PdfError::Syntax {
                offset: 0,
                message: format!("negative font size: {size}"),
            });
        }
        let rgb = validate_rgb(rgb, "text RGB")?;

        if bytes.is_empty() {
            return Ok(());
        }

        let mut local = Vec::with_capacity(bytes.len() * 2 + 64);
        local.extend_from_slice(b"q BT ");
        write_pdf_name(&mut local, pdf_font_name.as_bytes());
        local.push(b' ');
        push_num(&mut local, size)?;
        local.extend_from_slice(b" Tf ");
        if render_mode != 3 {
            push_num(&mut local, rgb[0])?;
            local.push(b' ');
            push_num(&mut local, rgb[1])?;
            local.push(b' ');
            push_num(&mut local, rgb[2])?;
            local.extend_from_slice(b" rg ");
        }
        if render_mode != 0 {
            let _ = write!(local, "{render_mode} Tr ");
        }
        local.extend_from_slice(b"1 0 0 1 ");
        push_num(&mut local, origin[0])?;
        local.push(b' ');
        push_num(&mut local, origin[1])?;
        local.extend_from_slice(b" Tm ");
        if force_hex {
            write_hex_bytes(&mut local, bytes);
        } else {
            write_literal_or_hex_bytes(&mut local, bytes);
        }
        local.extend_from_slice(b" Tj ET Q\n");

        self.record_font(pdf_font_name);
        self.buf.extend_from_slice(&local);
        Ok(())
    }

    /// Commits accumulated drawing commands and `/ExtGState` resources to `page_id` in `doc`.
    ///
    /// - Bumps PDF version to at least `1.4` when transparency is used.
    /// - Clones inherited/shared `/Resources` and `/ExtGState` dictionaries copy-on-write so shared
    ///   resources on other pages are never mutated.
    /// - Wraps non-empty existing page content in `q ... Q` before appending canvas operators.
    pub fn commit(&self, doc: &mut Document, page_id: ObjectId) -> Result<(), PdfError> {
        // Verify page exists as a dictionary before mutating document state.
        let _ = doc.get_dictionary(page_id)?;

        if self.buf.is_empty() && self.ext_gstates.is_empty() {
            return Ok(());
        }

        if self.uses_transparency {
            doc.ensure_min_version(1, 4);
        }

        let mut remap: HashMap<Vec<u8>, Vec<u8>> = HashMap::new();
        if !self.ext_gstates.is_empty() {
            // Nearest-ancestor `/Resources` copy-on-write (never mutate indirect shared dicts).
            let mut res_dict = match doc.get_inheritable(page_id, b"Resources") {
                Some(obj) => match doc.dereference(obj)? {
                    (_, Object::Dictionary(d)) => d.clone(),
                    (_, Object::Null) => Dictionary::new(),
                    _ => return Err(PdfError::TypeMismatch("Dictionary")),
                },
                None => Dictionary::new(),
            };

            let mut ext_dict = match res_dict.get(b"ExtGState").ok() {
                Some(obj) => match doc.dereference(obj)? {
                    (_, Object::Dictionary(d)) => d.clone(),
                    (_, Object::Null) => Dictionary::new(),
                    _ => return Err(PdfError::TypeMismatch("Dictionary")),
                },
                None => Dictionary::new(),
            };

            let owned_names: HashSet<&[u8]> = self.ext_gstates.iter().map(|(n, _, _)| n.as_bytes()).collect();
            let mut fallback_serial = 0usize;

            for (name, fill_alpha, stroke_alpha) in &self.ext_gstates {
                let final_name = if !ext_dict.has(name.as_bytes()) {
                    name.clone()
                } else {
                    loop {
                        let candidate = format!("P2ZGS{fallback_serial}");
                        fallback_serial += 1;
                        if !ext_dict.has(candidate.as_bytes()) && !owned_names.contains(candidate.as_bytes()) {
                            remap.insert(name.as_bytes().to_vec(), candidate.as_bytes().to_vec());
                            break candidate;
                        }
                    }
                };

                let mut gs = Dictionary::new();
                gs.set("Type", Object::Name(b"ExtGState".to_vec()));
                gs.set("ca", Object::Real(*fill_alpha));
                gs.set("CA", Object::Real(*stroke_alpha));
                let gs_id = doc.add_object(gs);
                ext_dict.set(final_name.into_bytes(), Object::Reference(gs_id));
            }

            res_dict.set("ExtGState", Object::Dictionary(ext_dict));
            let page_dict = doc.get_dictionary_mut(page_id)?;
            page_dict.set("Resources", Object::Dictionary(res_dict));
            doc.bump_epoch();
        }

        let canvas_bytes = if remap.is_empty() {
            self.buf.clone()
        } else {
            remap_gs_names(&self.buf, &remap)
        };

        let existing = doc.get_page_content(page_id);
        let merged = if existing.iter().all(|b| b.is_ascii_whitespace()) {
            canvas_bytes
        } else {
            // Balance any stray Q / unclosed q in pre-existing content (matching PyMuPDF wrap_contents)
            // so residual CTM or graphics state cannot corrupt appended canvas operators.
            let mut depth: i64 = 0;
            let mut min_depth: i64 = 0;
            for op in content::parse(&existing) {
                if op.name == "q" {
                    depth += 1;
                } else if op.name == "Q" {
                    depth -= 1;
                    if depth < min_depth {
                        min_depth = depth;
                    }
                }
            }
            let lead_q = ((-min_depth).max(0) as usize).min(256) + 1;
            let trail_q = (lead_q as i64 + depth).clamp(0, 512) as usize;
            let mut out = Vec::with_capacity(existing.len() + canvas_bytes.len() + (lead_q + trail_q) * 2 + 2);
            for _ in 0..lead_q {
                out.extend_from_slice(b"q\n");
            }
            out.extend_from_slice(&existing);
            if !existing.ends_with(b"\n") {
                out.push(b'\n');
            }
            for _ in 0..trail_q {
                out.extend_from_slice(b"Q\n");
            }
            out.extend_from_slice(&canvas_bytes);
            out
        };

        doc.change_page_content(page_id, merged)
    }

    // ------------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------------

    fn to_pdf_x(&self, x: f32) -> Result<f32, PdfError> {
        let x = validate_finite(x, "x coordinate")?;
        validate_finite(self.page_box[0] + x, "PDF x coordinate")
    }

    fn to_pdf_y(&self, y: f32) -> Result<f32, PdfError> {
        let y = validate_finite(y, "y coordinate")?;
        validate_finite(self.page_box[3] - y, "PDF y coordinate")
    }

    fn to_pdf_point(&self, pt: [f32; 2]) -> Result<[f32; 2], PdfError> {
        let pdf_x = self.to_pdf_x(pt[0])?;
        let pdf_y = self.to_pdf_y(pt[1])?;
        Ok([pdf_x, pdf_y])
    }

    fn register_ext_gstate(&mut self, fill_opacity: f32, stroke_opacity: f32) -> String {
        let key = (normalize_zero_bits(fill_opacity), normalize_zero_bits(stroke_opacity));
        if let Some(existing) = self.ext_gstate_index.get(&key) {
            return existing.clone();
        }
        let name = format!("GS{}", self.ext_gstates.len());
        self.ext_gstates.push((name.clone(), fill_opacity, stroke_opacity));
        self.ext_gstate_index.insert(key, name.clone());
        self.uses_transparency = true;
        name
    }

    fn record_font(&mut self, name: &str) {
        if !self.used_font_set.contains(name) {
            self.used_font_set.insert(name.to_string());
            self.used_fonts.push(name.to_string());
        }
    }
}

fn normalize_zero_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn pen_matches(pen: Option<[f32; 2]>, target: [f32; 2]) -> bool {
    match pen {
        Some(p) => (p[0] - target[0]).abs() <= PEN_EPS && (p[1] - target[1]).abs() <= PEN_EPS,
        None => false,
    }
}

fn emit_point_op(buf: &mut Vec<u8>, pt: [f32; 2], op: &[u8]) -> Result<(), PdfError> {
    push_num(buf, pt[0])?;
    buf.push(b' ');
    push_num(buf, pt[1])?;
    buf.push(b' ');
    buf.extend_from_slice(op);
    buf.push(b'\n');
    Ok(())
}

fn emit_rgb_op(buf: &mut Vec<u8>, rgb: [f32; 3], op: &[u8]) -> Result<(), PdfError> {
    push_num(buf, rgb[0])?;
    buf.push(b' ');
    push_num(buf, rgb[1])?;
    buf.push(b' ');
    push_num(buf, rgb[2])?;
    buf.push(b' ');
    buf.extend_from_slice(op);
    buf.push(b'\n');
    Ok(())
}

fn remap_gs_names(buf: &[u8], remap: &HashMap<Vec<u8>, Vec<u8>>) -> Vec<u8> {
    let ops = content::parse(buf);
    let mut edits = Vec::new();
    for op in ops {
        if op.name == "gs"
            && let Some(content::Arg::Name(old_name)) = op.args.first()
            && let Some(new_name) = remap.get(old_name)
        {
            let mut replacement = Vec::with_capacity(new_name.len() + 4);
            write_pdf_name(&mut replacement, new_name);
            replacement.extend_from_slice(b" gs");
            edits.push((op.span, replacement));
        }
    }
    if edits.is_empty() {
        buf.to_vec()
    } else {
        content::apply(buf, edits)
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::{DrawItem, drawings};
    use crate::interp::Tracer;
    use crate::pdf::Stream;

    /// Adds a blank `/Type /Page` to `doc` (root `/Pages` is object `(1, 0)` from `Document::new()`).
    fn add_blank_page(doc: &mut Document, width: f32, height: f32) -> ObjectId {
        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference((1, 0)));
        page.set(
            "MediaBox",
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(0),
                Object::Real(width),
                Object::Real(height),
            ]),
        );
        let page_id = doc.add_object(page);

        let pages_dict = doc.get_dictionary_mut((1, 0)).expect("root /Pages");
        let count = pages_dict.get_int(b"Count").unwrap_or(0) + 1;
        if let Ok(Object::Array(kids)) = pages_dict.get_mut(b"Kids") {
            kids.push(Object::Reference(page_id));
        }
        pages_dict.set("Count", count);
        doc.bump_epoch();
        page_id
    }

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-3
    }

    fn approx_rgb(a: Option<[f32; 3]>, b: [f32; 3]) -> bool {
        match a {
            Some(c) => approx(c[0], b[0]) && approx(c[1], b[1]) && approx(c[2], b[2]),
            None => false,
        }
    }

    #[test]
    fn format_num_rejects_non_finite_and_avoids_scientific_notation() {
        assert_eq!(format_num(0.0).unwrap(), "0");
        assert_eq!(format_num(-0.0).unwrap(), "0");
        assert_eq!(format_num(12.0).unwrap(), "12");
        assert_eq!(format_num(-3.5).unwrap(), "-3.5");

        for tiny_or_huge in [1e-12f32, -1e-20f32, 1e12f32, 1e20f32] {
            let s = format_num(tiny_or_huge).unwrap();
            assert!(!s.contains('e') && !s.contains('E'), "scientific notation emitted: {s}");
        }

        assert!(matches!(format_num(f32::NAN), Err(PdfError::Syntax { .. })));
        assert!(matches!(format_num(f32::INFINITY), Err(PdfError::Syntax { .. })));
        assert!(matches!(format_num(f32::NEG_INFINITY), Err(PdfError::Syntax { .. })));
    }

    #[test]
    fn parse_pdf_dashes_handles_pymupdf_formats_and_rejects_invalid() {
        assert_eq!(parse_pdf_dashes("[3 2] 0"), Some((vec![3.0, 2.0], 0.0)));
        assert_eq!(parse_pdf_dashes("[ 6 4 ] 2"), Some((vec![6.0, 4.0], 2.0)));
        assert_eq!(parse_pdf_dashes("[ ] 0"), Some((vec![], 0.0)));
        assert_eq!(parse_pdf_dashes("[] 0"), Some((vec![], 0.0)));
        assert_eq!(parse_pdf_dashes("  [1.5 0.5] 0.25  "), Some((vec![1.5, 0.5], 0.25)));
        assert_eq!(parse_pdf_dashes("[3 2]"), Some((vec![3.0, 2.0], 0.0)));

        assert_eq!(parse_pdf_dashes(""), None);
        assert_eq!(parse_pdf_dashes("solid"), None);
        assert_eq!(parse_pdf_dashes("[NaN 2] 0"), None);
        assert_eq!(parse_pdf_dashes("[inf 2] 0"), None);
        assert_eq!(parse_pdf_dashes("[3 -1] 0"), None);
        assert_eq!(parse_pdf_dashes("[3 2] inf"), None);
        assert_eq!(parse_pdf_dashes("[3 2] 0 extra"), None);
    }

    #[test]
    fn canvas_new_validates_dimensions() {
        assert!(matches!(PageCanvas::new(f32::NAN, 792.0), Err(PdfError::Syntax { .. })));
        assert!(matches!(PageCanvas::new(612.0, f32::INFINITY), Err(PdfError::Syntax { .. })));
        assert!(matches!(PageCanvas::new(0.0, 792.0), Err(PdfError::InvalidPage(_))));
        assert!(matches!(PageCanvas::new(612.0, -10.0), Err(PdfError::InvalidPage(_))));
        let c = PageCanvas::new(612.0, 792.0).unwrap();
        assert_eq!(c.width(), 612.0);
        assert_eq!(c.height(), 792.0);
    }

    #[test]
    fn draw_rect_emits_top_down_converted_re_and_validates_floats() {
        let mut c = PageCanvas::new(612.0, 792.0).unwrap();
        c.draw_rect([10.0, 20.0, 110.0, 70.0], Some([1.0, 0.5, 0.0]), None, 0.0, 1.0, 1.0)
            .unwrap();
        let text = std::str::from_utf8(c.into_bytes()).unwrap();
        assert!(text.contains("1 0.5 0 rg\n"), "got:\n{text}");
        assert!(text.contains("10 722 100 50 re\n"), "got:\n{text}");
        assert!(text.contains("\nf\nQ\n"), "got:\n{text}");
        assert!(!c.uses_transparency());

        // Non-finite inputs must return Err(PdfError::Syntax) and leave buffer untouched.
        let before = c.into_bytes().to_vec();
        assert!(matches!(
            c.draw_rect([f32::NAN, 0.0, 10.0, 10.0], Some([0.0, 0.0, 0.0]), None, 0.0, 1.0, 1.0),
            Err(PdfError::Syntax { .. })
        ));
        assert!(matches!(
            c.draw_rect([0.0, 0.0, 10.0, 10.0], Some([f32::INFINITY, 0.0, 0.0]), None, 0.0, 1.0, 1.0),
            Err(PdfError::Syntax { .. })
        ));
        assert!(matches!(
            c.draw_rect([0.0, 0.0, 10.0, 10.0], None, Some([0.0, 0.0, 0.0]), f32::NAN, 1.0, 1.0),
            Err(PdfError::Syntax { .. })
        ));
        assert!(matches!(
            c.draw_rect([0.0, 0.0, 10.0, 10.0], Some([0.0, 0.0, 0.0]), None, 0.0, f32::NEG_INFINITY, 1.0),
            Err(PdfError::Syntax { .. })
        ));
        assert!(matches!(
            c.draw_rect([0.0, 0.0, 10.0, 10.0], None, Some([0.0, 0.0, 0.0]), -1.0, 1.0, 1.0),
            Err(PdfError::Syntax { .. })
        ));
        assert_eq!(c.into_bytes(), before.as_slice());
        assert!(!c.uses_transparency());
    }

    #[test]
    fn draw_path_covers_all_items_contiguity_dashes_even_odd_close_and_gs_dedup() {
        let mut c = PageCanvas::new(200.0, 300.0).unwrap();

        // Contiguous lines + bezier, close_path + even_odd + fill+stroke + dashes + opacity.
        let style1 = PathStyle {
            fill: Some([0.2, 0.4, 0.6]),
            stroke: Some([0.8, 0.1, 0.2]),
            width: 2.0,
            even_odd: true,
            close_path: true,
            line_cap: 1,
            line_join: 2,
            dashes: parse_pdf_dashes("[4 2] 1"),
            fill_opacity: 0.5,
            stroke_opacity: 0.75,
        };
        c.draw_path(
            &[
                PathItem::Line([10.0, 20.0], [50.0, 20.0]),
                PathItem::Line([50.0, 20.0], [50.0, 60.0]),
                PathItem::Bezier([50.0, 60.0], [40.0, 80.0], [20.0, 80.0], [10.0, 60.0]),
            ],
            &style1,
        )
        .unwrap();

        // Second draw with IDENTICAL opacities must reuse /GS0.
        let style2 = PathStyle {
            fill: Some([0.1, 0.9, 0.3]),
            fill_opacity: 0.5,
            stroke_opacity: 0.75,
            even_odd: true,
            ..PathStyle::default()
        };
        c.draw_path(
            &[PathItem::Quad([[10.0, 100.0], [60.0, 110.0], [5.0, 150.0], [55.0, 160.0]])],
            &style2,
        )
        .unwrap();

        // Third draw with DIFFERENT opacity must allocate /GS1.
        let style3 = PathStyle {
            stroke: Some([0.0, 0.0, 0.0]),
            width: 1.5,
            stroke_opacity: 0.25,
            ..PathStyle::default()
        };
        c.draw_path(&[PathItem::Rect([100.0, 10.0, 150.0, 40.0])], &style3).unwrap();

        let text = std::str::from_utf8(c.into_bytes()).unwrap();
        assert!(c.uses_transparency());
        assert_eq!(c.ext_gstates.len(), 2);
        assert_eq!(text.matches("/GS0 gs").count(), 2, "expected GS0 reused:\n{text}");
        assert_eq!(text.matches("/GS1 gs").count(), 1, "expected GS1 created:\n{text}");

        // Verify contiguity: only ONE `m` for the 3-segment first path, and `h` + `B*`.
        assert!(text.contains("10 280 m\n50 280 l\n50 240 l\n40 220 20 220 10 240 c\nh\nB*\n"), "got:\n{text}");
        assert!(text.contains("2 w\n1 J\n2 j\n[4 2] 1 d\n"), "got:\n{text}");

        // Verify Quad emits ul -> ur -> lr -> ll -> h and f*.
        assert!(text.contains("10 200 m\n60 190 l\n55 140 l\n5 150 l\nh\nf*\n"), "got:\n{text}");

        // Verify Rect stroke emits S.
        assert!(text.contains("100 260 50 30 re\nS\n"), "got:\n{text}");

        // Adversarial: NaN in later path item must NOT leak a new ExtGState or partial bytes.
        let before_bytes = c.into_bytes().len();
        let before_gs = c.ext_gstates.len();
        let bad_style = PathStyle {
            fill: Some([1.0, 0.0, 0.0]),
            fill_opacity: 0.123,
            ..PathStyle::default()
        };
        let err = c.draw_path(
            &[
                PathItem::Line([0.0, 0.0], [10.0, 10.0]),
                PathItem::Bezier([10.0, 10.0], [20.0, f32::NAN], [30.0, 30.0], [40.0, 40.0]),
            ],
            &bad_style,
        );
        assert!(matches!(err, Err(PdfError::Syntax { .. })));
        assert_eq!(c.into_bytes().len(), before_bytes);
        assert_eq!(c.ext_gstates.len(), before_gs);
    }

    #[test]
    fn draw_text_hex_and_literal_format_and_escape_correctly() {
        let mut c = PageCanvas::new(612.0, 792.0).unwrap();

        // Render mode 0: omit Tr, include rg.
        c.draw_text_hex([72.0, 100.0], "F0", &[0x00, 0x2A, 0x1F, 0x05], 12.0, [0.1, 0.2, 0.3], 0)
            .unwrap();
        // Render mode 3 (invisible OCR source layer): omit rg, include 3 Tr; escape (), \.
        c.draw_text_literal([72.0, 120.0], "Helvetica", b"a(b)c\\d", 10.5, [0.0, 0.0, 0.0], 3)
            .unwrap();
        // Non-ASCII bytes in literal call fall back to hex.
        c.draw_text_literal([72.0, 140.0], "Helvetica", b"caf\xE9", 10.0, [0.0, 0.0, 0.0], 0)
            .unwrap();
        // Render mode 2: include both rg and 2 Tr.
        c.draw_text_hex([72.0, 160.0], "F0", &[0x00, 0x01], 14.0, [1.0, 0.0, 0.0], 2)
            .unwrap();

        let text = std::str::from_utf8(c.into_bytes()).unwrap();
        assert!(
            text.contains("q BT /F0 12 Tf 0.1 0.2 0.3 rg 1 0 0 1 72 692 Tm <002A1F05> Tj ET Q\n"),
            "got:\n{text}"
        );
        assert!(
            text.contains("q BT /Helvetica 10.5 Tf 3 Tr 1 0 0 1 72 672 Tm (a\\(b\\)c\\\\d) Tj ET Q\n"),
            "got:\n{text}"
        );
        assert!(
            text.contains("q BT /Helvetica 10 Tf 0 0 0 rg 1 0 0 1 72 652 Tm <636166E9> Tj ET Q\n"),
            "got:\n{text}"
        );
        assert!(
            text.contains("q BT /F0 14 Tf 1 0 0 rg 2 Tr 1 0 0 1 72 632 Tm <0001> Tj ET Q\n"),
            "got:\n{text}"
        );
        assert_eq!(c.used_fonts(), &["F0".to_string(), "Helvetica".to_string()]);

        // Reject invalid inputs cleanly.
        assert!(matches!(
            c.draw_text_hex([f32::NAN, 10.0], "F0", &[0x00, 0x01], 12.0, [0.0; 3], 0),
            Err(PdfError::Syntax { .. })
        ));
        assert!(matches!(
            c.draw_text_hex([10.0, 10.0], "F0", &[0x00, 0x01], f32::INFINITY, [0.0; 3], 0),
            Err(PdfError::Syntax { .. })
        ));
        assert!(matches!(
            c.draw_text_literal([10.0, 10.0], "", b"hi", 12.0, [0.0; 3], 0),
            Err(PdfError::Syntax { .. })
        ));
        assert!(matches!(
            c.draw_text_literal([10.0, 10.0], "Helvetica", b"hi", 12.0, [0.0; 3], 8),
            Err(PdfError::Syntax { .. })
        ));
    }

    #[test]
    fn commit_copy_on_write_preserves_shared_resources_and_handles_gs_collision() {
        let mut doc = Document::new();
        let page1 = add_blank_page(&mut doc, 300.0, 400.0);
        let page2 = add_blank_page(&mut doc, 300.0, 400.0);

        // Shared indirect /Resources and /ExtGState containing an existing /GS0.
        let mut existing_gs = Dictionary::new();
        existing_gs.set("Type", Object::Name(b"ExtGState".to_vec()));
        existing_gs.set("ca", Object::Real(0.2));
        existing_gs.set("CA", Object::Real(0.2));
        let existing_gs_id = doc.add_object(existing_gs);

        let mut shared_ext = Dictionary::new();
        shared_ext.set("GS0", Object::Reference(existing_gs_id));
        let shared_ext_id = doc.add_object(shared_ext);

        let mut shared_res = Dictionary::new();
        shared_res.set("ExtGState", Object::Reference(shared_ext_id));
        let shared_res_id = doc.add_object(shared_res);

        doc.get_dictionary_mut(page1)
            .unwrap()
            .set("Resources", Object::Reference(shared_res_id));
        doc.get_dictionary_mut(page2)
            .unwrap()
            .set("Resources", Object::Reference(shared_res_id));

        // Existing content on page1 uses /GS0 (alpha 0.2) and transforms CTM.
        doc.change_page_content(page1, b"1 0 0 1 0 0 cm /GS0 gs 0 0 0 rg 10 350 20 20 re f\n".to_vec())
            .unwrap();

        // Commit a transparent rect on page1 (canvas internally calls it /GS0 with alpha 0.8).
        let mut canvas = PageCanvas::new(300.0, 400.0).unwrap();
        canvas
            .draw_rect([50.0, 60.0, 150.0, 100.0], Some([1.0, 0.0, 0.0]), None, 0.0, 0.8, 1.0)
            .unwrap();
        canvas.commit(&mut doc, page1).unwrap();

        // Shared indirect /ExtGState (still referenced by page2) MUST be completely untouched.
        let shared_ext_after = doc.get_dictionary(shared_ext_id).unwrap();
        assert_eq!(shared_ext_after.len(), 1);
        assert_eq!(shared_ext_after.get(b"GS0").unwrap(), &Object::Reference(existing_gs_id));

        // Page 1 must read back BOTH drawings with their own distinct opacities (0.2 and 0.8).
        let bytes = doc.save_to_bytes().unwrap();
        let reloaded = Document::load_mem(&bytes).unwrap();
        let p1_id = reloaded.get_pages()[&1];
        let trace = Tracer::new(&reloaded).page(p1_id);
        let d = drawings(&trace.events, [0.0, 0.0, 300.0, 400.0]);
        assert_eq!(d.len(), 2);
        assert!(approx(d[0].fill_opacity.unwrap(), 0.2));
        assert!(approx(d[1].fill_opacity.unwrap(), 0.8));
        assert!(approx(d[1].rect[0], 50.0) && approx(d[1].rect[1], 60.0));
        assert!(approx(d[1].rect[2], 150.0) && approx(d[1].rect[3], 100.0));
    }

    #[test]
    fn roundtrip_save_reload_tracer_and_drawings() {
        let mut doc = Document::new();
        // Force initial version 1.3 to verify transparency bumps it to >= 1.4.
        doc.version = "1.3".to_string();
        let page_id = add_blank_page(&mut doc, 612.0, 792.0);

        // Register a minimal Type0 /Identity-H font (/F0) with /ToUnicode and a Standard-14 /Helvetica (/F1).
        let tounicode_cmap = b"/CIDInit /ProcSet findresource begin\n\
            12 dict begin\n\
            begincmap\n\
            /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
            /CMapName /TestUCS def\n\
            /CMapType 2 def\n\
            1 begincodespacerange\n\
            <0000> <FFFF>\n\
            endcodespacerange\n\
            2 beginbfchar\n\
            <0001> <4E2D>\n\
            <0002> <6587>\n\
            endbfchar\n\
            endcmap\n\
            CMapName currentdict /CMap defineresource pop\n\
            end\n\
            end\n";
        let cmap_id = doc.add_object(Stream::new(Dictionary::new(), tounicode_cmap.to_vec()));

        let mut cid_font = Dictionary::new();
        cid_font.set("Type", Object::Name(b"Font".to_vec()));
        cid_font.set("Subtype", Object::Name(b"CIDFontType2".to_vec()));
        cid_font.set("BaseFont", Object::Name(b"TestCJK".to_vec()));
        cid_font.set("DW", 1000i64);
        let cid_font_id = doc.add_object(cid_font);

        let mut type0 = Dictionary::new();
        type0.set("Type", Object::Name(b"Font".to_vec()));
        type0.set("Subtype", Object::Name(b"Type0".to_vec()));
        type0.set("BaseFont", Object::Name(b"TestCJK".to_vec()));
        type0.set("Encoding", Object::Name(b"Identity-H".to_vec()));
        type0.set("DescendantFonts", Object::Array(vec![Object::Reference(cid_font_id)]));
        type0.set("ToUnicode", Object::Reference(cmap_id));
        let type0_id = doc.add_object(type0);

        let mut helv = Dictionary::new();
        helv.set("Type", Object::Name(b"Font".to_vec()));
        helv.set("Subtype", Object::Name(b"Type1".to_vec()));
        helv.set("BaseFont", Object::Name(b"Helvetica".to_vec()));
        helv.set("Encoding", Object::Name(b"WinAnsiEncoding".to_vec()));
        let helv_id = doc.add_object(helv);

        let mut fonts = Dictionary::new();
        fonts.set("F0", Object::Reference(type0_id));
        fonts.set("F1", Object::Reference(helv_id));
        let mut resources = Dictionary::new();
        resources.set("Font", Object::Dictionary(fonts));
        doc.get_dictionary_mut(page_id)
            .unwrap()
            .set("Resources", Object::Dictionary(resources));

        let mut canvas = PageCanvas::new(612.0, 792.0).unwrap();

        // 1. Opaque filled rect at top-down [40, 50, 240, 110].
        canvas
            .draw_rect([40.0, 50.0, 240.0, 110.0], Some([0.2, 0.6, 0.8]), None, 0.0, 1.0, 1.0)
            .unwrap();

        // 2. Stroked dashed line from (50, 150) to (300, 150), width 3.0.
        canvas
            .draw_path(
                &[PathItem::Line([50.0, 150.0], [300.0, 150.0])],
                &PathStyle {
                    stroke: Some([0.9, 0.1, 0.1]),
                    width: 3.0,
                    line_cap: 1,
                    line_join: 2,
                    dashes: parse_pdf_dashes("[6 3] 1"),
                    ..PathStyle::default()
                },
            )
            .unwrap();

        // 3. Transparent fill+stroke quad (parallelogram) with fill_opacity=0.4, stroke_opacity=0.8.
        canvas
            .draw_path(
                &[PathItem::Quad([
                    [100.0, 200.0],
                    [200.0, 210.0],
                    [90.0, 260.0],
                    [190.0, 270.0],
                ])],
                &PathStyle {
                    fill: Some([0.0, 0.8, 0.2]),
                    stroke: Some([0.1, 0.1, 0.9]),
                    width: 1.5,
                    even_odd: true,
                    fill_opacity: 0.4,
                    stroke_opacity: 0.8,
                    ..PathStyle::default()
                },
            )
            .unwrap();

        // 4. Hex-encoded CJK text ("中文" -> CIDs 0x0001, 0x0002) at baseline (72, 320).
        canvas
            .draw_text_hex([72.0, 320.0], "F0", &[0x00, 0x01, 0x00, 0x02], 14.0, [0.0, 0.0, 0.0], 0)
            .unwrap();

        // 5. Invisible literal ASCII text ("Hi") at baseline (72, 350), render_mode=3.
        canvas
            .draw_text_literal([72.0, 350.0], "F1", b"Hi", 12.0, [0.0, 0.0, 0.0], 3)
            .unwrap();

        canvas.commit(&mut doc, page_id).unwrap();

        let saved = doc.save_to_bytes().unwrap();
        let reloaded = Document::load_mem(&saved).unwrap();

        // Version bumped from 1.3 -> 1.4 due to transparency.
        let mut ver_parts = reloaded.version.split('.');
        let maj: u32 = ver_parts.next().unwrap().parse().unwrap();
        let min: u32 = ver_parts.next().unwrap().parse().unwrap();
        assert!((maj, min) >= (1, 4), "expected version >= 1.4, got {}", reloaded.version);

        let reloaded_page_id = reloaded.get_pages()[&1];
        let trace = Tracer::new(&reloaded).page(reloaded_page_id);
        let found = drawings(&trace.events, [0.0, 0.0, 612.0, 792.0]);
        assert_eq!(found.len(), 3, "expected 3 drawings, got {}", found.len());

        // Drawing 0: filled rect at exact top-down coordinates [40, 50, 240, 110].
        assert_eq!(found[0].kind, "f");
        assert!(approx_rgb(found[0].fill, [0.2, 0.6, 0.8]));
        assert!(approx(found[0].fill_opacity.unwrap(), 1.0));
        assert!(approx(found[0].rect[0], 40.0) && approx(found[0].rect[1], 50.0));
        assert!(approx(found[0].rect[2], 240.0) && approx(found[0].rect[3], 110.0));
        assert!(matches!(found[0].items.as_slice(), [DrawItem::Rect(_)]));

        // Drawing 1: stroked dashed line (50, 150) -> (300, 150), width 3.0.
        assert_eq!(found[1].kind, "s");
        assert!(approx_rgb(found[1].color, [0.9, 0.1, 0.1]));
        assert!(approx(found[1].stroke_opacity.unwrap(), 1.0));
        assert!(approx(found[1].width.unwrap(), 3.0));
        assert_eq!(found[1].line_cap, Some([1, 1, 1]));
        assert_eq!(found[1].line_join, Some(2));
        assert_eq!(found[1].dashes.as_deref(), Some("[ 6 3 ] 1"));
        match found[1].items.as_slice() {
            [DrawItem::Line(a, b)] => {
                assert!(approx(a.0, 50.0) && approx(a.1, 150.0));
                assert!(approx(b.0, 300.0) && approx(b.1, 150.0));
            }
            other => panic!("expected single Line, got {other:?}"),
        }

        // Drawing 2: transparent fill+stroke convex quad.
        assert_eq!(found[2].kind, "fs");
        assert!(approx_rgb(found[2].fill, [0.0, 0.8, 0.2]));
        assert!(approx_rgb(found[2].color, [0.1, 0.1, 0.9]));
        assert!(approx(found[2].fill_opacity.unwrap(), 0.4));
        assert!(approx(found[2].stroke_opacity.unwrap(), 0.8));
        assert!(approx(found[2].width.unwrap(), 1.5));
        assert_eq!(found[2].even_odd, Some(true));
        assert!(matches!(found[2].items.as_slice(), [DrawItem::Quad(_)]));
        assert!(approx(found[2].rect[0], 90.0) && approx(found[2].rect[1], 200.0));
        assert!(approx(found[2].rect[2], 200.0) && approx(found[2].rect[3], 270.0));

        // Verify both hex CJK text and invisible literal text roundtrip cleanly via Tracer.
        assert_eq!(trace.glyphs.len(), 4);
        assert_eq!(trace.glyphs[0].code, '中' as u32);
        assert_eq!(trace.glyphs[1].code, '文' as u32);
        assert!(approx(trace.glyphs[0].x as f32, 72.0));
        assert!(approx(trace.glyphs[0].y as f32, 320.0));
        assert_eq!(trace.glyphs[0].render, 0);

        assert_eq!(trace.glyphs[2].code, 'H' as u32);
        assert_eq!(trace.glyphs[3].code, 'i' as u32);
        assert!(approx(trace.glyphs[2].x as f32, 72.0));
        assert!(approx(trace.glyphs[2].y as f32, 350.0));
        assert_eq!(trace.glyphs[2].render, 3);
    }

    #[test]
    fn nonzero_cropbox_and_unbalanced_q_stack_regression() {
        // P0-1 regression: page with CropBox [50, 50, 550, 750] (width 500, height 700).
        let mut doc = Document::new();
        let pid = add_blank_page(&mut doc, 600.0, 800.0);
        doc.get_dictionary_mut(pid).unwrap().set(
            "CropBox",
            Object::Array(vec![50.0f32.into(), 50.0f32.into(), 550.0f32.into(), 750.0f32.into()]),
        );
        // P1-2 regression: pre-existing content with stray `Q Q` and a leftover scale `2 0 0 2 cm`.
        doc.change_page_content(pid, b"Q Q 2 0 0 2 cm 0 0 5 5 re f\n".to_vec()).unwrap();

        let (page_box, _) = crate::interp::page_box(&doc, pid);
        let mut canvas = PageCanvas::with_box(page_box).unwrap();
        canvas
            .draw_rect([10.0, 10.0, 20.0, 20.0], Some([1.0, 0.0, 0.0]), None, 0.0, 1.0, 1.0)
            .unwrap();
        canvas.commit(&mut doc, pid).unwrap();

        let reloaded = Document::load_mem(&doc.save_to_bytes().unwrap()).unwrap();
        let rpid = *reloaded.get_pages().values().next().unwrap();
        let trace = Tracer::new(&reloaded).page(rpid);
        let found = drawings(&trace.events, [0.0, 0.0, trace.size.0 as f32, trace.size.1 as f32]);
        let red = found
            .iter()
            .find(|d| approx_rgb(d.fill, [1.0, 0.0, 0.0]))
            .expect("red rect should be present");
        assert!(
            approx(red.rect[0], 10.0)
                && approx(red.rect[1], 10.0)
                && approx(red.rect[2], 20.0)
                && approx(red.rect[3], 20.0),
            "expected [10, 10, 20, 20], got {:?}",
            red.rect
        );
    }
}
