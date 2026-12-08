//! [INPUT]: depends on crate::geom::{Point, Rect} and std::ops::Range
//! [OUTPUT]: provides PathCmd, StrokeState, TextEventKind, DeviceEvent, MetaTextSpan, and decode_pdf_text
//! [POS]: shared drawing/text/structure event contract between interp.rs and downstream consumers (draw, table, structure, rawdict)
//! [PROTOCOL]: Update this header on change, then check ../README.md

use crate::geom::{Point, Rect};
use std::ops::Range;
use std::sync::Arc;

/// Single-precision 2D affine matrix `[a, b, c, d, e, f]`, matching MuPDF's `fz_matrix`.
pub type Matrix = [f32; 6];

/// A single path segment command, matching MuPDF's `fz_path` representation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathCmd {
    Move(Point),
    Line(Point),
    Curve([Point; 3]),
    Rect(Point, Point),
}

/// Graphics state parameters controlling how a path is stroked.
#[derive(Clone, Debug, PartialEq)]
pub struct StrokeState {
    pub width: f32,
    pub cap: i32,
    pub join: i32,
    pub miter_limit: f32,
    pub dashes: Arc<[f32]>,
    pub dash_phase: f32,
}

impl Default for StrokeState {
    fn default() -> Self {
        StrokeState {
            width: 1.0,
            cap: 0,
            join: 0,
            miter_limit: 10.0,
            dashes: Arc::from([]),
            dash_phase: 0.0,
        }
    }
}

/// Text painting classification aligned with PyMuPDF `get_texttrace()["type"]` and `get_bboxlog()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextEventKind {
    /// Filled text (`Tr` 0, 2 fill-pass, 4, 6) -> trace type 0, bboxlog `"fill-text"`
    Fill,
    /// Stroked text (`Tr` 1, 2 stroke-pass, 5) -> trace type 1, bboxlog `"stroke-text"`
    Stroke,
    /// Invisible / ignored text (`Tr` 3) -> trace type 3, bboxlog `"ignore-text"`
    Ignore,
}

/// An `/ActualText` marked-content span captured during content-stream interpretation.
#[derive(Clone, Debug)]
pub struct MetaTextSpan {
    /// Decoded Unicode replacement text.
    pub text: String,
    /// Range of glyph indices inside `Trace.glyphs` covered by this span.
    pub glyphs: Range<usize>,
    /// True when the `/ActualText` came from `/StructTreeRoot` (`ParentTree`) rather than inline `BDC`.
    pub from_tree: bool,
}

/// Unified painting and marked-content event emitted by `interp::Tracer` in exact drawing order.
///
/// Sequence numbers (`seqno`) increment strictly on the 8 MuPDF device callbacks that appear in
/// both `get_texttrace` and `get_bboxlog`: `fill_path`, `stroke_path`, `fill_text`, `stroke_text`,
/// `ignore_text`, `fill_shade`, `fill_image`, and `fill_image_mask`. Clips do not increment `seqno`.
#[derive(Clone, Debug)]
pub enum DeviceEvent {
    FillPath {
        seqno: usize,
        cmds: Vec<(PathCmd, bool)>,
        ctm: Matrix,
        scissor: Rect,
        color: Option<[f32; 3]>,
        alpha: f32,
        even_odd: bool,
    },
    StrokePath {
        seqno: usize,
        cmds: Vec<(PathCmd, bool)>,
        ctm: Matrix,
        scissor: Rect,
        color: Option<[f32; 3]>,
        alpha: f32,
        stroke: StrokeState,
    },
    /// Combined fill + stroke (`B`, `B*`, `b`, `b*`): allocates `fill_seqno` then `stroke_seqno`
    /// in `bboxlog`, while `get_drawings()` reports a single `"fs"` item.
    FillStrokePath {
        fill_seqno: usize,
        stroke_seqno: usize,
        cmds: Vec<(PathCmd, bool)>,
        ctm: Matrix,
        scissor: Rect,
        fill_color: Option<[f32; 3]>,
        fill_alpha: f32,
        stroke_color: Option<[f32; 3]>,
        stroke_alpha: f32,
        even_odd: bool,
        stroke: StrokeState,
    },
    FillShade {
        seqno: usize,
        bbox: Rect,
        scissor: Rect,
        alpha: f32,
    },
    FillImage {
        seqno: usize,
        ctm: Matrix,
        scissor: Rect,
        alpha: f32,
        width: i32,
        height: i32,
        is_mask: bool,
    },
    TextObject {
        seqno: usize,
        kind: TextEventKind,
        bbox: Rect,
        glyphs: Range<usize>,
    },
}

/// PDFDocEncoding table for bytes 0x80..=0x9F (ISO 32000-1 Annex D.2).
const PDF_DOC_80_9F: [u16; 32] = [
    0x2022, 0x2020, 0x2021, 0x2026, 0x2014, 0x2013, 0x0192, 0x2044,
    0x2039, 0x203A, 0x2212, 0x2030, 0x201E, 0x201C, 0x201D, 0x2018,
    0x2019, 0x201A, 0x2122, 0xFB01, 0xFB02, 0x0141, 0x0152, 0x0160,
    0x0178, 0x017D, 0x0131, 0x0142, 0x0153, 0x0161, 0x017E, 0xFFFD,
];

/// Decodes a PDF text string (UTF-16BE with BOM, UTF-8 with BOM, or PDFDocEncoding) to Rust `String`.
pub fn decode_pdf_text(bytes: &[u8]) -> String {
    if bytes.starts_with(&[0xFE, 0xFF]) {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return char::decode_utf16(units)
            .map(|r| r.unwrap_or('\u{FFFD}'))
            .collect();
    }
    if bytes.starts_with(&[0xFF, 0xFE]) {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return char::decode_utf16(units)
            .map(|r| r.unwrap_or('\u{FFFD}'))
            .collect();
    }
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(&bytes[3..]).into_owned();
    }
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        let ch = match b {
            0x00..=0x7F => char::from(b),
            0x80..=0x9F => char::from_u32(u32::from(PDF_DOC_80_9F[(b - 0x80) as usize])).unwrap_or('\u{FFFD}'),
            0xA0 => '\u{20AC}',
            0xAD => '\u{FFFD}',
            _ => char::from(b),
        };
        out.push(ch);
    }
    out
}
