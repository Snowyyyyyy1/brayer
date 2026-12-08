//! Geometric segmentation of PDF glyphs into lines and paragraphs.
//!
//! Walks glyphs in content-stream order, projects inter-glyph displacement onto the current
//! baseline frame `(along, across)` in font-size units, drops exact duplicate overstrikes
//! (synthetic bold), and classifies each glyph as continuing the current line, starting a new
//! line, or starting a new block.

use crate::interp::Glyph;

/// Minimum cosine similarity between unit baseline vectors to stay within the same block.
const DIRECTION_COS_MIN: f32 = 0.999;
/// Maximum perpendicular baseline drift (in em) still considered the same text line.
const BASELINE_SHIFT_MAX: f32 = 0.8;
/// Maximum horizontal advance gap (in em) before a glyph is split onto a separate line.
const INLINE_GAP_MAX: f32 = 0.8;
/// Maximum vertical line spacing (in em) still belonging to the same paragraph block.
const PARAGRAPH_GAP_MAX: f32 = 1.5;
/// Minimum horizontal indent (in points) for a fresh text object (`BT`) to open a new paragraph.
const INDENT_SHIFT_MIN: f32 = 0.5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Place {
    /// Exact overstrike of the preceding glyph (e.g., faux bold), skipped from text output.
    Dropped,
    /// Continues the current text line.
    Same,
    /// Starts a new line within the current block.
    Line,
    /// Starts a new text block (and therefore a new line).
    Block,
}

#[derive(Clone, Copy)]
struct CursorState {
    dir: (f32, f32),
    line_origin: (f32, f32),
    pen: (f32, f32),
    last_code: u32,
}

#[inline]
fn glyph_frame(g: &Glyph) -> ((f32, f32), f32, (f32, f32), (f32, f32)) {
    let [a, b, c, d, e, f] = g.matrix;
    let norm = a.hypot(b);
    let dir = if norm > 0.0 {
        (a / norm, b / norm)
    } else {
        (1.0, 0.0)
    };
    let em = (a * d - b * c).abs().sqrt();
    let origin = (e, f);
    let end = (e + g.advance * a, f + g.advance * b);
    (dir, em, origin, end)
}

#[inline]
fn is_duplicate_overstrike(prev: &CursorState, end: (f32, f32), code: u32) -> bool {
    prev.last_code == code
        && (end.0 - prev.pen.0).abs() < f32::EPSILON
        && (end.1 - prev.pen.1).abs() < f32::EPSILON
}

/// Classifies each glyph in `glyphs`, returning `(place, along_em, across_em)` per glyph.
pub fn segment(glyphs: &[&Glyph]) -> Vec<(Place, f32, f32)> {
    let mut out = Vec::with_capacity(glyphs.len());
    let mut cursor: Option<CursorState> = None;

    for g in glyphs {
        let (dir, em, origin, end) = glyph_frame(g);
        let trailing_code = g.extra.last().copied().unwrap_or(g.code);

        let (place, along, across) = match cursor {
            Some(prev) if dir.0 * prev.dir.0 + dir.1 * prev.dir.1 >= DIRECTION_COS_MIN => {
                if is_duplicate_overstrike(&prev, end, g.code) {
                    out.push((Place::Dropped, 0.0, 0.0));
                    continue;
                }
                let dx = origin.0 - prev.pen.0;
                let dy = origin.1 - prev.pen.1;
                let along = (dir.0 * dx + dir.1 * dy) / em;
                let across = (-dir.1 * dx + dir.0 * dy) / em;
                let abs_across = across.abs();

                let place = if abs_across < BASELINE_SHIFT_MAX {
                    if along.abs() < INLINE_GAP_MAX {
                        Place::Same
                    } else {
                        Place::Line
                    }
                } else if abs_across <= PARAGRAPH_GAP_MAX {
                    if g.new_object && origin.0 - prev.line_origin.0 > INDENT_SHIFT_MIN {
                        Place::Block
                    } else {
                        Place::Line
                    }
                } else {
                    Place::Block
                };
                (place, along, across)
            }
            _ => (Place::Block, 0.0, 0.0),
        };

        let next_state = match (cursor, place) {
            (Some(mut prev), Place::Same) => {
                prev.pen = end;
                prev.last_code = trailing_code;
                prev
            }
            _ => CursorState {
                dir,
                line_origin: origin,
                pen: end,
                last_code: trailing_code,
            },
        };
        cursor = Some(next_state);
        out.push((place, along, across));
    }

    out
}
