//! [INPUT]: depends on `crate::{canvas, device, draw, geom, interp, metrics, pdf, rawdict, structure, table, ttf}` and `crate::engine::{assets, config, errors, ocr_engine, own_engine, pdf_ops, shared, typeset}`
//! [OUTPUT]: exports `VERSION`, `STAGES`, `kept_file`, `paragraphs_file`, `read_kept`, `read_paragraphs`, `page_paragraphs`, and `TextChunkDriver`
//! [POS]: module root for `text_engine/` holding shared constants, Unicode tables, geometry helpers, domain structs, and `PageText`
//! [PROTOCOL]: Update this header on change, then check ../../../README.md

mod extract;
#[allow(unused_imports)]
use extract::*;
mod layout;
#[allow(unused_imports)]
use layout::*;
mod mutate;
#[allow(unused_imports)]
use mutate::*;
mod driver;
#[allow(unused_imports)]
use driver::*;
pub use mutate::{kept_file, paragraphs_file, read_kept, read_paragraphs, page_paragraphs};
pub use driver::{TextChunkDriver};


use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use regex::Regex;
use serde_json::{Map, Value, json};

use crate::canvas::{self, PageCanvas, PathItem, PathStyle};
use crate::device::DeviceEvent;
use crate::draw::{self, BBoxEntry, DrawItem, Drawing};
use crate::engine::assets;
use crate::engine::config::Settings;
use crate::engine::errors::{BridgeError, EngineError};
use crate::engine::ocr_engine;
use crate::engine::own_engine;
use crate::engine::pdf_ops;
use crate::engine::shared::{
    self, BoundedPrefetcher, ChunkDriver, ChunkStats, FinishStep, GlyphKey, GlyphOrder, Group,
    OcrPage, Progress, Revision, TranslatableItem, inside, median_f32, rect_area,
    rect_contains_point, rect_contains_rect, rect_intersect, rect_intersects, rect_union,
    round_tenth_i32,
};
use crate::engine::typeset;
use crate::geom::Rect;
use crate::interp;
use crate::metrics;
use crate::pdf::edit::{self, DualPageSpec, Grafter};
use crate::pdf::redact::{self, GraphicsPolicy, ImagePolicy};
use crate::pdf::{Document, ObjectId};
use crate::rawdict;
use crate::structure;
use crate::table;
use crate::ttf::{FontFace, FontRegistry};

// ============================================================================
// Public Constants & Engine Metadata
// ============================================================================

/// Bump whenever identical inputs would yield different outputs; part of the chunk cache key.
pub const VERSION: u32 = 35;

/// Progress stages and weights for text-page chunks (matching `text_engine._STAGES`).
pub const STAGES: &[(&str, f64)] = &[
    ("Read Text Pages", 10.0),
    ("Translate Paragraphs", 80.0),
    ("Typeset Text Pages", 10.0),
];

// ============================================================================
// Heuristics & Layout Constants (exact parity with text_engine.py)
// ============================================================================

const TERMINAL: &[char] = &['.', '?', '!', ':', '。', '？', '！', '：'];
const FORMULA_CLOSE: &str = ")]}|′'!";
const FORMULA_OPEN: &str = "([{|";
const CORNER: f32 = 0.79;
const SCRIPT_BASE: usize = 3;
const PART_GAP: f32 = 1.15;
const PART_SIZE: f32 = 0.05;
const REGION_ABOVE: f32 = 1.2;
const REGION_BELOW: f32 = 0.5;
const UNDERLINE_BELOW: f32 = 0.22;
const UNDERLINE_THICK: f32 = 0.15;
const UNDERLINED: f64 = 0.9;
const NEAR_COLOUR: i32 = 40;
const INK_MARGIN: f32 = 0.3;
const COLUMN_GAP: f32 = 2.0;
const GUTTER_GAP: f32 = 1.0;
const GUTTER_ROWS: usize = 3;
const BOLD_FLAG: i32 = 16;

const ROW_HEIGHT: f32 = 8.0;
const MAX_ROW_COORD: i32 = 100_000;

const MIN_SCALE: f32 = 0.6;
const PITCH: f32 = 1.05;
const PAD: f32 = 0.15;
const INK_ABOVE: f32 = 0.87;
const INK_BELOW: f32 = 0.28;
const SHORTER_SHARE: f32 = 0.9;

// ============================================================================
// Unicode Category Tables (Lm, Sm) & Compiled Regexes
// ============================================================================

/// Sorted inclusive codepoint ranges for Unicode General Category `Lm` (Modifier_Letter).
const LM_RANGES: &[(u32, u32)] = &[
    (0x02B0, 0x02C1), (0x02C6, 0x02D1), (0x02E0, 0x02E4), (0x02EC, 0x02EC), (0x02EE, 0x02EE),
    (0x0374, 0x0374), (0x037A, 0x037A), (0x0559, 0x0559), (0x0640, 0x0640), (0x06E5, 0x06E6),
    (0x07F4, 0x07F5), (0x07FA, 0x07FA), (0x081A, 0x081A), (0x0824, 0x0824), (0x0828, 0x0828),
    (0x08C9, 0x08C9), (0x0971, 0x0971), (0x0E46, 0x0E46), (0x0EC6, 0x0EC6), (0x10FC, 0x10FC),
    (0x17D7, 0x17D7), (0x1843, 0x1843), (0x1AA7, 0x1AA7), (0x1C78, 0x1C7D), (0x1D2C, 0x1D6A),
    (0x1D78, 0x1D78), (0x1D9B, 0x1DBF), (0x2071, 0x2071), (0x207F, 0x207F), (0x2090, 0x209C),
    (0x2C7C, 0x2C7D), (0x2D6F, 0x2D6F), (0x2E2F, 0x2E2F), (0x3005, 0x3005), (0x3031, 0x3035),
    (0x303B, 0x303B), (0x309D, 0x309E), (0x30FC, 0x30FE), (0xA015, 0xA015), (0xA4F8, 0xA4FD),
    (0xA60C, 0xA60C), (0xA67F, 0xA67F), (0xA69C, 0xA69D), (0xA717, 0xA71F), (0xA770, 0xA770),
    (0xA788, 0xA788), (0xA7F1, 0xA7F4), (0xA7F8, 0xA7F9), (0xA9CF, 0xA9CF), (0xA9E6, 0xA9E6),
    (0xAA70, 0xAA70), (0xAADD, 0xAADD), (0xAAF3, 0xAAF4), (0xAB5C, 0xAB5F), (0xAB69, 0xAB69),
    (0xFF70, 0xFF70), (0xFF9E, 0xFF9F), (0x10780, 0x10785), (0x10787, 0x107B0), (0x107B2, 0x107BA),
    (0x10D4E, 0x10D4E), (0x10D6F, 0x10D6F), (0x10EC5, 0x10EC5), (0x11DD9, 0x11DD9),
    (0x16B40, 0x16B43), (0x16D40, 0x16D42), (0x16D6B, 0x16D6C), (0x16F93, 0x16F9F),
    (0x16FE0, 0x16FE1), (0x16FE3, 0x16FE3), (0x16FF2, 0x16FF3), (0x1AFF0, 0x1AFF3),
    (0x1AFF5, 0x1AFFB), (0x1AFFD, 0x1AFFE), (0x1E030, 0x1E06D), (0x1E137, 0x1E13D),
    (0x1E4EB, 0x1E4EB), (0x1E6FF, 0x1E6FF), (0x1E94B, 0x1E94B),
];

/// Sorted inclusive codepoint ranges for Unicode General Category `Sm` (Math_Symbol).
const SM_RANGES: &[(u32, u32)] = &[
    (0x002B, 0x002B), (0x003C, 0x003E), (0x007C, 0x007C), (0x007E, 0x007E), (0x00AC, 0x00AC),
    (0x00B1, 0x00B1), (0x00D7, 0x00D7), (0x00F7, 0x00F7), (0x03F6, 0x03F6), (0x0606, 0x0608),
    (0x2044, 0x2044), (0x2052, 0x2052), (0x207A, 0x207C), (0x208A, 0x208C), (0x2118, 0x2118),
    (0x2140, 0x2144), (0x214B, 0x214B), (0x2190, 0x2194), (0x219A, 0x219B), (0x21A0, 0x21A0),
    (0x21A3, 0x21A3), (0x21A6, 0x21A6), (0x21AE, 0x21AE), (0x21CE, 0x21CF), (0x21D2, 0x21D2),
    (0x21D4, 0x21D4), (0x21F4, 0x22FF), (0x2320, 0x2321), (0x237C, 0x237C), (0x239B, 0x23B3),
    (0x23DC, 0x23E1), (0x25B7, 0x25B7), (0x25C1, 0x25C1), (0x25F8, 0x25FF), (0x266F, 0x266F),
    (0x27C0, 0x27C4), (0x27C7, 0x27E5), (0x27F0, 0x27FF), (0x2900, 0x2982), (0x2999, 0x29D7),
    (0x29DC, 0x29FB), (0x29FE, 0x2AFF), (0x2B30, 0x2B44), (0x2B47, 0x2B4C), (0xFB29, 0xFB29),
    (0xFE62, 0xFE62), (0xFE64, 0xFE66), (0xFF0B, 0xFF0B), (0xFF1C, 0xFF1E), (0xFF5C, 0xFF5C),
    (0xFF5E, 0xFF5E), (0xFFE2, 0xFFE2), (0xFFE9, 0xFFEC), (0x10D8E, 0x10D8F), (0x1CEF0, 0x1CEF0),
    (0x1D6C1, 0x1D6C1), (0x1D6DB, 0x1D6DB), (0x1D6FB, 0x1D6FB), (0x1D715, 0x1D715),
    (0x1D735, 0x1D735), (0x1D74F, 0x1D74F), (0x1D76F, 0x1D76F), (0x1D789, 0x1D789),
    (0x1D7A9, 0x1D7A9), (0x1D7C3, 0x1D7C3), (0x1EEF0, 0x1EEF1), (0x1F8D0, 0x1F8D8),
];

#[inline]
fn in_ranges(cp: u32, ranges: &[(u32, u32)]) -> bool {
    ranges
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

#[inline]
fn is_modifier_letter(ch: char) -> bool {
    in_ranges(ch as u32, LM_RANGES)
}

#[inline]
fn is_math_symbol(ch: char) -> bool {
    in_ranges(ch as u32, SM_RANGES)
}

/// Modifier accents and combining marks that TeX emits in Roman fonts (`CMR10`) directly over
/// math-italic variables (`\bar`, `\hat`, `\tilde`, `\dot`, `\ddot`, `\check`, `\breve`, `\vec`).
#[inline]
fn is_math_accent(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AF}'
            | '\u{02C6}'
            | '\u{02C7}'
            | '\u{02D8}'
            | '\u{02D9}'
            | '\u{02DC}'
            | '\u{00A8}'
            | '\u{00B4}'
            | '\u{0060}'
            | '^'
            | '~'
            | '\u{20D7}'
            | '\u{0300}'..='\u{036F}'
    )
}

/// Matches Python `char.isdigit()` for ASCII, full-width, and superscript/subscript digits.
#[inline]
fn is_py_digit(ch: char) -> bool {
    ch.is_ascii_digit()
        || matches!(
            ch,
            '\u{00B2}'
                | '\u{00B3}'
                | '\u{00B9}'
                | '\u{2070}'
                | '\u{2074}'..='\u{2079}'
                | '\u{2080}'..='\u{2089}'
                | '\u{FF10}'..='\u{FF19}'
        )
}

#[inline]
fn is_bullet_glyph(ch: char) -> bool {
    matches!(
        ch,
        '•' | '·' | '▪' | '●' | '○' | '■' | '□' | '◆' | '◦' | '‣' | '⁃' | '–' | '—' | '-' | '*'
            | '>' | '»' | '✓' | '✔' | '➢' | '➤' | '§' | 'o'
    )
}

#[inline]
fn is_undrawable_char(ch: char) -> bool {
    ch == '\u{FFFD}'
        || ('\u{E000}'..='\u{F8FF}').contains(&ch)
        || (ch.is_control() && !ch.is_whitespace())
        || matches!(
            ch,
            '\u{00AD}' | '\u{200B}'..='\u{200F}' | '\u{2028}'..='\u{202F}' | '\u{FEFF}'
        )
}

#[inline]
fn is_covering_kind(kind: &str) -> bool {
    matches!(kind, "fill-path" | "fill-image" | "fill-imgmask" | "fill-shade")
}

#[inline]
fn is_drawn_kind(kind: &str) -> bool {
    is_covering_kind(kind) || kind == "stroke-path"
}

/// Extracts solid 1x1 `/ImageMask` rules (used by dvips/Ghostscript TeX PDFs to paint
/// `\overline`, `\frac`, and `\sqrt` vinculums as inline `BI /IM true /W 1 /H 1 /BPC 1` masks).
fn image_mask_rules(text: &PageText) -> Vec<(Rect, f32)> {
    let mut out = Vec::new();
    for event in &text.trace.events {
        if let DeviceEvent::FillImage {
            ctm,
            scissor,
            alpha,
            width: 1,
            height: 1,
            is_mask: true,
            ..
        } = *event
        {
            let raw = crate::geom::transform([0.0, 0.0, 1.0, 1.0], &ctm);
            let clipped = rect_intersect(rect_intersect(raw, scissor), text.rect);
            let w = clipped[2] - clipped[0];
            let h = clipped[3] - clipped[1];
            if clipped.iter().all(|v| v.is_finite()) && w > 0.0 && h > 0.0 {
                out.push((clipped, alpha));
            }
        }
    }
    out
}

/// Returns true when a vector rule or 1x1 mask bar sits directly over/within `region`'s formula band.
#[inline]
fn rule_near_region(line: Rect, region: &Region) -> bool {
    let box_r = region.rect;
    let box_w = box_r[2] - box_r[0];
    let line_w = line[2] - line[0];
    let top = box_r[1].min(region.baseline - REGION_ABOVE * region.size);
    let bottom = box_r[3].max(region.baseline + REGION_BELOW * region.size);
    line[0] < box_r[2]
        && line[2] > box_r[0]
        && top <= line[1]
        && line[1] <= line[3]
        && line[3] <= bottom
        && line_w <= 2.0 * box_w
}

#[inline]
fn is_formula_image_rule(line: Rect, region: &Region) -> bool {
    let line_h = line[3] - line[1];
    line_h <= (0.35 * region.size).max(2.0) && rule_near_region(line, region)
}

fn identifier_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b").expect("identifier regex"))
}

fn placeholder_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\{v(\d+)\}").expect("placeholder regex"))
}

fn latin_word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z]{2,}").expect("latin word regex"))
}

fn continuation_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:of|and|or|the|a|an|to|in|on|for|with|by|from|at|as|that|which)\z")
            .expect("continuation regex")
    })
}

fn label_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\A[A-Z][A-Za-z \u{00a0}]{1,30}:(?:\s|\z)").expect("label regex"))
}

fn numbered_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\A(?:\(?\d{1,2}[.)]|(?:\d{1,2}|[A-Z])(?:\.\d{1,2})+\.|Appendix\s+[A-Z0-9]+[.:]?)\s")
            .expect("numbered regex")
    })
}

fn italic_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)Ital|Oblique|-It\z|-BoldIt|\bIt\b").expect("italic regex"))
}

fn leader_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:\.\s?){4,}\s*(?:\d+|[ivxlc]+)\s*\z").expect("leader regex")
    })
}

fn page_number_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\s\d{1,4}\s*\z").expect("page number regex"))
}

fn folio_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\A\d{1,4}\z").expect("folio regex"))
}

fn section_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\A\d{1,2}(?:\.\d{1,2})+\s+[A-Z]").expect("section regex"))
}

fn caption_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\A(?:Fig\.|Figure|Table|TABLE)\s*\d+[.:]\s").expect("caption regex")
    })
}

fn equation_number_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\A\(\d{1,3}(?:\.\d{1,3})?[a-z]?\)\z").expect("equation number regex")
    })
}

fn number_row_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\A[-+\u{2212}]?\d[\d.,]*%?(?:\s+[-+\u{2212}]?\d[\d.,]*%?)+\z")
            .expect("number row regex")
    })
}

fn math_font_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)Math|Symbol|MT-?Extra|Euclid").expect("math font regex"))
}

fn prose_word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z]{4,}").expect("prose word regex"))
}

fn symbolic_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Keep PUA symbols, Planck constant, mathematical alphanumerics, and iconic Dingbats missing
    // from Source Han CJK (e.g. `✉` U+2709 corresponding-author envelope) as stamped original glyphs.
    RE.get_or_init(|| {
        Regex::new(r"[\u{e000}-\u{f8ff}\u{210e}\u{2700}-\u{2712}\u{2719}-\u{2767}\u{1d400}-\u{1d7ff}]+")
            .expect("symbolic regex")
    })
}

fn term_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9.%]+").expect("term regex"))
}

fn sans_font_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)",
            r"Sans|Gothic|Grotesk|Grotesque|Calibri|Carlito|Arial|Helvetica|Segoe|Tahoma|Verdana|Aptos|Gill|Futura",
            r"|Roboto|Lato|Montserrat|Inter\b|Avenir|Frutiger|Myriad|Corbel|Candara|Trebuchet|Franklin|Univers",
            r"|WorkSans|Ubuntu|Raleway|Poppins|Nunito|Barlow|YaHei|DengXian|PingFang|Hei",
        ))
        .expect("sans font regex")
    })
}

fn serif_font_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)",
            r"Serif|Roman|Times|Georgia|Cambria|Garamond|Palatino|Antiqua|Baskerville|Caslon|Minion|Fraunces",
            r"|Merriweather|Lora|Charter|Bodoni|Didot|Century|Bookman|Constantia|Sabon|Utopia|Charis|Cochin",
            r"|Hoefler|Perpetua|Goudy|Plantin|Janson|Bembo|Libertin|STIX|TeXGyre|NimbusRom|^CM(R|BX|TI|SL)",
            r"|^SF(RM|BX|TI)|LMRoman|SimSun|Song|Ming|Kai|Mincho|Batang",
        ))
        .expect("serif font regex")
    })
}

/// Lookaround-free equivalent of Python `_LOWER_WORD = re.compile(r"[a-z]{2,}\b(?![.)])").match(s)`.
fn starts_with_lower_word(s: &str) -> bool {
    let mut chars = s.chars().peekable();
    let mut count = 0usize;
    while chars.peek().is_some_and(|c| c.is_ascii_lowercase()) {
        chars.next();
        count += 1;
    }
    if count < 2 {
        return false;
    }
    match chars.peek() {
        None => true,
        Some(&next) => next != '.' && next != ')' && next != '_' && !next.is_alphanumeric(),
    }
}

/// Lookaround-free equivalent of Python `_TIGHT = re.compile(r"(?<=\}) ([,.;:!?)])").sub(r"\1", s)`.
fn tighten_after_brace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        out.push(ch);
        if ch == '}' && chars.peek() == Some(&' ') {
            let mut look = chars.clone();
            look.next();
            if look
                .peek()
                .is_some_and(|&p| matches!(p, ',' | '.' | ';' | ':' | '!' | '?' | ')'))
            {
                // Drop the single space between '}' and punctuation.
                chars.next();
            }
        }
    }
    out
}

/// Returns the private-use formula sentinel character for placeholder `index` (`0xE000 + index`).
pub(crate) fn sentinel(index: usize) -> char {
    char::from_u32(typeset::SENTINEL_START + index as u32).unwrap_or('\u{E000}')
}

// ============================================================================
// Geometry Helpers
// ============================================================================

#[inline]
fn rect_is_empty(r: Rect) -> bool {
    r[2] <= r[0] || r[3] <= r[1]
}

/// Union of two rectangles, ignoring empty inputs.
#[inline]
fn non_empty_rect_union(a: Rect, b: Rect) -> Rect {
    if rect_is_empty(a) {
        b
    } else if rect_is_empty(b) {
        a
    } else {
        rect_union(a, b)
    }
}

fn union_rects(rects: &[Rect]) -> Rect {
    let mut acc = rects[0];
    for &r in &rects[1..] {
        acc = non_empty_rect_union(acc, r);
    }
    acc
}

#[inline]
fn pad_rect(r: Rect, dx0: f32, dy0: f32, dx1: f32, dy1: f32) -> Rect {
    [r[0] + dx0, r[1] + dy0, r[2] + dx1, r[3] + dy1]
}

#[inline]
fn clip_ink(ink: Rect) -> Rect {
    [
        ink[0] - INK_MARGIN,
        ink[1] - INK_MARGIN,
        ink[2] + INK_MARGIN,
        ink[3] + INK_MARGIN,
    ]
}

#[inline]
fn rect_middle(r: Rect) -> (f32, f32) {
    ((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5)
}

#[inline]
fn band(baseline: f32, size: f32, x0: f32, x1: f32) -> Rect {
    [x0, baseline - 0.45 * size, x1, baseline - 0.1 * size]
}

#[inline]
fn is_valid_finite_rect(r: Rect) -> bool {
    r.iter().all(|v| v.is_finite()) && r[2] > r[0] && r[3] > r[1]
}

#[inline]
fn rgb_from_int(colour: i32) -> [f32; 3] {
    [
        (((colour >> 16) & 255) as f32) / 255.0,
        (((colour >> 8) & 255) as f32) / 255.0,
        ((colour & 255) as f32) / 255.0,
    ]
}

#[inline]
fn near_colour(colour: i32, other: i32) -> bool {
    for shift in [16, 8, 0] {
        if (((colour >> shift) & 255) - ((other >> shift) & 255)).abs() > NEAR_COLOUR {
            return false;
        }
    }
    true
}

#[inline]
fn spread_vals(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in values {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    hi - lo
}

/// Insertion-order-preserving dominant key selector matching Python `max(weights, key=weights.get)`.
fn dominant_key<T, K, F>(items: &[T], weight_fn: impl Fn(&T) -> usize, key_fn: F) -> K
where
    K: Eq + std::hash::Hash + Clone,
    F: Fn(&T) -> K,
{
    let mut order: Vec<(K, usize)> = Vec::new();
    let mut index_map: HashMap<K, usize> = HashMap::new();
    for item in items {
        let k = key_fn(item);
        let w = weight_fn(item);
        if let Some(&idx) = index_map.get(&k) {
            order[idx].1 += w;
        } else {
            let idx = order.len();
            index_map.insert(k.clone(), idx);
            order.push((k, w));
        }
    }
    order
        .into_iter()
        .enumerate()
        .max_by_key(|&(idx, (_, weight))| (weight, Reverse(idx)))
        .map(|(_, (k, _))| k)
        .expect("dominant_key called on non-empty slice")
}

// ============================================================================
// Core Domain Structs (Span, Region, Rule, Underline, TextLine, TextParagraph)
// ============================================================================

/// Visual style of a text run: `(bold, color_0xRRGGBB, underlined)`.
type Style = (bool, i32, bool);

#[derive(Debug, Clone)]
struct Span {
    rect: Rect,
    text: String,
    font: String,
    size: f32,
    color: i32,
    bold: bool,
    keep: bool,
    baseline: f32,
    cell: i32,
    formula: bool,
    chars: Vec<Rect>,
    ink: Vec<Rect>,
    at: Vec<GlyphKey>,
}

impl Span {
    /// Characters `start_char..end_char` (Unicode scalar indices) as a standalone `Span`.
    fn piece(&self, start_char: usize, end_char: usize, formula: bool) -> Self {
        let chars = self.chars[start_char..end_char].to_vec();
        let text: String = self
            .text
            .chars()
            .skip(start_char)
            .take(end_char - start_char)
            .collect();
        Span {
            rect: union_rects(&chars),
            text,
            font: self.font.clone(),
            size: self.size,
            color: self.color,
            bold: self.bold,
            keep: self.keep,
            baseline: self.baseline,
            cell: self.cell,
            formula,
            chars,
            ink: self.ink[start_char..end_char].to_vec(),
            at: self.at[start_char..end_char].to_vec(),
        }
    }
}

#[derive(Debug, Clone)]
struct Region {
    rect: Rect,
    baseline: f32,
    size: f32,
    chars: Vec<Rect>,
    ink: Vec<Rect>,
    at: Vec<GlyphKey>,
    rules: Vec<Rect>,
    /// Solid 1x1 `/ImageMask` rules (e.g. dvips/Ghostscript `\overline` / `\frac` bars) bound to this formula.
    image_rules: Vec<Rect>,
    color: [f32; 3],
}

impl Region {
    fn of(spans: &[Span], baseline: Option<f32>) -> Self {
        let mut boxes = Vec::new();
        let mut inks = Vec::new();
        let mut keys = Vec::new();
        for span in spans {
            for (((ch, &b), &i), &k) in span
                .text
                .chars()
                .zip(&span.chars)
                .zip(&span.ink)
                .zip(&span.at)
            {
                if !ch.is_whitespace() {
                    boxes.push(b);
                    inks.push(i);
                    keys.push(k);
                }
            }
        }
        // Defensive fallback if every char in spans was whitespace.
        if boxes.is_empty() {
            for span in spans {
                boxes.extend_from_slice(&span.chars);
                inks.extend_from_slice(&span.ink);
                keys.extend_from_slice(&span.at);
            }
        }
        // Match Python `max(spans, key=lambda span: (span.size, span.baseline))` (first max wins).
        let mut main = &spans[0];
        for s in &spans[1..] {
            let cmp_size = s.size.total_cmp(&main.size);
            let better = cmp_size == std::cmp::Ordering::Greater
                || (cmp_size == std::cmp::Ordering::Equal
                    && s.baseline.total_cmp(&main.baseline) == std::cmp::Ordering::Greater);
            if better {
                main = s;
            }
        }
        let base = baseline.unwrap_or(main.baseline);
        let mut rect = clip_ink(union_rects(&inks));
        // Bound against the full envelope of span baselines so multi-line inline fractions and
        // piecewise expressions keep their numerators, denominators, and lower branches unclipped
        // while single-baseline spans retain the tight `REGION_ABOVE`/`REGION_BELOW` guard.
        let min_top = spans
            .iter()
            .map(|s| s.baseline - REGION_ABOVE * s.size)
            .fold(base - REGION_ABOVE * main.size, f32::min);
        let max_bottom = spans
            .iter()
            .map(|s| s.baseline + REGION_BELOW * s.size)
            .fold(base + REGION_BELOW * main.size, f32::max);
        rect[1] = rect[1].max(min_top);
        rect[3] = rect[3].min(max_bottom);
        Region {
            rect,
            baseline: base,
            size: main.size,
            chars: boxes,
            ink: inks,
            at: keys,
            rules: Vec::new(),
            image_rules: Vec::new(),
            color: rgb_from_int(main.color),
        }
    }

    fn stop_short(&mut self, glyph: Rect) {
        let middle = (glyph[1] + glyph[3]) * 0.5;
        if middle < self.baseline - 0.5 * self.size {
            self.rect[1] = self.rect[1].max(glyph[3].min(self.baseline - 0.5 * self.size));
        } else if middle > self.baseline {
            self.rect[3] = self.rect[3].min(glyph[1].max(self.baseline));
        }
    }
}

#[derive(Debug, Clone)]
enum Placeholder {
    Text(String),
    Region(Region),
}

#[derive(Debug, Clone)]
struct Rule {
    rect: Rect,
    colour: [f32; 3],
    bound: Rect,
}

#[derive(Debug, Clone)]
struct Underline {
    below: f32,
    thickness: f32,
    colour: [f32; 3],
}

#[derive(Debug, Clone)]
struct Reading {
    text: String,
    styled: String,
    styles: Vec<Style>,
    whole: bool,
}

#[derive(Debug, Clone)]
struct TextLine {
    rect: Rect,
    marker: Option<Span>,
    body: Vec<Span>,
    baseline: f32,
    /// True when this line reached the right edge of a justified block (>= 3 lines aligned at edge).
    wrapped: bool,
}

impl TextLine {
    fn body_rect(&self) -> Rect {
        let first = &self.body[0];
        let mut rect = first.rect;
        for span in &self.body[1..] {
            rect = non_empty_rect_union(rect, span.rect);
        }
        let leading_ws = first.text.chars().count() - first.text.trim_start().chars().count();
        rect[0] += 0.25 * first.size * (leading_ws as f32);
        rect
    }

    fn size(&self) -> f32 {
        self.body
            .iter()
            .map(|s| s.size)
            .fold(0.0f32, f32::max)
    }

    fn text(&self) -> String {
        let mut out = String::new();
        for span in &self.body {
            out.push_str(&span.text);
        }
        out.trim().to_string()
    }
}

#[derive(Debug, Clone)]
struct TextParagraph {
    lines: Vec<TextLine>,
    block: Rect,
    translation: Option<String>,
    placeholders: Vec<Placeholder>,
    in_cell: bool,
    flush_right: bool,
    note: String,
    continues: bool,
    rules: Vec<Rect>,
    underlined: HashSet<GlyphKey>,
    underline: Option<Underline>,
    reading: Option<Reading>,
}

impl TextParagraph {
    fn new(lines: Vec<TextLine>, block: Rect, continues: bool) -> Self {
        Self {
            lines,
            block,
            translation: None,
            placeholders: Vec::new(),
            in_cell: false,
            flush_right: false,
            note: String::new(),
            continues,
            rules: Vec::new(),
            underlined: HashSet::new(),
            underline: None,
            reading: None,
        }
    }

    fn spans(&self) -> Vec<&Span> {
        self.lines.iter().flat_map(|l| l.body.iter()).collect()
    }

    fn rect(&self) -> Rect {
        let mut rect = self.lines[0].body_rect();
        for line in &self.lines[1..] {
            rect = non_empty_rect_union(rect, line.body_rect());
        }
        rect
    }

    fn hold(&mut self, value: Placeholder) -> String {
        self.placeholders.push(value);
        format!("{{v{}}}", self.placeholders.len() - 1)
    }

    fn ensure_read(&mut self) -> &Reading {
        if self.reading.is_some() {
            return self.reading.as_ref().unwrap();
        }
        let (_, bold, colour) = style_of(self);
        let mut words: Vec<GlyphKey> = Vec::new();
        for line in &self.lines {
            for span in &line.body {
                if span.formula {
                    continue;
                }
                for (ch, &key) in span.text.chars().zip(&span.at) {
                    if !ch.is_whitespace() {
                        words.push(key);
                    }
                }
            }
        }
        let underlined_count = words.iter().filter(|k| self.underlined.contains(k)).count();
        let whole = !words.is_empty() && (underlined_count as f64) >= UNDERLINED * (words.len() as f64);

        let make_style = |span: &Span, underlined: bool| -> Style {
            (
                span.bold,
                if near_colour(span.color, colour) {
                    colour
                } else {
                    span.color
                },
                whole || underlined,
            )
        };

        let mut runs: Vec<(String, Option<Style>)> = Vec::new();
        let lines_snapshot = self.lines.clone();
        for line in &lines_snapshot {
            let mut parts: Vec<(String, Option<Style>)> = Vec::new();
            let prose: Vec<f32> = line
                .body
                .iter()
                .filter(|s| !s.formula)
                .map(|s| s.baseline)
                .collect();
            let baseline = if prose.is_empty() {
                None
            } else {
                Some(median_f32(&prose))
            };

            let mut idx = 0usize;
            while idx < line.body.len() {
                let is_formula = line.body[idx].formula;
                let start_idx = idx;
                while idx < line.body.len() && line.body[idx].formula == is_formula {
                    idx += 1;
                }
                let group = &line.body[start_idx..idx];
                if is_formula {
                    let holder = self.hold(Placeholder::Region(Region::of(group, baseline)));
                    parts.push((format!(" {holder} "), None));
                    continue;
                }
                for span in group {
                    if span.keep {
                        let underlined = span.at.iter().any(|k| self.underlined.contains(k));
                        let holder = self.hold(Placeholder::Text(span.text.trim().to_string()));
                        parts.push((holder, Some(make_style(span, underlined))));
                        continue;
                    }
                    let pairs: Vec<(char, GlyphKey)> =
                        span.text.chars().zip(span.at.iter().copied()).collect();
                    let mut p = 0usize;
                    while p < pairs.len() {
                        let ul = self.underlined.contains(&pairs[p].1);
                        let mut piece = String::new();
                        while p < pairs.len() && self.underlined.contains(&pairs[p].1) == ul {
                            let ch = pairs[p].0;
                            if is_undrawable_char(ch) {
                                piece.push(' ');
                            } else {
                                piece.push(ch);
                            }
                            p += 1;
                        }
                        let mut held = String::with_capacity(piece.len());
                        let mut last = 0usize;
                        for m in identifier_re().find_iter(&piece) {
                            held.push_str(&piece[last..m.start()]);
                            let h = self.hold(Placeholder::Text(m.as_str().to_string()));
                            held.push_str(&h);
                            last = m.end();
                        }
                        held.push_str(&piece[last..]);
                        parts.push((held, Some(make_style(span, ul))));
                    }
                }
            }

            while parts.first().is_some_and(|(s, _)| s.trim().is_empty()) {
                parts.remove(0);
            }
            while parts.last().is_some_and(|(s, _)| s.trim().is_empty()) {
                parts.pop();
            }
            if parts.is_empty() {
                continue;
            }
            parts[0].0 = parts[0].0.trim_start().to_string();
            let last_part = parts.len() - 1;
            parts[last_part].0 = parts[last_part].0.trim_end().to_string();

            if runs.is_empty() {
                runs = parts;
            } else if runs.last().is_some_and(|(s, _)| s.ends_with('-'))
                && parts[0].0.chars().next().is_some_and(|c| c.is_lowercase())
            {
                runs.last_mut().unwrap().0.pop();
                runs.extend(parts);
            } else {
                runs.push((" ".to_string(), None));
                runs.extend(parts);
            }
        }

        let main: Style = (bold, colour, whole);
        let looks: Vec<Option<Style>> = runs
            .iter()
            .map(|(run, look)| {
                if look.is_some() && run.chars().any(|c| c.is_alphanumeric()) {
                    *look
                } else {
                    None
                }
            })
            .collect();

        let mut before: Vec<Option<Style>> = Vec::with_capacity(looks.len());
        let mut prev_look: Option<Style> = None;
        for &look in &looks {
            if look.is_some() {
                prev_look = look;
            }
            before.push(prev_look);
        }

        let mut after: Vec<Option<Style>> = vec![None; looks.len()];
        let mut next_look: Option<Style> = None;
        for i in (0..looks.len()).rev() {
            if looks[i].is_some() {
                next_look = looks[i];
            }
            after[i] = next_look;
        }

        let effective: Vec<Style> = (0..runs.len())
            .map(|i| {
                if let Some(l) = looks[i] {
                    l
                } else if before[i].is_some() && before[i] == after[i] {
                    before[i].unwrap()
                } else {
                    main
                }
            })
            .collect();

        let mut plain = String::new();
        let mut styled = String::new();
        let mut styles: Vec<Style> = Vec::new();

        let mut i = 0usize;
        while i < runs.len() {
            let look = effective[i];
            let mut text = String::new();
            while i < runs.len() && effective[i] == look {
                text.push_str(&runs[i].0);
                i += 1;
            }
            plain.push_str(&text);
            if look == main {
                styled.push_str(&text);
                continue;
            }
            let pos = match styles.iter().position(|&s| s == look) {
                Some(idx) => idx,
                None => {
                    styles.push(look);
                    styles.len() - 1
                }
            };
            let number = pos + 1;
            let inner = text.trim();
            if inner.is_empty() {
                styled.push_str(&text);
                continue;
            }
            let start = text.find(inner).unwrap_or(0);
            styled.push_str(&text[..start]);
            styled.push_str(&format!("<s{number}>{inner}</s{number}>"));
            styled.push_str(&text[start + inner.len()..]);
        }

        let plain_collapsed = collapse_ws(&plain);
        let styled_collapsed = collapse_ws(&styled);
        self.reading = Some(Reading {
            text: tighten_after_brace(&plain_collapsed),
            styled: tighten_after_brace(&styled_collapsed),
            styles,
            whole,
        });
        self.reading.as_ref().unwrap()
    }

    fn text(&self) -> &str {
        &self.reading.as_ref().expect("ensure_read called").text
    }

    fn styled(&self) -> &str {
        &self.reading.as_ref().expect("ensure_read called").styled
    }

    fn styles(&self) -> &[Style] {
        &self.reading.as_ref().expect("ensure_read called").styles
    }

    fn whole(&self) -> bool {
        self.reading.as_ref().expect("ensure_read called").whole
    }

    fn translatable(&self) -> bool {
        let stripped = placeholder_re().replace_all(self.text(), "");
        latin_word_re().is_match(&stripped)
    }

    fn restored(&self) -> (String, usize) {
        let src = self.translation.as_deref().unwrap_or("");
        let mut seen: HashSet<usize> = HashSet::new();
        let mut out = String::with_capacity(src.len());
        let mut last = 0usize;
        for caps in placeholder_re().captures_iter(src) {
            let m = caps.get(0).unwrap();
            out.push_str(&src[last..m.start()]);
            let parsed = caps.get(1).and_then(|g| g.as_str().parse::<usize>().ok());
            match parsed {
                Some(index) if index < self.placeholders.len() => {
                    seen.insert(index);
                    match &self.placeholders[index] {
                        Placeholder::Region(_) => out.push(sentinel(index)),
                        Placeholder::Text(s) => out.push_str(s),
                    }
                }
                _ => out.push_str(m.as_str()),
            }
            last = m.end();
        }
        out.push_str(&src[last..]);
        (out, self.placeholders.len() - seen.len())
    }

    fn marked(&self, text: &str) -> Option<String> {
        let style_count = self.styles().len();
        let mut out = String::with_capacity(text.len());
        let mut at = 0usize;
        let mut open = 0usize;
        let mut seen: HashSet<usize> = HashSet::new();
        for caps in own_engine::style_tag_re().captures_iter(text) {
            let m = caps.get(0).unwrap();
            let close = !caps.get(1).unwrap().as_str().is_empty();
            let number: usize = caps.get(2).unwrap().as_str().parse().ok()?;
            if !(1..=style_count).contains(&number)
                || close != (open != 0)
                || (close && number != open)
            {
                return None;
            }
            out.push_str(&text[at..m.start()]);
            let mark_cp = typeset::MARK + if close { 0 } else { number as u32 };
            out.push(char::from_u32(mark_cp)?);
            open = if close { 0 } else { number };
            seen.insert(number);
            at = m.end();
        }
        if open != 0 || seen.len() != style_count {
            return None;
        }
        out.push_str(&text[at..]);
        Some(out)
    }
}

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for (idx, word) in s.split_whitespace().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

// ============================================================================
// Single-Pass Direct Rust PageText Bundle
// ============================================================================

#[derive(Debug, Clone)]
struct GlyphInfo {
    bbox: Rect,
    origin: (f32, f32),
    size: f32,
}

struct PageText {
    rect: Rect,
    blocks: Vec<rawdict::Block>,
    ink_map: HashMap<GlyphKey, Rect>,
    trace: interp::Trace,
    drawings: Vec<Drawing>,
    bboxlog: Vec<BBoxEntry>,
    table_cells: Vec<Rect>,
    rules: Vec<Rule>,
    /// Deterministic order + lookup map of drawn non-whitespace glyphs (`_glyphs(blocks)`).
    glyphs_order: Vec<GlyphKey>,
    glyphs: HashMap<GlyphKey, GlyphInfo>,
}

impl PageText {
    fn new(doc: &Document, page_id: ObjectId) -> Self {
        metrics::READ_ALL_FACES.store(true, Ordering::Relaxed);
        let trace = interp::Tracer::new(doc)
            .with_ink(true)
            .with_bake_rotation(false)
            .page(page_id);
        let w = trace.size.0 as f32;
        let h = trace.size.1 as f32;
        let page_rect: Rect = [0.0, 0.0, w, h];

        let blocks = rawdict::page_with_options(
            &trace.glyphs,
            &trace.rules,
            &trace.metatext,
            w,
            h,
            false,
        );
        let ink_blocks = rawdict::page_with_options(
            &trace.glyphs,
            &trace.rules,
            &trace.metatext,
            w,
            h,
            true,
        );

        let mut ink_map: HashMap<GlyphKey, Rect> = HashMap::new();
        for block in &ink_blocks {
            for line in &block.lines {
                for span in &line.spans {
                    for ch in &span.chars {
                        ink_map.insert(char_at(ch), ch.bbox);
                    }
                }
            }
        }

        let drawings = draw::drawings(&trace.events, page_rect);
        let bboxlog = draw::bboxlog(&trace.events, page_rect);

        // Small-glyph-height text presence check matching src/lib.rs:95-117 & PyMuPDF table.py.
        let char_boxes: Vec<Rect> = blocks
            .iter()
            .flat_map(|b| &b.lines)
            .flat_map(|l| &l.spans)
            .flat_map(|s| &s.chars)
            .filter(|c| char::from_u32(c.c).is_some_and(|ch| !ch.is_whitespace()))
            .map(|c| {
                let [x0, y0, x1, y1] = c.bbox;
                let mid = (y0 + y1) * 0.5;
                let half = (y1 - y0) * 0.35;
                [x0, mid - half, x1, mid + half]
            })
            .collect();
        let has_text = |r: Rect| {
            char_boxes.iter().any(|cb| {
                let cx = (cb[0] + cb[2]) * 0.5;
                let cy = (cb[1] + cb[3]) * 0.5;
                cx >= r[0] && cx <= r[2] && cy >= r[1] && cy <= r[3]
            })
        };
        let table_cells = table::find_table_cells(&drawings, page_rect, &has_text);

        let mut rules = Vec::new();
        for path in &drawings {
            let [x0, y0, x1, y1] = path.rect;
            if x1 - x0 < 2.0 {
                continue;
            }
            if path.kind == "f"
                && y1 - y0 < 4.0
                && path.items.len() == 1
                && matches!(path.items[0], DrawItem::Rect(_) | DrawItem::Quad(_))
            {
                let rect = [x0, y0, x1, y1];
                let colour = path.fill.unwrap_or([0.0, 0.0, 0.0]);
                rules.push(Rule {
                    rect,
                    colour,
                    bound: rect,
                });
            } else if path.kind == "s"
                && y1 - y0 < 0.5
                && path.items.iter().all(|it| matches!(it, DrawItem::Line(_, _)))
            {
                let bound = drawing_bound(path);
                let colour = path.color.unwrap_or([0.0, 0.0, 0.0]);
                rules.push(Rule {
                    rect: [x0, bound[1], x1, bound[3]],
                    colour,
                    bound,
                });
            }
        }

        let (glyphs_order, glyphs) = extract_glyphs_ordered(&blocks);

        PageText {
            rect: page_rect,
            blocks,
            ink_map,
            trace,
            drawings,
            bboxlog,
            table_cells,
            rules,
            glyphs_order,
            glyphs,
        }
    }

    fn ink_of_parts(&self, box_r: Rect, origin: (f32, f32), key: GlyphKey) -> Rect {
        let accurate = self.ink_map.get(&key).copied().unwrap_or(box_r);
        let baseline = origin.1;
        if accurate != box_r || box_r[3] >= baseline - 0.01 {
            accurate
        } else {
            let h = box_r[3] - box_r[1];
            [
                box_r[0],
                baseline - 0.75 * h,
                box_r[2],
                baseline + 0.25 * h,
            ]
        }
    }

    fn ink_of(&self, ch: &rawdict::Char) -> Rect {
        self.ink_of_parts(ch.bbox, ch.origin, char_at(ch))
    }
}

#[inline]
fn char_at(ch: &rawdict::Char) -> GlyphKey {
    let c = char::from_u32(ch.c).unwrap_or('\u{FFFD}');
    (round_tenth_i32(ch.origin.0), round_tenth_i32(ch.origin.1), c)
}

fn extract_glyphs_ordered(blocks: &[rawdict::Block]) -> (Vec<GlyphKey>, HashMap<GlyphKey, GlyphInfo>) {
    let mut order = Vec::new();
    let mut map: HashMap<GlyphKey, GlyphInfo> = HashMap::new();
    for block in blocks {
        for line in &block.lines {
            for span in &line.spans {
                for ch in &span.chars {
                    let c = char::from_u32(ch.c).unwrap_or('\u{FFFD}');
                    if c.is_whitespace() {
                        continue;
                    }
                    let key = char_at(ch);
                    if !map.contains_key(&key) {
                        order.push(key);
                    }
                    map.insert(
                        key,
                        GlyphInfo {
                            bbox: ch.bbox,
                            origin: ch.origin,
                            size: span.style.size,
                        },
                    );
                }
            }
        }
    }
    (order, map)
}

fn extract_glyph_keys(blocks: &[rawdict::Block]) -> HashSet<GlyphKey> {
    let mut set = HashSet::new();
    for block in blocks {
        for line in &block.lines {
            for span in &line.spans {
                for ch in &span.chars {
                    let c = char::from_u32(ch.c).unwrap_or('\u{FFFD}');
                    if !c.is_whitespace() {
                        set.insert(char_at(ch));
                    }
                }
            }
        }
    }
    set
}

fn drawing_bound(path: &Drawing) -> Rect {
    let mut rect = path.rect;
    if path.kind.contains('s') {
        let w = path.width.filter(|&v| v != 0.0).unwrap_or(1.0);
        let half = w * 0.5;
        rect = [
            rect[0] - half,
            rect[1] - half,
            rect[2] + half,
            rect[3] + half,
        ];
    }
    rect
}

fn structure_elements_map(doc: &Document, page_id: ObjectId) -> HashMap<GlyphKey, usize> {
    let res = structure::elements(doc, page_id);
    let mut map = HashMap::with_capacity(res.elements.len());
    for ((rx, ry, s), uid) in res.elements {
        let mut chars = s.chars();
        if let (Some(ch), None) = (chars.next(), chars.next()) {
            map.insert((rx, ry, ch), uid);
        }
    }
    map
}

