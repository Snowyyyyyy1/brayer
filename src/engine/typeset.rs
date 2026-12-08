//! [INPUT]: depends on `icu_segmenter`, `unicode_normalization`, `crate::ttf::{FontFace, FontRegistry}`, `crate::canvas::PageCanvas`, `crate::pdf::{Document, ObjectId}`, and `crate::engine::errors::BridgeError`
//! [OUTPUT]: exports `MARK`, `MARKS`, `SENTINEL_START`, `SENTINEL_END`, `marked`, `is_sentinel`, `load_font_face`, `drawable`, `breakable`, `LineBreaks`, `advances`, `length`, `lines`, `wrap`, `lonely`, `company`, `fill`, and `fill_with_leading`
//! [POS]: UAX #14 line breaking, glyph fallback, orphan-avoiding text wrapping, and overlay text placement shared by `text_engine` and `ocr_engine`, replacing `engine-bridge/pdf2zh_bridge/typeset.py`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use icu_segmenter::LineSegmenter;
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::canonical_combining_class;

use crate::canvas::PageCanvas;
use crate::engine::errors::BridgeError;
use crate::pdf::{Document, ObjectId};
use crate::ttf::{FontFace, FontRegistry};

// ============================================================================
// Constants & Private-Use Sentinels
// ============================================================================

/// Start of private-use style-mark range in laid-out translated strings:
/// `char::from_u32(MARK)` returns to paragraph base style; `MARK + n` enters style `n`.
pub const MARK: u32 = 0xE800;

/// Number of style-mark code points reserved (`MARK..MARK + MARKS`).
pub const MARKS: u32 = 0x100;

/// Private-use range reserved for inline formula sentinels (`0xE000..0xE800`).
pub const SENTINEL_START: u32 = 0xE000;
pub const SENTINEL_END: u32 = 0xE800;

/// Fallback twins for symbols Source Han fonts lack where NFKC provides none.
pub const TWINS: &[(char, char)] = &[
    ('\u{2610}', '\u{25A1}'), // ☐ -> □
    ('\u{2714}', '\u{2713}'), // ✔ -> ✓
    ('\u{0141}', 'L'),        // Ł -> L
    ('\u{0142}', 'l'),        // ł -> l
];

/// Curly double quotes mapped to full-width parentheses for UAX #14 line breaking so
/// opening quotes stay with following text and closing quotes stay with preceding text.
pub const QUOTES: &[(char, char)] = &[
    ('\u{201C}', '\u{FF08}'), // “ -> （
    ('\u{201D}', '\u{FF09}'), // ” -> ）
];

/// Standalone operator characters whose adjacent spaces do not allow line breaks.
const OPERATORS: &[char] = &[
    '=',        // U+003D
    '\u{2260}', // ≠
    '<',        // U+003C
    '>',        // U+003E
    '\u{2264}', // ≤
    '\u{2265}', // ≥
    '\u{2248}', // ≈
    '+',        // U+002B
    '\u{2212}', // −
    '\u{00D7}', // ×
    '\u{00F7}', // ÷
    '\u{00B1}', // ±
    '\u{FF1D}', // ＝
];

/// Default leading factor for `fill` (matches `typeset.py`).
pub const DEFAULT_LEADING: f32 = 1.15;

/// Minimum font size when shrinking text inside `fill` (matches `typeset.py:314`).
const MIN_FILL_SIZE: f32 = 2.0;

/// Whether `ch` is a style mark (`MARK..MARK + MARKS`).
#[inline]
pub fn marked(ch: char) -> bool {
    let cp = ch as u32;
    (MARK..MARK + MARKS).contains(&cp)
}

/// Whether `ch` is a formula sentinel (`0xE000..0xE800`).
#[inline]
pub fn is_sentinel(ch: char) -> bool {
    let cp = ch as u32;
    (SENTINEL_START..SENTINEL_END).contains(&cp)
}

#[inline]
fn is_operator_char(ch: char) -> bool {
    OPERATORS.contains(&ch)
}

#[inline]
fn lookup_twin(ch: char) -> Option<char> {
    TWINS.iter().find_map(|&(k, v)| (k == ch).then_some(v))
}

#[inline]
fn translate_quote(ch: char) -> char {
    QUOTES
        .iter()
        .find_map(|&(k, v)| (k == ch).then_some(v))
        .unwrap_or(ch)
}

// ============================================================================
// Unicode East Asian Width (W/F) & Punctuation (P*) Tables
// ============================================================================

/// Sorted inclusive codepoint ranges where Unicode East Asian Width is `W` or `F`.
const EAST_ASIAN_WIDE_RANGES: &[(u32, u32)] = &[
    (0x1100, 0x115F), (0x231A, 0x231B), (0x2329, 0x232A), (0x23E9, 0x23EC), (0x23F0, 0x23F0),
    (0x23F3, 0x23F3), (0x25FD, 0x25FE), (0x2614, 0x2615), (0x2630, 0x2637), (0x2648, 0x2653),
    (0x267F, 0x267F), (0x268A, 0x268F), (0x2693, 0x2693), (0x26A1, 0x26A1), (0x26AA, 0x26AB),
    (0x26BD, 0x26BE), (0x26C4, 0x26C5), (0x26CE, 0x26CE), (0x26D4, 0x26D4), (0x26EA, 0x26EA),
    (0x26F2, 0x26F3), (0x26F5, 0x26F5), (0x26FA, 0x26FA), (0x26FD, 0x26FD), (0x2705, 0x2705),
    (0x270A, 0x270B), (0x2728, 0x2728), (0x274C, 0x274C), (0x274E, 0x274E), (0x2753, 0x2755),
    (0x2757, 0x2757), (0x2795, 0x2797), (0x27B0, 0x27B0), (0x27BF, 0x27BF), (0x2B1B, 0x2B1C),
    (0x2B50, 0x2B50), (0x2B55, 0x2B55), (0x2E80, 0x2E99), (0x2E9B, 0x2EF3), (0x2F00, 0x2FD5),
    (0x2FF0, 0x303E), (0x3041, 0x3096), (0x3099, 0x30FF), (0x3105, 0x312F), (0x3131, 0x318E),
    (0x3190, 0x31E5), (0x31EF, 0x321E), (0x3220, 0x3247), (0x3250, 0xA48C), (0xA490, 0xA4C6),
    (0xA960, 0xA97C), (0xAC00, 0xD7A3), (0xF900, 0xFAFF), (0xFE10, 0xFE19), (0xFE30, 0xFE52),
    (0xFE54, 0xFE66), (0xFE68, 0xFE6B), (0xFF01, 0xFF60), (0xFFE0, 0xFFE6), (0x16FE0, 0x16FE4),
    (0x16FF0, 0x16FF6), (0x17000, 0x18CD5), (0x18CFF, 0x18D1E), (0x18D80, 0x18DF2),
    (0x1AFF0, 0x1AFF3), (0x1AFF5, 0x1AFFB), (0x1AFFD, 0x1AFFE), (0x1B000, 0x1B122),
    (0x1B132, 0x1B132), (0x1B150, 0x1B152), (0x1B155, 0x1B155), (0x1B164, 0x1B167),
    (0x1B170, 0x1B2FB), (0x1D300, 0x1D356), (0x1D360, 0x1D376), (0x1F004, 0x1F004),
    (0x1F0CF, 0x1F0CF), (0x1F18E, 0x1F18E), (0x1F191, 0x1F19A), (0x1F200, 0x1F202),
    (0x1F210, 0x1F23B), (0x1F240, 0x1F248), (0x1F250, 0x1F251), (0x1F260, 0x1F265),
    (0x1F300, 0x1F320), (0x1F32D, 0x1F335), (0x1F337, 0x1F37C), (0x1F37E, 0x1F393),
    (0x1F3A0, 0x1F3CA), (0x1F3CF, 0x1F3D3), (0x1F3E0, 0x1F3F0), (0x1F3F4, 0x1F3F4),
    (0x1F3F8, 0x1F43E), (0x1F440, 0x1F440), (0x1F442, 0x1F4FC), (0x1F4FF, 0x1F53D),
    (0x1F54B, 0x1F54E), (0x1F550, 0x1F567), (0x1F57A, 0x1F57A), (0x1F595, 0x1F596),
    (0x1F5A4, 0x1F5A4), (0x1F5FB, 0x1F64F), (0x1F680, 0x1F6C5), (0x1F6CC, 0x1F6CC),
    (0x1F6D0, 0x1F6D2), (0x1F6D5, 0x1F6D8), (0x1F6DC, 0x1F6DF), (0x1F6EB, 0x1F6EC),
    (0x1F6F4, 0x1F6FC), (0x1F7E0, 0x1F7EB), (0x1F7F0, 0x1F7F0), (0x1F90C, 0x1F93A),
    (0x1F93C, 0x1F945), (0x1F947, 0x1F9FF), (0x1FA70, 0x1FA7C), (0x1FA80, 0x1FA8A),
    (0x1FA8E, 0x1FAC6), (0x1FAC8, 0x1FAC8), (0x1FACD, 0x1FADC), (0x1FADF, 0x1FAEA),
    (0x1FAEF, 0x1FAF8), (0x20000, 0x2FFFD), (0x30000, 0x3FFFD),
];

/// Sorted inclusive codepoint ranges where Unicode General Category starts with `P` (punctuation).
const UNICODE_PUNCT_RANGES: &[(u32, u32)] = &[
    (0x0021, 0x0023), (0x0025, 0x002A), (0x002C, 0x002F), (0x003A, 0x003B), (0x003F, 0x0040),
    (0x005B, 0x005D), (0x005F, 0x005F), (0x007B, 0x007B), (0x007D, 0x007D), (0x00A1, 0x00A1),
    (0x00A7, 0x00A7), (0x00AB, 0x00AB), (0x00B6, 0x00B7), (0x00BB, 0x00BB), (0x00BF, 0x00BF),
    (0x037E, 0x037E), (0x0387, 0x0387), (0x055A, 0x055F), (0x0589, 0x058A), (0x05BE, 0x05BE),
    (0x05C0, 0x05C0), (0x05C3, 0x05C3), (0x05C6, 0x05C6), (0x05F3, 0x05F4), (0x0609, 0x060A),
    (0x060C, 0x060D), (0x061B, 0x061B), (0x061D, 0x061F), (0x066A, 0x066D), (0x06D4, 0x06D4),
    (0x0700, 0x070D), (0x07F7, 0x07F9), (0x0830, 0x083E), (0x085E, 0x085E), (0x0964, 0x0965),
    (0x0970, 0x0970), (0x09FD, 0x09FD), (0x0A76, 0x0A76), (0x0AF0, 0x0AF0), (0x0C77, 0x0C77),
    (0x0C84, 0x0C84), (0x0DF4, 0x0DF4), (0x0E4F, 0x0E4F), (0x0E5A, 0x0E5B), (0x0F04, 0x0F12),
    (0x0F14, 0x0F14), (0x0F3A, 0x0F3D), (0x0F85, 0x0F85), (0x0FD0, 0x0FD4), (0x0FD9, 0x0FDA),
    (0x104A, 0x104F), (0x10FB, 0x10FB), (0x1360, 0x1368), (0x1400, 0x1400), (0x166E, 0x166E),
    (0x169B, 0x169C), (0x16EB, 0x16ED), (0x1735, 0x1736), (0x17D4, 0x17D6), (0x17D8, 0x17DA),
    (0x1800, 0x180A), (0x1944, 0x1945), (0x1A1E, 0x1A1F), (0x1AA0, 0x1AA6), (0x1AA8, 0x1AAD),
    (0x1B4E, 0x1B4F), (0x1B5A, 0x1B60), (0x1B7D, 0x1B7F), (0x1BFC, 0x1BFF), (0x1C3B, 0x1C3F),
    (0x1C7E, 0x1C7F), (0x1CC0, 0x1CC7), (0x1CD3, 0x1CD3), (0x2010, 0x2027), (0x2030, 0x2043),
    (0x2045, 0x2051), (0x2053, 0x205E), (0x207D, 0x207E), (0x208D, 0x208E), (0x2308, 0x230B),
    (0x2329, 0x232A), (0x2768, 0x2775), (0x27C5, 0x27C6), (0x27E6, 0x27EF), (0x2983, 0x2998),
    (0x29D8, 0x29DB), (0x29FC, 0x29FD), (0x2CF9, 0x2CFC), (0x2CFE, 0x2CFF), (0x2D70, 0x2D70),
    (0x2E00, 0x2E2E), (0x2E30, 0x2E4F), (0x2E52, 0x2E5D), (0x3001, 0x3003), (0x3008, 0x3011),
    (0x3014, 0x301F), (0x3030, 0x3030), (0x303D, 0x303D), (0x30A0, 0x30A0), (0x30FB, 0x30FB),
    (0xA4FE, 0xA4FF), (0xA60D, 0xA60F), (0xA673, 0xA673), (0xA67E, 0xA67E), (0xA6F2, 0xA6F7),
    (0xA874, 0xA877), (0xA8CE, 0xA8CF), (0xA8F8, 0xA8FA), (0xA8FC, 0xA8FC), (0xA92E, 0xA92F),
    (0xA95F, 0xA95F), (0xA9C1, 0xA9CD), (0xA9DE, 0xA9DF), (0xAA5C, 0xAA5F), (0xAADE, 0xAADF),
    (0xAAF0, 0xAAF1), (0xABEB, 0xABEB), (0xFD3E, 0xFD3F), (0xFE10, 0xFE19), (0xFE30, 0xFE52),
    (0xFE54, 0xFE61), (0xFE63, 0xFE63), (0xFE68, 0xFE68), (0xFE6A, 0xFE6B), (0xFF01, 0xFF03),
    (0xFF05, 0xFF0A), (0xFF0C, 0xFF0F), (0xFF1A, 0xFF1B), (0xFF1F, 0xFF20), (0xFF3B, 0xFF3D),
    (0xFF3F, 0xFF3F), (0xFF5B, 0xFF5B), (0xFF5D, 0xFF5D), (0xFF5F, 0xFF65), (0x10100, 0x10102),
    (0x1039F, 0x1039F), (0x103D0, 0x103D0), (0x1056F, 0x1056F), (0x10857, 0x10857),
    (0x1091F, 0x1091F), (0x1093F, 0x1093F), (0x10A50, 0x10A58), (0x10A7F, 0x10A7F),
    (0x10AF0, 0x10AF6), (0x10B39, 0x10B3F), (0x10B99, 0x10B9C), (0x10D6E, 0x10D6E),
    (0x10EAD, 0x10EAD), (0x10ED0, 0x10ED0), (0x10F55, 0x10F59), (0x10F86, 0x10F89),
    (0x11047, 0x1104D), (0x110BB, 0x110BC), (0x110BE, 0x110C1), (0x11140, 0x11143),
    (0x11174, 0x11175), (0x111C5, 0x111C8), (0x111CD, 0x111CD), (0x111DB, 0x111DB),
    (0x111DD, 0x111DF), (0x11238, 0x1123D), (0x112A9, 0x112A9), (0x113D4, 0x113D5),
    (0x113D7, 0x113D8), (0x1144B, 0x1144F), (0x1145A, 0x1145B), (0x1145D, 0x1145D),
    (0x114C6, 0x114C6), (0x115C1, 0x115D7), (0x11641, 0x11643), (0x11660, 0x1166C),
    (0x116B9, 0x116B9), (0x1173C, 0x1173E), (0x1183B, 0x1183B), (0x11944, 0x11946),
    (0x119E2, 0x119E2), (0x11A3F, 0x11A46), (0x11A9A, 0x11A9C), (0x11A9E, 0x11AA2),
    (0x11B00, 0x11B09), (0x11BE1, 0x11BE1), (0x11C41, 0x11C45), (0x11C70, 0x11C71),
    (0x11EF7, 0x11EF8), (0x11F43, 0x11F4F), (0x11FFF, 0x11FFF), (0x12470, 0x12474),
    (0x12FF1, 0x12FF2), (0x16A6E, 0x16A6F), (0x16AF5, 0x16AF5), (0x16B37, 0x16B3B),
    (0x16B44, 0x16B44), (0x16D6D, 0x16D6F), (0x16E97, 0x16E9A), (0x16FE2, 0x16FE2),
    (0x1BC9F, 0x1BC9F), (0x1DA87, 0x1DA8B), (0x1E5FF, 0x1E5FF), (0x1E95E, 0x1E95F),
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
fn is_wide(ch: char) -> bool {
    in_ranges(ch as u32, EAST_ASIAN_WIDE_RANGES)
}

#[inline]
fn is_punctuation(ch: char) -> bool {
    in_ranges(ch as u32, UNICODE_PUNCT_RANGES)
}

#[inline]
fn is_private_use(ch: char) -> bool {
    matches!(
        ch as u32,
        0xE000..=0xF8FF | 0xF0000..=0xFFFFD | 0x100000..=0x10FFFD
    )
}

// ============================================================================
// Process-Wide Font Face Cache
// ============================================================================

/// Loads and caches a TrueType `FontFace` by path for the lifetime of the process.
pub fn load_font_face(path: &Path) -> Result<Arc<FontFace>, BridgeError> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<FontFace>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));

    {
        let guard = cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(face) = guard.get(path) {
            return Ok(Arc::clone(face));
        }
    }

    let loaded = Arc::new(FontFace::from_file(path)?);
    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let entry = guard
        .entry(path.to_path_buf())
        .or_insert_with(|| Arc::clone(&loaded));
    Ok(Arc::clone(entry))
}

// ============================================================================
// Drawable Glyph Sanitization
// ============================================================================

/// Prepares `text` for drawing with `face`:
/// - Collapses runs of whitespace (including line breaks) into single ASCII spaces.
/// - Preserves style marks (`MARK..MARK + MARKS`) and formula sentinels (`0xE000..0xE800`).
/// - Replaces characters missing from `face` via `TWINS`, NFKC, or NFKD base letters when
///   `face` has glyphs for every character of the replacement; leaves unresolvable characters
///   intact so `.notdef` remains detectable by the quality gate.
pub fn drawable(text: &str, face: &FontFace) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::with_capacity(collapsed.len());

    for ch in collapsed.chars() {
        if (ch.is_control() && !ch.is_whitespace())
            || matches!(
                ch,
                '\u{00AD}' | '\u{200B}'..='\u{200F}' | '\u{2028}'..='\u{202F}' | '\u{FEFF}'
            )
        {
            continue;
        }
        if ch.is_whitespace() || marked(ch) || is_sentinel(ch) || face.has_glyph(ch) != 0 {
            out.push(ch);
            continue;
        }

        if let Some(twin) = lookup_twin(ch)
            && twin != ch
            && face.has_glyph(twin) != 0
        {
            out.push(twin);
            continue;
        }

        let nfkc: String = ch.nfkc().collect();
        if !nfkc.is_empty()
            && !is_same_single_char(&nfkc, ch)
            && nfkc.chars().all(|c| face.has_glyph(c) != 0)
        {
            out.push_str(&nfkc);
            continue;
        }

        let bare: String = ch
            .nfkd()
            .filter(|&c| canonical_combining_class(c) == 0)
            .collect();
        if !bare.is_empty()
            && !is_same_single_char(&bare, ch)
            && bare.chars().all(|c| face.has_glyph(c) != 0)
        {
            out.push_str(&bare);
            continue;
        }

        out.push(ch);
    }

    out
}

#[inline]
fn is_same_single_char(s: &str, ch: char) -> bool {
    let mut chars = s.chars();
    chars.next() == Some(ch) && chars.next().is_none()
}

// ============================================================================
// UAX #14 Line Breaking
// ============================================================================

/// Shared UAX #14 line segmenter (compiled data borrowed with `'static` lifetime).
fn line_segmenter() -> &'static icu_segmenter::LineSegmenterBorrowed<'static> {
    static SEG: OnceLock<icu_segmenter::LineSegmenterBorrowed<'static>> = OnceLock::new();
    SEG.get_or_init(|| LineSegmenter::new_auto(Default::default()))
}

/// Precomputed UAX #14 line-break state for one string, avoiding repeated segmentation when
/// probing multiple break candidates (e.g. `text_engine::cut_to_widths`).
pub(crate) struct LineBreaks {
    chars: Vec<char>,
    breaks: HashSet<usize>,
}

impl LineBreaks {
    pub(crate) fn new(text: &str) -> Self {
        let chars: Vec<char> = text.chars().collect();
        let breaks = compute_breaks(&chars);
        Self { chars, breaks }
    }

    #[inline]
    pub(crate) fn breakable(&self, at_char_idx: usize) -> bool {
        breakable_with_breaks(&self.chars, at_char_idx, &self.breaks)
    }

    #[inline]
    pub(crate) fn company(&self, previous: usize, start: usize) -> usize {
        company_with_breaks(&self.chars, previous, start, &self.breaks)
    }
}

/// Computes allowed UAX #14 line-break **character** indices for `chars`,
/// stripping style marks before segmentation and translating curly quotes to full-width brackets.
fn compute_breaks(chars: &[char]) -> HashSet<usize> {
    let segmenter = line_segmenter();
    let mark_close = char::from_u32(MARK).expect("valid MARK scalar");

    let mut kept_char_indices: Vec<usize> = Vec::with_capacity(chars.len());
    let mut bare_translated = String::with_capacity(chars.len() * 3);
    let mut byte_to_kept_pos: HashMap<usize, usize> = HashMap::with_capacity(chars.len() + 1);

    for (idx, &ch) in chars.iter().enumerate() {
        if !marked(ch) {
            byte_to_kept_pos.insert(bare_translated.len(), kept_char_indices.len());
            kept_char_indices.push(idx);
            bare_translated.push(translate_quote(ch));
        }
    }
    let total_bytes = bare_translated.len();
    byte_to_kept_pos.insert(total_bytes, kept_char_indices.len());

    let has_marks = kept_char_indices.len() != chars.len();
    let mut found = HashSet::new();

    for byte_offset in segmenter.segment_str(&bare_translated) {
        if byte_offset == 0 {
            continue;
        }
        let Some(&kept_pos) = byte_to_kept_pos.get(&byte_offset) else {
            continue;
        };
        let mut end = if kept_pos < kept_char_indices.len() {
            kept_char_indices[kept_pos]
        } else {
            chars.len()
        };
        if has_marks {
            while end > 0 && marked(chars[end - 1]) && chars[end - 1] != mark_close {
                end -= 1;
            }
        }
        found.insert(end);
    }

    found
}

fn is_operator_run(chars: &[char], start: usize, step: isize) -> bool {
    let len = chars.len() as isize;
    let mut pos = start as isize;
    let mut steps = 0usize;
    while pos >= 0 && pos < len && is_operator_char(chars[pos as usize]) {
        pos += step;
        steps += 1;
    }
    if steps == 0 {
        return false;
    }
    pos < 0 || pos >= len || chars[pos as usize].is_whitespace()
}

fn breakable_with_breaks(chars: &[char], end: usize, breaks: &HashSet<usize>) -> bool {
    if end == 0 || end >= chars.len() {
        return false;
    }
    if chars[end - 1] == '/' && (chars[end].is_ascii_digit() || chars[end] == '(') {
        return false;
    }

    let mut before = end;
    while before > 0 && chars[before - 1].is_whitespace() {
        before -= 1;
    }
    let mut after = end;
    while after < chars.len() && chars[after].is_whitespace() {
        after += 1;
    }

    if before < after {
        let left_op = before > 0 && is_operator_run(chars, before - 1, -1);
        let right_op = after < chars.len() && is_operator_run(chars, after, 1);
        if left_op || right_op {
            return false;
        }
    }

    if breaks.contains(&after) {
        return true;
    }
    after > 0
        && chars[after - 1].is_whitespace()
        && after + 3 <= chars.len()
        && chars[after] == '.'
        && chars[after + 1] == '.'
        && chars[after + 2] == '.'
}

/// Returns whether a line may break before character index `at_char_idx` in `text`,
/// applying Unicode UAX #14 (`icu_segmenter`), curly-quote pairing, fraction-slash protection,
/// standalone operator-space protection, and dot-leader breaking.
pub fn breakable(text: &str, at_char_idx: usize) -> bool {
    let chars: Vec<char> = text.chars().collect();
    if at_char_idx == 0 || at_char_idx >= chars.len() {
        return false;
    }
    let breaks = compute_breaks(&chars);
    breakable_with_breaks(&chars, at_char_idx, &breaks)
}

// ============================================================================
// Orphan Detection & Company Pulling
// ============================================================================

/// Returns whether `line` contains only a single wide (CJK/full-width) non-PUA character
/// aside from whitespace, style marks, and punctuation.
pub fn lonely(line: &str) -> bool {
    let mut single: Option<char> = None;
    for ch in line.chars() {
        if ch.is_whitespace() || marked(ch) || is_punctuation(ch) {
            continue;
        }
        if single.is_some() {
            return false;
        }
        single = Some(ch);
    }
    matches!(single, Some(ch) if is_wide(ch) && !is_private_use(ch))
}

#[inline]
fn joined(before: char, after: char) -> bool {
    let word = before.is_ascii_alphanumeric() && after.is_ascii_alphanumeric();
    word || (before.is_ascii_digit() && matches!(after, '.' | ',' | '%'))
        || (matches!(before, '.' | ',') && after.is_ascii_digit())
}

fn company_with_breaks(
    chars: &[char],
    previous: usize,
    start: usize,
    breaks: &HashSet<usize>,
) -> usize {
    if start >= chars.len() || previous >= start {
        return start;
    }
    let tail: String = chars[start..].iter().collect();
    if !lonely(&tail) {
        return start;
    }

    for cut in (previous.saturating_add(2)..start).rev() {
        let mut before_end = cut;
        loop {
            while before_end > 0 && chars[before_end - 1].is_whitespace() {
                before_end -= 1;
            }
            if before_end > 0 && marked(chars[before_end - 1]) {
                before_end -= 1;
            } else {
                break;
            }
        }
        if before_end == 0 {
            continue;
        }
        let before_ch = chars[before_end - 1];
        let after_ch = chars[cut..].iter().copied().find(|&c| !marked(c));
        let meets_wide = is_wide(before_ch) || after_ch.is_some_and(is_wide);
        if meets_wide && breakable_with_breaks(chars, cut, breaks) {
            let candidate_tail: String = chars[cut..].iter().collect();
            if !lonely(&candidate_tail) {
                return cut;
            }
        }
    }

    start
}

/// Returns an adjusted character start index for the last line (`text[start..]`, following a line
/// starting at `previous`) so a lonely single CJK character pulls company from the line above.
pub fn company(text: &str, previous: usize, start: usize) -> usize {
    let chars: Vec<char> = text.chars().collect();
    let breaks = compute_breaks(&chars);
    company_with_breaks(&chars, previous, start, &breaks)
}

// ============================================================================
// Measurement, Line Slicing & Greedy Wrapping
// ============================================================================

/// Returns the horizontal advance (in points) for each character in `text`.
/// Style marks have advance `0.0` and switch the active face when mapped in `faces`;
/// inline box sentinels in `boxes` advance by `boxes[ch] * size`.
pub fn advances(
    text: &str,
    face: &FontFace,
    size: f32,
    boxes: Option<&HashMap<char, f32>>,
    faces: Option<&HashMap<char, Arc<FontFace>>>,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(text.chars().count());
    let mut current: &FontFace = face;
    for ch in text.chars() {
        if marked(ch) {
            current = faces
                .and_then(|map| map.get(&ch))
                .map(|arc| arc.as_ref())
                .unwrap_or(face);
            out.push(0.0);
        } else if let Some(em_width) = boxes.and_then(|map| map.get(&ch)) {
            out.push(*em_width * size);
        } else {
            out.push(current.char_width(ch, size));
        }
    }
    out
}

/// Returns total horizontal advance (in points) of `text` at `size`.
pub fn length(
    text: &str,
    face: &FontFace,
    size: f32,
    boxes: Option<&HashMap<char, f32>>,
    faces: Option<&HashMap<char, Arc<FontFace>>>,
) -> f32 {
    let has_marks = text.chars().any(marked);
    let has_boxes = boxes.is_some_and(|map| !map.is_empty() && text.chars().any(|c| map.contains_key(&c)));
    if !has_marks && !has_boxes {
        return face.text_length(text, size);
    }
    advances(text, face, size, boxes, faces).into_iter().sum()
}

fn trim_preserving_marks(chars: &[char]) -> String {
    let mut start = 0usize;
    let mut end = chars.len();
    while start < end && (chars[start].is_whitespace() || marked(chars[start])) {
        start += 1;
    }
    while end > start && (chars[end - 1].is_whitespace() || marked(chars[end - 1])) {
        end -= 1;
    }
    if start == end {
        return String::new();
    }
    let mut out = String::with_capacity(end - start);
    for &ch in &chars[..start] {
        if marked(ch) {
            out.push(ch);
        }
    }
    for &ch in &chars[start..end] {
        out.push(ch);
    }
    for &ch in &chars[end..] {
        if marked(ch) {
            out.push(ch);
        }
    }
    out
}

/// Cuts `text` into lines at character indices `starts`, trimming edge spaces while keeping
/// style marks and re-opening an active style run at the start of any continued line.
pub fn lines(text: &str, starts: &[usize]) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    lines_from_chars(&chars, starts)
}

fn lines_from_chars(chars: &[char], starts: &[usize]) -> Vec<String> {
    if starts.is_empty() {
        return Vec::new();
    }
    let mark_close = char::from_u32(MARK).expect("valid MARK scalar");
    let mut out = Vec::with_capacity(starts.len());
    let mut run: Option<char> = None;

    for (idx, &raw_start) in starts.iter().enumerate() {
        let start = raw_start.min(chars.len());
        let end = starts
            .get(idx + 1)
            .copied()
            .unwrap_or(chars.len())
            .min(chars.len());
        if end < start {
            out.push(String::new());
            continue;
        }
        let slice = &chars[start..end];
        let line = trim_preserving_marks(slice);
        let emitted = match run {
            Some(m) if !line.is_empty() && !line.starts_with(m) => {
                let mut prefixed = String::with_capacity(m.len_utf8() + line.len());
                prefixed.push(m);
                prefixed.push_str(&line);
                prefixed
            }
            _ => line,
        };
        out.push(emitted);
        for &ch in slice {
            if marked(ch) {
                run = if ch == mark_close { None } else { Some(ch) };
            }
        }
    }
    out
}

/// Greedy UAX #14 line wrapper: first line fits within `first_width`, subsequent lines within
/// `rest_width`, pulling company onto a lonely single-character CJK last line when it fits.
pub fn wrap(
    text: &str,
    face: &FontFace,
    size: f32,
    first_width: f32,
    rest_width: f32,
    boxes: Option<&HashMap<char, f32>>,
    faces: Option<&HashMap<char, Arc<FontFace>>>,
) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    if !size.is_finite() || size < 0.0 || !first_width.is_finite() || !rest_width.is_finite() {
        let trimmed = trim_preserving_marks(&chars);
        return if trimmed.is_empty() {
            Vec::new()
        } else {
            vec![trimmed]
        };
    }

    let widths = advances(text, face, size, boxes, faces);
    let breaks = compute_breaks(&chars);
    let mut starts: Vec<usize> = Vec::new();
    let mut start = 0usize;

    while start < chars.len() {
        let room = if starts.is_empty() {
            first_width
        } else {
            rest_width
        };
        let mut end = start;
        let mut used = 0.0f32;
        while end < chars.len() {
            let width = widths[end];
            if used + width > room && end > start {
                break;
            }
            used += width;
            end += 1;
        }
        if end < chars.len() {
            let mut cut = end;
            while cut > start + 1 && !breakable_with_breaks(&chars, cut, &breaks) {
                cut -= 1;
            }
            if cut <= start + 1 {
                cut = end;
                while cut > start + 1 && joined(chars[cut - 1], chars[cut]) {
                    cut -= 1;
                }
            }
            if cut > start + 1 {
                end = cut;
            }
        }
        starts.push(start);
        start = end;
        while start < chars.len() && chars[start].is_whitespace() {
            start += 1;
        }
    }

    if starts.len() > 1 {
        let prev = starts[starts.len() - 2];
        let last = starts[starts.len() - 1];
        let cut = company_with_breaks(&chars, prev, last, &breaks);
        if cut < last {
            let candidate_lines = lines_from_chars(&chars, &[0, cut]);
            if let Some(last_line) = candidate_lines.get(1)
                && length(last_line, face, size, boxes, faces) <= rest_width
            {
                *starts.last_mut().expect("non-empty starts") = cut;
            }
        }
    }

    lines_from_chars(&chars, &starts)
        .into_iter()
        .filter(|line| !line.is_empty())
        .collect()
}

// ============================================================================
// Overlay Box Fill (`ocr_engine`)
// ============================================================================

/// Writes `text` into top-down `rect = [x0, y0, x1, y1]` using `DEFAULT_LEADING` (`1.15`),
/// shrinking font size iteratively down to `4.0` until wrapped lines fit vertically.
#[allow(clippy::too_many_arguments)]
pub fn fill(
    canvas: &mut PageCanvas,
    registry: &mut FontRegistry,
    doc: &mut Document,
    page_id: ObjectId,
    rect: [f32; 4],
    text: &str,
    font_path: &Path,
    size: f32,
    rgb: [f32; 3],
) -> Result<(), BridgeError> {
    fill_with_leading(
        canvas,
        registry,
        doc,
        page_id,
        rect,
        text,
        font_path,
        size,
        rgb,
        DEFAULT_LEADING,
    )
}

/// Same as [`fill`] with an explicit line-leading multiplier.
#[allow(clippy::too_many_arguments)]
pub fn fill_with_leading(
    canvas: &mut PageCanvas,
    registry: &mut FontRegistry,
    doc: &mut Document,
    page_id: ObjectId,
    rect: [f32; 4],
    text: &str,
    font_path: &Path,
    size: f32,
    rgb: [f32; 3],
    leading: f32,
) -> Result<(), BridgeError> {
    if rect.iter().any(|v| !v.is_finite())
        || !size.is_finite()
        || !leading.is_finite()
        || rgb.iter().any(|v| !v.is_finite())
    {
        return Err(BridgeError::Value(
            "non-finite float passed to typeset::fill".to_string(),
        ));
    }
    if size <= 0.0 || leading <= 0.0 {
        return Err(BridgeError::Value(format!(
            "typeset::fill requires positive size and leading, got size={size}, leading={leading}"
        )));
    }

    let x0 = rect[0];
    let y0 = rect[1];
    let width = rect[2] - rect[0];
    let height = rect[3] - rect[1];
    if width <= 0.0 || height <= 0.0 {
        return Ok(());
    }

    let face = load_font_face(font_path)?;
    let clean = drawable(text, &face);
    if clean.is_empty() {
        return Ok(());
    }

    let mut cur_size = size;
    let mut wrapped = wrap(&clean, &face, cur_size, width, width, None, None);
    while (wrapped.len() as f32) * cur_size * leading > height && cur_size > MIN_FILL_SIZE {
        cur_size = (cur_size * 0.95).max(MIN_FILL_SIZE);
        wrapped = wrap(&clean, &face, cur_size, width, width, None, None);
    }

    let font_name = resolve_overlay_font_name(registry, &face);
    registry.use_on_page(doc, page_id, &font_name, Arc::clone(&face))?;

    for (index, line) in wrapped.iter().enumerate() {
        let baseline = y0 + cur_size * (0.88 + (index as f32) * leading);
        let encoded = registry.encode_text(&font_name, line)?;
        canvas.draw_text_hex([x0, baseline], &font_name, &encoded, cur_size, rgb, 0)?;
    }

    Ok(())
}

fn resolve_overlay_font_name(registry: &FontRegistry, face: &Arc<FontFace>) -> String {
    match registry.face("zh") {
        None => "zh".to_string(),
        Some(existing)
            if Arc::ptr_eq(existing, face)
                || existing.bytes().as_ref() == face.bytes().as_ref() =>
        {
            "zh".to_string()
        }
        Some(_) => {
            let mut idx = 1usize;
            loop {
                let candidate = format!("zh{idx}");
                match registry.face(&candidate) {
                    None => return candidate,
                    Some(existing)
                        if Arc::ptr_eq(existing, face)
                            || existing.bytes().as_ref() == face.bytes().as_ref() =>
                    {
                        return candidate;
                    }
                    Some(_) => idx += 1,
                }
            }
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::{Dictionary, Object};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Builds a minimal valid TrueType (`glyf`) font binary mapping each `(char, advance_units)`
    /// pair in `glyphs` to a distinct non-zero GID via a `cmap` format-4 BMP subtable.
    fn build_synthetic_ttf(glyphs: &[(char, u16)]) -> Vec<u8> {
        let mut sorted: Vec<(u16, u16)> = glyphs
            .iter()
            .filter_map(|&(ch, adv)| u16::try_from(ch as u32).ok().map(|cp| (cp, adv)))
            .collect();
        sorted.sort_by_key(|&(cp, _)| cp);
        sorted.dedup_by_key(|item| item.0);

        let num_glyphs = (sorted.len() + 1) as u16; // GID 0 is .notdef

        // head (54 bytes)
        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm = 1000
        head[40..42].copy_from_slice(&1000i16.to_be_bytes()); // xMax
        head[42..44].copy_from_slice(&800i16.to_be_bytes()); // yMax
        head[50..52].copy_from_slice(&0i16.to_be_bytes()); // indexToLocFormat = short (0)

        // hhea (36 bytes)
        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        hhea[4..6].copy_from_slice(&800i16.to_be_bytes());
        hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes());
        hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());

        // maxp (6 bytes, version 1.0 needs 32 bytes)
        let mut maxp = vec![0u8; 32];
        maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());

        // hmtx: 4 bytes per glyph (advanceWidth u16, lsb i16)
        let mut hmtx = Vec::with_capacity(usize::from(num_glyphs) * 4);
        hmtx.extend_from_slice(&500u16.to_be_bytes()); // .notdef advance
        hmtx.extend_from_slice(&0i16.to_be_bytes());
        for &(_, adv) in &sorted {
            hmtx.extend_from_slice(&adv.to_be_bytes());
            hmtx.extend_from_slice(&0i16.to_be_bytes());
        }

        // loca (short format: (num_glyphs + 1) * 2 bytes, all zero offsets = empty outlines)
        let loca = vec![0u8; (usize::from(num_glyphs) + 1) * 2];
        // glyf (minimal 4-byte placeholder)
        let glyf = vec![0u8; 4];

        // cmap format 4 subtable (one segment per codepoint + sentinel 0xFFFF)
        let seg_count = (sorted.len() + 1) as u16;
        let seg_count_x2 = seg_count * 2;
        let mut end_codes = Vec::with_capacity(usize::from(seg_count));
        let mut start_codes = Vec::with_capacity(usize::from(seg_count));
        let mut id_deltas = Vec::with_capacity(usize::from(seg_count));
        for (idx, &(cp, _)) in sorted.iter().enumerate() {
            let gid = (idx + 1) as i32;
            let delta = (gid - i32::from(cp)) as i16;
            end_codes.push(cp);
            start_codes.push(cp);
            id_deltas.push(delta);
        }
        end_codes.push(0xFFFF);
        start_codes.push(0xFFFF);
        id_deltas.push(1i16);

        let subtable_len = 16 + usize::from(seg_count) * 8;
        let mut fmt4 = Vec::with_capacity(subtable_len);
        fmt4.extend_from_slice(&4u16.to_be_bytes()); // format
        fmt4.extend_from_slice(&(subtable_len as u16).to_be_bytes());
        fmt4.extend_from_slice(&0u16.to_be_bytes()); // language
        fmt4.extend_from_slice(&seg_count_x2.to_be_bytes());
        fmt4.extend_from_slice(&0u16.to_be_bytes()); // searchRange
        fmt4.extend_from_slice(&0u16.to_be_bytes()); // entrySelector
        fmt4.extend_from_slice(&0u16.to_be_bytes()); // rangeShift
        for v in &end_codes {
            fmt4.extend_from_slice(&v.to_be_bytes());
        }
        fmt4.extend_from_slice(&0u16.to_be_bytes()); // reservedPad
        for v in &start_codes {
            fmt4.extend_from_slice(&v.to_be_bytes());
        }
        for v in &id_deltas {
            fmt4.extend_from_slice(&v.to_be_bytes());
        }
        for _ in 0..seg_count {
            fmt4.extend_from_slice(&0u16.to_be_bytes()); // idRangeOffset = 0
        }

        // cmap header (4 bytes) + 1 encoding record (8 bytes: platform 3, encoding 1, offset 12)
        let mut cmap = Vec::with_capacity(12 + fmt4.len());
        cmap.extend_from_slice(&0u16.to_be_bytes()); // version
        cmap.extend_from_slice(&1u16.to_be_bytes()); // numTables
        cmap.extend_from_slice(&3u16.to_be_bytes()); // Windows
        cmap.extend_from_slice(&1u16.to_be_bytes()); // Unicode BMP
        cmap.extend_from_slice(&12u32.to_be_bytes()); // offset
        cmap.extend_from_slice(&fmt4);

        // Assemble SFNT container with tables sorted by tag.
        let mut tables: Vec<([u8; 4], Vec<u8>)> = vec![
            (*b"cmap", cmap),
            (*b"glyf", glyf),
            (*b"head", head),
            (*b"hhea", hhea),
            (*b"hmtx", hmtx),
            (*b"loca", loca),
            (*b"maxp", maxp),
        ];
        tables.sort_by_key(|(tag, _)| *tag);

        let num_tables = tables.len() as u16;
        let header_size = 12 + usize::from(num_tables) * 16;
        let mut out = Vec::new();
        out.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // sfntVersion (TrueType)
        out.extend_from_slice(&num_tables.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());

        let mut offset = header_size;
        for (tag, data) in &tables {
            out.extend_from_slice(tag);
            out.extend_from_slice(&0u32.to_be_bytes()); // checksum
            out.extend_from_slice(&(offset as u32).to_be_bytes());
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            offset += (data.len() + 3) & !3;
        }
        for (_, data) in &tables {
            out.extend_from_slice(data);
            while out.len() % 4 != 0 {
                out.push(0);
            }
        }
        out
    }

    fn test_face() -> Arc<FontFace> {
        let mut glyphs: Vec<(char, u16)> = Vec::new();
        // Printable ASCII: width 500 (0.5 em)
        for b in 0x20u8..=0x7Eu8 {
            glyphs.push((b as char, 500));
        }
        // Fallback target symbols
        glyphs.push(('□', 1000));
        glyphs.push(('✓', 1000));
        // CJK sample chars and full-width punctuation: width 1000 (1.0 em)
        for ch in "测验试控制研究的检验效能零假设译准确率为类工具有引用后面的字你好世界，。、（）“”".chars() {
            glyphs.push((ch, 1000));
        }
        let bytes = build_synthetic_ttf(&glyphs);
        Arc::new(FontFace::from_bytes(Arc::from(bytes)).expect("valid synthetic TTF"))
    }

    #[test]
    fn breakable_protects_numbers_quotes_operators_and_slashes() {
        // Numbers must never split across decimal point, comma, or percent
        for num in ["0.72", "73.33", "10%", "1,000"] {
            let count = num.chars().count();
            for i in 1..count {
                assert!(
                    !breakable(num, i),
                    "should not break inside number '{num}' at {i}"
                );
            }
        }

        // Curly quotes act as paired brackets: allow before “ and after ”, forbid after “ and before ”
        let quoted = "前“引用”后";
        // Chars: 0:前, 1:“, 2:引, 3:用, 4:”, 5:后
        assert!(breakable(quoted, 1), "should break before opening quote");
        assert!(!breakable(quoted, 2), "must not break after opening quote");
        assert!(!breakable(quoted, 4), "must not break before closing quote");
        assert!(breakable(quoted, 5), "should break after closing quote");

        // Regression from typeset.py docstring (L03 page 5): "…”这样的查询" breaks right after ”
        let regression = "…”这样的查询";
        assert!(!breakable(regression, 1), "must not break before closing quote");
        assert!(breakable(regression, 2), "should break right after closing quote");

        // Spaces beside standalone operators must not break
        let formula = "a + b";
        assert!(!breakable(formula, 1), "no break before space before '+'");
        assert!(!breakable(formula, 2), "no break before '+'");
        assert!(!breakable(formula, 3), "no break before space after '+'");
        assert!(!breakable(formula, 4), "no break after '+ '");

        let hr = "HR = 1 vs";
        // Chars: 0:H 1:R 2:' ' 3:= 4:' ' 5:1 6:' ' 7:v 8:s
        assert!(!breakable(hr, 2));
        assert!(!breakable(hr, 3));
        assert!(!breakable(hr, 4));
        assert!(!breakable(hr, 5));
        assert!(breakable(hr, 7), "space before 'vs' is breakable");

        // Attached operator (`60+`, `<tag>`) is NOT a standalone operator
        assert!(breakable("60+ items", 4));
        assert!(breakable("<intent-filter> bar", 16));

        // Slash before digit or '(' does not break
        let frac = "1026/(1-0.05)";
        assert!(!breakable(frac, 5), "must not break after '/' before '('");
        assert!(!breakable("10/20", 3), "must not break after '/' before digit");

        // Dot leader after space is breakable
        let toc = "工具) ...... 11";
        let dots_at = toc.chars().position(|c| c == '.').unwrap();
        assert!(breakable(toc, dots_at));

        // Out-of-bounds indices return false safely
        assert!(!breakable("abc", 0));
        assert!(!breakable("abc", 3));
        assert!(!breakable("abc", 100));
    }

    #[test]
    fn breakable_keeps_opening_style_marks_with_next_line() {
        let open = char::from_u32(MARK + 1).unwrap();
        let close = char::from_u32(MARK).unwrap();
        // Chars: 0:你 1:好 2:open 3:世 4:界 5:close
        let s = format!("你好{open}世界{close}");
        assert!(breakable(&s, 2), "break shifts before opening style mark");
        assert!(!breakable(&s, 3), "opening mark should stay attached to '世'");
    }

    #[test]
    fn drawable_applies_twins_nfkc_nfkd_and_preserves_sentinels_and_marks() {
        let face = test_face();
        let sentinel = char::from_u32(SENTINEL_START + 3).unwrap();
        let mark_open = char::from_u32(MARK + 2).unwrap();
        let mark_close = char::from_u32(MARK).unwrap();

        let input = format!(
            "CO₂\n☐ ✔  Š  Łukasz ☃ {sentinel} {mark_open}你好{mark_close}"
        );
        let out = drawable(&input, &face);
        assert_eq!(
            out,
            format!("CO2 □ ✓ S Lukasz ☃ {sentinel} {mark_open}你好{mark_close}")
        );
    }

    #[test]
    fn lonely_and_company_match_typeset_rules() {
        assert!(lonely("能。"));
        assert!(lonely("类）"));
        assert!(!lonely("效能。"));
        assert!(!lonely("(1)"));
        assert!(!lonely("A"));
        // PUA formula sentinel on its own is NOT lonely
        let sentinel = char::from_u32(SENTINEL_START).unwrap().to_string();
        assert!(!lonely(&sentinel));

        // Pull one CJK character from previous line so last line is no longer lonely
        let text = "控制研究的检验效能。";
        // Last line starts at char 8 ("能。")
        let cut = company(text, 0, 8);
        assert_eq!(cut, 7);
        let tail: String = text.chars().skip(cut).collect();
        assert_eq!(tail, "效能。");

        // Never pull from inside a Latin/formula run ("零假设 H0: x = 0 译")
        let mixed = "零假设 H0: x = 0 译";
        let last_start = mixed.chars().count() - 1; // "译"
        let cut_mixed = company(mixed, 0, last_start);
        let mixed_tail: String = mixed.chars().skip(cut_mixed).collect();
        assert_eq!(mixed_tail, "H0: x = 0 译");
    }

    #[test]
    fn wrap_and_lines_handle_width_company_and_style_runs() {
        let face = test_face();
        // Each CJK char is 10 pt at size 10.
        // 6 chars "控制研究的检" = 60pt, 7th char "验" would be lonely if wrapped at 60pt.
        // With room 60pt: line 1 = 5 chars (50pt), line 2 = 2 chars (20pt) via company!
        let wrapped = wrap("控制研究的检验", &face, 10.0, 60.0, 60.0, None, None);
        assert_eq!(wrapped, vec!["控制研究的", "检验"]);

        // Style run carried across wrapped lines
        let open = char::from_u32(MARK + 1).unwrap();
        let close = char::from_u32(MARK).unwrap();
        let styled = format!("{open}控制研究的检验{close}");
        let styled_lines = wrap(&styled, &face, 10.0, 40.0, 40.0, None, None);
        assert_eq!(styled_lines.len(), 2);
        assert!(styled_lines[0].starts_with(open));
        assert!(styled_lines[1].starts_with(open));
        assert!(styled_lines[1].ends_with(close));

        // Inline box sentinel width
        let box_ch = char::from_u32(SENTINEL_START).unwrap();
        let mut boxes = HashMap::new();
        boxes.insert(box_ch, 3.0f32); // 3 em = 30 pt at size 10
        let box_text = format!("你{box_ch}好");
        assert!((length(&box_text, &face, 10.0, Some(&boxes), None) - 50.0).abs() < 1e-3);
    }

    #[test]
    fn load_font_face_caches_and_fill_shrinks_and_draws() {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "brayer_typeset_test_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).expect("create temp font dir");
        let font_path = dir.join("test.ttf");

        let face_src = test_face();
        std::fs::write(&font_path, face_src.bytes().as_ref()).expect("write temp font");

        let f1 = load_font_face(&font_path).expect("load font 1");
        let f2 = load_font_face(&font_path).expect("load font 2");
        assert!(Arc::ptr_eq(&f1, &f2), "font cache must return same Arc");

        // Build minimal PDF document + page for fill()
        let mut doc = Document::new();
        let mut page_dict = Dictionary::new();
        page_dict.set("Type", Object::Name(b"Page".to_vec()));
        page_dict.set(
            "MediaBox",
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(0),
                Object::Real(200.0),
                Object::Real(200.0),
            ]),
        );
        let page_id = doc.add_object(page_dict);

        let mut canvas = PageCanvas::new(200.0, 200.0).unwrap();
        let mut registry = FontRegistry::new();

        // Small box forces iterative shrinking from 24pt down until lines fit.
        fill(
            &mut canvas,
            &mut registry,
            &mut doc,
            page_id,
            [10.0, 10.0, 90.0, 40.0],
            "控制研究的检验效能与准确率为测试内容",
            &font_path,
            24.0,
            [0.0, 0.0, 0.0],
        )
        .expect("fill succeeds");

        let stream = String::from_utf8_lossy(canvas.into_bytes());
        assert!(stream.contains("/zh "));
        assert!(stream.contains(" Tj ET Q"));
        assert!(registry.font_id("zh").is_some());

        // Reject non-finite inputs cleanly
        let bad = fill(
            &mut canvas,
            &mut registry,
            &mut doc,
            page_id,
            [f32::NAN, 10.0, 90.0, 40.0],
            "测试",
            &font_path,
            12.0,
            [0.0, 0.0, 0.0],
        );
        assert!(bad.is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn drawable_drops_control_and_zero_width_format_chars() {
        let face = test_face();
        assert_eq!(
            drawable("NASA \u{001F}17\u{200B}\u{00AD}\u{FEFF} ok", &face),
            "NASA 17 ok"
        );
    }
}
