//! [INPUT]: depends on `crate::{device, draw, geom, interp, metrics, pdf, rawdict, render}`, `crate::engine::errors::{BridgeError, EngineError}`, `regex`, `serde_json`, and `sha2`
//! [OUTPUT]: provides pure-Rust PDF inspection (`Pages`, `VisualLine`, `DocPreScan`, `load_shared_doc`, `page_count`, `image_pages`, `image_pages_doc`, `primary_font_family`, `code_fonts`, `code_fonts_for_doc`, `formula_font_override`, `upright_copy`, `upright_copy_or_load`, `upright_copy_or_load_with_prescan`, `render_page`, `merge_pages`, `merge_pages_returning_doc`), quality gate (`page_health`, `duplicated_lines`, `layout_flaws`, `Verdict`, `judge`, `judge_doc`), routing/chunking (`route_pages`, `route_pages_doc`, `chunk_pages`), page-spec utilities (`compress_pages`, `parse_pages`), `sha256_short`, and bounded parallel helper `par_map_bounded`
//! [POS]: pure-Rust PDF inspection, quality gate, routing, and document utility module replacing `engine-bridge/pdf2zh_bridge/pdf_ops.py` and the judging/routing core of `document.py`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use regex::Regex;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::device::{DeviceEvent, TextEventKind};
use crate::engine::errors::{BridgeError, EngineError};
use crate::pdf::edit;
use crate::pdf::{Document, ObjectId, PdfError};
use crate::{draw, geom, interp, metrics, rawdict, render};

// ============================================================================
// Constants & Thresholds (frozen for quality-gate and xjtlu-pdf parity)
// ============================================================================

/// Minimum Latin letter count for a page to count as a text page when it has few CJK chars.
pub const TEXT_PAGE_LATIN: usize = 40;

/// Minimum CJK ideograph count for a text page to be considered translated.
pub const HEALTHY_CJK: usize = 5;

/// Maximum tolerated fraction of untranslated text pages before rejection.
pub const MAX_BAD_RATIO: f64 = 0.10;

/// Above this many line-level suspects, assume the paragraph cache holds stale English results.
pub const CACHE_SUSPECT_DUPES: usize = 10;

/// Maximum Unicode character length of line samples reported by line-level checks.
pub const LINE_SAMPLE_CHARS: usize = 90;

/// Target languages the CJK-counting quality gate can judge.
pub const GATE_LANGUAGES: &[&str] = &["zh-CN", "zh-HK", "zh-TW"];

/// An image-only page has strictly fewer visible non-whitespace characters than this...
pub const IMAGE_PAGE_MAX_CHARS: usize = 20;

/// ...and images covering at least this share of its displayed page area.
pub const IMAGE_PAGE_MIN_COVER: f64 = 0.5;

/// A monospace font is treated as code unless at most this fraction of its wordy lines look like code.
pub const MONO_PROSE_MAX_CODE_SHARE: f64 = 0.05;

/// Preview rasterizer DPI clamp bounds and default DPI.
pub const PREVIEW_MIN_DPI: u32 = 48;
pub const PREVIEW_MAX_DPI: u32 = 300;
pub const PREVIEW_DPI: u32 = 120;

/// Minimum sideways character count required to rotate a sideways page upright.
pub const SIDEWAYS_CHARS: usize = 100;

/// Default broad formula-font regex pattern excluding monospace/code families (`.*Mono` / `.*Code`).
pub const DEFAULT_FORMULA_FONT_PATTERN: &str = concat!(
    r"CM[^RB]|(MS|XY|MT|BL|RM|EU|LA|RS)[A-Z]|LINE|LCIRCLE|TeX-|rsfs|txsy|wasy|stmary",
    r"|.*Sym|.*Math|AdvP4C4E74|AdvPSSym|AdvP4C4E59"
);

const LRU_CACHE_CAPACITY: usize = 8;
const BROAD_REGEX_CACHE_CAPACITY: usize = 16;

// ============================================================================
// Compiled Regexes & Text Classifiers
// ============================================================================

/// Common document prose font substrings/prefixes that should not be treated as formula fonts
/// even when matched by a broad pattern (e.g. `Symbol`, `Cambria`, Computer Modern text faces).
const KNOWN_PROSE_FONT_PREFIXES: &[&str] = &[
    "Arial",
    "Calibri",
    "Cambria",
    "CMR",
    "CMSL",
    "CMSS",
    "CMTI",
    "CMTT",
    "CMU",
    "Courier",
    "Helvetica",
    "NimbusRom",
    "NimbusSan",
    "SegoeUI",
    "Times",
    "URWPalladio",
];

const KNOWN_PROSE_FONT_SUBSTRINGS: &[&str] = &[
    "Caslon",
    "Charter",
    "Code2000",
    "CourierNew",
    "Frutiger",
    "Garamond",
    "GillSans",
    "Goudy",
    "Helvetica",
    "Libertine",
    "Mincho",
    "Minion",
    "Optima",
    "Palatino",
    "Perpetua",
    "Sabon",
    "Symbol",
    "Times",
    "txsys",
];

/// OpenType Unicode math font families that are always classified as formula fonts.
const KNOWN_UNICODE_MATH_SUBSTRINGS: &[&str] = &[
    "Asana-Math",
    "AsanaMath",
    "Euler-Math",
    "Euler Math",
    "FiraMath",
    "Fira Math",
    "Garamond-Math",
    "GFSNeohellenicMath",
    "IBMPlexMath",
    "IBM Plex Math",
    "KpMath",
    "LatinModernMath",
    "Latin Modern Math",
    "LeteSansMath",
    "Lete Sans Math",
    "LibertinusMath",
    "Libertinus Math",
    "NewCMMath",
    "OldStandard-Math",
    "STIXMath",
    "STIX Math",
    "STIXTwoMath",
    "STIX Two Math",
    "TeXGyreBonumMath",
    "TeX Gyre Bonum Math",
    "TeXGyreDejaVuMath",
    "TeX Gyre DejaVu Math",
    "TeXGyrePagellaMath",
    "TeX Gyre Pagella Math",
    "TeXGyreScholaMath",
    "TeX Gyre Schola Math",
    "TeXGyreTermesMath",
    "TeX Gyre Termes Math",
    "XCharter-Math",
    "XCharter Math",
    "XITSMath",
    "XITS Math",
];

fn is_known_unicode_math_font(font: &str) -> bool {
    // STIXMathJax_Main is used for body roman text in MathJax outputs, not standalone symbols.
    if font.starts_with("STIXMathJax_Main") {
        return false;
    }
    KNOWN_UNICODE_MATH_SUBSTRINGS
        .iter()
        .any(|needle| font.contains(needle))
}

fn is_known_prose_font(font: &str) -> bool {
    KNOWN_PROSE_FONT_PREFIXES
        .iter()
        .any(|prefix| font.starts_with(prefix))
        || KNOWN_PROSE_FONT_SUBSTRINGS
            .iter()
            .any(|needle| font.contains(needle))
}

fn default_broad_formula_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(&format!(
            r"\A(?:{DEFAULT_FORMULA_FONT_PATTERN}|.*Mono|.*Code)"
        ))
        .expect("valid default formula font regex")
    })
}

fn mono_font_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Anchored at start to match Python `_MONO_FONT.match(font)`; covers standard TeX/URW
    // typewriter clones (`NimbusMonL`, `CMTT`, `SFTT`, `ECTT`, `TeXGyreCursor`) and subset tags.
    RE.get_or_init(|| {
        Regex::new(
            r"\A.*(?:Mono|Code|NimbusMon|CMTT|SFTT|ECTT|TeXGyreCursor|Consolas|Menlo|Monaco|Inconsolata|Courier)",
        )
        .expect("valid _MONO_FONT regex")
    })
}

fn code_line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[{};=<>\[\]]|\w\(|\w_\w|::|->|//|^#\w|\.\w+\(").expect("valid _CODE_LINE regex")
    })
}

fn codeish_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[{};]|=>|::|//|\bvoid\b|\bnew\b|\breturn\b|log10|\\frac|</?[A-Za-z][\w.:-]*(?:\s|/?>)|/>")
            .expect("valid _CODEISH regex")
    })
}

fn person_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Anchored at start and end to match Python `_PERSON.fullmatch(text)`.
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"\A(?:",
            r"(?:Dr|Prof|Mr|Ms|Mrs)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\.?",
            r"|[A-Z][a-z]+(?:\s+[A-Z]\.)+\s+[A-Z][a-z]+",
            r")\z",
        ))
        .expect("valid _PERSON regex")
    })
}

fn mangled_identifier_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b[A-Z][A-Z0-9]*_[\u{4e00}-\u{9fff}]|[\u{4e00}-\u{9fff}]_[A-Z]")
            .expect("valid _MANGLED_IDENTIFIER regex")
    })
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
        .expect("valid _SANS_FONT regex")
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
        .expect("valid _SERIF_FONT regex")
    })
}

fn prose_word_core_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z][a-z]{2,}").expect("valid prose word core regex"))
}

/// Returns whether `ch` is a CJK Unified Ideograph in `U+4E00..=U+9FFF`.
#[inline]
pub fn is_cjk(ch: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&ch)
}

/// Counts CJK Unified Ideographs (`U+4E00..=U+9FFF`) in `text`.
pub fn count_cjk(text: &str) -> usize {
    text.chars().filter(|&ch| is_cjk(ch)).count()
}

/// Counts ASCII Latin letters (`[A-Za-z]`) in `text`.
pub fn count_latin(text: &str) -> usize {
    text.chars().filter(|ch| ch.is_ascii_alphabetic()).count()
}

/// Returns `true` if `text` contains at least one CJK ideograph.
pub fn has_cjk(text: &str) -> bool {
    text.chars().any(is_cjk)
}

/// Truncates `s` to at most `max_chars` Unicode scalar values (matching Python `s[:max_chars]`).
pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

/// Returns whether `font` matches the monospace font name pattern (anchored at start).
pub fn is_mono_font(font: &str) -> bool {
    mono_font_re().is_match(font)
}

/// Returns whether `line` looks like a line of source code.
pub fn is_code_line(line: &str) -> bool {
    code_line_re().is_match(line)
}

/// Returns whether `text` contains code/XML/TeX tokens that should not be flagged as missed prose.
pub fn is_codeish(text: &str) -> bool {
    codeish_re().is_match(text)
}

/// Returns whether `text` is a full match for a person name kept untranslated.
pub fn is_person(text: &str) -> bool {
    person_re().is_match(text)
}

/// Returns whether `text` contains an identifier whose words were partially translated into CJK.
pub fn is_mangled_identifier(text: &str) -> bool {
    mangled_identifier_re().is_match(text)
}

/// Matches `broad` anchored at start (`\A(?:broad)`), caching recently compiled override patterns.
fn matches_custom_broad(pattern: &str, font: &str) -> bool {
    static CACHE: OnceLock<Mutex<VecDeque<(String, Option<Regex>)>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(BROAD_REGEX_CACHE_CAPACITY)));

    if let Ok(mut guard) = cache.lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| k == pattern) {
            if let Some(entry) = guard.remove(pos) {
                let matched = entry.1.as_ref().is_some_and(|re| re.is_match(font));
                guard.push_back(entry);
                return matched;
            }
        }
        let compiled = Regex::new(&format!(r"\A(?:{pattern})")).ok();
        let matched = compiled.as_ref().is_some_and(|re| re.is_match(font));
        if guard.len() >= BROAD_REGEX_CACHE_CAPACITY {
            guard.pop_front();
        }
        guard.push_back((pattern.to_string(), compiled));
        return matched;
    }

    Regex::new(&format!(r"\A(?:{pattern})"))
        .ok()
        .is_some_and(|re| re.is_match(font))
}

/// Returns whether text set in `name` reads as a formula font by name alone.
///
/// Strips any `ABCDEF+` subset tag, checks known Unicode math fonts, excludes known prose fonts,
/// then applies `broad` (when provided and non-empty) or `DEFAULT_FORMULA_FONT_PATTERN`.
pub fn is_formula_font(name: &str, broad: Option<&str>) -> bool {
    let font = name.rsplit('+').next().unwrap_or("");
    if font.is_empty() {
        return false;
    }
    if is_known_unicode_math_font(font) {
        return true;
    }
    if is_known_prose_font(font) {
        return false;
    }
    match broad {
        Some(pat) if !pat.is_empty() => matches_custom_broad(pat, font),
        _ => default_broad_formula_re().is_match(font),
    }
}

#[inline]
fn is_word_char(ch: char) -> bool {
    ch == '_' || ch.is_alphanumeric()
}

/// Finds all prose words matching Python's `(?<![\w.])[A-Za-z][a-z]{2,}(?![\w])` without lookaround.
///
/// Rejects camelCase (`startService`), all-caps acronyms (`UI`), alphanumeric tokens (`x86`), and
/// dotted member accesses (`foo.bar` yields `"foo"` only, never `"bar"`).
pub fn find_prose_words(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for m in prose_word_core_re().find_iter(text) {
        let prev = text[..m.start()].chars().next_back();
        if prev.is_some_and(|c| c == '.' || is_word_char(c)) {
            continue;
        }
        let next = text[m.end()..].chars().next();
        if next.is_some_and(is_word_char) {
            continue;
        }
        out.push(m.as_str());
    }
    out
}

/// Returns `true` if `text` contains at least one prose word.
pub fn has_prose_word(text: &str) -> bool {
    for m in prose_word_core_re().find_iter(text) {
        let prev = text[..m.start()].chars().next_back();
        if prev.is_some_and(|c| c == '.' || is_word_char(c)) {
            continue;
        }
        let next = text[m.end()..].chars().next();
        if next.is_some_and(is_word_char) {
            continue;
        }
        return true;
    }
    false
}

/// Counts prose words in a single line.
pub fn count_prose_words_in_line(line: &str) -> usize {
    find_prose_words(line).len()
}

/// Returns trimmed lines of `text` that contain a prose word and do not look like code lines.
pub fn prose_lines(text: &str) -> Vec<String> {
    text.lines()
        .filter(|line| has_prose_word(line) && !code_line_re().is_match(line))
        .map(|line| line.trim().to_string())
        .collect()
}

/// Counts translatable prose words on a page, ignoring lines of code.
pub fn prose_words(text: &str) -> usize {
    prose_lines(text)
        .iter()
        .map(|line| count_prose_words_in_line(line))
        .sum()
}

// ============================================================================
// Direct Rust PDF Reading & Caching (`Pages`, `VisualLine`)
// ============================================================================

/// A visual line of a page: bounding box, whitespace-normalized text, and non-blank span fonts.
#[derive(Debug, Clone, PartialEq)]
pub struct VisualLine {
    pub bbox: [f32; 4],
    pub text: String,
    pub fonts: HashSet<String>,
}

/// Projects `rawdict::Block` slices into PyMuPDF `get_text("text")` plain text
/// (exact parity with `page_read.plain_text_from_raw`).
pub fn plain_text_from_blocks(blocks: &[rawdict::Block]) -> String {
    let mut out = String::new();
    for block in blocks {
        for line in &block.lines {
            for span in &line.spans {
                for ch in &span.chars {
                    out.push(char::from_u32(ch.c).unwrap_or('\u{fffd}'));
                }
            }
            out.push('\n');
        }
    }
    out
}

/// Projects `rawdict::Block` slices into visual lines
/// (exact parity with `pdf_ops._lines_from_raw`).
pub fn lines_from_blocks(blocks: &[rawdict::Block]) -> Vec<VisualLine> {
    let mut out = Vec::new();
    for block in blocks {
        for line in &block.lines {
            let mut raw_line = String::new();
            let mut fonts = HashSet::new();
            for span in &line.spans {
                let mut span_text = String::with_capacity(span.chars.len());
                for ch in &span.chars {
                    span_text.push(char::from_u32(ch.c).unwrap_or('\u{fffd}'));
                }
                if !span_text.trim().is_empty() {
                    fonts.insert(span.style.font.clone());
                }
                raw_line.push_str(&span_text);
            }
            let text = normalize_whitespace(&raw_line);
            if !text.is_empty() {
                out.push(VisualLine {
                    bbox: line.bbox,
                    text,
                    fonts,
                });
            }
        }
    }
    out
}

fn normalize_whitespace(s: &str) -> String {
    let mut out = String::new();
    for (idx, word) in s.split_whitespace().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

/// Maximum worker threads for pure-CPU parallel page tracing passes.
pub(crate) const MAX_TRACE_WORKERS: usize = 6;

/// Maps `f` over `items` using up to `max_threads` scoped work-stealing threads while preserving
/// exact input order. Executes inline when `items.len() <= 2` or `max_threads <= 1`.
pub(crate) fn par_map_bounded<T, R, F>(items: &[T], max_threads: usize, f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    if items.is_empty() {
        return Vec::new();
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(max_threads)
        .min(items.len());
    if workers <= 1 || items.len() <= 2 {
        return items.iter().map(&f).collect();
    }
    let next = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<R>>> = (0..items.len()).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        let next_ref = &next;
        let results_ref = &results;
        let f_ref = &f;
        for _ in 0..workers {
            scope.spawn(move || loop {
                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= items.len() {
                    break;
                }
                let val = f_ref(&items[idx]);
                *results_ref[idx]
                    .lock()
                    .unwrap_or_else(|p| p.into_inner()) = Some(val);
            });
        }
    });
    results
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|p| p.into_inner())
                .expect("every work item processed")
        })
        .collect()
}

/// Loads `pdf` once into a shared [`Arc<Document>`], mapping encryption errors to `EncryptedPdfError`.
pub fn load_shared_doc(pdf: &Path) -> Result<Arc<Document>, BridgeError> {
    Ok(Arc::new(load_pdf(pdf)?))
}

fn load_pdf(pdf: &Path) -> Result<Document, BridgeError> {
    if !pdf.is_file() {
        return Err(BridgeError::FileNotFound(format!("no such PDF: {}", pdf.display())));
    }
    Document::load(pdf).map_err(|err| match err {
        PdfError::Encrypted(msg) => BridgeError::Engine(EngineError::new("EncryptedPdfError", msg)),
        other => BridgeError::from(other),
    })
}

/// Displayed page rectangle matching `pymupdf.Page.rect` (swaps width/height for 90/270 rotation).
fn displayed_page_rect(doc: &Document, page_id: ObjectId) -> [f32; 4] {
    let (r, rot) = interp::page_box(doc, page_id);
    let w = (r[2] - r[0]).max(0.0);
    let h = (r[3] - r[1]).max(0.0);
    if rot == 90 || rot == 270 {
        [0.0, 0.0, h, w]
    } else {
        [0.0, 0.0, w, h]
    }
}

fn trace_page(doc: &Document, page_id: ObjectId) -> interp::Trace {
    metrics::READ_ALL_FACES.store(true, Ordering::Relaxed);
    interp::Tracer::new(doc).with_gids(true).page(page_id)
}

fn blocks_from_trace(trace: &interp::Trace) -> Vec<rawdict::Block> {
    rawdict::page_with_options(
        &trace.glyphs,
        &trace.rules,
        &trace.metatext,
        trace.size.0 as f32,
        trace.size.1 as f32,
        false,
    )
}

fn empty_trace() -> &'static interp::Trace {
    static EMPTY: OnceLock<interp::Trace> = OnceLock::new();
    EMPTY.get_or_init(interp::Trace::default)
}

struct PageCacheEntry {
    plain_text: String,
    lines: Option<Vec<VisualLine>>,
    trace: Option<interp::Trace>,
    rect: Option<[f32; 4]>,
}

/// An open PDF whose pages are traced and cached lazily (1-based page numbers) across quality checks.
pub struct Pages {
    path: PathBuf,
    doc: Arc<Document>,
    page_ids: Vec<ObjectId>,
    with_lines: bool,
    cache: HashMap<usize, PageCacheEntry>,
}

impl Pages {
    /// Opens `pdf` with visual-line caching enabled.
    pub fn open(pdf: &Path) -> Result<Self, BridgeError> {
        Self::open_with_lines(pdf, true)
    }

    /// Opens `pdf`, optionally deferring visual-line extraction until [`Pages::lines`] is called.
    pub fn open_with_lines(pdf: &Path, with_lines: bool) -> Result<Self, BridgeError> {
        let doc = load_shared_doc(pdf)?;
        Ok(Self::from_shared_doc(pdf.to_path_buf(), doc, with_lines))
    }

    /// Wraps an already-loaded [`Document`] (useful for in-memory tests and internal pipelines).
    pub fn from_doc(path: PathBuf, doc: Document, with_lines: bool) -> Self {
        Self::from_shared_doc(path, Arc::new(doc), with_lines)
    }

    /// Wraps a shared [`Arc<Document>`] without reloading from disk.
    pub fn from_shared_doc(path: PathBuf, doc: Arc<Document>, with_lines: bool) -> Self {
        let page_ids: Vec<ObjectId> = doc.get_pages().into_values().collect();
        Self {
            path,
            doc,
            page_ids,
            with_lines,
            cache: HashMap::new(),
        }
    }

    /// Traces and caches all uncached 1-based `numbers` in parallel (bounded by `MAX_TRACE_WORKERS`).
    pub fn preload(&mut self, numbers: &[usize], need_lines: bool) {
        let build_lines = self.with_lines || need_lines;
        let missing: Vec<(usize, ObjectId)> = numbers
            .iter()
            .copied()
            .filter(|&n| !self.cache.contains_key(&n))
            .filter_map(|n| self.page_id(n).map(|pid| (n, pid)))
            .collect();
        if missing.len() <= 2 {
            return;
        }
        let doc_ref = self.doc.as_ref();
        let built: Vec<(usize, PageCacheEntry)> =
            par_map_bounded(&missing, MAX_TRACE_WORKERS, |&(number, page_id)| {
                let trace = trace_page(doc_ref, page_id);
                let blocks = blocks_from_trace(&trace);
                let plain_text = plain_text_from_blocks(&blocks);
                let lines = if build_lines {
                    Some(lines_from_blocks(&blocks))
                } else {
                    None
                };
                let rect = displayed_page_rect(doc_ref, page_id);
                (
                    number,
                    PageCacheEntry {
                        plain_text,
                        lines,
                        trace: Some(trace),
                        rect: Some(rect),
                    },
                )
            });
        for (number, entry) in built {
            self.cache.insert(number, entry);
        }
    }

    /// Source file path associated with this document.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Underlying PDF document reference.
    pub fn doc(&self) -> &Document {
        &self.doc
    }

    /// Total number of pages in the document.
    pub fn len(&self) -> usize {
        self.page_ids.len()
    }

    /// Returns `true` if the document has zero pages.
    pub fn is_empty(&self) -> bool {
        self.page_ids.is_empty()
    }

    fn page_id(&self, number: usize) -> Option<ObjectId> {
        if number == 0 {
            return None;
        }
        self.page_ids.get(number - 1).copied()
    }

    fn ensure_entry(&mut self, number: usize, need_lines: bool) -> Option<&PageCacheEntry> {
        let page_id = self.page_id(number)?;
        if !self.cache.contains_key(&number) {
            let trace = trace_page(&self.doc, page_id);
            let blocks = blocks_from_trace(&trace);
            let plain_text = plain_text_from_blocks(&blocks);
            let lines = if self.with_lines || need_lines {
                Some(lines_from_blocks(&blocks))
            } else {
                None
            };
            let rect = displayed_page_rect(&self.doc, page_id);
            self.cache.insert(
                number,
                PageCacheEntry {
                    plain_text,
                    lines,
                    trace: Some(trace),
                    rect: Some(rect),
                },
            );
        } else if need_lines {
            let needs_build = self.cache.get(&number).is_some_and(|e| e.lines.is_none());
            if needs_build {
                let entry = self.cache.get_mut(&number)?;
                let trace = entry.trace.get_or_insert_with(|| trace_page(&self.doc, page_id));
                let blocks = blocks_from_trace(trace);
                entry.lines = Some(lines_from_blocks(&blocks));
            }
        }
        self.cache.get(&number)
    }

    /// Displayed page rectangle `[0.0, 0.0, width, height]` for 1-based page `number`.
    pub fn rect(&mut self, number: usize) -> [f32; 4] {
        let Some(page_id) = self.page_id(number) else {
            return [0.0; 4];
        };
        if let Some(entry) = self.cache.get(&number) {
            if let Some(rect) = entry.rect {
                return rect;
            }
        }
        let rect = displayed_page_rect(&self.doc, page_id);
        if let Some(entry) = self.cache.get_mut(&number) {
            entry.rect = Some(rect);
        }
        rect
    }

    /// Plain text for 1-based page `number` (empty string if out of bounds).
    pub fn text(&mut self, number: usize) -> &str {
        self.ensure_entry(number, false)
            .map(|e| e.plain_text.as_str())
            .unwrap_or("")
    }

    /// Visual lines for 1-based page `number` (empty slice if out of bounds).
    pub fn lines(&mut self, number: usize) -> &[VisualLine] {
        self.ensure_entry(number, true)
            .and_then(|e| e.lines.as_deref())
            .unwrap_or(&[])
    }

    /// Interpreter trace for 1-based page `number` (empty trace if out of bounds).
    pub fn trace(&mut self, number: usize) -> &interp::Trace {
        match self.ensure_entry(number, false).and_then(|e| e.trace.as_ref()) {
            Some(trace) => trace,
            None => empty_trace(),
        }
    }
}

/// Returns the total number of pages in `pdf`.
pub fn page_count(pdf: &Path) -> Result<usize, BridgeError> {
    let doc = load_pdf(pdf)?;
    Ok(doc.get_pages().len())
}

// ============================================================================
// Quality-Gate Checks (`page_health`, `duplicated_lines`, `layout_flaws`)
// ============================================================================

/// Returns `(bad_pages, judged_text_pages)` for the requested 1-based `only` subset (or all pages).
///
/// Only text pages count: pages with fewer than `TEXT_PAGE_LATIN` Latin letters and fewer than
/// `HEALTHY_CJK` CJK ideographs are treated as image/blank pages and excluded from judgement.
pub fn page_health(pages: &mut Pages, only: Option<&[usize]>) -> (Vec<usize>, usize) {
    let total = pages.len();
    let scope: Vec<usize> = match only {
        Some(slice) => slice.iter().copied().filter(|&p| (1..=total).contains(&p)).collect(),
        None => (1..=total).collect(),
    };

    let mut stats: HashMap<usize, (usize, usize)> = HashMap::with_capacity(scope.len());
    for &p in &scope {
        let text = pages.text(p);
        stats.insert(p, (count_cjk(text), count_latin(text)));
    }

    let text_pages: Vec<usize> = scope
        .iter()
        .copied()
        .filter(|p| {
            let (cjk, latin) = stats[p];
            latin >= TEXT_PAGE_LATIN || cjk >= HEALTHY_CJK
        })
        .collect();

    let mut bad = Vec::new();
    for &p in &text_pages {
        let (cjk, _) = stats[&p];
        if cjk < HEALTHY_CJK {
            let needed = HEALTHY_CJK.min(prose_words(pages.text(p)));
            if cjk < needed {
                bad.push(p);
            }
        }
    }

    (bad, text_pages.len())
}

fn rect_area(r: geom::Rect) -> f64 {
    if !r.iter().all(|v| v.is_finite()) || geom::is_empty(r) {
        return 0.0;
    }
    f64::from(r[2] - r[0]) * f64::from(r[3] - r[1])
}

/// Returns 1-based pages that have fewer than `IMAGE_PAGE_MAX_CHARS` visible characters and at
/// least `IMAGE_PAGE_MIN_COVER` image area coverage (candidates for the OCR engine).
pub fn image_pages(pdf: &Path, only: Option<&[usize]>) -> Result<Vec<usize>, BridgeError> {
    let doc = load_pdf(pdf)?;
    Ok(image_pages_doc(&doc, only))
}

/// Same as [`image_pages`], operating on an already-loaded [`Document`] with bounded parallel
/// page tracing.
pub fn image_pages_doc(doc: &Document, only: Option<&[usize]>) -> Vec<usize> {
    let page_ids: Vec<ObjectId> = doc.get_pages().into_values().collect();
    let total = page_ids.len();
    let work: Vec<(usize, ObjectId)> = match only {
        Some(slice) => slice
            .iter()
            .copied()
            .filter(|&n| (1..=total).contains(&n))
            .map(|n| (n, page_ids[n - 1]))
            .collect(),
        None => (1..=total).map(|n| (n, page_ids[n - 1])).collect(),
    };

    par_map_bounded(&work, MAX_TRACE_WORKERS, |&(number, page_id)| {
        let trace = trace_page(doc, page_id);

        let mut visible = 0usize;
        for event in &trace.events {
            let DeviceEvent::TextObject { kind, glyphs: range, .. } = event else {
                continue;
            };
            if matches!(kind, TextEventKind::Ignore) {
                continue;
            }
            for g in &trace.glyphs[range.clone()] {
                if char::from_u32(g.code).is_some_and(|c| !c.is_whitespace()) {
                    visible += 1;
                }
                for &extra in &g.extra {
                    if char::from_u32(extra).is_some_and(|c| !c.is_whitespace()) {
                        visible += 1;
                    }
                }
            }
        }
        if visible >= IMAGE_PAGE_MAX_CHARS {
            return None;
        }

        let rect = displayed_page_rect(doc, page_id);
        let area = rect_area(rect);
        if area <= 0.0 {
            return None;
        }
        let trace_rect: geom::Rect = [0.0, 0.0, trace.size.0 as f32, trace.size.1 as f32];
        let covered: f64 = draw::images(&trace.events, trace_rect)
            .into_iter()
            .map(|info| rect_area(geom::intersect(info.bbox, rect)))
            .sum();
        (covered / area >= IMAGE_PAGE_MIN_COVER).then_some(number)
    })
    .into_iter()
    .flatten()
    .collect()
}

/// Finds English-only lines appearing on both left (source) and right (translated) halves of a
/// bilingual page, skipping code, formulas, and kept names.
pub fn duplicated_lines(
    pages: &mut Pages,
    only: Option<&[usize]>,
    min_words: usize,
) -> Vec<(usize, String)> {
    let only_set: Option<HashSet<usize>> = only.map(|s| s.iter().copied().collect());
    let mut hits: Vec<(usize, String)> = Vec::new();
    let mut cached_code_fonts: Option<HashMap<String, bool>> = None;
    let total = pages.len();

    for index in 1..=total {
        if only_set.as_ref().is_some_and(|set| !set.contains(&index)) {
            continue;
        }
        let has_any_cjk = pages.lines(index).iter().any(|line| has_cjk(&line.text));
        if !has_any_cjk {
            continue;
        }
        let rect = pages.rect(index);
        let half = (rect[2] - rect[0]) / 2.0;

        // Preserve first-seen line order (matching Python dict insertion order).
        let mut sides_order: Vec<(String, u8)> = Vec::new();
        let mut sides_index: HashMap<String, usize> = HashMap::new();

        // Ensure lines are populated before inspecting, then iterate via owned clone only if code_fonts needed.
        let line_count = pages.lines(index).len();
        for i in 0..line_count {
            let (bbox, text, fonts) = {
                let line = &pages.lines(index)[i];
                (line.bbox, line.text.clone(), line.fonts.clone())
            };

            let char_len = text.chars().count();
            if char_len < 12 || has_cjk(&text) || text.split_whitespace().count() < min_words {
                continue;
            }
            if codeish_re().is_match(&text) {
                continue;
            }
            if fonts.iter().all(|f| mono_font_re().is_match(f)) {
                if code_line_re().is_match(&text) {
                    continue;
                }
                let code_map = cached_code_fonts.get_or_insert_with(|| code_fonts_from_doc(pages.doc()));
                if fonts.iter().all(|f| code_map.get(f).copied().unwrap_or(false)) {
                    continue;
                }
            }
            let letters = text.chars().filter(|ch| ch.is_alphabetic()).count();
            if (letters as f64 / char_len as f64) < 0.75 {
                continue;
            }
            if person_re().is_match(&text) || find_prose_words(&text).len() < 2 {
                continue;
            }

            let bit = if (bbox[0] + bbox[2]) / 2.0 < half { 1u8 } else { 2u8 };
            if let Some(&pos) = sides_index.get(&text) {
                sides_order[pos].1 |= bit;
            } else {
                let pos = sides_order.len();
                sides_index.insert(text.clone(), pos);
                sides_order.push((text, bit));
            }
        }

        for (text, mask) in sides_order {
            if mask == 3 {
                hits.push((index, truncate_chars(&text, LINE_SAMPLE_CHARS)));
            }
        }
    }

    hits
}

/// Reports rendering defects on the translated (right) half of a bilingual PDF:
/// `(pages_with_notdef_counts, mangled_identifier_lines)`.
pub fn layout_flaws(
    pages: &mut Pages,
    only: Option<&[usize]>,
) -> (Vec<(usize, usize)>, Vec<(usize, String)>) {
    let only_set: Option<HashSet<usize>> = only.map(|s| s.iter().copied().collect());
    let mut notdef: Vec<(usize, usize)> = Vec::new();
    let mut mangled: Vec<(usize, String)> = Vec::new();
    let total = pages.len();

    for index in 1..=total {
        if only_set.as_ref().is_some_and(|set| !set.contains(&index)) {
            continue;
        }
        let rect = pages.rect(index);
        let half = (rect[2] - rect[0]) / 2.0;
        let half_f64 = f64::from(half);

        let missing = {
            let trace = pages.trace(index);
            let trace_page_rect: geom::Rect = [0.0, 0.0, trace.size.0 as f32, trace.size.1 as f32];
            let mut left_by_font: HashMap<(Option<crate::pdf::ObjectId>, &str), usize> =
                HashMap::new();
            let mut right_by_font: HashMap<(Option<crate::pdf::ObjectId>, &str), usize> =
                HashMap::new();
            for event in &trace.events {
                let DeviceEvent::TextObject { kind, glyphs: range, .. } = event else {
                    continue;
                };
                if matches!(kind, TextEventKind::Ignore) {
                    continue;
                }
                for g in &trace.glyphs[range.clone()] {
                    if g.gid == 0
                        && g.gid_known
                        && !rawdict::glyph_outside_page(g, trace_page_rect)
                        && char::from_u32(g.code).is_some_and(|c| !c.is_whitespace())
                    {
                        let font_key = (g.font_id, g.font.as_str());
                        if g.x >= half_f64 {
                            *right_by_font.entry(font_key).or_insert(0) += 1;
                        } else {
                            *left_by_font.entry(font_key).or_insert(0) += 1;
                        }
                    }
                }
            }
            // Differential per-font-object count: stamped source content shares its `font_id`
            // so pre-existing source `.notdef` cancels, while a newly embedded right-half subset
            // font (even with the same name such as SimSun/Noto) has a distinct `font_id`.
            right_by_font
                .into_iter()
                .map(|(font_key, right_cnt)| {
                    let left_cnt = left_by_font.get(&font_key).copied().unwrap_or(0);
                    right_cnt.saturating_sub(left_cnt)
                })
                .sum::<usize>()
        };
        if missing > 0 {
            notdef.push((index, missing));
        }

        for line in pages.lines(index) {
            if line.bbox[0] >= half && mangled_identifier_re().is_match(&line.text) {
                mangled.push((index, truncate_chars(&line.text, LINE_SAMPLE_CHARS)));
            }
        }
    }

    (notdef, mangled)
}

// ============================================================================
// Font Classification & Page Upright Normalization
// ============================================================================

/// Returns `Some("sans-serif")` when the document's non-monospace body text is mostly sans-serif,
/// otherwise `None` (keeping the default serif choice).
pub fn primary_font_family(pdf: &Path) -> Result<Option<&'static str>, BridgeError> {
    let doc = load_pdf(pdf)?;
    Ok(primary_font_family_from_doc(&doc))
}

fn primary_font_family_from_doc(doc: &Document) -> Option<&'static str> {
    let mut sans = 0usize;
    let mut serif = 0usize;

    for (_, page_id) in doc.get_pages() {
        let trace = trace_page(doc, page_id);
        let blocks = blocks_from_trace(&trace);
        for block in &blocks {
            for line in &block.lines {
                for span in &line.spans {
                    let font = &span.style.font;
                    if mono_font_re().is_match(font) {
                        continue;
                    }
                    let letters = span
                        .chars
                        .iter()
                        .filter(|ch| char::from_u32(ch.c).is_some_and(char::is_alphabetic))
                        .count();
                    if sans_font_re().is_match(font) {
                        sans += letters;
                    } else if serif_font_re().is_match(font) {
                        serif += letters;
                    }
                }
            }
        }
    }

    if sans > serif { Some("sans-serif") } else { None }
}

#[derive(Clone, PartialEq, Eq)]
struct FileStatKey {
    path: PathBuf,
    mtime_ns: i128,
    size: u64,
}

fn file_stat_key(path: &Path) -> Result<FileStatKey, BridgeError> {
    let meta = std::fs::metadata(path)?;
    let mtime_ns = match meta.modified() {
        Ok(t) => match t.duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_nanos() as i128,
            Err(e) => -(e.duration().as_nanos() as i128),
        },
        Err(_) => 0,
    };
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    Ok(FileStatKey {
        path: canonical,
        mtime_ns,
        size: meta.len(),
    })
}

/// Classifies every monospace font in `pdf` as code (`true`) or prose (`false`), with a bounded
/// mtime+size LRU cache.
pub fn code_fonts(pdf: &Path) -> Result<HashMap<String, bool>, BridgeError> {
    code_fonts_cached(pdf, None)
}

/// Same as [`code_fonts`], reusing an already-loaded [`Document`] on cache miss.
pub fn code_fonts_for_doc(pdf: &Path, doc: &Document) -> Result<HashMap<String, bool>, BridgeError> {
    code_fonts_cached(pdf, Some(doc))
}

fn code_fonts_cached(pdf: &Path, loaded: Option<&Document>) -> Result<HashMap<String, bool>, BridgeError> {
    static CACHE: OnceLock<Mutex<VecDeque<(FileStatKey, HashMap<String, bool>)>>> = OnceLock::new();
    let key = file_stat_key(pdf)?;
    let cache = CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(LRU_CACHE_CAPACITY)));

    if let Ok(mut guard) = cache.lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            if let Some(entry) = guard.remove(pos) {
                let result = entry.1.clone();
                guard.push_back(entry);
                return Ok(result);
            }
        }
    }

    let owned_doc;
    let doc = match loaded {
        Some(d) => d,
        None => {
            owned_doc = load_pdf(pdf)?;
            &owned_doc
        }
    };
    let result = code_fonts_from_doc(doc);

    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= LRU_CACHE_CAPACITY {
            guard.pop_front();
        }
        guard.push_back((key, result.clone()));
    }

    Ok(result)
}

fn code_fonts_from_doc(doc: &Document) -> HashMap<String, bool> {
    let page_ids: Vec<ObjectId> = doc.get_pages().into_values().collect();
    let per_page = par_map_bounded(&page_ids, MAX_TRACE_WORKERS, |&page_id| {
        let mut lines: HashMap<String, usize> = HashMap::new();
        let mut code: HashMap<String, usize> = HashMap::new();
        let trace = trace_page(doc, page_id);
        let blocks = blocks_from_trace(&trace);
        for block in &blocks {
            for line in &block.lines {
                let mut per_font: HashMap<&str, String> = HashMap::new();
                for span in &line.spans {
                    if mono_font_re().is_match(&span.style.font) {
                        let buf = per_font.entry(span.style.font.as_str()).or_default();
                        for ch in &span.chars {
                            buf.push(char::from_u32(ch.c).unwrap_or('\u{fffd}'));
                        }
                    }
                }
                for (font, raw_text) in per_font {
                    let line_count = lines.entry(font.to_string()).or_insert(0);
                    let code_count = code.entry(font.to_string()).or_insert(0);
                    let text = normalize_whitespace(&raw_text);
                    if text.chars().filter(|ch| ch.is_alphabetic()).count() < 2 {
                        continue;
                    }
                    *line_count += 1;
                    if code_line_re().is_match(&text) {
                        *code_count += 1;
                    }
                }
            }
        }
        (lines, code)
    });

    let mut lines: HashMap<String, usize> = HashMap::new();
    let mut code: HashMap<String, usize> = HashMap::new();
    for (p_lines, p_code) in per_page {
        for (font, cnt) in p_lines {
            *lines.entry(font).or_insert(0) += cnt;
        }
        for (font, cnt) in p_code {
            *code.entry(font).or_insert(0) += cnt;
        }
    }

    lines
        .into_iter()
        .map(|(font, count)| {
            let is_code = if count > 0 {
                let c = code.get(&font).copied().unwrap_or(0);
                (c as f64 / count as f64) > MONO_PROSE_MAX_CODE_SHARE
            } else {
                is_formula_font(&font, None)
            };
            (font, is_code)
        })
        .collect()
}

/// Builds a `pdf.formular_font_pattern` override when `pdf`'s monospace fonts disagree with
/// BabelDOC's default name-only rule, or `None` if the default already agrees on every font.
pub fn formula_font_override(pdf: &Path) -> Result<Option<String>, BridgeError> {
    let wanted = code_fonts(pdf)?;
    let mut names: Vec<&str> = wanted
        .iter()
        .filter_map(|(font, &is_code)| is_code.then_some(font.as_str()))
        .collect();
    names.sort_unstable();

    let mut parts = Vec::with_capacity(names.len() + 1);
    parts.push(format!("({DEFAULT_FORMULA_FONT_PATTERN})"));
    for name in names {
        parts.push(regex::escape(name));
    }
    let pattern = parts.join("|");

    if wanted
        .keys()
        .all(|font| is_formula_font(font, Some(&pattern)) == is_formula_font(font, None))
    {
        return Ok(None);
    }
    Ok(Some(pattern))
}

/// Writes `pdf` to `target` with every page's `/Rotate` baked into its content stream and every
/// sideways page turned upright (`90` or `270` degrees clockwise). Returns `Ok(None)` without
/// writing when no page required changes.
pub fn upright_copy(pdf: &Path, target: &Path) -> Result<Option<PathBuf>, BridgeError> {
    let (out_path, _) = upright_copy_or_load(pdf, target)?;
    if out_path == pdf {
        Ok(None)
    } else {
        Ok(Some(out_path))
    }
}

/// Single-pass pre-scan results derived alongside upright normalization so `run_document`
/// avoids re-tracing every page separately for `image_pages` and `code_fonts`.
#[derive(Debug, Clone, Default)]
pub struct DocPreScan {
    pub image_pages: HashSet<usize>,
    pub code_fonts: HashMap<String, bool>,
}

fn prescan_page(
    doc: &Document,
    number: usize,
    page_id: ObjectId,
) -> (i64, bool, HashMap<String, usize>, HashMap<String, usize>) {
    let trace = trace_page(doc, page_id);
    let blocks = blocks_from_trace(&trace);

    // 1) Sideways turn detection.
    let mut up = 0usize;
    let mut down = 0usize;
    let mut across = 0usize;
    for block in &blocks {
        for line in &block.lines {
            if !(line.dir.0.is_finite() && line.dir.1.is_finite()) {
                continue;
            }
            let dir = (line.dir.0.round() as i32, line.dir.1.round() as i32);
            let count = line
                .spans
                .iter()
                .flat_map(|s| s.chars.iter())
                .filter(|ch| char::from_u32(ch.c).is_some_and(|c| !c.is_whitespace()))
                .count();
            match dir {
                (0, -1) => up += count,
                (0, 1) => down += count,
                (1, 0) => across += count,
                _ => {}
            }
        }
    }
    let (turn_dir, most) = if up >= down { (90i64, up) } else { (270i64, down) };
    let turn = if most >= SIDEWAYS_CHARS && most > 2 * across {
        turn_dir
    } else {
        0
    };

    // 2) Image-only page classification.
    let mut visible = 0usize;
    for event in &trace.events {
        let DeviceEvent::TextObject { kind, glyphs: range, .. } = event else {
            continue;
        };
        if matches!(kind, TextEventKind::Ignore) {
            continue;
        }
        for g in &trace.glyphs[range.clone()] {
            if char::from_u32(g.code).is_some_and(|c| !c.is_whitespace()) {
                visible += 1;
            }
            for &extra in &g.extra {
                if char::from_u32(extra).is_some_and(|c| !c.is_whitespace()) {
                    visible += 1;
                }
            }
        }
    }
    let is_image_page = if visible >= IMAGE_PAGE_MAX_CHARS {
        false
    } else {
        let rect = displayed_page_rect(doc, page_id);
        let area = rect_area(rect);
        if area <= 0.0 {
            false
        } else {
            let trace_rect: geom::Rect = [0.0, 0.0, trace.size.0 as f32, trace.size.1 as f32];
            let covered: f64 = draw::images(&trace.events, trace_rect)
                .into_iter()
                .map(|info| rect_area(geom::intersect(info.bbox, rect)))
                .sum();
            covered / area >= IMAGE_PAGE_MIN_COVER
        }
    };

    // 3) Monospace code-font statistics.
    let mut lines: HashMap<String, usize> = HashMap::new();
    let mut code: HashMap<String, usize> = HashMap::new();
    for block in &blocks {
        for line in &block.lines {
            let mut per_font: HashMap<&str, String> = HashMap::new();
            for span in &line.spans {
                if mono_font_re().is_match(&span.style.font) {
                    let buf = per_font.entry(span.style.font.as_str()).or_default();
                    for ch in &span.chars {
                        buf.push(char::from_u32(ch.c).unwrap_or('\u{fffd}'));
                    }
                }
            }
            for (font, raw_text) in per_font {
                let line_count = lines.entry(font.to_string()).or_insert(0);
                let code_count = code.entry(font.to_string()).or_insert(0);
                let text = normalize_whitespace(&raw_text);
                if text.chars().filter(|ch| ch.is_alphabetic()).count() < 2 {
                    continue;
                }
                *line_count += 1;
                if code_line_re().is_match(&text) {
                    *code_count += 1;
                }
            }
        }
    }
    let _ = number;
    (turn, is_image_page, lines, code)
}

fn finalize_code_fonts(
    per_page: impl IntoIterator<Item = (HashMap<String, usize>, HashMap<String, usize>)>,
) -> HashMap<String, bool> {
    let mut lines: HashMap<String, usize> = HashMap::new();
    let mut code: HashMap<String, usize> = HashMap::new();
    for (p_lines, p_code) in per_page {
        for (font, cnt) in p_lines {
            *lines.entry(font).or_insert(0) += cnt;
        }
        for (font, cnt) in p_code {
            *code.entry(font).or_insert(0) += cnt;
        }
    }
    lines
        .into_iter()
        .map(|(font, count)| {
            let is_code = if count > 0 {
                let c = code.get(&font).copied().unwrap_or(0);
                (c as f64 / count as f64) > MONO_PROSE_MAX_CODE_SHARE
            } else {
                is_formula_font(&font, None)
            };
            (font, is_code)
        })
        .collect()
}

/// Loads `pdf` once, normalizes any `/Rotate` or sideways pages, and returns
/// `(effective_path, shared_doc, prescan)` so callers get `image_pages` and `code_fonts`
/// from the same single parallel page trace without re-tracing the document.
pub fn upright_copy_or_load_with_prescan(
    pdf: &Path,
    target: &Path,
) -> Result<(PathBuf, Arc<Document>, DocPreScan), BridgeError> {
    let mut doc = load_pdf(pdf)?;
    let page_ids: Vec<ObjectId> = doc.get_pages().into_values().collect();
    let mut changed = false;

    for &page_id in &page_ids {
        let (_, rot) = interp::page_box(&doc, page_id);
        if rot != 0 {
            edit::remove_rotation(&mut doc, page_id)?;
            changed = true;
        }
    }

    let numbered: Vec<(usize, ObjectId)> = page_ids
        .iter()
        .enumerate()
        .map(|(i, &pid)| (i + 1, pid))
        .collect();
    let scanned = par_map_bounded(&numbered, MAX_TRACE_WORKERS, |&(num, pid)| {
        prescan_page(&doc, num, pid)
    });

    let mut sideways_changed = false;
    let mut image_pages = HashSet::new();
    let mut font_stats = Vec::with_capacity(scanned.len());
    for ((num, page_id), (turn, is_img, p_lines, p_code)) in numbered.into_iter().zip(scanned) {
        if turn != 0 {
            edit::rotate_and_bake(&mut doc, page_id, turn)?;
            changed = true;
            sideways_changed = true;
        }
        if is_img {
            image_pages.insert(num);
        }
        font_stats.push((p_lines, p_code));
    }

    let prescan = if sideways_changed {
        // Sideways pages were rotated in place; recompute image_pages/code_fonts on the upright doc.
        let img = image_pages_doc(&doc, None).into_iter().collect();
        let cf = code_fonts_from_doc(&doc);
        DocPreScan {
            image_pages: img,
            code_fonts: cf,
        }
    } else {
        DocPreScan {
            image_pages,
            code_fonts: finalize_code_fonts(font_stats),
        }
    };

    if !changed {
        return Ok((pdf.to_path_buf(), Arc::new(doc), prescan));
    }

    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    doc.save_compact(target)?;
    Ok((target.to_path_buf(), Arc::new(doc), prescan))
}

/// Loads `pdf` once, normalizes any `/Rotate` or sideways pages (saving to `target` only when
/// modified), and returns `(effective_path, shared_doc)` so callers reuse the parsed [`Document`].
pub fn upright_copy_or_load(
    pdf: &Path,
    target: &Path,
) -> Result<(PathBuf, Arc<Document>), BridgeError> {
    let (path, doc, _) = upright_copy_or_load_with_prescan(pdf, target)?;
    Ok((path, doc))
}

// ============================================================================
// Preview Rendering, Page Specs, Merging & Hashing
// ============================================================================

/// Renders 1-based `page` of `pdf` to PNG bytes at `dpi` (clamped to
/// `PREVIEW_MIN_DPI..=PREVIEW_MAX_DPI`), returning `(png, width, height, total_pages)`.
///
/// Keeps a small mtime+size LRU cache of parsed `(Arc<Document>, Mutex<RenderFontCache>)`
/// instances so rapid page flipping in the preview UI skips re-reading the PDF and reuses
/// already-parsed embedded font programs and glyph outlines across pages.
pub fn render_page(pdf: &Path, page: usize, dpi: u32) -> Result<(Vec<u8>, u32, u32, usize), BridgeError> {
    const RENDER_DOC_CACHE_CAPACITY: usize = 4;
    type RenderCacheEntry = (
        FileStatKey,
        Arc<Document>,
        Arc<Mutex<render::glyph::RenderFontCache>>,
    );
    static RENDER_DOC_CACHE: OnceLock<Mutex<VecDeque<RenderCacheEntry>>> = OnceLock::new();

    let key = file_stat_key(pdf)?;
    let cache = RENDER_DOC_CACHE
        .get_or_init(|| Mutex::new(VecDeque::with_capacity(RENDER_DOC_CACHE_CAPACITY)));
    let (doc, font_cache) = {
        let mut hit = None;
        if let Ok(mut guard) = cache.lock() {
            if let Some(pos) = guard.iter().position(|(k, _, _)| k == &key) {
                if let Some(entry) = guard.remove(pos) {
                    hit = Some((Arc::clone(&entry.1), Arc::clone(&entry.2)));
                    guard.push_back(entry);
                }
            }
        }
        match hit {
            Some(cached) => cached,
            None => {
                let loaded = Arc::new(load_pdf(pdf)?);
                let fc = Arc::new(Mutex::new(render::glyph::RenderFontCache::new()));
                if let Ok(mut guard) = cache.lock() {
                    if guard.len() >= RENDER_DOC_CACHE_CAPACITY {
                        guard.pop_front();
                    }
                    guard.push_back((key, Arc::clone(&loaded), Arc::clone(&fc)));
                }
                (loaded, fc)
            }
        }
    };

    let total = doc.get_pages().len();
    if page == 0 || page > total {
        return Err(BridgeError::PageRange(format!(
            "page {page} out of range for a {total}-page document"
        )));
    }
    let zoom = dpi.clamp(PREVIEW_MIN_DPI, PREVIEW_MAX_DPI);
    let rendered = {
        let mut fc_guard = font_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        render::render_page_png_with_cache(&doc, page - 1, zoom as f32, &mut fc_guard)?
    };
    Ok((rendered.png, rendered.width, rendered.height, rendered.total_pages))
}

/// Compresses a list of page numbers into range notation: `[6, 7, 8, 12]` -> `"6-8,12"`.
pub fn compress_pages(pages: &[usize]) -> String {
    let mut sorted = pages.to_vec();
    sorted.sort_unstable();

    let mut out = Vec::new();
    let mut range: Option<(usize, usize)> = None;
    for page in sorted {
        match range {
            None => range = Some((page, page)),
            Some((start, prev)) if page == prev.saturating_add(1) => range = Some((start, page)),
            Some((start, prev)) => {
                out.push(format_page_run(start, prev));
                range = Some((page, page));
            }
        }
    }
    if let Some((start, prev)) = range {
        out.push(format_page_run(start, prev));
    }
    out.join(",")
}

fn format_page_run(start: usize, end: usize) -> String {
    if start == end {
        start.to_string()
    } else {
        format!("{start}-{end}")
    }
}

/// Parses a page specification such as `"1-5,9"` into sorted unique 1-based page numbers
/// clamped to `1..=total`.
pub fn parse_pages(spec: &str, total: usize) -> Result<Vec<usize>, BridgeError> {
    let mut pages = BTreeSet::new();
    let total_i64 = total as i64;

    for raw_part in spec.split(',') {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((first_s, last_s)) = part.split_once('-') {
            let first: i64 = first_s.trim().parse().map_err(|_| {
                BridgeError::Value(format!("invalid page range start in {spec:?}: {part:?}"))
            })?;
            let last: i64 = last_s.trim().parse().map_err(|_| {
                BridgeError::Value(format!("invalid page range end in {spec:?}: {part:?}"))
            })?;
            let lo = first.max(1);
            let hi = last.min(total_i64);
            if lo <= hi {
                for p in lo..=hi {
                    pages.insert(p as usize);
                }
            }
        } else {
            let p: i64 = part.parse().map_err(|_| {
                BridgeError::Value(format!("invalid page number in {spec:?}: {part:?}"))
            })?;
            if (1..=total_i64).contains(&p) {
                pages.insert(p as usize);
            }
        }
    }

    Ok(pages.into_iter().collect())
}

/// Rebuilds a `total`-page PDF at `out` by picking 1-based page `n` from `picks[&n]`.
pub fn merge_pages(
    picks: &HashMap<usize, PathBuf>,
    total: usize,
    out: &Path,
) -> Result<PathBuf, BridgeError> {
    let empty: HashMap<PathBuf, Arc<Document>> = HashMap::new();
    let (path, _) = merge_pages_returning_doc(picks, &empty, total, out)?;
    Ok(path)
}

/// Same as [`merge_pages`], reusing already-loaded in-memory chunk/source documents from
/// `cached_docs` and returning `(out_path, merged_doc)` so `judge_doc` can inspect the result
/// without re-reading and re-parsing `out` from disk.
pub fn merge_pages_returning_doc(
    picks: &HashMap<usize, PathBuf>,
    cached_docs: &HashMap<PathBuf, Arc<Document>>,
    total: usize,
    out: &Path,
) -> Result<(PathBuf, Arc<Document>), BridgeError> {
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut entries: Vec<(usize, &Path)> = Vec::with_capacity(total);
    for page in 1..=total {
        let src = picks.get(&page).ok_or_else(|| {
            BridgeError::Value(format!("merge_pages missing source for page {page}"))
        })?;
        entries.push((page, src.as_path()));
    }
    let merged = edit::merge_pages_with_cache(&entries, cached_docs, total, out)?;
    Ok((out.to_path_buf(), Arc::new(merged)))
}

/// Returns the first 8 lowercase hex characters of `path`'s SHA-256 digest (cached by mtime+size).
pub fn sha256_short(path: &Path) -> Result<String, BridgeError> {
    static CACHE: OnceLock<Mutex<VecDeque<(FileStatKey, String)>>> = OnceLock::new();
    let key = file_stat_key(path)?;
    let cache = CACHE.get_or_init(|| Mutex::new(VecDeque::with_capacity(LRU_CACHE_CAPACITY)));

    if let Ok(mut guard) = cache.lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
            if let Some(entry) = guard.remove(pos) {
                let hex = entry.1.clone();
                guard.push_back(entry);
                return Ok(hex);
            }
        }
    }

    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let hex = format!(
        "{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    );

    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= LRU_CACHE_CAPACITY {
            guard.pop_front();
        }
        guard.push_back((key, hex.clone()));
    }

    Ok(hex)
}

// ============================================================================
// Quality-Gate Verdict & Page Routing / Chunking
// ============================================================================

/// Two-layer quality judgement of a PDF, shared by the translation pipeline and `check` command.
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    pub file: String,
    pub pages: usize,
    pub judged_pages: usize,
    pub bad_pages: Vec<usize>,
    pub duplicated: Vec<(usize, String)>,
    pub ratio: f64,
    pub threshold: f64,
    pub action: String,
    pub repair_pages: Vec<usize>,
    pub ignore_cache_suspected: bool,
    pub notdef: Vec<(usize, usize)>,
    pub mangled_identifiers: Vec<(usize, String)>,
}

impl Verdict {
    /// Serializes this verdict to the exact JSON object shape emitted by `Verdict.as_dict()`.
    pub fn as_json(&self) -> Value {
        let duplicated_samples: Vec<Value> = self
            .duplicated
            .iter()
            .take(8)
            .map(|(page, line)| json!({ "page": page, "line": line }))
            .collect();
        let mangled_samples: Vec<Value> = self
            .mangled_identifiers
            .iter()
            .take(8)
            .map(|(page, line)| json!({ "page": page, "line": line }))
            .collect();
        let notdef_glyphs: usize = self.notdef.iter().map(|(_, count)| *count).sum();
        let notdef_pages: Vec<usize> = self.notdef.iter().map(|(page, _)| *page).collect();
        let untranslated_ratio = if self.ratio.is_finite() {
            (self.ratio * 10_000.0).round() / 10_000.0
        } else {
            0.0
        };

        json!({
            "file": self.file,
            "pages": self.pages,
            "judged_pages": self.judged_pages,
            "bad_pages": self.bad_pages,
            "duplicated": self.duplicated.len(),
            "duplicated_samples": duplicated_samples,
            "untranslated_ratio": untranslated_ratio,
            "threshold": self.threshold,
            "action": self.action,
            "repair_pages": self.repair_pages,
            "ignore_cache_suspected": self.ignore_cache_suspected,
            "notdef_glyphs": notdef_glyphs,
            "notdef_pages": notdef_pages,
            "mangled_identifiers": self.mangled_identifiers.len(),
            "mangled_samples": mangled_samples,
        })
    }
}

/// Runs page-level, line-level duplicate, and layout-flaw checks on `pdf` and returns a [`Verdict`].
pub fn judge(
    pdf: &Path,
    only: Option<&[usize]>,
    page_spec: Option<&str>,
    max_bad_ratio: f64,
) -> Result<Verdict, BridgeError> {
    if !max_bad_ratio.is_finite() {
        return Err(BridgeError::Value(format!(
            "max_bad_ratio must be finite, got {max_bad_ratio}"
        )));
    }
    let pages = Pages::open(pdf)?;
    judge_pages(pages, only, page_spec, max_bad_ratio)
}

/// Same as [`judge`], inspecting an already-in-memory [`Arc<Document>`] without reloading `pdf`
/// from disk.
pub fn judge_doc(
    pdf: &Path,
    doc: Arc<Document>,
    only: Option<&[usize]>,
    page_spec: Option<&str>,
    max_bad_ratio: f64,
) -> Result<Verdict, BridgeError> {
    if !max_bad_ratio.is_finite() {
        return Err(BridgeError::Value(format!(
            "max_bad_ratio must be finite, got {max_bad_ratio}"
        )));
    }
    let pages = Pages::from_shared_doc(pdf.to_path_buf(), doc, true);
    judge_pages(pages, only, page_spec, max_bad_ratio)
}

fn judge_pages(
    mut pages: Pages,
    only: Option<&[usize]>,
    page_spec: Option<&str>,
    max_bad_ratio: f64,
) -> Result<Verdict, BridgeError> {
    let total = pages.len();

    let owned_scope: Option<Vec<usize>> = if let Some(slice) = only {
        Some(slice.to_vec())
    } else if let Some(spec) = page_spec.filter(|s| !s.is_empty()) {
        let parsed = parse_pages(spec, total)?;
        if parsed.is_empty() {
            return Err(BridgeError::Value(format!(
                "pages {spec:?} selects no page of a {total}-page document"
            )));
        }
        Some(parsed)
    } else {
        None
    };

    let scope = owned_scope.as_deref();
    if let Some(slice) = scope {
        pages.preload(slice, true);
    } else {
        let all: Vec<usize> = (1..=total).collect();
        pages.preload(&all, true);
    }
    let (bad_pages, judged_pages) = page_health(&mut pages, scope);
    let duplicated = duplicated_lines(&mut pages, scope, 3);
    let (notdef, mangled_identifiers) = layout_flaws(&mut pages, scope);

    let ratio = if judged_pages > 0 {
        bad_pages.len() as f64 / judged_pages as f64
    } else {
        0.0
    };
    let repair_set: BTreeSet<usize> = bad_pages
        .iter()
        .copied()
        .chain(duplicated.iter().map(|(p, _)| *p))
        .collect();
    let repair_pages: Vec<usize> = repair_set.into_iter().collect();

    let action = if ratio > max_bad_ratio {
        "reject"
    } else if !repair_pages.is_empty() {
        "repair"
    } else {
        "ok"
    }
    .to_string();

    let ignore_cache_suspected = duplicated.len() > CACHE_SUSPECT_DUPES;

    Ok(Verdict {
        file: pages.path().to_string_lossy().into_owned(),
        pages: total,
        judged_pages,
        bad_pages,
        duplicated,
        ratio,
        threshold: max_bad_ratio,
        action,
        repair_pages,
        ignore_cache_suspected,
        notdef,
        mangled_identifiers,
    })
}

/// Routes each 1-based page in `wanted` to `"ocr"` (image-only page) or `"native"` (text page).
pub fn route_pages(pdf: &Path, wanted: &[usize]) -> Result<HashMap<usize, String>, BridgeError> {
    let doc = load_pdf(pdf)?;
    Ok(route_pages_doc(&doc, wanted))
}

/// Same as [`route_pages`], operating on an already-loaded [`Document`] without re-reading disk.
pub fn route_pages_doc(doc: &Document, wanted: &[usize]) -> HashMap<usize, String> {
    let scanned: HashSet<usize> = image_pages_doc(doc, Some(wanted)).into_iter().collect();
    let mut out = HashMap::with_capacity(wanted.len());
    for &page in wanted {
        let engine = if scanned.contains(&page) { "ocr" } else { "native" };
        out.insert(page, engine.to_string());
    }
    out
}

/// Groups `wanted` pages by routed engine (`"ocr"` first, then `"native"`, plus any extra engine
/// labels in encounter order) and splits each engine's pages into chunks of at most `size`.
///
/// When `size == 0`, all pages for a given engine are returned as a single chunk.
pub fn chunk_pages(
    wanted: &[usize],
    routes: &HashMap<usize, String>,
    size: usize,
) -> Vec<(String, Vec<usize>)> {
    let mut engines: Vec<String> = vec!["ocr".to_string(), "native".to_string()];
    for &page in wanted {
        if let Some(eng) = routes.get(&page) {
            if !engines.iter().any(|e| e == eng) {
                engines.push(eng.clone());
            }
        }
    }

    let mut chunks = Vec::new();
    for engine in engines {
        let group: Vec<usize> = wanted
            .iter()
            .copied()
            .filter(|p| routes.get(p).map(String::as_str) == Some(engine.as_str()))
            .collect();
        if group.is_empty() {
            continue;
        }
        if size == 0 {
            chunks.push((engine, group));
        } else {
            for slice in group.chunks(size) {
                chunks.push((engine.clone(), slice.to_vec()));
            }
        }
    }
    chunks
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::{Dictionary, Object, Stream};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_path(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "pdf2zh_pdf_ops_{label}_{}_{nanos}.pdf",
            std::process::id()
        ))
    }

    fn crate_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }

    fn add_type1_font(doc: &mut Document, base_font: &str) -> ObjectId {
        let mut font = Dictionary::new();
        font.set("Type", Object::Name(b"Font".to_vec()));
        font.set("Subtype", Object::Name(b"Type1".to_vec()));
        font.set("BaseFont", Object::Name(base_font.as_bytes().to_vec()));
        doc.add_object(font)
    }

    /// Adds a Type0/Identity-H font with a ToUnicode CMap mapping 2-byte UTF-16BE BMP codepoints
    /// so synthetic PDFs can contain arbitrary CJK text without needing an external TTF file.
    fn add_cjk_font(doc: &mut Document, base_font: &str) -> ObjectId {
        let cmap = concat!(
            "/CIDInit /ProcSet findresource begin\n",
            "12 dict begin\n",
            "begincmap\n",
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n",
            "/CMapName /Adobe-Identity-UCS def\n",
            "/CMapType 2 def\n",
            "1 begincodespacerange\n",
            "<0000> <FFFF>\n",
            "endcodespacerange\n",
            "1 beginbfrange\n",
            "<0020> <FFFF> <0020>\n",
            "endbfrange\n",
            "endcmap\n",
            "CMapName currentdict /CMap defineresource pop\n",
            "end\n",
            "end\n",
        );
        let tounicode_id = doc.add_object(Stream::new(Dictionary::new(), cmap.as_bytes().to_vec()));

        let mut cid_font = Dictionary::new();
        cid_font.set("Type", Object::Name(b"Font".to_vec()));
        cid_font.set("Subtype", Object::Name(b"CIDFontType2".to_vec()));
        cid_font.set("BaseFont", Object::Name(base_font.as_bytes().to_vec()));
        cid_font.set("DW", 1000i64);
        let cid_id = doc.add_object(cid_font);

        let mut type0 = Dictionary::new();
        type0.set("Type", Object::Name(b"Font".to_vec()));
        type0.set("Subtype", Object::Name(b"Type0".to_vec()));
        type0.set("BaseFont", Object::Name(base_font.as_bytes().to_vec()));
        type0.set("Encoding", Object::Name(b"Identity-H".to_vec()));
        type0.set("DescendantFonts", Object::Array(vec![Object::Reference(cid_id)]));
        type0.set("ToUnicode", Object::Reference(tounicode_id));
        doc.add_object(type0)
    }

    fn pdf_hex_utf16(text: &str) -> String {
        let mut out = String::from("<");
        for ch in text.chars() {
            let cp = ch as u32;
            out.push_str(&format!("{cp:04X}"));
        }
        out.push('>');
        out
    }

    fn pdf_escape_literal(text: &str) -> String {
        let mut out = String::with_capacity(text.len() + 2);
        out.push('(');
        for ch in text.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '(' => out.push_str("\\("),
                ')' => out.push_str("\\)"),
                c => out.push(c),
            }
        }
        out.push(')');
        out
    }

    fn add_page_with_content(
        doc: &mut Document,
        width: f32,
        height: f32,
        fonts: &[(&str, ObjectId)],
        content: &str,
    ) -> ObjectId {
        let mut font_dict = Dictionary::new();
        for &(name, id) in fonts {
            font_dict.set(name, Object::Reference(id));
        }
        let mut res = Dictionary::new();
        res.set("Font", Object::Dictionary(font_dict));

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set(
            "MediaBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(width),
                Object::Real(height),
            ]),
        );
        page.set("Resources", Object::Dictionary(res));
        if !content.is_empty() {
            let stm_id = doc.add_object(Stream::new(Dictionary::new(), content.as_bytes().to_vec()));
            page.set("Contents", Object::Reference(stm_id));
        }
        edit::append_page_dict(doc, page).unwrap()
    }

    // ------------------------------------------------------------------------
    // Page-spec & helper unit tests
    // ------------------------------------------------------------------------

    #[test]
    fn compress_and_parse_pages_edge_cases() {
        assert_eq!(compress_pages(&[]), "");
        assert_eq!(compress_pages(&[5]), "5");
        assert_eq!(compress_pages(&[6, 7, 8, 12]), "6-8,12");
        assert_eq!(compress_pages(&[12, 8, 6, 7, 1, 2]), "1-2,6-8,12");

        assert_eq!(parse_pages("1-5,9", 10).unwrap(), vec![1, 2, 3, 4, 5, 9]);
        assert_eq!(parse_pages("1-5,9", 3).unwrap(), vec![1, 2, 3]);
        assert_eq!(parse_pages(" 3 , 1 - 2 , , 2 ", 10).unwrap(), vec![1, 2, 3]);
        assert_eq!(parse_pages("0-2,15", 5).unwrap(), vec![1, 2]);
        assert_eq!(parse_pages("5-2", 10).unwrap(), Vec::<usize>::new());
        // Huge upper bound clamped to document total without OOM.
        assert_eq!(parse_pages("1-999999999999", 4).unwrap(), vec![1, 2, 3, 4]);

        assert!(matches!(parse_pages("abc", 10), Err(BridgeError::Value(_))));
        assert!(matches!(parse_pages("1-foo", 10), Err(BridgeError::Value(_))));
        assert!(matches!(parse_pages("-3", 10), Err(BridgeError::Value(_))));
    }

    #[test]
    fn truncate_chars_handles_multibyte_utf8() {
        let s = "中文测试ABCdef";
        assert_eq!(truncate_chars(s, 0), "");
        assert_eq!(truncate_chars(s, 2), "中文");
        assert_eq!(truncate_chars(s, 5), "中文测试A");
        assert_eq!(truncate_chars(s, 90), s);
    }

    // ------------------------------------------------------------------------
    // Formula font classifier tests
    // ------------------------------------------------------------------------

    #[test]
    fn formula_font_classification_handles_math_and_prose_families() {
        let names = [
            ("CMSY10", true),
            ("CMMI12", true),
            ("CMR10", false),
            ("MSBM10", true),
            ("TeX-cmex", true),
            ("rsfs10", true),
            ("SymbolMT", false),
            ("CambriaMath", false),
            ("Calibri", false),
            ("Arial-BoldMT", false),
            ("TimesNewRomanPSMT", false),
            ("WorkSans-Regular", false),
            ("Fraunces-9ptBlack", false),
            ("LatinModernMath-Regular", true),
            ("LINEW10", true),
            ("AdvPSSym", true),
            ("Helvetica", false),
            ("CourierNewPSMT", false),
            ("Consolas", false),
            ("ABCDEF+CMSY10", true),
            ("ABCDEF+Calibri", false),
            ("ABCDEF+", false),
            ("", false),
        ];

        let ours = format!("({DEFAULT_FORMULA_FONT_PATTERN})");
        for (name, expected) in names {
            assert_eq!(
                is_formula_font(name, None),
                expected,
                "default pattern mismatch for {name}"
            );
            assert_eq!(
                is_formula_font(name, Some(&ours)),
                expected,
                "narrow pattern drifted from default for {name}"
            );
        }

        // Default pattern keeps *Mono/*Code as formula; narrow pattern releases them.
        assert!(is_formula_font("JetBrainsMono-Regular", None));
        assert!(!is_formula_font("JetBrainsMono-Regular", Some(&ours)));
        assert!(is_formula_font("FiraCode-Medium", None));
        assert!(!is_formula_font("FiraCode-Medium", Some(&ours)));

        // Custom broad pattern must anchor at start (matching Python re.match), not substring.
        assert!(is_formula_font("Consolas-Bold", Some("Consolas")));
        assert!(!is_formula_font("MyConsolas", Some("Consolas")));
        // Empty broad string falls back to default broad pattern (Python `broad or _BROAD_FORMULA_FONTS`).
        assert!(is_formula_font("JetBrainsMono-Regular", Some("")));
    }

    // ------------------------------------------------------------------------
    // Prose word & code line boundary tests
    // ------------------------------------------------------------------------

    #[test]
    fn prose_word_boundary_cases() {
        assert_eq!(find_prose_words("startService"), Vec::<&str>::new());
        assert_eq!(find_prose_words("UI"), Vec::<&str>::new());
        assert_eq!(find_prose_words("x86"), Vec::<&str>::new());
        assert_eq!(find_prose_words("foo.bar"), vec!["foo"]);
        assert_eq!(find_prose_words("Attention"), vec!["Attention"]);
        assert_eq!(
            find_prose_words("Attention is all you need, not startService or x86."),
            vec!["Attention", "all", "you", "need", "not"]
        );
        assert_eq!(find_prose_words("Bagged SVM, AdaBoost"), vec!["Bagged"]);
        assert_eq!(find_prose_words("A.bar foo_bar _abc abc1"), Vec::<&str>::new());
        assert!(has_prose_word("Hello world"));
        assert!(!has_prose_word("UI x86 startService"));
        assert_eq!(count_prose_words_in_line("KM Table in R"), 1);

        let r_slide = "KM Table in R\nlibrary(survival)\nSmodel<-survfit(Surv(Time,Status)~1,data=mydata)\nsummary(Smodel, censored=TRUE)\n";
        assert_eq!(prose_lines(r_slide), vec!["KM Table in R"]);
        assert_eq!(prose_words(r_slide), 1);
    }

    // ------------------------------------------------------------------------
    // Page health, duplicated lines, layout flaws, and judge tests
    // ------------------------------------------------------------------------

    #[test]
    fn page_health_distinguishes_translated_blank_code_and_untranslated() {
        let mut doc = Document::new();
        let helv = add_type1_font(&mut doc, "Helvetica");
        let cjk = add_cjk_font(&mut doc, "SimSun");

        let english = "Liquid with a flash point below twenty eight degrees celsius.";
        let chinese = "闪点低于二十八摄氏度的液体，属于甲类火灾危险性。";

        // Page 1: translated (CJK >= 5) -> healthy
        let p1 = format!("BT /FC 11 Tf 72 720 Td {} Tj ET\n", pdf_hex_utf16(chinese));
        add_page_with_content(&mut doc, 595.0, 842.0, &[("F1", helv), ("FC", cjk)], &p1);

        // Page 2: untranslated English (>= 40 Latin, 0 CJK) -> bad
        let p2 = format!(
            "BT /F1 11 Tf 72 720 Td {} Tj ET\n",
            pdf_escape_literal(&format!("{english} {english}"))
        );
        add_page_with_content(&mut doc, 595.0, 842.0, &[("F1", helv)], &p2);

        // Page 3: blank / image-like (0 Latin, 0 CJK) -> not judged
        add_page_with_content(&mut doc, 595.0, 842.0, &[("F1", helv)], "");

        // Page 4: code slide with short translated title ("R 中的 KM 表" = 3 CJK, 0 prose words left) -> healthy
        let p4 = format!(
            "BT /FC 16 Tf 72 760 Td {} Tj ET\n\
             BT /F1 11 Tf 72 700 Td (library\\(survival\\)) Tj ET\n\
             BT /F1 11 Tf 72 680 Td (Smodel<-survfit\\(Surv\\(Time,Status\\)~1,data=mydata\\)) Tj ET\n\
             BT /F1 11 Tf 72 660 Td (summary\\(Smodel, censored=TRUE\\)) Tj ET\n",
            pdf_hex_utf16("R 中的 KM 表"),
        );
        add_page_with_content(&mut doc, 595.0, 842.0, &[("F1", helv), ("FC", cjk)], &p4);

        let mut pages = Pages::from_doc(PathBuf::from("synthetic.pdf"), doc, false);
        let (bad, judged) = page_health(&mut pages, None);
        assert_eq!(bad, vec![2]);
        assert_eq!(judged, 3);

        // Scoped check on page 1 only.
        let (bad_sub, judged_sub) = page_health(&mut pages, Some(&[1, 3]));
        assert!(bad_sub.is_empty());
        assert_eq!(judged_sub, 1);
    }

    #[test]
    fn duplicated_lines_and_layout_flaws_match_check_gate() {
        let mut doc = Document::new();
        let helv = add_type1_font(&mut doc, "Helvetica");
        let cjk = add_cjk_font(&mut doc, "SimSun");

        let header = "How to learn a new field fast";
        let missed = "Liquid with a flash point below twenty eight degrees";

        let content = format!(
            "BT /F1 11 Tf 40 360 Td {} Tj ET\n\
             BT /F1 11 Tf 40 40 Td {} Tj ET\n\
             BT /F1 11 Tf 40 280 Td {} Tj ET\n\
             BT /FC 11 Tf 640 360 Td {} Tj ET\n\
             BT /FC 11 Tf 640 40 Td {} Tj ET\n\
             BT /F1 11 Tf 640 280 Td {} Tj ET\n\
             BT /FC 11 Tf 640 200 Td {} Tj ET\n\
             BT /F1 11 Tf 40 140 Td (Royal L. Woods) Tj ET\n\
             BT /F1 11 Tf 640 140 Td (Royal L. Woods) Tj ET\n\
             BT /F1 11 Tf 40 100 Td (Bagged SVM, AdaBoost) Tj ET\n\
             BT /F1 11 Tf 640 100 Td (Bagged SVM, AdaBoost) Tj ET\n",
            pdf_escape_literal(header),
            pdf_escape_literal(header),
            pdf_escape_literal(missed),
            pdf_hex_utf16("如何快速学习一个新领域"),
            pdf_hex_utf16("如何快速学习一个新领域"),
            pdf_escape_literal(missed),
            pdf_hex_utf16("传感器类型 TYPE_加速度计 的读数"),
        );
        add_page_with_content(&mut doc, 1200.0, 400.0, &[("F1", helv), ("FC", cjk)], &content);

        let mut pages = Pages::from_doc(PathBuf::from("dual.pdf"), doc, true);
        let dupes = duplicated_lines(&mut pages, None, 3);
        assert_eq!(dupes, vec![(1, missed.to_string())]);

        let (_notdef, mangled) = layout_flaws(&mut pages, None);
        assert_eq!(mangled.len(), 1);
        assert_eq!(mangled[0].0, 1);
        assert!(mangled[0].1.contains("TYPE_加速度计"));
    }

    #[test]
    fn judge_returns_ok_repair_and_reject_actions() {
        let ok_path = unique_temp_path("judge_ok");
        let repair_path = unique_temp_path("judge_repair");
        let reject_path = unique_temp_path("judge_reject");

        // 1. OK PDF: 2 translated pages.
        {
            let mut doc = Document::new();
            let cjk = add_cjk_font(&mut doc, "SimSun");
            let c = format!(
                "BT /FC 11 Tf 72 720 Td {} Tj ET\n",
                pdf_hex_utf16("这是一段已经完整翻译成中文的正文内容。")
            );
            add_page_with_content(&mut doc, 595.0, 842.0, &[("FC", cjk)], &c);
            add_page_with_content(&mut doc, 595.0, 842.0, &[("FC", cjk)], &c);
            doc.save_compact(&ok_path).unwrap();
        }
        let v_ok = judge(&ok_path, None, None, MAX_BAD_RATIO).unwrap();
        assert_eq!(v_ok.action, "ok");
        assert_eq!(v_ok.pages, 2);
        assert_eq!(v_ok.judged_pages, 2);
        assert!(v_ok.bad_pages.is_empty());
        assert!(v_ok.repair_pages.is_empty());
        let j = v_ok.as_json();
        assert_eq!(j["action"], "ok");
        assert_eq!(j["untranslated_ratio"], 0.0);

        // 2. REPAIR PDF: 1 dual page with Chinese translation + 1 duplicated English line (ratio 0.0 <= 0.10, repair_pages=[1]).
        {
            let mut doc = Document::new();
            let helv = add_type1_font(&mut doc, "Helvetica");
            let cjk = add_cjk_font(&mut doc, "SimSun");
            let missed = "Liquid with a flash point below twenty eight degrees";
            let c = format!(
                "BT /F1 11 Tf 40 300 Td {} Tj ET\n\
                 BT /F1 11 Tf 640 300 Td {} Tj ET\n\
                 BT /FC 11 Tf 640 200 Td {} Tj ET\n",
                pdf_escape_literal(missed),
                pdf_escape_literal(missed),
                pdf_hex_utf16("其余段落已经正常翻译成中文内容。"),
            );
            add_page_with_content(&mut doc, 1200.0, 400.0, &[("F1", helv), ("FC", cjk)], &c);
            doc.save_compact(&repair_path).unwrap();
        }
        let v_rep = judge(&repair_path, None, None, MAX_BAD_RATIO).unwrap();
        assert_eq!(v_rep.action, "repair");
        assert_eq!(v_rep.repair_pages, vec![1]);
        assert_eq!(v_rep.duplicated.len(), 1);
        assert!(!v_rep.ignore_cache_suspected);
        assert_eq!(v_rep.as_json()["duplicated"], 1);

        // 3. REJECT PDF: 1 of 2 pages untranslated -> ratio 0.5 > 0.10.
        {
            let mut doc = Document::new();
            let helv = add_type1_font(&mut doc, "Helvetica");
            let cjk = add_cjk_font(&mut doc, "SimSun");
            let ok_c = format!(
                "BT /FC 11 Tf 72 720 Td {} Tj ET\n",
                pdf_hex_utf16("这是一段已经完整翻译成中文的正文内容。")
            );
            let bad_c = "BT /F1 11 Tf 72 720 Td (Liquid with a flash point below twenty eight degrees celsius.) Tj ET\n";
            add_page_with_content(&mut doc, 595.0, 842.0, &[("FC", cjk)], &ok_c);
            add_page_with_content(&mut doc, 595.0, 842.0, &[("F1", helv)], bad_c);
            doc.save_compact(&reject_path).unwrap();
        }
        let v_rej = judge(&reject_path, None, None, MAX_BAD_RATIO).unwrap();
        assert_eq!(v_rej.action, "reject");
        assert_eq!(v_rej.bad_pages, vec![2]);
        assert_eq!(v_rej.repair_pages, vec![2]);
        assert!((v_rej.ratio - 0.5).abs() < 1e-9);
        assert_eq!(v_rej.as_json()["untranslated_ratio"], 0.5);

        // Invalid page_spec selecting no pages returns BridgeError::Value.
        assert!(matches!(
            judge(&reject_path, None, Some("99-100"), MAX_BAD_RATIO),
            Err(BridgeError::Value(_))
        ));
        // Non-finite max_bad_ratio rejected cleanly.
        assert!(matches!(
            judge(&reject_path, None, None, f64::NAN),
            Err(BridgeError::Value(_))
        ));

        let _ = std::fs::remove_file(&ok_path);
        let _ = std::fs::remove_file(&repair_path);
        let _ = std::fs::remove_file(&reject_path);
    }

    // ------------------------------------------------------------------------
    // Real fixture tests: image_pages, route_pages, chunk_pages, render_page
    // ------------------------------------------------------------------------

    #[test]
    fn image_pages_route_pages_and_render_on_real_fixtures() {
        let root = crate_root();
        let scan_pdf = root.join("tests/fixtures/sample-scan.pdf");
        let math_pdf = root.join("tests/fixtures/math-page.pdf");

        assert!(scan_pdf.is_file(), "fixture missing: {}", scan_pdf.display());
        assert!(math_pdf.is_file(), "fixture missing: {}", math_pdf.display());

        // Mixed scanned PDF: page 1 is text ("native"), page 2 is a full-page scan ("ocr").
        let scan_count = page_count(&scan_pdf).unwrap();
        assert_eq!(scan_count, 2);
        let scan_imgs = image_pages(&scan_pdf, None).unwrap();
        assert_eq!(scan_imgs, vec![2]);
        let scan_routes = route_pages(&scan_pdf, &[1, 2]).unwrap();
        assert_eq!(scan_routes.get(&1).map(String::as_str), Some("native"));
        assert_eq!(scan_routes.get(&2).map(String::as_str), Some("ocr"));
        assert_eq!(
            chunk_pages(&[1, 2], &scan_routes, 10),
            vec![("ocr".to_string(), vec![2]), ("native".to_string(), vec![1])]
        );

        // Math PDF: vector/text page -> NOT image-only -> routed to "native".
        let math_count = page_count(&math_pdf).unwrap();
        assert!(math_count >= 1);
        let math_imgs = image_pages(&math_pdf, None).unwrap();
        assert!(math_imgs.is_empty());
        let math_routes = route_pages(&math_pdf, &[1]).unwrap();
        assert_eq!(math_routes.get(&1).map(String::as_str), Some("native"));

        // sha256_short returns 8 lowercase hex chars and is deterministic.
        let h1 = sha256_short(&math_pdf).unwrap();
        let h2 = sha256_short(&math_pdf).unwrap();
        assert_eq!(h1.len(), 8);
        assert!(h1.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f')));
        assert_eq!(h1, h2);

        // render_page: valid page succeeds with PNG signature; out-of-range returns PageRange.
        let (png, w, h, total) = render_page(&math_pdf, 1, 10).unwrap(); // clamped up to PREVIEW_MIN_DPI
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert!(w > 0 && h > 0);
        assert_eq!(total, math_count);

        assert!(matches!(
            render_page(&math_pdf, 0, PREVIEW_DPI),
            Err(BridgeError::PageRange(_))
        ));
        assert!(matches!(
            render_page(&math_pdf, math_count + 1, PREVIEW_DPI),
            Err(BridgeError::PageRange(_))
        ));
        assert!(matches!(
            render_page(&root.join("does-not-exist-xyz.pdf"), 1, PREVIEW_DPI),
            Err(BridgeError::FileNotFound(_))
        ));
    }

    #[test]
    fn chunk_pages_orders_ocr_before_native_and_splits_by_size() {
        let wanted = vec![1, 2, 3, 4, 5, 6];
        let mut routes = HashMap::new();
        routes.insert(1, "native".to_string());
        routes.insert(2, "ocr".to_string());
        routes.insert(3, "native".to_string());
        routes.insert(4, "ocr".to_string());
        routes.insert(5, "native".to_string());
        routes.insert(6, "ocr".to_string());

        let chunks = chunk_pages(&wanted, &routes, 2);
        assert_eq!(
            chunks,
            vec![
                ("ocr".to_string(), vec![2, 4]),
                ("ocr".to_string(), vec![6]),
                ("native".to_string(), vec![1, 3]),
                ("native".to_string(), vec![5]),
            ]
        );

        // size == 0 keeps each engine's pages in a single chunk without panicking.
        let unsplit = chunk_pages(&wanted, &routes, 0);
        assert_eq!(
            unsplit,
            vec![
                ("ocr".to_string(), vec![2, 4, 6]),
                ("native".to_string(), vec![1, 3, 5]),
            ]
        );
    }

    #[test]
    fn primary_font_family_and_formula_override_work_on_synthetic_pdfs() {
        let sans_path = unique_temp_path("sans");
        let serif_path = unique_temp_path("serif");
        let mono_prose_path = unique_temp_path("mono_prose");

        {
            let mut doc = Document::new();
            let helv = add_type1_font(&mut doc, "Helvetica");
            add_page_with_content(
                &mut doc,
                595.0,
                842.0,
                &[("F1", helv)],
                "BT /F1 11 Tf 72 720 Td (Liquid with a flash point below twenty eight degrees.) Tj ET\n",
            );
            doc.save_compact(&sans_path).unwrap();
        }
        {
            let mut doc = Document::new();
            let times = add_type1_font(&mut doc, "Times-Roman");
            add_page_with_content(
                &mut doc,
                595.0,
                842.0,
                &[("F1", times)],
                "BT /F1 11 Tf 72 720 Td (Liquid with a flash point below twenty eight degrees.) Tj ET\n",
            );
            doc.save_compact(&serif_path).unwrap();
        }
        {
            // Prose written in JetBrainsMono-Regular -> code_fonts marks it false -> override releases it.
            let mut doc = Document::new();
            let jb = add_type1_font(&mut doc, "JetBrainsMono-Regular");
            add_page_with_content(
                &mut doc,
                595.0,
                842.0,
                &[("F1", jb)],
                "BT /F1 11 Tf 72 720 Td (Welcome to the lecture on operating systems) Tj ET\n",
            );
            doc.save_compact(&mono_prose_path).unwrap();
        }

        assert_eq!(primary_font_family(&sans_path).unwrap(), Some("sans-serif"));
        assert_eq!(primary_font_family(&serif_path).unwrap(), None);

        let cf = code_fonts(&mono_prose_path).unwrap();
        assert_eq!(cf.get("JetBrainsMono-Regular"), Some(&false));
        let ov = formula_font_override(&mono_prose_path).unwrap();
        assert!(ov.is_some());
        assert!(!is_formula_font("JetBrainsMono-Regular", ov.as_deref()));

        let _ = std::fs::remove_file(&sans_path);
        let _ = std::fs::remove_file(&serif_path);
        let _ = std::fs::remove_file(&mono_prose_path);
    }

    #[test]
    fn upright_copy_returns_none_for_upright_and_bakes_rotation() {
        let src_upright = unique_temp_path("upright_src");
        let dst_upright = unique_temp_path("upright_dst");
        let src_rot = unique_temp_path("rot_src");
        let dst_rot = unique_temp_path("rot_dst");

        {
            let mut doc = Document::new();
            let helv = add_type1_font(&mut doc, "Helvetica");
            add_page_with_content(
                &mut doc,
                595.0,
                842.0,
                &[("F1", helv)],
                "BT /F1 12 Tf 72 720 Td (Hello upright world) Tj ET\n",
            );
            doc.save_compact(&src_upright).unwrap();
        }
        assert_eq!(upright_copy(&src_upright, &dst_upright).unwrap(), None);
        assert!(!dst_upright.exists());

        {
            let mut doc = Document::new();
            let helv = add_type1_font(&mut doc, "Helvetica");
            let pid = add_page_with_content(
                &mut doc,
                595.0,
                842.0,
                &[("F1", helv)],
                "BT /F1 12 Tf 72 720 Td (Rotated page) Tj ET\n",
            );
            doc.get_dictionary_mut(pid).unwrap().set("Rotate", 90i64);
            doc.save_compact(&src_rot).unwrap();
        }
        let out = upright_copy(&src_rot, &dst_rot).unwrap();
        assert_eq!(out, Some(dst_rot.clone()));
        let reloaded = Document::load(&dst_rot).unwrap();
        let pid = *reloaded.get_pages().values().next().unwrap();
        let (_, rot) = interp::page_box(&reloaded, pid);
        assert_eq!(rot, 0);

        let _ = std::fs::remove_file(&src_upright);
        let _ = std::fs::remove_file(&dst_upright);
        let _ = std::fs::remove_file(&src_rot);
        let _ = std::fs::remove_file(&dst_rot);
    }

    #[test]
    fn merge_pages_combines_selected_pages_atomically() {
        let p_a = unique_temp_path("merge_a");
        let p_b = unique_temp_path("merge_b");
        let p_out = unique_temp_path("merge_out");

        {
            let mut doc = Document::new();
            let helv = add_type1_font(&mut doc, "Helvetica");
            add_page_with_content(&mut doc, 595.0, 842.0, &[("F1", helv)], "BT /F1 12 Tf 72 720 Td (FromA1) Tj ET\n");
            add_page_with_content(&mut doc, 595.0, 842.0, &[("F1", helv)], "BT /F1 12 Tf 72 720 Td (FromA2) Tj ET\n");
            doc.save_compact(&p_a).unwrap();
        }
        {
            let mut doc = Document::new();
            let helv = add_type1_font(&mut doc, "Helvetica");
            add_page_with_content(&mut doc, 595.0, 842.0, &[("F1", helv)], "BT /F1 12 Tf 72 720 Td (FromB1) Tj ET\n");
            add_page_with_content(&mut doc, 595.0, 842.0, &[("F1", helv)], "BT /F1 12 Tf 72 720 Td (FromB2) Tj ET\n");
            doc.save_compact(&p_b).unwrap();
        }

        let mut picks = HashMap::new();
        picks.insert(1, p_a.clone());
        picks.insert(2, p_b.clone());
        let merged = merge_pages(&picks, 2, &p_out).unwrap();
        assert_eq!(merged, p_out);

        let mut pages = Pages::open(&p_out).unwrap();
        assert_eq!(pages.len(), 2);
        assert!(pages.text(1).contains("FromA1"));
        assert!(pages.text(2).contains("FromB2"));

        let _ = std::fs::remove_file(&p_a);
        let _ = std::fs::remove_file(&p_b);
        let _ = std::fs::remove_file(&p_out);
    }

    #[test]
    fn upright_copy_turns_sideways_page_with_over_100_upward_chars() {
        let src_sideways = unique_temp_path("sideways_src");
        let dst_sideways = unique_temp_path("sideways_dst");

        {
            let mut doc = Document::new();
            let helv = add_type1_font(&mut doc, "Helvetica");
            // Text matrix [0, 1, -1, 0, x, y] draws text running upward (dir == (0, -1) in top-down space).
            let line1 = "This sideways table runs vertically up the portrait page with plenty of non whitespace characters.";
            let line2 = "Second column of the sideways table ensures the upward count cleanly exceeds one hundred characters.";
            let content = format!(
                "BT /F1 10 Tf 0 1 -1 0 100 100 Tm {} Tj ET\nBT /F1 10 Tf 0 1 -1 0 120 100 Tm {} Tj ET\n",
                pdf_escape_literal(line1),
                pdf_escape_literal(line2),
            );
            add_page_with_content(&mut doc, 595.0, 842.0, &[("F1", helv)], &content);
            doc.save_compact(&src_sideways).unwrap();
        }

        let out = upright_copy(&src_sideways, &dst_sideways).unwrap();
        assert_eq!(out, Some(dst_sideways.clone()));

        let mut pages = Pages::open(&dst_sideways).unwrap();
        let rect = pages.rect(1);
        // Turned 90 degrees clockwise: portrait 595x842 becomes landscape 842x595.
        assert!((rect[2] - 842.0).abs() < 1.0);
        assert!((rect[3] - 595.0).abs() < 1.0);

        let _ = std::fs::remove_file(&src_sideways);
        let _ = std::fs::remove_file(&dst_sideways);
    }

    #[test]
    fn judge_flags_ignore_cache_suspected_when_dupes_exceed_threshold() {
        let path = unique_temp_path("cache_suspect");
        {
            let mut doc = Document::new();
            let helv = add_type1_font(&mut doc, "Helvetica");
            let cjk = add_cjk_font(&mut doc, "SimSun");
            let mut content = format!(
                "BT /FC 11 Tf 640 780 Td {} Tj ET\n",
                pdf_hex_utf16("本页包含足够的中文字符用于触发行级查重。")
            );
            // Emit 11 distinct duplicated English prose lines (> CACHE_SUSPECT_DUPES = 10).
            for i in 0..11 {
                let y = 740 - i * 24;
                let line = format!(
                    "Paragraph number {} discusses experimental methodology carefully",
                    ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo"][i]
                );
                content.push_str(&format!(
                    "BT /F1 10 Tf 40 {y} Td {} Tj ET\nBT /F1 10 Tf 640 {y} Td {} Tj ET\n",
                    pdf_escape_literal(&line),
                    pdf_escape_literal(&line),
                ));
            }
            add_page_with_content(&mut doc, 1200.0, 820.0, &[("F1", helv), ("FC", cjk)], &content);
            doc.save_compact(&path).unwrap();
        }

        let verdict = judge(&path, None, None, MAX_BAD_RATIO).unwrap();
        assert_eq!(verdict.action, "repair");
        assert_eq!(verdict.duplicated.len(), 11);
        assert!(verdict.ignore_cache_suspected);
        let j = verdict.as_json();
        assert_eq!(j["duplicated"], 11);
        // Samples capped at 8, matching Verdict.as_dict().
        assert_eq!(j["duplicated_samples"].as_array().unwrap().len(), 8);
        assert_eq!(j["ignore_cache_suspected"], true);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn layout_flaws_resolves_tex_type1_code_zero_and_ignores_clipped_notdef() {
        let root = crate_root();
        let math_pdf = root.join("tests/fixtures/math-page.pdf");
        let mut math_pages = Pages::open(&math_pdf).unwrap();
        let (notdef, _mangled) = layout_flaws(&mut math_pages, None);
        assert!(
            notdef.is_empty(),
            "TeX Type 1 code-0 glyphs (e.g. CMSY10 /minus) must not report false-positive notdef: {notdef:?}"
        );

        // Synthetic dual page with two CID 0 (.notdef) glyphs on the right half:
        // one clipped away by `W n` (like a stamped inline formula clip) and one visible.
        let mut doc = Document::new();
        let cjk = add_cjk_font(&mut doc, "SimSun");
        let content = concat!(
            // Clipped away: clip rect [620, 620, 640, 640], glyph drawn at (700, 700)
            "q 620 620 20 20 re W n BT /FC 12 Tf 700 700 Td <0000> Tj ET Q\n",
            // Visible: drawn at (700, 500) without clipping
            "BT /FC 12 Tf 700 500 Td <0000> Tj ET\n",
        );
        add_page_with_content(&mut doc, 1200.0, 800.0, &[("FC", cjk)], content);
        let mut pages = Pages::from_doc(PathBuf::from("clip_notdef.pdf"), doc, false);
        let (notdef_clip, _) = layout_flaws(&mut pages, None);
        assert_eq!(notdef_clip, vec![(1, 1)]);

        // Differential left-vs-right check: pre-existing source CID 0 copied to right half
        // must yield 0 net notdef, while an extra right-half CID 0 reports 1.
        let mut diff_doc = Document::new();
        let cjk2 = add_cjk_font(&mut diff_doc, "SimSun");
        let diff_content = concat!(
            // Pre-existing CID 0 on left half AND stamped verbatim onto right half -> net 0
            "BT /FC 12 Tf 100 500 Td <0000> Tj ET\n",
            "BT /FC 12 Tf 700 500 Td <0000> Tj ET\n",
            // Additional right-half-only CID 0 introduced by translation -> net 1
            "BT /FC 12 Tf 700 450 Td <0000> Tj ET\n",
        );
        add_page_with_content(&mut diff_doc, 1200.0, 800.0, &[("FC", cjk2)], diff_content);
        let mut diff_pages = Pages::from_doc(PathBuf::from("diff_notdef.pdf"), diff_doc, false);
        let (notdef_diff, _) = layout_flaws(&mut diff_pages, None);
        assert_eq!(notdef_diff, vec![(1, 1)]);

        // Distinct font objects sharing the same BaseFont name (e.g. source SimSun vs newly
        // embedded right-half SimSun) must NOT mask each other's .notdef counts.
        let mut same_name_doc = Document::new();
        let cjk_left = add_cjk_font(&mut same_name_doc, "SimSun");
        let cjk_right = add_cjk_font(&mut same_name_doc, "SimSun");
        let same_name_content = concat!(
            "BT /FL 12 Tf 100 500 Td <0000> Tj ET\n",
            "BT /FR 12 Tf 700 500 Td <0000> Tj ET\n",
        );
        add_page_with_content(
            &mut same_name_doc,
            1200.0,
            800.0,
            &[("FL", cjk_left), ("FR", cjk_right)],
            same_name_content,
        );
        let mut same_name_pages =
            Pages::from_doc(PathBuf::from("same_name_notdef.pdf"), same_name_doc, false);
        let (notdef_same_name, _) = layout_flaws(&mut same_name_pages, None);
        assert_eq!(notdef_same_name, vec![(1, 1)]);
    }

    #[test]
    fn parallel_preload_and_route_doc_match_sequential() {
        let path = unique_temp_path("parallel_preload");
        {
            let mut doc = Document::new();
            let helv = add_type1_font(&mut doc, "Helvetica");
            let cjk = add_cjk_font(&mut doc, "SimSun");
            for i in 1..=6 {
                let content = format!(
                    "BT /F1 11 Tf 40 760 Td {} Tj ET\nBT /FC 11 Tf 640 760 Td {} Tj ET\n",
                    pdf_escape_literal(&format!(
                        "Page {i} discusses reproducible benchmark measurements across all cores."
                    )),
                    pdf_hex_utf16(&format!("第{i}页展示了多核并行页级追踪的结果一致性。")),
                );
                add_page_with_content(&mut doc, 1200.0, 820.0, &[("F1", helv), ("FC", cjk)], &content);
            }
            doc.save_compact(&path).unwrap();
        }

        let (eff_path, shared_doc) =
            upright_copy_or_load(&path, &unique_temp_path("parallel_upright")).unwrap();
        assert_eq!(eff_path, path);
        assert_eq!(shared_doc.get_pages().len(), 6);

        let wanted: Vec<usize> = (1..=6).collect();
        assert_eq!(
            route_pages_doc(&shared_doc, &wanted),
            route_pages(&path, &wanted).unwrap()
        );

        let mut seq_pages = Pages::from_shared_doc(path.clone(), Arc::clone(&shared_doc), true);
        let mut par_pages = Pages::from_shared_doc(path.clone(), Arc::clone(&shared_doc), true);
        par_pages.preload(&wanted, true);

        assert_eq!(
            page_health(&mut par_pages, Some(&wanted)),
            page_health(&mut seq_pages, Some(&wanted))
        );
        assert_eq!(
            duplicated_lines(&mut par_pages, Some(&wanted), 3),
            duplicated_lines(&mut seq_pages, Some(&wanted), 3)
        );
        assert_eq!(
            layout_flaws(&mut par_pages, Some(&wanted)),
            layout_flaws(&mut seq_pages, Some(&wanted))
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn mono_font_recognizes_tex_and_urw_typewriter_clones() {
        for font in [
            "NimbusMonL-Regu",
            "ABCDEF+NimbusMonL-Bold",
            "CMTT10",
            "XYZABC+CMTT9",
            "SFTT1000",
            "ECTT1000",
            "TeXGyreCursor-Regular",
            "ABCDEF+CourierNewPSMT",
            "JetBrainsMono-Regular",
        ] {
            assert!(is_mono_font(font), "expected monospace font: {font}");
        }
        for font in ["NimbusRomNo9L-Regu", "CMR10", "URWPalladioL-Roma", "HardingText-Regular"] {
            assert!(!is_mono_font(font), "expected non-monospace font: {font}");
        }
    }
}
