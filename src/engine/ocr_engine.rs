//! [INPUT]: depends on `crate::{canvas, draw, font, geom, interp, metrics, pdf, rawdict, render, ttf, vision}` and `crate::engine::{assets, config, errors, own_engine, pdf_ops, protocol, shared, typeset}`
//! [OUTPUT]: exports `VERSION`, `STAGES`, `preload`, `shutdown`, `font_for_lang`, `is_label`, `is_ocr_formula`, `paragraphs`, `read_pictures`, `read_region`, `missed`, `draw_translation`, `OcrChunkDriver`, and `translate_pages`
//! [POS]: scanned-page and embedded-figure OCR translation engine replacing `engine-bridge/pdf2zh_bridge/ocr_engine.py`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use regex::Regex;
use serde_json::{Map, json};

use crate::canvas::PageCanvas;
use crate::device::{DeviceEvent, TextEventKind};
use crate::engine::assets;
use crate::engine::config::Settings;
use crate::engine::errors::{BridgeError, EngineError};
use crate::engine::own_engine::{self, ChunkRunResult, Sessions};
use crate::engine::pdf_ops;
use crate::engine::protocol::Emit;
use crate::engine::shared::{
    self, BoundedPrefetcher, ChunkDriver, ChunkStats, FinishStep, Group, OcrLine, OcrPage,
    OcrParagraph, Palette, Progress, RENDER_DPI, TranslatableItem, inside, layout_boxes,
    median_f32, rect_area, rect_contains_point, rect_intersect, rect_intersects, rect_union,
    render_for_vision,
};
use crate::engine::typeset;
use crate::geom::Rect;
use crate::pdf::{Document, ObjectId, PdfError, edit, redact};
use crate::render::{self, RenderedImage};
use crate::ttf::FontRegistry;
use crate::vision::{ImageView, OcrEngine};
use crate::{draw, font, geom, interp, metrics, rawdict};

// ============================================================================
// Constants & Compiled Patterns
// ============================================================================

/// Bump whenever identical inputs would produce different OCR output (part of chunk cache key).
pub const VERSION: u32 = 20;

/// Progress stage weights matching `ocr_engine._STAGES`.
pub const STAGES: &[(&str, f64)] = &[
    ("OCR Image Pages", 45.0),
    ("Translate Paragraphs", 45.0),
    ("Render Image Pages", 10.0),
];

/// Layout classes whose text stays untranslated (display formulas).
const SKIP_LABELS: &[&str] = &["isolate_formula"];

const LABEL_WORDS: f32 = 3.0;
const PROSE_WORDS: usize = 4;
const PROSE_WIDTH: f32 = 0.6;
const CELL_GAP: f32 = 0.35;
const SENTENCE_WORDS: usize = 3;
const UNSURE: f32 = 0.8;
const VERTICAL: f32 = 1.5;
const COLUMN_GAP: f32 = 0.5;
const PICTURE_SHARE: f32 = 0.02;
const PICTURE_SIDE: f32 = 36.0;
const REGION_PAD: f32 = 24.0;
const PROSE_LABEL_WORDS: usize = 3;

fn function_word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:the|of|is|are|was|were|if|for|then|be|to|and|that|with|should|can|this|not)\b",
        )
        .expect("valid _FUNCTION_WORD regex")
    })
}

fn letter_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[^\W\d_]").expect("valid _LETTER regex"))
}

fn field_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\A[A-Z][A-Za-z ]{1,30}:").expect("valid _FIELD regex"))
}

// ============================================================================
// Process-Wide OCR Singleton & Font Resolution
// ============================================================================

static OCR_ENGINE: OnceLock<Mutex<Option<Arc<OcrEngine>>>> = OnceLock::new();

fn ocr_engine() -> Result<Arc<OcrEngine>, BridgeError> {
    let lock = OCR_ENGINE.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock().map_err(|_| {
        BridgeError::Engine(EngineError::new("RuntimeError", "OCR engine lock poisoned"))
    })?;
    if let Some(engine) = guard.as_ref() {
        return Ok(Arc::clone(engine));
    }
    let [det, cls, rec] = assets::ocr_model_paths();
    if !det.is_file() || !cls.is_file() || !rec.is_file() {
        return Err(BridgeError::Engine(EngineError::new(
            "AssetMissing",
            format!(
                "OCR ONNX models not found: {}, {}, {}",
                det.display(),
                cls.display(),
                rec.display()
            ),
        )));
    }
    let dylib = shared::ort_dylib_path();
    let engine = Arc::new(OcrEngine::load(&det, &cls, &rec, dylib.as_deref())?);
    *guard = Some(Arc::clone(&engine));
    Ok(engine)
}

/// Warms up the process-wide native RapidOCR ONNX sessions in the background right after `hello`.
pub fn preload() -> Result<(), BridgeError> {
    let started = Instant::now();
    let _ = ocr_engine()?;
    eprintln!(
        "INFO native OCR ONNX sessions loaded in {:.2}s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Drops the process-wide cached RapidOCR ONNX sessions cleanly before process exit.
pub fn shutdown() {
    if let Some(lock) = OCR_ENGINE.get()
        && let Ok(mut guard) = lock.lock()
    {
        *guard = None;
    }
}

/// Resolves the Source Han Sans font path for `lang_out` under `~/.cache/brayer/fonts`.
pub fn font_for_lang(lang_out: &str) -> Result<PathBuf, BridgeError> {
    let name = if lang_out == "zh-CN" {
        "SourceHanSansCN-Regular.ttf"
    } else {
        "SourceHanSansHK-Regular.ttf"
    };
    let path = assets::font_path(name);
    if !path.is_file() {
        return Err(BridgeError::Engine(EngineError::new(
            "AssetMissing",
            format!("font for {lang_out} not found: {}", path.display()),
        )));
    }
    Ok(path)
}

// ============================================================================
// Page Geometry, Rasterization & OCR Extraction
// ============================================================================

fn displayed_page_rect(doc: &Document, page_id: ObjectId) -> Rect {
    let (r, rot) = interp::page_box(doc, page_id);
    let w = (r[2] - r[0]).max(0.0);
    let h = (r[3] - r[1]).max(0.0);
    let rot = rot.rem_euclid(360);
    if rot == 90 || rot == 270 {
        [0.0, 0.0, h, w]
    } else {
        [0.0, 0.0, w, h]
    }
}

fn page_rotation_matrix(doc: &Document, page_id: ObjectId) -> [f32; 6] {
    let (r, rot) = interp::page_box(doc, page_id);
    let w = (r[2] - r[0]).max(0.0);
    let h = (r[3] - r[1]).max(0.0);
    match rot.rem_euclid(360) {
        90 => [0.0, 1.0, -1.0, 0.0, h, 0.0],
        180 => [-1.0, 0.0, 0.0, -1.0, w, h],
        270 => [0.0, -1.0, 1.0, 0.0, 0.0, w],
        _ => [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    }
}

/// Extracts words `(rect, text)` from a page's PDF text layer in reading order `(bno, lno, wno)`.
fn page_words(doc: &Document, page_id: ObjectId, apply_rotation: bool) -> Vec<(Rect, String)> {
    metrics::READ_ALL_FACES.store(true, Ordering::Relaxed);
    let trace = interp::Tracer::new(doc).page(page_id);
    let blocks = rawdict::page_with_options(
        &trace.glyphs,
        &trace.rules,
        &trace.metatext,
        trace.size.0 as f32,
        trace.size.1 as f32,
        false,
    );
    let rot_mat = if apply_rotation {
        Some(page_rotation_matrix(doc, page_id))
    } else {
        None
    };

    let mut out = Vec::new();
    for block in &blocks {
        for line in &block.lines {
            let mut cur = String::new();
            let mut x0 = f32::INFINITY;
            let mut y0 = f32::INFINITY;
            let mut x1 = f32::NEG_INFINITY;
            let mut y1 = f32::NEG_INFINITY;
            for span in &line.spans {
                for ch in &span.chars {
                    let c = char::from_u32(ch.c).unwrap_or('\u{fffd}');
                    if c.is_whitespace() {
                        if !cur.is_empty() {
                            let mut rect = [x0, y0, x1, y1];
                            if let Some(m) = rot_mat {
                                rect = geom::transform(rect, &m);
                            }
                            out.push((rect, std::mem::take(&mut cur)));
                            x0 = f32::INFINITY;
                            y0 = f32::INFINITY;
                            x1 = f32::NEG_INFINITY;
                            y1 = f32::NEG_INFINITY;
                        }
                    } else {
                        x0 = x0.min(ch.bbox[0]);
                        y0 = y0.min(ch.bbox[1]);
                        x1 = x1.max(ch.bbox[2]);
                        y1 = y1.max(ch.bbox[3]);
                        cur.push(c);
                    }
                }
            }
            if !cur.is_empty() {
                let mut rect = [x0, y0, x1, y1];
                if let Some(m) = rot_mat {
                    rect = geom::transform(rect, &m);
                }
                out.push((rect, cur));
            }
        }
    }
    out
}

fn read_page(
    doc: &Document,
    page_index: usize,
    page_id: ObjectId,
) -> Result<(RenderedImage, f32, Vec<OcrLine>, Vec<(String, f32, Rect)>), BridgeError> {
    let page_rect = displayed_page_rect(doc, page_id);
    let page_width = page_rect[2] - page_rect[0];
    let (image, scale) = render_for_vision(doc, page_index, page_width)?;
    // Run CPU PP-OCRv6 and GPU/CoreML DocLayout-YOLO concurrently on the same immutable image.
    let img_ref = &image;
    let (lines_res, boxes_res) = std::thread::scope(|scope| {
        let layout_handle = scope.spawn(move || layout_boxes(img_ref, scale));
        let lines = ocr_lines(img_ref, scale, Some((doc, page_id)), [0.0, 0.0]);
        let boxes = layout_handle.join().unwrap_or_else(|_| {
            Err(BridgeError::Engine(EngineError::new(
                "RuntimeError",
                "layout_boxes worker panicked",
            )))
        });
        (lines, boxes)
    });
    let lines = lines_res?;
    let boxes = if lines.is_empty() {
        Vec::new()
    } else {
        boxes_res?
    };
    let (lines, boxes) =
        clean_columns_and_gutters(&image, scale, Some((doc, page_id)), lines, boxes)?;
    Ok((image, scale, lines, boxes))
}

/// Crops `rect_pt` out of `image` with a solid white border (`pad_px`) on all four sides so
/// DBNet detects a single isolated line cleanly without pulling in neighboring rows.
fn crop_padded_rgb(
    image: &RenderedImage,
    rect_pt: Rect,
    scale: f32,
    pad_px: usize,
) -> Option<(RenderedImage, [f32; 2])> {
    let img_w = image.width as usize;
    let img_h = image.height as usize;
    if img_w == 0 || img_h == 0 || !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let x0 = ((rect_pt[0] / scale).floor() as isize).clamp(0, img_w as isize) as usize;
    let y0 = ((rect_pt[1] / scale).floor() as isize).clamp(0, img_h as isize) as usize;
    let x1 = ((rect_pt[2] / scale).ceil() as isize).clamp(0, img_w as isize) as usize;
    let y1 = ((rect_pt[3] / scale).ceil() as isize).clamp(0, img_h as isize) as usize;
    if x1 <= x0 + 2 || y1 <= y0 + 2 {
        return None;
    }
    let cw = x1 - x0;
    let ch = y1 - y0;
    let out_w = cw + 2 * pad_px;
    let out_h = ch + 2 * pad_px;
    let mut rgb = vec![255u8; out_w * out_h * 3];
    for row in 0..ch {
        let src_start = ((y0 + row) * img_w + x0) * 3;
        let dst_start = ((row + pad_px) * out_w + pad_px) * 3;
        rgb[dst_start..dst_start + cw * 3]
            .copy_from_slice(&image.rgb[src_start..src_start + cw * 3]);
    }
    let origin = [
        (x0 as f32 - pad_px as f32) * scale,
        (y0 as f32 - pad_px as f32) * scale,
    ];
    Some((
        RenderedImage {
            width: out_w as u32,
            height: out_h as u32,
            rgb,
            origin_x: 0,
            origin_y: 0,
        },
        origin,
    ))
}

fn parse_line_number(token: &str) -> Option<u32> {
    let t = token.trim();
    if t.is_empty() || t.len() > 3 || !t.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: u32 = t.parse().ok()?;
    (1..=999).contains(&n).then_some(n)
}

/// Detects vertical margin/gutter line-number columns (e.g. USPTO patent gutter numbers
/// `5, 10, 15, ..., 65` or legal/academic review line numbers), returning each column's
/// `[x0, x1]` band in page points. Excludes table boxes so numeric table columns stay untouched.
fn detect_line_number_columns(
    lines: &[OcrLine],
    boxes: &[(String, f32, Rect)],
) -> Vec<[f32; 2]> {
    let table_boxes: Vec<Rect> = boxes
        .iter()
        .filter(|(lbl, _, _)| lbl == "table")
        .map(|(_, _, r)| *r)
        .collect();
    let heights: Vec<f32> = lines
        .iter()
        .map(|l| l.rect[3] - l.rect[1])
        .filter(|&h| h > 1.0)
        .collect();
    if heights.is_empty() {
        return Vec::new();
    }
    let med_h = median_f32(&heights);

    // Collect (x0, x1, y_mid, value) markers from standalone pure-integer lines and from
    // edge-attached multiples of 5 (`5, 10, 15, ...`) stuck to a column line's inner edge.
    let mut markers: Vec<(f32, f32, f32, u32)> = Vec::new();
    for l in lines {
        if table_boxes.iter().any(|&tb| inside(l.rect, tb)) {
            continue;
        }
        let w = l.rect[2] - l.rect[0];
        let h = (l.rect[3] - l.rect[1]).max(1.0);
        let ym = middle(l.rect);
        if w <= 3.0 * h
            && let Some(val) = parse_line_number(&l.text)
        {
            markers.push((l.rect[0], l.rect[2], ym, val));
            continue;
        }
        let mut tokens = l.text.split_whitespace();
        let first = tokens.next();
        let last = tokens.last();
        let char_w = (w / l.text.chars().count().max(1) as f32).clamp(2.5, h);
        if let Some(tok) = last
            && let Some(val) = parse_line_number(tok)
            && val % 5 == 0
            && val <= 100
        {
            let tw = (tok.len() as f32 * char_w).clamp(4.0, 2.2 * h);
            markers.push(((l.rect[2] - tw).max(l.rect[0]), l.rect[2], ym, val));
        }
        if let Some(tok) = first
            && last.is_some()
            && let Some(val) = parse_line_number(tok)
            && val % 5 == 0
            && val <= 100
        {
            let tw = (tok.len() as f32 * char_w).clamp(4.0, 2.2 * h);
            markers.push((l.rect[0], (l.rect[0] + tw).min(l.rect[2]), ym, val));
        }
    }

    if markers.len() < 3 {
        return Vec::new();
    }
    markers.sort_by(|a, b| ((a.0 + a.1) * 0.5).total_cmp(&((b.0 + b.1) * 0.5)));

    let mut clusters: Vec<Vec<(f32, f32, f32, u32)>> = Vec::new();
    let x_tol = (1.6 * med_h).max(14.0);
    for m in markers {
        let cx = (m.0 + m.1) * 0.5;
        let joins = clusters.last().is_some_and(|c| {
            let anchor_cx = (c[0].0 + c[0].1) * 0.5;
            (cx - anchor_cx).abs() <= x_tol
        });
        if joins {
            clusters.last_mut().unwrap().push(m);
        } else {
            clusters.push(vec![m]);
        }
    }

    let mut columns = Vec::new();
    for mut c in clusters {
        c.sort_by(|a, b| a.2.total_cmp(&b.2));
        // Deduplicate near-identical Y hits.
        let mut uniq: Vec<(f32, f32, f32, u32)> = Vec::new();
        for m in c {
            if uniq.last().is_some_and(|u| (m.2 - u.2).abs() < 0.5 * med_h) {
                continue;
            }
            uniq.push(m);
        }
        if uniq.len() < 3 {
            continue;
        }
        let mut inc_pairs = 0usize;
        let mut total_pairs = 0usize;
        for win in uniq.windows(2) {
            total_pairs += 1;
            let dv = win[1].3.saturating_sub(win[0].3);
            if win[1].3 > win[0].3 && dv <= 25 {
                inc_pairs += 1;
            }
        }
        let y_span = uniq.last().unwrap().2 - uniq[0].2;
        if y_span >= 80.0 && inc_pairs >= 2 && inc_pairs * 4 >= total_pairs * 3 {
            let x0 = uniq.iter().map(|m| m.0).fold(f32::INFINITY, f32::min);
            let x1 = uniq.iter().map(|m| m.1).fold(f32::NEG_INFINITY, f32::max);
            columns.push([x0, x1]);
        }
    }
    columns
}

/// Removes standalone and edge-attached gutter line numbers from `lines` and trims layout boxes
/// whose outer edges slightly overlap a detected line-number column band.
fn strip_gutter_line_numbers(
    lines: &mut Vec<OcrLine>,
    boxes: &mut [(String, f32, Rect)],
    gutters: &[[f32; 2]],
) {
    if gutters.is_empty() {
        return;
    }
    let mut cleaned = Vec::with_capacity(lines.len());
    for mut l in std::mem::take(lines) {
        let w = l.rect[2] - l.rect[0];
        let h = (l.rect[3] - l.rect[1]).max(1.0);
        let cx = (l.rect[0] + l.rect[2]) * 0.5;
        let is_standalone_num = w <= 3.0 * h
            && parse_line_number(&l.text).is_some()
            && gutters
                .iter()
                .any(|&[gx0, gx1]| cx >= gx0 - 5.0 && cx <= gx1 + 5.0);
        if is_standalone_num {
            continue;
        }
        for &[gx0, gx1] in gutters {
            // Trailing gutter number stuck onto the right end of a left-column line.
            if l.rect[0] < gx0 - 25.0 && l.rect[2] >= gx0 - 2.0 && l.rect[2] <= gx1 + 4.0 {
                let mut parts: Vec<&str> = l.text.split_whitespace().collect();
                if parts.len() >= 2
                    && parts
                        .last()
                        .and_then(|t| parse_line_number(t))
                        .is_some_and(|v| v % 5 == 0 && v <= 100)
                {
                    parts.pop();
                    l.text = parts.join(" ");
                    l.rect[2] = (gx0 - 1.5).max(l.rect[0] + 1.0);
                }
            }
            // Leading gutter number stuck onto the left start of a right-column line.
            if l.rect[2] > gx1 + 25.0 && l.rect[0] <= gx1 + 2.0 && l.rect[0] >= gx0 - 4.0 {
                let mut parts: Vec<&str> = l.text.split_whitespace().collect();
                if parts.len() >= 2
                    && parts
                        .first()
                        .and_then(|t| parse_line_number(t))
                        .is_some_and(|v| v % 5 == 0 && v <= 100)
                {
                    parts.remove(0);
                    l.text = parts.join(" ");
                    l.rect[0] = (gx1 + 1.5).min(l.rect[2] - 1.0);
                }
            }
        }
        if !l.text.trim().is_empty() {
            cleaned.push(l);
        }
    }
    *lines = cleaned;

    for (label, _, rect) in boxes.iter_mut() {
        if label == "table" || label == "figure" {
            continue;
        }
        for &[gx0, gx1] in gutters {
            if rect[0] < gx1 + 1.0 && rect[0] >= gx0 - 6.0 && rect[2] > gx1 + 30.0 {
                rect[0] = gx1 + 1.0;
            }
            if rect[2] > gx0 - 1.0 && rect[2] <= gx1 + 6.0 && rect[0] < gx0 - 30.0 {
                rect[2] = gx0 - 1.0;
            }
        }
    }
}

/// Returns `Some((left_x1, right_x0))` when `line` horizontally straddles two disjoint layout
/// column boxes or a detected vertical line-number gutter.
fn find_column_split(
    line: &OcrLine,
    boxes: &[(String, f32, Rect)],
    gutters: &[[f32; 2]],
) -> Option<(f32, f32)> {
    let lr = line.rect;
    let lw = lr[2] - lr[0];
    let lh = lr[3] - lr[1];
    if lw <= 0.0 || lh <= 0.0 {
        return None;
    }
    let mut hits: Vec<Rect> = boxes
        .iter()
        .filter(|(lbl, _, _)| !matches!(lbl.as_str(), "abandon" | "table" | "figure"))
        .map(|(_, _, r)| *r)
        .filter(|&br| {
            let v_ov = lr[3].min(br[3]) - lr[1].max(br[1]);
            let h_ov = lr[2].min(br[2]) - lr[0].max(br[0]);
            v_ov >= 0.5 * lh && h_ov >= 0.15 * lw
        })
        .collect();
    hits.sort_by(|a, b| a[0].total_cmp(&b[0]));
    for pair in hits.windows(2) {
        let left = pair[0];
        let right = pair[1];
        if left[2] <= right[0] + 6.0 {
            let mut l_cut = left[2];
            let mut r_cut = right[0];
            for &[gx0, gx1] in gutters {
                if gx0 >= left[0] + 20.0 && gx1 <= right[2] - 20.0 {
                    l_cut = l_cut.min(gx0 - 1.0);
                    r_cut = r_cut.max(gx1 + 1.0);
                }
            }
            if l_cut > lr[0] + 10.0 && r_cut < lr[2] - 10.0 {
                return Some((l_cut, r_cut));
            }
        }
    }
    for &[gx0, gx1] in gutters {
        if lr[0] < gx0 - 25.0 && lr[2] > gx1 + 25.0 {
            return Some((gx0 - 1.0, gx1 + 1.0));
        }
    }
    None
}

/// Cleans gutter line numbers and splits DBNet lines that accidentally bridged across two
/// adjacent columns by re-OCRing the isolated left and right sub-strips from `image`.
fn clean_columns_and_gutters(
    image: &RenderedImage,
    scale: f32,
    page_ctx: Option<(&Document, ObjectId)>,
    mut lines: Vec<OcrLine>,
    mut boxes: Vec<(String, f32, Rect)>,
) -> Result<(Vec<OcrLine>, Vec<(String, f32, Rect)>), BridgeError> {
    if lines.is_empty() || boxes.is_empty() {
        return Ok((lines, boxes));
    }
    let gutters = detect_line_number_columns(&lines, &boxes);
    strip_gutter_line_numbers(&mut lines, &mut boxes, &gutters);

    let mut out = Vec::with_capacity(lines.len());
    for line in lines {
        let Some((l_cut, r_cut)) = find_column_split(&line, &boxes, &gutters) else {
            out.push(line);
            continue;
        };
        let lr = line.rect;
        let left_rect: Rect = [lr[0] - 2.0, lr[1] - 2.0, l_cut + 1.0, lr[3] + 2.0];
        let right_rect: Rect = [r_cut - 1.0, lr[1] - 2.0, lr[2] + 2.0, lr[3] + 2.0];
        let mut pieces: Vec<OcrLine> = Vec::new();
        for sub_rect in [left_rect, right_rect] {
            if let Some((crop, origin)) = crop_padded_rgb(image, sub_rect, scale, 12)
                && let Ok(sub_lines) = ocr_lines(&crop, scale, page_ctx, origin)
            {
                for sl in sub_lines {
                    let cx = (sl.rect[0] + sl.rect[2]) * 0.5;
                    let cy = (sl.rect[1] + sl.rect[3]) * 0.5;
                    if cx >= sub_rect[0] - 2.0
                        && cx <= sub_rect[2] + 2.0
                        && cy >= sub_rect[1] - 2.0
                        && cy <= sub_rect[3] + 2.0
                    {
                        pieces.push(sl);
                    }
                }
            }
        }
        if !pieces.is_empty() {
            strip_gutter_line_numbers(&mut pieces, &mut [], &gutters);
            out.extend(pieces);
        } else {
            // If sub-strip OCR yielded nothing, drop the bridged line rather than letting it
            // stretch one column's bounding box across both columns.
        }
    }

    Ok((out, boxes))
}

fn ocr_lines(
    image: &RenderedImage,
    scale: f32,
    page_ctx: Option<(&Document, ObjectId)>,
    origin: [f32; 2],
) -> Result<Vec<OcrLine>, BridgeError> {
    let view = ImageView::new(&image.rgb, image.width as usize, image.height as usize)?;
    // Pages entering OCR are already normalized upright by `upright_copy`; skip 180-deg `cls`
    // unless explicitly opted in via `PDF2ZH_OCR_CLS=1`.
    let use_cls = std::env::var("PDF2ZH_OCR_CLS").ok().as_deref() == Some("1");
    let results = ocr_engine()?.run_with_options(view, use_cls)?;
    if results.is_empty() {
        return Ok(Vec::new());
    }

    let mut words: Option<Vec<(Rect, String)>> = None;
    let mut lines = Vec::with_capacity(results.len());

    for hit in results {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for [px, py] in hit.box_pts {
            min_x = min_x.min(px);
            min_y = min_y.min(py);
            max_x = max_x.max(px);
            max_y = max_y.max(py);
        }
        // Skip diagonally rotated text boxes (e.g. 45-degree "Internal Use Only" watermarks):
        // their axis-aligned bounding box inflates line height and redrawing horizontally mangles the page.
        if is_diagonal_quad(hit.box_pts) {
            continue;
        }
        let rect: Rect = [
            min_x * scale + origin[0],
            min_y * scale + origin[1],
            max_x * scale + origin[0],
            max_y * scale + origin[1],
        ];
        if rect.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let mut text = hit.text.trim().to_string();
        let w = rect[2] - rect[0];
        let h = rect[3] - rect[1];
        // Vertical margin text stays untouched (also prevents swallowing adjacent rows in `_rows`).
        if text.chars().count() > 1 && h > VERTICAL * w {
            continue;
        }

        let mut sure = true;
        if hit.score < UNSURE {
            let layer = if let Some((doc, page_id)) = page_ctx {
                let w_list = words.get_or_insert_with(|| page_words(doc, page_id, true));
                text_layer(rect, w_list)
            } else {
                String::new()
            };
            sure = !layer.is_empty();
            text = if !layer.is_empty() {
                layer
            } else if text.chars().count() < 3 {
                String::new()
            } else {
                text
            };
        }

        if !text.is_empty() {
            lines.push(OcrLine { rect, text, sure });
        }
    }

    Ok(lines)
}

fn text_layer(rect: Rect, words: &[(Rect, String)]) -> String {
    let band = (rect[3] - rect[1]) / 4.0;
    let mut out = Vec::new();
    for (word, text) in words {
        let cx = (word[0] + word[2]) * 0.5;
        let cy = (word[1] + word[3]) * 0.5;
        if rect[0] <= cx && cx <= rect[2] && rect[1] + band <= cy && cy <= rect[3] - band {
            out.push(text.as_str());
        }
    }
    out.join(" ")
}

// ============================================================================
// Row Merging, Label Filtering & Paragraph Grouping
// ============================================================================

fn merge_rows(lines: &[OcrLine]) -> Vec<OcrLine> {
    let mut sorted = lines.to_vec();
    sorted.sort_by(|a, b| a.rect[1].total_cmp(&b.rect[1]));

    let mut rows: Vec<Vec<OcrLine>> = Vec::new();
    for line in sorted {
        let mid = (line.rect[1] + line.rect[3]) * 0.5;
        let same_row = rows
            .last()
            .is_some_and(|row| row[0].rect[1] <= mid && mid <= row[0].rect[3]);
        if same_row {
            rows.last_mut().expect("non-empty rows").push(line);
        } else {
            rows.push(vec![line]);
        }
    }

    let mut merged = Vec::new();
    for mut row in rows {
        row.sort_by(|a, b| a.rect[0].total_cmp(&b.rect[0]));
        let heights: Vec<f32> = row.iter().map(|l| l.rect[3] - l.rect[1]).collect();
        let height = median_f32(&heights);

        let mut parts: Vec<Vec<OcrLine>> = vec![vec![row[0].clone()]];
        for pair in row.windows(2) {
            let previous = &pair[0];
            let current = &pair[1];
            if current.rect[0] - previous.rect[2] > COLUMN_GAP * height
                && !previous.text.ends_with(':')
            {
                parts.push(vec![current.clone()]);
            } else {
                parts.last_mut().expect("non-empty parts").push(current.clone());
            }
        }

        for part in parts {
            let mut rect = part[0].rect;
            for l in &part[1..] {
                rect = rect_union(rect, l.rect);
            }
            let text = part
                .iter()
                .map(|l| l.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let sure = part.iter().all(|l| l.sure);
            merged.push(OcrLine { rect, text, sure });
        }
    }

    merged
}

/// Lowercase mathematical operator/function identifiers that do not count as standalone English
/// prose words when they appear without natural-language context on scanned pages.
const MATH_FUNCTIONS: &[&str] = &[
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "log", "exp", "lim", "max", "min", "sup", "inf", "det", "dim", "ker", "arg", "deg", "gcd",
    "lcm", "mod", "sgn", "sinc", "rect", "tri", "erf", "var", "cov", "std", "diag", "rank", "span",
    "grad", "div", "curl",
];

#[inline]
fn is_greek(ch: char) -> bool {
    matches!(ch as u32, 0x0370..=0x03FF | 0x1F00..=0x1FFF)
}

#[inline]
fn is_math_indicator(ch: char) -> bool {
    is_greek(ch)
        || matches!(
            ch,
            '=' | '<'
                | '>'
                | '|'
                | '^'
                | '_'
                | '≤'
                | '≥'
                | '≠'
                | '≈'
                | '→'
                | '←'
                | '↔'
                | '⇒'
                | '⇐'
                | '⇔'
                | '±'
                | '×'
                | '÷'
                | '∑'
                | '∏'
                | '∫'
                | '√'
                | '∞'
                | '∂'
                | '∇'
                | '∈'
                | '∉'
                | '⊂'
                | '⊃'
                | '∪'
                | '∩'
                | '∀'
                | '∃'
                | '−'
                | '·'
        )
}

fn has_call_notation(text: &str) -> bool {
    let mut prev: Option<char> = None;
    for ch in text.chars() {
        if ch == '(' && prev.is_some_and(|p| p.is_ascii_alphanumeric()) {
            return true;
        }
        prev = Some(ch);
    }
    false
}

/// Returns whether `text` contains at least one standalone alphabetic word of length >= 2 outside
/// CJK and Greek (keeps short table cells like `No`, `On`, `ID` and non-ASCII Latin/Cyrillic).
fn has_two_letter_word(text: &str) -> bool {
    let mut run = 0usize;
    let mut touched_digit = false;
    for ch in text.chars() {
        if ch.is_alphabetic() && !pdf_ops::is_cjk(ch) && !is_greek(ch) {
            run += 1;
        } else if ch.is_ascii_digit() {
            touched_digit = true;
            run = 0;
        } else {
            if run >= 2 && !touched_digit {
                return true;
            }
            run = 0;
            touched_digit = false;
        }
    }
    run >= 2 && !touched_digit
}

/// Returns `true` when an OCR line is a standalone math formula, variable fragment, or CJK-only
/// watermark that should stay untouched as original raster pixels rather than be overwritten.
pub fn is_ocr_formula(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    let prose_words = pdf_ops::find_prose_words(trimmed);
    let real_prose_count = prose_words
        .iter()
        .filter(|w| !MATH_FUNCTIONS.contains(w))
        .count();
    // Skip lines that are already Chinese (e.g. calligraphy university logos) unless they carry
    // substantial English prose alongside CJK.
    if pdf_ops::count_cjk(trimmed) >= 2 && real_prose_count < 2 {
        return true;
    }
    if real_prose_count > 0 {
        return false;
    }
    let has_math_func = prose_words.iter().any(|w| MATH_FUNCTIONS.contains(w));
    has_math_func
        || trimmed.chars().any(is_math_indicator)
        || has_call_notation(trimmed)
        || !has_two_letter_word(trimmed)
}

/// Returns `true` when an OCR 4-point quad is tilted diagonally (roughly 15°–75° from
/// horizontal), such as rotated page watermarks ("Internal Use Only") or diagonal diagram labels.
fn is_diagonal_quad(pts: [[f32; 2]; 4]) -> bool {
    let e0_dx = (pts[1][0] - pts[0][0]).abs();
    let e0_dy = (pts[1][1] - pts[0][1]).abs();
    let e1_dx = (pts[2][0] - pts[1][0]).abs();
    let e1_dy = (pts[2][1] - pts[1][1]).abs();
    let len0_sq = e0_dx * e0_dx + e0_dy * e0_dy;
    let len1_sq = e1_dx * e1_dx + e1_dy * e1_dy;
    let (dx, dy) = if len0_sq >= len1_sq {
        (e0_dx, e0_dy)
    } else {
        (e1_dx, e1_dy)
    };
    if dx + dy < 8.0 {
        return false;
    }
    // tan(15°) ≈ 0.268: tilted if neither near-horizontal nor near-vertical.
    dy > 0.27 * dx && dx > 0.27 * dy
}

/// Returns whether an OCR line inside a figure should be translated.
pub fn is_label(row: &OcrLine) -> bool {
    let trimmed = row.text.trim_start();
    let is_shell_comment = trimmed.starts_with('#') || trimmed.starts_with("$ ");
    row.sure
        && pdf_ops::has_prose_word(&row.text)
        && !is_ocr_formula(&row.text)
        && ((!pdf_ops::is_code_line(&row.text) && !is_shell_comment)
            || function_word_re().find_iter(&row.text).count() >= SENTENCE_WORDS)
}

/// Returns `true` when an OCR line is visibly corrupted (watermark gibberish, low-confidence
/// non-prose fragment, or empty math parens `()` where an inline fraction like `(1/2)^n` was dropped).
fn is_garbled_ocr(row: &OcrLine) -> bool {
    let trimmed = row.text.trim();
    if trimmed.is_empty() {
        return true;
    }
    // RapidOCR drops tiny stacked fractions inside parentheses, leaving empty `()` in math text.
    if trimmed.contains("()")
        && !trimmed.contains("() {")
        && !trimmed.contains("();")
        && !trimmed.contains("() =>")
    {
        return true;
    }
    // Watermark-corrupted ASCII lines often emit inverted punctuation `¿`/`¡`.
    if trimmed.contains('¿') || trimmed.contains('¡') {
        return true;
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    let real_words = tokens
        .iter()
        .filter(|t| {
            let letters: Vec<char> = t.chars().filter(|c| c.is_ascii_alphabetic()).collect();
            letters.len() >= 4
                && letters
                    .iter()
                    .any(|c| matches!(c.to_ascii_lowercase(), 'a' | 'e' | 'i' | 'o' | 'u' | 'y'))
        })
        .count();
    // Low-confidence lines without >= 3 valid English words (e.g. watermark-corrupted
    // `oash aa aoe d ao aoss ans`) stay as original scan pixels; legible watermarked prose
    // sentences with >= 3 real words still translate normally.
    if !row.sure && real_words < 3 {
        return true;
    }
    // Watermark-shredded text collapses into streams of 1-letter tokens with <2 real words.
    if tokens.len() >= 6 {
        let single_alpha = tokens
            .iter()
            .filter(|t| {
                let mut cs = t.chars();
                matches!((cs.next(), cs.next()), (Some(c), None) if c.is_ascii_alphabetic())
            })
            .count();
        if single_alpha * 2 >= tokens.len() && real_words < 2 {
            return true;
        }
    }
    false
}

/// Returns `true` when `row` has a skipped inline formula/fraction/superscript fragment vertically
/// adjacent to or overlapping it strictly inside its horizontal span — erasing and redrawing `row`
/// would drop the numerator/denominator and corrupt the mathematical meaning.
fn has_adjacent_inline_fragment(row: &OcrLine, skipped_frags: &[(Rect, bool)]) -> bool {
    let row_h = (row.rect[3] - row.rect[1]).max(1.0);
    let row_w = (row.rect[2] - row.rect[0]).max(1.0);
    for &(frect, from_display) in skipped_frags {
        let f_w = frect[2] - frect[0];
        if f_w <= 0.0 || f_w >= 0.7 * row_w {
            continue;
        }
        let fcx = (frect[0] + frect[2]) * 0.5;
        if fcx < row.rect[0] || fcx > row.rect[2] {
            continue;
        }
        // Inline stacked numerators/denominators/superscripts are vertically offset from the
        // prose row's midline (whereas left-margin question labels like `Q1`/`Q3` merged onto
        // the start of a row share the row's midline).
        if (middle(frect) - middle(row.rect)).abs() < 0.22 * row_h {
            continue;
        }
        let v_gap = (row.rect[1] - frect[3]).max(frect[1] - row.rect[3]);
        if from_display {
            // Standalone display equations below a prompt stay independent; only actual vertical
            // overlap indicates an inline stacked fraction sharing the same row.
            if v_gap < 0.0 {
                return true;
            }
        } else if v_gap <= 0.55 * row_h {
            return true;
        }
    }
    false
}

fn split_paragraphs(lines: &[OcrLine], label: &str) -> Vec<OcrParagraph> {
    split_paragraphs_guarded(lines, label, &[], &mut Vec::new())
}

fn split_paragraphs_guarded(
    lines: &[OcrLine],
    label: &str,
    skipped_frags: &[(Rect, bool)],
    preserved_obstacles: &mut Vec<Rect>,
) -> Vec<OcrParagraph> {
    let mut tails: HashSet<usize> = HashSet::new();
    let rows: Vec<OcrLine> = if label == "figure" {
        let mut sorted = lines.to_vec();
        sorted.sort_by(|a, b| {
            a.rect[1]
                .total_cmp(&b.rect[1])
                .then_with(|| a.rect[0].total_cmp(&b.rect[0]))
        });
        let mut kept = Vec::new();
        for row in sorted {
            if is_label(&row) {
                kept.push(row);
            } else if row.sure && pdf_ops::has_prose_word(&row.text) {
                tails.insert(kept.len());
                kept.push(row);
            }
        }
        kept
    } else {
        let mut kept = Vec::new();
        for row in merge_rows(lines) {
            if !letter_re().is_match(&row.text) || is_ocr_formula(&row.text) {
                continue;
            }
            if is_garbled_ocr(&row) || has_adjacent_inline_fragment(&row, skipped_frags) {
                preserved_obstacles.push(row.rect);
                continue;
            }
            kept.push(row);
        }
        kept
    };

    if rows.is_empty() {
        return Vec::new();
    }

    let heights: Vec<f32> = rows.iter().map(|r| r.rect[3] - r.rect[1]).collect();
    let height = median_f32(&heights);
    let word_counts: Vec<f32> = rows
        .iter()
        .map(|r| r.text.split_whitespace().count() as f32)
        .collect();
    let labels =
        label == "figure" || (label == "table" && median_f32(&word_counts) <= LABEL_WORDS);

    let mut paragraphs: Vec<OcrParagraph> = Vec::new();
    let mut last_row_indices: Vec<usize> = Vec::new();

    for (row_idx, row) in rows.iter().enumerate() {
        let mut best_idx: Option<usize> = None;
        let mut best_y1 = f32::NEG_INFINITY;
        for (p_idx, para) in paragraphs.iter().enumerate() {
            let last_rect = para.lines.last().expect("non-empty paragraph").rect;
            if overlap(last_rect, row.rect) > 0.0
                && middle(last_rect) + height * 0.5 <= middle(row.rect)
                && last_rect[3] > best_y1
            {
                best_y1 = last_rect[3];
                best_idx = Some(p_idx);
            }
        }

        let Some(p_idx) = best_idx else {
            if !tails.contains(&row_idx) {
                paragraphs.push(OcrParagraph {
                    lines: vec![row.clone()],
                    label: label.to_string(),
                    translation: None,
                    note: String::new(),
                });
                last_row_indices.push(row_idx);
            }
            continue;
        };

        let previous = paragraphs[p_idx].lines.last().expect("non-empty paragraph");
        let prev_row_idx = last_row_indices[p_idx];
        let widest = rows
            .iter()
            .filter(|other| overlap(other.rect, previous.rect) > 0.0)
            .map(|other| other.rect[2] - other.rect[0])
            .fold(0.0f32, f32::max);
        let prev_width = previous.rect[2] - previous.rect[0];
        let row_width = row.rect[2] - row.rect[0];

        let short_end = prev_width < 0.8 * widest
            && row.text.chars().next().is_some_and(char::is_uppercase)
            && !previous
                .text
                .trim_end()
                .ends_with(|c| matches!(c, ',' | ';' | '-'));
        let gap = row.rect[1] - previous.rect[3];
        let prose = !labels
            || (previous.text.split_whitespace().count() >= PROSE_WORDS
                && prev_width >= PROSE_WIDTH * row_width
                && (row.rect[0] - previous.rect[0]).abs() <= height);

        let would_collide = {
            let candidate_rect = rect_union(paragraphs[p_idx].rect(), row.rect);
            paragraphs
                .iter()
                .enumerate()
                .any(|(other_idx, other)| {
                    other_idx != p_idx && rect_intersects(candidate_rect, other.rect())
                })
        };

        if !would_collide
            && label == "figure"
            && paragraphs[p_idx].lines.len() == 1
            && !tails.contains(&row_idx)
            && !own_engine::bullet_re().is_match(&row.text)
            && is_cell(prev_row_idx, row_idx, &rows, height)
        {
            paragraphs[p_idx].lines.push(row.clone());
            last_row_indices[p_idx] = row_idx;
        } else if would_collide
            || !prose
            || gap > 0.6 * height
            || own_engine::bullet_re().is_match(&row.text)
            || field_re().is_match(&row.text)
            || short_end
        {
            if !tails.contains(&row_idx) {
                paragraphs.push(OcrParagraph {
                    lines: vec![row.clone()],
                    label: label.to_string(),
                    translation: None,
                    note: String::new(),
                });
                last_row_indices.push(row_idx);
            }
        } else {
            paragraphs[p_idx].lines.push(row.clone());
            last_row_indices[p_idx] = row_idx;
        }
    }

    paragraphs
}

fn is_cell(upper_idx: usize, lower_idx: usize, rows: &[OcrLine], height: f32) -> bool {
    let upper = &rows[upper_idx];
    let lower = &rows[lower_idx];
    is_under(upper.rect, lower.rect, height)
        && (lower.rect[1] - upper.rect[3]) <= CELL_GAP * height
        && !rows
            .iter()
            .enumerate()
            .any(|(i, other)| i != upper_idx && is_under(other.rect, upper.rect, height))
        && !rows
            .iter()
            .enumerate()
            .any(|(i, other)| i != lower_idx && is_under(lower.rect, other.rect, height))
}

fn is_under(a: Rect, b: Rect, height: f32) -> bool {
    let dy = b[1] - a[3];
    if dy < -height * 0.5 || dy > 0.6 * height {
        return false;
    }
    let align = (a[0] - b[0])
        .abs()
        .min((a[2] - b[2]).abs())
        .min(((a[0] + a[2] - b[0] - b[2]) * 0.5).abs());
    align <= height * 0.5
}

#[inline]
fn overlap(a: Rect, b: Rect) -> f32 {
    a[2].min(b[2]) - a[0].max(b[0])
}

#[inline]
fn middle(r: Rect) -> f32 {
    (r[1] + r[3]) * 0.5
}

/// Groups OCR lines into paragraphs by their owning DocLayout-YOLO box, skipping display formulas
/// and rows with adjacent inline stacked-fraction fragments.
pub fn paragraphs(lines: &[OcrLine], boxes: &[(String, f32, Rect)]) -> Vec<OcrParagraph> {
    paragraphs_with_obstacles(lines, boxes).0
}

fn paragraphs_with_obstacles(
    lines: &[OcrLine],
    boxes: &[(String, f32, Rect)],
) -> (Vec<OcrParagraph>, Vec<Rect>) {
    let mut grouped: HashMap<usize, Vec<OcrLine>> = HashMap::new();
    let mut group_order: Vec<usize> = Vec::new();
    let mut loose: Vec<OcrLine> = Vec::new();
    let mut skipped_frags: Vec<(Rect, bool)> = Vec::new();
    let mut extra_obstacles: Vec<Rect> = Vec::new();
    let formula_boxes: Vec<Rect> = boxes
        .iter()
        .filter(|(label, _, _)| SKIP_LABELS.contains(&label.as_str()))
        .map(|(_, _, rect)| *rect)
        .collect();

    for line in lines {
        // Formula precedence: any OCR line >= 50% covered by a display formula box stays
        // untouched even if an overlapping higher-confidence plain-text box also contains it.
        if formula_boxes.iter().any(|&fbox| inside(line.rect, fbox)) {
            skipped_frags.push((line.rect, true));
            continue;
        }
        if !letter_re().is_match(&line.text) || is_ocr_formula(&line.text) {
            skipped_frags.push((line.rect, false));
        }
        // Guard against any unsplit line that still straddles two horizontally disjoint column
        // boxes: never let it inflate a single column's bounding box across the gutter.
        if find_column_split(line, boxes, &[]).is_some() {
            extra_obstacles.push(line.rect);
            continue;
        }
        let mut best: Option<(usize, f32)> = None;
        for (index, (_label, conf, rect)) in boxes.iter().enumerate() {
            if inside(line.rect, *rect) && best.is_none_or(|(_, best_conf)| *conf > best_conf) {
                best = Some((index, *conf));
            }
        }
        match best {
            None => loose.push(line.clone()),
            Some((idx, _)) => {
                if !grouped.contains_key(&idx) {
                    group_order.push(idx);
                }
                grouped.entry(idx).or_default().push(line.clone());
            }
        }
    }

    // Re-attach same-row `loose` continuations (or mark the row as an unsplit inline stacked
    // fraction when the right half rises >1.3x taller with a math indicator such as `π/2`).
    let mut remaining_loose: Vec<OcrLine> = Vec::new();
    for l in loose {
        let l_h = (l.rect[3] - l.rect[1]).max(1.0);
        let mut matched_box: Option<(usize, bool)> = None;
        'search: for &idx in &group_order {
            if SKIP_LABELS.contains(&boxes[idx].0.as_str()) {
                continue;
            }
            if let Some(members) = grouped.get(&idx) {
                for m in members {
                    let m_h = (m.rect[3] - m.rect[1]).max(1.0);
                    let x_gap = l.rect[0] - m.rect[2];
                    let same_bottom = (l.rect[3] - m.rect[3]).abs() <= 0.35 * m_h;
                    if x_gap >= -4.0 && x_gap <= 1.5 * m_h && same_bottom {
                        let tall_inline_frac = l_h > 1.3 * m_h
                            && l.rect[1] < m.rect[1] - 0.25 * m_h
                            && l.text.chars().any(is_math_indicator);
                        matched_box = Some((idx, tall_inline_frac));
                        break 'search;
                    }
                }
            }
        }
        match matched_box {
            Some((idx, true)) => {
                // Tall math-bearing right continuation (e.g. `π/2 and π`): preserve the whole row
                // as original scan pixels so `/2` is not silently lost.
                skipped_frags.push((l.rect, false));
                extra_obstacles.push(l.rect);
                if let Some(members) = grouped.get_mut(&idx) {
                    members.retain(|m| {
                        let m_h = (m.rect[3] - m.rect[1]).max(1.0);
                        let same_row = (l.rect[3] - m.rect[3]).abs() <= 0.35 * m_h
                            && l.rect[0] - m.rect[2] <= 1.5 * m_h;
                        if same_row {
                            extra_obstacles.push(m.rect);
                            false
                        } else {
                            true
                        }
                    });
                }
            }
            Some((idx, false)) => {
                grouped.entry(idx).or_default().push(l);
            }
            None => remaining_loose.push(l),
        }
    }

    let mut found = Vec::new();
    for idx in group_order {
        let label = boxes[idx].0.as_str();
        if !SKIP_LABELS.contains(&label)
            && let Some(members) = grouped.get(&idx)
        {
            if label == "abandon" {
                // Keep genuine English headers/footers (e.g. "Page 4 of 12") while skipping
                // calligraphy logos, watermarks, and non-prose running stamps in `abandon` boxes.
                let prose_only: Vec<OcrLine> = members
                    .iter()
                    .filter(|l| {
                        l.sure
                            && pdf_ops::has_prose_word(&l.text)
                            && !is_ocr_formula(&l.text)
                            && !is_garbled_ocr(l)
                    })
                    .cloned()
                    .collect();
                found.extend(split_paragraphs_guarded(
                    &prose_only,
                    label,
                    &skipped_frags,
                    &mut extra_obstacles,
                ));
            } else {
                found.extend(split_paragraphs_guarded(
                    members,
                    label,
                    &skipped_frags,
                    &mut extra_obstacles,
                ));
            }
        }
    }
    for line in remaining_loose {
        if line.sure
            && letter_re().is_match(&line.text)
            && !is_ocr_formula(&line.text)
            && !is_garbled_ocr(&line)
            && !has_adjacent_inline_fragment(&line, &skipped_frags)
        {
            found.push(OcrParagraph {
                lines: vec![line],
                label: "loose".to_string(),
                translation: None,
                note: String::new(),
            });
        } else if letter_re().is_match(&line.text) {
            extra_obstacles.push(line.rect);
        }
    }
    found.sort_by(|a, b| {
        let ra = a.rect();
        let rb = b.rect();
        ra[1]
            .total_cmp(&rb[1])
            .then_with(|| ra[0].total_cmp(&rb[0]))
    });
    (found, extra_obstacles)
}

// ============================================================================
// Embedded Pictures & Boxed Revision Regions (`read_pictures`, `read_region`)
// ============================================================================

fn pictures(doc: &Document, page_id: ObjectId) -> Vec<Rect> {
    let page_rect = displayed_page_rect(doc, page_id);
    let area = rect_area(page_rect);
    if area <= 0.0 {
        return Vec::new();
    }
    metrics::READ_ALL_FACES.store(true, Ordering::Relaxed);
    let trace = interp::Tracer::new(doc).with_bake_rotation(true).page(page_id);
    let trace_rect: Rect = [0.0, 0.0, trace.size.0 as f32, trace.size.1 as f32];

    let mut rects: Vec<Rect> = Vec::new();
    for info in draw::images(&trace.events, trace_rect) {
        let mut rect = rect_intersect(info.bbox, page_rect);
        let r_area = rect_area(rect);
        let w = rect[2] - rect[0];
        let h = rect[3] - rect[1];
        if r_area <= 0.0 || r_area < PICTURE_SHARE * area || w.min(h) < PICTURE_SIDE {
            continue;
        }
        loop {
            let mut merged_any = false;
            let mut i = 0usize;
            while i < rects.len() {
                if rect_intersects(rects[i], rect) {
                    let other = rects.remove(i);
                    rect = rect_union(rect, other);
                    merged_any = true;
                } else {
                    i += 1;
                }
            }
            if !merged_any {
                break;
            }
        }
        rects.push(rect);
    }
    rects
}

fn raster_clip(
    doc: &Document,
    page_index: usize,
    clip: Rect,
) -> Result<(RenderedImage, f32, [f32; 2]), BridgeError> {
    let image = render::render_page_rgb(doc, page_index, RENDER_DPI, Some(clip))?;
    let scale = 72.0 / RENDER_DPI;
    let origin = [image.origin_x as f32 * scale, image.origin_y as f32 * scale];
    Ok((image, scale, origin))
}

#[inline]
fn shift_rect(r: Rect, dx: f32, dy: f32) -> Rect {
    [r[0] + dx, r[1] + dy, r[2] + dx, r[3] + dy]
}

fn is_crowded(lines: &[OcrLine]) -> bool {
    let mut pairs = 0usize;
    for (idx, a) in lines.iter().enumerate() {
        let area_a = rect_area(a.rect);
        for b in &lines[idx + 1..] {
            let inter = rect_intersect(a.rect, b.rect);
            let inter_area = rect_area(inter);
            if inter_area > 0.0 {
                let min_area = area_a.min(rect_area(b.rect));
                if inter_area > 0.3 * min_area {
                    pairs += 1;
                }
            }
        }
    }
    pairs >= 3 && (pairs as f32) >= 0.2 * (lines.len() as f32)
}

fn on_text(line: &OcrLine, words: &[Rect]) -> bool {
    let r = line.rect;
    let inner: Rect = [r[0] + 1.0, r[1] + 1.0, r[2] - 1.0, r[3] - 1.0];
    if inner[2] <= inner[0] || inner[3] <= inner[1] {
        return false;
    }
    words.iter().any(|&w| rect_intersects(inner, w))
}

/// Returns `true` when an embedded figure looks like a dark-theme terminal or code-editor
/// screenshot (dark background plus shell/config/code lines), which should never be OCR-overwritten.
fn is_terminal_screenshot(image: &RenderedImage, lines: &[OcrLine]) -> bool {
    if lines.is_empty() || image.width == 0 || image.height == 0 {
        return false;
    }
    let w = image.width as usize;
    let h = image.height as usize;
    let step_x = (w / 24).max(1);
    let step_y = (h / 24).max(1);
    let mut lum_samples = Vec::with_capacity(25 * 25);
    let mut y = 0usize;
    while y < h {
        let row_start = y * w * 3;
        let mut x = 0usize;
        while x < w {
            let idx = row_start + x * 3;
            let lum = (0.299 * f32::from(image.rgb[idx])
                + 0.587 * f32::from(image.rgb[idx + 1])
                + 0.114 * f32::from(image.rgb[idx + 2]))
                / 255.0;
            lum_samples.push(lum);
            x += step_x;
        }
        y += step_y;
    }
    if median_f32(&lum_samples) >= 0.25 {
        return false;
    }
    let code_lines = lines
        .iter()
        .filter(|l| {
            let t = l.text.trim();
            t.starts_with('#')
                || t.starts_with('$')
                || t.starts_with(":wq")
                || t.starts_with("sudo ")
                || t.starts_with("wget ")
                || t.starts_with("curl ")
                || t.starts_with("vim ")
                || t.contains("://")
                || pdf_ops::is_code_line(t)
        })
        .count();
    code_lines >= 1 && (code_lines as f32) >= 0.25 * (lines.len() as f32)
}

/// Cheap strided edge-density pre-filter: returns `true` for solid-color boxes or smooth
/// low-contrast gradients with virtually no sharp text-like luminance edges, avoiding DBNet OCR.
fn is_flat_image(image: &RenderedImage) -> bool {
    let w = image.width as usize;
    let h = image.height as usize;
    if w < 16 || h < 16 || image.rgb.len() < w * h * 3 {
        return false;
    }
    let stride = w * 3;
    let step = 4usize;
    let mut samples = 0usize;
    let mut edges = 0usize;
    let mut y = 0;
    while y + step < h {
        let row = &image.rgb[y * stride..(y + 1) * stride];
        let next_row = &image.rgb[(y + step) * stride..(y + step + 1) * stride];
        let mut x = 0;
        while x + step < w {
            let i = x * 3;
            let lum = (row[i] as i32 * 77 + row[i + 1] as i32 * 150 + row[i + 2] as i32 * 29) >> 8;
            let ir = (x + step) * 3;
            let lum_r =
                (row[ir] as i32 * 77 + row[ir + 1] as i32 * 150 + row[ir + 2] as i32 * 29) >> 8;
            let lum_d = (next_row[i] as i32 * 77
                + next_row[i + 1] as i32 * 150
                + next_row[i + 2] as i32 * 29)
                >> 8;
            samples += 1;
            if (lum - lum_r).abs() >= 28 || (lum - lum_d).abs() >= 28 {
                edges += 1;
                if edges * 1000 >= samples.max(64) * 2 {
                    // Early exit once >= 0.2% sharp edges confirmed (has real detail/text).
                    return false;
                }
            }
            x += step;
        }
        y += step;
    }
    samples >= 64 && edges * 1000 < samples * 2
}

/// OCRs raster figures on a native text page, isolating per-figure failures and skipping word clouds
/// and dark terminal/code screenshots.
pub fn read_pictures(
    doc: &Document,
    page_index: usize,
    page_id: ObjectId,
    number: usize,
) -> Result<OcrPage, BridgeError> {
    if std::env::var("PDF2ZH_NO_IMAGE_OCR").ok().as_deref() == Some("1") {
        return Ok(OcrPage {
            number,
            lines: Vec::new(),
            paragraphs: Vec::new(),
            palettes: Vec::new(),
            obstacles: Vec::new(),
        });
    }
    let clips = pictures(doc, page_id);
    let words: Vec<Rect> = if clips.is_empty() {
        Vec::new()
    } else {
        page_words(doc, page_id, true)
            .into_iter()
            .map(|(r, _)| r)
            .collect()
    };

    let rasterized: Vec<_> = if clips.len() > 1 {
        pdf_ops::par_map_bounded(&clips, 4, |&clip| {
            (clip, raster_clip(doc, page_index, clip))
        })
    } else {
        clips
            .into_iter()
            .map(|clip| (clip, raster_clip(doc, page_index, clip)))
            .collect()
    };

    let mut found: Vec<(OcrParagraph, Palette)> = Vec::new();
    for (clip, raster_res) in rasterized {
        let (image, scale, origin) = match raster_res {
            Ok(v) => v,
            Err(err) => {
                eprintln!(
                    "WARNING OCR raster failed on figure {:?} of page {number}: {err}; skipping figure",
                    clip
                );
                continue;
            }
        };
        if is_flat_image(&image) {
            continue;
        }
        let ocr_hits = match ocr_lines(&image, scale, None, origin) {
            Ok(hits) => hits,
            Err(err) => {
                eprintln!(
                    "WARNING OCR failed on figure {:?} of page {number}: {err}; skipping figure",
                    clip
                );
                continue;
            }
        };
        let read: Vec<OcrLine> = ocr_hits
            .into_iter()
            .filter(|line| !on_text(line, &words))
            .collect();
        if is_crowded(&read) || is_terminal_screenshot(&image, &read) {
            continue;
        }
        for p in split_paragraphs(&read, "figure") {
            let local_rect = shift_rect(p.rect(), -origin[0], -origin[1]);
            let pal = palette(&image, local_rect, scale, true);
            found.push((p, pal));
        }
    }

    found.sort_by(|(a, _), (b, _)| {
        let ra = a.rect();
        let rb = b.rect();
        ra[1]
            .total_cmp(&rb[1])
            .then_with(|| ra[0].total_cmp(&rb[0]))
    });

    let (paragraphs, palettes): (Vec<_>, Vec<_>) = found.into_iter().unzip();
    Ok(OcrPage {
        number,
        lines: Vec::new(),
        paragraphs,
        palettes,
        obstacles: Vec::new(),
    })
}

/// OCRs a user-boxed preview region (`Revision.regions`) with `REGION_PAD` padding around `rect`.
pub fn read_region(
    doc: &Document,
    page_index: usize,
    page_id: ObjectId,
    rect: Rect,
    note: &str,
) -> Result<(Vec<OcrParagraph>, Vec<Palette>), BridgeError> {
    let page_rect = displayed_page_rect(doc, page_id);
    let region = rect_intersect(rect, page_rect);
    if rect_area(region) <= 0.0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let clip = rect_intersect(
        [
            region[0] - REGION_PAD,
            region[1] - REGION_PAD,
            region[2] + REGION_PAD,
            region[3] + REGION_PAD,
        ],
        page_rect,
    );
    let (image, scale, origin) = match raster_clip(doc, page_index, clip) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("WARNING OCR failed on boxed region {:?}: {err}; skipping region", region);
            return Ok((Vec::new(), Vec::new()));
        }
    };
    let ocr_hits = match ocr_lines(&image, scale, None, origin) {
        Ok(hits) => hits,
        Err(err) => {
            eprintln!("WARNING OCR failed on boxed region {:?}: {err}; skipping region", region);
            return Ok((Vec::new(), Vec::new()));
        }
    };

    let sure: Vec<OcrLine> = ocr_hits
        .into_iter()
        .filter(|line| {
            if !line.sure {
                return false;
            }
            let cx = (line.rect[0] + line.rect[2]) * 0.5;
            let cy = (line.rect[1] + line.rect[3]) * 0.5;
            rect_contains_point(region, cx, cy)
        })
        .collect();

    let found = split_paragraphs(&sure, "plain text");
    let mut paragraphs = Vec::new();
    let mut palettes = Vec::new();
    for mut p in found {
        if !pdf_ops::has_prose_word(&p.text()) {
            continue;
        }
        p.label = "figure".to_string();
        p.note = note.to_string();
        let local_rect = shift_rect(p.rect(), -origin[0], -origin[1]);
        palettes.push(palette(&image, local_rect, scale, true));
        paragraphs.push(p);
    }
    Ok((paragraphs, palettes))
}

// ============================================================================
// Pure-Rust Color Palette Sampling (Zero NumPy)
// ============================================================================

/// Computes exact median of a non-empty byte channel slice using a 256-bucket histogram (O(N)).
fn median_u8_channel(hist: &[u32; 256], count: usize) -> f64 {
    if count == 0 {
        return 0.0;
    }
    let mid_lo = (count - 1) / 2;
    let mid_hi = count / 2;
    let mut seen = 0usize;
    let mut lo_val = 0u8;
    let mut hi_val = 0u8;
    let mut found_lo = false;
    for (val, &c) in hist.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let next = seen + (c as usize);
        if !found_lo && next > mid_lo {
            lo_val = val as u8;
            found_lo = true;
        }
        if next > mid_hi {
            hi_val = val as u8;
            break;
        }
        seen = next;
    }
    0.5 * (f64::from(lo_val) + f64::from(hi_val))
}

fn median_rgb(pixels: &[[u8; 3]]) -> [f64; 3] {
    let mut hr = [0u32; 256];
    let mut hg = [0u32; 256];
    let mut hb = [0u32; 256];
    for &[r, g, b] in pixels {
        hr[r as usize] += 1;
        hg[g as usize] += 1;
        hb[b as usize] += 1;
    }
    let n = pixels.len();
    [
        median_u8_channel(&hr, n),
        median_u8_channel(&hg, n),
        median_u8_channel(&hb, n),
    ]
}

/// Samples `(background_rgb, ink_rgb)` in `0.0..=1.0` from `image` around and inside `rect`.
///
/// When `label == true`, selects the dominant 16-bin quantized RGB mode in the padded box
/// before taking the median background, matching `ocr_engine.py::_palette` byte-for-byte.
fn palette(image: &RenderedImage, rect: Rect, scale: f32, label: bool) -> Palette {
    let width = image.width as usize;
    let height = image.height as usize;
    if width == 0
        || height == 0
        || !scale.is_finite()
        || scale <= 0.0
        || rect.iter().any(|v| !v.is_finite())
    {
        return ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]);
    }

    let x0 = ((rect[0] / scale).trunc() as isize).max(0) as usize;
    let y0 = ((rect[1] / scale).trunc() as isize).max(0) as usize;
    let x1 = (((rect[2] / scale).trunc() as isize) + 1).clamp(0, width as isize) as usize;
    let y1 = (((rect[3] / scale).trunc() as isize) + 1).clamp(0, height as isize) as usize;
    if x1.saturating_sub(x0) < 2 || y1.saturating_sub(y0) < 2 {
        return ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]);
    }

    let pad = 4usize;
    let ox0 = x0.saturating_sub(pad);
    let oy0 = y0.saturating_sub(pad);
    let ox1 = (x1 + pad).min(width);
    let oy1 = (y1 + pad).min(height);

    let mut around: Vec<[u8; 3]> = Vec::with_capacity((ox1 - ox0) * (oy1 - oy0));
    for y in oy0..oy1 {
        let row_start = y * width * 3;
        for x in ox0..ox1 {
            let idx = row_start + x * 3;
            around.push([image.rgb[idx], image.rgb[idx + 1], image.rgb[idx + 2]]);
        }
    }

    let background = if label {
        let mut bins = vec![0u32; 4096];
        for &[r, g, b] in &around {
            let key = (((r >> 4) as usize) << 8) | (((g >> 4) as usize) << 4) | ((b >> 4) as usize);
            bins[key] += 1;
        }
        // Scan ascending 0..4096 with strict `>` so ties break toward the lexicographically
        // smallest `(r//16, g//16, b//16)`, matching `np.unique(..., return_counts=True)` + `argmax()`.
        let mut best_key = 0usize;
        let mut best_count = 0u32;
        for (key, &count) in bins.iter().enumerate() {
            if count > best_count {
                best_count = count;
                best_key = key;
            }
        }
        let target_r = ((best_key >> 8) & 0xF) as u8;
        let target_g = ((best_key >> 4) & 0xF) as u8;
        let target_b = (best_key & 0xF) as u8;
        let filtered: Vec<[u8; 3]> = around
            .into_iter()
            .filter(|&[r, g, b]| (r >> 4) == target_r && (g >> 4) == target_g && (b >> 4) == target_b)
            .collect();
        median_rgb(&filtered)
    } else {
        median_rgb(&around)
    };

    let mut ink: Vec<[u8; 3]> = Vec::new();
    for y in y0..y1 {
        let row_start = y * width * 3;
        for x in x0..x1 {
            let idx = row_start + x * 3;
            let r = image.rgb[idx];
            let g = image.rgb[idx + 1];
            let b = image.rgb[idx + 2];
            let dist = (f64::from(r) - background[0]).abs()
                + (f64::from(g) - background[1]).abs()
                + (f64::from(b) - background[2]).abs();
            if dist > 120.0 {
                ink.push([r, g, b]);
            }
        }
    }

    let bg_luminance = 0.299 * background[0] + 0.587 * background[1] + 0.114 * background[2];
    let foreground = if ink.len() > 20 {
        if bg_luminance > 128.0 {
            // On light paper, sample the darkest ink cluster so light-grey diagonal watermarks
            // behind text do not wash out the sampled ink color.
            let mut lums: Vec<f64> = ink
                .iter()
                .map(|&[r, g, b]| 0.299 * f64::from(r) + 0.587 * f64::from(g) + 0.114 * f64::from(b))
                .collect();
            lums.sort_by(f64::total_cmp);
            let p20 = lums[lums.len() / 5];
            let dark: Vec<[u8; 3]> = ink
                .iter()
                .copied()
                .filter(|&[r, g, b]| {
                    let lum = 0.299 * f64::from(r) + 0.587 * f64::from(g) + 0.114 * f64::from(b);
                    lum <= p20 + 45.0
                })
                .collect();
            if dark.len() >= 10 {
                median_rgb(&dark)
            } else {
                median_rgb(&ink)
            }
        } else {
            median_rgb(&ink)
        }
    } else if bg_luminance > 128.0 {
        [0.0, 0.0, 0.0]
    } else {
        [255.0, 255.0, 255.0]
    };

    (
        [
            (background[0] / 255.0) as f32,
            (background[1] / 255.0) as f32,
            (background[2] / 255.0) as f32,
        ],
        [
            (foreground[0] / 255.0) as f32,
            (foreground[1] / 255.0) as f32,
            (foreground[2] / 255.0) as f32,
        ],
    )
}

// ============================================================================
// Overlay Drawing, Quality-Gate Missed Samples & Text Stripping
// ============================================================================

#[inline]
fn para_box(paragraph: &OcrParagraph) -> Rect {
    let r = paragraph.rect();
    [r[0] - 1.5, r[1] - 1.5, r[2] + 1.5, r[3] + 1.5]
}

fn clipped_box(target_idx: usize, others: &[OcrParagraph], obstacles: &[Rect]) -> Rect {
    let paragraph = &others[target_idx];
    let mut b = para_box(paragraph);
    let r = paragraph.rect();
    let mid = middle(r);
    let cx = (r[0] + r[2]) * 0.5;
    let mut lowest: Option<f32> = None;
    let mut rightmost: Option<f32> = None;
    let mut consider = |or: Rect| {
        if overlap(or, r) > 0.0 && mid < or[1] && or[1] < b[3] {
            lowest = Some(match lowest {
                Some(prev) => prev.min(or[1]),
                None => or[1],
            });
        }
        let v_ov = or[3].min(r[3]) - or[1].max(r[1]);
        let min_h = (r[3] - r[1]).min(or[3] - or[1]);
        if min_h > 0.0 && v_ov > 0.3 * min_h && cx < or[0] && or[0] < b[2] {
            rightmost = Some(match rightmost {
                Some(prev) => prev.min(or[0]),
                None => or[0],
            });
        }
    };
    for (idx, other) in others.iter().enumerate() {
        if idx != target_idx {
            consider(other.rect());
        }
    }
    for &obs in obstacles {
        consider(obs);
    }
    if let Some(y1) = lowest {
        b[3] = y1;
    }
    if let Some(x1) = rightmost {
        b[2] = x1;
    }
    b
}

fn normalized_eq(a: &str, b: &str) -> bool {
    let mut ia = a.split_whitespace();
    let mut ib = b.split_whitespace();
    loop {
        match (ia.next(), ib.next()) {
            (None, None) => return true,
            (Some(wa), Some(wb)) if wa.eq_ignore_ascii_case(wb) => continue,
            _ => return false,
        }
    }
}

#[inline]
fn is_shown(paragraph: &OcrParagraph) -> bool {
    if paragraph.label == "figure" {
        return paragraph
            .translation
            .as_deref()
            .is_some_and(pdf_ops::has_cjk);
    }
    // Never paint over crisp scan pixels when the model returned the exact same text unchanged.
    if let Some(tr) = paragraph.translation.as_deref()
        && normalized_eq(tr, &paragraph.text())
    {
        return false;
    }
    true
}

fn shown_items(page: &OcrPage) -> Vec<(usize, &OcrParagraph, Palette)> {
    page.paragraphs
        .iter()
        .zip(page.palettes.iter().copied())
        .enumerate()
        .filter(|(_, (p, _))| is_shown(p))
        .map(|(idx, (p, pal))| (idx, p, pal))
        .collect()
}

/// Returns untranslated prose figure labels on `page` as quality-gate sample strings.
pub fn missed(page: &OcrPage) -> Vec<String> {
    let mut out = Vec::new();
    for paragraph in &page.paragraphs {
        if paragraph.label != "figure" || is_shown(paragraph) {
            continue;
        }
        let text = paragraph.text();
        let prose_words = text
            .split_whitespace()
            .filter(|w| pdf_ops::has_prose_word(w))
            .count();
        if prose_words >= PROSE_LABEL_WORDS {
            out.push(pdf_ops::truncate_chars(&text, pdf_ops::LINE_SAMPLE_CHARS));
        }
    }
    out
}

/// Paints background cover rectangles and translated text onto `canvas` for every shown paragraph.
pub fn draw_translation(
    canvas: &mut PageCanvas,
    registry: &mut FontRegistry,
    doc: &mut Document,
    page_id: ObjectId,
    page: &OcrPage,
    font_path: &Path,
) -> Result<(), BridgeError> {
    let shown = shown_items(page);
    // Draw every background cover first so a later box cannot occlude an earlier translation's ink.
    for &(idx, _, (background, _)) in &shown {
        let clip = clipped_box(idx, &page.paragraphs, &page.obstacles);
        canvas.draw_rect(clip, Some(background), None, 0.0, 1.0, 1.0)?;
    }
    for &(idx, paragraph, (_, ink)) in &shown {
        let size = (paragraph.line_height() * 0.8).clamp(4.0, 60.0);
        let fallback_text = paragraph.text();
        let text = paragraph
            .translation
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&fallback_text);
        let clip = clipped_box(idx, &page.paragraphs, &page.obstacles);
        typeset::fill(canvas, registry, doc, page_id, clip, text, font_path, size, ink)?;
    }
    Ok(())
}

/// Writes an invisible (`render_mode = 3`) OCR source text layer over the original half.
fn draw_source(
    canvas: &mut PageCanvas,
    registry: &mut FontRegistry,
    doc: &mut Document,
    page_id: ObjectId,
    page: &OcrPage,
    font_path: &Path,
) -> Result<(), BridgeError> {
    if page.lines.is_empty() {
        return Ok(());
    }
    let zh_face = typeset::load_font_face(font_path)?;
    for line in &page.lines {
        let h = line.rect[3] - line.rect[1];
        let w = line.rect[2] - line.rect[0];
        if !h.is_finite() || !w.is_finite() || h <= 0.0 || !line.rect[0].is_finite() || !line.rect[3].is_finite() {
            continue;
        }
        let is_latin1 = line.text.chars().all(|ch| (ch as u32) < 256);
        let mut size = h * 0.8;
        let length = if is_latin1 {
            font::helvetica_text_length(&line.text, size)
        } else {
            zh_face.text_length(&line.text, size)
        };
        if length.is_finite() && length > w && w > 0.0 {
            size *= w / length;
        }
        if !size.is_finite() || size <= 0.0 {
            continue;
        }
        let baseline = [line.rect[0], line.rect[3] - h * 0.2];
        if is_latin1 {
            registry.ensure_helvetica(doc, page_id, "helv")?;
            let encoded = crate::ttf::encode_winansi(&line.text);
            canvas.draw_text_literal(baseline, "helv", &encoded, size, [0.0, 0.0, 0.0], 3)?;
        } else {
            // Share the `"zh"` font resource with `typeset::fill` so Source Han embeds once.
            registry.use_on_page(doc, page_id, "zh", Arc::clone(&zh_face))?;
            let encoded = registry.encode_text_with_missing_cids("zh", &line.text)?;
            canvas.draw_text_hex(baseline, "zh", &encoded, size, [0.0, 0.0, 0.0], 3)?;
        }
    }
    Ok(())
}

/// Drops a scanner's invisible (`Tr 3`) OCR text layer when ALL text on the page is invisible.
fn strip_hidden_text(doc: &mut Document, page_id: ObjectId) -> Result<(), BridgeError> {
    let trace = interp::Tracer::new(doc).page(page_id);
    let mut saw_text = false;
    let mut all_hidden = true;
    for event in &trace.events {
        if let DeviceEvent::TextObject { kind, .. } = event {
            saw_text = true;
            if !matches!(kind, TextEventKind::Ignore) {
                all_hidden = false;
                break;
            }
        }
    }
    if saw_text && all_hidden {
        let full_rect: Rect = [0.0, 0.0, trace.size.0 as f32, trace.size.1 as f32];
        redact::strip_text(doc, page_id, vec![full_rect])?;
    }
    Ok(())
}

/// Removes visible text under translated OCR overlay boxes on the right (translated) half.
fn strip_covered_text(
    doc: &mut Document,
    page_id: ObjectId,
    paragraphs: &[&OcrParagraph],
) -> Result<(), BridgeError> {
    if paragraphs.is_empty() {
        return Ok(());
    }
    let trace = interp::Tracer::new(doc).page(page_id);
    let has_text = trace
        .events
        .iter()
        .any(|e| matches!(e, DeviceEvent::TextObject { .. }));
    if !has_text {
        return Ok(());
    }
    let rects: Vec<Rect> = paragraphs.iter().map(|p| para_box(p)).collect();
    redact::strip_text(doc, page_id, rects)?;
    Ok(())
}

// ============================================================================
// ChunkDriver Implementation (`OcrChunkDriver`, `translate_pages`)
// ============================================================================

/// Maximum concurrent lookahead workers/pages in `OcrChunkDriver` (caps peak rasterized RAM
/// and pairs cleanly with `ocr_intra_threads() == ceil(cores/2)` without CPU oversubscription).
const OCR_PREFETCH_WORKERS: usize = 2;
const OCR_PREFETCH_WINDOW: usize = 4;

fn analyse_ocr_page(
    source: &Document,
    source_page_ids: &[ObjectId],
    number: usize,
) -> Result<(OcrPage, Vec<TranslatableItem>), BridgeError> {
    if number == 0 || number > source_page_ids.len() {
        return Err(BridgeError::PageRange(format!(
            "page {number} out of range (1..={})",
            source_page_ids.len()
        )));
    }
    let page_index = number - 1;
    let page_id = source_page_ids[page_index];

    let (image, scale, lines, boxes) = read_page(source, page_index, page_id)?;
    let mut obstacles: Vec<Rect> = boxes
        .iter()
        .filter(|(label, _, _)| SKIP_LABELS.contains(&label.as_str()))
        .map(|(_, _, rect)| *rect)
        .collect();
    let (found, preserved_obstacles) = paragraphs_with_obstacles(&lines, &boxes);
    obstacles.extend(preserved_obstacles);
    let palettes: Vec<Palette> = found
        .iter()
        .map(|p| palette(&image, p.rect(), scale, p.label == "figure"))
        .collect();
    let items: Vec<TranslatableItem> = found.iter().map(OcrParagraph::to_translatable).collect();
    // `image` drops here before the page enters the prefetch buffer.
    Ok((
        OcrPage {
            number,
            lines,
            paragraphs: found,
            palettes,
            obstacles,
        },
        items,
    ))
}

/// Streaming `ChunkDriver` for scanned/image-only PDF chunks (`own_engine::run_groups`).
pub struct OcrChunkDriver {
    source: Arc<Document>,
    source_page_ids: Arc<Vec<ObjectId>>,
    font_path: PathBuf,
    group: Group,
    next_page: usize,
    prefetch: Option<BoundedPrefetcher<(OcrPage, Vec<TranslatableItem>)>>,
    analysed: Vec<OcrPage>,
}

impl OcrChunkDriver {
    /// Opens `pdf` and constructs an `OcrChunkDriver` for `group`.
    pub fn new(settings: &Settings, pdf: &Path, group: Group) -> Result<Self, BridgeError> {
        let source = pdf_ops::load_shared_doc(pdf)?;
        Self::from_shared_doc(settings, source, group)
    }

    /// Constructs an `OcrChunkDriver` reusing an already-opened shared `Arc<Document>` with
    /// font resolution from `settings`.
    pub fn from_shared_doc(
        settings: &Settings,
        source: Arc<Document>,
        group: Group,
    ) -> Result<Self, BridgeError> {
        let font_path = font_for_lang(&settings.translation.lang_out)?;
        Ok(Self::from_doc(source, font_path, group))
    }

    /// Constructs an `OcrChunkDriver` reusing an already-opened shared `Arc<Document>`.
    pub fn from_doc(source: Arc<Document>, font_path: PathBuf, group: Group) -> Self {
        let source_page_ids = Arc::new(source.get_pages().into_values().collect());
        Self {
            source,
            source_page_ids,
            font_path,
            group,
            next_page: 0,
            prefetch: None,
            analysed: Vec::new(),
        }
    }
}

impl ChunkDriver for OcrChunkDriver {
    fn stages(&self) -> &'static [(&'static str, f64)] {
        STAGES
    }

    fn read_next_page(&mut self) -> Result<Vec<TranslatableItem>, BridgeError> {
        if self.next_page >= self.group.pages.len() {
            return Err(BridgeError::Engine(EngineError::new(
                "RuntimeError",
                "ocr driver read past the last page of a chunk",
            )));
        }

        let (ocr_page, items) = if self.group.pages.len() >= 2 {
            if self.prefetch.is_none() {
                let source = Arc::clone(&self.source);
                let page_ids = Arc::clone(&self.source_page_ids);
                let pages = self.group.pages.clone();
                self.prefetch = Some(BoundedPrefetcher::spawn(
                    pages.len(),
                    OCR_PREFETCH_WORKERS,
                    OCR_PREFETCH_WINDOW,
                    move |idx| analyse_ocr_page(&source, &page_ids, pages[idx]),
                ));
            }
            self.next_page += 1;
            self.prefetch
                .as_mut()
                .and_then(BoundedPrefetcher::next)
                .ok_or_else(|| {
                    BridgeError::Engine(EngineError::new(
                        "RuntimeError",
                        "ocr prefetch ended before all pages were read",
                    ))
                })??
        } else {
            let number = self.group.pages[self.next_page];
            self.next_page += 1;
            analyse_ocr_page(&self.source, &self.source_page_ids, number)?
        };

        self.analysed.push(ocr_page);
        Ok(items)
    }

    fn apply_translations(&mut self, _wave: usize, translations: &[Option<String>]) {
        let mut cursor = 0usize;
        for page in &mut self.analysed {
            for p in &mut page.paragraphs {
                p.translation = translations.get(cursor).cloned().flatten();
                cursor += 1;
            }
        }
    }

    fn finish_pass(
        &mut self,
        _wave: usize,
        cancel: &AtomicBool,
        progress: &Progress,
    ) -> Result<FinishStep, BridgeError> {
        let mut originals = Document::new();
        let mut rights = Document::new();
        let mut overlays = Document::new();
        let mut fonts = FontRegistry::new();

        let total = self.analysed.len();
        let mut overlay_pairs: Vec<(ObjectId, ObjectId)> = Vec::with_capacity(total);
        for (idx, page) in self.analysed.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(BridgeError::Cancelled);
            }
            let src_id = self.source_page_ids[page.number - 1];
            let rect = displayed_page_rect(&self.source, src_id);
            let w = rect[2] - rect[0];
            let h = rect[3] - rect[1];

            let src_ov_id = edit::new_page(&mut overlays, w, h)?;
            let mut src_canvas = PageCanvas::new(w, h)?;
            draw_source(
                &mut src_canvas,
                &mut fonts,
                &mut overlays,
                src_ov_id,
                page,
                &self.font_path,
            )?;
            src_canvas.commit(&mut overlays, src_ov_id)?;

            let tr_ov_id = edit::new_page(&mut overlays, w, h)?;
            let mut tr_canvas = PageCanvas::new(w, h)?;
            draw_translation(
                &mut tr_canvas,
                &mut fonts,
                &mut overlays,
                tr_ov_id,
                page,
                &self.font_path,
            )?;
            tr_canvas.commit(&mut overlays, tr_ov_id)?;

            overlay_pairs.push((src_ov_id, tr_ov_id));
            progress.report(2, idx + 1, total);
        }

        // Finalize and subset all embedded Type0 fonts BEFORE `save_dual` grafts overlay pages.
        fonts.finish_and_subset(&mut overlays)?;

        let mut orig_grafter = edit::Grafter::new(&self.source);
        let mut orig_ids: Vec<ObjectId> = Vec::with_capacity(total);
        for page in &self.analysed {
            if cancel.load(Ordering::Relaxed) {
                return Err(BridgeError::Cancelled);
            }
            let src_id = self.source_page_ids[page.number - 1];
            let orig_id = orig_grafter.import_page(&self.source, src_id, &mut originals)?;
            strip_hidden_text(&mut originals, orig_id)?;
            edit::remove_rotation(&mut originals, orig_id)?;
            orig_ids.push(orig_id);
        }

        let mut right_grafter = edit::Grafter::new(&originals);
        let mut right_ids: Vec<ObjectId> = Vec::with_capacity(total);
        for (idx, page) in self.analysed.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(BridgeError::Cancelled);
            }
            let right_id = right_grafter.import_page(&originals, orig_ids[idx], &mut rights)?;
            let shown_paras: Vec<&OcrParagraph> =
                shown_items(page).into_iter().map(|(_, p, _)| p).collect();
            strip_covered_text(&mut rights, right_id, &shown_paras)?;
            right_ids.push(right_id);
        }

        let mut specs: Vec<edit::DualPageSpec> = Vec::with_capacity(total);
        for (idx, page) in self.analysed.iter().enumerate() {
            let rect = displayed_page_rect(&originals, orig_ids[idx]);
            let (src_ov_id, tr_ov_id) = overlay_pairs[idx];
            specs.push(edit::DualPageSpec {
                page_number: page.number,
                width: rect[2] - rect[0],
                height: rect[3] - rect[1],
                left: vec![(0, orig_ids[idx]), (2, src_ov_id)],
                right: vec![(1, right_ids[idx]), (2, tr_ov_id)],
            });
        }

        let built_doc = if !specs.is_empty() {
            if let Some(parent) = self.group.target.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let dual = edit::build_dual(&[&originals, &rights, &overlays], &specs)?;
            dual.save_compact(&self.group.target)?;
            Some(Arc::new(dual))
        } else {
            None
        };

        let ocr_lines: usize = self.analysed.iter().map(|p| p.lines.len()).sum();
        let para_count: usize = self.analysed.iter().map(|p| p.paragraphs.len()).sum();
        let mut extra = Map::new();
        extra.insert("ocr_lines".to_string(), json!(ocr_lines));
        extra.insert("paragraphs".to_string(), json!(para_count));

        Ok(FinishStep::Done(ChunkStats {
            extra,
            doc: built_doc,
            ..ChunkStats::default()
        }))
    }
}

/// Translates image-only `pages` of `pdf` as a single OCR chunk and saves the dual PDF in `out_dir`.
#[allow(clippy::too_many_arguments)]
pub fn translate_pages(
    settings: &Settings,
    pdf: &Path,
    pages: &[usize],
    out_dir: &Path,
    ignore_cache: bool,
    emit: &Emit,
    sessions: Option<&Sessions>,
    cancel: &AtomicBool,
) -> Result<ChunkRunResult, BridgeError> {
    let stem = pdf
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("document");
    let target = out_dir.join(format!("{stem}.ocr.dual.pdf"));
    let group = Group {
        engine: "ocr".to_string(),
        pages: pages.to_vec(),
        target,
        context: Map::new(),
        reused: None,
        revision: HashMap::new(),
    };

    let font_path = font_for_lang(&settings.translation.lang_out)?;
    if !pdf.is_file() {
        return Err(BridgeError::FileNotFound(format!(
            "no such PDF: {}",
            pdf.display()
        )));
    }
    let source = Arc::new(Document::load(pdf).map_err(|err| match err {
        PdfError::Encrypted(msg) => {
            BridgeError::Engine(EngineError::new("EncryptedPdfError", msg))
        }
        other => BridgeError::from(other),
    })?);

    let owned_sessions;
    let sess = match sessions {
        Some(s) => s,
        None => {
            owned_sessions = Sessions::new(settings.clone(), ignore_cache, "");
            &owned_sessions
        }
    };

    let mut make_driver = |g: &Group| -> Result<Box<dyn ChunkDriver>, BridgeError> {
        Ok(Box::new(OcrChunkDriver::from_doc(
            Arc::clone(&source),
            font_path.clone(),
            g.clone(),
        )))
    };

    let mut results = own_engine::run_groups(
        sess,
        &[group],
        &mut make_driver,
        ignore_cache,
        cancel,
        emit,
    )?;
    results.pop().ok_or_else(|| {
        BridgeError::Engine(EngineError::new(
            "RuntimeError",
            "OCR chunk produced no result",
        ))
    })
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn line(x0: f32, y0: f32, x1: f32, y1: f32, text: &str) -> OcrLine {
        OcrLine {
            rect: [x0, y0, x1, y1],
            text: text.to_string(),
            sure: true,
        }
    }

    #[test]
    fn merge_rows_joins_same_row_and_splits_columns_except_after_colon() {
        let lines = vec![
            line(10.0, 20.0, 80.0, 34.0, "Project:"),
            // Separated by > 0.5 * 14 = 7pt, but previous ends with ":" so it stays joined!
            line(105.0, 20.0, 200.0, 34.0, "Discoverer I"),
            // Farther right column without colon -> splits into a separate row segment!
            line(260.0, 20.0, 380.0, 34.0, "Major Objectives"),
        ];
        let rows = merge_rows(&lines);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].text, "Project: Discoverer I");
        assert_eq!(rows[1].text, "Major Objectives");
    }

    #[test]
    fn split_figure_cells_and_code_tail_continuation() {
        // Two-line aligned header ("Number" / "Left") merges via `_cell`,
        // while a 3-line vertical stack stays separate.
        let header_lines = vec![
            line(100.0, 10.0, 150.0, 22.0, "Number"),
            line(100.0, 24.0, 130.0, 36.0, "Left"),
        ];
        let header_paras = split_paragraphs(&header_lines, "figure");
        assert_eq!(header_paras.len(), 1);
        assert_eq!(header_paras[0].text(), "Number Left");

        // Stack of three aligned labels stays 3 separate paragraphs (never merged by `_cell`).
        let stack_lines = vec![
            line(100.0, 10.0, 160.0, 22.0, "Conv Layer"),
            line(100.0, 24.0, 160.0, 36.0, "Pool Layer"),
            line(100.0, 38.0, 160.0, 50.0, "Dense Layer"),
        ];
        let stack_paras = split_paragraphs(&stack_lines, "figure");
        assert_eq!(stack_paras.len(), 3);

        // Prose line followed by code-like tail with prose word ("individuals with X=0")
        // appends to the prose paragraph instead of starting a new one.
        let prose_and_tail = vec![
            line(10.0, 10.0, 260.0, 24.0, "a fixed proportion of the hazard of"),
            line(10.0, 27.0, 240.0, 41.0, "individuals with X=0 model"),
        ];
        let paras = split_paragraphs(&prose_and_tail, "figure");
        assert_eq!(paras.len(), 1);
        assert_eq!(
            paras[0].text(),
            "a fixed proportion of the hazard of individuals with X=0 model"
        );
    }

    #[test]
    fn palette_samples_background_and_ink_for_plain_and_label() {
        // 40x20 RGB image: light paper background (240, 240, 240) with dark ink block (20, 20, 20)
        // plus a few blurred mid-grey pixels (140, 140, 140).
        let w = 40u32;
        let h = 20u32;
        let mut rgb = vec![240u8; (w * h * 3) as usize];
        // Paint 30 ink pixels inside rect [10, 5, 30, 15] (scale = 1.0).
        for y in 7..12 {
            for x in 12..18 {
                let idx = ((y * w + x) * 3) as usize;
                rgb[idx] = 20;
                rgb[idx + 1] = 20;
                rgb[idx + 2] = 20;
            }
        }
        let img = RenderedImage {
            rgb,
            width: w,
            height: h,
            origin_x: 0,
            origin_y: 0,
        };

        let (bg, fg) = palette(&img, [10.0, 5.0, 30.0, 15.0], 1.0, false);
        assert!((bg[0] - 240.0 / 255.0).abs() < 1e-3);
        assert!((fg[0] - 20.0 / 255.0).abs() < 1e-3);

        let (bg_lbl, fg_lbl) = palette(&img, [10.0, 5.0, 30.0, 15.0], 1.0, true);
        assert!((bg_lbl[0] - 240.0 / 255.0).abs() < 1e-3);
        assert!((fg_lbl[0] - 20.0 / 255.0).abs() < 1e-3);

        // Dark background with no distinct ink pixels falls back to white ink.
        let dark = RenderedImage {
            rgb: vec![10u8; (w * h * 3) as usize],
            width: w,
            height: h,
            origin_x: 0,
            origin_y: 0,
        };
        let (bg_d, fg_d) = palette(&dark, [5.0, 5.0, 20.0, 15.0], 1.0, false);
        assert!((bg_d[0] - 10.0 / 255.0).abs() < 1e-3);
        assert_eq!(fg_d, [1.0, 1.0, 1.0]);
    }

    #[test]
    fn crowded_detects_overlapping_word_clouds_only() {
        let non_overlapping = vec![
            line(0.0, 0.0, 40.0, 10.0, "Alpha"),
            line(0.0, 15.0, 40.0, 25.0, "Beta"),
            line(0.0, 30.0, 40.0, 40.0, "Gamma"),
        ];
        assert!(!is_crowded(&non_overlapping));

        // 4 lines all overlapping by > 50% -> 6 overlapping pairs (>= 3 and >= 0.2 * 4).
        let cloud = vec![
            line(0.0, 0.0, 50.0, 20.0, "One"),
            line(5.0, 2.0, 55.0, 22.0, "Two"),
            line(10.0, 4.0, 60.0, 24.0, "Three"),
            line(15.0, 6.0, 65.0, 26.0, "Four"),
        ];
        assert!(is_crowded(&cloud));
    }

    #[test]
    fn missed_reports_only_untranslated_prose_figure_labels() {
        let page = OcrPage {
            number: 1,
            lines: Vec::new(),
            paragraphs: vec![
                // Untranslated figure prose (>= 3 prose words) -> reported!
                OcrParagraph {
                    lines: vec![line(0.0, 0.0, 100.0, 12.0, "Survival probability over time")],
                    label: "figure".to_string(),
                    translation: None,
                    note: String::new(),
                },
                // Translated figure label with CJK -> shown, NOT reported.
                OcrParagraph {
                    lines: vec![line(0.0, 20.0, 100.0, 32.0, "Hazard rate estimation model")],
                    label: "figure".to_string(),
                    translation: Some("风险率估计模型".to_string()),
                    note: String::new(),
                },
                // Short figure label (< 3 prose words) -> NOT reported.
                OcrParagraph {
                    lines: vec![line(0.0, 40.0, 60.0, 52.0, "Kernel size")],
                    label: "figure".to_string(),
                    translation: None,
                    note: String::new(),
                },
                // Non-figure paragraph -> always shown, NOT reported by `missed`.
                OcrParagraph {
                    lines: vec![line(0.0, 60.0, 120.0, 72.0, "Plain text paragraph here")],
                    label: "plain text".to_string(),
                    translation: None,
                    note: String::new(),
                },
            ],
            palettes: vec![([1.0; 3], [0.0; 3]); 4],
            obstacles: Vec::new(),
        };

        assert_eq!(missed(&page), vec!["Survival probability over time"]);
    }

    #[test]
    fn paragraphs_skips_isolate_formula_boxes_and_keeps_loose_letters() {
        let lines = vec![
            line(10.0, 10.0, 100.0, 24.0, "Normal heading text"),
            line(10.0, 40.0, 100.0, 54.0, "E = mc^2"),
            line(10.0, 80.0, 30.0, 92.0, "42"),
            line(10.0, 100.0, 60.0, 112.0, "Loose note"),
        ];
        let boxes = vec![
            ("title".to_string(), 0.95, [5.0, 5.0, 120.0, 30.0]),
            ("isolate_formula".to_string(), 0.92, [5.0, 35.0, 120.0, 60.0]),
        ];
        let found = paragraphs(&lines, &boxes);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].label, "title");
        assert_eq!(found[0].text(), "Normal heading text");
        assert_eq!(found[1].label, "loose");
        assert_eq!(found[1].text(), "Loose note");
    }

    #[test]
    fn clipped_box_clips_below_same_column_but_ignores_upper_half_neighbors() {
        let p1 = OcrParagraph {
            lines: vec![line(10.0, 20.0, 150.0, 40.0, "Perigee (Miles): 176")],
            label: "plain text".to_string(),
            translation: Some("近地点：176".to_string()),
            note: String::new(),
        };
        // Starts at y=33 (between p1 mid=30 and box.y1=41.5) -> clips p1's bottom to 33.
        let p2 = OcrParagraph {
            lines: vec![line(10.0, 33.0, 150.0, 53.0, "Apogee (Miles): 519")],
            label: "plain text".to_string(),
            translation: Some("远地点：519".to_string()),
            note: String::new(),
        };
        // Starts at y=22 (upper half of p1, <= mid=30) -> must NOT clip p1.
        let p3 = OcrParagraph {
            lines: vec![line(100.0, 22.0, 200.0, 40.0, "Right neighbor")],
            label: "plain text".to_string(),
            translation: None,
            note: String::new(),
        };

        let c_below = clipped_box(0, &[p1.clone(), p2], &[]);
        assert!((c_below[3] - 33.0).abs() < 1e-4);

        let c_upper = clipped_box(0, &[p1, p3], &[]);
        assert!((c_upper[3] - 41.5).abs() < 1e-4);
    }

    #[test]
    fn palette_handles_degenerate_and_non_finite_inputs_safely() {
        let img = RenderedImage {
            rgb: vec![128u8; 300],
            width: 10,
            height: 10,
            origin_x: 0,
            origin_y: 0,
        };
        // Tiny 0x0 rect, negative/NaN scale, NaN rect -> safe white/black fallback.
        assert_eq!(palette(&img, [0.0, 0.0, 0.0, 0.0], 1.0, false), ([1.0; 3], [0.0; 3]));
        assert_eq!(palette(&img, [0.0, 0.0, 5.0, 5.0], f32::NAN, true), ([1.0; 3], [0.0; 3]));
        assert_eq!(palette(&img, [f32::NAN, 0.0, 5.0, 5.0], 1.0, false), ([1.0; 3], [0.0; 3]));
    }

    #[test]
    fn read_region_returns_empty_for_out_of_bounds_rect() {
        let mut doc = Document::new();
        let page_id = edit::new_page(&mut doc, 200.0, 200.0).unwrap();
        let (paras, pals) = read_region(&doc, 0, page_id, [300.0, 300.0, 350.0, 350.0], "fix").unwrap();
        assert!(paras.is_empty());
        assert!(pals.is_empty());
    }

    #[test]
    fn strip_hidden_text_removes_all_invisible_text_but_preserves_visible_text() {
        let mut doc = Document::new();
        let hidden_page = edit::new_page(&mut doc, 200.0, 200.0).unwrap();
        let mut reg = FontRegistry::new();
        reg.ensure_helvetica(&mut doc, hidden_page, "helv").unwrap();
        let mut c1 = PageCanvas::new(200.0, 200.0).unwrap();
        c1.draw_text_literal([10.0, 50.0], "helv", b"Scanned OCR", 12.0, [0.0; 3], 3)
            .unwrap();
        c1.commit(&mut doc, hidden_page).unwrap();

        strip_hidden_text(&mut doc, hidden_page).unwrap();
        let trace_after_hidden = interp::Tracer::new(&doc).page(hidden_page);
        assert!(trace_after_hidden.glyphs.is_empty());

        // Page with visible text (render_mode = 0) MUST keep its text untouched.
        let visible_page = edit::new_page(&mut doc, 200.0, 200.0).unwrap();
        reg.ensure_helvetica(&mut doc, visible_page, "helv").unwrap();
        let mut c2 = PageCanvas::new(200.0, 200.0).unwrap();
        c2.draw_text_literal([10.0, 50.0], "helv", b"Visible footer", 12.0, [0.0; 3], 0)
            .unwrap();
        c2.commit(&mut doc, visible_page).unwrap();

        strip_hidden_text(&mut doc, visible_page).unwrap();
        let trace_after_visible = interp::Tracer::new(&doc).page(visible_page);
        assert!(!trace_after_visible.glyphs.is_empty());
    }

    #[test]
    fn ocr_formula_filter_preserves_prose_and_skips_math_fragments() {
        // Real math fragments from scanned lecture slides (Lecture08 p12) must be skipped.
        for formula in [
            "x1(t)",
            "x2(t) =",
            "|t|",
            "|t|> T1",
            "T1",
            "F",
            "→ X1(jω) =",
            "→ X2(jω)",
            "2 sin ωT1",
            "sin Wt",
            "1, |ω| < W",
            "|ω| > W",
            "E = mc^2",
            "W/π",
            "西交",
            "1,",
        ] {
            assert!(is_ocr_formula(formula), "expected formula/non-prose: {formula:?}");
        }

        // Natural-language prose, headings, capitalized table headers, and short table cells stay translatable.
        for prose in [
            "3.4 Duality",
            "Normal heading text",
            "Loose note",
            "When |t| < T1, the signal equals 1",
            "Max",
            "Min",
            "No",
            "On",
            "ID",
            "Figure 3: Frequency response of sin(x)/x",
        ] {
            assert!(!is_ocr_formula(prose), "expected translatable prose: {prose:?}");
        }
    }

    #[test]
    fn split_paragraphs_never_merges_across_sibling_column_and_clips_right_neighbor() {
        // Two side-by-side columns above a wider line that spans under both:
        // merging into the right column would collide with the left column's rect.
        let lines = vec![
            line(10.0, 10.0, 70.0, 24.0, "Left heading"),
            line(100.0, 10.0, 170.0, 24.0, "Right heading"),
            line(12.0, 26.0, 170.0, 40.0, "Wide line spanning both columns"),
        ];
        let paras = split_paragraphs(&lines, "plain text");
        assert_eq!(paras.len(), 3, "must not merge wide lower line across sibling column");

        // Same-row right neighbor clips left paragraph's right boundary.
        let p_left = OcrParagraph {
            lines: vec![line(10.0, 20.0, 100.0, 36.0, "Left cell")],
            label: "table".to_string(),
            translation: Some("左单元格".to_string()),
            note: String::new(),
        };
        let p_right = OcrParagraph {
            lines: vec![line(101.0, 20.0, 180.0, 36.0, "Right cell")],
            label: "table".to_string(),
            translation: Some("右单元格".to_string()),
            note: String::new(),
        };
        let clipped = clipped_box(0, &[p_left, p_right], &[]);
        assert!((clipped[2] - 101.0).abs() < 1e-4);

        // Skipped formula obstacle below clips the box too.
        let p_above = OcrParagraph {
            lines: vec![line(10.0, 10.0, 150.0, 30.0, "Formula label")],
            label: "plain text".to_string(),
            translation: Some("公式标签".to_string()),
            note: String::new(),
        };
        let clipped_obs = clipped_box(0, &[p_above], &[[10.0, 26.0, 160.0, 50.0]]);
        assert!((clipped_obs[3] - 26.0).abs() < 1e-4);

        // Unchanged verbatim translation must not overwrite crisp scan pixels.
        let unchanged = OcrParagraph {
            lines: vec![line(10.0, 60.0, 120.0, 74.0, "IEEE 802.11")],
            label: "plain text".to_string(),
            translation: Some("IEEE  802.11".to_string()),
            note: String::new(),
        };
        assert!(!is_shown(&unchanged));
    }

    #[test]
    fn diagonal_watermark_isolate_formula_precedence_and_terminal_screenshot_filter() {
        // 45-degree diagonal watermark quad is detected; horizontal quad is not.
        let diag = [[10.0, 100.0], [110.0, 0.0], [125.0, 15.0], [25.0, 115.0]];
        let horiz = [[10.0, 10.0], [150.0, 10.0], [150.0, 24.0], [10.0, 24.0]];
        assert!(is_diagonal_quad(diag));
        assert!(!is_diagonal_quad(horiz));

        // `isolate_formula` takes precedence even when a higher-confidence `plain text` box overlaps.
        let lines = vec![
            line(10.0, 10.0, 120.0, 24.0, "Regular prose sentence here"),
            line(10.0, 40.0, 120.0, 54.0, "where x equals y"),
        ];
        let boxes = vec![
            ("plain text".to_string(), 0.99, [5.0, 5.0, 140.0, 65.0]),
            ("isolate_formula".to_string(), 0.70, [5.0, 35.0, 140.0, 60.0]),
        ];
        let found = paragraphs(&lines, &boxes);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].text(), "Regular prose sentence here");

        // Dark terminal screenshot with shell/code lines is skipped; light diagram is kept.
        let dark_img = RenderedImage {
            rgb: vec![30u8; 20 * 20 * 3],
            width: 20,
            height: 20,
            origin_x: 0,
            origin_y: 0,
        };
        let light_img = RenderedImage {
            rgb: vec![240u8; 20 * 20 * 3],
            width: 20,
            height: 20,
            origin_x: 0,
            origin_y: 0,
        };
        let term_lines = vec![
            line(10.0, 10.0, 150.0, 22.0, "$ sudo apt install vim"),
            line(10.0, 26.0, 150.0, 38.0, "# Edit network settings"),
            line(10.0, 42.0, 150.0, 54.0, "user@ubuntu:~/lab$ ls -la"),
        ];
        assert!(is_terminal_screenshot(&dark_img, &term_lines));
        assert!(!is_terminal_screenshot(&light_img, &term_lines));
        assert!(!is_label(&line(10.0, 10.0, 150.0, 22.0, "# Edit network settings")));
        assert!(!is_label(&line(10.0, 10.0, 150.0, 22.0, "$ ping 192.168.1.1")));
    }

    #[test]
    fn inline_stacked_fraction_row_and_garbled_ocr_stay_preserved() {
        // Synthetic 3-row inline fraction (CAN207 p4/p6 pattern):
        // numerator `2s+1` sits directly above `b) Consider H(s) = s2-4 is the transfer function`.
        // The prose row adjacent to the skipped numerator MUST stay untouched so the formula is
        // never flattened to `s2-4`, while normal rows above/below remain translatable.
        let lines = vec![
            line(84.0, 102.0, 96.0, 118.0, "Q3"),
            line(100.0, 100.0, 400.0, 115.0, "a) Determine the transfer function poles:"),
            line(200.0, 145.0, 225.0, 158.0, "2s+1"),
            line(100.0, 150.0, 390.0, 170.0, "b) Consider H(s) = s2-4 is the transfer function."),
            line(100.0, 185.0, 420.0, 200.0, "i) Find the differential equation of the circuit."),
            // Garbled watermark-corrupted OCR line + dropped-fraction `()` line.
            line(100.0, 220.0, 300.0, 235.0, "i)n n so ¿na-l a anl s nsns s s ("),
            line(100.0, 250.0, 260.0, 268.0, "()nu[n - 1] (4 marks);"),
            // Inline fraction at the left edge of a merged right-side continuation (`Y(ejw)` above `x(ejw) of the system`).
            line(343.0, 290.0, 374.0, 306.0, "Y(ejω)"),
            line(342.5, 303.0, 372.0, 319.0, "x(ejω)"),
            line(374.0, 298.0, 485.0, 313.0, "of the system (2 marks);"),
        ];
        let boxes = vec![("plain text".to_string(), 0.95, [65.0, 90.0, 500.0, 330.0])];
        let (found, extra_obs) = paragraphs_with_obstacles(&lines, &boxes);
        let texts: Vec<String> = found.iter().map(OcrParagraph::text).collect();
        assert_eq!(
            texts,
            vec![
                "Q3 a) Determine the transfer function poles:",
                "i) Find the differential equation of the circuit.",
            ]
        );
        assert_eq!(extra_obs.len(), 4, "preserved fraction/garbled rows become obstacles");
    }

    #[test]
    fn gutter_line_numbers_filtered_and_cross_column_lines_detected_and_guarded() {
        // Synthetic USPTO 2-column patent page with gutter line numbers (5, 10, 15, 20, 25) and a
        // DBNet line that bridged across the gutter.
        let mut lines = vec![
            line(76.0, 100.0, 293.0, 111.0, "This application claims priority to a prior filing."),
            line(298.0, 124.0, 305.0, 133.0, "5"),
            line(76.0, 174.0, 307.0, 184.0, "apply a learned query linear transformation 10"),
            line(297.0, 224.0, 307.0, 233.0, "15"),
            line(297.0, 273.0, 307.0, 282.0, "20"),
            line(309.0, 100.0, 527.0, 111.0, "Moreover, the sequence transduction network operates fast."),
            line(309.0, 224.0, 527.0, 235.0, "Attention mechanisms relate different positions cleanly."),
            // Cross-column bridged line spanning both left and right boxes across gutter `25`.
            line(75.0, 321.0, 528.0, 334.0, "in the network output layer. 25 translation task despite being easier"),
        ];
        let mut boxes = vec![
            ("plain text".to_string(), 0.98, [76.0, 95.0, 297.5, 360.0]),
            ("plain text".to_string(), 0.96, [298.0, 95.0, 527.5, 360.0]),
        ];

        let gutters = detect_line_number_columns(&lines, &boxes);
        assert_eq!(gutters.len(), 1, "vertical gutter line-number column must be detected");
        assert!(gutters[0][0] >= 295.0 && gutters[0][1] <= 310.0);

        strip_gutter_line_numbers(&mut lines, &mut boxes, &gutters);
        // Standalone `5`, `15`, `20` removed; trailing `10` stripped from left-column line.
        assert!(!lines.iter().any(|l| matches!(l.text.as_str(), "5" | "15" | "20")));
        let stripped_line = lines.iter().find(|l| l.text.starts_with("apply a learned")).unwrap();
        assert_eq!(stripped_line.text, "apply a learned query linear transformation");
        assert!(stripped_line.rect[2] < gutters[0][0]);
        // Adjacent boxes trimmed clear of the gutter band.
        assert!(boxes[0].2[2] < gutters[0][0]);
        assert!(boxes[1].2[0] > gutters[0][1]);

        // Cross-column line is detected by `find_column_split` and blocked in `paragraphs_with_obstacles`.
        let bridged = lines.iter().find(|l| l.text.contains("25 translation")).unwrap();
        let split = find_column_split(bridged, &boxes, &gutters).expect("must detect cross-column split");
        assert!(split.0 < gutters[0][0] && split.1 > gutters[0][1]);

        let (found, extra_obs) = paragraphs_with_obstacles(&lines, &boxes);
        assert!(
            found.iter().all(|p| p.rect()[2] - p.rect()[0] < 250.0),
            "no column paragraph may stretch across both columns: {:?}",
            found.iter().map(|p| (p.rect(), p.text())).collect::<Vec<_>>()
        );
        assert_eq!(extra_obs.len(), 1, "unsplit straddling line becomes an obstacle instead of inflating a column");

        // Padded crop maps origin cleanly back into page points.
        let img = RenderedImage {
            width: 100,
            height: 60,
            rgb: vec![128u8; 100 * 60 * 3],
            origin_x: 0,
            origin_y: 0,
        };
        let (crop, origin) = crop_padded_rgb(&img, [10.0, 20.0, 50.0, 30.0], 0.5, 12).unwrap();
        assert_eq!(crop.width, 80 + 24);
        assert_eq!(crop.height, 20 + 24);
        assert!((origin[0] - 4.0).abs() < 1e-3);
        assert!((origin[1] - 14.0).abs() < 1e-3);
    }
}
