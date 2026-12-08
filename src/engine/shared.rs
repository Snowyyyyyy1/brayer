//! [INPUT]: depends on `crate::{geom, interp, pdf, render, vision}` and `crate::engine::{assets, errors, protocol}`
//! [OUTPUT]: exports shared engine domain types (`GlyphKey`, `GlyphOrder`, `Group`, `Revision`, `Progress`, `TranslatableItem`, `ChunkDriver`, `BoundedPrefetcher`, `OcrLine`, `OcrParagraph`, `OcrPage`, `Palette`) and shared vision/geometry helpers (`ort_dylib_path`, `layout_model`, `shutdown`, `render_for_vision`, `render_for_vision_at_dpi`, `layout_boxes`, `inside`, `round_tenth`)
//! [POS]: shared contract layer between `own_engine`, `ocr_engine`, `text_engine`, and `document`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::{BTreeMap, HashMap, HashSet};
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use serde_json::{Map, Value, json};

use crate::geom::Rect;
use crate::interp::Trace;
use crate::pdf::Document;
use crate::render::{self, RenderedImage};
use crate::vision::{ImageView, LayoutModel};

use super::assets;
use super::errors::{BridgeError, EngineError};
use super::protocol::{EV_PROGRESS, Emit};

/// Render DPI for DocLayout-YOLO and RapidOCR inputs (`own_engine.RENDER_DPI`).
pub const RENDER_DPI: f32 = 150.0;
/// Overlap threshold for assigning a line to a layout box (`own_engine.BOX_OVERLAP`).
pub const BOX_OVERLAP: f32 = 0.5;

/// Quantized glyph key `(round(x * 10), round(y * 10), char)` matching Python's `(round(x, 1), round(y, 1), ch)`.
/// Uses banker's rounding (round-half-to-even) via `round_tenth_i32` for exact parity with Python `round(v, 1)`.
pub type GlyphKey = (i32, i32, char);

/// Round `v` to 1 decimal place using IEEE 754 round-half-to-even (matching Python `round(v, 1)`),
/// returned as an exact integer in tenths (`(v * 10.0).round_ties_even() as i32`).
#[inline]
pub fn round_tenth_i32(v: f32) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    ((v as f64) * 10.0).round_ties_even() as i32
}

/// Rect helper: area (`0.0` if degenerate or inverted).
#[inline]
pub fn rect_area(r: Rect) -> f32 {
    let w = r[2] - r[0];
    let h = r[3] - r[1];
    if w > 0.0 && h > 0.0 { w * h } else { 0.0 }
}

/// Rect helper: intersection (`[0,0,0,0]` if disjoint).
#[inline]
pub fn rect_intersect(a: Rect, b: Rect) -> Rect {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = a[2].min(b[2]);
    let y1 = a[3].min(b[3]);
    if x1 > x0 && y1 > y0 {
        [x0, y0, x1, y1]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    }
}

/// Rect helper: union of two non-empty rects.
#[inline]
pub fn rect_union(a: Rect, b: Rect) -> Rect {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

/// Rect helper: true if `a` and `b` have strictly positive overlap in both X and Y (matching `pymupdf.Rect.intersects`).
#[inline]
pub fn rect_intersects(a: Rect, b: Rect) -> bool {
    a[0].max(b[0]) < a[2].min(b[2]) && a[1].max(b[1]) < a[3].min(b[3])
}

/// Rect helper: true if `outer` contains `inner` (matching `pymupdf.Rect.contains(rect)`).
#[inline]
pub fn rect_contains_rect(outer: Rect, inner: Rect) -> bool {
    outer[0] <= inner[0] && outer[1] <= inner[1] && outer[2] >= inner[2] && outer[3] >= inner[3]
}

/// Rect helper: true if `r` contains `(x, y)` (half-open on right/bottom, matching `point in pymupdf.Rect`).
#[inline]
pub fn rect_contains_point(r: Rect, x: f32, y: f32) -> bool {
    r[0] <= x && x < r[2] && r[1] <= y && y < r[3]
}

/// Whether at least `BOX_OVERLAP` (0.5) of `rect` lies inside `box_rect` (`own_engine.inside`).
#[inline]
pub fn inside(rect: Rect, box_rect: Rect) -> bool {
    let denom = rect_area(rect);
    let denom = if denom > 0.0 { denom } else { 1.0 };
    rect_area(rect_intersect(rect, box_rect)) / denom >= BOX_OVERLAP
}

/// Median of a non-empty `f32` slice (matching Python `statistics.median`).
pub fn median_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

/// Median of a non-empty `f64` slice (matching Python `statistics.median`).
pub fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

// ============================================================================
// GlyphOrder (matching `own_engine.GlyphOrder`)
// ============================================================================

/// A page's glyphs in the order the content rewriter encounters them (`pdf::redact::erase_glyphs`).
#[derive(Debug, Clone)]
pub struct GlyphOrder {
    /// Each glyph's first Unicode code point (`0` for none).
    pub codes: Vec<u32>,
    /// Lookup by `(round_x10, round_y10, char)`.
    pub numbers: HashMap<GlyphKey, usize>,
    /// Lookup by `(round_x10, round_y10)` alone (fallback when ActualText/ligature renames a char).
    pub places: HashMap<(i32, i32), Vec<usize>>,
}

impl GlyphOrder {
    /// Builds `GlyphOrder` directly from an `interp::Trace`, deduplicating fill+stroke pairs
    /// and folding multi-codepoint ligature continuations (`gid < 0`) into their base glyph.
    pub fn of_trace(trace: &Trace) -> Self {
        // In our Rust Tracer, each glyph in `trace.glyphs` already represents one content-stream
        // glyph invocation (fill+stroke `Tr 2` is a single entry in `trace.glyphs`, and ligatures
        // carry all code points in `g.chars`). Match `texttrace_to_json` / `GlyphOrder.of` exactly:
        let mut codes: Vec<u32> = Vec::with_capacity(trace.glyphs.len());
        let mut numbers: HashMap<GlyphKey, usize> = HashMap::new();
        let mut places: HashMap<(i32, i32), Vec<usize>> = HashMap::new();

        for g in &trace.glyphs {
            let idx = codes.len();
            codes.push(g.code);
            let place = (round_tenth_i32(g.x as f32), round_tenth_i32(g.y as f32));
            let entry = places.entry(place).or_default();
            if !entry.contains(&idx) {
                entry.push(idx);
            }
            for &code in std::iter::once(&g.code).chain(g.extra.iter()) {
                if code > 0 && code < 0x11_0000 {
                    if let Some(ch) = char::from_u32(code) {
                        numbers.entry((place.0, place.1, ch)).or_insert(idx);
                    }
                }
            }
        }

        Self {
            codes,
            numbers,
            places,
        }
    }

    /// Resolves a set of rawdict character keys into `(found_glyph_indices, missing_keys)`.
    pub fn find(&self, keys: &HashSet<GlyphKey>) -> (HashSet<usize>, HashSet<GlyphKey>) {
        let mut found = HashSet::new();
        let mut missing = HashSet::new();
        for &key in keys {
            let mut num = self.numbers.get(&key).copied();
            if num.is_none() {
                if let Some(at) = self.places.get(&(key.0, key.1)) {
                    if at.len() == 1 {
                        num = Some(at[0]);
                    }
                }
            }
            if let Some(n) = num {
                found.insert(n);
            } else {
                missing.insert(key);
            }
        }
        (found, missing)
    }
}

// ============================================================================
// Progress, Group, Revision, TranslatableItem & ChunkDriver
// ============================================================================

/// Emits chunk-level `progress` events matching `own_engine.Progress`.
#[derive(Clone)]
pub struct Progress {
    send: Emit,
    stages: &'static [(&'static str, f64)],
}

impl Progress {
    pub fn new(send: Emit, stages: &'static [(&'static str, f64)]) -> Self {
        Self { send, stages }
    }

    pub fn report(&self, stage: usize, current: usize, total: usize) {
        let (name, share) = self.stages[stage];
        let done: f64 = self.stages[..stage].iter().map(|(_, w)| *w).sum();
        let fraction = if total > 0 {
            current as f64 / total as f64
        } else {
            1.0
        };
        let stage_progress = (fraction * 10000.0).round() / 100.0;
        let overall_progress = ((done + share * fraction) * 100.0).round() / 100.0;
        (self.send)(json!({
            "ev": EV_PROGRESS,
            "phase": "update",
            "stage": name,
            "stage_progress": stage_progress,
            "overall_progress": overall_progress,
            "stage_current": current,
            "stage_total": total,
            "part_index": 0,
            "total_parts": 1,
        }));
    }
}

/// Targeted page revision specification (`own_engine.Revision`).
#[derive(Debug, Clone, Default)]
pub struct Revision {
    /// Paragraph index -> reader's note (re-asked alone, bypassing cache).
    pub notes: HashMap<usize, String>,
    /// Boxed regions `(rect, note)` on the upright page to OCR and translate.
    pub regions: Vec<(Rect, String)>,
    /// Kept `(source_text, translation)` from the previous run for unchanged paragraphs.
    pub kept: Vec<(String, Option<String>)>,
    /// Populated by the engine: how many OCR paragraphs were read in `regions`.
    pub read: usize,
}

/// One chunk of pages handled by a single engine (`"native"` or `"ocr"`), saved to `target`.
#[derive(Debug, Clone)]
pub struct Group {
    pub engine: String,
    pub pages: Vec<usize>,
    pub target: PathBuf,
    pub context: Map<String, Value>,
    pub reused: Option<Map<String, Value>>,
    pub revision: HashMap<usize, Revision>,
}

/// Translation payload item passed between an engine's `ChunkDriver` and `own_engine::run_groups`.
#[derive(Debug, Clone)]
pub struct TranslatableItem {
    pub text: String,
    pub styled: String,
    pub translation: Option<String>,
    pub note: String,
    pub limit: usize,
    pub continues: bool,
}

/// Chunk execution statistics returned when a `ChunkDriver` finishes rendering a `Group`.
#[derive(Clone, Default)]
pub struct ChunkStats {
    pub extra: Map<String, Value>,
    pub kept: HashMap<usize, HashSet<String>>,
    pub missed: HashMap<usize, Vec<String>>,
    pub unplaced: HashMap<usize, HashSet<String>>,
    pub region_read: Option<usize>,
    /// In-memory dual PDF built for this chunk (reused directly by `merge_pages` without disk reload).
    pub doc: Option<Arc<Document>>,
}

impl std::fmt::Debug for ChunkStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChunkStats")
            .field("extra", &self.extra)
            .field("kept", &self.kept)
            .field("missed", &self.missed)
            .field("unplaced", &self.unplaced)
            .field("region_read", &self.region_read)
            .field("has_doc", &self.doc.is_some())
            .finish()
    }
}

/// Result of calling `ChunkDriver::finish_pass` after all current-wave translations return.
pub enum FinishStep {
    /// Need one more translation wave (e.g., `text_engine` shorter translations) before rendering.
    AskMore(Vec<TranslatableItem>),
    /// Chunk rendered and saved to `group.target`.
    Done(ChunkStats),
}

/// State-machine equivalent of Python's generator-based `Opener` (`own_engine.Opener`).
/// Replaces Python `yield` cleanly without coroutines:
/// 1. `read_next_page()` is called once per page in `group.pages`, returning items to translate.
/// 2. Optionally `on_page_ready()` fires as soon as one page's wave-0 items finish, emitting
///    early wave-1 shorter-translation requests that overlap with later pages' wave-0 requests.
/// 3. `apply_translations()` delivers translations back as they complete.
/// 4. `finish_pass()` lays out pages; may return `FinishStep::AskMore(shorter)` once, then `FinishStep::Done`.
pub trait ChunkDriver: Send {
    fn stages(&self) -> &'static [(&'static str, f64)];
    fn read_next_page(&mut self) -> Result<Vec<TranslatableItem>, BridgeError>;
    fn apply_translations(&mut self, wave: usize, translations: &[Option<String>]);
    fn finish_pass(
        &mut self,
        wave: usize,
        cancel: &std::sync::atomic::AtomicBool,
        progress: &Progress,
    ) -> Result<FinishStep, BridgeError>;

    /// Optional per-page hook invoked as soon as all wave-0 translations of `page_idx` arrive.
    /// Returns early wave-1 shorter-translation items to overlap with subsequent pages' wave-0.
    fn on_page_ready(
        &mut self,
        _page_idx: usize,
        _translations: &[Option<String>],
    ) -> Result<Vec<TranslatableItem>, BridgeError> {
        Ok(Vec::new())
    }

    /// Delivers one settled early wave-1 translation returned by [`ChunkDriver::on_page_ready`].
    fn apply_early_wave1(&mut self, _slot: usize, _translation: Option<String>) {}
}

// ============================================================================
// Bounded Ordered Page Prefetcher
// ============================================================================

struct PrefetchState<R> {
    next_deliver: usize,
    ready: BTreeMap<usize, Result<R, BridgeError>>,
    active_workers: usize,
    stop: bool,
}

/// Bounded multi-worker lookahead prefetcher that runs `work(0..total)` concurrently in the
/// background while capping in-flight + buffered pages to `max_ahead` and delivering results in
/// strict ascending index order. Dropping stops and joins all worker threads cleanly.
pub struct BoundedPrefetcher<R: Send + 'static> {
    total: usize,
    state: Arc<(Mutex<PrefetchState<R>>, Condvar)>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl<R: Send + 'static> BoundedPrefetcher<R> {
    pub fn spawn<F>(total: usize, max_workers: usize, max_ahead: usize, work: F) -> Self
    where
        F: Fn(usize) -> Result<R, BridgeError> + Send + Sync + 'static,
    {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(max_workers.max(1))
            .min(total.max(1));
        let window = max_ahead.max(workers);
        let state = Arc::new((
            Mutex::new(PrefetchState {
                next_deliver: 0,
                ready: BTreeMap::new(),
                active_workers: if total == 0 { 0 } else { workers },
                stop: false,
            }),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(workers);
        if total > 0 {
            let next_idx = Arc::new(AtomicUsize::new(0));
            let work = Arc::new(work);
            for wid in 0..workers {
                let state_bg = Arc::clone(&state);
                let next_bg = Arc::clone(&next_idx);
                let work_bg = Arc::clone(&work);
                let handle = std::thread::Builder::new()
                    .name(format!("prefetch-{wid}"))
                    .spawn(move || {
                        let (lock, cv) = &*state_bg;
                        loop {
                            let idx = next_bg.fetch_add(1, Ordering::Relaxed);
                            if idx >= total {
                                break;
                            }
                            {
                                let mut guard =
                                    lock.lock().unwrap_or_else(|p| p.into_inner());
                                while !guard.stop && idx >= guard.next_deliver + window {
                                    guard = cv.wait(guard).unwrap_or_else(|p| p.into_inner());
                                }
                                if guard.stop {
                                    break;
                                }
                            }
                            let res = match std::panic::catch_unwind(AssertUnwindSafe(|| {
                                work_bg(idx)
                            })) {
                                Ok(r) => r,
                                Err(_) => Err(BridgeError::Engine(EngineError::new(
                                    "RuntimeError",
                                    "page prefetch worker panicked",
                                ))),
                            };
                            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                            if res.is_err() {
                                guard.stop = true;
                            }
                            guard.ready.insert(idx, res);
                            cv.notify_all();
                        }
                        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                        guard.active_workers = guard.active_workers.saturating_sub(1);
                        cv.notify_all();
                    })
                    .expect("spawn prefetch worker");
                handles.push(handle);
            }
        }
        Self {
            total,
            state,
            handles,
        }
    }

    /// Returns the next page result in strict `0..total` order, advancing the prefetch window.
    pub fn next(&mut self) -> Option<Result<R, BridgeError>> {
        let (lock, cv) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        if guard.next_deliver >= self.total {
            return None;
        }
        loop {
            let target = guard.next_deliver;
            if let Some(res) = guard.ready.remove(&target) {
                guard.next_deliver += 1;
                cv.notify_all();
                return Some(res);
            }
            if guard.active_workers == 0 {
                let err_key = guard
                    .ready
                    .iter()
                    .find_map(|(&k, v)| v.is_err().then_some(k));
                if let Some(k) = err_key {
                    guard.next_deliver = self.total;
                    return guard.ready.remove(&k);
                }
                return None;
            }
            guard = cv.wait(guard).unwrap_or_else(|p| p.into_inner());
        }
    }
}

impl<R: Send + 'static> Drop for BoundedPrefetcher<R> {
    fn drop(&mut self) {
        let (lock, cv) = &*self.state;
        {
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.stop = true;
            cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

// ============================================================================
// Shared OCR Types (used by both `ocr_engine` and `text_engine`)
// ============================================================================

/// `(background_rgb, ink_rgb)` in `0.0..=1.0`.
pub type Palette = ([f32; 3], [f32; 3]);

/// One OCR line in displayed-page coordinates (`ocr_engine.Line`).
#[derive(Debug, Clone)]
pub struct OcrLine {
    pub rect: Rect,
    pub text: String,
    pub sure: bool,
}

/// One grouped OCR paragraph (`ocr_engine.Paragraph`).
#[derive(Debug, Clone)]
pub struct OcrParagraph {
    pub lines: Vec<OcrLine>,
    pub label: String,
    pub translation: Option<String>,
    pub note: String,
}

impl OcrParagraph {
    pub fn rect(&self) -> Rect {
        let mut r = self.lines[0].rect;
        for line in &self.lines[1..] {
            r = rect_union(r, line.rect);
        }
        r
    }

    pub fn text(&self) -> String {
        let mut joined = String::new();
        for line in &self.lines {
            let t = line.text.trim();
            if joined.is_empty() {
                joined.push_str(t);
            } else if joined.ends_with('-')
                && t.chars().next().is_some_and(|c| c.is_lowercase())
            {
                joined.pop();
                joined.push_str(t);
            } else {
                joined.push(' ');
                joined.push_str(t);
            }
        }
        joined
    }

    pub fn line_height(&self) -> f32 {
        let heights: Vec<f32> = self.lines.iter().map(|l| l.rect[3] - l.rect[1]).collect();
        median_f32(&heights)
    }

    pub fn to_translatable(&self) -> TranslatableItem {
        let text = self.text();
        TranslatableItem {
            styled: text.clone(),
            text,
            translation: self.translation.clone(),
            note: self.note.clone(),
            limit: 0,
            continues: false,
        }
    }
}

/// OCR analysis of one page or one text page's embedded figures (`ocr_engine._Page`).
#[derive(Debug, Clone)]
pub struct OcrPage {
    pub number: usize,
    pub lines: Vec<OcrLine>,
    pub paragraphs: Vec<OcrParagraph>,
    pub palettes: Vec<Palette>,
    /// Skipped formula / display-equation boxes that neighboring translations must not overpaint.
    pub obstacles: Vec<Rect>,
}

// ============================================================================
// Shared Vision Singletons & Raster Helpers (`ort_dylib_path`, `layout_model`)
// ============================================================================

/// Locates the ONNX Runtime shared library for `ort` dynamic loading:
/// 1. `PDF2ZH_ORT_DYLIB` env var
/// 2. Sibling `libonnxruntime*.dylib` / `onnxruntime.dll` next to the current executable (`bin/` or `../lib/` or `..`)
/// 3. Fallback `None` (let `ort` / OS loader resolve standard search paths)
pub fn ort_dylib_path() -> Option<PathBuf> {
    if let Some(env) = std::env::var_os("PDF2ZH_ORT_DYLIB").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut dirs = Vec::new();
    if let Ok(raw_exe) = std::env::current_exe() {
        let exe = std::fs::canonicalize(&raw_exe).unwrap_or(raw_exe);
        if let Some(exe_dir) = exe.parent() {
            dirs.push(exe_dir.to_path_buf());
            dirs.push(exe_dir.join("resources").join("engine").join("bin"));
            if let Some(parent) = exe_dir.parent() {
                dirs.push(parent.join("lib"));
                dirs.push(parent.join("Resources").join("engine").join("bin"));
                dirs.push(parent.to_path_buf());
            }
        }
    }
    // Dev checkout fallback (debug builds only): check `.venv` / `.lockwork/venv` onnxruntime capi if present.
    #[cfg(debug_assertions)]
    if let Ok(cwd) = std::env::current_dir() {
        for base in [cwd.as_path(), cwd.parent().unwrap_or(cwd.as_path())] {
            for venv in [".venv", ".lockwork/venv"] {
                #[cfg(target_os = "macos")]
                dirs.push(base.join(venv).join("lib/python3.12/site-packages/onnxruntime/capi"));
                #[cfg(target_os = "windows")]
                dirs.push(base.join(venv).join("Lib/site-packages/onnxruntime/capi"));
                #[cfg(all(unix, not(target_os = "macos")))]
                dirs.push(base.join(venv).join("lib/python3.12/site-packages/onnxruntime/capi"));
            }
        }
    }

    for dir in dirs {
        if let Some(found) = find_ort_in_dir(&dir) {
            return Some(found);
        }
    }
    None
}

fn find_ort_in_dir(dir: &Path) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        let exact = dir.join("libonnxruntime.dylib");
        if exact.is_file() {
            return Some(exact);
        }
        let mut matches: Vec<PathBuf> = std::fs::read_dir(dir)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("libonnxruntime.") && n.ends_with(".dylib"))
            })
            .collect();
        matches.sort();
        matches.pop()
    }
    #[cfg(target_os = "windows")]
    {
        let dll = dir.join("onnxruntime.dll");
        if dll.is_file() {
            return Some(dll);
        }
        None
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let exact = dir.join("libonnxruntime.so");
        if exact.is_file() {
            return Some(exact);
        }
        let mut matches: Vec<PathBuf> = std::fs::read_dir(dir)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("libonnxruntime.so."))
            })
            .collect();
        matches.sort();
        matches.pop()
    }
}

static LAYOUT_MODEL: OnceLock<Mutex<Option<Arc<LayoutModel>>>> = OnceLock::new();

/// Returns the process-wide cached DocLayout-YOLO `LayoutModel`.
pub fn layout_model() -> Result<Arc<LayoutModel>, BridgeError> {
    let lock = LAYOUT_MODEL.get_or_init(|| Mutex::new(None));
    let mut guard = lock
        .lock()
        .map_err(|_| BridgeError::Engine(EngineError::new("RuntimeError", "layout model lock poisoned")))?;
    if let Some(model) = guard.as_ref() {
        return Ok(Arc::clone(model));
    }
    let model_path = assets::model_path();
    if !model_path.is_file() {
        return Err(BridgeError::Engine(EngineError::new(
            "AssetMissing",
            format!("layout model not found: {}", model_path.display()),
        )));
    }
    let dylib = ort_dylib_path();
    let model = Arc::new(LayoutModel::load(&model_path, dylib.as_deref())?);
    if let Some(reason) = model.fallback_reason() {
        eprintln!(
            "WARNING layout model fell back to {}: {reason}",
            model.provider()
        );
    }
    *guard = Some(Arc::clone(&model));
    Ok(model)
}

/// Drops the process-wide cached DocLayout-YOLO session cleanly before process exit.
pub fn shutdown() {
    if let Some(lock) = LAYOUT_MODEL.get()
        && let Ok(mut guard) = lock.lock()
    {
        *guard = None;
    }
}

/// Renders 0-based `page_index` at `RENDER_DPI` (150 DPI) and returns `(RenderedImage, points_per_pixel)`.
pub fn render_for_vision(
    doc: &Document,
    page_index: usize,
    page_width_pts: f32,
) -> Result<(RenderedImage, f32), BridgeError> {
    render_for_vision_at_dpi(doc, page_index, page_width_pts, RENDER_DPI)
}

/// Renders 0-based `page_index` at an explicit `dpi` and returns `(RenderedImage, points_per_pixel)`.
pub fn render_for_vision_at_dpi(
    doc: &Document,
    page_index: usize,
    page_width_pts: f32,
    dpi: f32,
) -> Result<(RenderedImage, f32), BridgeError> {
    let img = render::render_page_rgb(doc, page_index, dpi, None)?;
    let scale = page_width_pts / (img.width.max(1) as f32);
    Ok((img, scale))
}

/// Runs DocLayout-YOLO on an RGB image and scales detections into PDF points `(label, conf, rect)`.
pub fn layout_boxes(image: &RenderedImage, scale: f32) -> Result<Vec<(String, f32, Rect)>, BridgeError> {
    let model = layout_model()?;
    let view = ImageView::new(&image.rgb, image.width as usize, image.height as usize)?;
    let boxes = model.predict(view, 0.25)?;
    Ok(boxes
        .into_iter()
        .map(|b| {
            (
                b.label,
                b.conf,
                [
                    b.xyxy[0] * scale,
                    b.xyxy[1] * scale,
                    b.xyxy[2] * scale,
                    b.xyxy[3] * scale,
                ],
            )
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_tenth_uses_bankers_rounding() {
        assert_eq!(round_tenth_i32(1.25), 12);
        assert_eq!(round_tenth_i32(1.75), 18);
        assert_eq!(round_tenth_i32(0.0), 0);
        assert_eq!(round_tenth_i32(10.04), 100);
    }

    #[test]
    fn inside_overlap_threshold() {
        let r = [0.0, 0.0, 10.0, 10.0];
        let half = [5.0, 0.0, 15.0, 10.0];
        let less = [5.1, 0.0, 15.0, 10.0];
        assert!(inside(r, half));
        assert!(!inside(r, less));
    }

    #[test]
    fn median_odd_and_even() {
        assert_eq!(median_f32(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median_f32(&[1.0, 2.0, 3.0, 4.0]), 2.5);
    }

    #[test]
    fn bounded_prefetcher_delivers_in_order_respects_window_and_propagates_errors() {
        let max_seen = Arc::new(AtomicUsize::new(0));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let m = Arc::clone(&max_seen);
        let f = Arc::clone(&in_flight);
        let mut pf = BoundedPrefetcher::spawn(8, 3, 3, move |idx| {
            let cur = f.fetch_add(1, Ordering::SeqCst) + 1;
            m.fetch_max(cur, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(((8 - idx) * 2) as u64));
            f.fetch_sub(1, Ordering::SeqCst);
            Ok(idx * 10)
        });
        let mut out = Vec::new();
        while let Some(res) = pf.next() {
            out.push(res.unwrap());
        }
        assert_eq!(out, vec![0, 10, 20, 30, 40, 50, 60, 70]);
        assert!(max_seen.load(Ordering::SeqCst) <= 3);

        // Early error stops remaining work without deadlocking.
        let mut pf_err = BoundedPrefetcher::spawn(6, 2, 2, |idx| {
            if idx == 1 {
                Err(BridgeError::Value("boom".to_string()))
            } else {
                Ok(idx)
            }
        });
        let mut saw_err = false;
        while let Some(res) = pf_err.next() {
            if res.is_err() {
                saw_err = true;
                break;
            }
        }
        assert!(saw_err);
    }
}
