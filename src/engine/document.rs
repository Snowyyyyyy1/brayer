//! [INPUT]: depends on `crate::geom::Rect` and `crate::engine::{config, errors, ocr_engine, own_engine, pdf_ops, protocol, review, shared, text_engine, translator}`
//! [OUTPUT]: exports `Options`, `Outcome`, `Verdict`, `judge`, `sha256_short`, `output_key`, `route_pages`, `run_document`, `revise_page`, and `page_paragraphs`
//! [POS]: top-level chunked translation orchestration, two-layer quality gate with LLM review and repair rounds, single-page targeted revision, and paragraph inspection inside `engine/`, replacing `engine-bridge/pdf2zh_bridge/document.py`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime};

use serde_json::{Map, Value, json};

use crate::engine::config::{self, Settings};
use crate::engine::errors::{BridgeError, EngineError, QualityGateError, expand_user};
use crate::engine::ocr_engine::{self, OcrChunkDriver};
use crate::engine::own_engine::{self, Brief, ChunkRunResult, Sessions};
use crate::engine::pdf_ops::{self, Pages};
use crate::engine::protocol::{EV_CHECK, EV_REPAIR, Emit};
use crate::engine::review;
use crate::engine::shared::{ChunkDriver, Group, Revision, rect_area, rect_intersect};
use crate::engine::text_engine::{self, TextChunkDriver};
use crate::engine::translator::TranslatorBackend;
use crate::geom::Rect;
use crate::pdf::Document;

pub use crate::engine::config::output_key;
pub use crate::engine::pdf_ops::{Verdict, judge, route_pages, sha256_short};

// ============================================================================
// Public Options & Outcome
// ============================================================================

/// Minimum requested page count before spending an extra LLM round-trip on a document brief.
const BRIEF_MIN_PAGES: usize = 10;

/// Options controlling chunking, caching, and the quality gate for a document run.
#[derive(Debug, Clone)]
pub struct Options {
    pub chunk: usize,
    pub repair_rounds: usize,
    pub max_bad_ratio: f64,
    pub ignore_cache: bool,
    pub resume: bool,
    pub pages: Option<String>,
    pub output_dir: Option<PathBuf>,
    pub quality_gate: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            chunk: 10,
            repair_rounds: 3,
            max_bad_ratio: pdf_ops::MAX_BAD_RATIO,
            ignore_cache: false,
            resume: true,
            pages: None,
            output_dir: None,
            quality_gate: true,
        }
    }
}

/// Completed document translation or single-page revision deliverable and JSON report.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub deliverable: PathBuf,
    pub report: Value,
}

/// Validated revision target (`{"paragraph": n}` or `{"region": [x0, y0, x1, y1]}`).
#[derive(Debug, Clone, PartialEq)]
enum ReviseTarget {
    None,
    Paragraph(usize),
    Region(Rect),
}

// ============================================================================
// Path, Rounding & Atomic File Helpers
// ============================================================================

/// Resolves `path` to an absolute path without requiring it to exist on disk
/// (matching Python's `Path.absolute()`).
pub fn absolute_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    }
}

fn round2(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 100.0).round() / 100.0
}

fn round4(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 10_000.0).round() / 10_000.0
}

/// Atomically publishes `src` to `dst` via `<dst>.partial` + rename.
fn atomic_copy(src: &Path, dst: &Path) -> Result<(), BridgeError> {
    if let Some(parent) = dst.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let name = dst
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| BridgeError::Value(format!("invalid target path: {}", dst.display())))?;
    let staging = dst.with_file_name(format!("{name}.partial"));
    if let Err(err) = fs::copy(src, &staging) {
        let _ = fs::remove_file(&staging);
        return Err(err.into());
    }
    if let Err(err) = fs::rename(&staging, dst) {
        let _ = fs::remove_file(&staging);
        return Err(err.into());
    }
    Ok(())
}

/// Formats JSON with 1-space indentation matching `json.dumps(..., ensure_ascii=False, indent=1)`.
fn format_json_indent_one(value: &Value) -> Result<String, BridgeError> {
    let formatter = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, formatter);
    serde::Serialize::serialize(value, &mut ser)
        .map_err(|e| BridgeError::Engine(EngineError::new("JsonError", e.to_string())))?;
    String::from_utf8(buf)
        .map_err(|e| BridgeError::Engine(EngineError::new("Utf8Error", e.to_string())))
}

fn pdf_stem(path: &Path) -> &str {
    path.file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("document")
}

// ============================================================================
// Chunked Document Translation & Quality Gate (`run_document`)
// ============================================================================

/// Internal seam allowing unit tests to drive the full quality-gate state machine
/// (repairs, stall detection, cache bypass, model review, refusal) without network I/O.
trait DocumentBackend {
    fn set_source_doc(&mut self, _doc: Arc<Document>) {}
    fn set_code_fonts(&mut self, _code_fonts: HashMap<String, bool>) {}

    fn run_pass(
        &mut self,
        sessions: &Sessions,
        settings: &Settings,
        source: &Path,
        groups: &[Group],
        ignore_cache: bool,
        cancel: &AtomicBool,
        emit: &Emit,
    ) -> Result<Vec<ChunkRunResult>, BridgeError>;

    fn review_suspects(
        &mut self,
        sessions: &Sessions,
        settings: &Settings,
        items: &[review::Item],
        context: &HashMap<usize, String>,
        ignore_cache: bool,
        cancel: &AtomicBool,
    ) -> HashMap<usize, String>;
}

struct LiveBackend {
    source_doc: Option<Arc<Document>>,
    code_fonts: Option<HashMap<String, bool>>,
}

impl LiveBackend {
    fn new() -> Self {
        Self {
            source_doc: None,
            code_fonts: None,
        }
    }
}

impl DocumentBackend for LiveBackend {
    fn set_source_doc(&mut self, doc: Arc<Document>) {
        self.source_doc = Some(doc);
    }

    fn set_code_fonts(&mut self, code_fonts: HashMap<String, bool>) {
        self.code_fonts = Some(code_fonts);
    }

    fn run_pass(
        &mut self,
        sessions: &Sessions,
        settings: &Settings,
        source: &Path,
        groups: &[Group],
        ignore_cache: bool,
        cancel: &AtomicBool,
        emit: &Emit,
    ) -> Result<Vec<ChunkRunResult>, BridgeError> {
        if groups.is_empty() {
            return Ok(Vec::new());
        }
        let need_native = groups
            .iter()
            .any(|g| g.reused.is_none() && g.engine == "native");
        if groups.iter().any(|g| g.reused.is_none()) {
            sessions.warm();
        }
        let shared_doc = match self.source_doc.as_ref() {
            Some(doc) => Arc::clone(doc),
            None => {
                let doc = pdf_ops::load_shared_doc(source)?;
                self.source_doc = Some(Arc::clone(&doc));
                doc
            }
        };
        let code_fonts = if need_native {
            match self.code_fonts.as_ref() {
                Some(cf) => Some(cf.clone()),
                None => {
                    let cf = pdf_ops::code_fonts_for_doc(source, &shared_doc)?;
                    self.code_fonts = Some(cf.clone());
                    Some(cf)
                }
            }
        } else {
            None
        };
        let mut make_driver = |group: &Group| -> Result<Box<dyn ChunkDriver>, BridgeError> {
            match group.engine.as_str() {
                "ocr" => Ok(Box::new(OcrChunkDriver::from_shared_doc(
                    settings,
                    Arc::clone(&shared_doc),
                    group.clone(),
                )?)),
                "native" => {
                    let code = code_fonts
                        .clone()
                        .unwrap_or_default();
                    Ok(Box::new(TextChunkDriver::from_shared_doc(
                        settings,
                        Arc::clone(&shared_doc),
                        code,
                        group.clone(),
                    )?))
                }
                other => Err(BridgeError::Value(format!("unknown chunk engine: {other}"))),
            }
        };
        own_engine::run_groups(sessions, groups, &mut make_driver, ignore_cache, cancel, emit)
    }

    fn review_suspects(
        &mut self,
        sessions: &Sessions,
        settings: &Settings,
        items: &[review::Item],
        context: &HashMap<usize, String>,
        ignore_cache: bool,
        cancel: &AtomicBool,
    ) -> HashMap<usize, String> {
        if cancel.load(Ordering::Relaxed) {
            return HashMap::new();
        }
        let session = sessions.session();
        let translator: Option<Arc<dyn TranslatorBackend>> = session
            .as_ref()
            .map(|s| Arc::clone(&s.translator))
            .or_else(|| own_engine::open_translator(settings, ignore_cache).ok().map(|(t, _)| t));
        let Some(tr) = translator else {
            return HashMap::new();
        };
        let restore_stop = session
            .as_ref()
            .map(|s| Arc::clone(&s.job_stop))
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));

        // Bridge the borrowed job `cancel` flag onto a live `Arc<AtomicBool>` while `review`
        // runs so mid-review cancellation aborts the in-flight HTTP call promptly.
        let live_cancel = Arc::new(AtomicBool::new(cancel.load(Ordering::Relaxed)));
        tr.set_cancel(Arc::clone(&live_cancel));
        let done = AtomicBool::new(false);
        let result = std::thread::scope(|scope| {
            let live_ref = Arc::clone(&live_cancel);
            let restore_ref = Arc::clone(&restore_stop);
            let done_ref = &done;
            let watcher = scope.spawn(move || {
                while !done_ref.load(Ordering::Relaxed) {
                    if cancel.load(Ordering::Relaxed) {
                        live_ref.store(true, Ordering::Relaxed);
                        restore_ref.store(true, Ordering::Relaxed);
                        break;
                    }
                    std::thread::park_timeout(std::time::Duration::from_millis(20));
                }
            });
            let out = review::review(tr.as_ref(), items, context, ignore_cache);
            done.store(true, Ordering::Relaxed);
            watcher.thread().unpark();
            let _ = watcher.join();
            out
        });
        if cancel.load(Ordering::Relaxed) {
            restore_stop.store(true, Ordering::Relaxed);
        }
        tr.set_cancel(restore_stop);
        result
    }
}

/// Translates `pdf` in routed chunks, runs the two-layer quality gate with LLM review and
/// targeted repair rounds, and publishes the accepted bilingual deliverable atomically.
pub fn run_document(
    pdf: &Path,
    settings: &Settings,
    work_dir: &Path,
    options: &Options,
    emit: &Emit,
    cancel: &AtomicBool,
) -> Result<Outcome, BridgeError> {
    let mut backend = LiveBackend::new();
    run_document_with_backend(pdf, settings, work_dir, options, emit, cancel, &mut backend)
}

fn run_document_with_backend(
    pdf: &Path,
    settings: &Settings,
    work_dir: &Path,
    options: &Options,
    emit: &Emit,
    cancel: &AtomicBool,
    backend: &mut dyn DocumentBackend,
) -> Result<Outcome, BridgeError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(BridgeError::Cancelled);
    }
    if !options.max_bad_ratio.is_finite() {
        return Err(BridgeError::Value(format!(
            "max_bad_ratio must be finite, got {}",
            options.max_bad_ratio
        )));
    }

    let pdf = absolute_path(&expand_user(pdf));
    if !pdf.exists() {
        return Err(BridgeError::FileNotFound(format!(
            "input PDF not found: {}",
            pdf.display()
        )));
    }

    let lang_out = &settings.translation.lang_out;
    if options.quality_gate && !pdf_ops::GATE_LANGUAGES.contains(&lang_out.as_str()) {
        return Err(BridgeError::Engine(EngineError::new(
            "UnsupportedTargetError",
            format!(
                "查漏校验只能判定中文译文（{}），当前目标语言是 {lang_out}；要翻成其他语言，请关闭查漏校验",
                pdf_ops::GATE_LANGUAGES.join(" / ")
            ),
        )));
    }

    let started = Instant::now();
    let stem = pdf_stem(&pdf).to_string();
    let hash = pdf_ops::sha256_short(&pdf)?;
    let key = config::output_key(settings);
    let run_dir = work_dir.join(format!("{stem}-{hash}-{key}"));
    fs::create_dir_all(&run_dir)?;
    let dest_dir = options
        .output_dir
        .as_ref()
        .map(|p| absolute_path(&expand_user(p)))
        .unwrap_or_else(|| run_dir.clone());
    fs::create_dir_all(&dest_dir)?;

    let (source, source_doc, prescan) =
        pdf_ops::upright_copy_or_load_with_prescan(&pdf, &run_dir.join("upright.pdf"))?;
    let total = source_doc.get_pages().len();
    backend.set_source_doc(Arc::clone(&source_doc));
    backend.set_code_fonts(prescan.code_fonts);
    let source_stem = pdf_stem(&source).to_string();

    let wanted: Vec<usize> = if let Some(ref spec) = options.pages
        && !spec.is_empty()
    {
        let parsed = pdf_ops::parse_pages(spec, total)?;
        if parsed.is_empty() {
            return Err(BridgeError::Value(format!(
                "--pages {spec:?} selects no page of a {total}-page document"
            )));
        }
        parsed
    } else {
        (1..=total).collect()
    };

    let own: HashMap<usize, String> = wanted
        .iter()
        .map(|&p| {
            let engine = if prescan.image_pages.contains(&p) {
                "ocr"
            } else {
                "native"
            };
            (p, engine.to_string())
        })
        .collect();
    let chunk_size = if options.pages.as_deref().is_some_and(|s| !s.is_empty()) {
        0
    } else {
        options.chunk.max(1)
    };
    let chunks = pdf_ops::chunk_pages(&wanted, &own, chunk_size);

    let mut sessions = Sessions::new(settings.clone(), options.ignore_cache, "");
    let mut kept: HashMap<usize, HashSet<String>> = HashMap::new();
    let mut missed: HashMap<usize, Vec<String>> = HashMap::new();
    let mut unplaced: HashMap<usize, HashSet<String>> = HashMap::new();

    let mut piece_of_page: HashMap<usize, PathBuf> = HashMap::new();
    let mut in_memory_docs: HashMap<PathBuf, Arc<Document>> = HashMap::new();
    in_memory_docs.insert(source.clone(), Arc::clone(&source_doc));
    let mut chunk_report: Vec<Value> = Vec::new();

    // Build initial chunk groups, checking cached chunk reuse.
    let asked_tag = own_engine::asked_tag();
    let mut groups: Vec<Group> = Vec::with_capacity(chunks.len());
    for (idx, (engine, pages)) in chunks.iter().enumerate() {
        let index = idx + 1;
        let mut context = Map::new();
        context.insert("chunk_index".to_string(), json!(index));
        context.insert("chunk_total".to_string(), json!(chunks.len()));
        let version = match engine.as_str() {
            "ocr" => ocr_engine::VERSION,
            _ => text_engine::VERSION,
        };
        let cached = run_dir.join(format!(
            "{engine}{version}{asked_tag}-{}-{}.pdf",
            pages[0],
            pages[pages.len() - 1]
        ));
        let reused = if cached.exists() && options.resume && !options.ignore_cache {
            let (bad, judged) = {
                let mut open_pages = Pages::open(&cached)?;
                pdf_ops::page_health(&mut open_pages, Some(pages))
            };
            let mut rmap = Map::new();
            rmap.insert("reused".to_string(), json!(true));
            rmap.insert("bad_pages".to_string(), json!(bad));
            rmap.insert("judged_pages".to_string(), json!(judged));
            let (chunk_kept, chunk_missed, chunk_unplaced) = text_engine::read_kept(&cached);
            kept.extend(chunk_kept);
            missed.extend(chunk_missed);
            unplaced.extend(chunk_unplaced);
            Some(rmap)
        } else {
            None
        };
        groups.push(Group {
            engine: engine.clone(),
            pages: pages.clone(),
            target: cached,
            context,
            reused,
            revision: HashMap::new(),
        });
    }

    let has_uncached = groups.iter().any(|g| g.reused.is_none());
    if own_engine::wants_terms(settings) && has_uncached {
        let native_pages: Vec<usize> = wanted
            .iter()
            .copied()
            .filter(|p| own.get(p).map(String::as_str) == Some("native"))
            .collect();
        sessions.texts = own_engine::page_texts_doc(&source_doc, &native_pages);
    }

    let brief_file = run_dir.join("brief.json");
    let safe_lang: String = lang_out
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let shared_brief_file = work_dir
        .join("briefs")
        .join(format!("{hash}-{safe_lang}.json"));
    if own_engine::brief_enabled() && has_uncached {
        let cached_brief = if !options.ignore_cache && shared_brief_file.exists() {
            Some(&shared_brief_file)
        } else if !options.ignore_cache && brief_file.exists() {
            Some(&brief_file)
        } else {
            None
        };
        if let Some(path) = cached_brief {
            let raw = fs::read_to_string(path)?;
            sessions.brief = Some(Brief::load(&raw)?);
        } else if wanted.len() >= BRIEF_MIN_PAGES {
            // Skip the extra document-wide LLM brief round-trip on short/medium (<= 9 page) runs.
            sessions.brief_text = own_engine::brief_text_doc(&source_doc);
        }
    }

    // Run first pass over all chunks.
    run_chunks_into_report(
        backend,
        &sessions,
        settings,
        &source,
        &groups,
        options.ignore_cache,
        false,
        cancel,
        emit,
        &mut kept,
        &mut missed,
        &mut unplaced,
        &mut piece_of_page,
        &mut in_memory_docs,
        &mut chunk_report,
    )?;

    if let Some(sess) = sessions.session() {
        if let Some(ref found) = sess.found {
            let _ = fs::write(run_dir.join("terms.csv"), found.to_csv());
        }
        if let Some(ref brief) = sess.brief
            && sessions.brief.is_none()
        {
            let dumped = brief.dump();
            let _ = fs::write(&brief_file, &dumped);
            if let Some(parent) = shared_brief_file.parent() {
                let _ = fs::create_dir_all(parent);
                let _ = fs::write(&shared_brief_file, &dumped);
            }
        }
    }

    if piece_of_page.is_empty() {
        return Err(BridgeError::Engine(EngineError::new(
            "BridgeError",
            "no chunk produced output; refusing to continue",
        )));
    }

    let mut expected: Vec<usize> = piece_of_page.keys().copied().collect();
    expected.sort_unstable();

    let marker = if settings.pdf.watermark_output_mode == "no_watermark" {
        ".no_watermark"
    } else {
        ""
    };
    let target = dest_dir.join(format!("{stem}{marker}.{lang_out}.dual.pdf"));
    let merged = run_dir.join("merged.dual.pdf");

    let compose = |pieces: &HashMap<usize, PathBuf>,
                   cached_docs: &HashMap<PathBuf, Arc<Document>>|
     -> Result<(PathBuf, Arc<Document>), BridgeError> {
        let mut picks = HashMap::with_capacity(total);
        for page in 1..=total {
            let src = pieces
                .get(&page)
                .cloned()
                .unwrap_or_else(|| source.clone());
            picks.insert(page, src);
        }
        pdf_ops::merge_pages_returning_doc(&picks, cached_docs, total, &merged)
    };

    let (mut deliverable, merged_doc) = compose(&piece_of_page, &in_memory_docs)?;
    let mut verdict = if options.quality_gate {
        Some(pdf_ops::judge_doc(
            &deliverable,
            merged_doc,
            Some(&expected),
            None,
            options.max_bad_ratio,
        )?)
    } else {
        None
    };

    let mut cleared: Vec<Value> = Vec::new();
    let mut asked: HashSet<(String, usize, String)> = HashSet::new();
    let mut gone: HashSet<(String, usize, String)> = HashSet::new();
    let mut rounds: usize = 0;
    let mut cache_bypass = false;
    let mut stalled = false;

    if options.quality_gate {
        let mut current = verdict.take().expect("verdict initialized when quality_gate is true");

        emit_check_event(
            emit,
            "initial",
            rounds,
            Some(&current),
            &kept,
            &unplaced,
            &missed,
            &expected,
            &deliverable,
            None,
        );

        // First LLM review before expensive repair rounds.
        let (reviewed, initial_cleared) = run_model_review(
            backend,
            &sessions,
            settings,
            &source,
            current,
            &expected,
            &mut missed,
            &mut asked,
            &mut gone,
            options.ignore_cache,
            cancel,
        )?;
        current = reviewed;
        if !initial_cleared.is_empty() {
            cleared.extend(initial_cleared.clone());
            emit_check_event(
                emit,
                "review",
                rounds,
                Some(&current),
                &kept,
                &unplaced,
                &missed,
                &expected,
                &deliverable,
                Some(&initial_cleared),
            );
        }

        // Targeted repair rounds.
        while rounds < options.repair_rounds {
            if cancel.load(Ordering::Relaxed) {
                return Err(BridgeError::Cancelled);
            }
            let (lines, retry_pages) = actionable_suspects(&current, &kept, &unplaced, &missed, &expected);
            if retry_pages.is_empty() {
                break;
            }
            rounds += 1;
            let mut context = Map::new();
            context.insert("chunk_index".to_string(), json!(rounds));
            context.insert("chunk_total".to_string(), json!(options.repair_rounds));
            context.insert("round".to_string(), json!(rounds));

            let mut repair_ev = context.clone();
            repair_ev.insert("ev".to_string(), json!(EV_REPAIR));
            repair_ev.insert("pages".to_string(), json!(pdf_ops::compress_pages(&retry_pages)));
            repair_ev.insert(
                "reason".to_string(),
                json!({
                    "bad_pages": current.bad_pages,
                    "duplicated": lines.len(),
                }),
            );
            emit(Value::Object(repair_ev));

            let mut repair_groups = Vec::new();
            for engine in ["ocr", "native"] {
                let pages: Vec<usize> = retry_pages
                    .iter()
                    .copied()
                    .filter(|p| own.get(p).map(String::as_str) == Some(engine))
                    .collect();
                if !pages.is_empty() {
                    let out_dir = run_dir.join(format!("out-repair-{rounds}-{engine}"));
                    repair_groups.push(Group {
                        engine: engine.to_string(),
                        pages,
                        target: out_dir.join(format!("{source_stem}.{engine}.dual.pdf")),
                        context: context.clone(),
                        reused: None,
                        revision: HashMap::new(),
                    });
                }
            }

            let results = backend.run_pass(
                &sessions,
                settings,
                &source,
                &repair_groups,
                true,
                cancel,
                emit,
            )?;
            absorb_pass_results(&results, &mut kept, &mut missed, &mut unplaced);
            for (group, res) in repair_groups.iter().zip(results.iter()) {
                if let Some(doc) = res.doc.as_ref() {
                    in_memory_docs.insert(group.target.clone(), Arc::clone(doc));
                }
                for &p in &group.pages {
                    piece_of_page.insert(p, group.target.clone());
                }
            }

            let before = current.bad_pages.len() + lines.len();
            let (next_deliv, next_doc) = compose(&piece_of_page, &in_memory_docs)?;
            deliverable = next_deliv;
            let fresh =
                pdf_ops::judge_doc(&deliverable, next_doc, Some(&expected), None, options.max_bad_ratio)?;
            current = without_cleared(fresh, &gone);
            emit_check_event(
                emit,
                &format!("repair-{rounds}"),
                rounds,
                Some(&current),
                &kept,
                &unplaced,
                &missed,
                &expected,
                &deliverable,
                None,
            );

            let after = current.bad_pages.len()
                + actionable_suspects(&current, &kept, &unplaced, &missed, &expected)
                    .0
                    .len();
            if after >= before {
                stalled = true;
                break;
            }
        }

        // Full cacheless re-run when many line-level suspects persist and repairs did not stall.
        let (lines, _) = actionable_suspects(&current, &kept, &unplaced, &missed, &expected);
        if lines.len() > pdf_ops::CACHE_SUSPECT_DUPES && !options.ignore_cache && !stalled {
            if cancel.load(Ordering::Relaxed) {
                return Err(BridgeError::Cancelled);
            }
            cache_bypass = true;
            emit(json!({
                "ev": EV_REPAIR,
                "round": rounds,
                "cache_bypass": true,
                "duplicated": lines.len(),
                "chunks": chunks.len(),
            }));

            let mut nocache_groups = Vec::with_capacity(chunks.len());
            for (idx, (engine, pages)) in chunks.iter().enumerate() {
                let index = idx + 1;
                let mut context = Map::new();
                context.insert("chunk_index".to_string(), json!(index));
                context.insert("chunk_total".to_string(), json!(chunks.len()));
                context.insert("cache_bypass".to_string(), json!(true));
                let out_dir = run_dir.join(format!("out-chunk-nocache-{index}"));
                nocache_groups.push(Group {
                    engine: engine.clone(),
                    pages: pages.clone(),
                    target: out_dir.join(format!("{source_stem}.{engine}.dual.pdf")),
                    context,
                    reused: None,
                    revision: HashMap::new(),
                });
            }

            run_chunks_into_report(
                backend,
                &sessions,
                settings,
                &source,
                &nocache_groups,
                true,
                true,
                cancel,
                emit,
                &mut kept,
                &mut missed,
                &mut unplaced,
                &mut piece_of_page,
                &mut in_memory_docs,
                &mut chunk_report,
            )?;
            let (next_deliv, next_doc) = compose(&piece_of_page, &in_memory_docs)?;
            deliverable = next_deliv;
            let fresh =
                pdf_ops::judge_doc(&deliverable, next_doc, Some(&expected), None, options.max_bad_ratio)?;
            current = without_cleared(fresh, &gone);
            emit_check_event(
                emit,
                "repair-cacheless",
                rounds,
                Some(&current),
                &kept,
                &unplaced,
                &missed,
                &expected,
                &deliverable,
                None,
            );
        }

        // Second LLM review for any remaining unreviewed suspects before applying the threshold.
        let (reviewed, later_cleared) = run_model_review(
            backend,
            &sessions,
            settings,
            &source,
            current,
            &expected,
            &mut missed,
            &mut asked,
            &mut gone,
            options.ignore_cache,
            cancel,
        )?;
        current = reviewed;
        if !later_cleared.is_empty() {
            cleared.extend(later_cleared.clone());
            emit_check_event(
                emit,
                "review",
                rounds,
                Some(&current),
                &kept,
                &unplaced,
                &missed,
                &expected,
                &deliverable,
                Some(&later_cleared),
            );
        }

        if current.action == "reject" {
            let compressed = pdf_ops::compress_pages(&current.bad_pages);
            return Err(BridgeError::QualityGate(QualityGateError::new(
                current.bad_pages,
                current.judged_pages,
                options.max_bad_ratio,
                deliverable,
                &compressed,
            )));
        }

        verdict = Some(current);
    }

    if !deliverable.exists() {
        return Err(BridgeError::Engine(EngineError::new(
            "BridgeError",
            format!("deliverable vanished: {}", deliverable.display()),
        )));
    }
    atomic_copy(&deliverable, &target)?;
    deliverable = target;

    let labels = pictured_labels(&missed, &expected);
    let kept_list = verdict
        .as_ref()
        .map(|v| kept_suspects(v, &kept))
        .unwrap_or_default();
    let unplaced_list = verdict
        .as_ref()
        .map(|v| unplaced_suspects(v, &unplaced))
        .unwrap_or_default();

    let mut report = Map::new();
    report.insert("pages".to_string(), json!(total));
    report.insert(
        "judged_pages".to_string(),
        json!(verdict.as_ref().map_or(0, |v| v.judged_pages)),
    );
    report.insert("chunks".to_string(), Value::Array(chunk_report));
    report.insert("repair_rounds".to_string(), json!(rounds));
    report.insert("repair_stalled".to_string(), json!(stalled));
    report.insert("cache_bypass".to_string(), json!(cache_bypass));
    report.insert(
        "bad_pages".to_string(),
        json!(verdict.as_ref().map(|v| &v.bad_pages).cloned().unwrap_or_default()),
    );
    report.insert(
        "untranslated_ratio".to_string(),
        json!(verdict.as_ref().map_or(0.0, |v| round4(v.ratio))),
    );
    report.insert(
        "action".to_string(),
        json!(
            verdict
                .as_ref()
                .map(|v| gate_action(v, &labels))
                .unwrap_or("unchecked")
        ),
    );
    report.insert(
        "duplicated".to_string(),
        json!(verdict.as_ref().map_or(0, |v| v.duplicated.len())),
    );
    report.insert(
        "duplicated_samples".to_string(),
        json!(
            verdict
                .as_ref()
                .map(|v| sample_pairs(&v.duplicated))
                .unwrap_or_default()
        ),
    );
    report.insert("kept_lines".to_string(), json!(kept_list.len()));
    report.insert("unplaced_lines".to_string(), json!(unplaced_list.len()));
    report.insert(
        "unplaced_samples".to_string(),
        json!(sample_pairs(&unplaced_list)),
    );
    report.insert(
        "picture_lines".to_string(),
        json!(if verdict.is_some() { labels.len() } else { 0 }),
    );
    report.insert(
        "picture_samples".to_string(),
        json!(if verdict.is_some() {
            sample_pairs(&labels)
        } else {
            Vec::new()
        }),
    );
    report.insert("model_cleared".to_string(), Value::Array(cleared.clone()));
    report.insert(
        "notdef_glyphs".to_string(),
        json!(
            verdict
                .as_ref()
                .map_or(0usize, |v| v.notdef.iter().map(|(_, c)| *c).sum())
        ),
    );
    report.insert(
        "notdef_pages".to_string(),
        json!(
            verdict
                .as_ref()
                .map(|v| v.notdef.iter().map(|(p, _)| *p).collect::<Vec<_>>())
                .unwrap_or_default()
        ),
    );
    report.insert(
        "mangled_identifiers".to_string(),
        json!(verdict.as_ref().map_or(0, |v| v.mangled_identifiers.len())),
    );
    report.insert(
        "mangled_samples".to_string(),
        json!(
            verdict
                .as_ref()
                .map(|v| sample_pairs(&v.mangled_identifiers))
                .unwrap_or_default()
        ),
    );
    report.insert("checked".to_string(), json!(options.quality_gate));
    report.insert(
        "elapsed_seconds".to_string(),
        json!(round2(started.elapsed().as_secs_f64())),
    );
    report.insert(
        "run_dir".to_string(),
        json!(run_dir.to_string_lossy()),
    );
    if let Some(sess) = sessions.session() {
        let (usage, llm_stats) = sess.llm_telemetry();
        let reqs = llm_stats
            .get("requests")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if reqs > 0 || usage.total > 0 {
            let p50 = llm_stats.get("p50_ms").and_then(Value::as_f64).unwrap_or(0.0);
            let p95 = llm_stats.get("p95_ms").and_then(Value::as_f64).unwrap_or(0.0);
            let qps = llm_stats.get("qps").and_then(Value::as_u64).unwrap_or(0);
            eprintln!(
                "INFO llm: {reqs} req(s), qps={qps}, p50={p50:.0}ms, p95={p95:.0}ms, kv_cache_hit={:.1}% ({}/{} prompt tokens)",
                usage.cache_hit_ratio() * 100.0,
                usage.cached,
                usage.prompt,
            );
            report.insert("token_usage".to_string(), usage.as_json());
            report.insert("llm_stats".to_string(), llm_stats);
        }
    }

    if let Some(ref v) = verdict
        && (!v.duplicated.is_empty()
            || !v.mangled_identifiers.is_empty()
            || !labels.is_empty()
            || !cleared.is_empty())
    {
        let suspects_file = run_dir.join("suspects.json");
        let payload = json!({
            "source": pdf.to_string_lossy(),
            "deliverable": deliverable.to_string_lossy(),
            "untranslated": all_pairs(&v.duplicated),
            "kept": all_pairs(&kept_list),
            "unplaced": all_pairs(&unplaced_list),
            "pictures": all_pairs(&labels),
            "cleared": cleared,
            "mangled_identifiers": all_pairs(&v.mangled_identifiers),
        });
        fs::write(&suspects_file, format_json_indent_one(&payload)?)?;
        report.insert(
            "suspects_file".to_string(),
            json!(suspects_file.to_string_lossy()),
        );
    }

    Ok(Outcome {
        deliverable: absolute_path(&deliverable),
        report: Value::Object(report),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_chunks_into_report(
    backend: &mut dyn DocumentBackend,
    sessions: &Sessions,
    settings: &Settings,
    source: &Path,
    groups: &[Group],
    ignore_cache: bool,
    cache_bypass: bool,
    cancel: &AtomicBool,
    emit: &Emit,
    kept: &mut HashMap<usize, HashSet<String>>,
    missed: &mut HashMap<usize, Vec<String>>,
    unplaced: &mut HashMap<usize, HashSet<String>>,
    piece_of_page: &mut HashMap<usize, PathBuf>,
    in_memory_docs: &mut HashMap<PathBuf, Arc<Document>>,
    chunk_report: &mut Vec<Value>,
) -> Result<(), BridgeError> {
    let results = backend.run_pass(sessions, settings, source, groups, ignore_cache, cancel, emit)?;
    absorb_pass_results(&results, kept, missed, unplaced);

    for (group, result) in groups.iter().zip(results.iter()) {
        if let Some(doc) = result.doc.as_ref() {
            in_memory_docs.insert(group.target.clone(), Arc::clone(doc));
        }
        let index = group
            .context
            .get("chunk_index")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let source_name = group
            .target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        let mut entry = Map::new();
        entry.insert("chunk".to_string(), json!(index));
        entry.insert("engine".to_string(), json!(group.engine));
        entry.insert("pages".to_string(), json!(pdf_ops::compress_pages(&group.pages)));
        entry.insert("seconds".to_string(), json!(result.seconds));
        entry.insert("source".to_string(), json!(source_name));

        if result.extra.contains_key("spread") {
            if let Some(v) = result.extra.get("styled") {
                entry.insert("styled".to_string(), v.clone());
            }
            if let Some(v) = result.extra.get("styles_dropped") {
                entry.insert("styles_dropped".to_string(), v.clone());
            }
            if let Some(v) = result.extra.get("shortened") {
                entry.insert("shortened".to_string(), v.clone());
            }
            if let Some(v) = result.extra.get("spread") {
                entry.insert("spread".to_string(), v.clone());
            }
            let unplaced_lines: usize = result.unplaced.values().map(HashSet::len).sum();
            entry.insert("unplaced_lines".to_string(), json!(unplaced_lines));
        }
        if cache_bypass {
            entry.insert("cache_bypass".to_string(), json!(true));
        }

        chunk_report.push(Value::Object(entry));
        for &p in &group.pages {
            piece_of_page.insert(p, group.target.clone());
        }
    }
    Ok(())
}

fn absorb_pass_results(
    results: &[ChunkRunResult],
    kept: &mut HashMap<usize, HashSet<String>>,
    missed: &mut HashMap<usize, Vec<String>>,
    unplaced: &mut HashMap<usize, HashSet<String>>,
) {
    for result in results {
        for (&page, lines) in &result.kept {
            kept.insert(page, lines.clone());
        }
        for (&page, labels) in &result.missed {
            missed.insert(page, labels.clone());
        }
        for (&page, lines) in &result.unplaced {
            unplaced.insert(page, lines.clone());
        }
    }
}

fn pictured_labels(missed: &HashMap<usize, Vec<String>>, expected: &[usize]) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for &page in expected {
        if let Some(labels) = missed.get(&page) {
            for label in labels {
                out.push((page, label.clone()));
            }
        }
    }
    out
}

fn kept_suspects(
    verdict: &Verdict,
    kept: &HashMap<usize, HashSet<String>>,
) -> Vec<(usize, String)> {
    verdict
        .duplicated
        .iter()
        .filter(|(page, line)| kept.get(page).is_some_and(|set| set.contains(line)))
        .cloned()
        .collect()
}

fn unplaced_suspects(
    verdict: &Verdict,
    unplaced: &HashMap<usize, HashSet<String>>,
) -> Vec<(usize, String)> {
    verdict
        .duplicated
        .iter()
        .filter(|(page, line)| unplaced.get(page).is_some_and(|set| set.contains(line)))
        .cloned()
        .collect()
}

fn actionable_suspects(
    verdict: &Verdict,
    kept: &HashMap<usize, HashSet<String>>,
    unplaced: &HashMap<usize, HashSet<String>>,
    missed: &HashMap<usize, Vec<String>>,
    expected: &[usize],
) -> (Vec<(usize, String)>, Vec<usize>) {
    let mut lines: Vec<(usize, String)> = verdict
        .duplicated
        .iter()
        .filter(|(page, line)| {
            !kept.get(page).is_some_and(|set| set.contains(line))
                && !unplaced.get(page).is_some_and(|set| set.contains(line))
        })
        .cloned()
        .collect();
    lines.extend(pictured_labels(missed, expected));
    let retry_set: BTreeSet<usize> = verdict
        .bad_pages
        .iter()
        .copied()
        .chain(lines.iter().map(|(p, _)| *p))
        .collect();
    (lines, retry_set.into_iter().collect())
}

fn gate_action<'a>(verdict: &'a Verdict, labels: &[(usize, String)]) -> &'a str {
    if verdict.action == "ok" && !labels.is_empty() {
        "repair"
    } else {
        verdict.action.as_str()
    }
}

fn without_cleared(mut verdict: Verdict, gone: &HashSet<(String, usize, String)>) -> Verdict {
    verdict
        .bad_pages
        .retain(|&page| !gone.contains(&("page".to_string(), page, String::new())));
    verdict
        .duplicated
        .retain(|(page, line)| !gone.contains(&("line".to_string(), *page, line.clone())));
    let repair_set: BTreeSet<usize> = verdict
        .bad_pages
        .iter()
        .copied()
        .chain(verdict.duplicated.iter().map(|(p, _)| *p))
        .collect();
    verdict.repair_pages = repair_set.into_iter().collect();
    verdict.ratio = if verdict.judged_pages > 0 {
        verdict.bad_pages.len() as f64 / verdict.judged_pages as f64
    } else {
        0.0
    };
    verdict.action = if verdict.ratio > verdict.threshold {
        "reject"
    } else if !verdict.repair_pages.is_empty() {
        "repair"
    } else {
        "ok"
    }
    .to_string();
    verdict
}

#[allow(clippy::too_many_arguments)]
fn run_model_review(
    backend: &mut dyn DocumentBackend,
    sessions: &Sessions,
    settings: &Settings,
    source: &Path,
    verdict: Verdict,
    expected: &[usize],
    missed: &mut HashMap<usize, Vec<String>>,
    asked: &mut HashSet<(String, usize, String)>,
    gone: &mut HashSet<(String, usize, String)>,
    ignore_cache: bool,
    cancel: &AtomicBool,
) -> Result<(Verdict, Vec<Value>), BridgeError> {
    let mut keys: Vec<(String, usize, String)> = Vec::new();
    for &page in &verdict.bad_pages {
        keys.push(("page".to_string(), page, String::new()));
    }
    for (page, line) in &verdict.duplicated {
        keys.push(("line".to_string(), *page, line.clone()));
    }
    for (page, label) in pictured_labels(missed, expected) {
        keys.push(("picture".to_string(), page, label));
    }

    keys.retain(|k| !asked.contains(k));
    if keys.is_empty() || keys.len() > review::MAX_ITEMS {
        return Ok((verdict, Vec::new()));
    }
    for k in &keys {
        asked.insert(k.clone());
    }

    let pages_needed: BTreeSet<usize> = keys.iter().map(|(_, p, _)| *p).collect();
    let mut context: HashMap<usize, String> = HashMap::with_capacity(pages_needed.len());
    {
        let mut open_pages = Pages::open_with_lines(source, false)?;
        for page in pages_needed {
            context.insert(page, open_pages.text(page).to_string());
        }
    }

    let items: Vec<review::Item> = keys
        .iter()
        .map(|(kind, page, text)| {
            let item_text = if !text.is_empty() {
                text.clone()
            } else {
                let page_text = context.get(page).map(String::as_str).unwrap_or("");
                pdf_ops::prose_lines(page_text)
                    .join("\n")
                    .chars()
                    .take(review::CONTEXT_CHARS)
                    .collect()
            };
            review::Item {
                page: *page,
                kind: kind.clone(),
                text: item_text,
            }
        })
        .collect();

    let said = backend.review_suspects(sessions, settings, &items, &context, ignore_cache, cancel);
    if said.is_empty() {
        return Ok((verdict, Vec::new()));
    }

    let mut indices: Vec<usize> = said.keys().copied().collect();
    indices.sort_unstable();

    let mut cleared_now = Vec::with_capacity(indices.len());
    for index in indices {
        let Some((kind, page, label)) = keys.get(index) else {
            continue;
        };
        let reason = &said[&index];
        gone.insert((kind.clone(), *page, label.clone()));
        if kind == "picture"
            && let Some(labels) = missed.get_mut(page)
        {
            labels.retain(|other| other != label);
        }
        cleared_now.push(json!({
            "kind": kind,
            "page": page,
            "line": items[index].text,
            "reason": reason,
        }));
    }

    Ok((without_cleared(verdict, gone), cleared_now))
}

fn sample_pairs(pairs: &[(usize, String)]) -> Vec<Value> {
    pairs
        .iter()
        .take(8)
        .map(|(page, line)| json!({ "page": page, "line": line }))
        .collect()
}

fn all_pairs(pairs: &[(usize, String)]) -> Vec<Value> {
    pairs
        .iter()
        .map(|(page, line)| json!({ "page": page, "line": line }))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn emit_check_event(
    emit: &Emit,
    action: &str,
    rounds: usize,
    verdict: Option<&Verdict>,
    kept: &HashMap<usize, HashSet<String>>,
    unplaced: &HashMap<usize, HashSet<String>>,
    missed: &HashMap<usize, Vec<String>>,
    expected: &[usize],
    deliverable: &Path,
    cleared: Option<&[Value]>,
) {
    let labels = pictured_labels(missed, expected);
    let kept_list = verdict.map(|v| kept_suspects(v, kept)).unwrap_or_default();
    let unplaced_list = verdict
        .map(|v| unplaced_suspects(v, unplaced))
        .unwrap_or_default();
    let repair_pages: Vec<usize> = if let Some(v) = verdict {
        let set: BTreeSet<usize> = v
            .repair_pages
            .iter()
            .copied()
            .chain(labels.iter().map(|(p, _)| *p))
            .collect();
        set.into_iter().collect()
    } else {
        Vec::new()
    };

    let mut ev = Map::new();
    if let Some(c) = cleared {
        ev.insert("cleared".to_string(), Value::Array(c.to_vec()));
    }
    ev.insert("ev".to_string(), json!(EV_CHECK));
    ev.insert("action".to_string(), json!(action));
    ev.insert("round".to_string(), json!(rounds));
    ev.insert(
        "judged_pages".to_string(),
        json!(verdict.map_or(0, |v| v.judged_pages)),
    );
    ev.insert(
        "bad_pages".to_string(),
        json!(verdict.map(|v| &v.bad_pages).cloned().unwrap_or_default()),
    );
    ev.insert(
        "duplicated".to_string(),
        json!(verdict.map_or(0, |v| v.duplicated.len())),
    );
    ev.insert(
        "duplicated_samples".to_string(),
        json!(verdict.map(|v| sample_pairs(&v.duplicated)).unwrap_or_default()),
    );
    ev.insert("kept_lines".to_string(), json!(kept_list.len()));
    ev.insert("unplaced_lines".to_string(), json!(unplaced_list.len()));
    ev.insert("unplaced_samples".to_string(), json!(sample_pairs(&unplaced_list)));
    ev.insert("picture_lines".to_string(), json!(labels.len()));
    ev.insert("picture_samples".to_string(), json!(sample_pairs(&labels)));
    ev.insert("repair_pages".to_string(), json!(repair_pages));
    ev.insert("deliverable".to_string(), json!(deliverable.to_string_lossy()));
    emit(Value::Object(ev));
}

// ============================================================================
// Single-Page Revision (`revise_page`) & Paragraph Inspection (`page_paragraphs`)
// ============================================================================

/// Re-translates one page of `source` with the reader's correction (whole page, single
/// paragraph, or boxed OCR region) and patches it into `deliverable` in place.
#[allow(clippy::too_many_arguments)]
pub fn revise_page(
    source: &Path,
    deliverable: &Path,
    page: usize,
    note: &str,
    settings: &Settings,
    work_dir: &Path,
    options: &Options,
    emit: &Emit,
    target: Option<&Value>,
    cancel: &AtomicBool,
) -> Result<Outcome, BridgeError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(BridgeError::Cancelled);
    }

    let source = absolute_path(&expand_user(source));
    let deliverable = absolute_path(&expand_user(deliverable));
    if !source.exists() {
        return Err(BridgeError::FileNotFound(format!(
            "input PDF not found: {}",
            source.display()
        )));
    }
    if !deliverable.exists() {
        return Err(BridgeError::FileNotFound(format!(
            "deliverable not found: {}",
            deliverable.display()
        )));
    }

    let note = note.trim();
    let parsed_target = parse_target(target)?;
    if note.is_empty() && !matches!(parsed_target, ReviseTarget::Region(_)) {
        return Err(BridgeError::Value(
            "revise requires 'note': what the reader says is wrong".to_string(),
        ));
    }

    let total = pdf_ops::page_count(&deliverable)?;
    if page == 0 || page > total {
        return Err(BridgeError::Value(format!(
            "page {page} is outside 1-{total}"
        )));
    }

    let stem = pdf_stem(&source);
    let hash = pdf_ops::sha256_short(&source)?;
    let key = config::output_key(settings);
    let made = work_dir.join(format!("{stem}-{hash}-{key}"));
    let run_dir = work_dir.join(format!("{stem}-{hash}-{key}-revise"));
    fs::create_dir_all(&run_dir)?;

    let kept_brief = made.join("brief.json");
    let brief = if own_engine::brief_enabled() && kept_brief.exists() {
        let raw = fs::read_to_string(&kept_brief)?;
        Some(Brief::load(&raw)?)
    } else {
        None
    };

    let upright = pdf_ops::upright_copy(&source, &run_dir.join("upright.pdf"))?.unwrap_or_else(|| source.clone());
    let routes = pdf_ops::route_pages(&upright, &[page])?;
    let engine = routes
        .get(&page)
        .cloned()
        .unwrap_or_else(|| "native".to_string());
    if parsed_target != ReviseTarget::None && engine != "native" {
        return Err(BridgeError::Value(format!(
            "page {page} went to the {engine} engine: only a text page takes a paragraph or a region"
        )));
    }

    let started = Instant::now();
    emit(json!({
        "ev": "chunk_start",
        "engine": engine,
        "pages": page.to_string(),
        "ignore_cache": true,
        "revise": true,
    }));

    // Suppress internal `run_groups` chunk_start/chunk_done because `revise_page` emits its own.
    let inner_emit: Emit = {
        let outer = Arc::clone(emit);
        Arc::new(move |ev: Value| {
            let kind = ev.get("ev").and_then(Value::as_str).unwrap_or("");
            if kind != "chunk_start" && kind != "chunk_done" {
                outer(ev);
            }
        })
    };

    let upright_stem = pdf_stem(&upright);
    let mut region_read: Option<usize> = None;
    let noted = !note.is_empty();

    let piece = if engine == "native" {
        let revision = build_revision(&run_dir, &made, page, &parsed_target, note)?;
        let has_target = parsed_target != ReviseTarget::None;
        let mut sessions = Sessions::new(
            settings.clone(),
            !has_target,
            if has_target { "" } else { note },
        );
        sessions.brief = brief;
        let mut rev_map = HashMap::new();
        rev_map.insert(page, revision);
        let group = Group {
            engine: "native".to_string(),
            pages: vec![page],
            target: run_dir.join(format!("{upright_stem}.native.dual.pdf")),
            context: Map::new(),
            reused: None,
            revision: rev_map,
        };
        let mut make_driver = |g: &Group| -> Result<Box<dyn ChunkDriver>, BridgeError> {
            Ok(Box::new(TextChunkDriver::new(settings, &upright, g.clone())?))
        };
        let mut results = own_engine::run_groups(
            &sessions,
            &[group],
            &mut make_driver,
            !has_target,
            cancel,
            &inner_emit,
        )?;
        let res = results.pop().ok_or_else(|| {
            BridgeError::Engine(EngineError::new(
                "RuntimeError",
                "native revision produced no output",
            ))
        })?;
        if matches!(parsed_target, ReviseTarget::Region(_)) {
            region_read = Some(res.region_read.unwrap_or(0));
        }
        keep_revised(&run_dir, &res.dual)?;
        res.dual
    } else {
        let mut sessions = Sessions::new(settings.clone(), true, note);
        sessions.brief = brief;
        let res = ocr_engine::translate_pages(
            settings,
            &upright,
            &[page],
            &run_dir,
            true,
            &inner_emit,
            Some(&sessions),
            cancel,
        )?;
        res.dual
    };

    emit(json!({
        "ev": "chunk_done",
        "engine": engine,
        "pages": page.to_string(),
        "seconds": round2(started.elapsed().as_secs_f64()),
    }));

    let mut picks = HashMap::with_capacity(total);
    for number in 1..=total {
        picks.insert(number, deliverable.clone());
    }
    picks.insert(page, piece);
    let merged = pdf_ops::merge_pages(&picks, total, &run_dir.join("revised.dual.pdf"))?;

    let verdict = if options.quality_gate {
        let v = pdf_ops::judge(&merged, Some(&[page]), None, options.max_bad_ratio)?;
        emit(json!({
            "ev": EV_CHECK,
            "action": "revise",
            "round": 0,
            "judged_pages": v.judged_pages,
            "bad_pages": v.bad_pages,
            "duplicated": v.duplicated.len(),
            "duplicated_samples": sample_pairs(&v.duplicated),
            "repair_pages": Vec::<usize>::new(),
            "deliverable": deliverable.to_string_lossy(),
        }));
        Some(v)
    } else {
        None
    };

    atomic_copy(&merged, &deliverable)?;

    let report_target = match target {
        Some(Value::Object(map)) if !map.is_empty() => Value::Object(map.clone()),
        _ => Value::Null,
    };
    let mut report = Map::new();
    report.insert("pages".to_string(), json!(total));
    report.insert("revised_page".to_string(), json!(page));
    report.insert("target".to_string(), report_target);
    if let Some(read_count) = region_read {
        report.insert("region_paragraphs".to_string(), json!(read_count));
    }
    report.insert("note_applied".to_string(), json!(noted));
    report.insert("engine".to_string(), json!(engine));
    report.insert(
        "judged_pages".to_string(),
        json!(verdict.as_ref().map_or(0, |v| v.judged_pages)),
    );
    report.insert(
        "bad_pages".to_string(),
        json!(verdict.as_ref().map(|v| &v.bad_pages).cloned().unwrap_or_default()),
    );
    report.insert(
        "duplicated".to_string(),
        json!(verdict.as_ref().map_or(0, |v| v.duplicated.len())),
    );
    report.insert("checked".to_string(), json!(options.quality_gate));
    report.insert(
        "elapsed_seconds".to_string(),
        json!(round2(started.elapsed().as_secs_f64())),
    );

    Ok(Outcome {
        deliverable,
        report: Value::Object(report),
    })
}

/// Inspects 1-based `page` of `source` on the same upright copy a revision reads, returning
/// `{"page": n, "engine": ..., "paragraphs": [...], ...}`.
pub fn page_paragraphs(source: &Path, page: usize, work_dir: &Path) -> Result<Value, BridgeError> {
    let source = absolute_path(&expand_user(source));
    if !source.exists() {
        return Err(BridgeError::FileNotFound(format!(
            "input PDF not found: {}",
            source.display()
        )));
    }
    let total = pdf_ops::page_count(&source)?;
    if page == 0 || page > total {
        return Err(BridgeError::PageRange(format!(
            "page {page} is outside 1-{total}"
        )));
    }
    let stem = pdf_stem(&source);
    let hash = pdf_ops::sha256_short(&source)?;
    let scratch = work_dir.join(format!("{stem}-{hash}-paragraphs"));
    fs::create_dir_all(&scratch)?;
    let copied = scratch.join("upright.pdf");
    let upright = if copied.exists() {
        copied
    } else {
        pdf_ops::upright_copy(&source, &copied)?.unwrap_or_else(|| source.clone())
    };
    let routes = pdf_ops::route_pages(&upright, &[page])?;
    let engine = routes
        .get(&page)
        .cloned()
        .unwrap_or_else(|| "native".to_string());
    if engine != "native" {
        return Ok(json!({
            "page": page,
            "engine": engine,
            "paragraphs": [],
        }));
    }
    let found = text_engine::page_paragraphs(&upright, page)?;
    let mut out = Map::new();
    out.insert("page".to_string(), json!(page));
    out.insert("engine".to_string(), json!(engine));
    if let Value::Object(map) = found {
        for (k, v) in map {
            out.insert(k, v);
        }
    }
    Ok(Value::Object(out))
}

// ============================================================================
// Targeted Revision Helpers (`parse_target`, `build_revision`, `same_box`)
// ============================================================================

fn parse_target(target: Option<&Value>) -> Result<ReviseTarget, BridgeError> {
    let Some(val) = target else {
        return Ok(ReviseTarget::None);
    };
    if val.is_null() {
        return Ok(ReviseTarget::None);
    }
    let Some(obj) = val.as_object() else {
        return Err(BridgeError::Value(
            "target must be {'paragraph': n} or {'region': [x0, y0, x1, y1]}".to_string(),
        ));
    };
    if obj.is_empty() {
        return Ok(ReviseTarget::None);
    }
    if obj.contains_key("paragraph") && obj.contains_key("region") {
        return Err(BridgeError::Value(
            "target names a paragraph and a region; give one".to_string(),
        ));
    }
    if let Some(para_val) = obj.get("paragraph") {
        let Some(idx) = para_val.as_u64().and_then(|u| usize::try_from(u).ok()) else {
            return Err(BridgeError::Value(
                "target 'paragraph' must be a paragraph number (0 or more)".to_string(),
            ));
        };
        return Ok(ReviseTarget::Paragraph(idx));
    }
    let Some(arr) = obj.get("region").and_then(Value::as_array) else {
        return Err(BridgeError::Value(
            "target must be {'paragraph': n} or {'region': [x0, y0, x1, y1]}".to_string(),
        ));
    };
    if arr.len() != 4 {
        return Err(BridgeError::Value(
            "target must be {'paragraph': n} or {'region': [x0, y0, x1, y1]}".to_string(),
        ));
    }
    let mut coords = [0.0f64; 4];
    for (i, item) in arr.iter().enumerate() {
        let Some(v) = item.as_f64() else {
            return Err(BridgeError::Value(
                "target must be {'paragraph': n} or {'region': [x0, y0, x1, y1]}".to_string(),
            ));
        };
        if !v.is_finite() {
            return Err(BridgeError::Value(
                "target 'region' coordinates must be finite".to_string(),
            ));
        }
        coords[i] = v;
    }
    if coords[2] - coords[0] < 4.0 || coords[3] - coords[1] < 4.0 {
        return Err(BridgeError::Value(
            "target 'region' is too small to read".to_string(),
        ));
    }
    Ok(ReviseTarget::Region([
        coords[0] as f32,
        coords[1] as f32,
        coords[2] as f32,
        coords[3] as f32,
    ]))
}

/// Returns whether two rectangles share more than half of the smaller rectangle's area.
fn same_box(a: Rect, b: Rect) -> bool {
    let shared = rect_area(rect_intersect(a, b));
    let smaller = rect_area(a).min(rect_area(b));
    shared > 0.5 * smaller
}

fn build_revision(
    run_dir: &Path,
    first_run: &Path,
    page: usize,
    target: &ReviseTarget,
    note: &str,
) -> Result<Revision, BridgeError> {
    let stored_file = run_dir.join("revision.json");
    let mut stored: Map<String, Value> = fs::read_to_string(&stored_file)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    let new_region = match target {
        ReviseTarget::Region(r) => Some(*r),
        _ => None,
    };

    let page_key = page.to_string();
    let existing_boxes: Vec<Rect> = stored
        .get(&page_key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|item| {
                    let nums = item.as_array()?;
                    if nums.len() != 4 {
                        return None;
                    }
                    let rect = [
                        nums[0].as_f64()? as f32,
                        nums[1].as_f64()? as f32,
                        nums[2].as_f64()? as f32,
                        nums[3].as_f64()? as f32,
                    ];
                    if rect.iter().all(|v| v.is_finite()) {
                        Some(rect)
                    } else {
                        None
                    }
                })
                .filter(|&box_rect| new_region.is_none_or(|r| !same_box(box_rect, r)))
                .collect()
        })
        .unwrap_or_default();

    let mut revision = Revision {
        regions: existing_boxes
            .iter()
            .copied()
            .map(|b| (b, String::new()))
            .collect(),
        ..Revision::default()
    };

    if let Some(region) = new_region {
        revision.regions.push((region, note.to_string()));
        let mut all_boxes: Vec<Value> = existing_boxes
            .iter()
            .map(|b| json!([b[0], b[1], b[2], b[3]]))
            .collect();
        all_boxes.push(json!([region[0], region[1], region[2], region[3]]));
        stored.insert(page_key, Value::Array(all_boxes));
        fs::write(
            &stored_file,
            serde_json::to_string(&Value::Object(stored)).unwrap_or_else(|_| "{}".to_string()),
        )?;
    } else if let ReviseTarget::Paragraph(idx) = target {
        revision.notes.insert(*idx, note.to_string());
    }

    if *target == ReviseTarget::None {
        return Ok(revision);
    }

    let mut revised = text_engine::read_paragraphs(&run_dir.join("revised.pdf")).remove(&page);
    if revised.is_none()
        && let Ok(entries) = fs::read_dir(first_run)
    {
        let mut candidates: Vec<(SystemTime, PathBuf)> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".paras.json"))
            })
            .map(|p| {
                let mtime = fs::metadata(&p)
                    .and_then(|m| m.modified())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                (mtime, p)
            })
            .collect();
        candidates.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, paras_path) in candidates {
            let chunk_pdf = paras_path.with_extension("").with_extension("pdf");
            if let Some(found) = text_engine::read_paragraphs(&chunk_pdf).remove(&page) {
                revised = Some(found);
                break;
            }
        }
    }

    revision.kept = revised.unwrap_or_default();
    Ok(revision)
}

fn keep_revised(run_dir: &Path, piece: &Path) -> Result<(), BridgeError> {
    let path = text_engine::paragraphs_file(&run_dir.join("revised.pdf"));
    let mut stored: Map<String, Value> = fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    for (number, found) in text_engine::read_paragraphs(piece) {
        let entries: Vec<Value> = found
            .into_iter()
            .map(|(src, tr)| json!([src, tr]))
            .collect();
        stored.insert(number.to_string(), Value::Array(entries));
    }

    fs::write(
        &path,
        serde_json::to_string(&Value::Object(stored)).unwrap_or_else(|_| "{}".to_string()),
    )?;
    Ok(())
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::config::{BasicSettings, PdfSettings, TranslationSettings};
    use crate::engine::engines::OpenAIEngine;
    use crate::pdf::{Dictionary, Document, Object, ObjectId, Stream, edit};
    use std::sync::Mutex;
    use std::time::{SystemTime, UNIX_EPOCH};

    const PAGES: usize = 8;
    const BLANK_PAGE: usize = 5;
    const TEXT_PAGES: usize = PAGES - 1;
    const LATIN: &str = "Liquid with a flash point below twenty eight degrees celsius. Liquid with a flash point below twenty eight degrees celsius.";
    const CJK: &str = "闪点低于二十八摄氏度的液体，属于甲类火灾危险性。闪点低于二十八摄氏度的液体，属于甲类火灾危险性。";

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "pdf2zh-doc-test-{tag}-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_settings(lang_out: &str) -> Settings {
        Settings {
            basic: BasicSettings::default(),
            translation: TranslationSettings {
                lang_in: "en".to_string(),
                lang_out: lang_out.to_string(),
                ..TranslationSettings::default()
            },
            pdf: PdfSettings::default(),
            engine: OpenAIEngine {
                model: "gpt-test".to_string(),
                base_url: Some("http://127.0.0.1:9999/v1".to_string()),
                api_key: "unused".to_string(),
                timeout: Some(30.0),
                temperature: None,
                reasoning_effort: None,
                extra_body: Map::new(),
                enable_json_mode: true,
            },
            configured_engine: "OpenAICompatible".to_string(),
            config_file: PathBuf::from("test.toml"),
        }
    }

    fn add_type1_font(doc: &mut Document, base_font: &str) -> ObjectId {
        let mut font = Dictionary::new();
        font.set("Type", Object::Name(b"Font".to_vec()));
        font.set("Subtype", Object::Name(b"Type1".to_vec()));
        font.set("BaseFont", Object::Name(base_font.as_bytes().to_vec()));
        doc.add_object(font)
    }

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

    fn make_synthetic_pdf(path: &Path, translated_pages: &HashSet<usize>, blank: &HashSet<usize>) {
        let mut doc = Document::new();
        let f_latin = add_type1_font(&mut doc, "Helvetica");
        let f_cjk = add_cjk_font(&mut doc, "NotoSansCJK");

        for page_no in 1..=PAGES {
            let content = if blank.contains(&page_no) {
                String::new()
            } else if translated_pages.contains(&page_no) {
                format!("BT /F2 11 Tf 72 700 Td {} Tj ET", pdf_hex_utf16(CJK))
            } else {
                format!("BT /F1 11 Tf 72 700 Td ({LATIN}) Tj ET")
            };

            let mut font_dict = Dictionary::new();
            font_dict.set("F1", Object::Reference(f_latin));
            font_dict.set("F2", Object::Reference(f_cjk));
            let mut res = Dictionary::new();
            res.set("Font", Object::Dictionary(font_dict));

            let mut page = Dictionary::new();
            page.set("Type", Object::Name(b"Page".to_vec()));
            page.set(
                "MediaBox",
                Object::Array(vec![
                    Object::Real(0.0),
                    Object::Real(0.0),
                    Object::Real(612.0),
                    Object::Real(792.0),
                ]),
            );
            page.set("Resources", Object::Dictionary(res));
            if !content.is_empty() {
                let stm_id =
                    doc.add_object(Stream::new(Dictionary::new(), content.as_bytes().to_vec()));
                page.set("Contents", Object::Reference(stm_id));
            }
            edit::append_page_dict(&mut doc, page).unwrap();
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        doc.save_compact(path).unwrap();
    }

    struct StubBackend {
        plan: Vec<HashSet<usize>>,
        calls: usize,
        review_clears_all: bool,
    }

    impl DocumentBackend for StubBackend {
        fn run_pass(
            &mut self,
            _sessions: &Sessions,
            _settings: &Settings,
            _source: &Path,
            groups: &[Group],
            _ignore_cache: bool,
            cancel: &AtomicBool,
            emit: &Emit,
        ) -> Result<Vec<ChunkRunResult>, BridgeError> {
            let mut out = Vec::with_capacity(groups.len());
            for group in groups {
                if cancel.load(Ordering::Relaxed) {
                    return Err(BridgeError::Cancelled);
                }
                if group.reused.is_none() {
                    let plan_idx = self.calls.min(self.plan.len().saturating_sub(1));
                    let translated = self
                        .plan
                        .get(plan_idx)
                        .cloned()
                        .unwrap_or_default();
                    self.calls += 1;
                    let page_set: HashSet<usize> = group.pages.iter().copied().collect();
                    let active: HashSet<usize> = translated.intersection(&page_set).copied().collect();
                    let blank: HashSet<usize> = [BLANK_PAGE].into_iter().collect();
                    make_synthetic_pdf(&group.target, &active, &blank);
                    let mut ev = group.context.clone();
                    ev.insert("ev".to_string(), json!("chunk_start"));
                    ev.insert("pages".to_string(), json!(pdf_ops::compress_pages(&group.pages)));
                    emit(Value::Object(ev));
                }
                out.push(ChunkRunResult {
                    dual: group.target.clone(),
                    seconds: 0.01,
                    engine_seconds: 0.01,
                    extra: Map::new(),
                    kept: HashMap::new(),
                    missed: HashMap::new(),
                    unplaced: HashMap::new(),
                    region_read: None,
                    doc: None,
                });
            }
            Ok(out)
        }

        fn review_suspects(
            &mut self,
            _sessions: &Sessions,
            _settings: &Settings,
            items: &[review::Item],
            _context: &HashMap<usize, String>,
            _ignore_cache: bool,
            _cancel: &AtomicBool,
        ) -> HashMap<usize, String> {
            if self.review_clears_all {
                items
                    .iter()
                    .enumerate()
                    .map(|(i, _)| (i, "code block".to_string()))
                    .collect()
            } else {
                HashMap::new()
            }
        }
    }

    #[test]
    fn rejects_non_chinese_target_when_quality_gate_enabled() {
        let dir = unique_temp_dir("unsupported-target");
        let source = dir.join("source.pdf");
        make_synthetic_pdf(&source, &HashSet::new(), &HashSet::new());

        let events = Arc::new(Mutex::new(Vec::<Value>::new()));
        let emit: Emit = {
            let evs = Arc::clone(&events);
            Arc::new(move |e| evs.lock().unwrap().push(e))
        };
        let cancel = AtomicBool::new(false);
        let mut backend = StubBackend {
            plan: vec![HashSet::new()],
            calls: 0,
            review_clears_all: false,
        };
        let err = run_document_with_backend(
            &source,
            &test_settings("fr"),
            &dir.join("work"),
            &Options::default(),
            &emit,
            &cancel,
            &mut backend,
        )
        .unwrap_err();
        assert_eq!(err.error_type(), "UnsupportedTargetError");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn quality_gate_repairs_then_publishes_and_refuses_without_publishing() {
        let dir = unique_temp_dir("gate-flow");
        let source = dir.join("source.pdf");
        let blank: HashSet<usize> = [BLANK_PAGE].into_iter().collect();
        make_synthetic_pdf(&source, &HashSet::new(), &blank);

        // Scenario 1: Initial pass misses page 3, repair round 1 fixes it.
        let all: HashSet<usize> = (1..=PAGES).collect();
        let mut first_pass = all.clone();
        first_pass.remove(&3);
        let out_dir = dir.join("out-ok");
        let events = Arc::new(Mutex::new(Vec::<Value>::new()));
        let emit: Emit = {
            let evs = Arc::clone(&events);
            Arc::new(move |e| evs.lock().unwrap().push(e))
        };
        let cancel = AtomicBool::new(false);
        let mut backend = StubBackend {
            plan: vec![first_pass, all.clone()],
            calls: 0,
            review_clears_all: false,
        };
        let opts = Options {
            chunk: 10,
            output_dir: Some(out_dir.clone()),
            ..Options::default()
        };
        let outcome = run_document_with_backend(
            &source,
            &test_settings("zh-CN"),
            &dir.join("work-ok"),
            &opts,
            &emit,
            &cancel,
            &mut backend,
        )
        .unwrap();
        assert_eq!(outcome.report["judged_pages"], TEXT_PAGES);
        assert_eq!(outcome.report["repair_rounds"], 1);
        assert_eq!(outcome.report["bad_pages"], json!([]));
        assert_eq!(outcome.report["action"], "ok");
        assert!(outcome.deliverable.is_file());
        assert_eq!(outcome.deliverable.parent(), Some(out_dir.as_path()));

        // Scenario 2: Stalled repair stops after 1 round and refuses without publishing to output_dir.
        let out_refused = dir.join("out-refused");
        let events2 = Arc::new(Mutex::new(Vec::<Value>::new()));
        let emit2: Emit = {
            let evs = Arc::clone(&events2);
            Arc::new(move |e| evs.lock().unwrap().push(e))
        };
        let mut stalled_backend = StubBackend {
            plan: vec![HashSet::new(), HashSet::new(), HashSet::new(), all.clone()],
            calls: 0,
            review_clears_all: false,
        };
        let opts2 = Options {
            chunk: 4,
            repair_rounds: 3,
            output_dir: Some(out_refused.clone()),
            ..Options::default()
        };
        let err = run_document_with_backend(
            &source,
            &test_settings("zh-CN"),
            &dir.join("work-stalled"),
            &opts2,
            &emit2,
            &cancel,
            &mut stalled_backend,
        )
        .unwrap_err();
        assert_eq!(err.error_type(), "QualityGateError");
        // 2 chunks + 1 stalled repair round = 3 calls (stopped early, never ran round 2).
        assert_eq!(stalled_backend.calls, 3);
        let published: Vec<_> = fs::read_dir(&out_refused)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(published.is_empty(), "refused deliverable must never be published");

        // Scenario 3: Model review clears bad pages before threshold rejection.
        let out_reviewed = dir.join("out-reviewed");
        let events3 = Arc::new(Mutex::new(Vec::<Value>::new()));
        let emit3: Emit = {
            let evs = Arc::clone(&events3);
            Arc::new(move |e| evs.lock().unwrap().push(e))
        };
        let mut review_backend = StubBackend {
            plan: vec![HashSet::new()],
            calls: 0,
            review_clears_all: true,
        };
        let opts3 = Options {
            chunk: 10,
            output_dir: Some(out_reviewed),
            ..Options::default()
        };
        let reviewed_out = run_document_with_backend(
            &source,
            &test_settings("zh-CN"),
            &dir.join("work-review"),
            &opts3,
            &emit3,
            &cancel,
            &mut review_backend,
        )
        .unwrap();
        assert_eq!(reviewed_out.report["bad_pages"], json!([]));
        assert_eq!(reviewed_out.report["repair_rounds"], 0);
        assert_eq!(
            reviewed_out.report["model_cleared"].as_array().unwrap().len(),
            TEXT_PAGES
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_target_and_same_box_validation() {
        assert_eq!(parse_target(None).unwrap(), ReviseTarget::None);
        assert_eq!(parse_target(Some(&json!({}))).unwrap(), ReviseTarget::None);
        assert_eq!(
            parse_target(Some(&json!({"paragraph": 2}))).unwrap(),
            ReviseTarget::Paragraph(2)
        );
        assert_eq!(
            parse_target(Some(&json!({"region": [10, 20, 50, 60]}))).unwrap(),
            ReviseTarget::Region([10.0, 20.0, 50.0, 60.0])
        );
        // Both paragraph and region rejected.
        assert!(parse_target(Some(&json!({"paragraph": 0, "region": [0, 0, 10, 10]}))).is_err());
        // Negative paragraph rejected.
        assert!(parse_target(Some(&json!({"paragraph": -1}))).is_err());
        // Too-small region rejected.
        assert!(parse_target(Some(&json!({"region": [10, 20, 12, 60]}))).is_err());
        // Same box overlap (> 50% of smaller area).
        assert!(same_box([0.0, 0.0, 100.0, 40.0], [6.0, 6.0, 80.0, 34.0]));
        assert!(!same_box([0.0, 0.0, 20.0, 20.0], [50.0, 50.0, 70.0, 70.0]));
    }

    #[test]
    fn build_revision_replaces_overlapping_box_and_persists_kept_paragraphs() {
        let dir = unique_temp_dir("rev-persist");
        let run_dir = dir.join("run-revise");
        let first_run = dir.join("run");
        fs::create_dir_all(&run_dir).unwrap();
        fs::create_dir_all(&first_run).unwrap();

        // Seed first run's .paras.json.
        let chunk_pdf = first_run.join("native29nb-1-2.pdf");
        fs::write(
            text_engine::paragraphs_file(&chunk_pdf),
            r#"{"1": [["Hello world", "你好世界"], ["Second", "第二"]]}"#,
        )
        .unwrap();

        // First box added.
        let rev1 = build_revision(
            &run_dir,
            &first_run,
            1,
            &ReviseTarget::Region([10.0, 10.0, 110.0, 50.0]),
            "note1",
        )
        .unwrap();
        assert_eq!(rev1.regions.len(), 1);
        assert_eq!(rev1.kept.len(), 2);

        // Overlapping tighter box replaces the first box rather than duplicating it.
        let rev2 = build_revision(
            &run_dir,
            &first_run,
            1,
            &ReviseTarget::Region([16.0, 14.0, 90.0, 44.0]),
            "note2",
        )
        .unwrap();
        assert_eq!(rev2.regions.len(), 1);
        assert_eq!(rev2.regions[0].1, "note2");

        // Disjoint second box is appended alongside the first.
        let rev3 = build_revision(
            &run_dir,
            &first_run,
            1,
            &ReviseTarget::Region([200.0, 200.0, 300.0, 240.0]),
            "note3",
        )
        .unwrap();
        assert_eq!(rev3.regions.len(), 2);

        // Save revised paragraphs and ensure subsequent paragraph revision reads from revised.paras.json.
        let piece = run_dir.join("piece.pdf");
        fs::write(
            text_engine::paragraphs_file(&piece),
            r#"{"1": [["Hello world", "你好修订"]]}"#,
        )
        .unwrap();
        keep_revised(&run_dir, &piece).unwrap();

        let rev4 = build_revision(&run_dir, &first_run, 1, &ReviseTarget::Paragraph(0), "fix").unwrap();
        assert_eq!(rev4.notes.get(&0).map(String::as_str), Some("fix"));
        assert_eq!(rev4.kept, vec![("Hello world".to_string(), Some("你好修订".to_string()))]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn page_paragraphs_routes_scanned_page_to_ocr_and_rejects_out_of_range() {
        let dir = unique_temp_dir("page-paras");
        let scan = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/sample-scan.pdf");
        let found = page_paragraphs(&scan, 2, &dir).unwrap();
        assert_eq!(found["page"], 2);
        assert_eq!(found["engine"], "ocr");
        assert_eq!(found["paragraphs"], json!([]));

        let err = page_paragraphs(&scan, 99, &dir).unwrap_err();
        assert_eq!(err.error_type(), "PageRangeError");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn review_suspects_cancels_promptly_after_run_groups() {
        use crate::engine::shared::{ChunkStats, FinishStep, Progress, TranslatableItem};
        use crate::engine::translator::{ResponseHook, TokenUsage, TranslatorBackend};
        use std::sync::Mutex;
        use std::time::Duration;

        struct SlowCancelTranslator {
            cancel: Mutex<Option<Arc<AtomicBool>>>,
            review_mode: AtomicBool,
        }
        impl TranslatorBackend for SlowCancelTranslator {
            fn lang_out(&self) -> &str {
                "zh-CN"
            }
            fn supports_prompt(&self) -> bool {
                true
            }
            fn set_max_qps(&self, _qps: u32) {}
            fn set_response_hook(&self, _hook: ResponseHook) {}
            fn set_cancel(&self, cancel: Arc<AtomicBool>) {
                *self.cancel.lock().unwrap() = Some(cancel);
            }
            fn token_usage(&self) -> TokenUsage {
                TokenUsage::default()
            }
            fn translate(&self, text: &str, ignore_cache: bool) -> Result<String, EngineError> {
                self.llm_translate(text, ignore_cache, false)
            }
            fn llm_translate(
                &self,
                text: &str,
                _ignore_cache: bool,
                _request_json_mode: bool,
            ) -> Result<String, EngineError> {
                if text == "Hello" {
                    return Ok("你好".to_string());
                }
                if !self.review_mode.load(Ordering::Relaxed) {
                    return Ok(r#"["你好"]"#.to_string());
                }
                let start = Instant::now();
                while start.elapsed() < Duration::from_secs(5) {
                    if self
                        .cancel
                        .lock()
                        .unwrap()
                        .as_ref()
                        .is_some_and(|c| c.load(Ordering::Relaxed))
                    {
                        return Err(EngineError::new("Cancelled", "cancel requested"));
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Ok(r#"[{"index": 0, "keep": true, "reason": "slow"}]"#.to_string())
            }
        }

        struct OnePassDriver {
            read: bool,
        }
        impl ChunkDriver for OnePassDriver {
            fn stages(&self) -> &'static [(&'static str, f64)] {
                &[("Read", 50.0), ("Write", 50.0)]
            }
            fn read_next_page(&mut self) -> Result<Vec<TranslatableItem>, BridgeError> {
                self.read = true;
                Ok(vec![TranslatableItem {
                    text: "Hello world".to_string(),
                    styled: "Hello world".to_string(),
                    translation: None,
                    note: String::new(),
                    limit: 0,
                    continues: false,
                }])
            }
            fn apply_translations(&mut self, _wave: usize, _translations: &[Option<String>]) {}
            fn finish_pass(
                &mut self,
                _wave: usize,
                _cancel: &AtomicBool,
                _progress: &Progress,
            ) -> Result<FinishStep, BridgeError> {
                Ok(FinishStep::Done(ChunkStats::default()))
            }
        }

        let tr = Arc::new(SlowCancelTranslator {
            cancel: Mutex::new(None),
            review_mode: AtomicBool::new(false),
        });
        let settings = test_settings("zh-CN");
        let sessions = Sessions::with_translator(settings.clone(), tr.clone(), 2, false, "");
        let emit: Emit = Arc::new(|_| {});
        let cancel = Arc::new(AtomicBool::new(false));
        let group = Group {
            engine: "native".to_string(),
            pages: vec![1],
            target: PathBuf::from("/tmp/dummy.dual.pdf"),
            context: Map::new(),
            reused: None,
            revision: HashMap::new(),
        };

        // 1. Complete a normal translation pass (drops `Requests`).
        own_engine::run_groups(
            &sessions,
            &[group],
            &mut |_| Ok(Box::new(OnePassDriver { read: false })),
            false,
            &cancel,
            &emit,
        )
        .unwrap();

        // 2. Start post-pass model review against the slow backend and flip cancel after 50ms.
        tr.review_mode.store(true, Ordering::Relaxed);
        let cancel_bg = Arc::clone(&cancel);
        let killer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            cancel_bg.store(true, Ordering::Relaxed);
        });
        let items = vec![review::Item {
            page: 1,
            kind: "line".to_string(),
            text: "Uncertain untranslated line".to_string(),
        }];
        let mut ctx = HashMap::new();
        ctx.insert(1usize, "Uncertain untranslated line".to_string());

        let t0 = Instant::now();
        let mut backend = LiveBackend::new();
        let said = backend.review_suspects(&sessions, &settings, &items, &ctx, true, &cancel);
        let elapsed = t0.elapsed();
        killer.join().unwrap();

        assert!(said.is_empty(), "cancelled review must return empty map");
        assert!(
            elapsed < Duration::from_secs(1),
            "cancel during review must abort promptly (<1s), took {elapsed:?}"
        );
    }
}
