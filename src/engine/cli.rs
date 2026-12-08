//! [INPUT]: depends on `clap`, `serde_json`, `tokio`, `crate::{extract, interp, metrics, pdf, rawdict, render}`, and `crate::engine::{assets, config, document, errors, pdf_ops, protocol, server, upstream_data}`
//! [OUTPUT]: exports `PROG`, `EXIT_CODES`, `main_entry`, and `run_with_args`
//! [POS]: unified CLI and `--server` entry point for the standalone `brayer` native binary inside `engine/`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Args, CommandFactory, Parser, Subcommand, error::ErrorKind};
use serde_json::{Map, Value, json};

use crate::engine::assets;
use crate::engine::config;
use crate::engine::document;
use crate::engine::errors::{BridgeError, expand_user};
use crate::engine::pdf_ops;
use crate::engine::protocol::{
    self, CMD_REVISE, CMD_TRANSLATE, EV_CANCELLED, EV_CHECK, EV_DONE, EV_PROGRESS, EV_REPAIR,
    Emit, Writer,
};
use crate::engine::server;
use crate::engine::shared;
use crate::engine::upstream_data;
use crate::pdf::{Document, Object, ObjectId, PdfError};
use crate::{extract, interp, metrics, rawdict, render};

// ============================================================================
// Constants & Exit Code Contract
// ============================================================================

pub const PROG: &str = "brayer";

pub const EXIT_CODES: &[(i32, &str)] = &[
    (0, "success (check: the verdict is ok or repair)"),
    (
        1,
        "environment not usable: config, assets or runtime (run `brayer doctor`)",
    ),
    (
        2,
        "the job failed: translation error, quality gate refused, check verdict reject, unreadable PDF",
    ),
    (3, "cancelled (SIGINT/SIGTERM)"),
    (64, "usage error: unknown command or bad arguments"),
];

/// Error types indicating an environment/setup problem (exit 1) rather than a PDF failure (exit 2).
const ENVIRONMENT_ERRORS: &[&str] = &[
    "ConfigError",
    "UnsupportedTargetError",
    "AssetsError",
    "AssetMissing",
    "VisionError",
];

// ============================================================================
// Clap Argument Definitions
// ============================================================================

#[derive(Debug, Parser)]
#[command(
    name = PROG,
    about = "Pure-Rust PDF engine: render, extract, inspect, translate, and verify PDFs.",
    disable_version_flag = true
)]
struct Cli {
    /// Print the version as JSON and exit.
    #[arg(long)]
    version: bool,

    /// Run as the NDJSON stdio bridge server (used by the Electron app).
    #[arg(long)]
    server: bool,

    /// Engine config file for `--server` mode.
    #[arg(long)]
    config: Option<PathBuf>,

    /// Provider flag to force in `--server` mode (e.g. deepseek).
    #[arg(long)]
    engine: Option<String>,

    /// Cache/work directory for `--server` mode.
    #[arg(long = "work-dir")]
    work_dir: Option<PathBuf>,

    /// Log verbosity hint for `--server` mode (compatibility flag).
    #[arg(long = "log-level")]
    log_level: Option<String>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Args)]
struct EngineOpts {
    /// Engine config file (default ~/.config/pdf2zh/config.v3.toml).
    #[arg(long)]
    config: Option<PathBuf>,

    /// Provider to force, e.g. deepseek (see `schema`.engines).
    #[arg(long)]
    engine: Option<String>,

    /// Where chunk results are cached.
    #[arg(long = "work-dir")]
    work_dir: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Translate a PDF into a bilingual (original | Chinese) PDF.
    Translate {
        /// The source PDF.
        file: String,
        /// Only these pages, e.g. 1-5,9; the others stay in the original.
        #[arg(long)]
        pages: Option<String>,
        /// Directory for the result (default: the work dir).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Pages per chunk.
        #[arg(long, default_value_t = 10)]
        chunk: usize,
        /// Re-translation rounds for pages the gate flags.
        #[arg(long = "repair-rounds", default_value_t = 3)]
        repair_rounds: usize,
        /// Ask the model again for every paragraph.
        #[arg(long = "ignore-cache")]
        ignore_cache: bool,
        /// Skip the check (required for a non-Chinese target).
        #[arg(long = "no-quality-gate")]
        no_quality_gate: bool,
        /// Source language code (default from the config).
        #[arg(long = "lang-in")]
        lang_in: Option<String>,
        /// Target language code (default from the config).
        #[arg(long = "lang-out")]
        lang_out: Option<String>,
        /// Stream the bridge events to stdout as NDJSON.
        #[arg(long)]
        events: bool,
        #[command(flatten)]
        engine: EngineOpts,
        /// Nothing on stderr.
        #[arg(short, long)]
        quiet: bool,
    },

    /// Judge a translated PDF without translating: untranslated pages and lines.
    Check {
        /// A bilingual PDF made by pdf2zh (or by pdf2zh-next's dual mode).
        file: String,
        /// Judge only these pages.
        #[arg(long)]
        pages: Option<String>,
        /// Reject above this share of untranslated pages.
        #[arg(long = "max-bad-ratio", default_value_t = pdf_ops::MAX_BAD_RATIO)]
        max_bad_ratio: f64,
        /// Nothing on stderr.
        #[arg(short, long)]
        quiet: bool,
    },

    /// Render PDF pages to PNG images (offline, pure Rust, zero external dependencies).
    Render {
        /// The source PDF.
        file: String,
        /// Only these pages, e.g. 1-5,9 (default: all pages).
        #[arg(long)]
        pages: Option<String>,
        /// Target resolution in DPI (10..=1200).
        #[arg(long, default_value_t = 150.0)]
        dpi: f32,
        /// Output directory for PNG files (default: current directory).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Filename prefix (default: input PDF stem).
        #[arg(long)]
        prefix: Option<String>,
        /// Nothing on stderr.
        #[arg(short, long)]
        quiet: bool,
    },

    /// Extract structured text, headings, and tables from a PDF as Markdown, plain text, or JSON.
    Extract {
        /// The source PDF.
        file: String,
        /// Only these pages, e.g. 1-5,9 (default: all pages).
        #[arg(long)]
        pages: Option<String>,
        /// Output format: markdown, text, or json.
        #[arg(long, default_value = "markdown")]
        format: String,
        /// Write extracted content to this file (stdout still emits a JSON summary).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Write raw markdown/text directly to stdout instead of wrapping in JSON.
        #[arg(long)]
        raw: bool,
        /// Nothing on stderr.
        #[arg(short, long)]
        quiet: bool,
    },

    /// Describe a PDF and how `translate` would route its pages. Nothing is translated.
    Inspect {
        /// The source PDF.
        file: String,
        /// Only these pages.
        #[arg(long)]
        pages: Option<String>,
        /// Nothing on stderr.
        #[arg(short, long)]
        quiet: bool,
    },

    /// List where a page's paragraphs are, numbered as `revise --paragraph` names them. Nothing is translated.
    Paragraphs {
        /// The source PDF.
        file: String,
        /// The page, from 1.
        #[arg(long)]
        page: usize,
        /// Where chunk results are cached.
        #[arg(long = "work-dir")]
        work_dir: Option<PathBuf>,
        /// Nothing on stderr.
        #[arg(short, long)]
        quiet: bool,
    },

    /// Translate one page of a bilingual PDF again and patch it in: the whole page with --note, one paragraph (--paragraph, with --note), or a box to read with OCR and translate (--region).
    Revise {
        /// The source PDF the bilingual one was made from.
        file: String,
        /// The bilingual PDF to patch in place.
        #[arg(long)]
        deliverable: String,
        /// The page, from 1.
        #[arg(long)]
        page: usize,
        /// What is wrong; the model gets it as an instruction.
        #[arg(long, default_value = "")]
        note: String,
        /// Only this paragraph (see `paragraphs`); needs --note.
        #[arg(long)]
        paragraph: Option<usize>,
        /// x0,y0,x1,y1 in points on the source page: read with OCR and translate.
        #[arg(long)]
        region: Option<String>,
        /// Source language code (default from the config).
        #[arg(long = "lang-in")]
        lang_in: Option<String>,
        /// Target language code (default from the config).
        #[arg(long = "lang-out")]
        lang_out: Option<String>,
        /// Stream the bridge events to stdout as NDJSON.
        #[arg(long)]
        events: bool,
        #[command(flatten)]
        engine: EngineOpts,
        /// Nothing on stderr.
        #[arg(short, long)]
        quiet: bool,
    },

    /// Check that this machine can translate: runtime, config, assets, work dir.
    Doctor {
        #[command(flatten)]
        engine: EngineOpts,
        /// Nothing on stderr.
        #[arg(short, long)]
        quiet: bool,
    },

    /// Print this CLI's commands, arguments, exit codes and languages as JSON.
    Schema {
        /// Nothing on stderr.
        #[arg(short, long)]
        quiet: bool,
    },
}

// ============================================================================
// Structured Output Helper
// ============================================================================

struct OutputState {
    terminal: Option<Value>,
    last_pct: f64,
}

struct Output {
    writer: Arc<Writer>,
    events: bool,
    quiet: bool,
    state: Arc<Mutex<OutputState>>,
}

impl Output {
    fn new(writer: Arc<Writer>, events: bool, quiet: bool) -> Self {
        Self {
            writer,
            events,
            quiet,
            state: Arc::new(Mutex::new(OutputState {
                terminal: None,
                last_pct: -100.0,
            })),
        }
    }

    fn say(&self, line: &str) {
        if !self.quiet {
            eprintln!("{line}");
        }
    }

    fn result(&self, command: &str, payload: Map<String, Value>, code: i32) -> i32 {
        let mut obj = Map::new();
        obj.insert("command".to_string(), json!(command));
        obj.insert("ok".to_string(), json!(code == 0));
        obj.insert("exit_code".to_string(), json!(code));
        for (k, v) in payload {
            obj.insert(k, v);
        }
        self.writer.send(&Value::Object(obj));
        code
    }

    fn error_result(&self, command: &str, error_type: &str, message: &str, details: Option<Value>, code: i32) -> i32 {
        let mut payload = Map::new();
        payload.insert("error".to_string(), make_error_obj(error_type, message, details));
        self.result(command, payload, code)
    }

    fn bridge_emitter(&self) -> Emit {
        let writer = Arc::clone(&self.writer);
        let events = self.events;
        let quiet = self.quiet;
        let state = Arc::clone(&self.state);
        Arc::new(move |event: Value| {
            if events {
                writer.send(&event);
            }
            let name = event.get("ev").and_then(Value::as_str).unwrap_or("");
            if protocol::is_terminal_event(name) {
                let mut st = state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                st.terminal = Some(event);
                return;
            }
            if quiet {
                return;
            }
            match name {
                EV_PROGRESS => {
                    if let Some(pct) = event.get("overall_progress").and_then(Value::as_f64) {
                        let mut st = state
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        if pct - st.last_pct >= 5.0 {
                            st.last_pct = pct;
                            let stage = event.get("stage").and_then(Value::as_str).unwrap_or("");
                            eprintln!("{pct:5.1}%  {stage}");
                        }
                    }
                }
                "chunk_start" => {
                    let idx = event.get("chunk_index").map(Value::to_string).unwrap_or_default();
                    let total = event.get("chunk_total").map(Value::to_string).unwrap_or_default();
                    let engine = event.get("engine").and_then(Value::as_str).unwrap_or("");
                    let pages = event.get("pages").and_then(Value::as_str).unwrap_or("");
                    eprintln!("chunk {idx}/{total} {engine}: pages {pages}");
                }
                EV_CHECK => {
                    let bad = event
                        .get("bad_pages")
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len);
                    let dup = event.get("duplicated").and_then(Value::as_u64).unwrap_or(0);
                    let action = event.get("action").and_then(Value::as_str).unwrap_or("");
                    eprintln!("check: {bad} untranslated page(s), {dup} suspect line(s) ({action})");
                }
                EV_REPAIR => {
                    let pages = event
                        .get("pages")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("(all, cache bypassed)");
                    eprintln!("repair: pages {pages}");
                }
                _ => {}
            }
        })
    }

    fn take_terminal(&self) -> Option<Value> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .terminal
            .take()
    }
}

fn make_error_obj(error_type: &str, message: &str, details: Option<Value>) -> Value {
    let mut err = Map::new();
    err.insert("error_type".to_string(), json!(error_type));
    err.insert("message".to_string(), json!(message));
    if let Some(d) = details {
        let keep = match &d {
            Value::Null => false,
            Value::String(s) => !s.is_empty(),
            _ => true,
        };
        if keep {
            err.insert("details".to_string(), d);
        }
    }
    Value::Object(err)
}

// ============================================================================
// Entry Points
// ============================================================================

/// Main process entry point called by `src/bin/brayer.rs`.
pub fn main_entry() -> i32 {
    protocol::bypass_proxy_for_local_hosts();
    assets::migrate_legacy_cache_if_needed();
    let writer = match Writer::claim_stdout() {
        Ok(w) => Arc::new(w),
        Err(err) => {
            eprintln!("brayer: failed to claim stdout: {err}");
            Arc::new(Writer::from_writer(Box::new(std::io::stdout())))
        }
    };
    run_with_args(std::env::args_os(), writer)
}

/// Parses `args` and executes either `--server` mode or a CLI subcommand, emitting NDJSON
/// exclusively through `writer`.
pub fn run_with_args<I, T>(args: I, writer: Arc<Writer>) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let parsed = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(err) => match err.kind() {
            ErrorKind::DisplayHelp => {
                eprint!("{err}");
                return 0;
            }
            _ => {
                let msg = err.to_string();
                eprint!("{msg}");
                let out = Output::new(writer, false, true);
                return out.error_result("usage", "UsageError", msg.trim(), None, 64);
            }
        },
    };

    if parsed.server {
        return run_server_mode(writer, parsed.config, parsed.engine, parsed.work_dir);
    }

    if parsed.version {
        let out = Output::new(writer, false, true);
        let mut payload = Map::new();
        payload.insert("version".to_string(), json!(protocol::BRIDGE_VERSION));
        return out.result("version", payload, 0);
    }

    let Some(command) = parsed.command else {
        let mut help_cmd = Cli::command();
        let _ = help_cmd.write_help(&mut std::io::stderr());
        eprintln!();
        let out = Output::new(writer, false, true);
        return out.error_result("usage", "UsageError", "no command given", None, 64);
    };

    let (cmd_name, events, quiet, file_arg) = match &command {
        Commands::Translate { file, events, quiet, .. } => ("translate", *events, *quiet, Some(file.as_str())),
        Commands::Check { file, quiet, .. } => ("check", false, *quiet, Some(file.as_str())),
        Commands::Render { file, quiet, .. } => ("render", false, *quiet, Some(file.as_str())),
        Commands::Extract { file, quiet, .. } => ("extract", false, *quiet, Some(file.as_str())),
        Commands::Inspect { file, quiet, .. } => ("inspect", false, *quiet, Some(file.as_str())),
        Commands::Paragraphs { file, quiet, .. } => ("paragraphs", false, *quiet, Some(file.as_str())),
        Commands::Revise { file, events, quiet, .. } => ("revise", *events, *quiet, Some(file.as_str())),
        Commands::Doctor { quiet, .. } => ("doctor", false, *quiet, None),
        Commands::Schema { quiet } => ("schema", false, *quiet, None),
    };

    let out = Output::new(writer, events, quiet);

    if let Some(raw_file) = file_arg {
        let expanded = expand_user(Path::new(raw_file));
        if !expanded.is_file() {
            return out.error_result(
                cmd_name,
                "UsageError",
                &format!("no such file: {raw_file}"),
                None,
                64,
            );
        }
    }

    let dispatched = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match command {
        Commands::Translate {
            file,
            pages,
            out: out_dir,
            chunk,
            repair_rounds,
            ignore_cache,
            no_quality_gate,
            lang_in,
            lang_out,
            engine,
            ..
        } => cmd_translate(
            &file,
            pages,
            out_dir,
            chunk,
            repair_rounds,
            ignore_cache,
            no_quality_gate,
            lang_in,
            lang_out,
            engine,
            &out,
        ),
        Commands::Check {
            file,
            pages,
            max_bad_ratio,
            ..
        } => cmd_check(&file, pages, max_bad_ratio, &out),
        Commands::Render {
            file,
            pages,
            dpi,
            out: out_dir,
            prefix,
            ..
        } => cmd_render(&file, pages, dpi, out_dir, prefix, &out),
        Commands::Extract {
            file,
            pages,
            format,
            out: out_file,
            raw,
            ..
        } => cmd_extract(&file, pages, &format, out_file, raw, &out),
        Commands::Inspect { file, pages, .. } => cmd_inspect(&file, pages, &out),
        Commands::Paragraphs {
            file,
            page,
            work_dir,
            ..
        } => cmd_paragraphs(&file, page, work_dir, &out),
        Commands::Revise {
            file,
            deliverable,
            page,
            note,
            paragraph,
            region,
            lang_in,
            lang_out,
            engine,
            ..
        } => cmd_revise(
            &file,
            &deliverable,
            page,
            &note,
            paragraph,
            region,
            lang_in,
            lang_out,
            engine,
            &out,
        ),
        Commands::Doctor { engine, .. } => cmd_doctor(engine, &out),
        Commands::Schema { .. } => cmd_schema(&out),
    }));

    match dispatched {
        Ok(code) => code,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unexpected internal panic".to_string()
            };
            out.error_result(cmd_name, "InternalError", &msg, None, 2)
        }
    }
}

fn build_runtime() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("failed to build tokio runtime: {e}"))
}

fn run_server_mode(
    writer: Arc<Writer>,
    config_file: Option<PathBuf>,
    engine: Option<String>,
    work_dir: Option<PathBuf>,
) -> i32 {
    let rt = match build_runtime() {
        Ok(rt) => rt,
        Err(msg) => {
            eprintln!("brayer: {msg}");
            return 1;
        }
    };
    rt.block_on(server::serve(writer, config_file, engine, work_dir))
}

// ============================================================================
// Subcommand Implementations
// ============================================================================

fn land_assets(out: &Output) -> Option<Map<String, Value>> {
    let bundle = assets::bundle_dir();
    let cache = assets::cache_dir();
    let result = assets::land(&bundle, &cache);
    if result.get("status").and_then(Value::as_str) == Some("landed") {
        let copied = result.get("copied").and_then(Value::as_u64).unwrap_or(0);
        let verified = result.get("verified").and_then(Value::as_u64).unwrap_or(0);
        out.say(&format!(
            "assets: copied {copied}, verified {verified} into {}",
            cache.display()
        ));
    }
    let failed = result.get("failed").and_then(Value::as_u64).unwrap_or(0);
    if failed > 0 {
        let mut payload = Map::new();
        payload.insert("status".to_string(), json!("error"));
        payload.insert(
            "error".to_string(),
            make_error_obj(
                "AssetsError",
                &format!("{failed} asset(s) failed to land"),
                Some(result),
            ),
        );
        return Some(payload);
    }
    None
}

fn resolve_cli_path(raw: &Path) -> PathBuf {
    let expanded = expand_user(raw);
    fs::canonicalize(&expanded).unwrap_or_else(|_| document::absolute_path(&expanded))
}

#[allow(clippy::too_many_arguments)]
fn cmd_translate(
    file: &str,
    pages: Option<String>,
    out_dir: Option<PathBuf>,
    chunk: usize,
    repair_rounds: usize,
    ignore_cache: bool,
    no_quality_gate: bool,
    lang_in: Option<String>,
    lang_out: Option<String>,
    engine: EngineOpts,
    out: &Output,
) -> i32 {
    if let Some(err_payload) = land_assets(out) {
        return out.result("translate", err_payload, 1);
    }
    let pdf = resolve_cli_path(Path::new(file));
    let mut cmd = Map::new();
    cmd.insert("cmd".to_string(), json!(CMD_TRANSLATE));
    cmd.insert("file".to_string(), json!(pdf.to_string_lossy()));
    if let Some(p) = pages {
        cmd.insert("pages".to_string(), json!(p));
    }
    if let Some(dir) = out_dir {
        cmd.insert(
            "output_dir".to_string(),
            json!(resolve_cli_path(&dir).to_string_lossy()),
        );
    }
    cmd.insert("chunk".to_string(), json!(chunk));
    cmd.insert("repair_rounds".to_string(), json!(repair_rounds));
    cmd.insert("ignore_cache".to_string(), json!(ignore_cache));
    cmd.insert("quality_gate".to_string(), json!(!no_quality_gate));
    if let Some(li) = lang_in {
        cmd.insert("lang_in".to_string(), json!(li));
    }
    if let Some(lo) = lang_out {
        cmd.insert("lang_out".to_string(), json!(lo));
    }
    let name = pdf
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(file);
    run_bridge_job("translate", &format!("translating {name}"), Value::Object(cmd), engine, out)
}

#[allow(clippy::too_many_arguments)]
fn cmd_revise(
    file: &str,
    deliverable: &str,
    page: usize,
    note: &str,
    paragraph: Option<usize>,
    region: Option<String>,
    lang_in: Option<String>,
    lang_out: Option<String>,
    engine: EngineOpts,
    out: &Output,
) -> i32 {
    if paragraph.is_some() && region.is_some() {
        return out.error_result(
            "revise",
            "UsageError",
            "--paragraph and --region name two targets; give one",
            None,
            64,
        );
    }

    let target: Option<Value> = if let Some(idx) = paragraph {
        Some(json!({ "paragraph": idx }))
    } else if let Some(ref raw_box) = region {
        let mut coords = Vec::new();
        for part in raw_box.split(',') {
            match part.trim().parse::<f64>() {
                Ok(v) if v.is_finite() => coords.push(v),
                Ok(_) => {
                    return out.error_result(
                        "revise",
                        "UsageError",
                        "--region takes finite x0,y0,x1,y1 in points",
                        None,
                        64,
                    );
                }
                Err(err) => {
                    return out.error_result(
                        "revise",
                        "UsageError",
                        &format!("--region takes x0,y0,x1,y1 in points: {err}"),
                        None,
                        64,
                    );
                }
            }
        }
        Some(json!({ "region": coords }))
    } else {
        None
    };

    if let Some(err_payload) = land_assets(out) {
        return out.result("revise", err_payload, 1);
    }

    let pdf = resolve_cli_path(Path::new(file));
    let dual = resolve_cli_path(Path::new(deliverable));
    let mut cmd = Map::new();
    cmd.insert("cmd".to_string(), json!(CMD_REVISE));
    cmd.insert("file".to_string(), json!(pdf.to_string_lossy()));
    cmd.insert("deliverable".to_string(), json!(dual.to_string_lossy()));
    cmd.insert("page".to_string(), json!(page));
    cmd.insert("note".to_string(), json!(note));
    if let Some(t) = target {
        cmd.insert("target".to_string(), t);
    }
    if let Some(li) = lang_in {
        cmd.insert("lang_in".to_string(), json!(li));
    }
    if let Some(lo) = lang_out {
        cmd.insert("lang_out".to_string(), json!(lo));
    }
    let name = pdf
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(file);
    run_bridge_job(
        "revise",
        &format!("revising page {page} of {name}"),
        Value::Object(cmd),
        engine,
        out,
    )
}

fn run_bridge_job(
    name: &str,
    saying: &str,
    command: Value,
    engine: EngineOpts,
    out: &Output,
) -> i32 {
    let rt = match build_runtime() {
        Ok(rt) => rt,
        Err(msg) => {
            return out.error_result(name, "RuntimeError", &msg, None, 1);
        }
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let emit = out.bridge_emitter();
    let quiet = out.quiet;

    out.say(saying);

    rt.block_on(async {
        let cancel_sig = Arc::clone(&cancel);
        let sig_task = tokio::spawn(async move {
            server::wait_for_termination_signal().await;
            if !quiet {
                eprintln!("cancelling ...");
            }
            cancel_sig.store(true, Ordering::SeqCst);
        });

        server::run_one_command(
            command,
            emit,
            engine.config,
            engine.engine,
            engine.work_dir,
            Arc::clone(&cancel),
        )
        .await;
        sig_task.abort();
    });

    let event = out
        .take_terminal()
        .unwrap_or_else(|| protocol::error_event("", "no terminal event", "BridgeError", ""));

    let ev = event.get("ev").and_then(Value::as_str).unwrap_or("");
    if ev == EV_DONE {
        let deliv = event.get("deliverable").and_then(Value::as_str).unwrap_or("");
        out.say(&format!("done: {deliv}"));
        let mut payload = Map::new();
        payload.insert("status".to_string(), json!("done"));
        for key in ["deliverable", "input", "report"] {
            if let Some(v) = event.get(key) {
                payload.insert(key.to_string(), v.clone());
            }
        }
        return out.result(name, payload, 0);
    }

    if ev == EV_CANCELLED {
        let mut payload = Map::new();
        payload.insert("status".to_string(), json!("cancelled"));
        return out.result(name, payload, 3);
    }

    let error_type = event
        .get("error_type")
        .and_then(Value::as_str)
        .unwrap_or("BridgeError");
    let message = event
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("command failed");
    let details: Option<Value> = event.get("details").and_then(|v| match v {
        Value::String(s) if !s.is_empty() => {
            Some(serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone())))
        }
        Value::String(_) | Value::Null => None,
        other => Some(other.clone()),
    });

    out.say(&format!("error {error_type}: {message}"));
    let code = if ENVIRONMENT_ERRORS.contains(&error_type) {
        1
    } else {
        2
    };
    let mut payload = Map::new();
    payload.insert("status".to_string(), json!("error"));
    payload.insert(
        "error".to_string(),
        make_error_obj(error_type, message, details),
    );
    out.result(name, payload, code)
}

fn cmd_check(file: &str, pages: Option<String>, max_bad_ratio: f64, out: &Output) -> i32 {
    let pdf = resolve_cli_path(Path::new(file));
    let verdict = match pdf_ops::judge(&pdf, None, pages.as_deref(), max_bad_ratio) {
        Ok(v) => v.as_json(),
        Err(err) => return handle_cli_error("check", err, out),
    };
    let action = verdict.get("action").and_then(Value::as_str).unwrap_or("");
    let rejected = action == "reject";
    let bad_len = verdict
        .get("bad_pages")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let judged = verdict.get("judged_pages").and_then(Value::as_u64).unwrap_or(0);
    out.say(&format!(
        "{action}: {bad_len} untranslated of {judged} judged page(s)"
    ));
    let mut payload = Map::new();
    payload.insert("verdict".to_string(), verdict);
    out.result("check", payload, if rejected { 2 } else { 0 })
}

fn cmd_paragraphs(file: &str, page: usize, work_dir: Option<PathBuf>, out: &Output) -> i32 {
    if let Some(err_payload) = land_assets(out) {
        return out.result("paragraphs", err_payload, 1);
    }
    let pdf = resolve_cli_path(Path::new(file));
    let work = work_dir
        .map(|p| expand_user(&p))
        .unwrap_or_else(server::default_work_dir);
    let found = match document::page_paragraphs(&pdf, page, &work) {
        Ok(v) => v,
        Err(err) => return handle_cli_error("paragraphs", err, out),
    };
    let engine = found.get("engine").and_then(Value::as_str).unwrap_or("");
    let count = found
        .get("paragraphs")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    out.say(&format!("page {page}: {engine}, {count} paragraph(s)"));
    let payload = found.as_object().cloned().unwrap_or_default();
    out.result("paragraphs", payload, 0)
}

fn cmd_render(
    file: &str,
    pages: Option<String>,
    dpi: f32,
    out_dir: Option<PathBuf>,
    prefix: Option<String>,
    out: &Output,
) -> i32 {
    if !dpi.is_finite() || !(10.0..=1200.0).contains(&dpi) {
        return out.error_result(
            "render",
            "UsageError",
            &format!("--dpi must be between 10 and 1200 (got {dpi})"),
            None,
            64,
        );
    }

    let pdf = resolve_cli_path(Path::new(file));
    let doc = match Document::load(&pdf) {
        Ok(d) => d,
        Err(PdfError::Encrypted(_)) => {
            return out.error_result(
                "render",
                "EncryptedPDF",
                "the PDF is password-protected",
                None,
                2,
            );
        }
        Err(err) => return handle_cli_error("render", BridgeError::from(err), out),
    };

    let total = doc.get_pages().len();
    if total == 0 {
        return out.error_result("render", "PdfError", "the PDF has no pages", None, 2);
    }

    let wanted = if let Some(ref spec) = pages {
        match pdf_ops::parse_pages(spec, total) {
            Ok(w) => w,
            Err(err) => return handle_cli_error("render", err, out),
        }
    } else {
        (1..=total).collect()
    };

    let dest_dir = out_dir
        .map(|p| expand_user(&p))
        .unwrap_or_else(|| PathBuf::from("."));
    if let Err(err) = fs::create_dir_all(&dest_dir) {
        return out.error_result(
            "render",
            "IoError",
            &format!("failed to create output directory {}: {err}", dest_dir.display()),
            None,
            2,
        );
    }
    let dest_dir = fs::canonicalize(&dest_dir).unwrap_or_else(|_| document::absolute_path(&dest_dir));

    let stem = prefix.filter(|s| !s.trim().is_empty()).unwrap_or_else(|| {
        pdf.file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("page")
            .to_string()
    });
    let pad = total.to_string().len();

    let render_one = |page_num: usize,
                      font_cache: &mut render::glyph::RenderFontCache|
     -> Result<Value, String> {
        let rendered = render::render_page_png_with_cache(&doc, page_num - 1, dpi, font_cache)
            .map_err(|e| format!("page {page_num}: {e}"))?;
        let filename = format!("{stem}-p{page_num:0pad$}.png");
        let target = dest_dir.join(&filename);
        fs::write(&target, &rendered.png)
            .map_err(|e| format!("failed to write {}: {e}", target.display()))?;
        Ok(json!({
            "page": page_num,
            "path": target.to_string_lossy(),
            "width": rendered.width,
            "height": rendered.height,
            "bytes": rendered.png.len(),
        }))
    };

    let mut files: Vec<Value> = Vec::with_capacity(wanted.len());
    if wanted.len() < 2 {
        let mut cache = render::glyph::RenderFontCache::new();
        for &page_num in &wanted {
            match render_one(page_num, &mut cache) {
                Ok(entry) => files.push(entry),
                Err(msg) => return out.error_result("render", "RenderError", &msg, None, 2),
            }
        }
    } else {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .clamp(2, 8)
            .min(wanted.len());
        let chunk_size = wanted.len().div_ceil(workers);
        let mut results: Vec<Result<Vec<Value>, String>> = Vec::with_capacity(workers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = wanted
                .chunks(chunk_size)
                .map(|slice| {
                    scope.spawn(move || {
                        let mut cache = render::glyph::RenderFontCache::new();
                        let mut part = Vec::with_capacity(slice.len());
                        for &page_num in slice {
                            part.push(render_one(page_num, &mut cache)?);
                        }
                        Ok(part)
                    })
                })
                .collect();
            for handle in handles {
                match handle.join() {
                    Ok(res) => results.push(res),
                    Err(_) => results.push(Err("render worker panicked".to_string())),
                }
            }
        });
        for res in results {
            match res {
                Ok(part) => files.extend(part),
                Err(msg) => return out.error_result("render", "RenderError", &msg, None, 2),
            }
        }
    }

    out.say(&format!(
        "rendered {} page(s) at {dpi:.0} dpi -> {}",
        files.len(),
        dest_dir.display()
    ));

    let mut payload = Map::new();
    payload.insert("file".to_string(), json!(pdf.to_string_lossy()));
    payload.insert("out_dir".to_string(), json!(dest_dir.to_string_lossy()));
    payload.insert("dpi".to_string(), json!(dpi));
    payload.insert("total_pages".to_string(), json!(total));
    payload.insert("rendered".to_string(), json!(files.len()));
    payload.insert("files".to_string(), Value::Array(files));
    out.result("render", payload, 0)
}

fn cmd_extract(
    file: &str,
    pages: Option<String>,
    format: &str,
    out_file: Option<PathBuf>,
    raw: bool,
    out: &Output,
) -> i32 {
    let fmt = match format.to_ascii_lowercase().as_str() {
        "markdown" | "md" => "markdown",
        "text" | "txt" => "text",
        "json" => "json",
        other => {
            return out.error_result(
                "extract",
                "UsageError",
                &format!("unknown --format '{other}' (expected markdown, text, or json)"),
                None,
                64,
            );
        }
    };

    let pdf = resolve_cli_path(Path::new(file));
    let doc = match Document::load(&pdf) {
        Ok(d) => d,
        Err(PdfError::Encrypted(_)) => {
            return out.error_result(
                "extract",
                "EncryptedPDF",
                "the PDF is password-protected",
                None,
                2,
            );
        }
        Err(err) => return handle_cli_error("extract", BridgeError::from(err), out),
    };

    let total = doc.get_pages().len();
    let wanted = if let Some(ref spec) = pages {
        match pdf_ops::parse_pages(spec, total) {
            Ok(w) => Some(w),
            Err(err) => return handle_cli_error("extract", err, out),
        }
    } else {
        None
    };

    let extracted = extract::extract_document(&doc, wanted.as_deref());
    let table_count: usize = extracted.pages.iter().map(|p| p.tables.len()).sum();

    if let Some(target_raw) = out_file {
        let target = expand_user(&target_raw);
        if let Some(parent) = target.parent()
            && !parent.as_os_str().is_empty()
            && let Err(err) = fs::create_dir_all(parent)
        {
            return out.error_result(
                "extract",
                "IoError",
                &format!("failed to create directory {}: {err}", parent.display()),
                None,
                2,
            );
        }
        let content = match fmt {
            "markdown" => extracted.to_markdown(),
            "text" => extracted.to_text(),
            "json" => match serde_json::to_string_pretty(&extracted) {
                Ok(s) => s,
                Err(err) => {
                    return out.error_result(
                        "extract",
                        "InternalError",
                        &format!("failed to serialize JSON: {err}"),
                        None,
                        2,
                    );
                }
            },
            _ => unreachable!(),
        };
        if let Err(err) = fs::write(&target, &content) {
            return out.error_result(
                "extract",
                "IoError",
                &format!("failed to write {}: {err}", target.display()),
                None,
                2,
            );
        }
        let abs_target = fs::canonicalize(&target).unwrap_or_else(|_| document::absolute_path(&target));
        out.say(&format!(
            "extracted {} page(s) ({fmt}, {table_count} table(s)) -> {}",
            extracted.pages.len(),
            abs_target.display()
        ));
        let mut payload = Map::new();
        payload.insert("file".to_string(), json!(pdf.to_string_lossy()));
        payload.insert("format".to_string(), json!(fmt));
        payload.insert("output".to_string(), json!(abs_target.to_string_lossy()));
        payload.insert("total_pages".to_string(), json!(extracted.page_count));
        payload.insert("extracted_pages".to_string(), json!(extracted.pages.len()));
        payload.insert("tables".to_string(), json!(table_count));
        payload.insert("chars".to_string(), json!(content.chars().count()));
        return out.result("extract", payload, 0);
    }

    if raw && fmt != "json" {
        let content = if fmt == "markdown" {
            extracted.to_markdown()
        } else {
            extracted.to_text()
        };
        out.say(&format!(
            "extracted {} page(s) ({fmt}, {table_count} table(s))",
            extracted.pages.len()
        ));
        out.writer.write_raw(&content);
        return 0;
    }

    out.say(&format!(
        "extracted {} page(s) ({fmt}, {table_count} table(s))",
        extracted.pages.len()
    ));
    let mut payload = Map::new();
    payload.insert("file".to_string(), json!(pdf.to_string_lossy()));
    payload.insert("format".to_string(), json!(fmt));
    payload.insert("total_pages".to_string(), json!(extracted.page_count));
    payload.insert("extracted_pages".to_string(), json!(extracted.pages.len()));
    payload.insert("tables".to_string(), json!(table_count));
    match fmt {
        "markdown" => {
            payload.insert("markdown".to_string(), json!(extracted.to_markdown()));
        }
        "text" => {
            payload.insert("text".to_string(), json!(extracted.to_text()));
        }
        "json" => {
            payload.insert(
                "pages".to_string(),
                serde_json::to_value(&extracted.pages).unwrap_or(Value::Array(Vec::new())),
            );
        }
        _ => unreachable!(),
    }
    out.result("extract", payload, 0)
}

fn cmd_inspect(file: &str, pages: Option<String>, out: &Output) -> i32 {
    let pdf = resolve_cli_path(Path::new(file));
    let doc = match Document::load(&pdf) {
        Ok(d) => d,
        Err(PdfError::Encrypted(_)) => {
            let mut payload = Map::new();
            payload.insert("file".to_string(), json!(pdf.to_string_lossy()));
            payload.insert(
                "error".to_string(),
                make_error_obj("EncryptedPDF", "the PDF is password-protected", None),
            );
            return out.result("inspect", payload, 2);
        }
        Err(err) => return handle_cli_error("inspect", BridgeError::from(err), out),
    };

    let page_ids: Vec<ObjectId> = doc.get_pages().into_values().collect();
    let total = page_ids.len();
    let bytes = fs::metadata(&pdf).map_or(0, |m| m.len());
    let title = extract_pdf_title(&doc);
    let page_size_pt: Option<[f64; 2]> = page_ids.first().map(|&pid| {
        let (r, _) = interp::page_box(&doc, pid);
        let w = (f64::from(r[2] - r[0]).max(0.0) * 10.0).round() / 10.0;
        let h = (f64::from(r[3] - r[1]).max(0.0) * 10.0).round() / 10.0;
        [w, h]
    });

    let mut rotated: Vec<usize> = Vec::new();
    for (idx, &pid) in page_ids.iter().enumerate() {
        let (_, rot) = interp::page_box(&doc, pid);
        if rot != 0 || page_needs_sideways_turn(&doc, pid) {
            rotated.push(idx + 1);
        }
    }
    drop(doc);

    let wanted = if let Some(ref spec) = pages {
        match pdf_ops::parse_pages(spec, total) {
            Ok(w) => w,
            Err(err) => return handle_cli_error("inspect", err, out),
        }
    } else {
        (1..=total).collect()
    };

    let route = match pdf_ops::route_pages(&pdf, &wanted) {
        Ok(r) => r,
        Err(err) => return handle_cli_error("inspect", err, out),
    };
    let native_pages: Vec<usize> = wanted
        .iter()
        .copied()
        .filter(|p| route.get(p).map(String::as_str) == Some("native"))
        .collect();
    let ocr_pages: Vec<usize> = wanted
        .iter()
        .copied()
        .filter(|p| route.get(p).map(String::as_str) == Some("ocr"))
        .collect();

    let primary_font = match pdf_ops::primary_font_family(&pdf) {
        Ok(f) => f,
        Err(err) => return handle_cli_error("inspect", err, out),
    };
    let formula_override = match pdf_ops::formula_font_override(&pdf) {
        Ok(f) => f,
        Err(err) => return handle_cli_error("inspect", err, out),
    };
    let cache_key = match pdf_ops::sha256_short(&pdf) {
        Ok(k) => k,
        Err(err) => return handle_cli_error("inspect", err, out),
    };

    let native_str = pdf_ops::compress_pages(&native_pages);
    let ocr_str = pdf_ops::compress_pages(&ocr_pages);
    let chunks_at_default = native_pages.len().div_ceil(10) + ocr_pages.len().div_ceil(10);

    let mut payload = Map::new();
    payload.insert("file".to_string(), json!(pdf.to_string_lossy()));
    payload.insert("bytes".to_string(), json!(bytes));
    payload.insert("pages".to_string(), json!(total));
    payload.insert("title".to_string(), json!(title));
    payload.insert("page_size_pt".to_string(), json!(page_size_pt));
    payload.insert("rotated_pages".to_string(), json!(pdf_ops::compress_pages(&rotated)));
    payload.insert("selected_pages".to_string(), json!(pdf_ops::compress_pages(&wanted)));
    payload.insert(
        "routes".to_string(),
        json!({
            "native": native_str,
            "ocr": ocr_str,
        }),
    );
    payload.insert("chunks_at_default_size".to_string(), json!(chunks_at_default));
    payload.insert("primary_font_family".to_string(), json!(primary_font));
    payload.insert("formula_font_override".to_string(), json!(formula_override));
    payload.insert("cache_key".to_string(), json!(cache_key));

    out.say(&format!(
        "{total} page(s); native {}, ocr {}",
        if native_str.is_empty() { "-" } else { &native_str },
        if ocr_str.is_empty() { "-" } else { &ocr_str },
    ));
    out.result("inspect", payload, 0)
}

fn cmd_doctor(engine: EngineOpts, out: &Output) -> i32 {
    let mut checks: Vec<Value> = Vec::new();
    let mut all_blocking_ok = true;

    let mut push_check = |name: &str, ok: bool, detail: Value, fix: Option<String>, blocking: bool| {
        if blocking && !ok {
            all_blocking_ok = false;
        }
        let mut item = Map::new();
        item.insert("name".to_string(), json!(name));
        item.insert("ok".to_string(), json!(ok));
        item.insert("blocking".to_string(), json!(blocking));
        item.insert("detail".to_string(), detail.clone());
        if !ok
            && let Some(hint) = fix
        {
            item.insert("fix".to_string(), json!(hint));
        }
        checks.push(Value::Object(item));
        let tag = if ok {
            "ok  "
        } else if blocking {
            "FAIL"
        } else {
            "warn"
        };
        let detail_str = match &detail {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        out.say(&format!("{tag}  {name}: {detail_str}"));
    };

    let exe = std::env::current_exe()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    push_check(
        "runtime",
        true,
        json!(format!("native {} ({exe})", protocol::BRIDGE_VERSION)),
        None,
        true,
    );

    match config::load_settings(engine.config.as_deref(), engine.engine.as_deref(), None) {
        Ok(loaded) => {
            let summary = config::describe(&loaded);
            let lang_out = loaded.settings.translation.lang_out.clone();
            push_check("config", true, summary, None, true);
            push_check(
                "target language",
                pdf_ops::GATE_LANGUAGES.contains(&lang_out.as_str()),
                json!(lang_out),
                Some(format!(
                    "the quality gate judges only {}; translate with --no-quality-gate",
                    pdf_ops::GATE_LANGUAGES.join(", ")
                )),
                false,
            );
        }
        Err(err) => {
            push_check(
                "config",
                false,
                json!(err.to_string()),
                Some(format!(
                    "write {} or pass --config (the app's settings page writes it)",
                    config::default_config_file().display()
                )),
                true,
            );
        }
    }

    let state = assets::status(&assets::bundle_dir(), &assets::cache_dir());
    let ready = state.get("model").and_then(Value::as_bool).unwrap_or(false)
        || state.get("bundled").and_then(Value::as_bool).unwrap_or(false);
    push_check(
        "assets",
        ready,
        state,
        Some("open the app once, or set PDF2ZH_ASSETS_DIR to the bundled assets folder".to_string()),
        false,
    );

    let ort_path = shared::ort_dylib_path();
    let ocr_present = assets::ocr_model_paths()
        .iter()
        .filter(|p| p.is_file())
        .count();
    push_check(
        "onnxruntime",
        ort_path.is_some(),
        json!({
            "dylib": ort_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "ocr_models": ocr_present,
            "ocr_models_expected": assets::OCR_MODELS.len(),
        }),
        Some("place libonnxruntime.dylib / onnxruntime.dll beside brayer or set PDF2ZH_ORT_DYLIB".to_string()),
        true,
    );

    let work = engine
        .work_dir
        .map(|p| expand_user(&p))
        .unwrap_or_else(server::default_work_dir);
    let probe_res = (|| -> std::io::Result<()> {
        fs::create_dir_all(&work)?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let probe = work.join(format!(".pdf2zh-doctor-probe-{}-{nonce}", std::process::id()));
        fs::write(&probe, b"ok")?;
        let _ = fs::remove_file(&probe);
        Ok(())
    })();
    match probe_res {
        Ok(()) => push_check("work dir", true, json!(work.to_string_lossy()), None, true),
        Err(err) => push_check(
            "work dir",
            false,
            json!(format!("{}: {err}", work.display())),
            Some("pass --work-dir or set PDF2ZH_APP_WORK_DIR".to_string()),
            true,
        ),
    }

    let cache_stats = crate::engine::translator::TranslationCache::default_path().stats();
    push_check(
        "translation cache",
        true,
        json!({
            "path": cache_stats.path.to_string_lossy(),
            "exists": cache_stats.exists,
            "entries": cache_stats.entries,
            "payload_bytes": cache_stats.payload_bytes,
            "file_bytes": cache_stats.file_bytes,
            "max_entries": cache_stats.max_entries,
            "max_bytes": cache_stats.max_bytes,
        }),
        None,
        false,
    );

    let mut payload = Map::new();
    payload.insert("checks".to_string(), Value::Array(checks));
    out.result("doctor", payload, if all_blocking_ok { 0 } else { 1 })
}

fn cmd_schema(out: &Output) -> i32 {
    let root = Cli::command();
    let mut commands = Map::new();
    for sub in root.get_subcommands() {
        let name = sub.get_name();
        let help = sub
            .get_about()
            .map(|s| s.to_string())
            .unwrap_or_default();
        let mut arguments = Vec::new();
        for arg in sub.get_arguments() {
            if arg.get_id() == "help" || arg.get_id() == "version" {
                continue;
            }
            let positional = arg.is_positional();
            let arg_name = if positional {
                arg.get_id().to_string()
            } else if let Some(long) = arg.get_long() {
                format!("--{long}")
            } else if let Some(short) = arg.get_short() {
                format!("-{short}")
            } else {
                arg.get_id().to_string()
            };
            let arg_help = arg
                .get_help()
                .map(|s| s.to_string())
                .unwrap_or_default();
            let default_val = arg
                .get_default_values()
                .first()
                .map(|v| Value::String(v.to_string_lossy().into_owned()))
                .unwrap_or(Value::Null);
            arguments.push(json!({
                "name": arg_name,
                "positional": positional,
                "help": arg_help,
                "default": default_val,
            }));
        }
        commands.insert(
            name.to_string(),
            json!({
                "help": help,
                "arguments": arguments,
            }),
        );
    }

    let mut exit_codes = Map::new();
    for &(code, desc) in EXIT_CODES {
        exit_codes.insert(code.to_string(), json!(desc));
    }

    let mut payload = Map::new();
    payload.insert("version".to_string(), json!(protocol::BRIDGE_VERSION));
    payload.insert(
        "stdout".to_string(),
        json!(
            "JSON only; one result object last ({command, ok, exit_code, ...}); \
             `translate --events` streams bridge events (NDJSON) before it"
        ),
    );
    payload.insert("exit_codes".to_string(), Value::Object(exit_codes));
    payload.insert("commands".to_string(), Value::Object(commands));
    payload.insert(
        "events".to_string(),
        json!("README.md; terminal events: done, cancelled, error"),
    );
    payload.insert("engines".to_string(), json!(config::ENGINE_FLAGS));
    payload.insert("gate_languages".to_string(), json!(pdf_ops::GATE_LANGUAGES));
    payload.insert("languages".to_string(), upstream_data::languages_json());
    out.result("schema", payload, 0)
}

fn handle_cli_error(command: &str, err: BridgeError, out: &Output) -> i32 {
    let err_type = err.error_type();
    let code = if ENVIRONMENT_ERRORS.contains(&err_type) {
        1
    } else {
        2
    };
    out.error_result(command, err_type, &err.to_string(), None, code)
}

// ============================================================================
// PDF Metadata & Orientation Helpers for `inspect`
// ============================================================================

fn decode_pdf_info_string(bytes: &[u8]) -> String {
    if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    if bytes.len() >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF {
        return String::from_utf8_lossy(&bytes[3..]).into_owned();
    }
    if let Ok(s) = std::str::from_utf8(bytes) {
        return s.to_string();
    }
    bytes.iter().map(|&b| char::from(b)).collect()
}

fn extract_pdf_title(doc: &Document) -> Option<String> {
    let info_ref = doc.trailer.get(b"Info").ok()?;
    let (_, Object::Dictionary(info)) = doc.dereference(info_ref).ok()? else {
        return None;
    };
    let title_obj = info.get(b"Title").ok()?;
    let (_, Object::String(bytes, _)) = doc.dereference(title_obj).ok()? else {
        return None;
    };
    let s = decode_pdf_info_string(bytes);
    if s.is_empty() { None } else { Some(s) }
}

fn page_needs_sideways_turn(doc: &Document, page_id: ObjectId) -> bool {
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
    let most = up.max(down);
    most >= pdf_ops::SIDEWAYS_CHARS && most > 2 * across
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[derive(Clone, Default)]
    struct Capture(Arc<Mutex<Vec<u8>>>);

    impl Write for Capture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn run_cli(args: &[&str]) -> (i32, Vec<Value>) {
        let cap = Capture::default();
        let writer = Arc::new(Writer::from_writer(Box::new(cap.clone())));
        let mut full = vec!["brayer"];
        full.extend_from_slice(args);
        let code = run_with_args(full, writer);
        let raw = String::from_utf8(cap.0.lock().unwrap().clone()).unwrap();
        let lines: Vec<Value> = raw
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).expect("stdout must be JSON"))
            .collect();
        (code, lines)
    }

    fn crate_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }

    #[test]
    fn cli_version_and_schema_contract() {
        let (code, lines) = run_cli(&["--version"]);
        assert_eq!(code, 0);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["command"], "version");
        assert_eq!(lines[0]["ok"], true);
        assert_eq!(lines[0]["version"], protocol::BRIDGE_VERSION);

        let (code, lines) = run_cli(&["schema", "-q"]);
        assert_eq!(code, 0);
        assert_eq!(lines.len(), 1);
        let cmds = lines[0]["commands"].as_object().unwrap();
        for expected in [
            "translate",
            "check",
            "render",
            "extract",
            "inspect",
            "paragraphs",
            "revise",
            "doctor",
            "schema",
        ] {
            assert!(cmds.contains_key(expected), "missing schema command {expected}");
        }
        let codes = lines[0]["exit_codes"].as_object().unwrap();
        for c in ["0", "1", "2", "3", "64"] {
            assert!(codes.contains_key(c), "missing exit code {c}");
        }
    }

    #[test]
    fn cli_usage_errors_exit_64_with_single_json_line() {
        for argv in [
            &[][..],
            &["bogus"][..],
            &["inspect"][..],
            &["inspect", "/no/such/file-xyz.pdf", "-q"][..],
        ] {
            let (code, lines) = run_cli(argv);
            assert_eq!(code, 64, "argv={argv:?}");
            assert_eq!(lines.len(), 1, "argv={argv:?}");
            assert_eq!(lines[0]["ok"], false, "argv={argv:?}");
            assert_eq!(lines[0]["exit_code"], 64, "argv={argv:?}");
            assert_eq!(lines[0]["error"]["error_type"], "UsageError", "argv={argv:?}");
        }
    }

    #[test]
    fn cli_inspect_and_check_real_fixtures() {
        let root = crate_root();
        let math = root.join("tests/fixtures/math-page.pdf");
        let scan = root.join("tests/fixtures/sample-scan.pdf");

        let (code, lines) = run_cli(&["inspect", math.to_str().unwrap(), "-q"]);
        assert_eq!(code, 0);
        assert_eq!(lines[0]["routes"]["native"], "1");
        assert_eq!(lines[0]["routes"]["ocr"], "");

        let (code, lines) = run_cli(&["inspect", scan.to_str().unwrap(), "-q"]);
        assert_eq!(code, 0);
        assert_eq!(lines[0]["routes"]["native"], "1");
        assert_eq!(lines[0]["routes"]["ocr"], "2");

        let (code, lines) = run_cli(&["check", math.to_str().unwrap(), "-q"]);
        assert_eq!(code, 2);
        assert_eq!(lines[0]["verdict"]["action"], "reject");
    }

    #[test]
    fn cli_revise_rejects_two_targets_with_64_and_doctor_fails_without_config() {
        let root = crate_root();
        let scan = root.join("tests/fixtures/sample-scan.pdf");
        let (code, lines) = run_cli(&[
            "revise",
            scan.to_str().unwrap(),
            "--deliverable",
            scan.to_str().unwrap(),
            "--page",
            "1",
            "--paragraph",
            "0",
            "--region",
            "1,2,30,40",
            "-q",
        ]);
        assert_eq!(code, 64);
        assert_eq!(lines[0]["error"]["error_type"], "UsageError");

        let (code, lines) = run_cli(&["doctor", "--config", "/nonexistent-config-xyz.toml", "-q"]);
        assert_eq!(code, 1);
        assert_eq!(lines[0]["ok"], false);
    }

    #[test]
    fn cli_help_writes_nothing_to_stdout_and_unsupported_target_exits_1() {
        let (code, lines) = run_cli(&["--help"]);
        assert_eq!(code, 0);
        assert!(lines.is_empty(), "--help must not emit anything on stdout");

        let root = crate_root();
        let scan = root.join("tests/fixtures/sample-scan.pdf");
        let cfg = root.join("tests/fixtures/ci-engine.toml");
        let (code, lines) = run_cli(&[
            "translate",
            scan.to_str().unwrap(),
            "--lang-out",
            "fr",
            "--config",
            cfg.to_str().unwrap(),
            "-q",
        ]);
        assert_eq!(code, 1);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["error"]["error_type"], "UnsupportedTargetError");
    }

    #[test]
    fn cli_render_and_extract_real_fixtures() {
        let root = crate_root();
        let sample = root.join("tests/fixtures/sample.pdf");
        let scan = root.join("tests/fixtures/sample-scan.pdf");

        // 1. render: writes valid PNGs to isolated temp dir
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let out_dir = std::env::temp_dir().join(format!(
            "brayer_cli_render_test_{}_{nonce}",
            std::process::id()
        ));
        let (code, lines) = run_cli(&[
            "render",
            scan.to_str().unwrap(),
            "--pages",
            "1-2",
            "--dpi",
            "72",
            "--out",
            out_dir.to_str().unwrap(),
            "-q",
        ]);
        assert_eq!(code, 0);
        assert_eq!(lines[0]["command"], "render");
        assert_eq!(lines[0]["ok"], true);
        assert_eq!(lines[0]["rendered"], 2);
        let files = lines[0]["files"].as_array().unwrap();
        assert_eq!(files.len(), 2);
        for f in files {
            let p = Path::new(f["path"].as_str().unwrap());
            let bytes = fs::read(p).expect("rendered png exists");
            assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
            assert!(f["width"].as_u64().unwrap() > 0);
            assert!(f["height"].as_u64().unwrap() > 0);
        }

        // Invalid DPI exits 64
        let (code, lines) = run_cli(&[
            "render",
            sample.to_str().unwrap(),
            "--dpi",
            "5",
            "-q",
        ]);
        assert_eq!(code, 64);
        assert_eq!(lines[0]["error"]["error_type"], "UsageError");

        // 2. extract: markdown, text, json, and --out file write
        let (code, lines) = run_cli(&["extract", sample.to_str().unwrap(), "-q"]);
        assert_eq!(code, 0);
        assert_eq!(lines[0]["command"], "extract");
        assert_eq!(lines[0]["format"], "markdown");
        assert!(!lines[0]["markdown"].as_str().unwrap().is_empty());

        let (code, lines) = run_cli(&[
            "extract",
            sample.to_str().unwrap(),
            "--format",
            "json",
            "-q",
        ]);
        assert_eq!(code, 0);
        assert!(!lines[0]["pages"].as_array().unwrap().is_empty());

        let md_out = out_dir.join("sample.md");
        let (code, lines) = run_cli(&[
            "extract",
            sample.to_str().unwrap(),
            "--format",
            "markdown",
            "--out",
            md_out.to_str().unwrap(),
            "-q",
        ]);
        assert_eq!(code, 0);
        assert_eq!(lines[0]["ok"], true);
        assert!(lines[0]["chars"].as_u64().unwrap() > 0);
        assert!(md_out.is_file());
        assert!(!fs::read_to_string(&md_out).unwrap().is_empty());

        // Invalid --format exits 64
        let (code, lines) = run_cli(&[
            "extract",
            sample.to_str().unwrap(),
            "--format",
            "xml",
            "-q",
        ]);
        assert_eq!(code, 64);
        assert_eq!(lines[0]["error"]["error_type"], "UsageError");

        let _ = fs::remove_dir_all(&out_dir);
    }
}
