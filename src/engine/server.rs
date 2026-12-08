//! [INPUT]: depends on `base64`, `serde_json`, `tokio`, and `crate::engine::{config, document, errors, ocr_engine, pdf_ops, protocol, upstream_data}`
//! [OUTPUT]: exports `EXIT_GRACE_SECONDS`, `default_work_dir`, `BridgeServer`, `serve`, `serve_stream`, and `run_one_command`
//! [POS]: async NDJSON stdio bridge server (one active job slot, concurrent read-only preview/paragraphs, instant `hello` handshake, stdin EOF watchdog) inside `engine/`, replacing `engine-bridge/pdf2zh_bridge/server.py`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::fs;
use std::io::{self, BufRead};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::engine::config;
use crate::engine::document;
use crate::engine::errors::{BridgeError, expand_user, home_dir};
use crate::engine::ocr_engine;
use crate::engine::pdf_ops;
use crate::engine::protocol::{
    self, CMD_CANCEL, CMD_CHECK, CMD_PARAGRAPHS, CMD_PING, CMD_RENDER, CMD_REVISE, CMD_SHUTDOWN,
    EV_ACCEPTED, EV_CANCELLED, EV_CHECKED, EV_DONE, EV_HELLO, EV_PARAGRAPHS, EV_PONG, EV_RENDERED,
    Emit, Writer,
};
use crate::engine::upstream_data;

// ============================================================================
// Constants, Paths & Helpers
// ============================================================================

/// Backstop delay before hard-exiting after stdin closes unexpectedly (EOF without `shutdown`).
pub const EXIT_GRACE_SECONDS: f64 = 15.0;

static JOB_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Default cache/work directory matching `server.default_work_dir()`.
pub fn default_work_dir() -> PathBuf {
    if let Ok(override_dir) = std::env::var("PDF2ZH_APP_WORK_DIR") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return expand_user(Path::new(trimmed));
        }
    }
    #[cfg(windows)]
    {
        let base = std::env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home_dir().join("AppData").join("Local"));
        base.join("pdf2zh-app").join("work")
    }
    #[cfg(not(windows))]
    {
        home_dir().join(".cache").join("pdf2zh-app").join("work")
    }
}

fn new_job_id() -> String {
    let seq = JOB_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = u64::from(std::process::id());
    let mixed = nanos ^ (pid << 16) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    format!("{:08x}", (mixed ^ (mixed >> 32)) as u32)
}

fn job_id_from_command(cmd: &Map<String, Value>) -> String {
    match cmd.get("job") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        _ => new_job_id(),
    }
}

fn max_len(text: &str, limit: usize) -> String {
    let count = text.chars().count();
    if count <= limit {
        return text.to_string();
    }
    let prefix: String = text.chars().take(limit).collect();
    format!("{prefix}... [{} more chars]", count - limit)
}

fn exit_grace_seconds() -> f64 {
    if let Ok(raw) = std::env::var("PDF2ZH_BRIDGE_EXIT_GRACE_SECONDS") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            match trimmed.parse::<f64>() {
                Ok(v) if v.is_finite() && v > 0.0 => return v,
                _ => {
                    eprintln!("WARNING ignoring non-numeric PDF2ZH_BRIDGE_EXIT_GRACE_SECONDS={trimmed:?}");
                }
            }
        }
    }
    EXIT_GRACE_SECONDS
}

fn arm_exit_watchdog(stopped: Arc<AtomicBool>) {
    let delay = exit_grace_seconds();
    let _ = std::thread::Builder::new()
        .name("exit-watchdog".to_string())
        .spawn(move || {
            let step = Duration::from_millis(100);
            let mut waited = Duration::ZERO;
            let limit = Duration::from_secs_f64(delay);
            while waited < limit {
                if stopped.load(Ordering::Relaxed) {
                    return;
                }
                std::thread::sleep(step);
                waited += step;
            }
            if !stopped.load(Ordering::Relaxed) {
                eprintln!(
                    "ERROR stdin closed but the bridge is still running after {delay:.1}s; exiting hard"
                );
                std::process::exit(0);
            }
        });
}

fn only_native(cmd: &Map<String, Value>) -> Result<(), BridgeError> {
    if let Some(val) = cmd.get("text_engine")
        && !val.is_null()
    {
        let name = val.as_str().unwrap_or("");
        if !name.is_empty() && name != "native" {
            return Err(BridgeError::Value(format!(
                "text_engine {name:?} is no longer available; only 'native' is"
            )));
        }
    }
    Ok(())
}

fn get_nonempty_str<'a>(cmd: &'a Map<String, Value>, primary: &str, fallback: Option<&str>) -> Option<&'a str> {
    cmd.get(primary)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            fallback.and_then(|k| {
                cmd.get(k)
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            })
        })
}

fn parse_usize_opt(val: Option<&Value>, default: usize, field: &str) -> Result<usize, String> {
    match val {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                let v = usize::try_from(u).map_err(|_| format!("{field} out of range"))?;
                Ok(if v == 0 { default } else { v })
            } else {
                Err(format!("{field} must be a positive integer"))
            }
        }
        Some(Value::String(s)) if s.trim().is_empty() => Ok(default),
        Some(Value::String(s)) => {
            let v: usize = s
                .trim()
                .parse()
                .map_err(|_| format!("{field} must be a positive integer"))?;
            Ok(if v == 0 { default } else { v })
        }
        _ => Err(format!("{field} must be a positive integer")),
    }
}

fn parse_u32_opt(val: Option<&Value>, default: u32, field: &str) -> Result<u32, String> {
    let parsed = parse_usize_opt(val, default as usize, field)?;
    u32::try_from(parsed).map_err(|_| format!("{field} out of range"))
}

fn parse_usize_allow_zero(val: Option<&Value>, default: usize, field: &str) -> Result<usize, BridgeError> {
    match val {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => n
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| BridgeError::Value(format!("{field} must be a non-negative integer"))),
        Some(Value::String(s)) => s
            .trim()
            .parse::<usize>()
            .map_err(|_| BridgeError::Value(format!("{field} must be a non-negative integer"))),
        _ => Err(BridgeError::Value(format!(
            "{field} must be a non-negative integer"
        ))),
    }
}

fn parse_f64_opt(val: Option<&Value>, default: f64, field: &str) -> Result<f64, BridgeError> {
    let v = match val {
        None | Some(Value::Null) => default,
        Some(Value::Number(n)) => n
            .as_f64()
            .ok_or_else(|| BridgeError::Value(format!("{field} must be a number")))?,
        Some(Value::String(s)) => s
            .trim()
            .parse::<f64>()
            .map_err(|_| BridgeError::Value(format!("{field} must be a number")))?,
        _ => return Err(BridgeError::Value(format!("{field} must be a number"))),
    };
    if !v.is_finite() {
        return Err(BridgeError::Value(format!("{field} must be finite")));
    }
    Ok(v)
}

fn parse_bool_opt(val: Option<&Value>, default: bool) -> bool {
    match val {
        None | Some(Value::Null) => default,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0) != 0,
        Some(Value::String(s)) => !s.is_empty() && s != "false" && s != "0",
        _ => default,
    }
}

// ============================================================================
// BridgeServer
// ============================================================================

struct ActiveJob {
    id: String,
    cancel: Arc<AtomicBool>,
    handle: tokio::task::JoinHandle<()>,
}

/// Guard ensuring `active` slot is freed even if a job task exits early or panics.
struct SlotClearGuard {
    active: Arc<Mutex<Option<ActiveJob>>>,
    job_id: String,
}

impl Drop for SlotClearGuard {
    fn drop(&mut self) {
        let mut guard = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.as_ref().is_some_and(|j| j.id == self.job_id) {
            *guard = None;
        }
    }
}

/// NDJSON command dispatcher owning one active job slot and concurrent read-only workers.
pub struct BridgeServer {
    emit: Emit,
    config_file: Option<PathBuf>,
    engine: Option<String>,
    work_dir: PathBuf,
    active: Arc<Mutex<Option<ActiveJob>>>,
    renders: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>>,
    preload_ocr: bool,
}

impl BridgeServer {
    /// Constructs a server writing protocol events to `writer`.
    pub fn new(
        writer: Arc<Writer>,
        config_file: Option<PathBuf>,
        engine: Option<String>,
        work_dir: Option<PathBuf>,
    ) -> Self {
        Self::with_emit(writer.emitter(), config_file, engine, work_dir, true)
    }

    /// Constructs a server emitting events into a custom [`Emit`] sink.
    pub fn with_emit(
        emit: Emit,
        config_file: Option<PathBuf>,
        engine: Option<String>,
        work_dir: Option<PathBuf>,
        preload_ocr: bool,
    ) -> Self {
        let work_dir = work_dir
            .map(|p| expand_user(&p))
            .unwrap_or_else(default_work_dir);
        let _ = fs::create_dir_all(&work_dir);
        Self {
            emit,
            config_file,
            engine,
            work_dir,
            active: Arc::new(Mutex::new(None)),
            renders: Arc::new(Mutex::new(Vec::new())),
            preload_ocr,
        }
    }

    /// Emits the startup `hello` handshake event immediately, before loading any ML model.
    pub fn emit_hello(&self) {
        let exe = std::env::current_exe()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        let (summary, config_error) = match config::load_settings(
            self.config_file.as_deref(),
            self.engine.as_deref(),
            None,
        ) {
            Ok(loaded) => (Some(config::describe(&loaded)), None),
            Err(err) => (None, Some(err.to_string())),
        };
        let mut hello = json!({
            "ev": EV_HELLO,
            "protocol": protocol::PROTOCOL_VERSION,
            "bridge_version": protocol::BRIDGE_VERSION,
            "python": "native",
            "executable": exe,
            "work_dir": self.work_dir.to_string_lossy(),
            "engines": config::ENGINE_FLAGS,
            "engine_schema": upstream_data::engine_schema(),
            "languages": upstream_data::languages_json(),
            "watermark_modes": config::WATERMARK_MODES,
            "gate_languages": pdf_ops::GATE_LANGUAGES,
            "capabilities": [
                "translate",
                "check",
                "quality_gate",
                "cancel",
                "ping",
                "shutdown",
                "render",
                "preview",
                "paragraphs",
                "revise",
                "revise_target"
            ],
            "config": summary,
        });
        if let Some(err) = config_error {
            hello["config_error"] = Value::String(err);
        }
        (self.emit)(hello);
    }

    /// Spawns a detached background thread warming up RapidOCR ONNX sessions after `hello`.
    pub fn spawn_preload(&self) {
        if !self.preload_ocr {
            return;
        }
        let _ = std::thread::Builder::new()
            .name("ocr-preload".to_string())
            .spawn(|| {
                if let Err(err) = ocr_engine::preload() {
                    eprintln!("WARNING could not preload OCR models: {err}");
                }
            });
    }

    /// Cancels the currently active job, if any.
    pub fn cancel_active(&self) {
        let guard = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(ref job) = *guard {
            job.cancel.store(true, Ordering::SeqCst);
        }
    }

    /// Runs the command loop over incoming NDJSON lines until `shutdown`, EOF, or `stop_rx`.
    pub async fn serve_lines(
        &self,
        mut lines_rx: mpsc::UnboundedReceiver<Option<String>>,
        mut stop_rx: Option<tokio::sync::watch::Receiver<bool>>,
    ) -> i32 {
        self.emit_hello();
        self.spawn_preload();

        let mut signalled = false;

        loop {
            let next_line = match stop_rx.as_mut() {
                Some(rx) => {
                    tokio::select! {
                        biased;
                        _ = rx.changed() => {
                            if *rx.borrow() {
                                signalled = true;
                                break;
                            }
                            continue;
                        }
                        line = lines_rx.recv() => line,
                    }
                }
                None => lines_rx.recv().await,
            };

            let Some(Some(raw)) = next_line else {
                // Channel closed or EOF sentinel received.
                break;
            };
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }

            let parsed: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(err) => {
                    let preview: String = trimmed.chars().take(200).collect();
                    (self.emit)(protocol::error_event(
                        "",
                        "malformed command line",
                        "ProtocolError",
                        &format!("{err} <- {preview}"),
                    ));
                    continue;
                }
            };

            let Some(cmd) = parsed.as_object() else {
                (self.emit)(protocol::error_event(
                    "",
                    "malformed command line",
                    "ProtocolError",
                    &format!("command must be an object <- {}", max_len(&parsed.to_string(), 200)),
                ));
                continue;
            };

            let name = cmd.get("cmd").and_then(Value::as_str).unwrap_or("");
            match name {
                CMD_SHUTDOWN => {
                    self.shutdown().await;
                    return 0;
                }
                CMD_PING => {
                    (self.emit)(json!({
                        "ev": EV_PONG,
                        "cmd": CMD_PING,
                        "payload": cmd.get("payload").cloned().unwrap_or(Value::Null),
                    }));
                }
                CMD_RENDER => {
                    self.handle_render(cmd);
                }
                CMD_PARAGRAPHS => {
                    self.handle_paragraphs(cmd);
                }
                CMD_CANCEL => {
                    self.handle_cancel(cmd);
                }
                other if protocol::is_work_command(other) => {
                    let cancel = Arc::new(AtomicBool::new(false));
                    let _ = self.accept_work(cmd.clone(), cancel);
                }
                _ => {
                    let job = cmd
                        .get("job")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let label = cmd
                        .get("cmd")
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "null".to_string());
                    (self.emit)(protocol::error_event(
                        job,
                        &format!("unknown command {label}"),
                        "ProtocolError",
                        "",
                    ));
                }
            }
        }

        self.shutdown().await;
        if signalled { 143 } else { 0 }
    }

    /// Cancels any active job and awaits both the active job and in-flight render/paragraphs tasks.
    pub async fn shutdown(&self) {
        let active_handle = {
            let mut guard = self
                .active
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.take().map(|job| {
                job.cancel.store(true, Ordering::SeqCst);
                job.handle
            })
        };
        if let Some(handle) = active_handle {
            let _ = handle.await;
        }
        let render_handles: Vec<tokio::task::JoinHandle<()>> = {
            let mut guard = self
                .renders
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            std::mem::take(&mut *guard)
        };
        for handle in render_handles {
            let _ = handle.await;
        }
    }

    /// Runs a single work command to its terminal event (used by CLI `translate` and `revise`).
    pub async fn run_one(&self, command: Value, cancel: Arc<AtomicBool>) {
        let Some(cmd) = command.as_object().cloned() else {
            (self.emit)(protocol::error_event(
                "",
                "command must be an object",
                "ProtocolError",
                "",
            ));
            return;
        };
        let handle = self.accept_work(cmd, cancel);
        if let Some(h) = handle {
            let _ = h.await;
        }
    }

    fn handle_cancel(&self, cmd: &Map<String, Value>) {
        let requested_owned = match cmd.get("job") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Number(n)) => n.to_string(),
            _ => String::new(),
        };
        let requested = requested_owned.as_str();
        let wildcard = requested.is_empty() || requested == "*";

        let guard = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match guard.as_ref() {
            None => {
                let job_label = if wildcard { "" } else { requested };
                let msg = if wildcard {
                    "no job to cancel".to_string()
                } else {
                    format!("unknown job {requested}")
                };
                (self.emit)(protocol::error_event(job_label, &msg, "UnknownJobError", ""));
            }
            Some(active) => {
                if wildcard || active.id == requested {
                    active.cancel.store(true, Ordering::SeqCst);
                } else {
                    (self.emit)(protocol::error_event(
                        requested,
                        &format!("unknown job {requested}"),
                        "UnknownJobError",
                        "",
                    ));
                }
            }
        }
    }

    fn prune_renders(&self) {
        let mut guard = self
            .renders
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.retain(|h| !h.is_finished());
    }

    fn handle_render(&self, cmd: &Map<String, Value>) {
        self.prune_renders();
        let req = job_id_from_command(cmd);
        let Some(source) = get_nonempty_str(cmd, "file", Some("path")).map(str::to_string) else {
            (self.emit)(protocol::error_event(
                &req,
                "render requires 'file'",
                "ProtocolError",
                "",
            ));
            return;
        };
        let page = match parse_usize_opt(cmd.get("page"), 1, "page") {
            Ok(p) => p,
            Err(msg) => {
                (self.emit)(protocol::error_event(&req, &msg, "ProtocolError", ""));
                return;
            }
        };
        let dpi = match parse_u32_opt(cmd.get("dpi"), pdf_ops::PREVIEW_DPI, "dpi") {
            Ok(d) => d,
            Err(msg) => {
                (self.emit)(protocol::error_event(&req, &msg, "ProtocolError", ""));
                return;
            }
        };

        let emit = Arc::clone(&self.emit);
        let handle = tokio::spawn(async move {
            let res = tokio::task::spawn_blocking(move || {
                pdf_ops::render_page(&expand_user(Path::new(&source)), page, dpi)
            })
            .await;

            match res {
                Ok(Ok((png, width, height, total))) => {
                    emit(json!({
                        "ev": EV_RENDERED,
                        "job": req,
                        "page": page,
                        "total": total,
                        "width": width,
                        "height": height,
                        "dpi": dpi,
                        "png": BASE64_STANDARD.encode(&png),
                    }));
                }
                Ok(Err(err)) => {
                    let error_type = match &err {
                        BridgeError::FileNotFound(_) => "FileNotFoundError",
                        BridgeError::PageRange(_) | BridgeError::Value(_) => "PageRangeError",
                        other => other.error_type(),
                    };
                    let msg = err.to_string();
                    emit(protocol::error_event(&req, &max_len(&msg, 4000), error_type, ""));
                }
                Err(join_err) => {
                    emit(protocol::error_event(
                        &req,
                        &format!("render task failed: {join_err}"),
                        "RenderFailedError",
                        "",
                    ));
                }
            }
        });

        let mut guard = self
            .renders
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.push(handle);
    }

    fn handle_paragraphs(&self, cmd: &Map<String, Value>) {
        self.prune_renders();
        let req = job_id_from_command(cmd);
        let Some(source) = get_nonempty_str(cmd, "file", Some("path")).map(str::to_string) else {
            (self.emit)(protocol::error_event(
                &req,
                "paragraphs requires 'file' (the original PDF)",
                "ProtocolError",
                "",
            ));
            return;
        };
        let page = match parse_usize_opt(cmd.get("page"), 1, "page") {
            Ok(p) => p,
            Err(msg) => {
                (self.emit)(protocol::error_event(&req, &msg, "ProtocolError", ""));
                return;
            }
        };

        let emit = Arc::clone(&self.emit);
        let work_dir = self.work_dir.clone();
        let handle = tokio::spawn(async move {
            let res = tokio::task::spawn_blocking(move || {
                document::page_paragraphs(&expand_user(Path::new(&source)), page, &work_dir)
            })
            .await;

            match res {
                Ok(Ok(found)) => {
                    let mut out = Map::new();
                    out.insert("ev".to_string(), json!(EV_PARAGRAPHS));
                    out.insert("job".to_string(), json!(req));
                    if let Value::Object(map) = found {
                        for (k, v) in map {
                            out.insert(k, v);
                        }
                    }
                    emit(Value::Object(out));
                }
                Ok(Err(err)) => {
                    let error_type = match &err {
                        BridgeError::FileNotFound(_) => "FileNotFoundError",
                        BridgeError::PageRange(_) | BridgeError::Value(_) => "PageRangeError",
                        other => other.error_type(),
                    };
                    let msg = err.to_string();
                    emit(protocol::error_event(&req, &max_len(&msg, 4000), error_type, ""));
                }
                Err(join_err) => {
                    emit(protocol::error_event(
                        &req,
                        &format!("paragraphs task failed: {join_err}"),
                        "BridgeError",
                        "",
                    ));
                }
            }
        });

        let mut guard = self
            .renders
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.push(handle);
    }

    fn accept_work(
        &self,
        cmd: Map<String, Value>,
        cancel: Arc<AtomicBool>,
    ) -> Option<tokio::task::JoinHandle<()>> {
        let job_id = job_id_from_command(&cmd);
        let mut active_guard = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(ref existing) = *active_guard {
            if !existing.handle.is_finished() {
                (self.emit)(protocol::error_event(
                    &job_id,
                    &format!("bridge is busy with job {}; one job at a time", existing.id),
                    "BusyError",
                    "",
                ));
                return None;
            }
            *active_guard = None;
        }

        (self.emit)(json!({
            "ev": EV_ACCEPTED,
            "job": job_id,
        }));

        let emit = Arc::clone(&self.emit);
        let config_file = self.config_file.clone();
        let engine = self.engine.clone();
        let work_dir = self.work_dir.clone();
        let active_arc = Arc::clone(&self.active);
        let job_id_task = job_id.clone();
        let cancel_task = Arc::clone(&cancel);

        // We need a separate handle for `run_one` callers while keeping the active slot tracked.
        let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
        let task_handle = tokio::spawn(async move {
            let _slot_guard = SlotClearGuard {
                active: Arc::clone(&active_arc),
                job_id: job_id_task.clone(),
            };
            run_job(
                job_id_task,
                cmd,
                emit,
                config_file,
                engine,
                work_dir,
                cancel_task,
                active_arc,
            )
            .await;
            let _ = done_tx.send(());
        });

        *active_guard = Some(ActiveJob {
            id: job_id,
            cancel,
            handle: task_handle,
        });
        drop(active_guard);

        Some(tokio::spawn(async move {
            let _ = done_rx.await;
        }))
    }
}

// ============================================================================
// Single-Job Execution (Guarantees Exactly One Terminal Event)
// ============================================================================

#[allow(clippy::too_many_arguments)]
async fn run_job(
    job_id: String,
    cmd: Map<String, Value>,
    outer_emit: Emit,
    default_config_file: Option<PathBuf>,
    default_engine: Option<String>,
    work_dir: PathBuf,
    cancel: Arc<AtomicBool>,
    active: Arc<Mutex<Option<ActiveJob>>>,
) {
    let terminal_emitted = Arc::new(AtomicBool::new(false));
    let emit_lock = Arc::new(Mutex::new(()));

    let emit_terminal = {
        let outer = Arc::clone(&outer_emit);
        let term = Arc::clone(&terminal_emitted);
        let lock = Arc::clone(&emit_lock);
        let active_ref = Arc::clone(&active);
        let jid = job_id.clone();
        move |event: Value| {
            let _guard = lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !term.swap(true, Ordering::SeqCst) {
                // Clear the active slot BEFORE writing the terminal event so an immediately
                // following work command from the peer never races into BusyError.
                if let Ok(mut slot) = active_ref.lock()
                    && slot.as_ref().is_some_and(|a| a.id == jid)
                {
                    *slot = None;
                }
                outer(event);
            }
        }
    };

    let job_emit: Emit = {
        let outer = Arc::clone(&outer_emit);
        let term = Arc::clone(&terminal_emitted);
        let cancel_ref = Arc::clone(&cancel);
        let lock = Arc::clone(&emit_lock);
        let jid = job_id.clone();
        Arc::new(move |mut event: Value| {
            let _guard = lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if term.load(Ordering::SeqCst) || cancel_ref.load(Ordering::SeqCst) {
                return;
            }
            if let Some(map) = event.as_object_mut() {
                map.insert("job".to_string(), Value::String(jid.clone()));
            }
            outer(event);
        })
    };

    let cancel_worker = Arc::clone(&cancel);
    let job_id_worker = job_id.clone();
    let res = tokio::task::spawn_blocking(move || {
        execute_work_command(
            &job_id_worker,
            &cmd,
            &job_emit,
            default_config_file.as_deref(),
            default_engine.as_deref(),
            &work_dir,
            &cancel_worker,
        )
    })
    .await;

    match res {
        Ok(Ok(done_event)) => {
            if cancel.load(Ordering::SeqCst) {
                emit_terminal(json!({
                    "ev": EV_CANCELLED,
                    "job": job_id,
                    "reason": "cancel requested",
                }));
            } else {
                emit_terminal(done_event);
            }
        }
        Ok(Err(BridgeError::Cancelled)) => {
            emit_terminal(json!({
                "ev": EV_CANCELLED,
                "job": job_id,
                "reason": "cancel requested",
            }));
        }
        Ok(Err(err)) => {
            if cancel.load(Ordering::SeqCst) {
                emit_terminal(json!({
                    "ev": EV_CANCELLED,
                    "job": job_id,
                    "reason": "cancel requested",
                }));
            } else {
                let message = err.to_string();
                let raw_details = err.details();
                let details = if raw_details.is_empty() {
                    if matches!(err, BridgeError::Engine(_)) {
                        String::new()
                    } else {
                        max_len(&message, 4000)
                    }
                } else {
                    max_len(&raw_details, 4000)
                };
                emit_terminal(protocol::error_event(
                    &job_id,
                    if message.is_empty() {
                        err.error_type()
                    } else {
                        &message
                    },
                    err.error_type(),
                    &details,
                ));
            }
        }
        Err(join_err) => {
            emit_terminal(protocol::error_event(
                &job_id,
                &format!("job crashed: {join_err}"),
                "BridgeError",
                "",
            ));
        }
    }
}

fn execute_work_command(
    job_id: &str,
    cmd: &Map<String, Value>,
    emit: &Emit,
    default_config_file: Option<&Path>,
    default_engine: Option<&str>,
    work_dir: &Path,
    cancel: &AtomicBool,
) -> Result<Value, BridgeError> {
    if cancel.load(Ordering::SeqCst) {
        return Err(BridgeError::Cancelled);
    }
    let name = cmd.get("cmd").and_then(Value::as_str).unwrap_or("");
    match name {
        CMD_CHECK => run_check_job(job_id, cmd, emit, cancel),
        CMD_REVISE => run_revise_job(
            job_id,
            cmd,
            emit,
            default_config_file,
            default_engine,
            work_dir,
            cancel,
        ),
        _ => run_translate_job(
            job_id,
            cmd,
            emit,
            default_config_file,
            default_engine,
            work_dir,
            cancel,
        ),
    }
}

fn run_check_job(
    job_id: &str,
    cmd: &Map<String, Value>,
    emit: &Emit,
    cancel: &AtomicBool,
) -> Result<Value, BridgeError> {
    let Some(source) = get_nonempty_str(cmd, "file", Some("path")) else {
        return Err(BridgeError::Value("check requires 'file'".to_string()));
    };
    let pdf = expand_user(Path::new(source));
    if !pdf.exists() {
        return Err(BridgeError::FileNotFound(format!(
            "input PDF not found: {}",
            pdf.display()
        )));
    }
    let page_spec = cmd
        .get("pages")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let max_bad_ratio = parse_f64_opt(
        cmd.get("max_bad_ratio"),
        pdf_ops::MAX_BAD_RATIO,
        "max_bad_ratio",
    )?;
    if cancel.load(Ordering::SeqCst) {
        return Err(BridgeError::Cancelled);
    }
    let verdict = pdf_ops::judge(&pdf, None, page_spec, max_bad_ratio)?;
    let report = verdict.as_json();
    let mut checked_ev = Map::new();
    checked_ev.insert("ev".to_string(), json!(EV_CHECKED));
    if let Value::Object(ref map) = report {
        for (k, v) in map {
            checked_ev.insert(k.clone(), v.clone());
        }
    }
    emit(Value::Object(checked_ev));

    Ok(json!({
        "ev": EV_DONE,
        "job": job_id,
        "deliverable": document::absolute_path(&pdf).to_string_lossy(),
        "report": report,
    }))
}

fn run_revise_job(
    job_id: &str,
    cmd: &Map<String, Value>,
    emit: &Emit,
    default_config_file: Option<&Path>,
    default_engine: Option<&str>,
    work_dir: &Path,
    cancel: &AtomicBool,
) -> Result<Value, BridgeError> {
    only_native(cmd)?;
    let Some(source) = get_nonempty_str(cmd, "file", Some("path")) else {
        return Err(BridgeError::Value(
            "revise requires 'file' (the original PDF)".to_string(),
        ));
    };
    let Some(target_path) = get_nonempty_str(cmd, "deliverable", Some("output")) else {
        return Err(BridgeError::Value(
            "revise requires 'deliverable' (the bilingual PDF to patch)".to_string(),
        ));
    };
    let note = cmd
        .get("note")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let aim = match cmd.get("target") {
        None | Some(Value::Null) => None,
        Some(v @ Value::Object(_)) => Some(v),
        Some(_) => {
            return Err(BridgeError::Value(
                "revise 'target' must be {'paragraph': n} or {'region': [x0, y0, x1, y1]}"
                    .to_string(),
            ));
        }
    };
    let has_region = aim
        .and_then(Value::as_object)
        .is_some_and(|m| m.contains_key("region"));
    if note.is_empty() && !has_region {
        return Err(BridgeError::Value(
            "revise requires 'note': what the reader says is wrong".to_string(),
        ));
    }

    let pdf = expand_user(Path::new(source));
    let dual = expand_user(Path::new(target_path));
    if !pdf.exists() {
        return Err(BridgeError::FileNotFound(format!(
            "input PDF not found: {}",
            pdf.display()
        )));
    }
    if !dual.exists() {
        return Err(BridgeError::FileNotFound(format!(
            "deliverable not found: {}",
            dual.display()
        )));
    }
    let page = parse_usize_allow_zero(cmd.get("page"), 0, "page")?;

    let mut overrides = Map::new();
    if let Some(lo) = cmd.get("lang_out").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        overrides.insert("translation.lang_out".to_string(), Value::String(lo.to_string()));
    }
    if let Some(li) = cmd.get("lang_in").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        overrides.insert("translation.lang_in".to_string(), Value::String(li.to_string()));
    }
    let cfg_override = cmd
        .get("config_file")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let eng_override = cmd
        .get("engine")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());

    let loaded = config::load_settings(
        cfg_override.as_deref().or(default_config_file),
        eng_override.or(default_engine),
        if overrides.is_empty() {
            None
        } else {
            Some(&overrides)
        },
    )?;
    emit(json!({
        "ev": "settings",
        "effective": config::describe(&loaded),
    }));

    let options = document::Options {
        output_dir: dual.parent().map(Path::to_path_buf),
        quality_gate: parse_bool_opt(cmd.get("quality_gate"), true),
        ..document::Options::default()
    };

    let outcome = document::revise_page(
        &pdf,
        &dual,
        page,
        &note,
        &loaded.settings,
        work_dir,
        &options,
        emit,
        aim,
        cancel,
    )?;

    Ok(json!({
        "ev": EV_DONE,
        "job": job_id,
        "deliverable": outcome.deliverable.to_string_lossy(),
        "input": document::absolute_path(&pdf).to_string_lossy(),
        "report": outcome.report,
    }))
}

fn run_translate_job(
    job_id: &str,
    cmd: &Map<String, Value>,
    emit: &Emit,
    default_config_file: Option<&Path>,
    default_engine: Option<&str>,
    work_dir: &Path,
    cancel: &AtomicBool,
) -> Result<Value, BridgeError> {
    only_native(cmd)?;
    let Some(source) = get_nonempty_str(cmd, "file", Some("path")) else {
        return Err(BridgeError::Value("translate requires 'file'".to_string()));
    };
    let pdf = expand_user(Path::new(source));
    if !pdf.exists() {
        return Err(BridgeError::FileNotFound(format!(
            "input PDF not found: {}",
            pdf.display()
        )));
    }

    let mut overrides = Map::new();
    if let Some(lo) = cmd.get("lang_out").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        overrides.insert("translation.lang_out".to_string(), Value::String(lo.to_string()));
    }
    if let Some(li) = cmd.get("lang_in").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        overrides.insert("translation.lang_in".to_string(), Value::String(li.to_string()));
    }
    let cfg_override = cmd
        .get("config_file")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let eng_override = cmd
        .get("engine")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());

    let loaded = config::load_settings(
        cfg_override.as_deref().or(default_config_file),
        eng_override.or(default_engine),
        if overrides.is_empty() {
            None
        } else {
            Some(&overrides)
        },
    )?;
    emit(json!({
        "ev": "settings",
        "effective": config::describe(&loaded),
    }));

    let chunk_raw = parse_usize_allow_zero(cmd.get("chunk"), 10, "chunk")?;
    let chunk = if chunk_raw == 0 { 10 } else { chunk_raw };
    let repair_rounds = parse_usize_allow_zero(cmd.get("repair_rounds"), 3, "repair_rounds")?;
    let max_bad_ratio = parse_f64_opt(
        cmd.get("max_bad_ratio"),
        pdf_ops::MAX_BAD_RATIO,
        "max_bad_ratio",
    )?;
    let pages = cmd
        .get("pages")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let output_dir = cmd
        .get("output_dir")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|s| expand_user(Path::new(s)));

    let options = document::Options {
        chunk,
        repair_rounds,
        max_bad_ratio,
        ignore_cache: parse_bool_opt(cmd.get("ignore_cache"), false),
        resume: parse_bool_opt(cmd.get("resume"), true),
        pages,
        output_dir,
        quality_gate: parse_bool_opt(cmd.get("quality_gate"), true),
    };

    let outcome = document::run_document(
        &pdf,
        &loaded.settings,
        work_dir,
        &options,
        emit,
        cancel,
    )?;

    Ok(json!({
        "ev": EV_DONE,
        "job": job_id,
        "deliverable": outcome.deliverable.to_string_lossy(),
        "input": document::absolute_path(&pdf).to_string_lossy(),
        "report": outcome.report,
    }))
}

// ============================================================================
// Public Entry Points (`serve`, `serve_stream`, `run_one_command`)
// ============================================================================

/// Runs the production NDJSON stdio server reading from `stdin` and emitting to `writer`,
/// installing SIGINT/SIGTERM cancellation and an EOF orphan watchdog.
pub async fn serve(
    writer: Arc<Writer>,
    config_file: Option<PathBuf>,
    engine: Option<String>,
    work_dir: Option<PathBuf>,
) -> i32 {
    let server = BridgeServer::new(writer, config_file, engine, work_dir);
    let (lines_tx, lines_rx) = mpsc::unbounded_channel::<Option<String>>();
    let stopped = Arc::new(AtomicBool::new(false));

    {
        let stopped_reader = Arc::clone(&stopped);
        let _ = std::thread::Builder::new()
            .name("stdin-reader".to_string())
            .spawn(move || {
                let stdin = io::stdin();
                let mut reader = io::BufReader::new(stdin.lock());
                let mut buf = String::new();
                loop {
                    buf.clear();
                    match reader.read_line(&mut buf) {
                        Ok(0) => break,
                        Ok(_) => {
                            if lines_tx.send(Some(buf.clone())).is_err() {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                let _ = lines_tx.send(None);
                if !stopped_reader.load(Ordering::Relaxed) {
                    arm_exit_watchdog(stopped_reader);
                }
            });
    }

    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let signal_task = tokio::spawn(async move {
        wait_for_termination_signal().await;
        eprintln!("WARNING termination signal received; cancelling jobs");
        let _ = stop_tx.send(true);
    });

    let code = server.serve_lines(lines_rx, Some(stop_rx)).await;
    stopped.store(true, Ordering::Relaxed);
    signal_task.abort();
    code
}

/// Runs the server over an arbitrary `BufRead` stream (used in integration and unit tests).
pub async fn serve_stream<R: BufRead + Send + 'static>(
    reader: R,
    emit: Emit,
    config_file: Option<PathBuf>,
    engine: Option<String>,
    work_dir: Option<PathBuf>,
    preload_ocr: bool,
) -> i32 {
    let server = BridgeServer::with_emit(emit, config_file, engine, work_dir, preload_ocr);
    let (lines_tx, lines_rx) = mpsc::unbounded_channel::<Option<String>>();

    let _ = std::thread::Builder::new()
        .name("stream-reader".to_string())
        .spawn(move || {
            let mut r = reader;
            let mut buf = String::new();
            loop {
                buf.clear();
                match r.read_line(&mut buf) {
                    Ok(0) => break,
                    Ok(_) => {
                        if lines_tx.send(Some(buf.clone())).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            let _ = lines_tx.send(None);
        });

    server.serve_lines(lines_rx, None).await
}

/// Runs a single work command through `BridgeServer` to its terminal event (used by `cli.rs`).
pub async fn run_one_command(
    command: Value,
    emit: Emit,
    config_file: Option<PathBuf>,
    engine: Option<String>,
    work_dir: Option<PathBuf>,
    cancel: Arc<AtomicBool>,
) {
    let server = BridgeServer::with_emit(emit, config_file, engine, work_dir, false);
    server.run_one(command, cancel).await;
}

/// Awaits either `SIGINT` (`ctrl_c`) or `SIGTERM` (on Unix).
pub async fn wait_for_termination_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut sigterm) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = sigterm.recv() => {}
                }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn fixture_math_pdf() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/math-page.pdf")
    }

    #[tokio::test]
    async fn server_handshake_ping_render_errors_and_shutdown() {
        let math_pdf = fixture_math_pdf();
        assert!(math_pdf.is_file(), "fixture missing: {}", math_pdf.display());

        let work = std::env::temp_dir().join(format!(
            "pdf2zh-server-test-{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&work);

        let script = format!(
            concat!(
                "{{\"cmd\":\"ping\",\"payload\":{{\"n\":42}}}}\n",
                "{{\"cmd\":\"render\",\"job\":\"r1\",\"file\":{},\"page\":1,\"dpi\":72}}\n",
                "{{\"cmd\":\"render\",\"job\":\"r2\",\"file\":{},\"page\":99}}\n",
                "{{\"cmd\":\"render\",\"job\":\"r3\",\"file\":\"/nonexistent-pdf-9999.pdf\",\"page\":1}}\n",
                "not-valid-json\n",
                "{{\"cmd\":\"bogus\",\"job\":\"b1\"}}\n",
                "{{\"cmd\":\"cancel\",\"job\":\"nope\"}}\n",
                "{{\"cmd\":\"shutdown\"}}\n"
            ),
            serde_json::to_string(&math_pdf.to_string_lossy()).unwrap(),
            serde_json::to_string(&math_pdf.to_string_lossy()).unwrap(),
        );

        let events = Arc::new(Mutex::new(Vec::<Value>::new()));
        let emit: Emit = {
            let evs = Arc::clone(&events);
            Arc::new(move |ev| evs.lock().unwrap().push(ev))
        };

        let code = serve_stream(
            Cursor::new(script.into_bytes()),
            emit,
            Some(work.join("missing.toml")),
            None,
            Some(work.clone()),
            false,
        )
        .await;
        assert_eq!(code, 0);

        let evs = events.lock().unwrap();
        // First event MUST be hello.
        assert_eq!(evs[0]["ev"], EV_HELLO);
        assert_eq!(evs[0]["protocol"], protocol::PROTOCOL_VERSION);
        assert_eq!(evs[0]["bridge_version"], protocol::BRIDGE_VERSION);
        assert_eq!(evs[0]["python"], "native");
        assert!(evs[0]["capabilities"].as_array().unwrap().iter().any(|v| v == "preview"));
        assert!(evs[0]["capabilities"].as_array().unwrap().iter().any(|v| v == "render"));
        assert!(evs[0]["config"].is_null());
        assert!(evs[0]["config_error"].is_string());

        // Pong received.
        assert!(evs.iter().any(|e| e["ev"] == EV_PONG && e["payload"]["n"] == 42));

        // Rendered r1 is a real PNG.
        let r1 = evs.iter().find(|e| e["job"] == "r1").expect("r1 response");
        assert_eq!(r1["ev"], EV_RENDERED);
        assert_eq!(r1["total"], 1);
        let png = BASE64_STANDARD.decode(r1["png"].as_str().unwrap()).unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

        // Out of range -> PageRangeError.
        let r2 = evs.iter().find(|e| e["job"] == "r2").expect("r2 response");
        assert_eq!(r2["ev"], protocol::EV_ERROR);
        assert_eq!(r2["error_type"], "PageRangeError");

        // Missing file -> FileNotFoundError.
        let r3 = evs.iter().find(|e| e["job"] == "r3").expect("r3 response");
        assert_eq!(r3["ev"], protocol::EV_ERROR);
        assert_eq!(r3["error_type"], "FileNotFoundError");

        // Malformed JSON and unknown command -> ProtocolError.
        assert!(
            evs.iter()
                .filter(|e| e["ev"] == protocol::EV_ERROR && e["error_type"] == "ProtocolError")
                .count()
                >= 2
        );

        // Cancel unknown job -> UnknownJobError.
        let cancel_err = evs
            .iter()
            .find(|e| e["job"] == "nope")
            .expect("cancel error");
        assert_eq!(cancel_err["error_type"], "UnknownJobError");

        let _ = fs::remove_dir_all(&work);
    }

    #[tokio::test]
    async fn server_rejects_non_native_text_engine_with_value_error() {
        let math_pdf = fixture_math_pdf();
        let events = Arc::new(Mutex::new(Vec::<Value>::new()));
        let emit: Emit = {
            let evs = Arc::clone(&events);
            Arc::new(move |ev| evs.lock().unwrap().push(ev))
        };
        let cancel = Arc::new(AtomicBool::new(false));
        run_one_command(
            json!({
                "cmd": "translate",
                "job": "j-bad-engine",
                "file": math_pdf.to_string_lossy(),
                "text_engine": "babeldoc",
            }),
            emit,
            None,
            None,
            None,
            cancel,
        )
        .await;
        let evs = events.lock().unwrap();
        assert_eq!(evs[0]["ev"], EV_ACCEPTED);
        let term = evs.last().unwrap();
        assert_eq!(term["ev"], protocol::EV_ERROR);
        assert_eq!(term["error_type"], "ValueError");
        assert_eq!(
            evs.iter()
                .filter(|e| protocol::is_terminal_event(e["ev"].as_str().unwrap_or("")))
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn server_check_job_emits_checked_then_single_done() {
        let math_pdf = fixture_math_pdf();
        let events = Arc::new(Mutex::new(Vec::<Value>::new()));
        let emit: Emit = {
            let evs = Arc::clone(&events);
            Arc::new(move |ev| evs.lock().unwrap().push(ev))
        };
        let cancel = Arc::new(AtomicBool::new(false));
        run_one_command(
            json!({
                "cmd": "check",
                "job": "c1",
                "file": math_pdf.to_string_lossy(),
            }),
            emit,
            None,
            None,
            None,
            cancel,
        )
        .await;
        let evs = events.lock().unwrap();
        assert_eq!(evs[0]["ev"], EV_ACCEPTED);
        assert!(evs.iter().any(|e| e["ev"] == EV_CHECKED && e["job"] == "c1"));
        let term = evs.last().unwrap();
        assert_eq!(term["ev"], EV_DONE);
        assert_eq!(term["job"], "c1");
        assert_eq!(term["report"]["action"], "reject");
        assert_eq!(
            evs.iter()
                .filter(|e| protocol::is_terminal_event(e["ev"].as_str().unwrap_or("")))
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn cancelled_job_emits_cancelled_never_done() {
        let math_pdf = fixture_math_pdf();
        let events = Arc::new(Mutex::new(Vec::<Value>::new()));
        let emit: Emit = {
            let evs = Arc::clone(&events);
            Arc::new(move |ev| evs.lock().unwrap().push(ev))
        };
        let cancel = Arc::new(AtomicBool::new(true));
        run_one_command(
            json!({
                "cmd": "check",
                "job": "c-cancel",
                "file": math_pdf.to_string_lossy(),
            }),
            emit,
            None,
            None,
            None,
            cancel,
        )
        .await;
        let evs = events.lock().unwrap();
        assert_eq!(evs[0]["ev"], EV_ACCEPTED);
        assert_eq!(evs.last().unwrap()["ev"], EV_CANCELLED);
        assert!(!evs.iter().any(|e| e["ev"] == EV_DONE));
        assert_eq!(
            evs.iter()
                .filter(|e| protocol::is_terminal_event(e["ev"].as_str().unwrap_or("")))
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn busy_slot_rejects_concurrent_work_command_and_render_does_not_take_slot() {
        let math_pdf = fixture_math_pdf();
        let events = Arc::new(Mutex::new(Vec::<Value>::new()));
        let emit: Emit = {
            let evs = Arc::clone(&events);
            Arc::new(move |ev| evs.lock().unwrap().push(ev))
        };
        let work = std::env::temp_dir().join(format!("pdf2zh-busy-test-{}", std::process::id()));
        let server = BridgeServer::with_emit(emit, None, None, Some(work.clone()), false);

        // Hold active slot with a pending dummy task to verify BusyError deterministically.
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        {
            let mut active = server.active.lock().unwrap();
            *active = Some(ActiveJob {
                id: "held-job".to_string(),
                cancel: Arc::new(AtomicBool::new(false)),
                handle: tokio::spawn(async move {
                    let _ = rx.await;
                }),
            });
        }

        // Second work command gets BusyError.
        let mut cmd = Map::new();
        cmd.insert("cmd".to_string(), json!("check"));
        cmd.insert("job".to_string(), json!("second-job"));
        cmd.insert("file".to_string(), json!(math_pdf.to_string_lossy()));
        assert!(server.accept_work(cmd, Arc::new(AtomicBool::new(false))).is_none());

        // Render still succeeds concurrently while a job holds the slot.
        let mut render_cmd = Map::new();
        render_cmd.insert("cmd".to_string(), json!("render"));
        render_cmd.insert("job".to_string(), json!("concurrent-r"));
        render_cmd.insert("file".to_string(), json!(math_pdf.to_string_lossy()));
        render_cmd.insert("page".to_string(), json!(1));
        render_cmd.insert("dpi".to_string(), json!(60));
        server.handle_render(&render_cmd);

        let _ = tx.send(());
        server.shutdown().await;

        let evs = events.lock().unwrap();
        assert!(
            evs.iter()
                .any(|e| e["job"] == "second-job" && e["error_type"] == "BusyError")
        );
        assert!(
            evs.iter()
                .any(|e| e["job"] == "concurrent-r" && e["ev"] == EV_RENDERED)
        );
        let _ = fs::remove_dir_all(&work);
    }
}
