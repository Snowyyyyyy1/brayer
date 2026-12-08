//! [INPUT]: depends on `reqwest`, `rusqlite`, `tokio`, `serde_json`, `sha2`, `regex`; depends on `crate::engine::errors::{EngineError, home_dir}` and `crate::engine::pyjson::dumps_sorted_ascii`
//! [OUTPUT]: exports `TranslatorConfig`, `TokenUsage`, `RateLimiter`, `TranslationCache`, `ResponseHook`, `TranslatorBackend`, `OpenAiTranslator`, `with_dispatch_observer`, `PLAIN_PROMPT`, `RETRIES`, `format_plain_prompt`, `strip_thought`, and `default_cache_path`
//! [POS]: pure-Rust OpenAI/Azure HTTP LLM translator, SQLite reply cache (`translations.v1.db`), QPS rate limiter, and atomic token usage tracker replacing `engine-bridge/pdf2zh_bridge/translator.py`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::cell::RefCell;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

thread_local! {
    static DISPATCH_OBSERVER: RefCell<Option<Box<dyn FnMut(Instant)>>> = RefCell::new(None);
}

/// Runs `f` with a thread-local callback invoked as soon as an uncached HTTP request clears the
/// local QPS rate limiter, so callers measure true server latency rather than local queue wait.
pub fn with_dispatch_observer<F, R>(observer: impl FnMut(Instant) + 'static, f: F) -> R
where
    F: FnOnce() -> R,
{
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            DISPATCH_OBSERVER.with(|slot| {
                *slot.borrow_mut() = None;
            });
        }
    }
    DISPATCH_OBSERVER.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(observer));
    });
    let _guard = Guard;
    f()
}

fn notify_dispatched(at: Instant) {
    DISPATCH_OBSERVER.with(|slot| {
        if let Some(cb) = slot.borrow_mut().as_mut() {
            cb(at);
        }
    });
}

use regex::Regex;
use reqwest::header::HeaderMap;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::engine::errors::{EngineError, home_dir};
use crate::engine::pyjson::dumps_sorted_ascii;

// ============================================================================
// Constants & Prompt Helpers
// ============================================================================

/// Plain-text single-paragraph translation prompt template.
pub const PLAIN_PROMPT: &str = "Translate the following text into {lang_out}. Return only the translation with no explanations or notes. Keep placeholders like {{1}}, code, identifiers, and proper nouns unchanged when translation is unnecessary.\n\n{text}";

/// Maximum retry attempts on HTTP 429 rate-limit responses (matches `translator.py`).
pub const RETRIES: usize = 100;

/// Maximum retry attempts on transient 5xx / network / timeout errors.
const TRANSIENT_RETRIES: usize = 5;

/// Initial backoff wait on retry (1 second, doubling up to `WAIT_MOST_SECS`).
const WAIT_FIRST_SECS: f64 = 1.0;
const WAIT_MOST_SECS: f64 = 15.0;

/// Upper bound on server-supplied `Retry-After` pause in seconds.
const MAX_RETRY_AFTER_SECS: f64 = 60.0;

/// Default HTTP request timeout when none is configured (matching OpenAI Python SDK default).
const DEFAULT_TIMEOUT_SECS: f64 = 600.0;

/// Default Azure OpenAI API version when none is configured.
const DEFAULT_AZURE_API_VERSION: &str = "2024-06-01";

/// Sleep granularity when waiting on rate-limit or retry backoff so cancellation reacts promptly.
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Formats a single paragraph using `PLAIN_PROMPT`.
pub fn format_plain_prompt(lang_out: &str, text: &str) -> String {
    format!(
        "Translate the following text into {lang_out}. Return only the translation with no explanations or notes. Keep placeholders like {{{{1}}}}, code, identifiers, and proper nouns unchanged when translation is unnecessary.\n\n{text}"
    )
}

/// Default SQLite translation cache path: `~/.cache/pdf2zh/translations.v1.db`.
pub fn default_cache_path() -> PathBuf {
    home_dir()
        .join(".cache")
        .join("pdf2zh")
        .join("translations.v1.db")
}

/// Trims surrounding whitespace and strips one leading `<think>...</think>` reasoning block,
/// matching Python `translator.py`'s `re.compile(r"^<think>.+?</think>", re.DOTALL)`.
pub fn strip_thought(raw: &str) -> String {
    static THOUGHT_RE: OnceLock<Regex> = OnceLock::new();
    let re = THOUGHT_RE
        .get_or_init(|| Regex::new(r"(?s)\A<think>.+?</think>").expect("valid thought regex"));
    let trimmed = raw.trim();
    re.replacen(trimmed, 1, "").into_owned()
}

/// Parses a `Retry-After` wait in seconds from HTTP response headers:
/// prefers Azure's `retry-after-ms` (ms -> s), else numeric `retry-after` (seconds).
pub fn parse_retry_after(headers: &HeaderMap) -> Option<f64> {
    let ms = headers
        .get("retry-after-ms")
        .and_then(|v| v.to_str().ok());
    let secs = headers.get("retry-after").and_then(|v| v.to_str().ok());
    parse_retry_after_values(ms, secs)
}

fn parse_retry_after_values(retry_after_ms: Option<&str>, retry_after: Option<&str>) -> Option<f64> {
    for (raw, unit) in [(retry_after_ms, 1000.0), (retry_after, 1.0)] {
        let Some(text) = raw else {
            continue;
        };
        let Ok(value) = text.trim().parse::<f64>() else {
            continue;
        };
        let seconds = value / unit;
        if seconds.is_finite() && seconds > 0.0 {
            return Some(seconds.min(MAX_RETRY_AFTER_SECS));
        }
    }
    None
}

// ============================================================================
// Shared Async HTTP Runtime Bridge
// ============================================================================

/// Returns a process-wide multi-thread Tokio runtime dedicated to reqwest HTTP I/O.
///
/// Using a separate runtime + `spawn` + `sync_channel` guarantees `OpenAiTranslator` can be called
/// safely from plain OS worker threads, Rayon pools, or inside another Tokio runtime without ever
/// triggering Tokio's "Cannot start a runtime from within a runtime" panic.
fn shared_http_runtime() -> &'static tokio::runtime::Runtime {
    static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .clamp(2, 4);
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(workers)
            .thread_name("pdf2zh-http")
            .enable_all()
            .build()
            .expect("failed to initialize shared HTTP tokio runtime")
    })
}

fn run_http<F, T>(fut: F, cancel: Arc<AtomicBool>) -> Result<T, EngineError>
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    if cancel.load(Ordering::Relaxed) {
        return Err(EngineError::new("Cancelled", "translation cancelled"));
    }
    let rt = shared_http_runtime();
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    rt.spawn(async move {
        let out = tokio::select! {
            res = fut => Ok(res),
            _ = wait_cancelled(cancel) => Err(EngineError::new("Cancelled", "translation cancelled")),
        };
        let _ = tx.send(out);
    });
    rx.recv()
        .map_err(|_| EngineError::new("RuntimeError", "HTTP worker task terminated unexpectedly"))?
}

async fn wait_cancelled(cancel: Arc<AtomicBool>) {
    while !cancel.load(Ordering::Relaxed) {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

// ============================================================================
// Configuration & Telemetry Types
// ============================================================================

/// Runtime configuration for `OpenAiTranslator` (decoupled from `config.rs`).
#[derive(Debug, Clone)]
pub struct TranslatorConfig {
    pub provider: String,
    pub model: String,
    pub base_url: String,
    pub api_key: String,
    pub timeout: f64,
    pub temperature: Option<f64>,
    pub reasoning_effort: Option<String>,
    pub extra_body: Option<Value>,
    pub enable_json_mode: bool,
    pub azure_api_version: Option<String>,
    pub azure_deployment: Option<String>,
    pub custom_system_prompt: Option<String>,
    pub lang_in: String,
    pub lang_out: String,
    pub qps: u32,
    pub ignore_cache: bool,
    pub cache_path: Option<PathBuf>,
}

impl Default for TranslatorConfig {
    fn default() -> Self {
        Self {
            provider: "openai".to_string(),
            model: "gpt-4o-mini".to_string(),
            base_url: "https://api.openai.com/v1".to_string(),
            api_key: String::new(),
            timeout: DEFAULT_TIMEOUT_SECS,
            temperature: None,
            reasoning_effort: None,
            extra_body: None,
            enable_json_mode: false,
            azure_api_version: None,
            azure_deployment: None,
            custom_system_prompt: None,
            lang_in: "en".to_string(),
            lang_out: "zh-CN".to_string(),
            qps: 4,
            ignore_cache: false,
            cache_path: None,
        }
    }
}

/// Snapshot of accumulated LLM token usage across a translation job.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenUsage {
    pub prompt: u64,
    pub completion: u64,
    pub cached: u64,
    pub total: u64,
}

impl TokenUsage {
    /// Ratio of prompt tokens served from provider KV prefix cache (`0.0` if `prompt == 0`).
    pub fn cache_hit_ratio(&self) -> f64 {
        if self.prompt == 0 {
            0.0
        } else {
            ((self.cached.min(self.prompt) as f64 / self.prompt as f64) * 10_000.0).round()
                / 10_000.0
        }
    }

    /// Serializes usage in the exact NDJSON bridge `token_usage` schema (`protocol.py`).
    pub fn as_json(&self) -> Value {
        json!({
            "total": self.total,
            "prompt": self.prompt,
            "completion": self.completion,
            "cache_hit_prompt": self.cached,
        })
    }
}

#[derive(Default)]
struct AtomicTokenUsage {
    prompt: AtomicU64,
    completion: AtomicU64,
    cached: AtomicU64,
    total: AtomicU64,
}

impl AtomicTokenUsage {
    fn record_json(&self, usage: &Value) {
        let Some(obj) = usage.as_object() else {
            return;
        };
        if let Some(v) = obj.get("total_tokens").and_then(Value::as_u64) {
            self.total.fetch_add(v, Ordering::Relaxed);
        }
        if let Some(v) = obj
            .get("prompt_tokens")
            .or_else(|| obj.get("input_tokens"))
            .and_then(Value::as_u64)
        {
            self.prompt.fetch_add(v, Ordering::Relaxed);
        }
        if let Some(v) = obj
            .get("completion_tokens")
            .or_else(|| obj.get("output_tokens"))
            .and_then(Value::as_u64)
        {
            self.completion.fetch_add(v, Ordering::Relaxed);
        }
        // Parse provider-specific KV prefix cache hit token counts:
        // - DeepSeek: `prompt_cache_hit_tokens`
        // - OpenAI Chat: `prompt_tokens_details.cached_tokens`
        // - OpenAI Responses / relays: `input_tokens_details.cached_tokens`
        // - Anthropic / OpenRouter / LiteLLM: `cache_read_input_tokens`
        let cached = obj
            .get("prompt_cache_hit_tokens")
            .and_then(Value::as_u64)
            .or_else(|| {
                obj.get("prompt_tokens_details")
                    .and_then(Value::as_object)
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(Value::as_u64)
            })
            .or_else(|| {
                obj.get("input_tokens_details")
                    .and_then(Value::as_object)
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(Value::as_u64)
            })
            .or_else(|| obj.get("cache_read_input_tokens").and_then(Value::as_u64));
        if let Some(v) = cached {
            self.cached.fetch_add(v, Ordering::Relaxed);
        }
    }

    fn snapshot(&self) -> TokenUsage {
        TokenUsage {
            prompt: self.prompt.load(Ordering::Relaxed),
            completion: self.completion.load(Ordering::Relaxed),
            cached: self.cached.load(Ordering::Relaxed),
            total: self.total.load(Ordering::Relaxed),
        }
    }
}

// ============================================================================
// Rate Limiter
// ============================================================================

struct LimiterState {
    next_allowed: Option<Instant>,
    interval: Duration,
}

/// Thread-safe Condvar-gated dynamic QPS rate limiter.
///
/// Unlike pre-booked future-slot reservation, each request claims a slot when it actually
/// dispatches, so adaptive QPS increases wake waiting workers immediately and cancellations
/// never consume future slots.
pub struct RateLimiter {
    state: Mutex<LimiterState>,
    changed: Condvar,
}

impl RateLimiter {
    pub fn new(qps: u32) -> Self {
        let limiter = Self {
            state: Mutex::new(LimiterState {
                next_allowed: None,
                interval: Duration::ZERO,
            }),
            changed: Condvar::new(),
        };
        limiter.set_max_qps(qps);
        limiter
    }

    /// Updates the maximum QPS (`0` disables rate limiting) and wakes waiting callers immediately
    /// when pacing speeds up.
    pub fn set_max_qps(&self, qps: u32) {
        self.set_max_qps_f64(f64::from(qps));
    }

    /// Updates the maximum QPS with fractional precision (`<= 0` or non-finite disables limiting).
    pub fn set_max_qps_f64(&self, qps: f64) {
        let interval = if qps.is_finite() && qps > 0.0 {
            Duration::from_secs_f64(1.0 / qps)
        } else {
            Duration::ZERO
        };
        if let Ok(mut guard) = self.state.lock() {
            guard.interval = interval;
            if interval.is_zero() {
                guard.next_allowed = None;
            } else if let Some(next) = guard.next_allowed {
                let cap = Instant::now() + interval;
                if next > cap {
                    guard.next_allowed = Some(cap);
                }
            }
            self.changed.notify_all();
        }
    }

    /// Waits until the next QPS slot is available, checking `cancel` periodically and waking
    /// immediately if `set_max_qps` increases throughput.
    pub fn acquire(&self, cancel: &AtomicBool) -> Result<(), EngineError> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(EngineError::new("Cancelled", "cancel requested"));
            }
            if guard.interval.is_zero() {
                return Ok(());
            }
            let now = Instant::now();
            if let Some(target) = guard.next_allowed
                && target > now
            {
                let wait = (target - now).min(CANCEL_POLL_INTERVAL);
                let (next_guard, _) = self
                    .changed
                    .wait_timeout(guard, wait)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                guard = next_guard;
                continue;
            }
            guard.next_allowed = Some(now + guard.interval);
            return Ok(());
        }
    }
}

fn sleep_until_or_cancel(target: Instant, cancel: &AtomicBool) -> Result<(), EngineError> {
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(EngineError::new("Cancelled", "cancel requested"));
        }
        let now = Instant::now();
        if now >= target {
            return Ok(());
        }
        let remaining = target - now;
        std::thread::sleep(remaining.min(CANCEL_POLL_INTERVAL));
    }
}

// ============================================================================
// SQLite Translation Cache
// ============================================================================

/// Default LRU row limit for `translations.v1.db`.
pub const DEFAULT_MAX_CACHE_ENTRIES: u64 = 100_000;
/// Default LRU payload byte limit for `translations.v1.db` (256 MiB logical key+text).
pub const DEFAULT_MAX_CACHE_BYTES: u64 = 256 * 1024 * 1024;
/// Run periodic LRU prune check every N writes to keep `put` overhead near zero.
const PRUNE_WRITE_INTERVAL: u64 = 64;

/// Snapshot of SQLite translation cache utilization for `doctor` and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheStats {
    pub path: PathBuf,
    pub exists: bool,
    pub entries: u64,
    pub payload_bytes: u64,
    pub file_bytes: u64,
    pub max_entries: u64,
    pub max_bytes: u64,
}

fn unix_epoch_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Shared SQLite translation reply cache (`translations.v1.db`) with backwards-compatible
/// LRU eviction (`last_used_at` column auto-migrated on legacy databases).
pub struct TranslationCache {
    path: PathBuf,
    conn: Mutex<Option<Connection>>,
    max_entries: u64,
    max_bytes: u64,
    writes_since_prune: AtomicU64,
}

impl TranslationCache {
    pub fn new(path: PathBuf) -> Self {
        Self::with_limits(path, DEFAULT_MAX_CACHE_ENTRIES, DEFAULT_MAX_CACHE_BYTES)
    }

    pub fn with_limits(path: PathBuf, max_entries: u64, max_bytes: u64) -> Self {
        Self {
            path,
            conn: Mutex::new(None),
            max_entries,
            max_bytes,
            writes_since_prune: AtomicU64::new(0),
        }
    }

    pub fn default_path() -> Self {
        Self::new(default_cache_path())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn ensure_open<'a>(
        &self,
        slot: &'a mut Option<Connection>,
    ) -> Result<&'a Connection, rusqlite::Error> {
        if slot.is_none() {
            if let Some(parent) = self.path.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = std::fs::create_dir_all(parent);
            }
            let conn = Connection::open(&self.path)?;
            conn.busy_timeout(Duration::from_secs(5))?;
            conn.execute_batch(
                "PRAGMA journal_mode=WAL;\n\
                 PRAGMA synchronous=NORMAL;\n\
                 PRAGMA temp_store=MEMORY;\n\
                 PRAGMA cache_size=-16000;\n\
                 CREATE TABLE IF NOT EXISTS reply (\n\
                     key TEXT PRIMARY KEY,\n\
                     text TEXT NOT NULL,\n\
                     last_used_at INTEGER NOT NULL DEFAULT 0\n\
                 );",
            )?;
            // Idempotent migration for pre-LRU `translations.v1.db` databases.
            let _ = conn.execute(
                "ALTER TABLE reply ADD COLUMN last_used_at INTEGER NOT NULL DEFAULT 0",
                [],
            );
            let _ = conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_reply_last_used ON reply(last_used_at)",
                [],
            );
            *slot = Some(conn);
        }
        Ok(slot.as_ref().expect("connection initialized"))
    }

    pub fn get(&self, key: &str) -> Result<Option<String>, rusqlite::Error> {
        const TOUCH_INTERVAL_SECS: i64 = 3600;
        let mut guard = self
            .conn
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let conn = self.ensure_open(&mut guard)?;
        let hit: Option<(String, i64)> = {
            let mut stmt =
                conn.prepare_cached("SELECT text, last_used_at FROM reply WHERE key = ?1")?;
            stmt.query_row(params![key], |row| Ok((row.get(0)?, row.get(1)?)))
                .optional()?
        };
        if let Some((text, last_used_at)) = hit {
            let now = unix_epoch_secs();
            if now.saturating_sub(last_used_at) >= TOUCH_INTERVAL_SECS {
                if let Ok(mut stmt) =
                    conn.prepare_cached("UPDATE reply SET last_used_at = ?1 WHERE key = ?2")
                {
                    let _ = stmt.execute(params![now, key]);
                }
            }
            return Ok(Some(text));
        }
        Ok(None)
    }

    pub fn put(&self, key: &str, text: &str) -> Result<(), rusqlite::Error> {
        let mut guard = self
            .conn
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let conn = self.ensure_open(&mut guard)?;
        let now = unix_epoch_secs();
        {
            let mut stmt = conn.prepare_cached(
                "INSERT OR REPLACE INTO reply (key, text, last_used_at) VALUES (?1, ?2, ?3)",
            )?;
            stmt.execute(params![key, text, now])?;
        }
        let writes = self.writes_since_prune.fetch_add(1, Ordering::Relaxed) + 1;
        if writes.is_multiple_of(PRUNE_WRITE_INTERVAL) {
            let _ = Self::prune_conn(conn, self.max_entries, self.max_bytes);
        }
        Ok(())
    }

    /// Evicts oldest entries until both row count and logical payload bytes are within bounds.
    pub fn prune_to(&self, max_entries: u64, max_bytes: u64) -> Result<u64, rusqlite::Error> {
        let mut guard = self
            .conn
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let conn = self.ensure_open(&mut guard)?;
        Self::prune_conn(conn, max_entries, max_bytes)
    }

    fn prune_conn(
        conn: &Connection,
        max_entries: u64,
        max_bytes: u64,
    ) -> Result<u64, rusqlite::Error> {
        let mut removed = 0u64;
        if max_entries > 0 {
            let count: i64 = conn.query_row("SELECT COUNT(*) FROM reply", [], |r| r.get(0))?;
            if count > 0 && (count as u64) > max_entries {
                let excess = (count as u64) - max_entries;
                let deleted = conn.execute(
                    "DELETE FROM reply WHERE rowid IN (\n\
                        SELECT rowid FROM reply ORDER BY last_used_at ASC, rowid ASC LIMIT ?1\n\
                     )",
                    params![excess as i64],
                )?;
                removed += deleted as u64;
            }
        }
        if max_bytes > 0 {
            loop {
                let total_bytes: i64 = conn.query_row(
                    "SELECT COALESCE(SUM(LENGTH(CAST(key AS BLOB)) + LENGTH(CAST(text AS BLOB))), 0) FROM reply",
                    [],
                    |r| r.get(0),
                )?;
                if total_bytes <= 0 || (total_bytes as u64) <= max_bytes {
                    break;
                }
                let deleted = conn.execute(
                    "DELETE FROM reply WHERE rowid IN (\n\
                        SELECT rowid FROM reply ORDER BY last_used_at ASC, rowid ASC LIMIT 256\n\
                     )",
                    [],
                )?;
                if deleted == 0 {
                    break;
                }
                removed += deleted as u64;
            }
        }
        Ok(removed)
    }

    /// Inspects cache utilization without creating the database if it does not yet exist.
    pub fn stats(&self) -> CacheStats {
        let exists = self.path.is_file();
        let file_bytes = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        if !exists {
            return CacheStats {
                path: self.path.clone(),
                exists: false,
                entries: 0,
                payload_bytes: 0,
                file_bytes: 0,
                max_entries: self.max_entries,
                max_bytes: self.max_bytes,
            };
        }
        let (entries, payload_bytes) = (|| -> Result<(u64, u64), rusqlite::Error> {
            let mut guard = self
                .conn
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let conn = self.ensure_open(&mut guard)?;
            let count: i64 = conn.query_row("SELECT COUNT(*) FROM reply", [], |r| r.get(0))?;
            let bytes: i64 = conn.query_row(
                "SELECT COALESCE(SUM(LENGTH(CAST(key AS BLOB)) + LENGTH(CAST(text AS BLOB))), 0) FROM reply",
                [],
                |r| r.get(0),
            )?;
            Ok((count.max(0) as u64, bytes.max(0) as u64))
        })()
        .unwrap_or((0, 0));

        CacheStats {
            path: self.path.clone(),
            exists: true,
            entries,
            payload_bytes,
            file_bytes,
            max_entries: self.max_entries,
            max_bytes: self.max_bytes,
        }
    }
}

// ============================================================================
// TranslatorBackend Trait & Response Hook
// ============================================================================

/// Callback invoked on every HTTP response with `(status_code, parsed_retry_after_seconds)`.
pub type ResponseHook = Arc<dyn Fn(u16, Option<f64>) + Send + Sync>;

/// Abstract translation backend consumed by `own_engine`, `review`, and tests.
pub trait TranslatorBackend: Send + Sync {
    fn lang_out(&self) -> &str;
    fn supports_prompt(&self) -> bool;
    fn set_max_qps(&self, qps: u32);
    fn set_response_hook(&self, hook: ResponseHook);
    /// Attaches a per-job cancellation flag so rate-limit waits, retry sleeps, and in-flight
    /// HTTP requests abort promptly when the job is cancelled.
    fn set_cancel(&self, _cancel: Arc<AtomicBool>) {}
    fn token_usage(&self) -> TokenUsage;
    fn translate(&self, text: &str, ignore_cache: bool) -> Result<String, EngineError>;
    fn llm_translate(
        &self,
        prompt: &str,
        ignore_cache: bool,
        request_json_mode: bool,
    ) -> Result<String, EngineError>;

    /// Translates using a separate stable `system` message (for server-side KV prefix caching)
    /// and a per-batch `user` message. Default implementation concatenates them for mock backends.
    fn llm_translate_messages(
        &self,
        system: Option<&str>,
        user: &str,
        ignore_cache: bool,
        request_json_mode: bool,
    ) -> Result<String, EngineError> {
        match system.map(str::trim).filter(|s| !s.is_empty()) {
            Some(sys) => {
                let combined = format!("{sys}\n{user}");
                self.llm_translate(&combined, ignore_cache, request_json_mode)
            }
            None => self.llm_translate(user, ignore_cache, request_json_mode),
        }
    }

    /// Low-latency variant for lightweight auxiliary JSON helpers (`ask_brief`, `review`):
    /// disables thinking mode or lowers reasoning effort when configured so helper requests do
    /// not stall behind deep deliberation. Defaults to [`TranslatorBackend::llm_translate`].
    fn llm_translate_fast(
        &self,
        prompt: &str,
        ignore_cache: bool,
        request_json_mode: bool,
    ) -> Result<String, EngineError> {
        self.llm_translate(prompt, ignore_cache, request_json_mode)
    }
}

// ============================================================================
// OpenAiTranslator
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AuthStyle {
    Bearer,
    AzureApiKey,
}

/// Pure-Rust OpenAI-compatible (and Azure OpenAI) chat-completions translator with SQLite cache,
/// adaptive QPS limiter, response hook for 429 feedback, and exponential-backoff retries.
pub struct OpenAiTranslator {
    config: TranslatorConfig,
    endpoint_url: String,
    auth_style: AuthStyle,
    key_prefix: String,
    client: reqwest::Client,
    rate_limiter: RateLimiter,
    cache: TranslationCache,
    usage: AtomicTokenUsage,
    response_hook: RwLock<Option<ResponseHook>>,
    cancel: RwLock<Arc<AtomicBool>>,
    max_retries: usize,
    wait_first: Duration,
    wait_most: Duration,
}

impl OpenAiTranslator {
    pub fn new(config: TranslatorConfig) -> Result<Self, EngineError> {
        let (endpoint_url, auth_style) = resolve_endpoint(&config)?;
        let key_prefix = build_key_prefix(&config);

        let timeout_secs = if config.timeout.is_finite() && config.timeout > 0.0 {
            config.timeout
        } else {
            DEFAULT_TIMEOUT_SECS
        };

        let mut builder = reqwest::Client::builder()
            .timeout(Duration::from_secs_f64(timeout_secs))
            .connect_timeout(Duration::from_secs(30))
            .tcp_nodelay(true)
            .pool_max_idle_per_host(128)
            .redirect(reqwest::redirect::Policy::none());
        if is_loopback_url(&endpoint_url) {
            builder = builder.no_proxy();
        }
        let client = builder.build().map_err(|err| {
            EngineError::new("HttpClientError", format!("failed to build HTTP client: {err}"))
        })?;

        let cache_path = config
            .cache_path
            .clone()
            .unwrap_or_else(default_cache_path);
        let rate_limiter = RateLimiter::new(config.qps);

        Ok(Self {
            config,
            endpoint_url,
            auth_style,
            key_prefix,
            client,
            rate_limiter,
            cache: TranslationCache::new(cache_path),
            usage: AtomicTokenUsage::default(),
            response_hook: RwLock::new(None),
            cancel: RwLock::new(Arc::new(AtomicBool::new(false))),
            max_retries: RETRIES,
            wait_first: Duration::from_secs_f64(WAIT_FIRST_SECS),
            wait_most: Duration::from_secs_f64(WAIT_MOST_SECS),
        })
    }

    /// Attaches a shared cancellation flag used to interrupt rate-limit waits, retry sleeps,
    /// and in-flight HTTP requests.
    pub fn with_cancel(self, cancel: Arc<AtomicBool>) -> Self {
        self.set_cancel(cancel);
        self
    }

    fn current_cancel(&self) -> Arc<AtomicBool> {
        self.cancel
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Overrides the retry count and backoff bounds (primarily for fast deterministic tests).
    pub fn with_retry_policy(
        mut self,
        max_retries: usize,
        wait_first: Duration,
        wait_most: Duration,
    ) -> Self {
        self.max_retries = max_retries.max(1);
        self.wait_first = wait_first;
        self.wait_most = wait_most.max(wait_first);
        self
    }

    /// Deterministic Python-compatible JSON prefix included in every SQLite cache key.
    pub fn key_prefix(&self) -> &str {
        &self.key_prefix
    }

    /// Resolved chat-completions endpoint URL.
    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    /// Computes the exact SHA-256 hex cache key matching `translator.py` byte-for-byte.
    pub fn cache_key(&self, prompt: &str, request_json_mode: bool) -> String {
        self.cache_key_messages(None, prompt, request_json_mode)
    }

    /// Computes a deterministic SHA-256 hex cache key for `(system, user)` message pairs.
    /// When `system` is `None` or empty, returns the exact single-prompt cache key.
    pub fn cache_key_messages(
        &self,
        system: Option<&str>,
        user: &str,
        request_json_mode: bool,
    ) -> String {
        let json_mode = self.config.enable_json_mode && request_json_mode;
        let sys = system.map(str::trim).filter(|s| !s.is_empty());
        let raw = match sys {
            Some(s) => format!(
                "{}\n{}\nsys:{}\nuser:{}",
                self.key_prefix,
                usize::from(json_mode),
                s,
                user
            ),
            None => format!("{}\n{}\n{}", self.key_prefix, usize::from(json_mode), user),
        };
        let digest = Sha256::digest(raw.as_bytes());
        hex_lower(&digest)
    }

    /// Builds the OpenAI chat-completions JSON request payload.
    ///
    /// Composes `custom_system_prompt` and per-document `system` prefix into one stable
    /// `role: "system"` message so OpenAI / DeepSeek / Qwen / Gemini KV prefix caches hit
    /// across all batches of a document.
    fn build_request_body(
        &self,
        system: Option<&str>,
        user: &str,
        request_json_mode: bool,
        fast_mode: bool,
    ) -> Value {
        let mut body = Map::new();
        body.insert("model".to_string(), Value::String(self.config.model.clone()));

        let mut messages = Vec::with_capacity(2);
        let custom_sys = self
            .config
            .custom_system_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let req_sys = system.map(str::trim).filter(|s| !s.is_empty());
        let combined_sys = match (custom_sys, req_sys) {
            (Some(a), Some(b)) => Some(format!("{a}\n\n{b}")),
            (Some(a), None) => Some(a.to_string()),
            (None, Some(b)) => Some(b.to_string()),
            (None, None) => None,
        };
        if let Some(sys) = combined_sys {
            messages.push(json!({"role": "system", "content": sys}));
        }
        messages.push(json!({"role": "user", "content": user}));
        body.insert("messages".to_string(), Value::Array(messages));

        if let Some(temp) = self.config.temperature
            && temp.is_finite()
            && let Some(num) = serde_json::Number::from_f64(temp)
        {
            body.insert("temperature".to_string(), Value::Number(num));
        }

        let has_thinking_switch = matches!(
            &self.config.extra_body,
            Some(Value::Object(extra)) if extra.contains_key("thinking")
        );

        if let Some(effort) = self
            .config
            .reasoning_effort
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !(fast_mode && has_thinking_switch) {
                let effective = if fast_mode { "low" } else { effort };
                body.insert(
                    "reasoning_effort".to_string(),
                    Value::String(effective.to_string()),
                );
            }
        }

        if self.config.enable_json_mode && request_json_mode {
            body.insert(
                "response_format".to_string(),
                json!({"type": "json_object"}),
            );
        }

        if let Some(Value::Object(extra)) = &self.config.extra_body {
            for (k, v) in extra {
                if fast_mode && k == "thinking" {
                    body.insert(k.clone(), json!({"type": "disabled"}));
                } else {
                    body.insert(k.clone(), v.clone());
                }
            }
        }

        Value::Object(body)
    }

    fn invoke_response_hook(&self, status: u16, retry_after: Option<f64>) {
        let hook = self
            .response_hook
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if let Some(cb) = hook {
            cb(status, retry_after);
        }
    }

    fn do_llm_translate(
        &self,
        system: Option<&str>,
        user: &str,
        request_json_mode: bool,
        fast_mode: bool,
    ) -> Result<String, EngineError> {
        let body = self.build_request_body(system, user, request_json_mode, fast_mode);
        let payload = Arc::new(serde_json::to_vec(&body).map_err(|err| {
            EngineError::new("JsonError", format!("failed to serialize request body: {err}"))
        })?);
        let mut wait = self.wait_first;
        let mut transient_errors = 0usize;

        for attempt in 1..=self.max_retries {
            if self.current_cancel().load(Ordering::Relaxed) {
                return Err(EngineError::new("Cancelled", "cancel requested"));
            }

            let response = self.send_once(&payload)?;
            match response {
                SendOutcome::Http {
                    status,
                    retry_after,
                    body_text,
                } => {
                    self.invoke_response_hook(status, retry_after);

                    if (200..300).contains(&status) {
                        return self.parse_success_body(&body_text);
                    }

                    if status == 429 {
                        if attempt == self.max_retries {
                            return Err(EngineError::new(
                                "RateLimitError",
                                format!(
                                    "rate limited (HTTP 429) after {attempt} attempts: {}",
                                    truncate_body(&body_text)
                                ),
                            ));
                        }
                        let pause = retry_after
                            .map(Duration::from_secs_f64)
                            .unwrap_or(wait)
                            .min(Duration::from_secs_f64(MAX_RETRY_AFTER_SECS));
                        sleep_until_or_cancel(Instant::now() + pause, &self.current_cancel())?;
                        wait = (wait * 2).min(self.wait_most);
                        continue;
                    }

                    if status == 408 || (500..600).contains(&status) {
                        transient_errors += 1;
                        if transient_errors >= TRANSIENT_RETRIES || attempt == self.max_retries {
                            return Err(EngineError::new(
                                "APIStatusError",
                                format!(
                                    "upstream HTTP {status} after {transient_errors} attempts: {}",
                                    truncate_body(&body_text)
                                ),
                            ));
                        }
                        let pause = retry_after
                            .map(Duration::from_secs_f64)
                            .unwrap_or(wait)
                            .min(self.wait_most);
                        sleep_until_or_cancel(Instant::now() + pause, &self.current_cancel())?;
                        wait = (wait * 2).min(self.wait_most);
                        continue;
                    }

                    return Err(classify_http_error(status, &body_text));
                }
                SendOutcome::Transport { message, retryable } => {
                    if !retryable {
                        return Err(EngineError::new("APIConnectionError", message));
                    }
                    transient_errors += 1;
                    if transient_errors >= TRANSIENT_RETRIES || attempt == self.max_retries {
                        return Err(EngineError::new("APIConnectionError", message));
                    }
                    sleep_until_or_cancel(Instant::now() + wait, &self.current_cancel())?;
                    wait = (wait * 2).min(self.wait_most);
                }
            }
        }

        Err(EngineError::new(
            "RateLimitError",
            "exhausted translation retries",
        ))
    }

    fn send_once(&self, payload: &Arc<Vec<u8>>) -> Result<SendOutcome, EngineError> {
        let client = self.client.clone();
        let url = self.endpoint_url.clone();
        let api_key = self.config.api_key.clone();
        let auth_style = self.auth_style;
        let payload = Arc::clone(payload);
        let cancel = self.current_cancel();

        run_http(
            async move {
                let mut req = client
                    .post(&url)
                    .header(reqwest::header::CONTENT_TYPE, "application/json")
                    .body(payload.as_ref().clone());
                if !api_key.is_empty() {
                    req = match auth_style {
                        AuthStyle::Bearer => req.bearer_auth(&api_key),
                        AuthStyle::AzureApiKey => req.header("api-key", &api_key),
                    };
                }
                match req.send().await {
                    Ok(resp) => {
                        let status = resp.status().as_u16();
                        let retry_after = parse_retry_after(resp.headers());
                        match resp.text().await {
                            Ok(body_text) => SendOutcome::Http {
                                status,
                                retry_after,
                                body_text,
                            },
                            Err(err) => SendOutcome::Transport {
                                message: format!("failed reading HTTP response body: {err}"),
                                retryable: true,
                            },
                        }
                    }
                    Err(err) => {
                        let retryable = err.is_timeout() || err.is_connect() || err.is_request();
                        let kind = if err.is_timeout() {
                            "HTTP request timed out"
                        } else {
                            "HTTP request failed"
                        };
                        SendOutcome::Transport {
                            message: format!("{kind}: {err}"),
                            retryable,
                        }
                    }
                }
            },
            cancel,
        )
    }

    fn parse_success_body(&self, body_text: &str) -> Result<String, EngineError> {
        let parsed: Value = serde_json::from_str(body_text).map_err(|err| {
            EngineError::new(
                "APIResponseError",
                format!(
                    "invalid JSON from translation API: {err} (body: {})",
                    truncate_body(body_text)
                ),
            )
        })?;

        if let Some(usage) = parsed.get("usage") {
            self.usage.record_json(usage);
        }

        let choices = parsed
            .get("choices")
            .and_then(Value::as_array)
            .filter(|arr| !arr.is_empty())
            .ok_or_else(|| {
                EngineError::new(
                    "APIResponseError",
                    format!(
                        "missing choices in translation response: {}",
                        truncate_body(body_text)
                    ),
                )
            })?;

        let content = choices[0]
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("");

        Ok(strip_thought(content))
    }
}

enum SendOutcome {
    Http {
        status: u16,
        retry_after: Option<f64>,
        body_text: String,
    },
    Transport {
        message: String,
        retryable: bool,
    },
}

impl TranslatorBackend for OpenAiTranslator {
    fn lang_out(&self) -> &str {
        &self.config.lang_out
    }

    fn supports_prompt(&self) -> bool {
        true
    }

    fn set_max_qps(&self, qps: u32) {
        self.rate_limiter.set_max_qps(qps);
    }

    fn set_response_hook(&self, hook: ResponseHook) {
        let mut guard = self
            .response_hook
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some(hook);
    }

    fn set_cancel(&self, cancel: Arc<AtomicBool>) {
        let mut guard = self
            .cancel
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = cancel;
    }

    fn token_usage(&self) -> TokenUsage {
        self.usage.snapshot()
    }

    fn translate(&self, text: &str, ignore_cache: bool) -> Result<String, EngineError> {
        let prompt = format_plain_prompt(&self.config.lang_out, text);
        self.llm_translate(&prompt, ignore_cache, false)
    }

    fn llm_translate(
        &self,
        prompt: &str,
        ignore_cache: bool,
        request_json_mode: bool,
    ) -> Result<String, EngineError> {
        self.llm_translate_messages(None, prompt, ignore_cache, request_json_mode)
    }

    fn llm_translate_messages(
        &self,
        system: Option<&str>,
        user: &str,
        ignore_cache: bool,
        request_json_mode: bool,
    ) -> Result<String, EngineError> {
        self.llm_translate_inner(system, user, ignore_cache, request_json_mode, false)
    }

    fn llm_translate_fast(
        &self,
        prompt: &str,
        ignore_cache: bool,
        request_json_mode: bool,
    ) -> Result<String, EngineError> {
        self.llm_translate_inner(None, prompt, ignore_cache, request_json_mode, true)
    }
}

impl OpenAiTranslator {
    fn llm_translate_inner(
        &self,
        system: Option<&str>,
        user: &str,
        ignore_cache: bool,
        request_json_mode: bool,
        fast_mode: bool,
    ) -> Result<String, EngineError> {
        let use_cache = !(self.config.ignore_cache || ignore_cache);
        let key = if use_cache {
            Some(self.cache_key_messages(system, user, request_json_mode))
        } else {
            None
        };

        if let Some(ref k) = key
            && let Ok(Some(hit)) = self.cache.get(k)
        {
            return Ok(hit);
        }

        self.rate_limiter.acquire(&self.current_cancel())?;
        notify_dispatched(Instant::now());
        let reply = self.do_llm_translate(system, user, request_json_mode, fast_mode)?;

        if let Some(ref k) = key {
            let _ = self.cache.put(k, &reply);
        }

        Ok(reply)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn build_key_prefix(config: &TranslatorConfig) -> String {
    let mut map = Map::new();
    map.insert("lang_in".to_string(), Value::String(config.lang_in.clone()));
    map.insert(
        "lang_out".to_string(),
        Value::String(config.lang_out.clone()),
    );
    map.insert("model".to_string(), Value::String(config.model.clone()));
    map.insert("json".to_string(), Value::Bool(config.enable_json_mode));

    if let Some(temp) = config.temperature
        && temp.is_finite()
        && let Some(num) = serde_json::Number::from_f64(temp)
    {
        map.insert("temperature".to_string(), Value::Number(num));
    }
    if let Some(effort) = config
        .reasoning_effort
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        map.insert(
            "reasoning_effort".to_string(),
            Value::String(effort.to_string()),
        );
    }
    if let Some(Value::Object(extra)) = &config.extra_body
        && !extra.is_empty()
    {
        map.insert("extra_body".to_string(), Value::Object(extra.clone()));
    }
    if let Some(sys) = config
        .custom_system_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        map.insert(
            "custom_system_prompt".to_string(),
            Value::String(sys.to_string()),
        );
    }

    dumps_sorted_ascii(&Value::Object(map))
}

fn is_azure_config(config: &TranslatorConfig) -> bool {
    config.provider.eq_ignore_ascii_case("azureopenai")
        || config.provider.eq_ignore_ascii_case("azure")
        || config
            .azure_deployment
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        || config
            .azure_api_version
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
}

fn resolve_endpoint(config: &TranslatorConfig) -> Result<(String, AuthStyle), EngineError> {
    if is_azure_config(config) {
        let base = config.base_url.trim().trim_end_matches('/');
        if base.is_empty() {
            return Err(EngineError::new(
                "ConfigError",
                "Azure OpenAI base_url is required",
            ));
        }
        let deployment = config
            .azure_deployment
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(config.model.trim());
        if deployment.is_empty() {
            return Err(EngineError::new(
                "ConfigError",
                "Azure OpenAI deployment or model name is required",
            ));
        }
        let version = config
            .azure_api_version
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_AZURE_API_VERSION);
        let url = format!(
            "{base}/openai/deployments/{deployment}/chat/completions?api-version={version}"
        );
        return Ok((url, AuthStyle::AzureApiKey));
    }

    let raw = config.base_url.trim();
    let trimmed = if raw.is_empty() {
        "https://api.openai.com/v1"
    } else {
        raw.trim_end_matches('/')
    };
    let normalized = trimmed
        .strip_suffix("/chat/completions")
        .unwrap_or(trimmed)
        .trim_end_matches('/');
    let url = format!("{normalized}/chat/completions");
    Ok((url, AuthStyle::Bearer))
}

fn is_loopback_url(url: &str) -> bool {
    let Some((_, rest)) = url.split_once("://") else {
        return false;
    };
    let authority = rest.split('/').next().unwrap_or("");
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

fn classify_http_error(status: u16, body: &str) -> EngineError {
    let error_type = match status {
        400 => "BadRequestError",
        401 => "AuthenticationError",
        403 => "PermissionDeniedError",
        404 => "NotFoundError",
        422 => "UnprocessableEntityError",
        _ => "APIStatusError",
    };
    EngineError::new(
        error_type,
        format!("upstream HTTP {status}: {}", truncate_body(body)),
    )
}

fn truncate_body(body: &str) -> String {
    const LIMIT: usize = 300;
    let trimmed = body.trim();
    let mut chars = trimmed.chars();
    let head: String = chars.by_ref().take(LIMIT).collect();
    if chars.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;

    fn unique_temp_db(tag: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "pdf2zh_translator_test_{}_{}_{}.db",
            std::process::id(),
            tag,
            id
        ))
    }

    struct MockResponse {
        status: u16,
        headers: Vec<(String, String)>,
        body: String,
    }

    struct CapturedRequest {
        request_line: String,
        headers: Vec<(String, String)>,
        body: String,
    }

    /// Spawns a lightweight local HTTP/1.1 mock server on `127.0.0.1:0`.
    fn spawn_mock_server(
        responses: Vec<MockResponse>,
    ) -> (
        String,
        Arc<Mutex<Vec<CapturedRequest>>>,
        std::thread::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let captured = Arc::new(Mutex::new(Vec::new()));
        let captured_clone = Arc::clone(&captured);

        let handle = std::thread::spawn(move || {
            for resp in responses {
                let (mut stream, _) = listener.accept().expect("accept connection");
                let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));

                let mut request_line = String::new();
                reader.read_line(&mut request_line).expect("read req line");

                let mut headers = Vec::new();
                let mut content_length = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).expect("read header");
                    let trimmed = line.trim_end_matches(['\r', '\n']);
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = trimmed.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                        headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
                    }
                }

                let mut body_bytes = vec![0u8; content_length];
                if content_length > 0 {
                    reader.read_exact(&mut body_bytes).expect("read req body");
                }
                let body = String::from_utf8_lossy(&body_bytes).into_owned();
                captured_clone.lock().unwrap().push(CapturedRequest {
                    request_line: request_line.trim().to_string(),
                    headers,
                    body,
                });

                let reason = match resp.status {
                    200 => "OK",
                    401 => "Unauthorized",
                    429 => "Too Many Requests",
                    500 => "Internal Server Error",
                    _ => "Status",
                };
                let mut raw = format!(
                    "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
                    resp.status,
                    reason,
                    resp.body.len()
                );
                for (k, v) in &resp.headers {
                    raw.push_str(&format!("{k}: {v}\r\n"));
                }
                raw.push_str("\r\n");
                raw.push_str(&resp.body);
                stream.write_all(raw.as_bytes()).expect("write response");
                stream.flush().expect("flush response");
            }
        });

        (format!("http://{addr}"), captured, handle)
    }

    #[test]
    fn cache_key_matches_python_translator_golden_vectors() {
        // Golden case 1: standard OpenAI with temperature=0.0 and json_mode=true
        let cfg1 = TranslatorConfig {
            model: "deepseek-chat".to_string(),
            lang_in: "en".to_string(),
            lang_out: "zh-CN".to_string(),
            enable_json_mode: true,
            temperature: Some(0.0),
            ..TranslatorConfig::default()
        };
        let t1 = OpenAiTranslator::new(cfg1).unwrap();
        assert_eq!(
            t1.key_prefix(),
            r#"{"json": true, "lang_in": "en", "lang_out": "zh-CN", "model": "deepseek-chat", "temperature": 0.0}"#
        );
        assert_eq!(
            t1.cache_key("Hello world", true),
            "0cd25ca6b5afba6051db642d0c4a6a82a8e0eda648f509828ca7eb5393501de6"
        );

        // Golden case 2: extra_body + reasoning_effort + non-ASCII prompt
        let cfg2 = TranslatorConfig {
            model: "deepseek-v4-chat".to_string(),
            lang_in: "en".to_string(),
            lang_out: "zh-CN".to_string(),
            enable_json_mode: false,
            reasoning_effort: Some("high".to_string()),
            extra_body: Some(json!({"thinking": {"type": "enabled"}})),
            ..TranslatorConfig::default()
        };
        let t2 = OpenAiTranslator::new(cfg2).unwrap();
        assert_eq!(
            t2.key_prefix(),
            r#"{"extra_body": {"thinking": {"type": "enabled"}}, "json": false, "lang_in": "en", "lang_out": "zh-CN", "model": "deepseek-v4-chat", "reasoning_effort": "high"}"#
        );
        assert_eq!(
            t2.cache_key("Test 中文", false),
            "db458c5edeb3c71966d2f4f1d3c9a349a510cea863da35313545017f3c0a6b46"
        );
    }

    #[test]
    fn sqlite_cache_roundtrip_and_overwrite() {
        let db_path = unique_temp_db("cache");
        let cache = TranslationCache::new(db_path.clone());
        assert_eq!(cache.get("missing").unwrap(), None);

        cache.put("k1", "你好世界").unwrap();
        assert_eq!(cache.get("k1").unwrap().as_deref(), Some("你好世界"));

        cache.put("k1", "更新译文").unwrap();
        assert_eq!(cache.get("k1").unwrap().as_deref(), Some("更新译文"));

        // Reopen from disk to confirm WAL persistence & exact `reply` table schema.
        let cache2 = TranslationCache::new(db_path.clone());
        assert_eq!(cache2.get("k1").unwrap().as_deref(), Some("更新译文"));

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
        let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
    }

    #[test]
    fn strip_thought_matches_python_regex() {
        assert_eq!(
            strip_thought("  <think>step 1\nstep 2</think>你好  "),
            "你好"
        );
        assert_eq!(
            strip_thought("<think>only first</think><think>second</think>ok"),
            "<think>second</think>ok"
        );
        assert_eq!(
            strip_thought("prefix <think>not at start</think>"),
            "prefix <think>not at start</think>"
        );
        // Empty <think></think> does not match `.+?`, matching Python `translator.py`.
        assert_eq!(strip_thought("<think></think>hi"), "<think></think>hi");
    }

    #[test]
    fn plain_prompt_formats_target_and_input() {
        let p = format_plain_prompt("zh-CN", "Hello");
        assert!(p.contains("Translate the following text into zh-CN."));
        assert!(p.contains("{{1}}"));
        assert!(p.ends_with("\n\nHello"));
    }

    #[test]
    fn endpoint_resolution_standard_and_azure() {
        let std_cfg = TranslatorConfig {
            base_url: "https://api.deepseek.com/v1/chat/completions/".to_string(),
            ..TranslatorConfig::default()
        };
        let std_t = OpenAiTranslator::new(std_cfg).unwrap();
        assert_eq!(
            std_t.endpoint_url(),
            "https://api.deepseek.com/v1/chat/completions"
        );

        let az_cfg = TranslatorConfig {
            provider: "azureopenai".to_string(),
            base_url: "https://my-resource.openai.azure.com/".to_string(),
            model: "gpt-4o".to_string(),
            azure_deployment: Some("prod-gpt4o".to_string()),
            azure_api_version: Some("2024-08-01-preview".to_string()),
            ..TranslatorConfig::default()
        };
        let az_t = OpenAiTranslator::new(az_cfg).unwrap();
        assert_eq!(
            az_t.endpoint_url(),
            "https://my-resource.openai.azure.com/openai/deployments/prod-gpt4o/chat/completions?api-version=2024-08-01-preview"
        );
    }

    #[test]
    fn parse_retry_after_prefers_ms_and_rejects_invalid() {
        assert_eq!(parse_retry_after_values(Some("250"), Some("5")), Some(0.25));
        assert_eq!(parse_retry_after_values(None, Some("3.5")), Some(3.5));
        assert_eq!(parse_retry_after_values(Some("999999"), None), Some(60.0));
        assert_eq!(parse_retry_after_values(Some("-1"), Some("abc")), None);
        assert_eq!(parse_retry_after_values(Some("NaN"), Some("inf")), None);
    }

    #[test]
    fn http_mock_normal_translation_caching_and_usage() {
        let db_path = unique_temp_db("http_normal");
        let reply_json = json!({
            "choices": [{"message": {"content": "<think>plan</think>你好，世界"}}],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "total_tokens": 150,
                "prompt_tokens_details": {"cached_tokens": 40}
            }
        })
        .to_string();

        let (base_url, captured, handle) = spawn_mock_server(vec![MockResponse {
            status: 200,
            headers: vec![],
            body: reply_json,
        }]);

        let cfg = TranslatorConfig {
            base_url: format!("{base_url}/v1"),
            api_key: "sk-test-123".to_string(),
            model: "test-model".to_string(),
            temperature: Some(0.2),
            enable_json_mode: true,
            extra_body: Some(json!({"top_p": 0.9})),
            custom_system_prompt: Some("Be concise.".to_string()),
            qps: 0,
            cache_path: Some(db_path.clone()),
            ..TranslatorConfig::default()
        };

        let translator = OpenAiTranslator::new(cfg).unwrap();
        let out1 = translator.llm_translate("Translate me", false, true).unwrap();
        assert_eq!(out1, "你好，世界");

        // Second call with ignore_cache=false must hit SQLite cache (server only handles 1 request).
        let out2 = translator.llm_translate("Translate me", false, true).unwrap();
        assert_eq!(out2, "你好，世界");

        handle.join().unwrap();

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert!(reqs[0].request_line.starts_with("POST /v1/chat/completions "));
        assert!(
            reqs[0]
                .headers
                .iter()
                .any(|(k, v)| k == "authorization" && v == "Bearer sk-test-123")
        );
        let req_body: Value = serde_json::from_str(&reqs[0].body).unwrap();
        assert_eq!(req_body["model"], "test-model");
        assert_eq!(req_body["response_format"]["type"], "json_object");
        assert_eq!(req_body["top_p"], 0.9);
        assert_eq!(req_body["messages"][0]["role"], "system");
        assert_eq!(req_body["messages"][1]["content"], "Translate me");

        let usage = translator.token_usage();
        assert_eq!(
            usage,
            TokenUsage {
                prompt: 120,
                completion: 30,
                cached: 40,
                total: 150,
            }
        );
        assert_eq!(
            usage.as_json(),
            json!({"total": 150, "prompt": 120, "completion": 30, "cache_hit_prompt": 40})
        );

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
        let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
    }

    #[test]
    fn http_mock_429_retry_invokes_response_hook_and_counts_deepseek_cache() {
        let db_path = unique_temp_db("http_429");
        let ok_body = json!({
            "choices": [{"message": {"content": "翻译成功"}}],
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 10,
                "total_tokens": 60,
                "prompt_cache_hit_tokens": 25
            }
        })
        .to_string();

        let (base_url, captured, handle) = spawn_mock_server(vec![
            MockResponse {
                status: 429,
                headers: vec![("retry-after-ms".to_string(), "10".to_string())],
                body: r#"{"error":{"message":"slow down"}}"#.to_string(),
            },
            MockResponse {
                status: 200,
                headers: vec![],
                body: ok_body,
            },
        ]);

        let cfg = TranslatorConfig {
            base_url,
            api_key: "sk-key".to_string(),
            qps: 0,
            ignore_cache: true,
            cache_path: Some(db_path.clone()),
            ..TranslatorConfig::default()
        };

        let translator = OpenAiTranslator::new(cfg).unwrap().with_retry_policy(
            5,
            Duration::from_millis(5),
            Duration::from_millis(20),
        );

        let seen = Arc::new(Mutex::new(Vec::<(u16, Option<f64>)>::new()));
        let seen_clone = Arc::clone(&seen);
        translator.set_response_hook(Arc::new(move |status, retry_after| {
            seen_clone.lock().unwrap().push((status, retry_after));
        }));

        let out = translator.translate("Hello", true).unwrap();
        assert_eq!(out, "翻译成功");
        handle.join().unwrap();

        assert_eq!(captured.lock().unwrap().len(), 2);
        let hook_events = seen.lock().unwrap();
        assert_eq!(hook_events.len(), 2);
        assert_eq!(hook_events[0].0, 429);
        assert!((hook_events[0].1.unwrap() - 0.01).abs() < 1e-6);
        assert_eq!(hook_events[1], (200, None));

        let usage = translator.token_usage();
        assert_eq!(usage.cached, 25);
        assert_eq!(usage.total, 60);

        let _ = std::fs::remove_file(&db_path);
    }

    #[test]
    fn http_mock_401_fails_immediately_without_retry() {
        let (base_url, captured, handle) = spawn_mock_server(vec![MockResponse {
            status: 401,
            headers: vec![],
            body: r#"{"error":"invalid api key"}"#.to_string(),
        }]);

        let cfg = TranslatorConfig {
            base_url,
            api_key: "bad-key".to_string(),
            qps: 0,
            ignore_cache: true,
            ..TranslatorConfig::default()
        };
        let translator = OpenAiTranslator::new(cfg).unwrap();
        let err = translator.llm_translate("hi", true, false).unwrap_err();
        handle.join().unwrap();

        assert_eq!(err.error_type, "AuthenticationError");
        assert_eq!(captured.lock().unwrap().len(), 1);
    }

    #[test]
    fn http_mock_azure_uses_api_key_header_and_deployment_path() {
        let ok_body = json!({
            "choices": [{"message": {"content": "Azure译文"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        })
        .to_string();

        let (base_url, captured, handle) = spawn_mock_server(vec![MockResponse {
            status: 200,
            headers: vec![],
            body: ok_body,
        }]);

        let cfg = TranslatorConfig {
            provider: "azureopenai".to_string(),
            base_url,
            api_key: "az-secret".to_string(),
            model: "gpt-4o".to_string(),
            azure_deployment: Some("dep1".to_string()),
            azure_api_version: Some("2024-06-01".to_string()),
            qps: 0,
            ignore_cache: true,
            ..TranslatorConfig::default()
        };
        let translator = OpenAiTranslator::new(cfg).unwrap();
        let out = translator.llm_translate("hi", true, false).unwrap();
        handle.join().unwrap();

        assert_eq!(out, "Azure译文");
        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert!(
            reqs[0]
                .request_line
                .starts_with("POST /openai/deployments/dep1/chat/completions?api-version=2024-06-01 ")
        );
        assert!(
            reqs[0]
                .headers
                .iter()
                .any(|(k, v)| k == "api-key" && v == "az-secret")
        );
        assert!(
            !reqs[0]
                .headers
                .iter()
                .any(|(k, _)| k == "authorization")
        );
    }

    #[test]
    fn http_mock_500_retries_and_429_exhaustion_returns_rate_limit_error() {
        let ok_body = json!({
            "choices": [{"message": {"content": "recovered"}}]
        })
        .to_string();

        let (base_url, captured, handle) = spawn_mock_server(vec![
            MockResponse {
                status: 500,
                headers: vec![],
                body: "internal error".to_string(),
            },
            MockResponse {
                status: 200,
                headers: vec![],
                body: ok_body,
            },
        ]);

        let cfg = TranslatorConfig {
            base_url,
            api_key: "k".to_string(),
            qps: 0,
            ignore_cache: true,
            ..TranslatorConfig::default()
        };
        let t = OpenAiTranslator::new(cfg).unwrap().with_retry_policy(
            3,
            Duration::from_millis(2),
            Duration::from_millis(5),
        );
        assert_eq!(t.llm_translate("hi", true, false).unwrap(), "recovered");
        handle.join().unwrap();
        assert_eq!(captured.lock().unwrap().len(), 2);

        // Exhaust 429 retries -> RateLimitError
        let (base_url2, captured2, handle2) = spawn_mock_server(vec![
            MockResponse {
                status: 429,
                headers: vec![],
                body: "limit".to_string(),
            },
            MockResponse {
                status: 429,
                headers: vec![],
                body: "limit".to_string(),
            },
        ]);
        let cfg2 = TranslatorConfig {
            base_url: base_url2,
            api_key: "k".to_string(),
            qps: 0,
            ignore_cache: true,
            ..TranslatorConfig::default()
        };
        let t2 = OpenAiTranslator::new(cfg2).unwrap().with_retry_policy(
            2,
            Duration::from_millis(2),
            Duration::from_millis(5),
        );
        let err = t2.llm_translate("hi", true, false).unwrap_err();
        handle2.join().unwrap();
        assert_eq!(err.error_type, "RateLimitError");
        assert_eq!(captured2.lock().unwrap().len(), 2);
    }

    #[test]
    fn rate_limiter_respects_cancellation() {
        let limiter = RateLimiter::new(1);
        let cancel = AtomicBool::new(false);
        limiter.acquire(&cancel).unwrap();

        cancel.store(true, Ordering::Relaxed);
        let err = limiter.acquire(&cancel).unwrap_err();
        assert_eq!(err.error_type, "Cancelled");
    }

    #[test]
    fn llm_translate_messages_sends_stable_system_and_composes_custom_system_prompt() {
        let (base_url, captured, handle) = spawn_mock_server(vec![
            MockResponse {
                status: 200,
                headers: vec![],
                body: json!({
                    "choices": [{"message": {"content": "[{\"id\":0,\"output\":\"你好\"}]"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110, "prompt_cache_hit_tokens": 80}
                })
                .to_string(),
            },
            MockResponse {
                status: 200,
                headers: vec![],
                body: json!({
                    "choices": [{"message": {"content": "[{\"id\":0,\"output\":\"世界\"}]"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110, "prompt_cache_hit_tokens": 90}
                })
                .to_string(),
            },
        ]);

        let db_path = unique_temp_db("sys-user-cache");
        let cfg = TranslatorConfig {
            base_url,
            api_key: "sk-test".to_string(),
            custom_system_prompt: Some("Use formal academic Chinese.".to_string()),
            cache_path: Some(db_path.clone()),
            ..TranslatorConfig::default()
        };
        let t = OpenAiTranslator::new(cfg).unwrap();

        let r1 = t
            .llm_translate_messages(Some("RULES + BRIEF"), "Batch 1 input", false, true)
            .unwrap();
        let r2 = t
            .llm_translate_messages(Some("RULES + BRIEF"), "Batch 2 input", false, true)
            .unwrap();
        assert!(r1.contains("你好"));
        assert!(r2.contains("世界"));
        // Cached hit on identical (system, user) does not send a 3rd HTTP request.
        let r1_cached = t
            .llm_translate_messages(Some("RULES + BRIEF"), "Batch 1 input", false, true)
            .unwrap();
        assert_eq!(r1_cached, r1);
        handle.join().unwrap();

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        let b1: Value = serde_json::from_str(&reqs[0].body).unwrap();
        let b2: Value = serde_json::from_str(&reqs[1].body).unwrap();
        let m1 = b1["messages"].as_array().unwrap();
        let m2 = b2["messages"].as_array().unwrap();
        assert_eq!(m1.len(), 2);
        assert_eq!(m1[0]["role"], "system");
        assert_eq!(m1[0]["content"], "Use formal academic Chinese.\n\nRULES + BRIEF");
        assert_eq!(m1[0]["content"], m2[0]["content"]);
        assert_eq!(m1[1]["role"], "user");
        assert_eq!(m1[1]["content"], "Batch 1 input");
        assert_eq!(m2[1]["content"], "Batch 2 input");

        if let Some(parent) = db_path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn translation_cache_migrates_legacy_schema_and_prunes_lru() {
        let db_path = unique_temp_db("cache-lru");
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE reply (key TEXT PRIMARY KEY, text TEXT NOT NULL);\n\
                 INSERT INTO reply (key, text) VALUES ('k_old', 'old_val');",
            )
            .unwrap();
        }

        let cache = TranslationCache::with_limits(db_path.clone(), 3, 1024 * 1024);
        assert_eq!(cache.get("k_old").unwrap().as_deref(), Some("old_val"));
        cache.put("k1", "v1").unwrap();
        cache.put("k2", "v2").unwrap();
        cache.put("k3", "v3").unwrap();
        cache.put("k4", "v4").unwrap();

        let removed = cache.prune_to(2, 1024 * 1024).unwrap();
        assert_eq!(removed, 3);
        let stats = cache.stats();
        assert!(stats.exists);
        assert_eq!(stats.entries, 2);
        assert!(stats.payload_bytes > 0);
        assert!(cache.get("k4").unwrap().is_some());
        assert!(cache.get("k3").unwrap().is_some());
        assert!(cache.get("k1").unwrap().is_none());

        cache.put("big", &"x".repeat(500)).unwrap();
        let removed_bytes = cache.prune_to(100, 100).unwrap();
        assert!(removed_bytes >= 1);
        assert!(cache.stats().payload_bytes <= 100);

        if let Some(parent) = db_path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn rate_limiter_wakes_immediately_when_qps_increases() {
        // Start slow (2 QPS = 500ms interval) with 4 concurrent waiters, then ramp to 50 QPS
        // after 40ms. A dynamic Condvar-gated limiter completes all 4 in < 350ms instead of
        // sleeping 1500ms+ on stale pre-booked timestamps.
        let limiter = Arc::new(RateLimiter::new(2));
        let cancel = Arc::new(AtomicBool::new(false));
        let started = Instant::now();

        let mut handles = Vec::new();
        for _ in 0..4 {
            let l = Arc::clone(&limiter);
            let c = Arc::clone(&cancel);
            handles.push(std::thread::spawn(move || {
                l.acquire(&c).unwrap();
            }));
        }
        std::thread::sleep(Duration::from_millis(40));
        limiter.set_max_qps(50);

        for h in handles {
            h.join().unwrap();
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_millis(400),
            "expected dynamic QPS ramp to wake waiters promptly, took {elapsed:?}"
        );
    }

    #[test]
    fn atomic_token_usage_parses_all_provider_cache_fields() {
        let usage = AtomicTokenUsage::default();
        usage.record_json(&json!({
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_cache_hit_tokens": 80
        }));
        usage.record_json(&json!({
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": { "cached_tokens": 60 }
        }));
        usage.record_json(&json!({
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "cache_read_input_tokens": 70
        }));
        usage.record_json(&json!({
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "input_tokens_details": { "cached_tokens": 90 }
        }));

        let snap = usage.snapshot();
        assert_eq!(snap.prompt, 400);
        assert_eq!(snap.completion, 80);
        assert_eq!(snap.cached, 300);
        assert_eq!(snap.cache_hit_ratio(), 0.75);
        assert_eq!(snap.as_json()["cache_hit_prompt"], json!(300));
    }

    #[test]
    fn llm_translate_fast_suppresses_thinking_and_downgrades_reasoning_effort() {
        // 1. DeepSeek thinking switch + effort: fast_mode disables thinking and omits effort.
        let ds = OpenAiTranslator::new(TranslatorConfig {
            provider: "deepseek".to_string(),
            model: "deepseek-v4-chat".to_string(),
            base_url: "https://api.deepseek.com/v1".to_string(),
            api_key: "sk-test".to_string(),
            reasoning_effort: Some("high".to_string()),
            extra_body: Some(json!({ "thinking": { "type": "enabled" } })),
            ..TranslatorConfig::default()
        })
        .unwrap();
        let normal_ds = ds.build_request_body(None, "brief", true, false);
        assert_eq!(normal_ds["thinking"], json!({ "type": "enabled" }));
        assert_eq!(normal_ds["reasoning_effort"], json!("high"));
        let fast_ds = ds.build_request_body(None, "brief", true, true);
        assert_eq!(fast_ds["thinking"], json!({ "type": "disabled" }));
        assert!(fast_ds.get("reasoning_effort").is_none());

        // 2. OpenAI reasoning_effort without thinking switch: fast_mode downgrades to "low".
        let oai = OpenAiTranslator::new(TranslatorConfig {
            provider: "openai".to_string(),
            model: "o3-mini".to_string(),
            base_url: "https://api.openai.com/v1".to_string(),
            api_key: "sk-test".to_string(),
            reasoning_effort: Some("high".to_string()),
            ..TranslatorConfig::default()
        })
        .unwrap();
        assert_eq!(
            oai.build_request_body(None, "brief", true, false)["reasoning_effort"],
            json!("high")
        );
        assert_eq!(
            oai.build_request_body(None, "brief", true, true)["reasoning_effort"],
            json!("low")
        );

        // 3. Plain OpenAI-compatible proxy without either field: fast_mode injects no unknown keys.
        let plain = OpenAiTranslator::new(TranslatorConfig {
            provider: "openaicompatible".to_string(),
            model: "mock".to_string(),
            base_url: "http://127.0.0.1:8731/v1".to_string(),
            api_key: "sk-test".to_string(),
            ..TranslatorConfig::default()
        })
        .unwrap();
        let fast_plain = plain.build_request_body(None, "brief", true, true);
        assert!(fast_plain.get("reasoning_effort").is_none());
        assert!(fast_plain.get("thinking").is_none());
    }
}
