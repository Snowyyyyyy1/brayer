//! [INPUT]: depends on `super::*` and `crate::engine::translator`
//! [OUTPUT]: provides `Session`, `Sessions`, adaptive QPS/concurrency pacing, lazy warmup, and daemon worker pool
//! [POS]: adaptive concurrency and connection pool layer inside `engine/own_engine/`
//! [PROTOCOL]: Update this header on change, then check ../../../README.md

use super::*;

// ============================================================================
// Concurrency Gate & Adaptive Pacing (`Session`)
// ============================================================================

pub(super) struct GateState {
    pub(super) limit: usize,
    pub(super) out: usize,
    pub(super) resume: Option<Instant>,
}

pub(super) struct Gate {
    pub(super) state: Mutex<GateState>,
    pub(super) changed: Condvar,
}

pub(super) struct GateGuard<'a> {
    pub(super) gate: &'a Gate,
}

impl Drop for GateGuard<'_> {
    fn drop(&mut self) {
        let mut st = self
            .gate
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.out = st.out.saturating_sub(1);
        self.gate.changed.notify_one();
    }
}

impl Gate {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            state: Mutex::new(GateState {
                limit: limit.max(1),
                out: 0,
                resume: None,
            }),
            changed: Condvar::new(),
        }
    }

    pub(super) fn acquire(&self, cancel: &AtomicBool) -> Option<GateGuard<'_>> {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let now = Instant::now();
            let pause_left = st
                .resume
                .and_then(|until| until.checked_duration_since(now));
            if let Some(left) = pause_left {
                let wait = left.min(CANCEL_POLL);
                let (guard, _) = self
                    .changed
                    .wait_timeout(st, wait)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                st = guard;
                continue;
            }
            if st.out >= st.limit {
                let (guard, _) = self
                    .changed
                    .wait_timeout(st, CANCEL_POLL)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                st = guard;
                continue;
            }
            st.out += 1;
            return Some(GateGuard { gate: self });
        }
    }

    pub(super) fn halve(&self) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.limit = (st.limit / 2).max(1);
    }

    pub(super) fn resize(&self, limit: usize) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.limit = limit.max(1);
        self.changed.notify_all();
    }

    pub(super) fn pause(&self, seconds: f64) {
        if !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        let until = Instant::now() + Duration::from_secs_f64(seconds.min(MAX_PAUSE));
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.resume = Some(match st.resume {
            Some(prev) if prev > until => prev,
            _ => until,
        });
    }

    pub(super) fn limit(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .limit
    }
}

/// Disk TTL for persisted learned QPS pacing entries (7 days).
const LEARNED_TTL_SECS: u64 = 7 * 24 * 60 * 60;
const MAX_LEARNED_ENTRIES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LearnedPace {
    pub(super) qps: u32,
    pub(super) ceiling: Option<u32>,
    pub(super) updated_at: u64,
}

fn unix_now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn pace_storage_key(raw_key: &str) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(raw_key.as_bytes());
    let mut hex = String::with_capacity(32);
    for b in &digest[..16] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn default_pace_path() -> PathBuf {
    if let Ok(custom) = std::env::var("PDF2ZH_QPS_PACE_PATH")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom);
    }
    crate::engine::errors::home_dir()
        .join(".cache")
        .join("pdf2zh")
        .join("qps-pace.json")
}

pub(super) fn load_learned_from_path(path: &Path, now_secs: u64) -> HashMap<String, LearnedPace> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return HashMap::new();
    };
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&raw) else {
        return HashMap::new();
    };
    let mut out = HashMap::with_capacity(map.len());
    for (k, v) in map {
        let Some(obj) = v.as_object() else {
            continue;
        };
        let Some(qps) = obj.get("qps").and_then(Value::as_u64) else {
            continue;
        };
        let qps = (qps as u32).clamp(1, MAX_AUTO_QPS);
        let ceiling = obj
            .get("ceiling")
            .and_then(Value::as_u64)
            .map(|c| (c as u32).clamp(1, MAX_AUTO_QPS));
        let updated_at = obj.get("updated_at").and_then(Value::as_u64).unwrap_or(0);
        if now_secs.saturating_sub(updated_at) > LEARNED_TTL_SECS {
            continue;
        }
        out.insert(
            k,
            LearnedPace {
                qps,
                ceiling,
                updated_at,
            },
        );
    }
    out
}

pub(super) fn save_learned_to_path(path: &Path, entries: &HashMap<String, LearnedPace>) {
    let mut sorted: Vec<(&String, &LearnedPace)> = entries.iter().collect();
    sorted.sort_by(|a, b| b.1.updated_at.cmp(&a.1.updated_at));
    sorted.truncate(MAX_LEARNED_ENTRIES);

    let mut obj = Map::with_capacity(sorted.len());
    for (k, p) in sorted {
        obj.insert(
            k.clone(),
            json!({
                "qps": p.qps,
                "ceiling": p.ceiling,
                "updated_at": p.updated_at,
            }),
        );
    }
    let Ok(payload) = serde_json::to_string(&Value::Object(obj)) else {
        return;
    };
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    let staging = path.with_extension("json.partial");
    if std::fs::write(&staging, payload).is_ok() {
        let _ = std::fs::rename(&staging, path);
    } else {
        let _ = std::fs::remove_file(&staging);
    }
}

/// Process-wide learned automatic QPS map keyed by SHA-256 hashed canonical engine configuration
/// (loaded once from `~/.cache/pdf2zh/qps-pace.json` and persisted atomically on pace changes).
pub(super) static LEARNED: OnceLock<Mutex<HashMap<String, LearnedPace>>> = OnceLock::new();

pub(super) fn learned_map() -> &'static Mutex<HashMap<String, LearnedPace>> {
    LEARNED.get_or_init(|| {
        let path = default_pace_path();
        Mutex::new(load_learned_from_path(&path, unix_now_secs()))
    })
}

pub(super) struct PaceInner {
    pub(super) qps: u32,
    pub(super) replies: usize,
    pub(super) total_replies: usize,
    pub(super) took: VecDeque<f64>,
    pub(super) ceiling: Option<u32>,
    pub(super) halved: Option<Instant>,
}

pub(super) struct PaceState {
    pub(super) translator: Arc<dyn TranslatorBackend>,
    pub(super) auto: bool,
    pub(super) widens: bool,
    pub(super) persist_learned: bool,
    pub(super) key: String,
    pub(super) gate: Gate,
    pub(super) inner: Mutex<PaceInner>,
}

impl PaceState {
    pub(super) fn apply_pace(&self, st: &PaceInner) {
        self.translator.set_max_qps(st.qps);
        if self.auto {
            if self.widens {
                let limit = (IN_FLIGHT_PER_QPS * (st.qps as usize))
                    .min(MAX_AUTO_IN_FLIGHT)
                    .max(1);
                self.gate.resize(limit);
            }
            if self.persist_learned
                && let Ok(mut learned) = learned_map().lock()
            {
                let hashed = pace_storage_key(&self.key);
                let prev = learned.get(&hashed).copied();
                let next = LearnedPace {
                    qps: st.qps,
                    ceiling: st.ceiling,
                    updated_at: unix_now_secs(),
                };
                learned.insert(hashed, next);
                if prev.is_none_or(|p| p.qps != next.qps || p.ceiling != next.ceiling) {
                    save_learned_to_path(&default_pace_path(), &learned);
                }
            }
        }
    }

    pub(super) fn replied(&self, seconds: f64) {
        let mut st = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        st.total_replies = st.total_replies.saturating_add(1);
        if seconds.is_finite() && seconds >= 0.0 {
            if st.took.len() >= REPLY_HISTORY {
                st.took.pop_front();
            }
            st.took.push_back(seconds);
        }
        if !self.auto || st.qps >= MAX_AUTO_QPS {
            return;
        }
        st.replies += 1;
        if let Some(ceiling) = st.ceiling {
            let calm = if st.qps + 1 >= ceiling {
                CALM_AT_CEILING
            } else {
                CALM_REPLIES
            };
            let since_halved = st
                .halved
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or(f64::INFINITY);
            if st.replies < calm * (st.qps as usize) || since_halved < HALVE_EVERY {
                return;
            }
            st.qps += 1;
        } else {
            let needed = (st.qps as usize).min(8);
            if st.replies < needed {
                return;
            }
            st.qps = (st.qps * 2).min(MAX_AUTO_QPS);
        }
        st.replies = 0;
        self.apply_pace(&st);
    }

    pub(super) fn refused(&self, wait: Option<f64>) {
        if let Some(w) = wait
            && w.is_finite()
            && w > 0.0
        {
            self.gate.pause(w.min(MAX_PAUSE));
        }
        self.slow("the service refused a request");
    }

    pub(super) fn slow(&self, why: &str) {
        let mut st = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let now = Instant::now();
        if let Some(prev) = st.halved
            && now.duration_since(prev).as_secs_f64() < HALVE_EVERY
        {
            return;
        }
        st.halved = Some(now);
        st.replies = 0;
        if !self.widens {
            self.gate.halve();
        }
        if self.auto {
            let refused = st.qps;
            let again = st.ceiling.is_some_and(|c| refused >= c);
            st.qps = if again {
                refused.saturating_sub(1).max(1)
            } else {
                (refused / 2).max(1)
            };
            st.ceiling = Some(refused);
            self.apply_pace(&st);
        }
        eprintln!(
            "WARNING {why}; {} requests a second, {} at once from now on",
            st.qps,
            self.gate.limit()
        );
    }

    pub(super) fn patience(&self) -> Option<f64> {
        let st = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if st.halved.is_some() || st.took.len() < HEDGE_SAMPLES {
            return None;
        }
        let samples: Vec<f64> = st.took.iter().copied().collect();
        drop(st);
        let typical = median_f64(&samples);
        Some(HEDGE_AFTER_SECONDS.max(HEDGE_FACTOR * typical))
    }
}

struct HelloState {
    started: bool,
    result: Option<Result<(), EngineError>>,
}

pub(super) struct HelloProbe {
    translator: Arc<dyn TranslatorBackend>,
    state: Mutex<HelloState>,
    done: Condvar,
}

impl HelloProbe {
    /// Creates an on-demand "Hello" health probe that only hits the endpoint when `wait_sound`
    /// is invoked (after a real translation request fails or when explicitly checked), avoiding
    /// an extra billed request and initial QPS slot delay on healthy runs.
    pub(super) fn new(translator: Arc<dyn TranslatorBackend>) -> Arc<Self> {
        Arc::new(Self {
            translator,
            state: Mutex::new(HelloState {
                started: false,
                result: None,
            }),
            done: Condvar::new(),
        })
    }

    fn ensure_started(self: &Arc<Self>) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.started {
            return;
        }
        guard.started = true;
        drop(guard);

        let probe_bg = Arc::clone(self);
        let _ = std::thread::Builder::new()
            .name("hello".to_string())
            .spawn(move || {
                let res = probe_bg.translator.translate("Hello", true).map(|_| ());
                if let Err(ref err) = res {
                    eprintln!(
                        "WARNING the translator's Hello failed ({}: {}); going on while requests work",
                        err.error_type, err.message
                    );
                }
                let mut guard = probe_bg
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                guard.result = Some(res);
                probe_bg.done.notify_all();
            });
    }

    pub(super) fn wait_sound(self: &Arc<Self>, cancel: &AtomicBool) -> Result<(), BridgeError> {
        self.ensure_started();
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if let Some(ref res) = guard.result {
                return match res {
                    Ok(()) => Ok(()),
                    Err(err) => Err(setup_failed(err.clone())),
                };
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(BridgeError::Cancelled);
            }
            let (next, _) = self
                .done
                .wait_timeout(guard, WAIT_POLL)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = next;
        }
    }
}

#[derive(Default)]
pub(super) struct UsageState {
    pub(super) reported: TokenUsage,
    pub(super) term_usage: Option<TokenUsage>,
}

/// A job's shared translator, adaptive rate/concurrency controller, glossaries, and brief.
pub struct Session {
    pub translator: Arc<dyn TranslatorBackend>,
    /// Live job-level cancel flag shared with `Sessions`; restored onto `translator` after each pass.
    pub job_stop: Arc<AtomicBool>,
    pub note: String,
    pub auto: bool,
    pub widens: bool,
    pub most_out: usize,
    pub batches: bool,
    pub glossaries: Vec<Glossary>,
    pub found: Option<Glossary>,
    pub brief: Option<Brief>,
    pub brief_section: String,
    pub(super) pace: Arc<PaceState>,
    pub(super) hello: Arc<HelloProbe>,
    pub(super) usage_state: Mutex<UsageState>,
}

impl Session {
    /// Creates a new translation session using `open_translator`, wires 429 pacing feedback,
    /// restores any process-wide learned automatic QPS, and launches the background "Hello" probe.
    pub fn new(
        settings: &Settings,
        ignore_cache: bool,
        note: impl Into<String>,
    ) -> Result<Self, BridgeError> {
        let (translator, workers) = open_translator(settings, ignore_cache)?;
        Ok(Self::from_parts(translator, settings, workers, note.into(), true))
    }

    /// Creates a session backed by an explicit `TranslatorBackend` (for unit tests and mocks).
    pub fn with_translator(
        translator: Arc<dyn TranslatorBackend>,
        settings: &Settings,
        workers: usize,
        note: impl Into<String>,
    ) -> Self {
        Self::from_parts(translator, settings, workers, note.into(), false)
    }

    pub(super) fn from_parts(
        translator: Arc<dyn TranslatorBackend>,
        settings: &Settings,
        workers: usize,
        note: String,
        use_learned: bool,
    ) -> Self {
        let qps_raw = settings.translation.qps;
        let auto = qps_raw == i64::from(AUTO_QPS);
        let qps = if qps_raw > 0 {
            qps_raw as u32
        } else {
            AUTO_QPS
        };
        let widens = auto && settings.translation.pool_max_workers.is_none();
        let most_out = if widens {
            MAX_AUTO_IN_FLIGHT
        } else {
            workers.max(1)
        };
        let batches = !single_mode() && translator.supports_prompt();
        let key = format!(
            "{}:{}",
            settings.configured_engine,
            dumps_sorted_ascii(&settings.engine.to_json_without_api_key())
        );

        let mut init_qps = qps;
        let mut init_ceiling = None;
        if use_learned
            && auto
            && let Ok(learned) = learned_map().lock()
            && let Some(&saved) = learned.get(&pace_storage_key(&key))
        {
            init_qps = saved.qps;
            init_ceiling = saved.ceiling;
        }

        let pace = Arc::new(PaceState {
            translator: Arc::clone(&translator),
            auto,
            widens,
            persist_learned: use_learned,
            key,
            gate: Gate::new(workers.max(1)),
            inner: Mutex::new(PaceInner {
                qps: init_qps,
                replies: 0,
                total_replies: 0,
                took: VecDeque::with_capacity(REPLY_HISTORY),
                ceiling: init_ceiling,
                halved: None,
            }),
        });

        if use_learned && auto && (init_qps != qps || init_ceiling.is_some()) {
            let st = pace
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            pace.apply_pace(&st);
        }

        let pace_weak = Arc::downgrade(&pace);
        translator.set_response_hook(Arc::new(move |status, retry_after| {
            if status == 429
                && let Some(p) = pace_weak.upgrade()
            {
                p.refused(retry_after);
            }
        }));

        let hello = HelloProbe::new(Arc::clone(&translator));

        Self {
            translator,
            job_stop: Arc::new(AtomicBool::new(false)),
            note,
            auto,
            widens,
            most_out,
            batches,
            glossaries: Vec::new(),
            found: None,
            brief: None,
            brief_section: String::new(),
            pace,
            hello,
            usage_state: Mutex::new(UsageState::default()),
        }
    }

    /// Records a completed reply duration (in seconds) and steps automatic QPS upward if calm.
    pub fn replied(&self, seconds: f64) {
        self.pace.replied(seconds);
    }

    /// Handles an HTTP 429 response with optional `Retry-After` pause in seconds.
    pub fn refused(&self, wait: Option<f64>) {
        self.pace.refused(wait);
    }

    /// Returns hedging patience in seconds, or `None` if refusing or too few samples.
    pub fn patience(&self) -> Option<f64> {
        self.pace.patience()
    }

    /// Verifies that the background "Hello" probe succeeded; returns `BridgeError` if it failed
    /// or if `cancel` fires while waiting.
    pub fn sound(&self, cancel: &AtomicBool) -> Result<(), BridgeError> {
        self.hello.wait_sound(cancel)
    }

    /// Current effective QPS target.
    pub fn qps(&self) -> u32 {
        self.pace
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .qps
    }

    /// Current in-flight concurrency gate limit.
    pub fn gate_limit(&self) -> usize {
        self.pace.gate.limit()
    }

    /// Cumulative LLM token usage and latency/KV-cache telemetry for the whole session.
    pub fn llm_telemetry(&self) -> (TokenUsage, Value) {
        let usage = self.translator.token_usage();
        let (requests, qps, mut samples) = {
            let st = self
                .pace
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            (
                st.total_replies,
                st.qps,
                st.took.iter().copied().collect::<Vec<f64>>(),
            )
        };
        samples.sort_by(f64::total_cmp);
        let pct_ms = |p: f64| -> f64 {
            if samples.is_empty() {
                return 0.0;
            }
            let idx = (((samples.len() - 1) as f64) * p).round() as usize;
            let ms = samples[idx.min(samples.len() - 1)] * 1000.0;
            (ms * 10.0).round() / 10.0
        };
        let stats = json!({
            "requests": requests,
            "qps": qps,
            "p50_ms": pct_ms(0.50),
            "p95_ms": pct_ms(0.95),
            "prompt_tokens": usage.prompt,
            "completion_tokens": usage.completion,
            "cache_hit_prompt_tokens": usage.cached,
            "cache_hit_ratio": usage.cache_hit_ratio(),
        });
        (usage, stats)
    }

    /// Token delta spent since the previous `usage()` call, split into `"main"` and optional `"term"`.
    pub fn usage(&self) -> Value {
        let now = self.translator.token_usage();
        let mut st = self
            .usage_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let spent = diff_usage(now, st.reported);
        st.reported = now;
        match st.term_usage.take() {
            None => json!({ "main": spent.as_json() }),
            Some(term) => {
                let main = diff_usage(spent, term);
                json!({ "main": main.as_json(), "term": term.as_json() })
            }
        }
    }

    pub(super) fn record_term_usage(&self, spent: TokenUsage) {
        if spent.total == 0 && spent.prompt == 0 && spent.completion == 0 && spent.cached == 0 {
            return;
        }
        let mut st = self
            .usage_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let prev = st.term_usage.unwrap_or_default();
        st.term_usage = Some(TokenUsage {
            prompt: prev.prompt.saturating_add(spent.prompt),
            completion: prev.completion.saturating_add(spent.completion),
            cached: prev.cached.saturating_add(spent.cached),
            total: prev.total.saturating_add(spent.total),
        });
    }
}

pub(super) fn diff_usage(after: TokenUsage, before: TokenUsage) -> TokenUsage {
    TokenUsage {
        prompt: after.prompt.saturating_sub(before.prompt),
        completion: after.completion.saturating_sub(before.completion),
        cached: after.cached.saturating_sub(before.cached),
        total: after.total.saturating_sub(before.total),
    }
}

// ============================================================================
// Lazy Background Warmup (`Sessions`)
// ============================================================================

pub(super) struct SessionsInner {
    pub(super) started: Mutex<bool>,
    pub(super) outcome: Mutex<Option<Result<Arc<Session>, BridgeError>>>,
    pub(super) ready_cv: Condvar,
    pub(super) stop: Arc<AtomicBool>,
}

/// Lazily builds a job's `Session` (translator + glossaries + document brief) on a background
/// thread starting at `warm()`, while the first chunk reads its pages.
pub struct Sessions {
    pub(super) settings: Settings,
    pub(super) ignore_cache: bool,
    pub(super) note: String,
    pub(super) custom_translator: Option<(Arc<dyn TranslatorBackend>, usize)>,
    pub texts: Vec<Vec<String>>,
    pub brief: Option<Brief>,
    pub brief_text: String,
    pub(super) inner: Arc<SessionsInner>,
}

impl Sessions {
    pub fn new(settings: Settings, ignore_cache: bool, note: impl Into<String>) -> Self {
        Self {
            settings,
            ignore_cache,
            note: note.into(),
            custom_translator: None,
            texts: Vec::new(),
            brief: None,
            brief_text: String::new(),
            inner: Arc::new(SessionsInner {
                started: Mutex::new(false),
                outcome: Mutex::new(None),
                ready_cv: Condvar::new(),
                stop: Arc::new(AtomicBool::new(false)),
            }),
        }
    }

    /// Constructs a `Sessions` backed by an explicit `TranslatorBackend` (for tests and mocks).
    pub fn with_translator(
        settings: Settings,
        translator: Arc<dyn TranslatorBackend>,
        workers: usize,
        ignore_cache: bool,
        note: impl Into<String>,
    ) -> Self {
        Self {
            settings,
            ignore_cache,
            note: note.into(),
            custom_translator: Some((translator, workers.max(1))),
            texts: Vec::new(),
            brief: None,
            brief_text: String::new(),
            inner: Arc::new(SessionsInner {
                started: Mutex::new(false),
                outcome: Mutex::new(None),
                ready_cv: Condvar::new(),
                stop: Arc::new(AtomicBool::new(false)),
            }),
        }
    }

    /// Starts building the `Session` on a background thread (idempotent).
    pub fn warm(&self) {
        {
            let mut started = self
                .inner
                .started
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if *started {
                return;
            }
            *started = true;
        }

        let settings = self.settings.clone();
        let ignore_cache = self.ignore_cache;
        let note = self.note.clone();
        let custom = self.custom_translator.clone();
        let texts = self.texts.clone();
        let preset_brief = self.brief.clone();
        let brief_text = self.brief_text.clone();
        let inner = Arc::clone(&self.inner);

        let _ = std::thread::Builder::new()
            .name("translator".to_string())
            .spawn(move || {
                let res = (|| -> Result<Arc<Session>, BridgeError> {
                    let mut session = match custom {
                        Some((tr, workers)) => {
                            Session::with_translator(tr, &settings, workers, note)
                        }
                        None => Session::new(&settings, ignore_cache, note)?,
                    };
                    session.job_stop = Arc::clone(&inner.stop);
                    session.translator.set_cancel(Arc::clone(&inner.stop));
                    glossaries(&mut session, &settings, &texts, ignore_cache, &inner.stop)?;
                    if session.batches && (preset_brief.is_some() || !brief_text.is_empty()) {
                        let brief = match preset_brief {
                            Some(b) => Some(b),
                            None => ask_brief(&session, &brief_text, ignore_cache, &inner.stop)?,
                        };
                        if let Some(ref b) = brief {
                            let user: Vec<Glossary> = session
                                .glossaries
                                .iter()
                                .filter(|g| {
                                    session
                                        .found
                                        .as_ref()
                                        .is_none_or(|f| g.name != f.name)
                                })
                                .cloned()
                                .collect();
                            session.brief_section = b.section(&user);
                        }
                        session.brief = brief;
                    }
                    Ok(Arc::new(session))
                })();

                let mut guard = inner
                    .outcome
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *guard = Some(res);
                inner.ready_cv.notify_all();
            });
    }

    /// Returns `true` once background initialization has finished (success or error).
    pub fn is_ready(&self) -> bool {
        self.inner
            .outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some()
    }

    /// Signals background warmup (term extraction / brief request) to abort.
    pub fn stop(&self) {
        self.inner.stop.store(true, Ordering::Relaxed);
    }

    /// Returns the built `Session` if ready and successful, without blocking.
    pub fn session(&self) -> Option<Arc<Session>> {
        self.inner
            .outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .and_then(|res| res.as_ref().ok().cloned())
    }

    /// Waits for the `Session` (starting warmup if needed), respecting `cancel`.
    pub fn get(&self, cancel: &AtomicBool) -> Result<Arc<Session>, BridgeError> {
        self.warm();
        let mut guard = self
            .inner
            .outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if let Some(ref outcome) = *guard {
                return outcome.clone();
            }
            if cancel.load(Ordering::Relaxed) {
                self.stop();
                return Err(BridgeError::Cancelled);
            }
            let (next, _) = self
                .inner
                .ready_cv
                .wait_timeout(guard, WAIT_POLL)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = next;
        }
    }
}

// ============================================================================
// Daemon-Style Worker Pool (Non-Blocking Shutdown)
// ============================================================================

pub(super) type JobFn = Box<dyn FnOnce() + Send + 'static>;

pub(super) struct WorkQueue {
    pub(super) items: VecDeque<JobFn>,
    pub(super) closed: bool,
    pub(super) idle: usize,
    pub(super) started: usize,
    pub(super) most: usize,
}

/// Worker pool whose `shutdown()` cancels queued work without joining in-flight threads,
/// so orphaned hedged requests never block cancellation or process exit.
pub(super) struct Workers {
    pub(super) shared: Arc<(Mutex<WorkQueue>, Condvar)>,
}

impl Workers {
    pub(super) fn new(most: usize) -> Self {
        Self {
            shared: Arc::new((
                Mutex::new(WorkQueue {
                    items: VecDeque::new(),
                    closed: false,
                    idle: 0,
                    started: 0,
                    most: most.max(1),
                }),
                Condvar::new(),
            )),
        }
    }

    pub(super) fn submit(&self, job: JobFn) {
        let (lock, cv) = &*self.shared;
        let mut q = lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if q.closed {
            return;
        }
        q.items.push_back(job);
        if q.idle > 0 {
            // Reserve the idle worker immediately so back-to-back submits spawn additional
            // workers up to `q.most` instead of queuing behind one slow worker.
            q.idle -= 1;
            cv.notify_one();
            return;
        }
        if q.started < q.most {
            q.started += 1;
            let shared = Arc::clone(&self.shared);
            let _ = std::thread::Builder::new()
                .name("translate".to_string())
                .spawn(move || worker_loop(shared));
        } else {
            cv.notify_one();
        }
    }

    pub(super) fn shutdown(&self) {
        let (lock, cv) = &*self.shared;
        let mut q = lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        q.closed = true;
        q.items.clear();
        cv.notify_all();
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub(super) fn worker_loop(shared: Arc<(Mutex<WorkQueue>, Condvar)>) {
    let (lock, cv) = &*shared;
    loop {
        let job = {
            let mut q = lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut counted_idle = false;
            loop {
                if let Some(j) = q.items.pop_front() {
                    if counted_idle {
                        // A spurious wake or shutdown race could leave `q.idle` un-decremented
                        // only if `submit` didn't reserve us; clamp cleanly via `saturating_sub`
                        // only when `submit` couldn't have decremented for this wait.
                    }
                    break j;
                }
                if q.closed {
                    if counted_idle {
                        q.idle = q.idle.saturating_sub(1);
                    }
                    return;
                }
                if !counted_idle {
                    q.idle += 1;
                    counted_idle = true;
                }
                q = cv
                    .wait(q)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        };
        job();
    }
}

