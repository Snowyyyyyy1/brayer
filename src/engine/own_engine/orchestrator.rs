//! [INPUT]: depends on `super::*`, `scheduler`, `prompt`, and `brief`
//! [OUTPUT]: provides request dispatcher, batching/hedging, `ChunkRunResult`, and streaming chunk orchestrator `run_groups`
//! [POS]: streaming chunk execution pipeline inside `engine/own_engine/`
//! [PROTOCOL]: Update this header on change, then check ../../../README.md

use super::*;

// ============================================================================
// Request Dispatcher, Batching & Hedging
// ============================================================================

pub(super) struct PendingAsk {
    pub(super) indices: Vec<usize>,
    pub(super) batched: bool,
    pub(super) is_second: bool,
}

pub(super) struct ReqDone {
    pub(super) req_id: u64,
    pub(super) translations: Vec<Option<String>>,
}

pub(super) struct Requests<'a> {
    pub(super) session: Arc<Session>,
    pub(super) ignore_cache: bool,
    pub(super) cancel: &'a AtomicBool,
    pub(super) worker_cancel: Arc<AtomicBool>,
    pub(super) paragraphs: Vec<TranslatableItem>,
    pub(super) started: Arc<Mutex<HashMap<usize, Instant>>>,
    pub(super) workers: Workers,
    pub(super) tx: mpsc::Sender<ReqDone>,
    pub(super) rx: mpsc::Receiver<ReqDone>,
    pub(super) next_req_id: u64,
    pub(super) asks: HashMap<u64, PendingAsk>,
    pub(super) out: HashMap<usize, usize>,
    pub(super) hedged: HashSet<usize>,
    pub(super) batch: Vec<usize>,
    pub(super) batch_tokens: f64,
}

impl Drop for Requests<'_> {
    fn drop(&mut self) {
        // Cancel any orphaned in-flight hedged workers referencing this pass's `worker_cancel`,
        // then restore `session.translator`'s cancel token to the live job-level `job_stop` Arc
        // (propagating outer cancel if already set) so later steps remain promptly cancellable.
        self.worker_cancel.store(true, Ordering::Relaxed);
        if self.cancel.load(Ordering::Relaxed) {
            self.session.job_stop.store(true, Ordering::Relaxed);
        }
        self.session
            .translator
            .set_cancel(Arc::clone(&self.session.job_stop));
        self.workers.shutdown();
    }
}

impl<'a> Requests<'a> {
    pub(super) fn new(session: Arc<Session>, ignore_cache: bool, cancel: &'a AtomicBool) -> Self {
        let (tx, rx) = mpsc::channel();
        let workers = Workers::new(session.most_out);
        let worker_cancel = Arc::new(AtomicBool::new(cancel.load(Ordering::Relaxed)));
        session.translator.set_cancel(Arc::clone(&worker_cancel));
        Self {
            session,
            ignore_cache,
            cancel,
            worker_cancel,
            paragraphs: Vec::new(),
            started: Arc::new(Mutex::new(HashMap::new())),
            workers,
            tx,
            rx,
            next_req_id: 1,
            asks: HashMap::new(),
            out: HashMap::new(),
            hedged: HashSet::new(),
            batch: Vec::new(),
            batch_tokens: 0.0,
        }
    }

    pub(super) fn add(&mut self, paragraph: TranslatableItem) {
        let has_note = !paragraph.note.is_empty();
        let continues = paragraph.continues;
        let tok = tokens(&paragraph.text);

        let index = self.paragraphs.len();
        self.paragraphs.push(paragraph);

        if !self.session.batches {
            self.submit(vec![index], false, false);
            return;
        }
        if has_note {
            self.submit(vec![index], true, false);
            return;
        }
        if !continues && (self.batch_tokens > BATCH_TOKENS || self.batch.len() > BATCH_PARAGRAPHS) {
            self.flush();
        }
        self.batch.push(index);
        self.batch_tokens += tok;
    }

    pub(super) fn flush(&mut self) {
        if !self.batch.is_empty() {
            let batch = std::mem::take(&mut self.batch);
            self.batch_tokens = 0.0;
            self.submit(batch, true, false);
        }
    }

    pub(super) fn passage(&self, index: usize) -> String {
        let mut first = index;
        let mut last = index;
        while first > 0 && self.paragraphs[first].continues {
            first -= 1;
        }
        while last + 1 < self.paragraphs.len() && self.paragraphs[last + 1].continues {
            last += 1;
        }
        if last > first {
            self.paragraphs[first..=last]
                .iter()
                .map(|p| p.text.as_str())
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            String::new()
        }
    }

    pub(super) fn submit(&mut self, indices: Vec<usize>, batched: bool, is_second: bool) {
        let batched = batched || indices.len() > 1;
        let req_id = self.next_req_id;
        self.next_req_id += 1;

        for &idx in &indices {
            *self.out.entry(idx).or_insert(0) += 1;
        }
        self.asks.insert(
            req_id,
            PendingAsk {
                indices: indices.clone(),
                batched,
                is_second,
            },
        );

        // Snapshot everything the worker thread needs so `self.paragraphs` stays owned here.
        let texts: Vec<String> = indices
            .iter()
            .map(|&idx| {
                if batched {
                    self.paragraphs[idx].styled.clone()
                } else {
                    self.paragraphs[idx].text.clone()
                }
            })
            .collect();
        let first = indices[0];
        let passage = if indices.len() == 1 {
            self.passage(first)
        } else {
            String::new()
        };
        let before = if first > 0 {
            tail_chars(&self.paragraphs[first - 1].text, CONTEXT_CHARS)
        } else {
            String::new()
        };
        let own_note = if indices.len() == 1 && !self.paragraphs[first].note.is_empty() {
            Some(self.paragraphs[first].note.clone())
        } else {
            None
        };
        let single_limit = self.paragraphs[first].limit;
        let continues: Vec<bool> = indices
            .iter()
            .enumerate()
            .map(|(i, &idx)| i > 0 && indices[i - 1] + 1 == idx && self.paragraphs[idx].continues)
            .collect();
        let shorter: Vec<Option<(String, usize)>> = indices
            .iter()
            .map(|&idx| {
                let p = &self.paragraphs[idx];
                if p.limit > 0 {
                    Some((p.translation.clone().unwrap_or_default(), p.limit))
                } else {
                    None
                }
            })
            .collect();

        let session = Arc::clone(&self.session);
        let started = Arc::clone(&self.started);
        let tx = self.tx.clone();
        let ignore_cache_default = self.ignore_cache;
        self.spawn_worker(
            req_id,
            indices,
            batched,
            texts,
            passage,
            before,
            own_note,
            single_limit,
            continues,
            shorter,
            session,
            started,
            tx,
            ignore_cache_default,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn spawn_worker(
        &self,
        req_id: u64,
        indices: Vec<usize>,
        batched: bool,
        texts: Vec<String>,
        passage: String,
        before: String,
        own_note: Option<String>,
        single_limit: usize,
        continues: Vec<bool>,
        shorter: Vec<Option<(String, usize)>>,
        session: Arc<Session>,
        started: Arc<Mutex<HashMap<usize, Instant>>>,
        tx: mpsc::Sender<ReqDone>,
        ignore_cache_default: bool,
    ) {
        let worker_cancel = Arc::clone(&self.worker_cancel);
        self.workers.submit(Box::new(move || {
            let result = {
                let Some(_guard) = session.pace.gate.acquire(&worker_cancel) else {
                    let _ = tx.send(ReqDone {
                        req_id,
                        translations: vec![None; indices.len()],
                    });
                    return;
                };
                let began = Instant::now();
                let dispatched: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
                let (note, ignore_cache) = match own_note {
                    Some(n) => (n, true),
                    None => (session.note.clone(), ignore_cache_default),
                };

                let started_cb = Arc::clone(&started);
                let indices_cb = indices.clone();
                let dispatched_cb = Arc::clone(&dispatched);
                let (translations, replied_ok) =
                    crate::engine::translator::with_dispatch_observer(
                        move |at| {
                            if let Ok(mut d) = dispatched_cb.lock() {
                                d.get_or_insert(at);
                            }
                            let mut map = started_cb
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            for &idx in &indices_cb {
                                map.entry(idx).or_insert(at);
                            }
                        },
                        || {
                            if !batched {
                                if single_limit > 0 {
                                    (vec![None], false)
                                } else {
                                    let pass = if session.batches { passage.as_str() } else { "" };
                                    let (reply, ok) = translate_single(
                                        session.translator.as_ref(),
                                        &texts[0],
                                        ignore_cache,
                                        &note,
                                        pass,
                                    );
                                    (vec![reply], ok)
                                }
                            } else {
                                let context = if !passage.is_empty() {
                                    format!(
                                        "The paragraph is one part of this passage, set in parts:\n{passage}"
                                    )
                                } else if !before.is_empty() {
                                    format!("The text just before these paragraphs: {before}")
                                } else {
                                    String::new()
                                };
                                translate_batch_with_status(
                                    session.translator.as_ref(),
                                    &texts,
                                    &context,
                                    &session.glossaries,
                                    &session.brief_section,
                                    ignore_cache,
                                    &note,
                                    &continues,
                                    &shorter,
                                )
                            }
                        },
                    );
                let effective_start = dispatched
                    .lock()
                    .ok()
                    .and_then(|d| *d)
                    .unwrap_or(began);
                (translations, effective_start.elapsed().as_secs_f64(), replied_ok)
            };
            if result.2 {
                session.replied(result.1);
            }
            let _ = tx.send(ReqDone {
                req_id,
                translations: result.0,
            });
        }));
    }

    pub(super) fn settle(&mut self, timeout: Duration) -> Result<Vec<usize>, BridgeError> {
        if self.cancel.load(Ordering::Relaxed) {
            self.worker_cancel.store(true, Ordering::Relaxed);
            return Err(BridgeError::Cancelled);
        }
        let mut completed = Vec::new();
        if timeout.is_zero() {
            while let Ok(done) = self.rx.try_recv() {
                completed.push(done);
            }
        } else {
            let deadline = Instant::now() + timeout;
            loop {
                if self.cancel.load(Ordering::Relaxed) {
                    self.worker_cancel.store(true, Ordering::Relaxed);
                    return Err(BridgeError::Cancelled);
                }
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let step = (deadline - now).min(CANCEL_POLL);
                match self.rx.recv_timeout(step) {
                    Ok(first) => {
                        completed.push(first);
                        while let Ok(more) = self.rx.try_recv() {
                            completed.push(more);
                        }
                        break;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        }

        if self.cancel.load(Ordering::Relaxed) {
            return Err(BridgeError::Cancelled);
        }

        let mut settled = Vec::new();
        for done in completed {
            let Some(ask) = self.asks.remove(&done.req_id) else {
                continue;
            };
            if done.translations.iter().all(Option::is_none) {
                self.session.sound(self.cancel)?;
            }
            let batch_len = ask.indices.len();
            for (index, translated) in ask.indices.into_iter().zip(done.translations) {
                let Some(count) = self.out.get_mut(&index) else {
                    continue;
                };
                *count = count.saturating_sub(1);
                if translated.is_none() && *count > 0 {
                    continue;
                }
                if translated.is_none() && ask.batched && self.paragraphs[index].limit == 0 {
                    // Retry failed batch item in a batch of its own, then plainly.
                    self.submit(vec![index], batch_len > 1, false);
                    continue;
                }
                self.out.remove(&index);
                if self.hedged.contains(&index) {
                    eprintln!(
                        "INFO asked twice: the {} answer came first",
                        if ask.is_second { "second" } else { "first" }
                    );
                }
                self.paragraphs[index].translation = translated;
                settled.push(index);
            }
        }
        self.hedge();
        Ok(settled)
    }

    pub(super) fn hedge(&mut self) {
        let budget = (self.paragraphs.len() / HEDGE_SHARE).max(1);
        if self.hedged.len() >= budget {
            return;
        }
        let Some(patience) = self.session.patience() else {
            return;
        };
        let now = Instant::now();
        let started_snapshot: HashMap<usize, Instant> = self
            .started
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();

        let mut to_hedge: Vec<(Vec<usize>, bool)> = Vec::new();
        for ask in self.asks.values() {
            if ask.is_second {
                continue;
            }
            let late: Vec<usize> = ask
                .indices
                .iter()
                .copied()
                .filter(|i| {
                    self.out.contains_key(i)
                        && !self.hedged.contains(i)
                        && started_snapshot.contains_key(i)
                })
                .collect();
            if late.is_empty() {
                continue;
            }
            let waited = now
                .duration_since(started_snapshot[&late[0]])
                .as_secs_f64();
            if waited <= patience {
                continue;
            }
            eprintln!(
                "INFO {} paragraphs have waited {:.0} s for their reply; asking again",
                late.len(),
                waited
            );
            for &idx in &late {
                self.hedged.insert(idx);
            }
            to_hedge.push((late, ask.batched));
            if self.hedged.len() >= budget {
                break;
            }
        }

        for (late, batched) in to_hedge {
            self.submit(late, batched, true);
        }
    }
}

pub(super) fn tail_chars(s: &str, max_chars: usize) -> String {
    let total = s.chars().count();
    if total <= max_chars {
        return s.to_string();
    }
    s.chars().skip(total - max_chars).collect()
}

// ============================================================================
// Streaming Chunk Orchestration (`run_groups`)
// ============================================================================

/// Result statistics for one translated `Group` returned by [`run_groups`].
#[derive(Debug, Clone)]
pub struct ChunkRunResult {
    pub dual: PathBuf,
    pub seconds: f64,
    pub engine_seconds: f64,
    pub extra: Map<String, Value>,
    pub kept: HashMap<usize, HashSet<String>>,
    pub missed: HashMap<usize, Vec<String>>,
    pub unplaced: HashMap<usize, HashSet<String>>,
    pub region_read: Option<usize>,
    /// Optional in-memory dual PDF built for this chunk (avoids reloading from disk on merge).
    pub doc: Option<Arc<Document>>,
}

pub(super) struct PageSlot {
    pub(super) indices: Vec<usize>,
    pub(super) left: usize,
    pub(super) fired: bool,
}

#[derive(Clone, Copy)]
pub(super) struct OwnerEntry {
    pub(super) chunk_idx: usize,
    pub(super) page_idx: Option<usize>,
    pub(super) early_wave1_slot: Option<usize>,
}

pub(super) struct ChunkState {
    pub(super) group: Group,
    pub(super) progress: Option<Progress>,
    pub(super) driver: Option<Box<dyn ChunkDriver>>,
    pub(super) read: usize,
    pub(super) paragraphs: usize,
    pub(super) left: usize,
    pub(super) failed: usize,
    pub(super) wave: usize,
    pub(super) wave_indices: Vec<usize>,
    pub(super) page_slots: Vec<PageSlot>,
    pub(super) next_early_wave1_slot: usize,
    pub(super) began: Option<Instant>,
    pub(super) asked_again: Option<Instant>,
    pub(super) result: Option<ChunkRunResult>,
}

impl ChunkState {
    pub(super) fn all_read(&self) -> bool {
        self.read == self.group.pages.len()
    }
}

pub(super) fn round2(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 100.0).round() / 100.0
}

pub(super) fn merge_context(context: &Map<String, Value>, event: Value) -> Value {
    let mut out = context.clone();
    if let Value::Object(map) = event {
        for (k, v) in map {
            out.insert(k, v);
        }
    }
    Value::Object(out)
}

/// Translates `groups` as a single overlapped stream (reading ahead up to `_READ_AHEAD`
/// paragraphs while reporting sequential `chunk_start` / `progress` / `chunk_done` events).
pub fn run_groups(
    sessions: &Sessions,
    groups: &[Group],
    make_driver: &mut dyn FnMut(&Group) -> Result<Box<dyn ChunkDriver>, BridgeError>,
    ignore_cache: bool,
    cancel: &AtomicBool,
    send: &Emit,
) -> Result<Vec<ChunkRunResult>, BridgeError> {
    if groups.iter().any(|g| g.reused.is_none()) {
        sessions.warm();
    }

    let front_atomic = Arc::new(AtomicUsize::new(0));
    let mut chunks: Vec<ChunkState> = groups
        .iter()
        .cloned()
        .map(|group| ChunkState {
            group,
            progress: None,
            driver: None,
            read: 0,
            paragraphs: 0,
            left: 0,
            failed: 0,
            wave: 0,
            wave_indices: Vec::new(),
            page_slots: Vec::new(),
            next_early_wave1_slot: 0,
            began: None,
            asked_again: None,
            result: None,
        })
        .collect();

    let mut front = 0usize;
    let mut reading = 0usize;
    let mut opened = Instant::now();
    let mut owner: Vec<OwnerEntry> = Vec::new();
    let mut early: Vec<Vec<TranslatableItem>> = Vec::new();
    let mut requests: Option<Requests<'_>> = None;

    let make_progress = |chunk_idx: usize,
                         context: &Map<String, Value>,
                         stages: &'static [(&'static str, f64)]|
     -> Progress {
        let front_ref = Arc::clone(&front_atomic);
        let send_ref = Arc::clone(send);
        let ctx = context.clone();
        let tell: Emit = Arc::new(move |ev: Value| {
            if chunk_idx == front_ref.load(Ordering::Relaxed) {
                send_ref(merge_context(&ctx, ev));
            }
        });
        Progress::new(tell, stages)
    };

    let start_chunk = |chunk: &ChunkState, opened_ref: &mut Instant| {
        *opened_ref = Instant::now();
        let mut ev = chunk.group.context.clone();
        ev.insert("ev".to_string(), json!("chunk_start"));
        ev.insert("engine".to_string(), json!(chunk.group.engine));
        ev.insert(
            "pages".to_string(),
            json!(pdf_ops::compress_pages(&chunk.group.pages)),
        );
        ev.insert("ignore_cache".to_string(), json!(ignore_cache));
        send(Value::Object(ev));

        if let Some(ref progress) = chunk.progress {
            if chunk.all_read() {
                progress.report(
                    1,
                    chunk.paragraphs.saturating_sub(chunk.left),
                    chunk.paragraphs,
                );
            } else if chunk.read > 0 {
                progress.report(0, chunk.read, chunk.group.pages.len());
            }
        }
    };

    let report = |chunks: &mut [ChunkState], front: &mut usize, opened_ref: &mut Instant| {
        while *front < chunks.len() {
            let chunk_idx = *front;
            let ready = chunks[chunk_idx].group.reused.is_some()
                || chunks[chunk_idx].result.is_some();
            if !ready {
                return;
            }

            let pages_str = pdf_ops::compress_pages(&chunks[chunk_idx].group.pages);
            let mut done = chunks[chunk_idx].group.context.clone();
            done.insert("ev".to_string(), json!("chunk_done"));
            done.insert("engine".to_string(), json!(chunks[chunk_idx].group.engine));
            done.insert("pages".to_string(), json!(pages_str));
            done.insert(
                "file".to_string(),
                json!(chunks[chunk_idx].group.target.to_string_lossy()),
            );

            if let Some(reused) = chunks[chunk_idx].group.reused.clone() {
                chunks[chunk_idx].result = Some(ChunkRunResult {
                    dual: chunks[chunk_idx].group.target.clone(),
                    seconds: 0.0,
                    engine_seconds: 0.0,
                    extra: Map::new(),
                    kept: HashMap::new(),
                    missed: HashMap::new(),
                    unplaced: HashMap::new(),
                    region_read: None,
                    doc: None,
                });
                for (k, v) in reused {
                    done.insert(k, v);
                }
                send(Value::Object(done));
            } else if let Some(ref mut res) = chunks[chunk_idx].result {
                res.seconds = round2(opened_ref.elapsed().as_secs_f64());
                done.insert("seconds".to_string(), json!(res.seconds));
                done.insert("engine_seconds".to_string(), json!(res.engine_seconds));
                for (k, v) in &res.extra {
                    if !matches!(k.as_str(), "dual" | "kept" | "missed" | "unplaced") {
                        done.insert(k.clone(), v.clone());
                    }
                }
                send(Value::Object(done));
            }

            *front += 1;
            front_atomic.store(*front, Ordering::Relaxed);
            if *front < chunks.len() && chunks[*front].group.reused.is_none() {
                start_chunk(&chunks[*front], opened_ref);
            }
        }
    };

    let ask = |chunks: &mut [ChunkState],
               chunk_idx: usize,
               page_idx: usize,
               items: Vec<TranslatableItem>,
               page_read_ms: u128,
               owner: &mut Vec<OwnerEntry>,
               early: &mut Vec<Vec<TranslatableItem>>,
               requests: &mut Option<Requests<'_>>| {
        let count = items.len();
        let chunk = &mut chunks[chunk_idx];
        chunk.paragraphs += count;
        chunk.left += count;
        let mut page_indices = Vec::with_capacity(count);
        for _ in 0..count {
            let global_idx = owner.len();
            owner.push(OwnerEntry {
                chunk_idx,
                page_idx: Some(page_idx),
                early_wave1_slot: None,
            });
            chunk.wave_indices.push(global_idx);
            page_indices.push(global_idx);
        }
        chunk.page_slots.push(PageSlot {
            indices: page_indices,
            left: count,
            fired: false,
        });
        let chunk_all_read = chunk.all_read();
        if let Some(reqs) = requests.as_mut() {
            for item in items {
                reqs.add(item);
            }
            // Flush immediately at chunk boundaries or after a slow page read (OCR/DocLayout)
            // when nothing is in flight so LLM I/O overlaps with reading the next page; on fast
            // text pages, let tiny adjacent pages pack up to batch capacity.
            if chunk_all_read || (reqs.out.is_empty() && page_read_ms >= 50) {
                reqs.flush();
            }
        } else {
            early.push(items);
        }
    };

    let run_result = (|| -> Result<(), BridgeError> {
        if !chunks.is_empty() && chunks[0].group.reused.is_none() {
            start_chunk(&chunks[0], &mut opened);
        }
        report(&mut chunks, &mut front, &mut opened);

        while front < chunks.len() {
            if cancel.load(Ordering::Relaxed) {
                return Err(BridgeError::Cancelled);
            }

            while reading < chunks.len()
                && (chunks[reading].group.reused.is_some()
                    || (chunks[reading].all_read()
                        && (chunks[reading].driver.is_some()
                            || chunks[reading].result.is_some()
                            || !chunks[reading].group.pages.is_empty())))
            {
                if chunks[reading].group.reused.is_none()
                    && chunks[reading].group.pages.is_empty()
                    && chunks[reading].driver.is_none()
                    && chunks[reading].result.is_none()
                {
                    let driver = make_driver(&chunks[reading].group)?;
                    let stages = driver.stages();
                    chunks[reading].progress =
                        Some(make_progress(reading, &chunks[reading].group.context, stages));
                    chunks[reading].driver = Some(driver);
                    chunks[reading].began = Some(Instant::now());
                }
                reading += 1;
            }

            let ahead: usize = early.iter().map(Vec::len).sum::<usize>()
                + requests
                    .as_ref()
                    .map_or(0, |r| r.out.len() + r.batch.len());
            let can_read = reading < chunks.len() && ahead < READ_AHEAD;

            if requests.is_none() && (sessions.is_ready() || !can_read) {
                let session = sessions.get(cancel)?;
                let mut reqs = Requests::new(session, ignore_cache, cancel);
                for page_items in early.drain(..) {
                    for item in page_items {
                        reqs.add(item);
                    }
                }
                reqs.flush();
                requests = Some(reqs);
            }

            if let Some(reqs) = requests.as_mut() {
                if !can_read {
                    reqs.flush();
                }
                let settled = if !reqs.out.is_empty() {
                    let timeout = if can_read {
                        Duration::ZERO
                    } else {
                        Duration::from_secs(1)
                    };
                    reqs.settle(timeout)?
                } else {
                    Vec::new()
                };

                let mut ready_pages: Vec<(usize, usize)> = Vec::new();
                for idx in settled {
                    let entry = owner[idx];
                    let chunk_idx = entry.chunk_idx;
                    let chunk = &mut chunks[chunk_idx];
                    chunk.left = chunk.left.saturating_sub(1);
                    let paragraph = &reqs.paragraphs[idx];
                    if paragraph.translation.is_none() && paragraph.limit == 0 {
                        chunk.failed += 1;
                    }
                    if let Some(slot) = entry.early_wave1_slot {
                        if let Some(driver) = chunk.driver.as_mut() {
                            driver.apply_early_wave1(slot, paragraph.translation.clone());
                        }
                    } else if let Some(page_idx) = entry.page_idx
                        && let Some(pslot) = chunk.page_slots.get_mut(page_idx)
                    {
                        pslot.left = pslot.left.saturating_sub(1);
                        if pslot.left == 0 && !pslot.fired {
                            pslot.fired = true;
                            ready_pages.push((chunk_idx, page_idx));
                        }
                    }
                    if chunk.all_read()
                        && let Some(ref progress) = chunk.progress
                    {
                        progress.report(
                            1,
                            chunk.paragraphs.saturating_sub(chunk.left),
                            chunk.paragraphs,
                        );
                    }
                }

                // Trigger per-page early Wave-1 shorter translations as soon as each page's
                // Wave-0 completes so Wave-1 overlaps with later pages' Wave-0 requests, while
                // letting items across pages pack into batches instead of flushing 1 item/page.
                let mut added_early_wave1 = false;
                for (chunk_idx, page_idx) in ready_pages {
                    let page_translations: Vec<Option<String>> = chunks[chunk_idx].page_slots[page_idx]
                        .indices
                        .iter()
                        .map(|&i| reqs.paragraphs[i].translation.clone())
                        .collect();
                    let early_items = if let Some(driver) = chunks[chunk_idx].driver.as_mut() {
                        driver.on_page_ready(page_idx, &page_translations)?
                    } else {
                        Vec::new()
                    };
                    if !early_items.is_empty() {
                        added_early_wave1 = true;
                        let count = early_items.len();
                        let chunk = &mut chunks[chunk_idx];
                        chunk.paragraphs += count;
                        chunk.left += count;
                        chunk.asked_again.get_or_insert_with(Instant::now);
                        for item in early_items {
                            let slot = chunk.next_early_wave1_slot;
                            chunk.next_early_wave1_slot += 1;
                            owner.push(OwnerEntry {
                                chunk_idx,
                                page_idx: None,
                                early_wave1_slot: Some(slot),
                            });
                            reqs.add(item);
                        }
                    }
                }
                if added_early_wave1 && (!can_read || reqs.out.is_empty()) {
                    reqs.flush();
                }

                // Finish every fully-read chunk with zero pending translations in `[front..reading]`.
                let end = reading.min(chunks.len());
                for chunk_idx in front..end {
                    let ready_to_finish = chunks[chunk_idx].driver.is_some()
                        && chunks[chunk_idx].all_read()
                        && chunks[chunk_idx].left == 0;
                    if !ready_to_finish {
                        continue;
                    }
                    let wave = chunks[chunk_idx].wave;
                    let translations: Vec<Option<String>> = chunks[chunk_idx]
                        .wave_indices
                        .iter()
                        .map(|&idx| reqs.paragraphs[idx].translation.clone())
                        .collect();
                    let step = {
                        let chunk = &mut chunks[chunk_idx];
                        let progress = chunk.progress.as_ref().expect("progress initialized");
                        let driver = chunk.driver.as_mut().expect("driver initialized");
                        driver.apply_translations(wave, &translations);
                        driver.finish_pass(wave, cancel, progress)?
                    };

                    match step {
                        FinishStep::AskMore(again) => {
                            if again.is_empty() {
                                return Err(BridgeError::Engine(EngineError::new(
                                    "RuntimeError",
                                    format!(
                                        "the {} engine read past the last page of a chunk",
                                        chunks[chunk_idx].group.engine
                                    ),
                                )));
                            }
                            eprintln!("INFO asking for {} shorter translations", again.len());
                            chunks[chunk_idx].wave += 1;
                            chunks[chunk_idx].wave_indices.clear();
                            chunks[chunk_idx].asked_again = Some(Instant::now());
                            let count = again.len();
                            chunks[chunk_idx].paragraphs += count;
                            chunks[chunk_idx].left += count;
                            for _ in 0..count {
                                let global_idx = owner.len();
                                owner.push(OwnerEntry {
                                    chunk_idx,
                                    page_idx: None,
                                    early_wave1_slot: None,
                                });
                                chunks[chunk_idx].wave_indices.push(global_idx);
                            }
                            for item in again {
                                reqs.add(item);
                            }
                            reqs.flush();
                        }
                        FinishStep::Done(stats) => {
                            if let Some(asked_at) = chunks[chunk_idx].asked_again {
                                eprintln!(
                                    "INFO the shorter translations took {:.1} s",
                                    asked_at.elapsed().as_secs_f64()
                                );
                            }
                            chunks[chunk_idx].driver = None;
                            let engine_seconds = round2(
                                chunks[chunk_idx]
                                    .began
                                    .map(|t| t.elapsed().as_secs_f64())
                                    .unwrap_or(0.0),
                            );
                            let mut extra = stats.extra;
                            extra.insert(
                                "failed_paragraphs".to_string(),
                                json!(chunks[chunk_idx].failed),
                            );
                            extra.insert("token_usage".to_string(), reqs.session.usage());
                            chunks[chunk_idx].result = Some(ChunkRunResult {
                                dual: chunks[chunk_idx].group.target.clone(),
                                seconds: 0.0,
                                engine_seconds,
                                extra,
                                kept: stats.kept,
                                missed: stats.missed,
                                unplaced: stats.unplaced,
                                region_read: stats.region_read,
                                doc: stats.doc,
                            });
                        }
                    }
                }
                report(&mut chunks, &mut front, &mut opened);
            }

            if !can_read {
                continue;
            }

            if chunks[reading].driver.is_none() {
                let driver = make_driver(&chunks[reading].group)?;
                let stages = driver.stages();
                chunks[reading].progress =
                    Some(make_progress(reading, &chunks[reading].group.context, stages));
                chunks[reading].driver = Some(driver);
                chunks[reading].began = Some(Instant::now());
            }

            let page_idx = chunks[reading].read;
            let read_started = Instant::now();
            let items = chunks[reading]
                .driver
                .as_mut()
                .expect("driver initialized")
                .read_next_page()?;
            let page_read_ms = read_started.elapsed().as_millis();
            chunks[reading].read += 1;
            ask(
                &mut chunks,
                reading,
                page_idx,
                items,
                page_read_ms,
                &mut owner,
                &mut early,
                &mut requests,
            );
            if let Some(ref progress) = chunks[reading].progress {
                progress.report(0, chunks[reading].read, chunks[reading].group.pages.len());
            }
        }
        Ok(())
    })();

    if cancel.load(Ordering::Relaxed) {
        sessions.stop();
    }
    drop(requests);
    for c in &mut chunks {
        c.driver = None;
    }

    run_result?;

    Ok(chunks
        .into_iter()
        .map(|c| {
            c.result.unwrap_or_else(|| ChunkRunResult {
                dual: c.group.target,
                seconds: 0.0,
                engine_seconds: 0.0,
                extra: Map::new(),
                kept: HashMap::new(),
                missed: HashMap::new(),
                unplaced: HashMap::new(),
                region_read: None,
                doc: None,
            })
        })
        .collect())
}

