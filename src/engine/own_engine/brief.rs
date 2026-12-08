//! [INPUT]: depends on `super::*`, `crate::{interp, metrics, pdf, rawdict}`, and `crate::engine::glossary`
//! [OUTPUT]: provides `page_texts`, `page_texts_doc`, `glossaries`, `Brief`, `brief_text`, `brief_text_doc`, `ask_brief`, and `own_engine` unit tests
//! [POS]: document brief, terminology extraction, and test suite inside `engine/own_engine/`
//! [PROTOCOL]: Update this header on change, then check ../../../README.md

use super::*;

// ============================================================================
// Term Extraction (`page_texts`, `glossaries`)
// ============================================================================

pub(super) fn load_pdf_doc(source: &Path) -> Result<Document, BridgeError> {
    if !source.is_file() {
        return Err(BridgeError::FileNotFound(format!(
            "no such PDF: {}",
            source.display()
        )));
    }
    Document::load(source).map_err(|err| match err {
        PdfError::Encrypted(msg) => {
            BridgeError::Engine(EngineError::new("EncryptedPdfError", msg))
        }
        other => BridgeError::from(other),
    })
}

/// Extracts word-bearing text blocks for each 1-based page in `pages` (for auto term extraction).
pub fn page_texts(source: &Path, pages: &[usize]) -> Result<Vec<Vec<String>>, BridgeError> {
    let doc = load_pdf_doc(source)?;
    Ok(page_texts_doc(&doc, pages))
}

/// Same as [`page_texts`], operating on an already-loaded [`Document`] with bounded parallel
/// page tracing.
pub fn page_texts_doc(doc: &Document, pages: &[usize]) -> Vec<Vec<String>> {
    let page_ids: Vec<_> = doc.get_pages().into_values().collect();
    metrics::READ_ALL_FACES.store(true, Ordering::Relaxed);

    pdf_ops::par_map_bounded(pages, pdf_ops::MAX_TRACE_WORKERS, |&number| {
        if number == 0 || number > page_ids.len() {
            return Vec::new();
        }
        let trace = interp::Tracer::new(doc).page(page_ids[number - 1]);
        let blocks = rawdict::page_with_options(
            &trace.glyphs,
            &trace.rules,
            &trace.metatext,
            trace.size.0 as f32,
            trace.size.1 as f32,
            false,
        );
        let mut page_blocks = Vec::new();
        for block in &blocks {
            let mut raw = String::new();
            for (li, line) in block.lines.iter().enumerate() {
                if li > 0 {
                    raw.push('\n');
                }
                for span in &line.spans {
                    for ch in &span.chars {
                        raw.push(char::from_u32(ch.c).unwrap_or('\u{fffd}'));
                    }
                }
            }
            let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
            if word_re().is_match(&collapsed) {
                page_blocks.push(collapsed);
            }
        }
        page_blocks
    })
}

/// Loads user CSV glossaries and, when enabled, auto-extracts additional terms from `texts`.
pub fn glossaries(
    session: &mut Session,
    settings: &Settings,
    texts: &[Vec<String>],
    ignore_cache: bool,
    stop: &AtomicBool,
) -> Result<(), BridgeError> {
    let lang = &settings.translation.lang_out;
    let paths: Vec<&str> = settings
        .translation
        .glossaries
        .as_deref()
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    let mut user = Vec::with_capacity(paths.len());
    for p in paths {
        user.push(Glossary::from_csv(Path::new(p), lang)?);
    }

    if !session.batches {
        return Ok(());
    }
    session.glossaries = user.clone();
    if texts.is_empty() || !wants_terms(settings) {
        return Ok(());
    }

    let found = match find_terms(session, texts, &user, ignore_cache, stop) {
        Ok(pairs) => pairs,
        Err(BridgeError::Cancelled) => return Err(BridgeError::Cancelled),
        Err(err) => {
            eprintln!("WARNING finding terms failed ({err}); the batches get the user's glossary alone");
            return Ok(());
        }
    };

    let taken: HashSet<String> = user
        .iter()
        .flat_map(|g| g.entries.iter())
        .map(|e| Glossary::normalize_source(&e.source))
        .collect();
    let entries: Vec<GlossaryEntry> = found
        .into_iter()
        .filter(|(src, _)| !taken.contains(&Glossary::normalize_source(src)))
        .map(|(src, tgt)| GlossaryEntry::new(src, tgt, None))
        .collect();
    if !entries.is_empty() {
        let auto_glossary = Glossary::new("auto_extracted_glossary", entries);
        session.found = Some(auto_glossary.clone());
        session.glossaries.push(auto_glossary);
    }
    Ok(())
}

pub(super) fn find_terms(
    session: &Session,
    texts: &[Vec<String>],
    user: &[Glossary],
    ignore_cache: bool,
    stop: &AtomicBool,
) -> Result<Vec<(String, String)>, BridgeError> {
    let mut batches: Vec<Vec<String>> = vec![Vec::new()];
    let mut tok = 0.0f64;
    for page in texts {
        for text in page {
            if tok > TERM_TOKENS {
                batches.push(Vec::new());
                tok = 0.0;
            }
            batches.last_mut().expect("non-empty batches").push(text.clone());
            tok += tokens(text);
        }
    }
    if batches[0].is_empty() {
        return Ok(Vec::new());
    }

    let before_usage = session.translator.token_usage();
    let began = Instant::now();
    let total_batches = batches.len();
    let started: Arc<Mutex<HashMap<usize, Instant>>> = Arc::new(Mutex::new(HashMap::new()));
    let (tx, rx) = mpsc::channel::<(usize, Option<Vec<(String, String)>>, f64)>();
    let workers = Workers::new(session.most_out);
    let stop_shared = Arc::new(AtomicBool::new(stop.load(Ordering::Relaxed)));

    for (index, batch) in batches.into_iter().enumerate() {
        let joined = batch.join("\n\n");
        let reference = build_term_reference(user, &joined);
        let prompt = TERM_PROMPT
            .replace("{target_language}", translator_lang(session.translator.as_ref()))
            .replace("{reference_glossary_section}", &reference)
            .replace("{example_output}", TERM_EXAMPLE)
            .replace("{text_to_process}", &joined);
        let pace = Arc::clone(&session.pace);
        let started_ref = Arc::clone(&started);
        let tx_ref = tx.clone();
        let stop_ref = Arc::clone(&stop_shared);
        workers.submit(Box::new(move || {
            let outcome = {
                let Some(_guard) = pace.gate.acquire(&stop_ref) else {
                    let _ = tx_ref.send((index, None, 0.0));
                    return;
                };
                let t0 = Instant::now();
                started_ref
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .insert(index, t0);
                let parsed = match pace.translator.llm_translate(&prompt, ignore_cache, true) {
                    Ok(reply) => match term_reply(&reply) {
                        Ok(pairs) => Some(pairs),
                        Err(err) => {
                            eprintln!("WARNING a request for terms failed ({err}); its blocks give none");
                            None
                        }
                    },
                    Err(err) => {
                        eprintln!(
                            "WARNING a request for terms failed ({}: {}); its blocks give none",
                            err.error_type, err.message
                        );
                        None
                    }
                };
                (parsed, t0.elapsed().as_secs_f64())
            };
            if outcome.0.is_some() {
                pace.replied(outcome.1);
            }
            let _ = tx_ref.send((index, outcome.0, outcome.1));
        }));
    }
    drop(tx);

    let mut pending: HashSet<usize> = (0..total_batches).collect();
    let mut replies: HashMap<usize, (Option<Vec<(String, String)>>, f64)> = HashMap::new();

    while !pending.is_empty() {
        if stop.load(Ordering::Relaxed) {
            stop_shared.store(true, Ordering::Relaxed);
            workers.shutdown();
            let spent = diff_usage(session.translator.token_usage(), before_usage);
            session.record_term_usage(spent);
            return Err(BridgeError::Cancelled);
        }
        match rx.recv_timeout(WAIT_POLL) {
            Ok((idx, pairs, secs)) => {
                pending.remove(&idx);
                replies.insert(idx, (pairs, secs));
                while let Ok((idx2, pairs2, secs2)) = rx.try_recv() {
                    pending.remove(&idx2);
                    replies.insert(idx2, (pairs2, secs2));
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        let took: Vec<f64> = replies
            .values()
            .filter_map(|(terms, secs)| terms.as_ref().map(|_| *secs))
            .collect();
        if !pending.is_empty() && !took.is_empty() && 2 * replies.len() >= total_batches {
            let patience = HEDGE_AFTER_SECONDS.max(HEDGE_FACTOR * median_f64(&took));
            let now = Instant::now();
            let started_map = started
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            pending.retain(|idx| {
                started_map
                    .get(idx)
                    .is_none_or(|t0| now.duration_since(*t0).as_secs_f64() <= patience)
            });
        }
    }

    workers.shutdown();
    let spent = diff_usage(session.translator.token_usage(), before_usage);
    session.record_term_usage(spent);

    // Deterministic voting: highest vote count wins; ties broken by first request order.
    let mut order: Vec<String> = Vec::new();
    let mut spelled: HashMap<String, String> = HashMap::new();
    let mut counts: HashMap<String, Vec<(String, usize)>> = HashMap::new();

    for idx in 0..total_batches {
        if let Some((Some(pairs), _)) = replies.get(&idx) {
            for (src, tgt) in pairs {
                let key = Glossary::normalize_source(src);
                if !spelled.contains_key(&key) {
                    order.push(key.clone());
                    spelled.insert(key.clone(), src.clone());
                }
                let list = counts.entry(key).or_default();
                if let Some(entry) = list.iter_mut().find(|(t, _)| t == tgt) {
                    entry.1 += 1;
                } else {
                    list.push((tgt.clone(), 1));
                }
            }
        }
    }

    let mut result = Vec::with_capacity(order.len());
    for key in order {
        if let Some(list) = counts.get(&key)
            && let Some((best_tgt, _)) = list.iter().max_by_key(|(_, c)| *c)
        {
            result.push((spelled[&key].clone(), best_tgt.clone()));
        }
    }
    eprintln!(
        "INFO terms: {} requests, {} given up, {} failed, {} terms, {:.1} s",
        total_batches,
        total_batches.saturating_sub(replies.len()),
        replies.values().filter(|(t, _)| t.is_none()).count(),
        result.len(),
        began.elapsed().as_secs_f64(),
    );
    Ok(result)
}

pub(super) fn build_term_reference(user: &[Glossary], joined: &str) -> String {
    let mut blocks = Vec::new();
    for g in user {
        let active = g.get_active_entries_for_text(joined);
        if !active.is_empty() {
            let unique: BTreeSet<(String, String)> = active.into_iter().collect();
            let mut block = format!("\n{}:\n", g.name);
            for (src, tgt) in unique {
                block.push_str(&format!("- {src} → {tgt}\n"));
            }
            blocks.push(block);
        }
    }
    if blocks.is_empty() {
        return String::new();
    }
    let mut reference = String::from("Reference Glossaries (for consistency and quality):\n");
    for b in blocks {
        reference.push_str(&b);
    }
    reference.push_str(
        "\nPlease consider these existing translations for consistency when extracting new terms. \
         IMPORTANT: You should also extract terms that appear in the reference glossaries above if they \
         are found in the input text - don't skip them just because they already exist in the reference.",
    );
    reference
}

pub(super) fn term_reply(reply: &str) -> Result<Vec<(String, String)>, String> {
    let mut data: Value =
        serde_json::from_str(unfence(reply)).map_err(|e| format!("JSONDecodeError: {e}"))?;
    if let Value::Object(map) = data {
        let lists: Vec<&Vec<Value>> = map.values().filter_map(Value::as_array).collect();
        data = if lists.len() == 1 {
            Value::Array(lists[0].clone())
        } else {
            Value::Array(vec![Value::Object(map)])
        };
    }
    let mut pairs = Vec::new();
    if let Value::Array(items) = data {
        for item in items {
            if let Value::Object(obj) = item
                && let (Some(src_v), Some(tgt_v)) = (obj.get("src"), obj.get("tgt"))
            {
                let src = json_scalar_str(src_v).trim().to_string();
                let tgt = json_scalar_str(tgt_v).trim().to_string();
                let src_len = src.chars().count();
                if !src.is_empty()
                    && !tgt.is_empty()
                    && src_len < 100
                    && !(src == tgt && src_len < 3)
                {
                    pairs.push((src, tgt));
                }
            }
        }
    }
    Ok(pairs)
}

pub(super) fn json_scalar_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Null => "None".to_string(),
        other => other.to_string(),
    }
}

// ============================================================================
// Document Brief (`Brief`, `brief_text`, `ask_brief`)
// ============================================================================

/// Document domain summary, ambiguous field-specific terms, and keep-in-English abbreviations
/// shared identically across every batch prompt of a job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Brief {
    pub field: String,
    pub terms: Vec<(String, String, String)>,
    pub keep: Vec<String>,
}

impl Brief {
    /// Renders the brief prompt section, yielding precedence to user glossary terms.
    pub fn section(&self, user: &[Glossary]) -> String {
        let taken: HashSet<String> = user
            .iter()
            .flat_map(|g| g.entries.iter())
            .map(|e| Glossary::normalize_source(&e.source))
            .collect();
        let rows: Vec<&(String, String, String)> = self
            .terms
            .iter()
            .filter(|(src, _, _)| !taken.contains(&Glossary::normalize_source(src)))
            .collect();

        let mut lines = vec![
            "## The document (read before the paragraphs)".to_string(),
            format!("Field: {}", self.field),
        ];
        if !rows.is_empty() {
            lines.push("Render these terms this way in every paragraph:".to_string());
            lines.push("| Source Term | Target Term | Meaning here |".to_string());
            lines.push("|-------------|-------------|--------------|".to_string());
            for (source, target, sense) in rows {
                lines.push(format!("| {source} | {target} | {sense} |"));
            }
        }
        if !self.keep.is_empty() {
            lines.push(format!("Keep in English: {}", self.keep.join(", ")));
        }
        let mut out = lines.join("\n");
        out.push('\n');
        out
    }

    /// Serializes `Brief` to UTF-8 JSON with 1-space indentation (matching `own_engine.py`).
    pub fn dump(&self) -> String {
        let payload = json!({
            "field": self.field,
            "terms": self.terms,
            "keep": self.keep,
        });
        let formatter = serde_json::ser::PrettyFormatter::with_indent(b" ");
        let mut buf = Vec::new();
        let mut ser = serde_json::Serializer::with_formatter(&mut buf, formatter);
        if serde::Serialize::serialize(&payload, &mut ser).is_ok()
            && let Ok(s) = String::from_utf8(buf)
        {
            return s;
        }
        payload.to_string()
    }

    /// Deserializes a previously dumped `Brief` JSON string.
    pub fn load(text: &str) -> Result<Self, BridgeError> {
        let data: Value = serde_json::from_str(text)
            .map_err(|e| BridgeError::Value(format!("invalid brief JSON: {e}")))?;
        let obj = data
            .as_object()
            .ok_or_else(|| BridgeError::Value("brief JSON is not an object".to_string()))?;
        let field = obj
            .get("field")
            .and_then(Value::as_str)
            .ok_or_else(|| BridgeError::Value("brief JSON missing 'field'".to_string()))?
            .to_string();
        let terms_arr = obj
            .get("terms")
            .and_then(Value::as_array)
            .ok_or_else(|| BridgeError::Value("brief JSON missing 'terms'".to_string()))?;
        let mut terms = Vec::with_capacity(terms_arr.len());
        for entry in terms_arr {
            let arr = entry
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or_else(|| BridgeError::Value("brief term must be a 3-tuple".to_string()))?;
            let src = arr[0]
                .as_str()
                .ok_or_else(|| BridgeError::Value("brief term src must be a string".to_string()))?;
            let tgt = arr[1]
                .as_str()
                .ok_or_else(|| BridgeError::Value("brief term tgt must be a string".to_string()))?;
            let sense = arr[2]
                .as_str()
                .ok_or_else(|| BridgeError::Value("brief term sense must be a string".to_string()))?;
            terms.push((src.to_string(), tgt.to_string(), sense.to_string()));
        }
        let keep_arr = obj
            .get("keep")
            .and_then(Value::as_array)
            .ok_or_else(|| BridgeError::Value("brief JSON missing 'keep'".to_string()))?;
        let mut keep = Vec::with_capacity(keep_arr.len());
        for entry in keep_arr {
            let w = entry
                .as_str()
                .ok_or_else(|| BridgeError::Value("brief keep entry must be a string".to_string()))?;
            keep.push(w.to_string());
        }
        Ok(Self { field, terms, keep })
    }
}

/// Extracts a compact text summary of `source` (first page + page-by-page headings up to
/// `BRIEF_CHARS`) for [`ask_brief`]. Returns an empty string for textless scanned PDFs.
pub fn brief_text(source: &Path) -> Result<String, BridgeError> {
    let doc = load_pdf_doc(source)?;
    Ok(brief_text_doc(&doc))
}

/// Same as [`brief_text`], operating on an already-loaded [`Document`] with bounded parallel
/// page tracing.
pub fn brief_text_doc(doc: &Document) -> String {
    let page_ids: Vec<_> = doc.get_pages().into_values().collect();
    metrics::READ_ALL_FACES.store(true, Ordering::Relaxed);

    let per_page: Vec<Vec<(String, f32, i32, usize)>> =
        pdf_ops::par_map_bounded(&page_ids, pdf_ops::MAX_TRACE_WORKERS, |&page_id| {
            let trace = interp::Tracer::new(doc).page(page_id);
            let blocks = rawdict::page_with_options(
                &trace.glyphs,
                &trace.rules,
                &trace.metatext,
                trace.size.0 as f32,
                trace.size.1 as f32,
                false,
            );
            let mut lines = Vec::new();
            for block in &blocks {
                for line in &block.lines {
                    if line.spans.is_empty() {
                        continue;
                    }
                    let mut raw = String::new();
                    let mut max_size = 0.0f32;
                    for span in &line.spans {
                        if span.style.size.is_finite() && span.style.size > max_size {
                            max_size = span.style.size;
                        }
                        for ch in &span.chars {
                            raw.push(char::from_u32(ch.c).unwrap_or('\u{fffd}'));
                        }
                    }
                    let text = raw.split_whitespace().collect::<Vec<_>>().join(" ");
                    if word_re().is_match(&text) {
                        let half_pt = (max_size * 2.0).round_ties_even() as i32;
                        let size = (half_pt as f32) / 2.0;
                        let char_len = text.chars().count();
                        lines.push((text, size, half_pt, char_len));
                    }
                }
            }
            lines
        });

    let mut pages: Vec<Vec<(String, f32)>> = Vec::with_capacity(per_page.len());
    let mut size_order: Vec<i32> = Vec::new();
    let mut size_counts: HashMap<i32, usize> = HashMap::new();
    for page_lines in per_page {
        let mut lines = Vec::with_capacity(page_lines.len());
        for (text, size, half_pt, char_len) in page_lines {
            lines.push((text, size));
            if !size_counts.contains_key(&half_pt) {
                size_order.push(half_pt);
            }
            *size_counts.entry(half_pt).or_insert(0) += char_len;
        }
        pages.push(lines);
    }

    if size_counts.is_empty() {
        return String::new();
    }

    let body_half = size_order
        .into_iter()
        .max_by_key(|k| size_counts[k])
        .unwrap_or(20);
    let body = (body_half as f32) / 2.0;

    let first = if let Some(first_lines) = pages.first() {
        let joined = first_lines
            .iter()
            .map(|(t, _)| t.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        pdf_ops::truncate_chars(&joined, BRIEF_FIRST_PAGE)
    } else {
        String::new()
    };

    let mut parts = if !first.is_empty() {
        vec![
            format!("First page:\n{first}"),
            "Headings, page by page:".to_string(),
        ]
    } else {
        vec!["Headings, page by page:".to_string()]
    };

    let mut seen: HashSet<String> = HashSet::new();
    let mut used: usize = parts.iter().map(|p| p.chars().count()).sum();

    for (offset, lines) in pages.iter().skip(1).enumerate() {
        let number = offset + 2;
        let top = lines
            .iter()
            .map(|(_, s)| *s)
            .fold(0.0f32, f32::max);
        let threshold = (HEADING_SIZE * body).max(HEADING_TIER * top);
        let heads: Vec<&str> = lines
            .iter()
            .filter(|(text, size)| *size >= threshold && !seen.contains(&text.to_lowercase()))
            .map(|(text, _)| text.as_str())
            .collect();
        if heads.is_empty() {
            continue;
        }
        for h in &heads {
            seen.insert(h.to_lowercase());
        }
        let line = format!("{number}: {}", heads.join(" / "));
        let line_len = line.chars().count();
        if used + line_len > BRIEF_CHARS {
            break;
        }
        parts.push(line);
        used += line_len;
    }

    parts.join("\n")
}

/// Asks the model once for the document [`Brief`] over `text` (output of [`brief_text`]).
/// Returns `Ok(None)` on non-cancellation failure or timeout so batches proceed without a brief.
pub fn ask_brief(
    session: &Session,
    text: &str,
    ignore_cache: bool,
    stop: &AtomicBool,
) -> Result<Option<Brief>, BridgeError> {
    let prompt = BRIEF_PROMPT
        .replace("{lang}", translator_lang(session.translator.as_ref()))
        .replace("{most}", &BRIEF_TERMS.to_string())
        .replace("{text}", text);

    let before_usage = session.translator.token_usage();
    let began = Instant::now();
    let (tx, rx) = mpsc::sync_channel::<Result<Option<String>, EngineError>>(1);
    let pace = Arc::clone(&session.pace);
    let brief_cancel = Arc::new(AtomicBool::new(stop.load(Ordering::Relaxed)));
    let stop_worker = Arc::clone(&brief_cancel);
    // Wire `brief_cancel` onto the translator during `ask_brief` (which runs before any batch
    // workers start) so a `BRIEF_SECONDS` timeout aborts the in-flight HTTP call within 50ms
    // instead of blocking `workers.shutdown()` until socket timeout.
    session.translator.set_cancel(Arc::clone(&brief_cancel));
    let workers = Workers::new(1);

    workers.submit(Box::new(move || {
        let Some(_guard) = pace.gate.acquire(&stop_worker) else {
            let _ = tx.send(Ok(None));
            return;
        };
        if stop_worker.load(Ordering::Relaxed) {
            let _ = tx.send(Ok(None));
            return;
        }
        let res = pace
            .translator
            .llm_translate_fast(&prompt, ignore_cache, true)
            .map(Some);
        let _ = tx.send(res);
    }));

    let mut cancelled = false;
    let outcome: Result<Option<String>, String> = loop {
        if stop.load(Ordering::Relaxed) {
            brief_cancel.store(true, Ordering::Relaxed);
            cancelled = true;
            break Ok(None);
        }
        if began.elapsed().as_secs_f64() > BRIEF_SECONDS {
            brief_cancel.store(true, Ordering::Relaxed);
            break Err(format!("TimeoutError: no reply in {BRIEF_SECONDS:.0} s"));
        }
        match rx.recv_timeout(WAIT_POLL) {
            Ok(Ok(reply)) => break Ok(reply),
            Ok(Err(err)) => break Err(format!("{}: {}", err.error_type, err.message)),
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                break Err("RuntimeError: brief worker exited unexpectedly".to_string());
            }
        }
    };

    workers.shutdown();
    if stop.load(Ordering::Relaxed) {
        session.job_stop.store(true, Ordering::Relaxed);
    }
    session.translator.set_cancel(Arc::clone(&session.job_stop));
    let spent = diff_usage(session.translator.token_usage(), before_usage);
    session.record_term_usage(spent);
    if cancelled {
        return Err(BridgeError::Cancelled);
    }

    let raw = match outcome {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(None),
        Err(err) => {
            eprintln!("WARNING the document's brief failed ({err}); the batches go without it");
            return Ok(None);
        }
    };

    let brief = match brief_reply(&raw) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("WARNING the document's brief failed ({err}); the batches go without it");
            return Ok(None);
        }
    };

    let took = began.elapsed().as_secs_f64();
    session.replied(took);
    eprintln!(
        "INFO brief: {}; {} terms, {} kept in English, {:.1} s",
        brief.field,
        brief.terms.len(),
        brief.keep.len(),
        took
    );
    Ok(Some(brief))
}

pub(super) fn brief_reply(reply: &str) -> Result<Brief, String> {
    let clean = |v: Option<&Value>, most: usize| -> String {
        let raw = match v {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Number(n)) => n.to_string(),
            _ => return String::new(),
        };
        let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        pdf_ops::truncate_chars(&collapsed, most)
    };

    let data: Value =
        serde_json::from_str(unfence(reply)).map_err(|e| format!("JSONDecodeError: {e}"))?;
    let obj = data
        .as_object()
        .ok_or_else(|| "ValueError: the brief is not a JSON object".to_string())?;

    let mut terms: Vec<(String, String, String)> = Vec::new();
    let mut keep: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    if let Some(items) = obj.get("terms").and_then(Value::as_array) {
        for item in items {
            let Some(m) = item.as_object() else {
                continue;
            };
            let source = clean(m.get("src"), 100);
            let target = clean(m.get("tgt"), 100);
            if !source.is_empty() && source == target {
                keep.push(source);
                continue;
            }
            if source.is_empty()
                || target.is_empty()
                || source.split_whitespace().count() > 5
                || not_a_term_re().is_match(&source)
            {
                continue;
            }
            let key = source.to_lowercase();
            if !seen.insert(key) {
                continue;
            }
            terms.push((source, target, clean(m.get("sense"), 80)));
        }
    }

    if let Some(words) = obj.get("keep").and_then(Value::as_array) {
        for word_v in words {
            let word = clean(Some(word_v), 40);
            if !word.is_empty() && !not_a_term_re().is_match(&word) && !keep.contains(&word) {
                keep.push(word);
            }
        }
    }

    let field = clean(obj.get("field"), 300);
    if field.is_empty() && terms.is_empty() {
        return Err("ValueError: the brief names no field and no term".to_string());
    }
    terms.truncate(BRIEF_TERMS);
    keep.truncate(BRIEF_TERMS);
    Ok(Brief { field, terms, keep })
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::config::{BasicSettings, PdfSettings, TranslationSettings};
    use crate::engine::engines::OpenAIEngine;
    use crate::engine::shared::ChunkStats;
    use std::sync::atomic::AtomicU64;

    fn test_settings(qps: i64) -> Settings {
        Settings {
            basic: BasicSettings::default(),
            translation: TranslationSettings {
                qps,
                ..TranslationSettings::default()
            },
            pdf: PdfSettings::default(),
            engine: OpenAIEngine {
                model: "mock-model".to_string(),
                api_key: "sk-test".to_string(),
                base_url: Some("http://127.0.0.1:9999/v1".to_string()),
                timeout: Some(30.0),
                temperature: None,
                reasoning_effort: None,
                enable_json_mode: false,
                extra_body: Map::new(),
            },
            configured_engine: "OpenAICompatible".to_string(),
            config_file: PathBuf::from("/tmp/mock.toml"),
        }
    }

    struct MockTranslator {
        lang: String,
        supports_prompt: bool,
        qps_history: Mutex<Vec<u32>>,
        hook: Mutex<Option<crate::engine::translator::ResponseHook>>,
        calls: AtomicU64,
        fail_hello: bool,
        batch_handler: Option<Box<dyn Fn(&str) -> Result<String, EngineError> + Send + Sync>>,
    }

    impl MockTranslator {
        fn new() -> Self {
            Self {
                lang: "zh-CN".to_string(),
                supports_prompt: true,
                qps_history: Mutex::new(Vec::new()),
                hook: Mutex::new(None),
                calls: AtomicU64::new(0),
                fail_hello: false,
                batch_handler: None,
            }
        }

        fn with_handler<F>(mut self, f: F) -> Self
        where
            F: Fn(&str) -> Result<String, EngineError> + Send + Sync + 'static,
        {
            self.batch_handler = Some(Box::new(f));
            self
        }

        fn trigger_429(&self, retry_after: Option<f64>) {
            if let Some(cb) = self.hook.lock().unwrap().clone() {
                cb(429, retry_after);
            }
        }
    }

    impl TranslatorBackend for MockTranslator {
        fn lang_out(&self) -> &str {
            &self.lang
        }

        fn supports_prompt(&self) -> bool {
            self.supports_prompt
        }

        fn set_max_qps(&self, qps: u32) {
            self.qps_history.lock().unwrap().push(qps);
        }

        fn set_response_hook(&self, hook: crate::engine::translator::ResponseHook) {
            *self.hook.lock().unwrap() = Some(hook);
        }

        fn token_usage(&self) -> TokenUsage {
            let n = self.calls.load(Ordering::Relaxed);
            TokenUsage {
                prompt: n * 10,
                completion: n * 5,
                cached: 0,
                total: n * 15,
            }
        }

        fn translate(&self, text: &str, _ignore_cache: bool) -> Result<String, EngineError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if text == "Hello" && self.fail_hello {
                return Err(EngineError::new("AuthenticationError", "bad api key"));
            }
            Ok(format!("译文:{text}"))
        }

        fn llm_translate(
            &self,
            prompt: &str,
            _ignore_cache: bool,
            _request_json_mode: bool,
        ) -> Result<String, EngineError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if let Some(ref handler) = self.batch_handler {
                return handler(prompt);
            }
            // Parse the JSON array at the end of `## Here is the input:` and echo translated items.
            if let Some(pos) = prompt.rfind("## Here is the input:\n\n") {
                let raw = &prompt[pos + "## Here is the input:\n\n".len()..];
                if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(raw) {
                    let out: Vec<Value> = items
                        .into_iter()
                        .map(|item| {
                            let id = item["id"].as_u64().unwrap_or(0);
                            let input = item["input"].as_str().unwrap_or("");
                            let most = item.get("most").and_then(Value::as_u64);
                            let translated = if let Some(limit) = most {
                                format!("短译{limit}")
                            } else {
                                format!("中文翻译:{input}")
                            };
                            json!({ "id": id, "output": translated })
                        })
                        .collect();
                    return Ok(serde_json::to_string(&out).unwrap());
                }
            }
            Ok("中文翻译".to_string())
        }
    }

    #[test]
    fn asked_tag_matrix_matches_python() {
        assert_eq!(asked_tag_for(true, false, true), "s");
        assert_eq!(asked_tag_for(true, true, false), "s");
        assert_eq!(asked_tag_for(false, true, true), "b");
        assert_eq!(asked_tag_for(false, true, false), "");
        assert_eq!(asked_tag_for(false, false, true), "nb");
        assert_eq!(asked_tag_for(false, false, false), "n");
    }

    #[test]
    fn adaptive_qps_doubles_halves_on_429_and_disables_hedging() {
        let mock = Arc::new(MockTranslator::new());
        let settings = test_settings(i64::from(AUTO_QPS));
        let session = Session::with_translator(mock.clone(), &settings, 16, "");

        assert_eq!(session.qps(), 4);
        assert_eq!(session.patience(), None);

        // 4 replies at qps 4 -> doubles to 8, gate widens to 32.
        for _ in 0..4 {
            session.replied(1.0);
        }
        assert_eq!(session.qps(), 8);
        assert_eq!(session.gate_limit(), 32);

        // After 8 total samples with median 1.0, patience = max(8.0, 3 * 1.0) = 8.0.
        for _ in 0..4 {
            session.replied(1.0);
        }
        assert_eq!(session.patience(), Some(8.0));

        // Higher median scales patience linearly (clean ramp: 4->8 after 4, 8->16 after 8,
        // 16->32 after 8, 32->64 after 8; 4+4+20 = 28 total replies reaches 64).
        for _ in 0..20 {
            session.replied(6.0);
        }
        assert_eq!(session.patience(), Some(18.0));
        assert_eq!(session.qps(), 64);

        // 429 hook halves qps and disables hedging for the remainder of the job.
        mock.trigger_429(Some(0.01));
        assert_eq!(session.qps(), 32); // was 64 -> halved to 32
        assert_eq!(session.patience(), None);

        // Immediate second 429 within _HALVE_EVERY (2.0s) is debounced as same burst.
        mock.trigger_429(None);
        assert_eq!(session.qps(), 32);
    }

    #[test]
    fn keep_number_preserves_bullets_list_and_section_numbers() {
        assert_eq!(keep_number("2. Reviews the strengths", "审查优势"), "2. 审查优势");
        assert_eq!(keep_number("2. Reviews the strengths", "2. 审查优势"), "2. 审查优势");
        assert_eq!(keep_number("2. Reviews the strengths", "（2）审查优势"), "（2）审查优势");
        assert_eq!(keep_number("2. Reviews the strengths", "20 审查优势"), "2. 20 审查优势");
        assert_eq!(keep_number("(3) Another point", "另一点"), "(3) 另一点");
        assert_eq!(keep_number("4.2 Results", "结果"), "4.2 结果");
        assert_eq!(keep_number("4 Health and Safety", "健康与安全"), "4 健康与安全");
        // Decimal count followed by lowercase is NOT a section number.
        assert_eq!(keep_number("1.5 million people", "一百五十万人"), "一百五十万人");
        // Bullet restoration + middle-dot acceptance.
        assert_eq!(keep_number("• Our design works", "我们的设计有效"), "• 我们的设计有效");
        assert_eq!(keep_number("• Our design works", "· 我们的设计有效"), "· 我们的设计有效");
        // Style tags around leading numbers are ignored when checking.
        assert_eq!(
            keep_number("<s1>2.</s1> Reviews", "<s1>审查</s1>"),
            "2. <s1>审查</s1>"
        );
    }

    #[test]
    fn batch_reply_unfence_and_flaw_checks() {
        let fenced = "```json\n{\"items\": [{\"id\": 0, \"output\": \"你好 {v0}\"}]}\n```";
        let parsed = batch_reply(fenced).unwrap();
        assert_eq!(parsed[&0], json!("你好 {v0}"));

        let keyed = "{\"0\": \"甲\", \"1\": {\"output\": \"乙\"}}";
        let parsed_keyed = batch_reply(keyed).unwrap();
        assert_eq!(parsed_keyed[&0], json!("甲"));
        assert_eq!(parsed_keyed[&1], json!("乙"));

        // Flaw detection: placeholder loss, replacement char, handed-back prose, too long.
        assert_eq!(
            batch_flaw("See {v0} here.", &json!("见此处。")).as_deref(),
            Some("placeholders lost or added")
        );
        assert_eq!(
            batch_flaw("Hello world.", &json!("你好\u{fffd}")).as_deref(),
            Some("a character cut in two")
        );
        assert_eq!(
            batch_flaw("This is an English prose sentence.", &json!("This is an English prose sentence.")).as_deref(),
            Some("the source handed back")
        );
        // Code handed back is allowed.
        assert_eq!(
            batch_flaw("void foo() { return bar; }", &json!("void foo() { return bar; }")),
            None
        );
        // Way too long reply is rejected.
        let huge = "很长的无关回复内容".repeat(20);
        assert!(batch_flaw("Hi", &json!(huge)).is_some());
    }

    #[test]
    fn brief_parse_dump_load_and_user_glossary_precedence() {
        let raw = r#"<json>{
            "field": "Statistics lecture slides",
            "terms": [
                {"src": "power", "tgt": "检验效能", "sense": "probability of rejecting false H0"},
                {"src": "Power", "tgt": "重复项", "sense": "duplicate casefold"},
                {"src": "x1", "tgt": "变量", "sense": "filtered out by digit"},
                {"src": "ANOVA", "tgt": "ANOVA", "sense": "moves to keep"}
            ],
            "keep": ["SAS", "p-value", "x_1"]
        }</json>"#;
        let brief = brief_reply(raw).unwrap();
        assert_eq!(brief.field, "Statistics lecture slides");
        assert_eq!(brief.terms.len(), 1);
        assert_eq!(brief.terms[0].0, "power");
        assert_eq!(brief.keep, vec!["ANOVA", "SAS", "p-value"]);

        let dumped = brief.dump();
        let reloaded = Brief::load(&dumped).unwrap();
        assert_eq!(reloaded, brief);

        // User glossary overrides brief term.
        let user = vec![Glossary::new(
            "custom",
            [GlossaryEntry::new("power", "功效", None)],
        )];
        let sec = brief.section(&user);
        assert!(sec.contains("Field: Statistics lecture slides"));
        assert!(!sec.contains("检验效能"));
        assert!(sec.contains("Keep in English: ANOVA, SAS, p-value"));
    }

    struct TwoWaveDriver {
        pages: Vec<Vec<TranslatableItem>>,
        cursor: usize,
        wave0_received: Vec<Option<String>>,
        wave1_received: Vec<Option<String>>,
        need_shorter: bool,
    }

    impl ChunkDriver for TwoWaveDriver {
        fn stages(&self) -> &'static [(&'static str, f64)] {
            &[("Read", 30.0), ("Translate", 50.0), ("Draw", 20.0)]
        }

        fn read_next_page(&mut self) -> Result<Vec<TranslatableItem>, BridgeError> {
            let items = self.pages[self.cursor].clone();
            self.cursor += 1;
            Ok(items)
        }

        fn apply_translations(&mut self, wave: usize, translations: &[Option<String>]) {
            if wave == 0 {
                self.wave0_received = translations.to_vec();
            } else {
                self.wave1_received = translations.to_vec();
            }
        }

        fn finish_pass(
            &mut self,
            wave: usize,
            _cancel: &AtomicBool,
            progress: &Progress,
        ) -> Result<FinishStep, BridgeError> {
            if wave == 0 && self.need_shorter {
                return Ok(FinishStep::AskMore(vec![TranslatableItem {
                    text: "A long paragraph needing compression".to_string(),
                    styled: "A long paragraph needing compression".to_string(),
                    translation: self.wave0_received.first().cloned().flatten(),
                    note: String::new(),
                    limit: 12,
                    continues: false,
                }]));
            }
            progress.report(2, 1, 1);
            let mut extra = Map::new();
            extra.insert(
                "wave1_len".to_string(),
                json!(self.wave1_received.len()),
            );
            extra.insert(
                "wave1_first".to_string(),
                json!(self.wave1_received.first().cloned().flatten()),
            );
            Ok(FinishStep::Done(ChunkStats {
                extra,
                ..ChunkStats::default()
            }))
        }
    }

    #[test]
    fn run_groups_executes_two_wave_ask_more_and_emits_events() {
        let mock = Arc::new(MockTranslator::new());
        let settings = test_settings(4);
        let sessions = Sessions::with_translator(settings, mock, 4, false, "");

        let events: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let events_sink = Arc::clone(&events);
        let emit: Emit = Arc::new(move |ev| events_sink.lock().unwrap().push(ev));

        let group = Group {
            engine: "native".to_string(),
            pages: vec![1, 2],
            target: PathBuf::from("/tmp/out.dual.pdf"),
            context: Map::new(),
            reused: None,
            revision: HashMap::new(),
        };
        let cancel = AtomicBool::new(false);

        let results = run_groups(
            &sessions,
            &[group],
            &mut |_g| {
                Ok(Box::new(TwoWaveDriver {
                    pages: vec![
                        vec![TranslatableItem {
                            text: "First page text.".to_string(),
                            styled: "First page text.".to_string(),
                            translation: None,
                            note: String::new(),
                            limit: 0,
                            continues: false,
                        }],
                        vec![TranslatableItem {
                            text: "Second page text.".to_string(),
                            styled: "Second page text.".to_string(),
                            translation: None,
                            note: String::new(),
                            limit: 0,
                            continues: false,
                        }],
                    ],
                    cursor: 0,
                    wave0_received: Vec::new(),
                    wave1_received: Vec::new(),
                    need_shorter: true,
                }))
            },
            false,
            &cancel,
            &emit,
        )
        .unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].extra["wave1_len"], json!(1));
        assert_eq!(results[0].extra["wave1_first"], json!("短译12"));
        assert_eq!(results[0].extra["failed_paragraphs"], json!(0));

        let evs = events.lock().unwrap();
        assert_eq!(evs.first().unwrap()["ev"], json!("chunk_start"));
        assert_eq!(evs.last().unwrap()["ev"], json!("chunk_done"));

        // Regression (P1 #5): dropping Requests after a normal run must NOT leave the shared
        // session translator permanently cancelled for post-pass model review.
        let sess = sessions.session().expect("session ready after run_groups");
        let probe = sess.translator.llm_translate("review probe", true, false);
        assert!(
            probe.is_ok(),
            "session translator must remain usable after run_groups completes: {probe:?}"
        );
    }

    #[test]
    fn run_groups_respects_cancellation_immediately() {
        let mock = Arc::new(MockTranslator::new().with_handler(|_| {
            std::thread::sleep(Duration::from_millis(200));
            Ok("[]".to_string())
        }));
        let settings = test_settings(4);
        let sessions = Sessions::with_translator(settings, mock, 2, false, "");
        let emit: Emit = Arc::new(|_| {});
        let group = Group {
            engine: "native".to_string(),
            pages: vec![1],
            target: PathBuf::from("/tmp/cancel.dual.pdf"),
            context: Map::new(),
            reused: None,
            revision: HashMap::new(),
        };
        let cancel = AtomicBool::new(true);

        let err = run_groups(
            &sessions,
            &[group],
            &mut |_g| {
                Ok(Box::new(TwoWaveDriver {
                    pages: vec![vec![]],
                    cursor: 0,
                    wave0_received: Vec::new(),
                    wave1_received: Vec::new(),
                    need_shorter: false,
                }))
            },
            false,
            &cancel,
            &emit,
        )
        .unwrap_err();
        assert!(matches!(err, BridgeError::Cancelled));
    }

    #[test]
    fn fixed_qps_refusal_halves_gate_only_and_hello_failure_propagates() {
        let mut mock = MockTranslator::new().with_handler(|_| {
            Err(EngineError::new("AuthenticationError", "invalid key"))
        });
        mock.fail_hello = true;
        let mock = Arc::new(mock);

        let settings = test_settings(8); // fixed QPS != AUTO_QPS
        let session = Session::with_translator(mock.clone(), &settings, 16, "");
        assert!(!session.auto);
        assert_eq!(session.qps(), 8);
        assert_eq!(session.gate_limit(), 16);

        mock.trigger_429(None);
        assert_eq!(session.qps(), 8);
        assert_eq!(session.gate_limit(), 8);

        let cancel = AtomicBool::new(false);
        let err = session.sound(&cancel).unwrap_err();
        assert_eq!(err.error_type(), "AuthenticationError");
        assert!(err.to_string().contains("translator setup failed"));
    }

    #[test]
    fn session_usage_splits_term_tokens_on_first_chunk_only() {
        let mock = Arc::new(MockTranslator::new());
        let settings = test_settings(4);
        let session = Session::with_translator(mock.clone(), &settings, 4, "");
        // Wait for Hello probe to finish so token count is stable.
        session.sound(&AtomicBool::new(false)).unwrap();
        let _baseline = session.usage();

        // Simulate 2 term calls (30 total tokens) + 3 main calls (45 total tokens).
        mock.calls.fetch_add(2, Ordering::Relaxed);
        session.record_term_usage(TokenUsage {
            prompt: 20,
            completion: 10,
            cached: 0,
            total: 30,
        });
        mock.calls.fetch_add(3, Ordering::Relaxed);

        let first = session.usage();
        assert_eq!(first["term"]["total"], json!(30));
        assert_eq!(first["main"]["total"], json!(45));

        mock.calls.fetch_add(1, Ordering::Relaxed);
        let second = session.usage();
        assert!(second.get("term").is_none());
        assert_eq!(second["main"]["total"], json!(15));
    }

    #[test]
    fn batch_prompt_keeps_system_prefix_stable_across_batches_for_kv_caching() {
        let brief = "## The document (read before the paragraphs)\nField: ML\n";
        let (sys_plain, user_plain) = batch_prompt_parts(
            "zh-CN",
            &["Hello world".to_string()],
            "",
            &[],
            brief,
            "",
            &[false],
            &[None],
        );
        assert!(sys_plain.contains("## Parts"));
        assert!(sys_plain.contains("## Styles"));
        assert!(sys_plain.contains("## Shorter"));
        assert!(sys_plain.contains("Field: ML"));
        assert!(!user_plain.contains("## Glossary"));
        assert!(!user_plain.contains("## Parts"));

        let glossary = Glossary::new("ml", [GlossaryEntry::new("attention", "注意力", None)]);
        let (sys_rich, user_rich) = batch_prompt_parts(
            "zh-CN",
            &[
                "The <s1>attention</s1> mechanism".to_string(),
                "continues here".to_string(),
            ],
            "Prior context.",
            &[glossary],
            brief,
            "Use formal tone.",
            &[false, true],
            &[Some(("太长的译文".to_string(), 8)), None],
        );
        assert_eq!(sys_plain, sys_rich);
        assert!(user_rich.contains("| attention | 注意力 |"));
        assert!(user_rich.contains("Use formal tone."));
        assert!(user_rich.contains("Prior context."));
        assert!(user_rich.contains("\"continues\": true"));
        assert!(user_rich.contains("\"most\": 8"));
    }

    #[test]
    fn learned_qps_persists_and_expires_across_reloads() {
        let path = std::env::temp_dir().join(format!(
            "pdf2zh_qps_pace_{}.json",
            std::process::id()
        ));
        let now = 1_750_000_000u64;
        let mut entries = HashMap::new();
        entries.insert(
            "fresh_key".to_string(),
            LearnedPace {
                qps: 16,
                ceiling: None,
                updated_at: now - 60,
            },
        );
        entries.insert(
            "capped_key".to_string(),
            LearnedPace {
                qps: 6,
                ceiling: Some(8),
                updated_at: now - 3600,
            },
        );
        entries.insert(
            "stale_key".to_string(),
            LearnedPace {
                qps: 12,
                ceiling: None,
                updated_at: now - (8 * 24 * 60 * 60),
            },
        );

        save_learned_to_path(&path, &entries);
        let loaded = load_learned_from_path(&path, now);
        assert_eq!(loaded.get("fresh_key").map(|p| (p.qps, p.ceiling)), Some((16, None)));
        assert_eq!(loaded.get("capped_key").map(|p| (p.qps, p.ceiling)), Some((6, Some(8))));
        assert!(!loaded.contains_key("stale_key"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn session_llm_telemetry_computes_p50_p95_and_kv_cache_ratio() {
        let mock = Arc::new(MockTranslator::new());
        let settings = test_settings(4);
        let session = Session::with_translator(mock.clone(), &settings, 4, "");
        for secs in [0.1, 0.2, 0.3, 0.4, 2.0] {
            session.replied(secs);
        }
        mock.calls.fetch_add(5, Ordering::Relaxed);
        let (usage, stats) = session.llm_telemetry();
        assert_eq!(usage.prompt, 50);
        assert_eq!(stats["requests"], json!(5));
        assert_eq!(stats["p50_ms"], json!(300.0));
        assert_eq!(stats["p95_ms"], json!(2000.0));
        assert_eq!(stats["qps"], json!(8));
        assert_eq!(stats["cache_hit_ratio"], json!(0.0));
    }
}
