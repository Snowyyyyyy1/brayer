//! [INPUT]: depends on `super::*` templates and `crate::engine::glossary`
//! [OUTPUT]: provides `batch_prompt_parts` (prefix-cacheable system/user split), `translate_batch`, JSON reply parsing, and flaw validation
//! [POS]: prompt construction and reply validation layer inside `engine/own_engine/`
//! [PROTOCOL]: Update this header on change, then check ../../../README.md

use super::*;

// ============================================================================
// Single & Batched Translation Prompts, Validation & Parsing
// ============================================================================

pub(super) fn clean_reply(reply: &str) -> Option<String> {
    let trimmed = reply.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

pub(super) fn translate_single(
    translator: &dyn TranslatorBackend,
    text: &str,
    ignore_cache: bool,
    note: &str,
    passage: &str,
) -> (Option<String>, bool) {
    let lang = translator_lang(translator);

    if (!note.is_empty() || !passage.is_empty()) && translator.supports_prompt() {
        let mut prefix = String::new();
        if !note.is_empty() {
            prefix.push_str(&NOTE_PREFIX.replace("{note}", note));
        }
        if !passage.is_empty() {
            prefix.push_str(&PART_PREFIX.replace("{passage}", passage));
        }
        let prompt = format!(
            "{prefix}{}",
            RETRY_PROMPT
                .replace("{lang}", lang)
                .replace("{text}", text)
        );
        match translator.llm_translate(&prompt, ignore_cache, false) {
            Ok(raw) => {
                if let Some(asked) = clean_reply(&raw)
                    && !too_long(text, &asked)
                {
                    return (Some(keep_number(text, &asked)), true);
                }
            }
            Err(err) => {
                eprintln!(
                    "WARNING asking with a correction or a passage failed ({err}); asking plainly"
                );
            }
        }
    }

    let mut translated = match translator.translate(text, ignore_cache) {
        Ok(raw) => clean_reply(&raw),
        Err(err) => {
            eprintln!("WARNING translating a paragraph failed ({err}); keeping the source text");
            return (None, false);
        }
    };

    if let Some(ref current) = translated
        && current.contains('\u{fffd}')
        && !text.contains('\u{fffd}')
    {
        if let Ok(raw) = translator.translate(text, true)
            && let Some(retried) = clean_reply(&raw)
        {
            translated = Some(retried);
        }
        translated = translated
            .as_deref()
            .and_then(|s| clean_reply(&s.replace('\u{fffd}', "")));
    }

    if let Some(ref current) = translated
        && handed_back(text, current)
        && translator.supports_prompt()
    {
        let prompt = RETRY_PROMPT
            .replace("{lang}", lang)
            .replace("{text}", text);
        if let Ok(raw) = translator.llm_translate(&prompt, ignore_cache, false)
            && let Some(retried) = clean_reply(&raw)
        {
            translated = Some(retried);
        }
    }

    if let Some(ref current) = translated
        && too_long(text, current)
    {
        eprintln!(
            "INFO a reply far longer than its paragraph is not kept: {:?}",
            pdf_ops::truncate_chars(current, 80)
        );
        return (None, true);
    }

    (translated.map(|t| keep_number(text, &t)), true)
}

/// Translates `texts` in a single LLM JSON-array batch request, returning `None` for any item
/// whose reply fails validation (so callers can retry it individually).
#[allow(clippy::too_many_arguments)]
pub fn translate_batch(
    translator: &dyn TranslatorBackend,
    texts: &[String],
    context: &str,
    glossaries: &[Glossary],
    brief: &str,
    ignore_cache: bool,
    note: &str,
    continues: &[bool],
    shorter: &[Option<(String, usize)>],
) -> Vec<Option<String>> {
    translate_batch_with_status(
        translator,
        texts,
        context,
        glossaries,
        brief,
        ignore_cache,
        note,
        continues,
        shorter,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
pub(super) fn translate_batch_with_status(
    translator: &dyn TranslatorBackend,
    texts: &[String],
    context: &str,
    glossaries: &[Glossary],
    brief: &str,
    ignore_cache: bool,
    note: &str,
    continues: &[bool],
    shorter: &[Option<(String, usize)>],
) -> (Vec<Option<String>>, bool) {
    if texts.is_empty() {
        return (Vec::new(), false);
    }
    let lang = translator_lang(translator);
    let (system_prompt, user_prompt) = batch_prompt_parts(
        lang,
        texts,
        context,
        glossaries,
        brief,
        note,
        continues,
        shorter,
    );
    let found = match translator.llm_translate_messages(
        Some(&system_prompt),
        &user_prompt,
        ignore_cache,
        true,
    ) {
        Ok(reply) => match batch_reply(&reply) {
            Ok(map) => {
                let expected_ok = map.len() == texts.len()
                    && (0..texts.len()).all(|i| map.contains_key(&i));
                if !expected_ok {
                    let mut ids: Vec<usize> = map.keys().copied().collect();
                    ids.sort_unstable();
                    eprintln!(
                        "WARNING a batch of {} paragraphs failed (ValueError: ids {:?} for {} paragraphs); asking each alone",
                        texts.len(),
                        ids,
                        texts.len()
                    );
                    return (vec![None; texts.len()], false);
                }
                map
            }
            Err(err) => {
                eprintln!(
                    "WARNING a batch of {} paragraphs failed ({err}); asking each alone",
                    texts.len()
                );
                return (vec![None; texts.len()], false);
            }
        },
        Err(err) => {
            eprintln!(
                "WARNING a batch of {} paragraphs failed ({}: {}); asking each alone",
                texts.len(),
                err.error_type,
                err.message
            );
            return (vec![None; texts.len()], false);
        }
    };

    let mut translated = Vec::with_capacity(texts.len());
    for (index, text) in texts.iter().enumerate() {
        let output = &found[&index];
        if let Some(flaw) = batch_flaw(text, output) {
            let part = continues.get(index).copied().unwrap_or(false)
                || continues.get(index + 1).copied().unwrap_or(false);
            eprintln!(
                "INFO a batched {} is asked alone: {flaw}",
                if part {
                    "part of a paragraph"
                } else {
                    "paragraph"
                }
            );
            translated.push(None);
        } else {
            let out_str = output.as_str().unwrap_or("").trim();
            translated.push(Some(keep_number(text, out_str)));
        }
    }
    (translated, true)
}

/// Splits a batch translation request into a document-wide prefix-stable `system` prompt
/// (static rules + optional document brief — identical across every batch so provider KV
/// prefix caches hit) and a per-batch `user` prompt (note, local context, active glossary,
/// and JSON paragraph payload).
#[allow(clippy::too_many_arguments)]
pub(super) fn batch_prompt_parts(
    lang: &str,
    texts: &[String],
    context: &str,
    glossaries: &[Glossary],
    brief: &str,
    note: &str,
    continues: &[bool],
    shorter: &[Option<(String, usize)>],
) -> (String, String) {
    let mut sys_parts: Vec<String> = Vec::with_capacity(5);
    sys_parts.push(BATCH_RULES.replace("LANG", lang));
    // Always keep the concise rule blocks in the fixed system prefix so toggling them
    // per batch never busts the LLM provider's prefix KV cache.
    sys_parts.push(PARTS_RULES.to_string());
    sys_parts.push(STYLE_RULES.to_string());
    sys_parts.push(SHORTER_RULES.to_string());
    if !brief.is_empty() {
        sys_parts.push(brief.to_string());
    }

    let mut user_parts: Vec<String> = Vec::new();
    if !note.is_empty() {
        user_parts.push(format!("{}\n", NOTE_PREFIX.replace("{note}", note).trim()));
    }
    if !context.is_empty() {
        user_parts.push(format!(
            "## Context (to understand the paragraphs by; do not translate it)\n{context}\n"
        ));
    }
    if !glossaries.is_empty() {
        let joined = texts.join("\n\n");
        let mut entries: BTreeSet<(String, String)> = BTreeSet::new();
        for glossary in glossaries {
            for entry in glossary.get_active_entries_for_text(&joined) {
                entries.insert(entry);
            }
        }
        if !entries.is_empty() {
            let table = entries
                .iter()
                .map(|(s, t)| format!("| {s} | {t} |"))
                .collect::<Vec<_>>()
                .join("\n");
            user_parts.push(format!(
                "## Glossary\n- Always use the exact target term.\n\
                 - If the glossary does not include a term, translate it naturally.\n\n\
                 | Source Term | Target Term |\n|-------------|-------------|\n{table}\n"
            ));
        }
    }

    let items: Vec<Value> = texts
        .iter()
        .enumerate()
        .map(|(index, text)| {
            let mut item = Map::new();
            item.insert("id".to_string(), json!(index));
            item.insert("input".to_string(), Value::String(text.clone()));
            if continues.get(index).copied().unwrap_or(false) {
                item.insert("continues".to_string(), Value::Bool(true));
            }
            if let Some(Some((prev, most))) = shorter.get(index) {
                item.insert("previous".to_string(), Value::String(prev.clone()));
                item.insert("most".to_string(), json!(*most));
            }
            Value::Object(item)
        })
        .collect();

    let payload = serde_json::to_string_pretty(&items).unwrap_or_else(|_| "[]".to_string());
    user_parts.push(format!("## Here is the input:\n\n{payload}"));
    (sys_parts.join("\n"), user_parts.join("\n"))
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(super) fn batch_prompt(
    lang: &str,
    texts: &[String],
    context: &str,
    glossaries: &[Glossary],
    brief: &str,
    note: &str,
    continues: &[bool],
    shorter: &[Option<(String, usize)>],
) -> String {
    let (sys, user) =
        batch_prompt_parts(lang, texts, context, glossaries, brief, note, continues, shorter);
    format!("{sys}\n{user}")
}

pub(super) fn batch_reply(reply: &str) -> Result<HashMap<usize, Value>, String> {
    let mut data: Value =
        serde_json::from_str(unfence(reply)).map_err(|e| format!("JSONDecodeError: {e}"))?;

    if let Value::Object(map) = data {
        let lists: Vec<&Vec<Value>> = map.values().filter_map(Value::as_array).collect();
        if lists.len() == 1 {
            data = Value::Array(lists[0].clone());
        } else if map.contains_key("id") {
            data = Value::Array(vec![Value::Object(map)]);
        } else {
            let mut keyed = HashMap::new();
            for (k, v) in map {
                if let Some(id) = parse_nonneg_digits(&k) {
                    let out = match v {
                        Value::Object(mut inner) => {
                            inner.remove("output").unwrap_or(Value::Null)
                        }
                        other => other,
                    };
                    keyed.insert(id, out);
                }
            }
            return Ok(keyed);
        }
    }

    let mut found = HashMap::new();
    if let Value::Array(items) = data {
        for item in items {
            if let Value::Object(mut obj) = item
                && let Some(id) = obj.get("id").and_then(value_to_id)
            {
                let out = obj.remove("output").unwrap_or(Value::Null);
                found.insert(id, out);
            }
        }
    }
    Ok(found)
}

pub(super) fn parse_nonneg_digits(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<usize>().ok()
}

pub(super) fn value_to_id(v: &Value) -> Option<usize> {
    match v {
        Value::Number(n) => n.as_u64().and_then(|u| usize::try_from(u).ok()),
        Value::String(s) => parse_nonneg_digits(s),
        _ => None,
    }
}

pub(super) fn batch_flaw(text: &str, output: &Value) -> Option<String> {
    let Some(raw) = output.as_str() else {
        return Some("no translation".to_string());
    };
    let out = raw.trim();
    if out.is_empty() {
        return Some("no translation".to_string());
    }
    if out.contains('\u{fffd}') && !text.contains('\u{fffd}') {
        return Some("a character cut in two".to_string());
    }
    let mut in_ph: Vec<&str> = placeholder_re().find_iter(text).map(|m| m.as_str()).collect();
    let mut out_ph: Vec<&str> = placeholder_re().find_iter(out).map(|m| m.as_str()).collect();
    in_ph.sort_unstable();
    out_ph.sort_unstable();
    if in_ph != out_ph {
        return Some("placeholders lost or added".to_string());
    }
    if handed_back(text, out) {
        return Some("the source handed back".to_string());
    }
    let source = tokens(text);
    let tok = tokens(out);
    if (source > RATIO_FROM_TOKENS && !(0.3 < tok / source && tok / source < 3.0))
        || too_long(text, out)
    {
        return Some(format!("{tok:.0} tokens for {source:.0}"));
    }
    None
}

pub(super) fn tokens(text: &str) -> f64 {
    let cjk = pdf_ops::count_cjk(text);
    let total = text.chars().count();
    (cjk as f64) + ((total.saturating_sub(cjk)) as f64) / 4.0
}

pub(super) fn too_long(text: &str, translated: &str) -> bool {
    tokens(translated) > 3.0 * tokens(text) + LONGER_BY_TOKENS
}

pub(super) fn handed_back(text: &str, translated: &str) -> bool {
    translated == text.trim() && prose_re().is_match(text) && !pdf_ops::is_codeish(text)
}

pub(super) fn unfence(reply: &str) -> &str {
    let mut s = reply.trim();
    if let Some(rest) = s.strip_prefix("<json>") {
        s = rest.trim_start();
    } else if let Some(rest) = s.strip_prefix("```json") {
        s = rest.trim_start();
    } else if let Some(rest) = s.strip_prefix("```") {
        s = rest.trim_start();
    }
    if let Some(rest) = s.strip_suffix("</json>") {
        s = rest.trim_end();
    } else if let Some(rest) = s.strip_suffix("```") {
        s = rest.trim_end();
    }
    s
}

/// Restores a leading bullet, list number, or section number dropped by the translation model.
pub(super) fn keep_number(text: &str, translated: &str) -> String {
    let bare_src = style_tag_re().replace_all(text, "");
    let bare_out = style_tag_re().replace_all(translated, "");

    if let Some(caps) = leading_bullet_re().captures(&bare_src) {
        let bullet = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        let first_out = bare_out.trim_start().chars().next();
        let kept = match first_out {
            None => true,
            Some(ch) => bullet.contains(ch) || matches!(ch, '·' | '・' | '‧'),
        };
        return if kept {
            translated.to_string()
        } else {
            format!("{bullet} {translated}")
        };
    }

    let number = leading_number_list_re()
        .captures(&bare_src)
        .or_else(|| leading_number_section_re().captures(&bare_src))
        .and_then(|caps| caps.get(1))
        .map(|m| m.as_str());

    let Some(number) = number else {
        return translated.to_string();
    };

    let core = number.trim_matches(|c| matches!(c, '(' | ')' | '.'));
    if bare_starts_with_number(&bare_out, core) {
        translated.to_string()
    } else {
        format!("{number} {translated}")
    }
}

pub(super) fn bare_starts_with_number(bare: &str, core: &str) -> bool {
    let s = bare.trim_start();
    let s = s
        .strip_prefix('(')
        .or_else(|| s.strip_prefix('（'))
        .unwrap_or(s);
    let Some(rest) = s.strip_prefix(core) else {
        return false;
    };
    !rest
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_digit() || ('０'..='９').contains(&c))
}

pub(super) fn translator_lang(translator: &dyn TranslatorBackend) -> &str {
    let raw = translator.lang_out().trim();
    if raw.is_empty() { "zh-CN" } else { raw }
}

