//! [INPUT]: depends on `serde_json` and `crate::engine::translator::TranslatorBackend`
//! [OUTPUT]: exports `CONTEXT_CHARS`, `MAX_ITEMS`, `Item`, `unfence`, and `review`
//! [POS]: quality-gate LLM reviewer deciding whether untranslated English suspects (code, names, formulas) should be kept as-is, replacing `engine-bridge/pdf2zh_bridge/review.py`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::{BTreeMap, HashMap};

use serde_json::{Value, json};

use crate::engine::translator::TranslatorBackend;

// ============================================================================
// Constants & Types
// ============================================================================

/// Maximum characters of source-page text supplied as context per page.
pub const CONTEXT_CHARS: usize = 400;

/// Maximum number of quality-gate suspects to review; above this, the job failed broadly
/// and the gate's verdict stands without asking the model.
pub const MAX_ITEMS: usize = 60;

const REVIEW_PROMPT: &str = concat!(
    "You review a PDF translated from English into LANG. Each item below is English text ",
    "the translation left as it is: a whole page (\"page\"), a line (\"line\"), or a label in a picture ",
    "(\"picture\"). Decide for each whether a reader of the LANG translation is fine with it in English.\n\n",
    "\"keep\": code, commands, formulas, identifiers, file names, numbers and units, names of people, ",
    "products, models or datasets, citations, or a page made of these.\n",
    "\"translate\": prose, a heading, or a label a reader would want in LANG.\n\n",
    "\"context\" has the start of each item's source page, to understand the items by.\n",
    "Reply with only a JSON array, one object per item:\n",
    "[{\"id\": 0, \"verdict\": \"keep\", \"reason\": \"SAS code and its comment\"}]\n",
    "\"reason\" has at most 12 words.\n\n",
);

/// One quality-gate suspect item sent to the translation model for review.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub page: usize,
    /// `"page"`, `"line"`, or `"picture"`.
    pub kind: String,
    pub text: String,
}

// ============================================================================
// Fence Stripping & Review Execution
// ============================================================================

/// Strips optional leading/trailing markdown code fences (```` ```json ```` / ```` ``` ````)
/// or `<json>...</json>` wrappers that LLMs occasionally emit around JSON payloads,
/// matching `own_engine.py::_unfence`.
pub fn unfence(reply: &str) -> &str {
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

/// Asks `translator` which suspect `items` are acceptable to keep in English.
///
/// Returns `{item_index: reason}` for items whose verdict is `"keep"`.
/// Returns an empty map when `items` is empty, the translator does not support prompts,
/// the request fails, or the reply cannot be parsed as JSON.
pub fn review(
    translator: &dyn TranslatorBackend,
    items: &[Item],
    context: &HashMap<usize, String>,
    ignore_cache: bool,
) -> HashMap<usize, String> {
    if items.is_empty() || !translator.supports_prompt() {
        return HashMap::new();
    }

    let lang = {
        let raw = translator.lang_out().trim();
        if raw.is_empty() { "zh-CN" } else { raw }
    };

    let item_entries: Vec<Value> = items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            json!({
                "id": index,
                "kind": item.kind,
                "page": item.page,
                "text": item.text,
            })
        })
        .collect();

    // Sort context keys by page number for deterministic prompt & SQLite cache keys.
    let mut ctx_map: BTreeMap<usize, &str> = BTreeMap::new();
    for (&page, text) in context {
        ctx_map.insert(page, text.as_str());
    }
    let mut ctx_json = serde_json::Map::with_capacity(ctx_map.len());
    for (page, text) in ctx_map {
        let clipped: String = text.chars().take(CONTEXT_CHARS).collect();
        ctx_json.insert(page.to_string(), Value::String(clipped));
    }

    let payload = json!({
        "items": item_entries,
        "context": Value::Object(ctx_json),
    });

    let payload_str = dumps_py_unescaped(&payload);
    let prompt = format!("{}{}", REVIEW_PROMPT.replace("LANG", lang), payload_str);

    match translator.llm_translate_fast(&prompt, ignore_cache, true) {
        Ok(reply) => parse_cleared(&reply, items.len()),
        Err(err) => {
            eprintln!("WARNING model review failed ({err}); keeping gate verdict");
            HashMap::new()
        }
    }
}

/// Formats JSON with Python's default separators (`", "`, `": "`) and `ensure_ascii=False`
/// so review prompts match `review.py`'s SQLite cache entries byte-for-byte.
fn dumps_py_unescaped(value: &Value) -> String {
    let mut out = String::new();
    write_py_unescaped(value, &mut out);
    out
}

fn write_py_unescaped(value: &Value, out: &mut String) {
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {
            if let Ok(s) = serde_json::to_string(value) {
                out.push_str(&s);
            }
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_unescaped(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                if let Ok(ks) = serde_json::to_string(k) {
                    out.push_str(&ks);
                }
                out.push_str(": ");
                write_py_unescaped(v, out);
            }
            out.push('}');
        }
    }
}

fn parse_cleared(reply: &str, count: usize) -> HashMap<usize, String> {
    let Ok(data) = serde_json::from_str::<Value>(unfence(reply)) else {
        return HashMap::new();
    };

    let entries: Vec<&Value> = match &data {
        Value::Array(arr) => arr.iter().collect(),
        Value::Object(map) => {
            // Under JSON mode, models wrap the array inside an object under some arbitrary key.
            let lists: Vec<&Vec<Value>> = map.values().filter_map(Value::as_array).collect();
            if lists.len() == 1 {
                lists[0].iter().collect()
            } else {
                vec![&data]
            }
        }
        _ => return HashMap::new(),
    };

    let mut cleared = HashMap::new();
    for entry in entries {
        let Some(obj) = entry.as_object() else {
            continue;
        };
        let Some(index) = parse_item_id(obj.get("id")) else {
            continue;
        };
        if index >= count {
            continue;
        }
        let is_keep = obj
            .get("verdict")
            .and_then(Value::as_str)
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("keep"));
        if !is_keep {
            continue;
        }
        let reason = match obj.get("reason") {
            Some(Value::String(s)) => s.trim().to_string(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string().trim().to_string(),
        };
        cleared.insert(index, reason);
    }

    cleared
}

fn parse_item_id(value: Option<&Value>) -> Option<usize> {
    match value? {
        Value::Number(n) => n.as_u64().and_then(|u| usize::try_from(u).ok()),
        Value::String(s) => {
            if !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()) {
                s.parse::<usize>().ok()
            } else {
                None
            }
        }
        _ => None,
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use crate::engine::errors::EngineError;
    use crate::engine::translator::{ResponseHook, TokenUsage};

    struct MockTranslator {
        lang: String,
        prompt_ok: bool,
        reply: Result<String, EngineError>,
        seen_prompts: Mutex<Vec<(String, bool, bool)>>,
    }

    impl MockTranslator {
        fn ok(reply: &str) -> Self {
            Self {
                lang: "zh-CN".to_string(),
                prompt_ok: true,
                reply: Ok(reply.to_string()),
                seen_prompts: Mutex::new(Vec::new()),
            }
        }

        fn failing() -> Self {
            Self {
                lang: "zh-CN".to_string(),
                prompt_ok: true,
                reply: Err(EngineError::new("APIError", "boom")),
                seen_prompts: Mutex::new(Vec::new()),
            }
        }

        fn no_prompt() -> Self {
            Self {
                lang: "zh-CN".to_string(),
                prompt_ok: false,
                reply: Ok("[]".to_string()),
                seen_prompts: Mutex::new(Vec::new()),
            }
        }
    }

    impl TranslatorBackend for MockTranslator {
        fn lang_out(&self) -> &str {
            &self.lang
        }
        fn supports_prompt(&self) -> bool {
            self.prompt_ok
        }
        fn set_max_qps(&self, _qps: u32) {}
        fn set_response_hook(&self, _hook: ResponseHook) {}
        fn token_usage(&self) -> TokenUsage {
            TokenUsage::default()
        }
        fn translate(&self, _text: &str, _ignore_cache: bool) -> Result<String, EngineError> {
            unimplemented!()
        }
        fn llm_translate(
            &self,
            prompt: &str,
            ignore_cache: bool,
            request_json_mode: bool,
        ) -> Result<String, EngineError> {
            self.seen_prompts.lock().unwrap().push((
                prompt.to_string(),
                ignore_cache,
                request_json_mode,
            ));
            self.reply.clone()
        }
    }

    fn sample_items() -> Vec<Item> {
        vec![
            Item {
                page: 54,
                kind: "page".to_string(),
                text: "PROC GLM DATA=test; RUN;".to_string(),
            },
            Item {
                page: 55,
                kind: "line".to_string(),
                text: "This paragraph should be translated.".to_string(),
            },
            Item {
                page: 56,
                kind: "picture".to_string(),
                text: "Gemini 3 Flash".to_string(),
            },
        ]
    }

    #[test]
    fn parses_keep_and_translate_verdicts_with_fenced_json() {
        let mock = MockTranslator::ok(
            "```json\n[\n  {\"id\": 0, \"verdict\": \"keep\", \"reason\": \"  SAS code block  \"},\n  {\"id\": 1, \"verdict\": \"translate\", \"reason\": \"English prose\"},\n  {\"id\": \"2\", \"verdict\": \"KEEP\", \"reason\": \"model name\"},\n  {\"id\": 99, \"verdict\": \"keep\", \"reason\": \"out of range\"},\n  {\"id\": -1, \"verdict\": \"keep\", \"reason\": \"negative\"}\n]\n```",
        );
        let mut ctx = HashMap::new();
        ctx.insert(54, "中".repeat(500));

        let cleared = review(&mock, &sample_items(), &ctx, true);
        assert_eq!(cleared.len(), 2);
        assert_eq!(cleared.get(&0).map(String::as_str), Some("SAS code block"));
        assert_eq!(cleared.get(&2).map(String::as_str), Some("model name"));
        assert!(!cleared.contains_key(&1));

        let calls = mock.seen_prompts.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].1); // ignore_cache forwarded
        assert!(calls[0].2); // request_json_mode = true
        assert!(calls[0].0.contains("translated from English into zh-CN"));
        // Context truncated to CONTEXT_CHARS (400 CJK chars, not 500)
        assert!(calls[0].0.contains(&"中".repeat(CONTEXT_CHARS)));
        assert!(!calls[0].0.contains(&"中".repeat(CONTEXT_CHARS + 1)));
    }

    #[test]
    fn unwraps_json_mode_object_and_xml_json_fence() {
        let mock = MockTranslator::ok(
            "<json>{\"items\": [{\"id\": 0, \"verdict\": \"keep\", \"reason\": \"code\"}]}</json>",
        );
        let cleared = review(&mock, &sample_items(), &HashMap::new(), false);
        assert_eq!(cleared.get(&0).map(String::as_str), Some("code"));
        assert_eq!(cleared.len(), 1);

        // Single verdict object directly (no enclosing array)
        let mock_single =
            MockTranslator::ok(r#"{"id": 2, "verdict": "keep", "reason": "proper noun"}"#);
        let cleared2 = review(&mock_single, &sample_items(), &HashMap::new(), false);
        assert_eq!(cleared2.get(&2).map(String::as_str), Some("proper noun"));
    }

    #[test]
    fn handles_malformed_json_backend_error_and_non_prompt_translator() {
        let bad_json = MockTranslator::ok("not json at all {{{");
        assert!(review(&bad_json, &sample_items(), &HashMap::new(), false).is_empty());

        let failing = MockTranslator::failing();
        assert!(review(&failing, &sample_items(), &HashMap::new(), false).is_empty());

        let no_prompt = MockTranslator::no_prompt();
        assert!(review(&no_prompt, &sample_items(), &HashMap::new(), false).is_empty());
        assert!(no_prompt.seen_prompts.lock().unwrap().is_empty());

        // Empty items never invokes translator
        let ok = MockTranslator::ok("[]");
        assert!(review(&ok, &[], &HashMap::new(), false).is_empty());
        assert!(ok.seen_prompts.lock().unwrap().is_empty());
    }
}
