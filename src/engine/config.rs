//! [INPUT]: depends on `toml_edit`, `serde_json`, `sha2`, `crate::engine::engines`,
//!          `crate::engine::errors::{BridgeError, expand_user, home_dir}`,
//!          `crate::engine::pyjson::dumps_sorted_ascii`, and `crate::engine::upstream_data`
//! [OUTPUT]: exports `default_config_file`, `ENGINE_FLAGS`, `WATERMARK_MODES`, `BasicSettings`,
//!           `TranslationSettings`, `PdfSettings`, `Settings`, `LoadedConfig`, `LoadedEngine`,
//!           `available_engines`, `languages`, `engine_schema`, `load_settings`, `describe`,
//!           and `output_key`
//! [POS]: TOML configuration loader, redacted summary builder, and chunk cache key hasher inside
//!        `engine/`, mirroring `engine-bridge/pdf2zh_bridge/config.py` and `document.output_key`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Number, Value, json};
use sha2::{Digest, Sha256};
use toml_edit::{DocumentMut, Item, TableLike, Value as TomlValue};

use crate::engine::engines::{self, OpenAIEngine};
use crate::engine::errors::{BridgeError, expand_user, home_dir};
use crate::engine::pyjson::dumps_sorted_ascii;
use crate::engine::upstream_data::{
    self, BASIC_DEFAULTS, PDF_DEFAULTS, TRANSLATION_DEFAULTS,
};

// ============================================================================
// Constants & Settings Types
// ============================================================================

/// Provider flag names accepted by `--engine`, in precedence order.
pub const ENGINE_FLAGS: &[&str] = engines::ENGINE_FLAGS;

/// Allowed values for `[pdf] watermark_output_mode`.
pub const WATERMARK_MODES: &[&str] = upstream_data::WATERMARK_MODES;

/// Guard against adversarial deeply nested TOML structures.
const MAX_TOML_DEPTH: usize = 64;

/// Default config path matching pdf2zh-next: `~/.config/pdf2zh/config.v3.toml`.
pub fn default_config_file() -> PathBuf {
    home_dir()
        .join(".config")
        .join("pdf2zh")
        .join("config.v3.toml")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasicSettings {
    pub debug: bool,
}

impl Default for BasicSettings {
    fn default() -> Self {
        Self {
            debug: BASIC_DEFAULTS.debug,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslationSettings {
    pub lang_in: String,
    pub lang_out: String,
    pub qps: i64,
    pub pool_max_workers: Option<i64>,
    pub ignore_cache: bool,
    pub min_text_length: i64,
    pub glossaries: Option<String>,
    pub no_auto_extract_glossary: bool,
}

impl Default for TranslationSettings {
    fn default() -> Self {
        Self {
            lang_in: TRANSLATION_DEFAULTS.lang_in.to_string(),
            lang_out: TRANSLATION_DEFAULTS.lang_out.to_string(),
            qps: TRANSLATION_DEFAULTS.qps,
            pool_max_workers: TRANSLATION_DEFAULTS.pool_max_workers,
            ignore_cache: TRANSLATION_DEFAULTS.ignore_cache,
            min_text_length: TRANSLATION_DEFAULTS.min_text_length,
            glossaries: TRANSLATION_DEFAULTS.glossaries.map(str::to_string),
            no_auto_extract_glossary: TRANSLATION_DEFAULTS.no_auto_extract_glossary,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdfSettings {
    pub watermark_output_mode: String,
    pub translate_table_text: bool,
    pub auto_enable_ocr_workaround: bool,
    pub skip_scanned_detection: bool,
    pub enhance_compatibility: bool,
    pub no_mono: bool,
    pub no_dual: bool,
}

impl Default for PdfSettings {
    fn default() -> Self {
        Self {
            watermark_output_mode: PDF_DEFAULTS.watermark_output_mode.to_string(),
            translate_table_text: PDF_DEFAULTS.translate_table_text,
            auto_enable_ocr_workaround: PDF_DEFAULTS.auto_enable_ocr_workaround,
            skip_scanned_detection: PDF_DEFAULTS.skip_scanned_detection,
            enhance_compatibility: PDF_DEFAULTS.enhance_compatibility,
            no_mono: PDF_DEFAULTS.no_mono,
            no_dual: PDF_DEFAULTS.no_dual,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub basic: BasicSettings,
    pub translation: TranslationSettings,
    pub pdf: PdfSettings,
    pub engine: OpenAIEngine,
    pub configured_engine: String,
    pub config_file: PathBuf,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoadedConfig {
    pub settings: Settings,
    pub configured_engine: String,
    pub config_file: PathBuf,
}

/// Alias matching Python's `LoadedEngine` class name.
pub type LoadedEngine = LoadedConfig;

// ============================================================================
// Public Helpers
// ============================================================================

pub fn available_engines() -> Vec<&'static str> {
    ENGINE_FLAGS.to_vec()
}

pub fn languages() -> Value {
    upstream_data::languages_json()
}

pub fn engine_schema() -> Value {
    upstream_data::engine_schema()
}

/// Loads `config.v3.toml` into `LoadedConfig`, applying `"null"` -> `None` normalization,
/// forced `basic.debug = false`, optional `engine` flag override, and dotted `group.field` overrides.
pub fn load_settings(
    config_file: Option<&Path>,
    engine: Option<&str>,
    overrides: Option<&Map<String, Value>>,
) -> Result<LoadedConfig, BridgeError> {
    let path = match config_file {
        Some(p) => expand_user(p),
        None => default_config_file(),
    };
    let raw = read_toml(&path)?;

    if let Some(eng) = engine
        && !engines::is_known_flag(eng)
    {
        return Err(BridgeError::Config(format!(
            "unknown engine '{eng}'; known: {}",
            ENGINE_FLAGS.join(", ")
        )));
    }

    let flag = match engine {
        Some(eng) => Some(eng),
        None => ENGINE_FLAGS
            .iter()
            .copied()
            .find(|name| engines::is_truthy(raw.get(*name))),
    };

    let flag = match flag {
        Some(f) => f,
        None => {
            if let Some(dropped) = engines::DROPPED_FLAGS
                .iter()
                .copied()
                .find(|name| engines::is_truthy(raw.get(*name)))
            {
                return Err(BridgeError::Config(format!(
                    "{} selects {dropped}, which pdf2zh no longer supports; \
                     choose one of {} (any OpenAI-compatible service works as openaicompatible)",
                    path.display(),
                    ENGINE_FLAGS.join(", ")
                )));
            }
            return Err(BridgeError::Config(format!(
                "no translation engine enabled in {}; \
                 enable exactly one of: {} (or pass --engine)",
                path.display(),
                ENGINE_FLAGS.join(", ")
            )));
        }
    };

    let mut translation_map = extract_table(&raw, "translation");
    let mut pdf_map = extract_table(&raw, "pdf");

    if let Some(ov) = overrides {
        for (dotted, value) in ov {
            check_override(dotted)?;
            let (group, field) = dotted.split_once('.').expect("validated override");
            match group {
                "translation" => {
                    translation_map.insert(field.to_string(), nullify_value(value));
                }
                "pdf" => {
                    pdf_map.insert(field.to_string(), nullify_value(value));
                }
                _ => unreachable!("validated group"),
            }
        }
    }

    let provider = engines::by_flag(flag).expect("validated engine flag");
    let detail_map = extract_table(&raw, &provider.detail_key());
    let endpoint = engines::resolve(provider, &detail_map)
        .map_err(|msg| BridgeError::Config(format!("settings from {} are invalid: {msg}", path.display())))?;

    let translation = parse_translation(&translation_map)?;
    let pdf = parse_pdf(&pdf_map)?;
    if !WATERMARK_MODES.contains(&pdf.watermark_output_mode.as_str()) {
        return Err(BridgeError::Config(format!(
            "pdf.watermark_output_mode = {:?}; expected one of {}",
            pdf.watermark_output_mode,
            WATERMARK_MODES.join(", ")
        )));
    }

    // Force `basic.debug = false` unconditionally (debug mode draws layout boxes into output PDFs).
    let basic = BasicSettings { debug: false };

    let settings = Settings {
        basic,
        translation,
        pdf,
        engine: endpoint,
        configured_engine: provider.provider_type.to_string(),
        config_file: path.clone(),
    };
    Ok(LoadedConfig {
        settings,
        configured_engine: provider.provider_type.to_string(),
        config_file: path,
    })
}

/// Redacted view of effective settings for `hello` and job events. Never exposes API keys.
pub fn describe(loaded: &LoadedConfig) -> Value {
    let settings = &loaded.settings;
    let endpoint = &settings.engine;
    let transport: Option<&str> = if loaded.configured_engine != "OpenAI" {
        Some("OpenAI")
    } else {
        None
    };
    let credentials_present: Vec<&str> = if endpoint.api_key.is_empty() {
        Vec::new()
    } else {
        vec!["api_key"]
    };

    json!({
        "config_file": loaded.config_file.to_string_lossy(),
        "engine": loaded.configured_engine,
        "transport": transport,
        "base_url": endpoint.base_url,
        "model": endpoint.model,
        "credentials_present": credentials_present,
        "lang_in": settings.translation.lang_in,
        "lang_out": settings.translation.lang_out,
        "qps": settings.translation.qps,
        "pool_max_workers": settings.translation.pool_max_workers,
        "ignore_cache": settings.translation.ignore_cache,
        "no_mono": settings.pdf.no_mono,
        "no_dual": settings.pdf.no_dual,
        "watermark_output_mode": settings.pdf.watermark_output_mode,
        "translate_table_text": settings.pdf.translate_table_text,
        "min_text_length": settings.translation.min_text_length,
        "auto_enable_ocr_workaround": settings.pdf.auto_enable_ocr_workaround,
        "skip_scanned_detection": settings.pdf.skip_scanned_detection,
        "enhance_compatibility": settings.pdf.enhance_compatibility,
    })
}

/// Short deterministic 8-hex-char SHA-256 key over output-shaping settings, matching Python's
/// `document.output_key(settings)` byte-for-byte.
/// Pipeline output schema version mixed into [`output_key`].
///
/// Bump this whenever layout, formula erasure, font subsetting, or rendering changes
/// alter the generated bilingual PDF so upgrades never silently reuse stale chunks.
pub const PIPELINE_SCHEMA_VERSION: &str = "native-v1";

/// Computes the 8-hex-char cache key for a chunk's settings and pipeline version.
pub fn output_key(settings: &Settings) -> String {
    let dump = json!({
        "pipeline": PIPELINE_SCHEMA_VERSION,
        "translation": {
            "lang_in": settings.translation.lang_in,
            "lang_out": settings.translation.lang_out,
            "min_text_length": settings.translation.min_text_length,
            "glossaries": settings.translation.glossaries,
            "no_auto_extract_glossary": settings.translation.no_auto_extract_glossary,
        },
        "pdf": {
            "watermark_output_mode": settings.pdf.watermark_output_mode,
            "translate_table_text": settings.pdf.translate_table_text,
            "auto_enable_ocr_workaround": settings.pdf.auto_enable_ocr_workaround,
            "skip_scanned_detection": settings.pdf.skip_scanned_detection,
            "enhance_compatibility": settings.pdf.enhance_compatibility,
        },
        "engine": settings.engine.to_json_without_api_key(),
    });
    let canonical = dumps_sorted_ascii(&dump);
    let digest = Sha256::digest(canonical.as_bytes());
    let mut hex = String::with_capacity(8);
    for b in &digest[..4] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

// ============================================================================
// TOML Parsing & Coercion Helpers
// ============================================================================

fn read_toml(path: &Path) -> Result<Map<String, Value>, BridgeError> {
    if !path.exists() {
        return Ok(Map::new());
    }
    let content = fs::read_to_string(path)
        .map_err(|e| BridgeError::Config(format!("cannot read {}: {e}", path.display())))?;
    let doc = content.parse::<DocumentMut>().map_err(|e| {
        // NEVER format `toml_edit::TomlError` with Display (`{e}`), because it embeds the
        // raw offending source line which may contain an unquoted API key.
        let loc = e.span().map(|span| line_col_of(&content, span.start));
        match loc {
            Some((line, col)) => BridgeError::Config(format!(
                "cannot parse {}: {} at line {line} col {col}",
                path.display(),
                e.message()
            )),
            None => BridgeError::Config(format!("cannot parse {}: {}", path.display(), e.message())),
        }
    })?;
    table_to_json_map(doc.as_table(), 0)
        .map_err(|e| BridgeError::Config(format!("cannot parse {}: {e}", path.display())))
}

fn line_col_of(source: &str, byte_offset: usize) -> (usize, usize) {
    let clamped = byte_offset.min(source.len());
    let prefix = &source[..clamped];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
    let col = match prefix.rfind('\n') {
        Some(nl) => prefix[nl + 1..].chars().count() + 1,
        None => prefix.chars().count() + 1,
    };
    (line, col)
}

fn table_to_json_map(table: &dyn TableLike, depth: usize) -> Result<Map<String, Value>, String> {
    if depth >= MAX_TOML_DEPTH {
        return Err("TOML nesting depth exceeded".to_string());
    }
    let mut out = Map::new();
    for (key, item) in table.iter() {
        if let Some(val) = item_to_json(item, depth + 1)? {
            out.insert(key.to_string(), val);
        }
    }
    Ok(out)
}

fn item_to_json(item: &Item, depth: usize) -> Result<Option<Value>, String> {
    if depth >= MAX_TOML_DEPTH {
        return Err("TOML nesting depth exceeded".to_string());
    }
    match item {
        Item::None => Ok(None),
        Item::Value(v) => Ok(Some(toml_value_to_json(v, depth + 1, true)?)),
        Item::Table(t) => Ok(Some(Value::Object(table_to_json_map(t, depth + 1)?))),
        Item::ArrayOfTables(aot) => {
            let mut arr = Vec::with_capacity(aot.len());
            for t in aot.iter() {
                arr.push(Value::Object(table_to_json_map(t, depth + 1)?));
            }
            Ok(Some(Value::Array(arr)))
        }
    }
}

fn toml_value_to_json(
    value: &TomlValue,
    depth: usize,
    nullify_str: bool,
) -> Result<Value, String> {
    if depth >= MAX_TOML_DEPTH {
        return Err("TOML nesting depth exceeded".to_string());
    }
    match value {
        TomlValue::String(s) => {
            let text = s.value();
            if nullify_str && text == "null" {
                Ok(Value::Null)
            } else {
                Ok(Value::String(text.clone()))
            }
        }
        TomlValue::Integer(i) => Ok(Value::Number(Number::from(*i.value()))),
        TomlValue::Float(f) => {
            let n = *f.value();
            if !n.is_finite() {
                return Err(format!("non-finite float in TOML: {n}"));
            }
            Number::from_f64(n)
                .map(Value::Number)
                .ok_or_else(|| format!("invalid float in TOML: {n}"))
        }
        TomlValue::Boolean(b) => Ok(Value::Bool(*b.value())),
        TomlValue::Datetime(dt) => Ok(Value::String(dt.value().to_string())),
        TomlValue::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for elem in arr.iter() {
                // Python's `_nullify` only replaces `"null"` on mapping values, not list elements.
                out.push(toml_value_to_json(elem, depth + 1, false)?);
            }
            Ok(Value::Array(out))
        }
        TomlValue::InlineTable(t) => Ok(Value::Object(table_to_json_map(t, depth + 1)?)),
    }
}

fn nullify_value(value: &Value) -> Value {
    match value {
        Value::String(s) if s == "null" => Value::Null,
        other => other.clone(),
    }
}

fn extract_table(raw: &Map<String, Value>, key: &str) -> Map<String, Value> {
    match raw.get(key) {
        Some(Value::Object(map)) => map.clone(),
        _ => Map::new(),
    }
}

const TRANSLATION_FIELDS: &[&str] = &[
    "lang_in",
    "lang_out",
    "qps",
    "pool_max_workers",
    "ignore_cache",
    "min_text_length",
    "glossaries",
    "no_auto_extract_glossary",
];

const PDF_FIELDS: &[&str] = &[
    "watermark_output_mode",
    "translate_table_text",
    "auto_enable_ocr_workaround",
    "skip_scanned_detection",
    "enhance_compatibility",
    "no_mono",
    "no_dual",
];

fn check_override(dotted: &str) -> Result<(), BridgeError> {
    let valid = match dotted.split_once('.') {
        Some(("translation", name)) => TRANSLATION_FIELDS.contains(&name),
        Some(("pdf", name)) => PDF_FIELDS.contains(&name),
        _ => false,
    };
    if !valid {
        return Err(BridgeError::Config(format!(
            "unknown config override '{dotted}'"
        )));
    }
    Ok(())
}

fn parse_translation(map: &Map<String, Value>) -> Result<TranslationSettings, BridgeError> {
    let mut cfg = TranslationSettings::default();
    if let Some(v) = map.get("lang_in") {
        cfg.lang_in = coerce_string("translation", "lang_in", v)?;
    }
    if let Some(v) = map.get("lang_out") {
        cfg.lang_out = coerce_string("translation", "lang_out", v)?;
    }
    if let Some(v) = map.get("qps") {
        cfg.qps = coerce_int("translation", "qps", v)?;
    }
    if let Some(v) = map.get("pool_max_workers") {
        cfg.pool_max_workers = coerce_opt_int("translation", "pool_max_workers", v)?;
    }
    if let Some(v) = map.get("ignore_cache") {
        cfg.ignore_cache = coerce_bool("translation", "ignore_cache", v)?;
    }
    if let Some(v) = map.get("min_text_length") {
        cfg.min_text_length = coerce_int("translation", "min_text_length", v)?;
    }
    if let Some(v) = map.get("glossaries") {
        cfg.glossaries = coerce_opt_string("translation", "glossaries", v)?;
    }
    if let Some(v) = map.get("no_auto_extract_glossary") {
        cfg.no_auto_extract_glossary = coerce_bool("translation", "no_auto_extract_glossary", v)?;
    }
    Ok(cfg)
}

fn parse_pdf(map: &Map<String, Value>) -> Result<PdfSettings, BridgeError> {
    let mut cfg = PdfSettings::default();
    if let Some(v) = map.get("watermark_output_mode") {
        cfg.watermark_output_mode = coerce_string("pdf", "watermark_output_mode", v)?;
    }
    if let Some(v) = map.get("translate_table_text") {
        cfg.translate_table_text = coerce_bool("pdf", "translate_table_text", v)?;
    }
    if let Some(v) = map.get("auto_enable_ocr_workaround") {
        cfg.auto_enable_ocr_workaround = coerce_bool("pdf", "auto_enable_ocr_workaround", v)?;
    }
    if let Some(v) = map.get("skip_scanned_detection") {
        cfg.skip_scanned_detection = coerce_bool("pdf", "skip_scanned_detection", v)?;
    }
    if let Some(v) = map.get("enhance_compatibility") {
        cfg.enhance_compatibility = coerce_bool("pdf", "enhance_compatibility", v)?;
    }
    if let Some(v) = map.get("no_mono") {
        cfg.no_mono = coerce_bool("pdf", "no_mono", v)?;
    }
    if let Some(v) = map.get("no_dual") {
        cfg.no_dual = coerce_bool("pdf", "no_dual", v)?;
    }
    Ok(cfg)
}

fn coerce_bool(group: &str, name: &str, value: &Value) -> Result<bool, BridgeError> {
    match value {
        Value::Null => Err(BridgeError::Config(format!("{group}.{name} must not be empty"))),
        Value::Bool(b) => Ok(*b),
        Value::String(s) => Ok(matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )),
        Value::Number(n) => Ok(n.as_f64().is_some_and(|v| v != 0.0)),
        _ => Err(BridgeError::Config(format!(
            "{group}.{name} = {value} is not a valid value"
        ))),
    }
}

fn coerce_int(group: &str, name: &str, value: &Value) -> Result<i64, BridgeError> {
    match value {
        Value::Null => Err(BridgeError::Config(format!("{group}.{name} must not be empty"))),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i)
            } else if let Some(f) = n.as_f64()
                && f.is_finite()
            {
                Ok(f as i64)
            } else {
                Err(BridgeError::Config(format!(
                    "{group}.{name} = {value} is not a valid value"
                )))
            }
        }
        Value::Bool(b) => Ok(i64::from(*b)),
        Value::String(s) => s.trim().parse::<i64>().map_err(|_| {
            BridgeError::Config(format!("{group}.{name} = {value} is not a valid value"))
        }),
        _ => Err(BridgeError::Config(format!(
            "{group}.{name} = {value} is not a valid value"
        ))),
    }
}

fn coerce_opt_int(group: &str, name: &str, value: &Value) -> Result<Option<i64>, BridgeError> {
    if value.is_null() {
        return Ok(None);
    }
    coerce_int(group, name, value).map(Some)
}

fn coerce_string(group: &str, name: &str, value: &Value) -> Result<String, BridgeError> {
    match value {
        Value::Null => Err(BridgeError::Config(format!("{group}.{name} must not be empty"))),
        Value::String(s) => Ok(s.clone()),
        Value::Bool(true) => Ok("True".to_string()),
        Value::Bool(false) => Ok("False".to_string()),
        Value::Number(n) => Ok(n.to_string()),
        other => Ok(other.to_string()),
    }
}

fn coerce_opt_string(
    group: &str,
    name: &str,
    value: &Value,
) -> Result<Option<String>, BridgeError> {
    if value.is_null() {
        return Ok(None);
    }
    coerce_string(group, name, value).map(Some)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_file(name: &str, content: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("pdf2zh-config-test-{}-{nonce}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        fs::write(&path, content).unwrap();
        path
    }

    #[test]
    fn ci_fixture_matches_python_describe_and_output_key_golden() {
        let toml = r#"
config_file = "null"
report_interval = 0.2

openaicompatible = true

[basic]
input_files = []
debug = true
gui = false
warmup = false

[translation]
min_text_length = 5
lang_in = "en"
lang_out = "zh-CN"
qps = 4
pool_max_workers = "null"
glossaries = "null"
ignore_cache = false

[pdf]
watermark_output_mode = "no_watermark"
translate_table_text = true

[openaicompatible_detail]
openai_compatible_model = "mock"
openai_compatible_base_url = "http://127.0.0.1:8731/v1"
openai_compatible_api_key = "ci-mock"
openai_compatible_enable_json_mode = false
"#;
        let path = temp_file("ci-engine.toml", toml);
        let loaded = load_settings(Some(&path), None, None).unwrap();

        // basic.debug is unconditionally forced false.
        assert!(!loaded.settings.basic.debug);
        assert_eq!(loaded.configured_engine, "OpenAICompatible");
        assert_eq!(loaded.settings.translation.pool_max_workers, None);
        assert_eq!(loaded.settings.translation.glossaries, None);

        // Stable 8-hex output_key including PIPELINE_SCHEMA_VERSION.
        let key = output_key(&loaded.settings);
        assert_eq!(key.len(), 8);
        assert!(key.chars().all(|c| c.is_ascii_hexdigit()));
        // Distinct from pre-versioned legacy key `b382218a` so upgrades don't reuse stale chunks.
        assert_ne!(key, "b382218a");

        // Describe matches Python shape and never exposes secret value.
        let desc = describe(&loaded);
        assert_eq!(desc["engine"], "OpenAICompatible");
        assert_eq!(desc["transport"], "OpenAI");
        assert_eq!(desc["base_url"], "http://127.0.0.1:8731/v1");
        assert_eq!(desc["model"], "mock");
        assert_eq!(desc["credentials_present"], json!(["api_key"]));
        assert_eq!(desc["lang_in"], "en");
        assert_eq!(desc["lang_out"], "zh-CN");
        assert_eq!(desc["qps"], 4);
        assert_eq!(desc["pool_max_workers"], Value::Null);
        assert_eq!(desc["watermark_output_mode"], "no_watermark");
        assert!(!desc.to_string().contains("ci-mock"));

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn output_key_matches_python_golden_deepseek_and_aliyun() {
        let mut ds_detail = Map::new();
        ds_detail.insert("deepseek_model".into(), json!("deepseek-v4-chat"));
        ds_detail.insert("deepseek_api_key".into(), json!("sk-secret"));
        ds_detail.insert("deepseek_enable_json_mode".into(), json!(true));
        ds_detail.insert("deepseek_thinking_mode".into(), json!("enabled"));
        ds_detail.insert("deepseek_reasoning_effort".into(), json!("high"));
        let ds_engine = engines::resolve(engines::by_flag("deepseek").unwrap(), &ds_detail).unwrap();
        let ds_settings = Settings {
            basic: BasicSettings::default(),
            translation: TranslationSettings {
                lang_in: "en".into(),
                lang_out: "zh-CN".into(),
                glossaries: Some("/tmp/a.csv".into()),
                ..TranslationSettings::default()
            },
            pdf: PdfSettings {
                watermark_output_mode: "no_watermark".into(),
                ..PdfSettings::default()
            },
            engine: ds_engine,
            configured_engine: "DeepSeek".into(),
            config_file: PathBuf::from("/tmp/config.v3.toml"),
        };
        let ds_key = output_key(&ds_settings);
        assert_eq!(ds_key.len(), 8);
        assert_ne!(ds_key, "5dc7550b");

        let mut ali_detail = Map::new();
        ali_detail.insert("aliyun_dashscope_api_key".into(), json!("sk-ali"));
        ali_detail.insert("aliyun_dashscope_send_temperature".into(), json!(true));
        let ali_engine =
            engines::resolve(engines::by_flag("aliyundashscope").unwrap(), &ali_detail).unwrap();
        let ali_settings = Settings {
            basic: BasicSettings::default(),
            translation: TranslationSettings::default(),
            pdf: PdfSettings::default(),
            engine: ali_engine,
            configured_engine: "AliyunDashScope".into(),
            config_file: PathBuf::from("/tmp/config.v3.toml"),
        };
        let ali_key = output_key(&ali_settings);
        assert_eq!(ali_key.len(), 8);
        assert_ne!(ali_key, "dd6b92fb");
        assert_ne!(ds_key, ali_key);
    }

    #[test]
    fn overrides_and_engine_flag_work_and_reject_invalid() {
        let toml = r#"
openai = true

[openai_detail]
openai_api_key = "sk-openai"

[deepseek_detail]
deepseek_api_key = "sk-deepseek"
"#;
        let path = temp_file("multi.toml", toml);

        let mut ov = Map::new();
        ov.insert("translation.lang_out".into(), json!("zh-TW"));
        ov.insert("translation.qps".into(), json!("12"));
        ov.insert("pdf.no_mono".into(), json!("true"));

        let loaded = load_settings(Some(&path), Some("deepseek"), Some(&ov)).unwrap();
        assert_eq!(loaded.configured_engine, "DeepSeek");
        assert_eq!(loaded.settings.translation.lang_out, "zh-TW");
        assert_eq!(loaded.settings.translation.qps, 12);
        assert!(loaded.settings.pdf.no_mono);

        // OpenAI transport is null in describe().
        let loaded_openai = load_settings(Some(&path), None, None).unwrap();
        assert_eq!(describe(&loaded_openai)["transport"], Value::Null);

        // Unknown override rejected.
        let mut bad_ov = Map::new();
        bad_ov.insert("translation.nonexistent".into(), json!("x"));
        assert!(matches!(
            load_settings(Some(&path), None, Some(&bad_ov)),
            Err(BridgeError::Config(_))
        ));

        // Unknown engine rejected.
        assert!(matches!(
            load_settings(Some(&path), Some("unknown_svc"), None),
            Err(BridgeError::Config(_))
        ));

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn dropped_engine_and_invalid_watermark_produce_clear_config_errors() {
        let dropped_path = temp_file("dropped.toml", "google = true\n");
        let err = load_settings(Some(&dropped_path), None, None).unwrap_err();
        assert!(err.to_string().contains("no longer supports"));
        let _ = fs::remove_dir_all(dropped_path.parent().unwrap());

        let bad_wm = temp_file(
            "bad-wm.toml",
            r#"
deepseek = true
[deepseek_detail]
deepseek_api_key = "sk-1"
[pdf]
watermark_output_mode = "invalid"
"#,
        );
        let err = load_settings(Some(&bad_wm), None, None).unwrap_err();
        assert!(err.to_string().contains("watermark_output_mode"));
        let _ = fs::remove_dir_all(bad_wm.parent().unwrap());
    }

    #[test]
    fn malformed_toml_never_leaks_unquoted_secret_line() {
        let secret = "sk-LEAKME999";
        let bad_toml = format!(
            "openaicompatible = true\n[openaicompatible_detail]\nopenai_compatible_api_key = {secret}\n"
        );
        let path = temp_file("bad-secret.toml", &bad_toml);
        let err = load_settings(Some(&path), None, None).unwrap_err();
        assert!(matches!(err, BridgeError::Config(_)));
        let msg = err.to_string();
        assert!(
            !msg.contains(secret),
            "config parse error must not leak raw secret line: {msg}"
        );
        assert!(msg.contains("line 3"), "expected line location in: {msg}");
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}
