//! [INPUT]: depends on `crate::engine::engines::PROVIDERS` and `serde_json::{Value, json}`
//! [OUTPUT]: exports `LANGUAGES`, `WATERMARK_MODES`, `TRANSLATION_DEFAULTS`, `PDF_DEFAULTS`,
//!           `BASIC_DEFAULTS`, `languages_json`, and `engine_schema`
//! [POS]: static language catalog, configuration defaults, and bridge handshake schema inside `engine/`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use serde_json::{Value, json};

use crate::engine::engines::PROVIDERS;

// ============================================================================
// Supported Languages (ISO 639-1 / BCP-47, alphabetically ordered)
// ============================================================================

/// Standard display name -> BCP-47 language code catalog for translation targets and UI menus.
pub const LANGUAGES: &[(&str, &str)] = &[
    ("Afrikaans", "af"),
    ("Albanian", "sq"),
    ("Amharic", "am"),
    ("Arabic", "ar"),
    ("Armenian", "hy"),
    ("Azerbaijani", "az"),
    ("Basque", "eu"),
    ("Belarusian", "be"),
    ("Bengali", "bn"),
    ("Bosnian", "bs"),
    ("Bulgarian", "bg"),
    ("Burmese", "my"),
    ("Catalan", "ca"),
    ("Chinese (Simplified)", "zh-CN"),
    ("Chinese (Traditional - Hong Kong)", "zh-HK"),
    ("Chinese (Traditional - Taiwan)", "zh-TW"),
    ("Croatian", "hr"),
    ("Czech", "cs"),
    ("Danish", "da"),
    ("Dutch", "nl"),
    ("English", "en"),
    ("Esperanto", "eo"),
    ("Estonian", "et"),
    ("Filipino", "tl"),
    ("Finnish", "fi"),
    ("French", "fr"),
    ("Galician", "gl"),
    ("Georgian", "ka"),
    ("German", "de"),
    ("Greek", "el"),
    ("Gujarati", "gu"),
    ("Haitian Creole", "ht"),
    ("Hausa", "ha"),
    ("Hebrew", "he"),
    ("Hindi", "hi"),
    ("Hungarian", "hu"),
    ("Icelandic", "is"),
    ("Igbo", "ig"),
    ("Indonesian", "id"),
    ("Irish", "ga"),
    ("Italian", "it"),
    ("Japanese", "ja"),
    ("Javanese", "jv"),
    ("Kannada", "kn"),
    ("Kazakh", "kk"),
    ("Khmer", "km"),
    ("Korean", "ko"),
    ("Kurdish", "ku"),
    ("Kyrgyz", "ky"),
    ("Lao", "lo"),
    ("Latin", "la"),
    ("Latvian", "lv"),
    ("Lithuanian", "lt"),
    ("Luxembourgish", "lb"),
    ("Macedonian", "mk"),
    ("Malagasy", "mg"),
    ("Malay", "ms"),
    ("Malayalam", "ml"),
    ("Maltese", "mt"),
    ("Maori", "mi"),
    ("Marathi", "mr"),
    ("Mongolian", "mn"),
    ("Nepali", "ne"),
    ("Norwegian", "no"),
    ("Norwegian Nynorsk", "nn"),
    ("Odia", "or"),
    ("Pashto", "ps"),
    ("Persian", "fa"),
    ("Polish", "pl"),
    ("Portuguese", "pt"),
    ("Portuguese (Brazil)", "pt-BR"),
    ("Punjabi", "pa"),
    ("Romanian", "ro"),
    ("Russian", "ru"),
    ("Samoan", "sm"),
    ("Scottish Gaelic", "gd"),
    ("Serbian", "sr"),
    ("Shona", "sn"),
    ("Sinhala", "si"),
    ("Slovak", "sk"),
    ("Slovenian", "sl"),
    ("Somali", "so"),
    ("Spanish", "es"),
    ("Swahili", "sw"),
    ("Swedish", "sv"),
    ("Tajik", "tg"),
    ("Tamil", "ta"),
    ("Tatar", "tt"),
    ("Telugu", "te"),
    ("Thai", "th"),
    ("Turkish", "tr"),
    ("Turkmen", "tk"),
    ("Ukrainian", "uk"),
    ("Urdu", "ur"),
    ("Uzbek", "uz"),
    ("Vietnamese", "vi"),
    ("Welsh", "cy"),
    ("Xhosa", "xh"),
    ("Yiddish", "yi"),
    ("Yoruba", "yo"),
    ("Zulu", "zu"),
];

// ============================================================================
// Configuration Defaults
// ============================================================================

/// Allowed values of `[pdf] watermark_output_mode`.
pub const WATERMARK_MODES: &[&str] = &["watermarked", "no_watermark", "both"];

/// Default values for the `[basic]` config group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BasicDefaults {
    pub debug: bool,
}

pub const BASIC_DEFAULTS: BasicDefaults = BasicDefaults { debug: false };

/// Default values for the `[translation]` config group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TranslationDefaults {
    pub lang_in: &'static str,
    pub lang_out: &'static str,
    pub qps: i64,
    pub pool_max_workers: Option<i64>,
    pub ignore_cache: bool,
    pub min_text_length: i64,
    pub glossaries: Option<&'static str>,
    pub no_auto_extract_glossary: bool,
}

pub const TRANSLATION_DEFAULTS: TranslationDefaults = TranslationDefaults {
    lang_in: "en",
    lang_out: "zh",
    qps: 4,
    pool_max_workers: None,
    ignore_cache: false,
    min_text_length: 5,
    glossaries: None,
    no_auto_extract_glossary: false,
};

/// Default values for the `[pdf]` config group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdfDefaults {
    pub watermark_output_mode: &'static str,
    pub translate_table_text: bool,
    pub auto_enable_ocr_workaround: bool,
    pub skip_scanned_detection: bool,
    pub enhance_compatibility: bool,
    pub no_mono: bool,
    pub no_dual: bool,
}

pub const PDF_DEFAULTS: PdfDefaults = PdfDefaults {
    watermark_output_mode: "watermarked",
    translate_table_text: true,
    auto_enable_ocr_workaround: false,
    skip_scanned_detection: false,
    enhance_compatibility: false,
    no_mono: false,
    no_dual: false,
};

// ============================================================================
// JSON Payloads for Bridge Handshake (`hello`)
// ============================================================================

const SECRET_SUFFIXES: &[&str] = &["_api_key"];
const PRIMARY_SUFFIXES: &[&str] = &["_model", "_base_url", "_api_key"];

/// Formats `LANGUAGES` as `[{"name": ..., "code": ...}, ...]` for `hello.languages`.
pub fn languages_json() -> Value {
    Value::Array(
        LANGUAGES
            .iter()
            .map(|(name, code)| json!({ "name": name, "code": code }))
            .collect(),
    )
}

/// Builds the `hello.engine_schema` JSON array describing all supported provider forms.
pub fn engine_schema() -> Value {
    Value::Array(
        PROVIDERS
            .iter()
            .map(|provider| {
                let fields: Vec<Value> = provider
                    .fields
                    .iter()
                    .map(|entry| {
                        let secret = SECRET_SUFFIXES.iter().any(|s| entry.name.ends_with(s));
                        let advanced = !PRIMARY_SUFFIXES.iter().any(|s| entry.name.ends_with(s));
                        json!({
                            "name": entry.name,
                            "label": entry.label,
                            "kind": "string",
                            "secret": secret,
                            "default": entry.default,
                            "choices": entry.choices,
                            "advanced": advanced,
                        })
                    })
                    .collect();
                json!({
                    "flag": provider.flag,
                    "type": provider.provider_type,
                    "detail_key": provider.detail_key(),
                    "supports_llm": true,
                    "fields": fields,
                })
            })
            .collect(),
    )
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn languages_are_unique_sorted_and_include_core_targets() {
        assert!(LANGUAGES.len() >= 100);
        let mut seen_codes = HashSet::new();
        for pair in LANGUAGES.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "languages should be alphabetically sorted: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
        }
        for (name, code) in LANGUAGES {
            assert!(!name.is_empty() && !code.is_empty());
            assert!(seen_codes.insert(*code), "duplicate language code: {code}");
        }
        for required in ["en", "zh-CN", "zh-HK", "zh-TW", "ja", "ko", "fr", "de", "es"] {
            assert!(seen_codes.contains(required), "missing required language {required}");
        }
        let arr = languages_json();
        assert_eq!(arr.as_array().unwrap().len(), LANGUAGES.len());
    }

    #[test]
    fn engine_schema_lists_all_providers_with_secret_flags() {
        let schema = engine_schema();
        let arr = schema.as_array().unwrap();
        assert_eq!(arr.len(), PROVIDERS.len());
        assert_eq!(arr[0]["flag"], "openai");
        assert!(arr.iter().any(|p| p["flag"] == "deepseek"));
        for provider in arr {
            let fields = provider["fields"].as_array().unwrap();
            assert!(fields.iter().any(|f| f["secret"] == true));
        }
    }

    #[test]
    fn defaults_are_sensible() {
        assert_eq!(WATERMARK_MODES, &["watermarked", "no_watermark", "both"]);
        assert!(!BASIC_DEFAULTS.debug);
        assert_eq!(TRANSLATION_DEFAULTS.lang_in, "en");
        assert_eq!(TRANSLATION_DEFAULTS.lang_out, "zh");
        assert_eq!(TRANSLATION_DEFAULTS.qps, 4);
        assert_eq!(TRANSLATION_DEFAULTS.min_text_length, 5);
        assert_eq!(PDF_DEFAULTS.watermark_output_mode, "watermarked");
        assert!(PDF_DEFAULTS.translate_table_text);
    }
}
