//! [INPUT]: depends on `csv`, `encoding_rs`, `regex`, `std::{collections::HashSet, fs, path::Path}`,
//!          and `crate::engine::errors::BridgeError`
//! [OUTPUT]: exports `GlossaryEntry` and `Glossary` (`new`, `normalize_source`, `from_csv`,
//!           `get_active_entries_for_text`, `to_csv`)
//! [POS]: user CSV and auto-extracted term glossary matcher inside `engine/`,
//!        mirroring `engine-bridge/pdf2zh_bridge/glossary.py`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use regex::{Regex, RegexBuilder};

use crate::engine::errors::BridgeError;

// ============================================================================
// Types
// ============================================================================

static SPACE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s+").expect("valid whitespace regex"));

/// One source-to-target terminology rule, optionally scoped to one target language.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlossaryEntry {
    pub source: String,
    pub target: String,
    pub target_language: Option<String>,
}

impl GlossaryEntry {
    pub fn new(
        source: impl Into<String>,
        target: impl Into<String>,
        target_language: Option<String>,
    ) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
            target_language,
        }
    }
}

/// Deduplicated glossary of source terms matched case-insensitively anywhere in a text.
#[derive(Clone)]
pub struct Glossary {
    pub name: String,
    pub entries: Vec<GlossaryEntry>,
    patterns: Vec<Regex>,
}

impl fmt::Debug for Glossary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Glossary(name={:?}, num_entries={})",
            self.name,
            self.entries.len()
        )
    }
}

// ============================================================================
// Implementation
// ============================================================================

impl Glossary {
    /// Builds a deduplicated glossary, discarding blank sources and duplicate normalized keys.
    pub fn new(
        name: impl Into<String>,
        entries: impl IntoIterator<Item = GlossaryEntry>,
    ) -> Self {
        let mut seen = HashSet::new();
        let mut kept = Vec::new();
        let mut patterns = Vec::new();

        for entry in entries {
            let key = Self::normalize_source(&entry.source);
            if key.is_empty() || !seen.insert(key) {
                continue;
            }
            if let Ok(re) = RegexBuilder::new(&regex::escape(&entry.source))
                .case_insensitive(true)
                .build()
            {
                kept.push(entry);
                patterns.push(re);
            }
        }

        Self {
            name: name.into(),
            entries: kept,
            patterns,
        }
    }

    /// Lowercase with whitespace runs collapsed to a single space and trimmed.
    pub fn normalize_source(source: &str) -> String {
        let lowered = source.to_lowercase();
        SPACE_RE.replace_all(&lowered, " ").trim().to_string()
    }

    /// Loads glossary rows from a CSV file (`source,target[,tgt_lng]`) filtered for `target_lang`.
    ///
    /// Decodes bytes trying UTF-8 (with optional BOM), GB18030, and Windows-1252 / Latin-1.
    pub fn from_csv(path: &Path, target_lang: &str) -> Result<Self, BridgeError> {
        let content = fs::read(path)?;
        let text = decode_csv_bytes(&content);

        let mut reader = csv::ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .double_quote(true)
            .from_reader(text.as_bytes());

        let headers = reader
            .headers()
            .map_err(|e| BridgeError::Value(format!("failed to read CSV headers from {}: {e}", path.display())))?
            .clone();

        let source_idx = headers.iter().position(|h| h == "source");
        let target_idx = headers.iter().position(|h| h == "target");
        let (Some(source_idx), Some(target_idx)) = (source_idx, target_idx) else {
            return Err(BridgeError::Value(format!(
                "CSV file {} must contain 'source' and 'target' columns.",
                path.display()
            )));
        };
        let lang_idx = headers.iter().position(|h| h == "tgt_lng");

        let wanted = normalize_lang(target_lang);
        let mut entries = Vec::new();

        for record in reader.records() {
            let row = record.map_err(|e| {
                BridgeError::Value(format!("invalid CSV row in {}: {e}", path.display()))
            })?;
            let language = lang_idx
                .and_then(|i| row.get(i))
                .unwrap_or("")
                .trim()
                .to_string();
            if !language.is_empty() && normalize_lang(&language) != wanted {
                continue;
            }
            let source = row.get(source_idx).unwrap_or("").to_string();
            let target = row.get(target_idx).unwrap_or("").to_string();
            let target_language = if language.is_empty() {
                None
            } else {
                Some(language)
            };
            entries.push(GlossaryEntry {
                source,
                target,
                target_language,
            });
        }

        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        Ok(Self::new(name, entries))
    }

    /// Returns `(source, target)` for every entry matching `text`, ordered by match end offset
    /// then insertion index. Each entry is matched independently, so nested terms also match.
    pub fn get_active_entries_for_text(&self, text: &str) -> Vec<(String, String)> {
        if self.patterns.is_empty() || text.is_empty() {
            return Vec::new();
        }
        let collapsed = SPACE_RE.replace_all(text, " ");
        let mut found: Vec<(usize, usize)> = self
            .patterns
            .iter()
            .enumerate()
            .filter_map(|(index, pattern)| pattern.find(&collapsed).map(|m| (m.end(), index)))
            .collect();
        found.sort_unstable();
        found
            .into_iter()
            .map(|(_, index)| {
                (
                    self.entries[index].source.clone(),
                    self.entries[index].target.clone(),
                )
            })
            .collect()
    }

    /// Serializes entries back to UTF-8 CSV (`source,target,tgt_lng`).
    pub fn to_csv(&self) -> String {
        let mut writer = csv::Writer::from_writer(Vec::new());
        let _ = writer.write_record(["source", "target", "tgt_lng"]);
        for entry in &self.entries {
            let _ = writer.write_record([
                entry.source.as_str(),
                entry.target.as_str(),
                entry.target_language.as_deref().unwrap_or(""),
            ]);
        }
        let bytes = writer.into_inner().unwrap_or_default();
        String::from_utf8(bytes).unwrap_or_default()
    }
}

fn normalize_lang(code: &str) -> String {
    code.to_lowercase().replace('-', "_")
}

/// Decodes raw CSV bytes using Python's fallback order: UTF-8-SIG -> GB18030 -> Latin-1.
fn decode_csv_bytes(bytes: &[u8]) -> String {
    if let Ok(utf8) = std::str::from_utf8(bytes) {
        return utf8.strip_prefix('\u{feff}').unwrap_or(utf8).to_string();
    }
    if let Some(gb) = encoding_rs::GB18030.decode_without_bom_handling_and_without_replacement(bytes) {
        return gb.into_owned();
    }
    // Exact ISO-8859-1 / Latin-1 mapping (matches Python's `latin-1`, preserving 0x80..=0x9F).
    bytes.iter().map(|&b| char::from(b)).collect()
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_csv(name: &str, bytes: &[u8]) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "pdf2zh-glossary-test-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn normalize_source_and_deduplication() {
        assert_eq!(Glossary::normalize_source("  Large\t\nLanguage   Model "), "large language model");
        let g = Glossary::new(
            "terms",
            [
                GlossaryEntry::new("Language Model", "语言模型", None),
                GlossaryEntry::new("  language   model ", "重复项", None),
                GlossaryEntry::new("   ", "blank", None),
                GlossaryEntry::new("model", "模型", None),
            ],
        );
        assert_eq!(g.entries.len(), 2);
        assert_eq!(g.entries[0].target, "语言模型");
        assert_eq!(g.entries[1].target, "模型");

        // Nested term ("model") and longer term ("Language Model") both match; both end at the
        // same offset so insertion order breaks ties.
        let active = g.get_active_entries_for_text("A large\nlanguage model works.");
        assert_eq!(
            active,
            vec![
                ("Language Model".to_string(), "语言模型".to_string()),
                ("model".to_string(), "模型".to_string()),
            ]
        );
    }

    #[test]
    fn from_csv_utf8_bom_and_language_filter() {
        let csv_data = "\u{feff}source,target,tgt_lng\nTransformer,变换器,zh-CN\nAttention,注意力,\nToken,词元,ja\n";
        let path = temp_csv("ml.csv", csv_data.as_bytes());

        let g = Glossary::from_csv(&path, "zh_cn").unwrap();
        assert_eq!(g.name, "ml");
        assert_eq!(g.entries.len(), 2);
        assert_eq!(g.entries[0].source, "Transformer");
        assert_eq!(g.entries[0].target, "变换器");
        assert_eq!(g.entries[0].target_language.as_deref(), Some("zh-CN"));
        assert_eq!(g.entries[1].source, "Attention");
        assert_eq!(g.entries[1].target_language, None);

        // Round-trip through to_csv().
        let rt_path = temp_csv("rt.csv", g.to_csv().as_bytes());
        let g2 = Glossary::from_csv(&rt_path, "zh-CN").unwrap();
        assert_eq!(g2.entries, g.entries);

        let _ = fs::remove_dir_all(path.parent().unwrap());
        let _ = fs::remove_dir_all(rt_path.parent().unwrap());
    }

    #[test]
    fn from_csv_decodes_gb18030_and_windows_1252() {
        let gb_src = "source,target\nNeural Network,神经网络\n";
        let (gb_bytes, _, had_errors) = encoding_rs::GB18030.encode(gb_src);
        assert!(!had_errors);
        let gb_path = temp_csv("gb.csv", &gb_bytes);
        let g_gb = Glossary::from_csv(&gb_path, "zh-CN").unwrap();
        assert_eq!(g_gb.entries.len(), 1);
        assert_eq!(g_gb.entries[0].target, "神经网络");
        let _ = fs::remove_dir_all(gb_path.parent().unwrap());

        // Single byte 0xe9 ('é' in Windows-1252 / Latin-1) is invalid UTF-8 and invalid GB18030.
        let win_bytes = b"source,target\ncaf\xe9,coffee\n";
        let win_path = temp_csv("win.csv", win_bytes);
        let g_win = Glossary::from_csv(&win_path, "zh-CN").unwrap();
        assert_eq!(g_win.entries.len(), 1);
        assert_eq!(g_win.entries[0].source, "café");
        let _ = fs::remove_dir_all(win_path.parent().unwrap());
    }

    #[test]
    fn from_csv_rejects_missing_required_columns() {
        let path = temp_csv("bad.csv", b"term,translation\nfoo,bar\n");
        let err = Glossary::from_csv(&path, "zh-CN").unwrap_err();
        assert!(err.to_string().contains("'source' and 'target'"));
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}
