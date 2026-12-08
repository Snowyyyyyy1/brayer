//! [INPUT]: depends on `serde_json::Value`
//! [OUTPUT]: exports `dumps_sorted_ascii` matching Python's `json.dumps(obj, sort_keys=True)` byte-for-byte
//! [POS]: deterministic JSON encoder ensuring existing SQLite `translations.v1.db` cache keys and chunk `output_key` hashes match Python exactly
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use serde_json::Value;

/// Encodes `value` identically to Python 3's `json.dumps(value, sort_keys=True)`
/// (`separators=(", ", ": ")`, `ensure_ascii=True`, lexicographically sorted object keys).
pub fn dumps_sorted_ascii(value: &Value) -> String {
    let mut out = String::new();
    write_value(value, &mut out);
    out
}

fn write_value(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                write_py_float(f, out);
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => write_py_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_value(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.as_str().cmp(b.as_str()));
            out.push('{');
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_string(k, out);
                out.push_str(": ");
                write_value(v, out);
            }
            out.push('}');
        }
    }
}

fn write_py_float(f: f64, out: &mut String) {
    if f.is_nan() {
        out.push_str("NaN");
        return;
    }
    if f.is_infinite() {
        if f.is_sign_negative() {
            out.push_str("-Infinity");
        } else {
            out.push_str("Infinity");
        }
        return;
    }
    let s = f.to_string();
    out.push_str(&s);
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        out.push_str(".0");
    }
}

fn write_py_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if (c as u32) <= 0x7E => out.push(c),
            c if (c as u32) <= 0xFFFF => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => {
                // Supplementary plane: lowercase UTF-16 surrogate pair matching Python json.dumps.
                let mut buf = [0u16; 2];
                let units = c.encode_utf16(&mut buf);
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}\\u{:04x}", units[0], units[1]);
            }
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn matches_python_json_dumps_sort_keys_golden() {
        let v = json!({
            "z": "中文😀\n\t\"\\",
            "a": [1, 2.0, 2.5, true, false, null],
            "m": {"b": 0, "a": "\x01"}
        });
        assert_eq!(
            dumps_sorted_ascii(&v),
            r#"{"a": [1, 2.0, 2.5, true, false, null], "m": {"a": "\u0001", "b": 0}, "z": "\u4e2d\u6587\ud83d\ude00\n\t\"\\"}"#
        );
    }

    #[test]
    fn matches_translator_cache_prefix_format() {
        let v = json!({
            "translator": "deepseek",
            "model": "deepseek-chat",
            "lang_in": "en",
            "lang_out": "zh-CN",
            "temperature": 0.0,
            "base_url": "https://api.deepseek.com/v1"
        });
        assert_eq!(
            dumps_sorted_ascii(&v),
            r#"{"base_url": "https://api.deepseek.com/v1", "lang_in": "en", "lang_out": "zh-CN", "model": "deepseek-chat", "temperature": 0.0, "translator": "deepseek"}"#
        );
    }
}
