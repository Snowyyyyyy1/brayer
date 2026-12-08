//! Simple PDF font encoding resolution (ISO 32000-1 §9.6.6) and Adobe Glyph List Unicode lookup.

use crate::tables::{ADOBE_STANDARD, GLYPH_CODES, GLYPH_NAMES, MAC_EXPERT, MAC_ROMAN, WIN_ANSI};

/// Unicode replacement character used when a glyph name or code cannot be mapped.
pub const REPLACEMENT: u32 = 0xFFFD;

/// `strtol` for a whole string: 0 when anything but digits is left
fn read_num(text: &str, radix: u32) -> u32 {
    let (sign, digits) = match text.strip_prefix('-') {
        Some(rest) => (-1i64, rest),
        None => (1, text.strip_prefix('+').unwrap_or(text)),
    };
    let digits = if radix == 16 { digits.strip_prefix("0x").or_else(|| digits.strip_prefix("0X")).unwrap_or(digits) } else { digits };
    match i64::from_str_radix(digits, radix) {
        Ok(value) if !digits.is_empty() && !digits.starts_with(['+', '-']) => u32::try_from(sign * value).unwrap_or(0),
        _ => 0,
    }
}

/// Resolves an Adobe Glyph List name (stripping variant suffixes after `.` / `_`, mapping
/// standard `f_*` ligatures, and parsing `uniXXXX`, `uXXXX`, `aNNN`, or decimal codes) to Unicode.
pub fn unicode_from_glyph_name(name: &str) -> u32 {
    let name = name.get(..63).unwrap_or(name);
    let mut buf = name.split('.').next().unwrap_or("").to_owned();
    if let Some(at) = buf.find('_') {
        buf = match buf.as_str() {
            _ if !buf.starts_with('f') => buf[..at].to_owned(),
            "f_f" => "ff".into(),
            "f_f_i" => "ffi".into(),
            "f_f_l" => "ffl".into(),
            "f_i" => "fi".into(),
            "f_l" => "fl".into(),
            _ => buf[..at].to_owned(),
        };
    }
    if let Ok(found) = GLYPH_NAMES.binary_search(&buf.as_str()) {
        return u32::from(GLYPH_CODES[found]);
    }
    let code = if buf.starts_with("uni") && buf.len() == 7 {
        read_num(&buf[3..], 16)
    } else if let Some(rest) = buf.strip_prefix('u') {
        read_num(rest, 16)
    } else if buf.starts_with('a') && buf.len() > 2 {
        read_num(&buf[1..], 10)
    } else {
        read_num(&buf, 10)
    };
    if code > 0 && code <= 0x10ffff { code } else { REPLACEMENT }
}

fn base(name: &str) -> Option<&'static [&'static str; 256]> {
    match name {
        "StandardEncoding" => Some(&ADOBE_STANDARD),
        "MacRomanEncoding" => Some(&MAC_ROMAN),
        "MacExpertEncoding" => Some(&MAC_EXPERT),
        "WinAnsiEncoding" => Some(&WIN_ANSI),
        _ => None,
    }
}

/// A font's `/Encoding`
pub enum Spec {
    Absent,
    Name(String),
    Dict { base: Option<String>, differences: Vec<(usize, String)> },
}

fn fill(names: &mut [Option<String>], table: &[&str; 256]) {
    for (slot, name) in names.iter_mut().zip(table) {
        *slot = (!name.is_empty()).then(|| (*name).to_owned());
    }
}

/// The glyph name of each code. The encoding comes first (a font that is not embedded and not
/// symbolic has the standard one when it names none); a code it leaves out has the name the font
/// program gives it in its own encoding (`builtin`, empty for codes it has no glyph for).
pub fn simple_names(spec: &Spec, embedded: bool, symbolic: bool, builtin: Vec<Option<String>>) -> Vec<Option<String>> {
    let mut names: Vec<Option<String>> = vec![None; 256];
    match spec {
        Spec::Name(name) => {
            if let Some(table) = base(name) {
                fill(&mut names, table);
            }
        }
        Spec::Dict { base: named, differences } => {
            match named.as_deref().and_then(base) {
                Some(table) => fill(&mut names, table),
                None if named.is_none() && !embedded && !symbolic => fill(&mut names, &ADOBE_STANDARD),
                None => {}
            }
            for (code, name) in differences {
                if *code < 256 {
                    names[*code] = Some(name.clone());
                }
            }
        }
        Spec::Absent => {
            if !embedded && !symbolic {
                fill(&mut names, &ADOBE_STANDARD);
            }
        }
    }
    for (slot, own) in names.iter_mut().zip(builtin) {
        if slot.is_none() {
            *slot = own;
        }
    }
    names
}
