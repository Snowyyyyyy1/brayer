//! The font program a PDF font embeds, as MuPDF loads it (`pdf_load_embedded_font`): an OpenType
//! file with CFF outlines is taken for the bare CFF font inside it.

use crate::font::entry;
use crate::pdf::{Dictionary, Document, Object};
use std::ops::Range;

pub enum Program {
    /// a TrueType or OpenType file
    Sfnt(Vec<u8>),
    Cff(Vec<u8>),
    Type1(Vec<u8>),
}

pub fn be16(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes([*bytes.get(at)?, *bytes.get(at + 1)?]))
}

pub fn be32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes([*bytes.get(at)?, *bytes.get(at + 1)?, *bytes.get(at + 2)?, *bytes.get(at + 3)?]))
}

/// The table `tag` of an sfnt file: where it starts and how long it is
pub fn sfnt_table(bytes: &[u8], tag: &[u8; 4]) -> Option<Range<usize>> {
    (0..be16(bytes, 4)? as usize).find_map(|i| {
        let record = 12 + i * 16;
        if bytes.get(record..record + 4)? != tag {
            return None;
        }
        let start = be32(bytes, record + 8)? as usize;
        Some(start..start + be32(bytes, record + 12)? as usize)
    })
}

/// The font file of a descriptor
pub fn load(doc: &Document, descriptor: &Dictionary) -> Option<Program> {
    let (key, Object::Stream(stream)) = [&b"FontFile"[..], b"FontFile2", b"FontFile3"].iter().find_map(|key| Some((*key, entry(doc, descriptor, key)?)))? else {
        return None;
    };
    let mut bytes = stream.decompressed_content().ok()?;
    if bytes.starts_with(b"OTTO") {
        if let Some(inner) = sfnt_table(&bytes, b"CFF ").and_then(|range| bytes.get(range)) {
            bytes = inner.to_vec();
        }
    }
    if bytes.starts_with(&[0, 1, 0, 0]) || bytes.starts_with(b"OTTO") || bytes.starts_with(b"true") || bytes.starts_with(b"ttcf") {
        Some(Program::Sfnt(bytes))
    } else if key == b"FontFile" {
        Some(Program::Type1(bytes))
    } else if bytes.first() == Some(&1) {
        Some(Program::Cff(bytes))
    } else {
        None
    }
}

/// The glyph name of each code in a Type 1 font's own encoding: `dup 12 /fi put` lines in the
/// clear-text header, or the standard encoding
pub fn type1_names(bytes: &[u8]) -> Vec<Option<String>> {
    let mut names: Vec<Option<String>> = vec![None; 256];
    let header = &bytes[..bytes.len().min(32_768)];
    let text = String::from_utf8_lossy(&header[..header.windows(5).position(|w| w == b"eexec").unwrap_or(header.len())]);
    let Some(at) = text.find("/Encoding") else { return names };
    let mut words = text[at + "/Encoding".len()..].split_whitespace();
    let first = words.next();
    if first == Some("StandardEncoding") {
        for (code, name) in crate::tables::ADOBE_STANDARD.iter().enumerate() {
            if !name.is_empty() {
                names[code] = Some((*name).to_owned());
            }
        }
        return names;
    }
    while let Some(word) = words.next() {
        match word {
            "dup" => {
                if let (Some(code), Some(name)) = (words.next().and_then(|c| c.parse::<usize>().ok()), words.next()) {
                    if code < 256 {
                        if let Some(name) = name.strip_prefix('/') {
                            names[code] = Some(name.to_owned());
                        }
                    }
                }
            }
            "def" | "readonly" => break,
            _ => {}
        }
    }
    names
}
