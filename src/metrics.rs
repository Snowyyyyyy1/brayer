//! A font's ascender and descender, which give the height of every box MuPDF's text extraction
//! reports for its glyphs. The rule is `pdf_load_font_descriptor` and its callers in
//! source/pdf/pdf-font.c (1.25.2), `fz_new_font_from_buffer` in source/fitz/font.c and
//! source/pdf/pdf-type3.c; the arithmetic is the rule's, the names of the built-in fonts are
//! `base_font_names`. The font file is read only where the value is the file's own.
//!
//! The same fonts say whether they are bold, italic, serif or monospaced (`font->flags` in
//! font.c and pdf-font.c), which is what the style flags of a span in PyMuPDF are.

use crate::cff::Cff;
use crate::font::{deref, entry, number};
use crate::program::{self, Program, be16, be32, sfnt_table};
use crate::pdf::{Dictionary, Document, Object};
use std::sync::atomic::{AtomicBool, Ordering};

/// Read every embedded font file, not only those whose value is the file's: for checking the
/// readers against MuPDF's (`fonts --faces`); the trace does not pay for it.
pub static READ_ALL_FACES: AtomicBool = AtomicBool::new(false);

/// MuPDF's 14 built-in fonts: name, ascender, descender (the face's, in ems)
const BUILTIN: [(&str, f64, f64); 14] = [
    ("Courier", 0.932, -0.317),
    ("Courier-Bold", 1.007, -0.393),
    ("Courier-Oblique", 0.92, -0.317),
    ("Courier-BoldOblique", 0.997, -0.393),
    ("Helvetica", 1.075, -0.299),
    ("Helvetica-Bold", 1.07, -0.307),
    ("Helvetica-Oblique", 1.07, -0.284),
    ("Helvetica-BoldOblique", 1.073, -0.309),
    ("Times-Roman", 1.053, -0.281),
    ("Times-Bold", 1.044, -0.341),
    ("Times-Italic", 0.951, -0.27),
    ("Times-BoldItalic", 0.972, -0.324),
    ("Symbol", 1.01, -0.293),
    ("ZapfDingbats", 0.819, -0.144),
];

/// `base_font_names` past the first name of each row: what else a built-in font is called
const ALIASES: [(&str, &[&str]); 14] = [
    ("Courier", &["CourierNew", "CourierNewPSMT"]),
    ("Courier-Bold", &["CourierNew,Bold", "Courier,Bold", "CourierNewPS-BoldMT", "CourierNew-Bold"]),
    ("Courier-Oblique", &["CourierNew,Italic", "Courier,Italic", "CourierNewPS-ItalicMT", "CourierNew-Italic"]),
    ("Courier-BoldOblique", &["CourierNew,BoldItalic", "Courier,BoldItalic", "CourierNewPS-BoldItalicMT", "CourierNew-BoldItalic"]),
    ("Helvetica", &["ArialMT", "Arial"]),
    ("Helvetica-Bold", &["Arial-BoldMT", "Arial,Bold", "Arial-Bold", "Helvetica,Bold"]),
    ("Helvetica-Oblique", &["Arial-ItalicMT", "Arial,Italic", "Arial-Italic", "Helvetica,Italic", "Helvetica-Italic"]),
    ("Helvetica-BoldOblique", &["Arial-BoldItalicMT", "Arial,BoldItalic", "Arial-BoldItalic", "Helvetica,BoldItalic", "Helvetica-BoldItalic"]),
    ("Times-Roman", &["TimesNewRomanPSMT", "TimesNewRoman", "TimesNewRomanPS"]),
    ("Times-Bold", &["TimesNewRomanPS-BoldMT", "TimesNewRoman,Bold", "TimesNewRomanPS-Bold", "TimesNewRoman-Bold"]),
    ("Times-Italic", &["TimesNewRomanPS-ItalicMT", "TimesNewRoman,Italic", "TimesNewRomanPS-Italic", "TimesNewRoman-Italic"]),
    ("Times-BoldItalic", &["TimesNewRomanPS-BoldItalicMT", "TimesNewRoman,BoldItalic", "TimesNewRomanPS-BoldItalic", "TimesNewRoman-BoldItalic"]),
    ("Symbol", &["Symbol,Italic", "Symbol,Bold", "Symbol,BoldItalic", "SymbolMT", "SymbolMT,Italic", "SymbolMT,Bold", "SymbolMT,BoldItalic"]),
    ("ZapfDingbats", &[]),
];

const FIXED_PITCH: i64 = 1;
const SERIF: i64 = 1 << 1;
const ITALIC: i64 = 1 << 6;
const FORCE_BOLD: i64 = 1 << 18;

/// `font->flags` of MuPDF's fonts, as far as PyMuPDF's span flags go
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Style {
    pub mono: bool,
    pub serif: bool,
    pub bold: bool,
    pub italic: bool,
}

impl Style {
    /// PyMuPDF's: italic 2, serif 4, monospaced 8, bold 16
    pub fn flags(self) -> i32 {
        2 * i32::from(self.italic) + 4 * i32::from(self.serif) + 8 * i32::from(self.mono) + 16 * i32::from(self.bold)
    }

    /// What `fz_new_font_from_buffer` adds from the font's name
    fn named(mut self, name: &str) -> Self {
        self.bold |= name.contains("Semibold") || name.contains("Bold");
        self.italic |= name.contains("Italic") || name.contains("Oblique");
        self
    }
}

/// What a font file says of itself: its pair of heights and its style
struct File {
    ascender: i32,
    descender: i32,
    per_em: f64,
    style: Style,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Metrics {
    /// in ems; `None` where the font file has the value and could not be read
    pub ascender: Option<f64>,
    pub descender: Option<f64>,
    /// where the values come from: descriptor, builtin, substitute, type3, file or cjk?
    pub source: &'static str,
    /// the embedded font file's own pair, when it was read
    pub face: Option<(f64, f64)>,
    pub style: Style,
}

fn builtin(name: &str) -> (f64, f64) {
    let row = BUILTIN.iter().find(|row| row.0 == name).expect("a built-in font");
    (row.1, row.2)
}

/// A built-in font's style: its face (Courier is monospaced, bold and oblique ones say so in their
/// names) and `pdf_load_builtin_font`'s rule that only Times is serif
fn builtin_style(canonical: &str, name: &str) -> Style {
    Style { mono: canonical.starts_with("Courier"), serif: canonical.contains("Times"), bold: canonical.contains("Bold"), italic: canonical.contains("Oblique") || canonical.contains("Italic") }.named(name)
}

/// `pdf_clean_font_name`: the built-in font a name stands for (spaces do not count)
fn clean_name(name: &str) -> Option<&'static str> {
    let bare: String = name.chars().filter(|c| *c != ' ').collect();
    ALIASES.iter().find(|(canonical, others)| *canonical == bare || others.contains(&bare.as_str())).map(|row| row.0)
}

/// `pdf_load_system_font` with no system fonts: the built-in font that stands in for one that is
/// not embedded, by the name's words and the descriptor's flags
fn substitute(name: &str, flags: i64) -> &'static str {
    let mono = flags & FIXED_PITCH != 0;
    let serif = flags & SERIF != 0;
    let bold = name.contains("Bold") || flags & FORCE_BOLD != 0;
    let italic = name.contains("Italic") || name.contains("Oblique") || flags & ITALIC != 0;
    match (mono, serif, bold, italic) {
        (true, _, true, true) => "Courier-BoldOblique",
        (true, _, true, false) => "Courier-Bold",
        (true, _, false, true) => "Courier-Oblique",
        (true, _, false, false) => "Courier",
        (false, true, true, true) => "Times-BoldItalic",
        (false, true, true, false) => "Times-Bold",
        (false, true, false, true) => "Times-Italic",
        (false, true, false, false) => "Times-Roman",
        (false, false, true, true) => "Helvetica-BoldOblique",
        (false, false, true, false) => "Helvetica-Bold",
        (false, false, false, true) => "Helvetica-Oblique",
        (false, false, false, false) => "Helvetica",
    }
}

/// A TrueType or OpenType file: `hhea`'s ascender and descender, or `OS/2`'s typographic pair when
/// the font says to use it (`fsSelection` bit 7) or `hhea` has neither (FreeType's
/// `sfnt_load_face`); em size from `head`.
fn sfnt(bytes: &[u8]) -> Option<File> {
    let table = |tag: &[u8; 4]| sfnt_table(bytes, tag).map(|range| range.start);
    let head = table(b"head")?;
    let per_em = f64::from(be16(bytes, head + 18)?);
    let mac_style = be16(bytes, head + 44).unwrap_or(0);
    let mut style = Style {
        mono: table(b"post").and_then(|post| be32(bytes, post + 12)).is_some_and(|fixed| fixed != 0),
        serif: true,
        bold: mac_style & 1 != 0,
        italic: mac_style & 2 != 0,
    };
    let hhea = table(b"hhea")?;
    let signed = |at: usize| be16(bytes, at).map(|v| i32::from(v as i16));
    let (mut ascender, mut descender) = (signed(hhea + 4)?, signed(hhea + 6)?);
    if let Some(os2) = table(b"OS/2") {
        // class 8 is sans serif (and the classes above it have the bit too)
        style.serif = be16(bytes, os2 + 30)? & 2048 == 0;
        let typo = (signed(os2 + 68)?, signed(os2 + 70)?);
        let use_typo = be16(bytes, os2 + 62)? & 128 != 0;
        if use_typo && typo != (0, 0) {
            (ascender, descender) = typo;
        } else if ascender == 0 && descender == 0 {
            (ascender, descender) = if typo != (0, 0) { typo } else { (i32::from(be16(bytes, os2 + 74)?), -i32::from(be16(bytes, os2 + 76)?)) };
        }
    }
    Some(File { ascender, descender, per_em, style })
}

/// A bare CFF font: the top and bottom of the Top DICT's FontBBox (the top rounded up, the bottom
/// down), in the em of its FontMatrix (FreeType's `cff_face_init`).
fn cff(bytes: &[u8]) -> Option<File> {
    let cff = Cff::parse(bytes)?;
    let bbox = cff.top.get(&5).filter(|b| b.len() == 4)?;
    let per_em = cff.top.get(&1207).filter(|m| m.len() == 6 && m[3] != 0.0).map(|m| 1.0 / m[3].abs()).unwrap_or(1000.0);
    let bold = cff.top.get(&4).and_then(|sid| sid.first()).and_then(|sid| cff.string(*sid as usize)).is_some_and(|weight| weight == "Bold" || weight == "Black");
    let style = Style {
        mono: cff.top.get(&1201).and_then(|v| v.first()).is_some_and(|v| *v != 0.0),
        serif: true,
        bold,
        italic: cff.top.get(&1202).and_then(|v| v.first()).is_some_and(|v| *v != 0.0),
    };
    Some(File { ascender: bbox[3].ceil() as i32, descender: bbox[1].floor() as i32, per_em: per_em.round(), style })
}

/// A Type 1 font: FontBBox from the clear-text header, each number rounded to a whole one
/// (FreeType's `parse_font_bbox`), in the em of its FontMatrix.
fn type1(bytes: &[u8]) -> Option<File> {
    let text = String::from_utf8_lossy(&bytes[..bytes.len().min(16_384)]);
    let numbers = |key: &str, count: usize| -> Option<Vec<f64>> {
        let rest = &text[text.find(key)? + key.len()..];
        let open = rest.find(['{', '['])?;
        let close = rest[open..].find(['}', ']'])? + open;
        let values: Vec<f64> = rest[open + 1..close].split_whitespace().filter_map(|word| word.parse().ok()).collect();
        (values.len() >= count).then_some(values)
    };
    let bbox = numbers("/FontBBox", 4)?;
    let per_em = numbers("/FontMatrix", 4).filter(|m| m[3] != 0.0).map(|m| (1.0 / m[3].abs()).round()).unwrap_or(1000.0);
    // the font info: /isFixedPitch true, /ItalicAngle -9.5, /Weight (Bold)
    let after = |key: &str| text.find(key).map(|at| text[at + key.len()..].trim_start());
    let style = Style {
        mono: after("/isFixedPitch").is_some_and(|rest| rest.starts_with("true")),
        serif: true,
        bold: after("/Weight").and_then(|rest| rest.strip_prefix('(')).is_some_and(|rest| rest.starts_with("Bold)") || rest.starts_with("Black)")),
        italic: after("/ItalicAngle").and_then(|rest| rest.split_whitespace().next()).and_then(|word| word.parse::<f64>().ok()).is_some_and(|angle| angle != 0.0),
    };
    Some(File { ascender: (bbox[3] + 0.5).floor() as i32, descender: (bbox[1] + 0.5).floor() as i32, per_em, style })
}

/// What `fz_new_font_from_buffer` makes of an embedded font file: the face's ascender and
/// descender in ems, a zero turned into 0.8 and -0.2, and its style.
fn face(doc: &Document, descriptor: &Dictionary) -> Option<((f64, f64), Style)> {
    let found = match program::load(doc, descriptor)? {
        Program::Sfnt(bytes) => sfnt(&bytes),
        Program::Cff(bytes) => cff(&bytes),
        Program::Type1(bytes) => type1(&bytes),
    };
    let File { ascender, descender, per_em, style } = found?;
    let em = |value: i32, fallback: f64| if value == 0 { fallback } else { f64::from(value) / per_em };
    Some(((em(ascender, 0.8), em(descender, -0.2)), style))
}

/// A Type 3 font: its FontBBox through its FontMatrix, top and bottom
fn type3(doc: &Document, dict: &Dictionary) -> Metrics {
    let numbers = |key: &[u8]| -> Vec<f64> {
        match entry(doc, dict, key) {
            Some(Object::Array(list)) => list.iter().map(|item| deref(doc, item).map(number).unwrap_or(0.0)).collect(),
            _ => Vec::new(),
        }
    };
    let (bbox, matrix) = (numbers(b"FontBBox"), numbers(b"FontMatrix"));
    if bbox.len() < 4 || matrix.len() < 6 {
        return Metrics { ascender: Some(0.0), descender: Some(0.0), source: "type3", ..Metrics::default() };
    }
    let ys: Vec<f64> = [(bbox[0], bbox[1]), (bbox[2], bbox[1]), (bbox[0], bbox[3]), (bbox[2], bbox[3])]
        .iter()
        .map(|(x, y)| matrix[1] * x + matrix[3] * y + matrix[5])
        .collect();
    Metrics {
        ascender: Some(ys.iter().cloned().fold(f64::MIN, f64::max)),
        descender: Some(ys.iter().cloned().fold(f64::MAX, f64::min)),
        source: "type3",
        ..Metrics::default()
    }
}

/// The metrics of the font whose dictionary is `dict` (`subtype` and `base_font` are its own)
pub fn of(doc: &Document, dict: &Dictionary, subtype: &str, base_font: &str) -> Metrics {
    if subtype == "Type3" {
        return type3(doc, dict);
    }
    let (descriptor_owner, cid) = if subtype == "Type0" {
        let descendant = match entry(doc, dict, b"DescendantFonts") {
            Some(Object::Array(list)) => list.first().and_then(|item| deref(doc, item)),
            _ => None,
        };
        match descendant {
            Some(Object::Dictionary(descendant)) => (descendant, true),
            _ => return Metrics { source: "file", ..Metrics::default() },
        }
    } else {
        (dict, false)
    };
    let descriptor = match entry(doc, descriptor_owner, b"FontDescriptor") {
        Some(Object::Dictionary(descriptor)) => Some(descriptor),
        _ => None,
    };
    if descriptor.is_none() && !cid {
        // `pdf_load_builtin_font` for a simple font with no descriptor: a name it does not know is Times-Roman
        let canonical = clean_name(base_font).unwrap_or("Times-Roman");
        let (up, down) = builtin(canonical);
        return Metrics { ascender: Some(up), descender: Some(down), source: "builtin", style: builtin_style(canonical, base_font), ..Metrics::default() };
    }
    let real = |key: &[u8]| descriptor.and_then(|d| entry(doc, d, key)).map(number).unwrap_or(0.0);
    let (ascent, descent) = (real(b"Ascent"), real(b"Descent"));
    let flags = real(b"Flags") as i64;
    let embedded = descriptor.is_some_and(|d| [&b"FontFile"[..], b"FontFile2", b"FontFile3"].iter().any(|key| d.get(key).is_ok_and(|o| matches!(o, Object::Reference(_)))));
    if !embedded {
        if !cid {
            if let Some(canonical) = clean_name(base_font) {
                // a built-in font's own values replace the descriptor's
                let (up, down) = builtin(canonical);
                return Metrics { ascender: Some(up), descender: Some(down), source: "builtin", style: builtin_style(canonical, base_font), ..Metrics::default() };
            }
        }
        let stand_in = substitute(base_font, flags);
        let face = builtin(stand_in);
        let pick = |described: f64, face: f64| if described != 0.0 { described / 1000.0 } else { face };
        return Metrics {
            ascender: Some(pick(ascent, face.0)),
            descender: Some(pick(descent, face.1)),
            source: if cid { "cjk?" } else { "substitute" },
            // a CJK font that is not embedded is one of MuPDF's built-in ones, whatever the descriptor says
            style: if cid {
                Style { serif: true, ..Style::default() }.named(base_font)
            } else {
                Style { mono: flags & FIXED_PITCH != 0, serif: flags & SERIF != 0, bold: stand_in.contains("Bold"), italic: stand_in.contains("Oblique") }
            },
            ..Metrics::default()
        };
    }
    let read = ascent == 0.0 || descent == 0.0 || READ_ALL_FACES.load(Ordering::Relaxed);
    let found = descriptor.filter(|_| read).and_then(|d| face(doc, d));
    let face = found.map(|(pair, _)| pair);
    let pick = |described: f64, from_file: Option<f64>| if described != 0.0 { Some(described / 1000.0) } else { from_file };
    let (ascender, descender) = (pick(ascent, face.map(|f| f.0)), pick(descent, face.map(|f| f.1)));
    let style = found.map(|(_, style)| style.named(base_font)).unwrap_or_default();
    Metrics { ascender, descender, source: if ascent != 0.0 && descent != 0.0 { "descriptor" } else { "file" }, face, style }
}
