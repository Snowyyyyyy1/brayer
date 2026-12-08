//! [INPUT]: depends on ttf_parser, subsetter, and sha2; depends on crate::pdf::{filter, Dictionary, Document, Object, ObjectId, PdfError, Stream}
//! [OUTPUT]: provides FontFace (TrueType metrics and cmap/variation lookup), FontRegistry (Scheme B shared Type0/CIDFontType2 embedding, Flate CIDToGIDMap, deterministic subsetting, frequency-based ToUnicode, and Base-14 Helvetica), is_variation_selector, and encode_winansi
//! [POS]: TrueType font metrics, PDF Type0 embedding, and deterministic subsetting layer of engine-native; replaces PyMuPDF font measurement and subsetting for canvas.rs and downstream native engines
//! [PROTOCOL]: Update this header on change, then check ../README.md

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use sha2::{Digest, Sha256};
use subsetter::GlyphRemapper;
use ttf_parser::cmap::{self, GlyphVariationResult};
use ttf_parser::{Face, GlyphId, name_id};

use crate::pdf::{Dictionary, Document, Object, ObjectId, PdfError, Stream, filter};

const DEFAULT_CID_WIDTH: i64 = 1000;
const DEFAULT_CAP_HEIGHT: i64 = 700;
const DEFAULT_STEM_V: i64 = 80;
const NON_SYMBOLIC_FLAG: i64 = 32;
const MAX_PS_NAME_BYTES: usize = 120;
const MAX_BFCHAR_BLOCK: usize = 100;
const MAX_SYNTHETIC_CID: u16 = 0xFFFE;
const MAX_DEREF_DEPTH: usize = 32;

const CMAP_HEAD: &str = "/CIDInit /ProcSet findresource begin\n\
12 dict begin\n\
begincmap\n\
/CIDSystemInfo <</Registry(Adobe)/Ordering(UCS)/Supplement 0>> def\n\
/CMapName /Adobe-Identity-UCS def\n\
/CMapType 2 def\n\
1 begincodespacerange\n\
<0000> <FFFF>\n\
endcodespacerange\n";

const CMAP_TAIL: &str = "endcmap\n\
CMapName currentdict /CMap defineresource pop\n\
end\n\
end\n";

// ============================================================================
// Unicode & WinAnsi helpers
// ============================================================================

/// Returns whether `cp` is a Unicode Variation Selector (VS1..VS16 or VS17..VS256).
#[inline]
pub fn is_variation_selector(cp: char) -> bool {
    matches!(cp, '\u{FE00}'..='\u{FE0F}' | '\u{E0100}'..='\u{E01EF}')
}

/// Encodes `text` into single-byte WinAnsiEncoding for Standard 14 fonts such as `/Helvetica`.
///
/// Variation selectors are skipped; unrepresentable characters are replaced with `b'?'`.
pub fn encode_winansi(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    for ch in text.chars() {
        if is_variation_selector(ch) {
            continue;
        }
        let code = ch as u32;
        let byte = match code {
            0x20..=0x7E | 0xA0..=0xFF => code as u8,
            0x20AC => 0x80, // €
            0x201A => 0x82, // ‚
            0x0192 => 0x83, // ƒ
            0x201E => 0x84, // „
            0x2026 => 0x85, // …
            0x2020 => 0x86, // †
            0x2021 => 0x87, // ‡
            0x02C6 => 0x88, // ˆ
            0x2030 => 0x89, // ‰
            0x0160 => 0x8A, // Š
            0x2039 => 0x8B, // ‹
            0x0152 => 0x8C, // Œ
            0x017D => 0x8E, // Ž
            0x2018 => 0x91, // ‘
            0x2019 => 0x92, // ’
            0x201C => 0x93, // “
            0x201D => 0x94, // ”
            0x2022 => 0x95, // •
            0x2013 => 0x96, // –
            0x2014 => 0x97, // —
            0x02DC => 0x98, // ˜
            0x2122 => 0x99, // ™
            0x0161 => 0x9A, // š
            0x203A => 0x9B, // ›
            0x0153 => 0x9C, // œ
            0x017E => 0x9E, // ž
            0x0178 => 0x9F, // Ÿ
            _ => b'?',
        };
        out.push(byte);
    }
    out
}

fn font_err(message: impl Into<String>) -> PdfError {
    PdfError::Syntax {
        offset: 0,
        message: message.into(),
    }
}

// ============================================================================
// FontFace (TrueType metrics & cmap resolution)
// ============================================================================

/// A validated TrueType (`glyf`) font face with PyMuPDF-compatible metrics and zero-copy cmap lookup.
#[derive(Debug, Clone)]
pub struct FontFace {
    bytes: Arc<[u8]>,
    units_per_em: u16,
    num_glyphs: u16,
    ascender_units: i16,
    descender_units: i16,
    global_bbox: [i16; 4],
    cap_height_units: Option<i16>,
    italic_angle: f32,
    postscript_name: String,
    advances: Vec<u16>,
    cmap_range: Option<Range<usize>>,
}

impl FontFace {
    /// Loads and validates a TrueType (`glyf`) font file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, PdfError> {
        let data = std::fs::read(path)?;
        Self::from_bytes(Arc::from(data))
    }

    /// Parses and validates a TrueType (`glyf`) font from an in-memory byte buffer.
    ///
    /// Rejects non-TrueType (e.g. CFF/OTF) fonts because Scheme B emits `CIDFontType2` + `FontFile2`.
    pub fn from_bytes(bytes: Arc<[u8]>) -> Result<Self, PdfError> {
        let face = Face::parse(&bytes, 0)
            .map_err(|err| font_err(format!("failed to parse TrueType font: {err}")))?;

        if face.tables().glyf.is_none() {
            return Err(font_err(
                "unsupported font format: TrueType 'glyf' table is required (CFF/OTF fonts are not supported)",
            ));
        }

        let units_per_em = face.units_per_em();
        if units_per_em == 0 {
            return Err(font_err("invalid TrueType font: units_per_em is 0"));
        }

        let num_glyphs = face.number_of_glyphs();
        if num_glyphs == 0 {
            return Err(font_err("invalid TrueType font: number_of_glyphs is 0"));
        }

        let ascender_units = face.ascender();
        let descender_units = face.descender();
        let bbox = face.global_bounding_box();
        let global_bbox = [bbox.x_min, bbox.y_min, bbox.x_max, bbox.y_max];
        let cap_height_units = face.capital_height().filter(|&h| h > 0);
        let raw_italic = face.italic_angle();
        let italic_angle = if raw_italic.is_finite() { raw_italic } else { 0.0 };
        let postscript_name = extract_postscript_name(&face);

        let mut advances = Vec::with_capacity(usize::from(num_glyphs));
        for gid in 0..num_glyphs {
            let adv = face.glyph_hor_advance(GlyphId(gid)).unwrap_or(0);
            advances.push(adv);
        }

        let cmap_range = find_sfnt_table(&bytes, b"cmap");

        Ok(FontFace {
            bytes,
            units_per_em,
            num_glyphs,
            ascender_units,
            descender_units,
            global_bbox,
            cap_height_units,
            italic_angle,
            postscript_name,
            advances,
            cmap_range,
        })
    }

    /// Raw font bytes backing this face.
    pub fn bytes(&self) -> &Arc<[u8]> {
        &self.bytes
    }

    /// Font design units per em (`head.unitsPerEm`).
    #[inline]
    pub fn units_per_em(&self) -> u16 {
        self.units_per_em
    }

    /// Number of glyphs declared in `maxp`.
    #[inline]
    pub fn num_glyphs(&self) -> u16 {
        self.num_glyphs
    }

    /// Ascender in em units (`face.ascender() / upem`), matching `pymupdf.Font.ascender`.
    #[inline]
    pub fn ascender(&self) -> f32 {
        f32::from(self.ascender_units) / f32::from(self.units_per_em)
    }

    /// Descender in em units (`face.descender() / upem`), matching `pymupdf.Font.descender`.
    #[inline]
    pub fn descender(&self) -> f32 {
        f32::from(self.descender_units) / f32::from(self.units_per_em)
    }

    /// Font bounding box `[x_min, y_min, x_max, y_max]` scaled to PDF 1/1000-em units.
    #[inline]
    pub fn font_bbox(&self) -> [f32; 4] {
        let scale = 1000.0 / f32::from(self.units_per_em);
        [
            f32::from(self.global_bbox[0]) * scale,
            f32::from(self.global_bbox[1]) * scale,
            f32::from(self.global_bbox[2]) * scale,
            f32::from(self.global_bbox[3]) * scale,
        ]
    }

    /// Italic angle in degrees from the `post` table.
    #[inline]
    pub fn italic_angle(&self) -> f32 {
        self.italic_angle
    }

    /// Sanitized PostScript name from the `name` table (or `"EmbeddedFont"`).
    #[inline]
    pub fn postscript_name(&self) -> String {
        self.postscript_name.clone()
    }

    /// Looks up the glyph ID for `cp` in Unicode `cmap` subtables (`0` if missing or variation selector).
    #[inline]
    pub fn has_glyph(&self, cp: char) -> u16 {
        if is_variation_selector(cp) {
            return 0;
        }
        let Some(table) = self.cmap_table() else {
            return 0;
        };
        cmap_glyph_index(table, cp).unwrap_or(0)
    }

    /// Resolves a Unicode Variation Sequence `(base, variation)` via `cmap` format 14.
    ///
    /// Returns `Some(gid)` (non-zero) when the font explicitly defines the variation or delegates
    /// to the default glyph for `base`; returns `None` when no format-14 mapping exists.
    #[inline]
    pub fn glyph_variation_index(&self, base: char, variation: char) -> Option<u16> {
        let table = self.cmap_table()?;
        cmap_variation_index(table, base, variation)
    }

    /// Horizontal advance of `gid` in raw design units (`0` if out of bounds).
    #[inline]
    pub fn glyph_hor_advance(&self, gid: u16) -> u16 {
        self.advances.get(usize::from(gid)).copied().unwrap_or(0)
    }

    /// Horizontal advance of `gid` in points at `size`.
    #[inline]
    pub fn glyph_width(&self, gid: u16, size: f32) -> f32 {
        f32::from(self.glyph_hor_advance(gid)) / f32::from(self.units_per_em) * size
    }

    /// Horizontal advance of `cp` in points at `size` (matching `pymupdf.Font.text_length` for a char).
    ///
    /// Variation selectors have zero advance; missing glyphs use `.notdef` (GID 0) advance.
    #[inline]
    pub fn char_width(&self, cp: char, size: f32) -> f32 {
        if is_variation_selector(cp) {
            return 0.0;
        }
        let gid = self.has_glyph(cp);
        self.glyph_width(gid, size)
    }

    /// Total unkerned advance width of `text` in points at `size`, matching `pymupdf.Font.text_length`.
    ///
    /// Handles Unicode variation sequences via `cmap` format 14 and skips stray variation selectors
    /// so they never contribute `.notdef` width.
    pub fn text_length(&self, text: &str, size: f32) -> f32 {
        let cmap = self.cmap_table();
        let inv_upem = 1.0 / f32::from(self.units_per_em);
        let mut total = 0.0f32;
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            if is_variation_selector(ch) {
                continue;
            }
            let gid = resolve_char_gid(cmap, ch, &mut chars);
            let adv = self.glyph_hor_advance(gid);
            total += f32::from(adv) * inv_upem * size;
        }
        total
    }

    #[inline]
    fn cmap_table(&self) -> Option<cmap::Table<'_>> {
        let range = self.cmap_range.as_ref()?;
        let slice = self.bytes.get(range.clone())?;
        cmap::Table::parse(slice)
    }

    /// Width of `gid` in PDF 1/1000-em integer units, rounded half-up to match MuPDF.
    #[inline]
    fn pdf_width_1000(&self, gid: u16) -> i64 {
        let adv = f64::from(self.glyph_hor_advance(gid));
        let upem = f64::from(self.units_per_em);
        ((adv * 1000.0 / upem) + 0.5).floor() as i64
    }

    /// Ascent scaled to 1/1000-em and truncated toward zero, matching MuPDF `/FontDescriptor /Ascent`.
    #[inline]
    fn pdf_ascent_1000(&self) -> i64 {
        (f64::from(self.ascender_units) * 1000.0 / f64::from(self.units_per_em)) as i64
    }

    /// Descent scaled to 1/1000-em and truncated toward zero, matching MuPDF `/FontDescriptor /Descent`.
    #[inline]
    fn pdf_descent_1000(&self) -> i64 {
        (f64::from(self.descender_units) * 1000.0 / f64::from(self.units_per_em)) as i64
    }

    /// CapHeight scaled to 1/1000-em and truncated toward zero (falls back to 700).
    #[inline]
    fn pdf_cap_height_1000(&self) -> i64 {
        match self.cap_height_units {
            Some(cap) => (f64::from(cap) * 1000.0 / f64::from(self.units_per_em)) as i64,
            None => DEFAULT_CAP_HEIGHT,
        }
    }
}

#[inline]
fn cmap_glyph_index(table: cmap::Table<'_>, cp: char) -> Option<u16> {
    let code = u32::from(cp);
    for subtable in table.subtables {
        if !subtable.is_unicode() {
            continue;
        }
        if let Some(gid) = subtable.glyph_index(code) {
            return Some(gid.0);
        }
    }
    None
}

#[inline]
fn cmap_variation_index(table: cmap::Table<'_>, base: char, variation: char) -> Option<u16> {
    let base_code = u32::from(base);
    let vs_code = u32::from(variation);
    for subtable in table.subtables {
        if let cmap::Format::UnicodeVariationSequences(ref fmt14) = subtable.format {
            return match fmt14.glyph_index(base_code, vs_code)? {
                GlyphVariationResult::Found(gid) if gid.0 != 0 => Some(gid.0),
                GlyphVariationResult::UseDefault => cmap_glyph_index(table, base).filter(|&g| g != 0),
                _ => None,
            };
        }
    }
    None
}

#[inline]
fn resolve_char_gid(
    cmap: Option<cmap::Table<'_>>,
    ch: char,
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
) -> u16 {
    let Some(table) = cmap else {
        // Consume any trailing variation selector so callers stay synchronized.
        if chars.peek().is_some_and(|&c| is_variation_selector(c)) {
            let _ = chars.next();
        }
        return 0;
    };
    if let Some(&vs) = chars.peek().filter(|&&c| is_variation_selector(c)) {
        let _ = chars.next();
        if let Some(gid) = cmap_variation_index(table, ch, vs) {
            return gid;
        }
    }
    cmap_glyph_index(table, ch).unwrap_or(0)
}

fn find_sfnt_table(bytes: &[u8], tag: &[u8; 4]) -> Option<Range<usize>> {
    let dir = if bytes.starts_with(b"ttcf") {
        let off = be32(bytes, 12)? as usize;
        (off < bytes.len()).then_some(off)?
    } else {
        0
    };
    let num_tables = usize::from(be16(bytes, dir.checked_add(4)?)?);
    let table_dir = dir.checked_add(12)?;
    for i in 0..num_tables {
        let rec = table_dir.checked_add(i.checked_mul(16)?)?;
        if bytes.get(rec..rec.checked_add(4)?)? == tag {
            let start = be32(bytes, rec.checked_add(8)?)? as usize;
            let len = be32(bytes, rec.checked_add(12)?)? as usize;
            let end = start.checked_add(len)?;
            return (end <= bytes.len()).then_some(start..end);
        }
    }
    None
}

#[inline]
fn be16(bytes: &[u8], at: usize) -> Option<u16> {
    let slice = bytes.get(at..at.checked_add(2)?)?;
    Some(u16::from_be_bytes([slice[0], slice[1]]))
}

#[inline]
fn be32(bytes: &[u8], at: usize) -> Option<u32> {
    let slice = bytes.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn extract_postscript_name(face: &Face<'_>) -> String {
    let mut fallback: Option<String> = None;
    for name in face.names() {
        if name.name_id != name_id::POST_SCRIPT_NAME {
            continue;
        }
        if name.is_unicode() {
            if let Some(decoded) = name.to_string() {
                let clean = sanitize_pdf_name(&decoded);
                if !clean.is_empty() {
                    return clean;
                }
            }
        } else if fallback.is_none() {
            let raw = name
                .to_string()
                .unwrap_or_else(|| String::from_utf8_lossy(name.name).into_owned());
            let clean = sanitize_pdf_name(&raw);
            if !clean.is_empty() {
                fallback = Some(clean);
            }
        }
    }
    fallback.unwrap_or_else(|| "EmbeddedFont".to_string())
}

fn sanitize_pdf_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_PS_NAME_BYTES));
    for b in raw.bytes() {
        if out.len() >= MAX_PS_NAME_BYTES {
            break;
        }
        let is_delim = matches!(
            b,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%' | b'#'
        );
        if (0x21..=0x7E).contains(&b) && !is_delim {
            out.push(b as char);
        }
    }
    out
}

// ============================================================================
// FontRegistry (Scheme B: CID = original GID + Flate CIDToGIDMap + subsetter)
// ============================================================================

struct RegisteredFont {
    face: Arc<FontFace>,
    type0_id: ObjectId,
    cidfont_id: ObjectId,
    descriptor_id: ObjectId,
    fontfile_id: ObjectId,
    cidtogid_id: ObjectId,
    tounicode_id: ObjectId,
    widths_id: ObjectId,
    /// Real original GIDs (`< face.num_glyphs()`) used across all pages.
    used_gids: BTreeSet<u16>,
    /// Per-original-GID frequency count of written Unicode scalar values.
    char_counts: BTreeMap<u16, BTreeMap<char, usize>>,
    /// Synthetic CIDs (`>= face.num_glyphs()`) allocated for missing glyphs in invisible OCR text.
    missing_char_to_cid: HashMap<char, u16>,
    synthetic_cids: BTreeMap<u16, char>,
    next_synthetic_cid: u16,
}

impl RegisteredFont {
    fn new(doc: &mut Document, face: Arc<FontFace>) -> Self {
        let type0_id = doc.reserve_object_id();
        let cidfont_id = doc.reserve_object_id();
        let descriptor_id = doc.reserve_object_id();
        let fontfile_id = doc.reserve_object_id();
        let cidtogid_id = doc.reserve_object_id();
        let tounicode_id = doc.reserve_object_id();
        let widths_id = doc.reserve_object_id();

        let mut used_gids = BTreeSet::new();
        used_gids.insert(0);

        let next_synthetic_cid = face.num_glyphs();

        RegisteredFont {
            face,
            type0_id,
            cidfont_id,
            descriptor_id,
            fontfile_id,
            cidtogid_id,
            tounicode_id,
            widths_id,
            used_gids,
            char_counts: BTreeMap::new(),
            missing_char_to_cid: HashMap::new(),
            synthetic_cids: BTreeMap::new(),
            next_synthetic_cid,
        }
    }

    fn encode(&mut self, text: &str, synthesize_missing: bool) -> Vec<u8> {
        let face = Arc::clone(&self.face);
        let cmap = face.cmap_table();
        let mut out = Vec::with_capacity(text.len().saturating_mul(2));
        let mut chars = text.chars().peekable();

        while let Some(ch) = chars.next() {
            if is_variation_selector(ch) {
                continue;
            }
            let gid = resolve_char_gid(cmap, ch, &mut chars);
            let cid = if gid != 0 {
                self.used_gids.insert(gid);
                *self
                    .char_counts
                    .entry(gid)
                    .or_default()
                    .entry(ch)
                    .or_insert(0) += 1;
                gid
            } else if synthesize_missing {
                self.alloc_synthetic_cid(ch)
            } else {
                // Keep GID 0 (.notdef) without recording a ToUnicode entry so missing visible glyphs
                // read back as U+FFFD and remain detectable by the quality gate.
                self.used_gids.insert(0);
                0
            };
            out.extend_from_slice(&cid.to_be_bytes());
        }
        out
    }

    fn alloc_synthetic_cid(&mut self, ch: char) -> u16 {
        if let Some(&existing) = self.missing_char_to_cid.get(&ch) {
            return existing;
        }
        if self.next_synthetic_cid <= MAX_SYNTHETIC_CID {
            let cid = self.next_synthetic_cid;
            self.next_synthetic_cid = self.next_synthetic_cid.saturating_add(1);
            self.missing_char_to_cid.insert(ch, cid);
            self.synthetic_cids.insert(cid, ch);
            cid
        } else {
            0
        }
    }
}

/// Manages shared embedded TrueType (`Type0` / `CIDFontType2`) fonts and Base-14 `/Helvetica`
/// across all pages of a PDF `Document`.
///
/// Uses Scheme B: content streams encode `CID = original GID` immediately per page, and
/// [`FontRegistry::finish_and_subset`] subsets each font deterministically via `subsetter`,
/// emitting a Flate-compressed `/CIDToGIDMap`, compact `/W`, and frequency-resolved `/ToUnicode`.
#[derive(Default)]
pub struct FontRegistry {
    /// Deterministic insertion/key order via `BTreeMap` so emitted PDF bytes are reproducible.
    fonts: BTreeMap<String, RegisteredFont>,
    helvetica_id: Option<ObjectId>,
    dirty: bool,
}

impl FontRegistry {
    /// Creates an empty registry for one target `Document`.
    pub fn new() -> Self {
        FontRegistry {
            fonts: BTreeMap::new(),
            helvetica_id: None,
            dirty: false,
        }
    }

    /// True if any registered TrueType font has not yet been finalized/subsetted into the document.
    pub fn has_pending(&self) -> bool {
        self.dirty && !self.fonts.is_empty()
    }

    /// Returns the registered `FontFace` for `pdf_name`, if present.
    pub fn face(&self, pdf_name: &str) -> Option<&Arc<FontFace>> {
        self.fonts.get(pdf_name).map(|entry| &entry.face)
    }

    /// Returns the reserved `/Type0` `ObjectId` for `pdf_name`, if registered.
    pub fn font_id(&self, pdf_name: &str) -> Option<ObjectId> {
        self.fonts.get(pdf_name).map(|entry| entry.type0_id)
    }

    /// Reserves placeholder indirect object IDs in `doc` on first use of `pdf_name` and returns
    /// its `/Type0` font `ObjectId`. Subsequent calls with the same `pdf_name` return the cached ID.
    pub fn register(
        &mut self,
        doc: &mut Document,
        pdf_name: &str,
        face: Arc<FontFace>,
    ) -> Result<ObjectId, PdfError> {
        if pdf_name.is_empty() {
            return Err(font_err("PDF font resource name must not be empty"));
        }
        if let Some(existing) = self.fonts.get(pdf_name) {
            if !Arc::ptr_eq(&existing.face, &face) && existing.face.bytes.as_ref() != face.bytes.as_ref() {
                return Err(font_err(format!(
                    "font resource name '{pdf_name}' is already bound to a different font face"
                )));
            }
            return Ok(existing.type0_id);
        }
        let entry = RegisteredFont::new(doc, face);
        let type0_id = entry.type0_id;
        self.fonts.insert(pdf_name.to_string(), entry);
        self.dirty = true;
        Ok(type0_id)
    }

    /// Ensures `pdf_name` is registered in `doc` and linked into `page_id`'s private `/Resources /Font`.
    ///
    /// Clones indirect or inherited `/Resources` and `/Font` dictionaries before mutating so shared
    /// dictionaries belonging to other pages are never modified.
    pub fn use_on_page(
        &mut self,
        doc: &mut Document,
        page_id: ObjectId,
        pdf_name: &str,
        face: Arc<FontFace>,
    ) -> Result<ObjectId, PdfError> {
        let type0_id = self.register(doc, pdf_name, face)?;
        attach_page_font(doc, page_id, pdf_name, type0_id)?;
        Ok(type0_id)
    }

    /// Ensures a shared Standard 14 `/Helvetica` (`/WinAnsiEncoding`) font exists in `doc` and is
    /// linked under `/<pdf_name>` in `page_id`'s private `/Resources /Font`.
    pub fn ensure_helvetica(
        &mut self,
        doc: &mut Document,
        page_id: ObjectId,
        pdf_name: &str,
    ) -> Result<ObjectId, PdfError> {
        if pdf_name.is_empty() {
            return Err(font_err("PDF font resource name must not be empty"));
        }
        let helv_id = match self.helvetica_id {
            Some(id) => id,
            None => {
                let mut dict = Dictionary::new();
                dict.set("Type", Object::Name(b"Font".to_vec()));
                dict.set("Subtype", Object::Name(b"Type1".to_vec()));
                dict.set("BaseFont", Object::Name(b"Helvetica".to_vec()));
                dict.set("Encoding", Object::Name(b"WinAnsiEncoding".to_vec()));
                let id = doc.add_object(dict);
                self.helvetica_id = Some(id);
                id
            }
        };
        attach_page_font(doc, page_id, pdf_name, helv_id)?;
        Ok(helv_id)
    }

    /// Encodes `text` as a big-endian 2-byte CID sequence (`CID = original GID`) for `pdf_name`.
    ///
    /// Resolves Unicode variation sequences via `cmap` format 14, skips stray variation selectors,
    /// and records per-GID character frequencies for `/ToUnicode` generation. Missing glyphs encode
    /// as CID `0` (`.notdef`) without a `/ToUnicode` override.
    pub fn encode_text(&mut self, pdf_name: &str, text: &str) -> Result<Vec<u8>, PdfError> {
        let entry = self
            .fonts
            .get_mut(pdf_name)
            .ok_or_else(|| font_err(format!("font '{pdf_name}' is not registered")))?;
        self.dirty = true;
        Ok(entry.encode(text, false))
    }

    /// Encodes `text` like [`FontRegistry::encode_text`], but allocates a unique synthetic CID
    /// (mapping to GID `0` in `/CIDToGIDMap` and back to the exact character in `/ToUnicode`) for
    /// any character absent from the font's `cmap`.
    ///
    /// Intended for invisible OCR text layers (`3 Tr`) so 100% of recognized characters survive
    /// text extraction even when the font lacks a glyph.
    pub fn encode_text_with_missing_cids(
        &mut self,
        pdf_name: &str,
        text: &str,
    ) -> Result<Vec<u8>, PdfError> {
        let entry = self
            .fonts
            .get_mut(pdf_name)
            .ok_or_else(|| font_err(format!("font '{pdf_name}' is not registered")))?;
        self.dirty = true;
        Ok(entry.encode(text, true))
    }

    /// Subsets every registered font and writes its complete Type0 object graph into `doc`.
    /// Idempotent when called repeatedly without intervening text draws.
    pub fn finish_and_subset(&mut self, doc: &mut Document) -> Result<(), PdfError> {
        if !self.dirty {
            return Ok(());
        }
        for (pdf_name, entry) in &self.fonts {
            emit_registered_font(doc, pdf_name, entry)?;
        }
        self.dirty = false;
        Ok(())
    }
}

// ============================================================================
// Page resource copy-on-write attachment
// ============================================================================

/// Links `/<pdf_name> -> font_id` into `page_id`'s private `/Resources /Font` dictionary without
/// mutating any indirect or inherited `/Resources` or `/Font` dictionary shared with other pages.
fn attach_page_font(
    doc: &mut Document,
    page_id: ObjectId,
    pdf_name: &str,
    font_id: ObjectId,
) -> Result<(), PdfError> {
    // Verify `page_id` points to a dictionary before reading/cloning resources.
    let _ = doc.get_dictionary(page_id)?;

    // Resolve nearest-ancestor `/Resources` (own or inherited), cloning if indirect or inherited.
    let own_direct_resources = doc
        .get_dictionary(page_id)?
        .get(b"Resources")
        .ok()
        .is_some_and(|o| matches!(o, Object::Dictionary(_)));

    if !own_direct_resources {
        let cloned_res = match doc.get_inheritable(page_id, b"Resources") {
            Some(obj) => resolve_dict_clone(doc, obj),
            None => Dictionary::new(),
        };
        let page_dict = doc.get_dictionary_mut(page_id)?;
        page_dict.set("Resources", Object::Dictionary(cloned_res));
    }

    // Check whether `/Resources /Font` is an indirect reference that must be cloned privately.
    let indirect_font_dict = {
        let page_dict = doc.get_dictionary(page_id)?;
        let res_dict = page_dict.get(b"Resources")?.as_dict()?;
        match res_dict.get(b"Font").ok() {
            Some(Object::Reference(id)) => Some(*id),
            _ => None,
        }
    };

    if let Some(font_dict_id) = indirect_font_dict {
        let cloned_fonts = resolve_dict_clone(doc, &Object::Reference(font_dict_id));
        let page_dict = doc.get_dictionary_mut(page_id)?;
        let res_dict = page_dict.get_mut(b"Resources")?.as_dict_mut()?;
        res_dict.set("Font", Object::Dictionary(cloned_fonts));
    }

    // Mutate `page_id`'s now-private `/Resources /Font` dictionary.
    let page_dict = doc.get_dictionary_mut(page_id)?;
    let res_dict = page_dict.get_mut(b"Resources")?.as_dict_mut()?;
    let need_new_font_dict = !matches!(res_dict.get(b"Font").ok(), Some(Object::Dictionary(_)));
    if need_new_font_dict {
        res_dict.set("Font", Object::Dictionary(Dictionary::new()));
    }
    let font_dict = res_dict.get_mut(b"Font")?.as_dict_mut()?;
    font_dict.set(pdf_name.as_bytes(), Object::Reference(font_id));
    doc.bump_epoch();
    Ok(())
}

fn resolve_dict_clone(doc: &Document, obj: &Object) -> Dictionary {
    let mut current = obj;
    let mut seen = HashSet::new();
    for _ in 0..MAX_DEREF_DEPTH {
        match current {
            Object::Dictionary(d) => return d.clone(),
            Object::Reference(id) => {
                if !seen.insert(id.0) {
                    return Dictionary::new();
                }
                match doc.get_object(*id) {
                    Ok(next) => current = next,
                    Err(_) => return Dictionary::new(),
                }
            }
            _ => return Dictionary::new(),
        }
    }
    Dictionary::new()
}

// ============================================================================
// Scheme B object emission
// ============================================================================

fn emit_registered_font(
    doc: &mut Document,
    pdf_name: &str,
    entry: &RegisteredFont,
) -> Result<(), PdfError> {
    let face = &entry.face;

    // 1. Deterministic sorted list of real original GIDs (always including 0 .notdef).
    let mut sorted_gids: Vec<u16> = entry.used_gids.iter().copied().collect();
    if sorted_gids.first().copied() != Some(0) {
        sorted_gids.insert(0, 0);
    }

    // 2. Deterministic 6-letter uppercase subset tag from SHA-256 of (ps_name, sorted_gids, synthetic_cids).
    let ps_name = face.postscript_name();
    let tag = compute_subset_tag(&ps_name, &sorted_gids, &entry.synthetic_cids);
    let subset_font_name = format!("{tag}+{ps_name}");
    let subset_font_name_bytes = subset_font_name.into_bytes();

    // 3. Deterministic TrueType subsetting.
    let remapper = GlyphRemapper::new_from_glyphs_sorted(&sorted_gids);
    let subset_bytes = subsetter::subset(face.bytes(), 0, &remapper).map_err(|err| {
        font_err(format!("failed to subset TrueType font '{pdf_name}': {err}"))
    })?;

    // 4. Flate-compressed /FontFile2 stream.
    let compressed_ttf = filter::encode_flate(&subset_bytes)?;
    let mut fontfile_dict = Dictionary::new();
    fontfile_dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
    fontfile_dict.set("Length1", subset_bytes.len() as i64);
    doc.set_object(entry.fontfile_id, Stream::new(fontfile_dict, compressed_ttf));

    // 5. Flate-compressed /CIDToGIDMap stream (big-endian u16 per CID 0..=max_cid).
    let max_real_cid = sorted_gids.last().copied().unwrap_or(0);
    let max_syn_cid = entry.synthetic_cids.keys().next_back().copied().unwrap_or(0);
    let max_cid = max_real_cid.max(max_syn_cid);
    let mut cid_to_gid_raw = vec![0u8; (usize::from(max_cid) + 1) * 2];
    for &orig_gid in &sorted_gids {
        let new_gid = remapper.get(orig_gid).unwrap_or(0);
        let pos = usize::from(orig_gid) * 2;
        cid_to_gid_raw[pos..pos + 2].copy_from_slice(&new_gid.to_be_bytes());
    }
    let compressed_cidmap = filter::encode_flate(&cid_to_gid_raw)?;
    let mut cidmap_dict = Dictionary::new();
    cidmap_dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
    doc.set_object(entry.cidtogid_id, Stream::new(cidmap_dict, compressed_cidmap));

    // 6. Compact /W array: consecutive CIDs grouped as `start [w0 w1 ...]`.
    let w_array = build_widths_array(face, &sorted_gids, &entry.synthetic_cids);
    doc.set_object(entry.widths_id, Object::Array(w_array));

    // 7. /FontDescriptor dictionary with finite-float validation.
    let bbox = face.font_bbox();
    for (idx, val) in bbox.iter().enumerate() {
        if !val.is_finite() {
            return Err(font_err(format!(
                "non-finite FontBBox[{idx}] value in font '{pdf_name}'"
            )));
        }
    }
    let italic_angle = face.italic_angle();
    if !italic_angle.is_finite() {
        return Err(font_err(format!(
            "non-finite ItalicAngle value in font '{pdf_name}'"
        )));
    }
    let italic_obj = if italic_angle == 0.0 {
        Object::Integer(0)
    } else {
        Object::Real(italic_angle)
    };

    let mut descriptor = Dictionary::new();
    descriptor.set("Type", Object::Name(b"FontDescriptor".to_vec()));
    descriptor.set("FontName", Object::Name(subset_font_name_bytes.clone()));
    descriptor.set("Flags", NON_SYMBOLIC_FLAG);
    descriptor.set(
        "FontBBox",
        Object::Array(bbox.into_iter().map(Object::Real).collect()),
    );
    descriptor.set("ItalicAngle", italic_obj);
    descriptor.set("Ascent", face.pdf_ascent_1000());
    descriptor.set("Descent", face.pdf_descent_1000());
    descriptor.set("CapHeight", face.pdf_cap_height_1000());
    descriptor.set("StemV", DEFAULT_STEM_V);
    descriptor.set("FontFile2", Object::Reference(entry.fontfile_id));
    doc.set_object(entry.descriptor_id, descriptor);

    // 8. /CIDFontType2 dictionary.
    let mut cid_system_info = Dictionary::new();
    cid_system_info.set("Registry", Object::string_literal(b"Adobe"));
    cid_system_info.set("Ordering", Object::string_literal(b"Identity"));
    cid_system_info.set("Supplement", 0i64);

    let mut cidfont = Dictionary::new();
    cidfont.set("Type", Object::Name(b"Font".to_vec()));
    cidfont.set("Subtype", Object::Name(b"CIDFontType2".to_vec()));
    cidfont.set("BaseFont", Object::Name(subset_font_name_bytes.clone()));
    cidfont.set("CIDSystemInfo", Object::Dictionary(cid_system_info));
    cidfont.set("FontDescriptor", Object::Reference(entry.descriptor_id));
    cidfont.set("DW", DEFAULT_CID_WIDTH);
    cidfont.set("W", Object::Reference(entry.widths_id));
    cidfont.set("CIDToGIDMap", Object::Reference(entry.cidtogid_id));
    doc.set_object(entry.cidfont_id, cidfont);

    // 9. Flate-compressed /ToUnicode CMap stream.
    let tounicode_raw = build_tounicode_cmap(&entry.char_counts, &entry.synthetic_cids);
    let compressed_tounicode = filter::encode_flate(&tounicode_raw)?;
    let mut tounicode_dict = Dictionary::new();
    tounicode_dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
    doc.set_object(
        entry.tounicode_id,
        Stream::new(tounicode_dict, compressed_tounicode),
    );

    // 10. /Type0 top-level font dictionary.
    let mut type0 = Dictionary::new();
    type0.set("Type", Object::Name(b"Font".to_vec()));
    type0.set("Subtype", Object::Name(b"Type0".to_vec()));
    type0.set("BaseFont", Object::Name(subset_font_name_bytes));
    type0.set("Encoding", Object::Name(b"Identity-H".to_vec()));
    type0.set(
        "DescendantFonts",
        Object::Array(vec![Object::Reference(entry.cidfont_id)]),
    );
    type0.set("ToUnicode", Object::Reference(entry.tounicode_id));
    doc.set_object(entry.type0_id, type0);

    Ok(())
}

fn compute_subset_tag(
    ps_name: &str,
    sorted_gids: &[u16],
    synthetic_cids: &BTreeMap<u16, char>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(ps_name.as_bytes());
    hasher.update([0u8]);
    for &gid in sorted_gids {
        hasher.update(gid.to_be_bytes());
    }
    if !synthetic_cids.is_empty() {
        hasher.update([0xFFu8, 0xFFu8]);
        for (&cid, &ch) in synthetic_cids {
            hasher.update(cid.to_be_bytes());
            hasher.update((ch as u32).to_be_bytes());
        }
    }
    let digest = hasher.finalize();
    let mut tag = String::with_capacity(6);
    for &byte in &digest[..6] {
        tag.push((b'A' + (byte % 26)) as char);
    }
    tag
}

/// Builds a compact PDF `/W` array omitting widths equal to `/DW` (1000) and grouping consecutive
/// CIDs into `start [w0 w1 ...]` runs.
fn build_widths_array(
    face: &FontFace,
    sorted_gids: &[u16],
    synthetic_cids: &BTreeMap<u16, char>,
) -> Vec<Object> {
    let notdef_w = face.pdf_width_1000(0);
    let mut pairs: Vec<(u16, i64)> = Vec::with_capacity(sorted_gids.len() + synthetic_cids.len());

    for &gid in sorted_gids {
        let w = face.pdf_width_1000(gid);
        if w != DEFAULT_CID_WIDTH {
            pairs.push((gid, w));
        }
    }
    if notdef_w != DEFAULT_CID_WIDTH {
        for &syn_cid in synthetic_cids.keys() {
            pairs.push((syn_cid, notdef_w));
        }
    }

    let mut out = Vec::new();
    let mut idx = 0;
    while idx < pairs.len() {
        let start_cid = pairs[idx].0;
        let mut run = vec![Object::Integer(pairs[idx].1)];
        let mut prev_cid = start_cid;
        idx += 1;
        while idx < pairs.len() && u32::from(pairs[idx].0) == u32::from(prev_cid) + 1 {
            run.push(Object::Integer(pairs[idx].1));
            prev_cid = pairs[idx].0;
            idx += 1;
        }
        out.push(Object::Integer(i64::from(start_cid)));
        out.push(Object::Array(run));
    }
    out
}

/// Builds a `/ToUnicode` CMap stream where each CID maps to the most frequently written character
/// (tie-breaking on lowest Unicode scalar value), emitted in UTF-16BE with at most 100 entries
/// per `beginbfchar`/`endbfchar` block.
fn build_tounicode_cmap(
    char_counts: &BTreeMap<u16, BTreeMap<char, usize>>,
    synthetic_cids: &BTreeMap<u16, char>,
) -> Vec<u8> {
    let mut resolved: BTreeMap<u16, char> = BTreeMap::new();

    for (&gid, counts) in char_counts {
        if gid == 0 {
            continue;
        }
        if let Some((&best_char, _)) = counts
            .iter()
            .max_by(|&(c1, n1), &(c2, n2)| n1.cmp(n2).then_with(|| c2.cmp(c1)))
        {
            resolved.insert(gid, best_char);
        }
    }

    for (&cid, &ch) in synthetic_cids {
        resolved.insert(cid, ch);
    }

    let entries: Vec<String> = resolved
        .into_iter()
        .map(|(cid, ch)| {
            let mut utf16 = [0u16; 2];
            let units = ch.encode_utf16(&mut utf16);
            let mut dst = String::with_capacity(units.len() * 4);
            for &u in units.iter() {
                dst.push_str(&format!("{u:04X}"));
            }
            format!("<{cid:04X}> <{dst}>")
        })
        .collect();

    let mut body = String::with_capacity(CMAP_HEAD.len() + CMAP_TAIL.len() + entries.len() * 16);
    body.push_str(CMAP_HEAD);
    for chunk in entries.chunks(MAX_BFCHAR_BLOCK) {
        body.push_str(&format!("{} beginbfchar\n", chunk.len()));
        for line in chunk {
            body.push_str(line);
            body.push('\n');
        }
        body.push_str("endbfchar\n");
    }
    body.push_str(CMAP_TAIL);
    body.into_bytes()
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::Tracer;
    use crate::metrics::{self, READ_ALL_FACES};
    use crate::outline;
    use crate::rawdict;
    use std::path::PathBuf;
    use std::sync::atomic::Ordering;

    fn cache_font_path(file_name: &str) -> Option<PathBuf> {
        let home = std::env::var_os("HOME")?;
        let base = PathBuf::from(home).join(".cache");
        for dir in ["brayer", "babeldoc"] {
            let path = base.join(dir).join("fonts").join(file_name);
            if path.is_file() {
                return Some(path);
            }
        }
        None
    }

    fn add_test_page(doc: &mut Document, width: f32, height: f32) -> ObjectId {
        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference((1, 0)));
        page.set(
            "MediaBox",
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(0),
                Object::Real(width),
                Object::Real(height),
            ]),
        );
        let page_id = doc.add_object(page);
        let pages = doc.get_dictionary_mut((1, 0)).unwrap();
        if let Ok(Object::Array(kids)) = pages.get_mut(b"Kids") {
            kids.push(Object::Reference(page_id));
        }
        let count = pages.get_int(b"Count").unwrap_or(0) + 1;
        pages.set("Count", count);
        page_id
    }

    fn hex_encode(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push_str(&format!("{b:02X}"));
        }
        out
    }

    fn extract_all_text(doc: &Document, page_id: ObjectId) -> (String, Vec<u32>, crate::interp::Trace) {
        let trace = Tracer::new(doc).with_ink(true).page(page_id);
        let blocks = rawdict::page_with_options(
            &trace.glyphs,
            &trace.rules,
            &trace.metatext,
            trace.size.0 as f32,
            trace.size.1 as f32,
            false,
        );
        let mut chars = String::new();
        let mut codepoints = Vec::new();
        for block in &blocks {
            for line in &block.lines {
                for span in &line.spans {
                    for ch in &span.chars {
                        codepoints.push(ch.c);
                        if let Some(c) = char::from_u32(ch.c) {
                            chars.push(c);
                        }
                    }
                }
            }
        }
        (chars, codepoints, trace)
    }

    /// Builds a minimal valid OpenType/CFF (`OTTO`) font binary containing `CFF `, `head`, `hhea`,
    /// `hmtx`, and `maxp` tables so `ttf_parser::Face::parse` succeeds and our `glyf` check triggers.
    fn build_minimal_cff_otf() -> Vec<u8> {
        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // major/minor
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes()); // magicNumber
        head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm

        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        hhea[4..6].copy_from_slice(&800i16.to_be_bytes()); // ascender
        hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes()); // descender
        hhea[34..36].copy_from_slice(&1u16.to_be_bytes()); // numberOfHMetrics

        let mut maxp = vec![0u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes()); // version 0.5 (CFF)
        maxp[4..6].copy_from_slice(&1u16.to_be_bytes()); // numGlyphs

        let mut hmtx = vec![0u8; 4];
        hmtx[0..2].copy_from_slice(&500u16.to_be_bytes()); // advanceWidth

        // Minimal valid CFF v1.0 header + Name INDEX + Top DICT INDEX + String INDEX + Global Subr INDEX.
        let cff: Vec<u8> = vec![
            1, 0, 4, 1, // header: major=1, minor=0, hdrSize=4, offSize=1
            0, 1, 1, 1, 2, b'A', // Name INDEX: 1 entry "A"
            0, 1, 1, 1, 1, // Top DICT INDEX: 1 empty entry
            0, 0, // String INDEX: 0 entries
            0, 0, // Global Subr INDEX: 0 entries
        ];

        let tables: [(&[u8; 4], &[u8]); 5] = [
            (b"CFF ", &cff),
            (b"head", &head),
            (b"hhea", &hhea),
            (b"hmtx", &hmtx),
            (b"maxp", &maxp),
        ];

        let num_tables = tables.len() as u16;
        let header_size = 12 + usize::from(num_tables) * 16;
        let mut out = Vec::new();
        out.extend_from_slice(b"OTTO");
        out.extend_from_slice(&num_tables.to_be_bytes());
        out.extend_from_slice(&64u16.to_be_bytes()); // searchRange
        out.extend_from_slice(&2u16.to_be_bytes()); // entrySelector
        out.extend_from_slice(&16u16.to_be_bytes()); // rangeShift

        let mut offset = header_size;
        for (tag, data) in &tables {
            out.extend_from_slice(*tag);
            out.extend_from_slice(&0u32.to_be_bytes()); // checksum
            out.extend_from_slice(&(offset as u32).to_be_bytes());
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            offset += (data.len() + 3) & !3;
        }
        for (_, data) in &tables {
            out.extend_from_slice(data);
            while out.len() % 4 != 0 {
                out.push(0);
            }
        }
        out
    }

    #[test]
    fn rejects_invalid_and_cff_non_truetype_fonts() {
        let bad = FontFace::from_bytes(Arc::from(b"not a font".as_slice()));
        assert!(bad.is_err());

        let cff_bytes = build_minimal_cff_otf();
        // Confirm ttf_parser parses the synthetic CFF font, proving our glyf guard rejects it.
        let parsed = Face::parse(&cff_bytes, 0).expect("synthetic CFF OTF should parse");
        assert!(parsed.tables().glyf.is_none());

        let err = FontFace::from_bytes(Arc::from(cff_bytes)).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("glyf") || msg.contains("TrueType"),
            "unexpected error message for CFF font: {msg}"
        );
    }

    #[test]
    fn sanitize_pdf_name_strips_delimiters_and_whitespace() {
        assert_eq!(sanitize_pdf_name("SourceHanSansCN-Regular"), "SourceHanSansCN-Regular");
        assert_eq!(sanitize_pdf_name("A B/C#D(E)[F]<G>%H"), "ABCDEFGH");
        assert_eq!(sanitize_pdf_name("   \t\n  "), "");
    }

    #[test]
    fn tounicode_frequency_tie_breaking_and_surrogates_and_chunking() {
        let mut counts: BTreeMap<u16, BTreeMap<char, usize>> = BTreeMap::new();
        // GID 10: U+2022 drawn 3 times vs U+00B7 drawn 1 time -> U+2022 wins by frequency.
        counts.insert(10, BTreeMap::from([('\u{2022}', 3), ('\u{00B7}', 1)]));
        // GID 11: tie (2 vs 2) between U+FF5E and U+301C -> U+301C wins by lowest codepoint.
        counts.insert(11, BTreeMap::from([('\u{FF5E}', 2), ('\u{301C}', 2)]));
        // GID 12: supplementary plane character U+20000 -> UTF-16BE surrogate pair D840 DC00.
        counts.insert(12, BTreeMap::from([('\u{20000}', 1)]));
        // GID 0 must never be emitted from char_counts.
        counts.insert(0, BTreeMap::from([('?', 5)]));

        // Add 105 synthetic CIDs to verify >100 entry chunking into 2 beginbfchar blocks.
        let mut synthetic = BTreeMap::new();
        for i in 0..105u16 {
            synthetic.insert(5000 + i, char::from_u32(0x4E00 + u32::from(i)).unwrap());
        }

        let cmap = String::from_utf8(build_tounicode_cmap(&counts, &synthetic)).unwrap();
        assert!(cmap.contains("<000A> <2022>"));
        assert!(cmap.contains("<000B> <301C>"));
        assert!(cmap.contains("<000C> <D840DC00>"));
        assert!(!cmap.contains("<0000> <003F>"));
        // 3 real + 105 synthetic = 108 entries -> 100 + 8 blocks.
        assert!(cmap.contains("100 beginbfchar"));
        assert!(cmap.contains("8 beginbfchar"));
    }

    #[test]
    fn ensure_helvetica_cow_preserves_shared_resources_and_reads_back_ascii() {
        let mut doc = Document::new();
        let page1 = add_test_page(&mut doc, 595.0, 842.0);
        let page2 = add_test_page(&mut doc, 595.0, 842.0);

        // Attach a shared indirect /Resources dict to both pages to test COW isolation.
        let shared_fonts = doc.add_object(Dictionary::new());
        let mut shared_res_dict = Dictionary::new();
        shared_res_dict.set("Font", Object::Reference(shared_fonts));
        let shared_res = doc.add_object(shared_res_dict);
        doc.get_dictionary_mut(page1)
            .unwrap()
            .set("Resources", Object::Reference(shared_res));
        doc.get_dictionary_mut(page2)
            .unwrap()
            .set("Resources", Object::Reference(shared_res));

        let mut reg = FontRegistry::new();
        let helv_id = reg.ensure_helvetica(&mut doc, page1, "FHelv").unwrap();
        // Shared indirect /Resources and /Font must remain untouched (page2 does not get /FHelv).
        assert!(doc.get_dictionary(shared_fonts).unwrap().get(b"FHelv").is_err());
        assert!(
            matches!(
                doc.get_dictionary(page2).unwrap().get(b"Resources").unwrap(),
                Object::Reference(id) if *id == shared_res
            )
        );
        // Second page reuses the exact same Helvetica indirect object.
        let helv_id2 = reg.ensure_helvetica(&mut doc, page2, "FHelv2").unwrap();
        assert_eq!(helv_id, helv_id2);

        let ascii = "OCR layer: 0.72% (alpha)";
        let encoded = encode_winansi(ascii);
        let stream = format!(
            "BT /FHelv 12 Tf 3 Tr 1 0 0 1 50 700 Tm <{}> Tj ET\n",
            hex_encode(&encoded)
        );
        doc.change_page_content(page1, stream.into_bytes()).unwrap();

        let bytes = doc.save_to_bytes().unwrap();
        let reloaded = Document::load_mem(&bytes).unwrap();
        let p1 = *reloaded.get_pages().get(&1).unwrap();
        let (extracted, _, _) = extract_all_text(&reloaded, p1);
        assert_eq!(extracted, ascii);
    }

    #[test]
    fn source_han_metrics_and_descriptor_match_mupdf() {
        let Some(sans_path) = cache_font_path("SourceHanSansCN-Regular.ttf") else {
            return;
        };
        let Some(serif_path) = cache_font_path("SourceHanSerifCN-Regular.ttf") else {
            return;
        };

        let sans = FontFace::from_file(&sans_path).unwrap();
        assert_eq!(sans.units_per_em(), 2048);
        assert_eq!(sans.pdf_ascent_1000(), 1160);
        assert_eq!(sans.pdf_descent_1000(), -288);
        assert!((sans.ascender() - 1.16015625).abs() < 1e-6);
        assert!((sans.descender() - (-0.2880859375)).abs() < 1e-6);
        assert_eq!(sans.postscript_name(), "SourceHanSansCN-Regular");

        let serif = FontFace::from_file(&serif_path).unwrap();
        assert_eq!(serif.units_per_em(), 2048);
        assert_eq!(serif.pdf_ascent_1000(), 1150);
        assert_eq!(serif.pdf_descent_1000(), -286);
        assert!((serif.ascender() - 1.15087890625).abs() < 1e-6);
        assert!((serif.descender() - (-0.2861328125)).abs() < 1e-6);
        assert_eq!(serif.postscript_name(), "SourceHanSerifCN-Regular");

        // Verify unkerned text_length matches sum of char_width and PyMuPDF reference values.
        let sample = "Hello 世界 力 0.72%";
        let sans_len = sans.text_length(sample, 12.0);
        let sans_sum: f32 = sample.chars().map(|c| sans.char_width(c, 12.0)).sum();
        assert!((sans_len - sans_sum).abs() < 1e-4);
        assert!((sans_len - 107.91797).abs() < 1e-3);

        let serif_len = serif.text_length(sample, 12.0);
        let serif_sum: f32 = sample.chars().map(|c| serif.char_width(c, 12.0)).sum();
        assert!((serif_len - serif_sum).abs() < 1e-4);
        assert!((serif_len - 112.14844).abs() < 1e-3);

        // Variation selectors must never report a glyph or contribute .notdef advance width.
        assert_eq!(sans.has_glyph('\u{FE0F}'), 0);
        assert_eq!(sans.char_width('\u{FE0F}', 12.0), 0.0);
        assert_eq!(
            sans.text_length("力\u{FE0E}\u{FE0F}", 12.0),
            sans.text_length("力", 12.0)
        );
    }

    #[test]
    fn roundtrip_embed_subset_tounicode_outline_metrics_and_determinism() {
        let Some(sans_path) = cache_font_path("SourceHanSansCN-Regular.ttf") else {
            return;
        };
        let face = Arc::new(FontFace::from_file(&sans_path).unwrap());
        let sample = "Hello 世界 力 0.72%";

        let build_pdf = || -> (Vec<u8>, usize) {
            let mut doc = Document::new();
            let page_id = add_test_page(&mut doc, 595.0, 842.0);
            let mut reg = FontRegistry::new();
            reg.use_on_page(&mut doc, page_id, "zh", Arc::clone(&face))
                .unwrap();

            // Include a stray variation selector to verify it is skipped and emits zero .notdef.
            let encoded = reg.encode_text("zh", "Hello 世界 力\u{FE0E} 0.72%").unwrap();
            let content = format!(
                "BT /zh 12 Tf 1 0 0 1 50 700 Tm <{}> Tj ET\n",
                hex_encode(&encoded)
            );
            doc.change_page_content(page_id, content.into_bytes()).unwrap();
            reg.finish_and_subset(&mut doc).unwrap();

            let type0_id = reg.font_id("zh").unwrap();
            let type0 = doc.get_dictionary(type0_id).unwrap();
            let cid_id = type0.get(b"DescendantFonts").unwrap().as_array().unwrap()[0]
                .as_reference()
                .unwrap();
            let desc_id = doc
                .get_dictionary(cid_id)
                .unwrap()
                .get(b"FontDescriptor")
                .unwrap()
                .as_reference()
                .unwrap();
            let ff2_id = doc
                .get_dictionary(desc_id)
                .unwrap()
                .get(b"FontFile2")
                .unwrap()
                .as_reference()
                .unwrap();
            let subset_stream_len = doc.get_object(ff2_id).unwrap().as_stream().unwrap().content.len();

            (doc.save_to_bytes().unwrap(), subset_stream_len)
        };

        let (pdf_a, subset_len_a) = build_pdf();
        let (pdf_b, subset_len_b) = build_pdf();

        // Deterministic byte-for-byte output across independent runs.
        assert_eq!(pdf_a, pdf_b, "subsetted PDF output must be deterministic");
        assert_eq!(subset_len_a, subset_len_b);
        assert!(
            subset_len_a < 50_000,
            "subset FontFile2 stream should be < 50 KB (got {subset_len_a} bytes)"
        );

        // Reload and verify through crate::interp::Tracer, crate::rawdict, crate::metrics, crate::outline.
        READ_ALL_FACES.store(true, Ordering::Relaxed);
        let reloaded = Document::load_mem(&pdf_a).unwrap();
        let p1 = *reloaded.get_pages().get(&1).unwrap();
        let (extracted, codepoints, trace) = extract_all_text(&reloaded, p1);

        assert_eq!(extracted, sample);
        assert!(
            codepoints.contains(&(u32::from('力'))),
            "expected U+529B ('力') in extracted codepoints: {codepoints:X?}"
        );
        assert!(
            !codepoints.contains(&0xF98A),
            "regression: '力' was mis-mapped to CJK compatibility ideograph U+F98A"
        );

        // Zero .notdef glyphs and cross-check metrics + outline against FontFace.
        assert!(!trace.glyphs.is_empty());
        let page_dict = reloaded.get_dictionary(p1).unwrap();
        let res_dict = page_dict.get(b"Resources").unwrap().as_dict().unwrap();
        let font_dict_ref = res_dict
            .get(b"Font")
            .unwrap()
            .as_dict()
            .unwrap()
            .get(b"zh")
            .unwrap()
            .as_reference()
            .unwrap();
        let type0_dict = reloaded.get_dictionary(font_dict_ref).unwrap();

        let base_font = String::from_utf8_lossy(
            type0_dict.get(b"BaseFont").unwrap().as_name().unwrap(),
        )
        .into_owned();
        let loaded_metrics = metrics::of(&reloaded, type0_dict, "Type0", &base_font);
        assert_eq!(loaded_metrics.ascender, Some(1.16));
        assert_eq!(loaded_metrics.descender, Some(-0.288));
        let (face_asc, face_desc) = loaded_metrics.face.expect("subset face should parse in metrics::of");
        assert!((face_asc as f32 - face.ascender()).abs() < 1e-6);
        assert!((face_desc as f32 - face.descender()).abs() < 1e-6);

        let outline_face = outline::Face::load(&reloaded, type0_dict, "Type0")
            .expect("subset Type0 font should load in outline::Face");
        for g in &trace.glyphs {
            assert_ne!(
                g.gid, 0,
                "unexpected .notdef glyph for char U+{:04X}",
                g.code
            );
            let mapped_gid = outline_face.gid(g.raw_code);
            assert_ne!(
                mapped_gid, 0,
                "outline::Face resolved CID {} to .notdef",
                g.raw_code
            );
            assert_eq!(mapped_gid, g.gid);

            let ch = char::from_u32(g.code).unwrap();
            let orig_gid = face.has_glyph(ch);
            assert_eq!(g.raw_code, u32::from(orig_gid));

            let expected_pdf_adv = face.pdf_width_1000(orig_gid) as f32 / 1000.0;
            assert!(
                (g.advance - expected_pdf_adv).abs() < 1e-6,
                "PDF /W advance mismatch for '{ch}': traced={}, expected={expected_pdf_adv}",
                g.advance
            );
            let exact_ttf_adv = face.char_width(ch, 1.0);
            assert!(
                (g.advance - exact_ttf_adv).abs() < 0.001,
                "ttf-parser vs PDF advance mismatch for '{ch}': traced={}, ttf={exact_ttf_adv}",
                g.advance
            );
            if !ch.is_whitespace() {
                let (iy0, iy1) = g.ink_y.expect("non-space glyph should have outline ink_y");
                assert!(
                    iy1 > iy0,
                    "empty outline vertical extent for '{ch}': ({iy0}, {iy1})"
                );
            }
        }
    }

    #[test]
    fn missing_cids_preserve_absent_characters_for_invisible_ocr() {
        let Some(sans_path) = cache_font_path("SourceHanSansCN-Regular.ttf") else {
            return;
        };
        let face = Arc::new(FontFace::from_file(&sans_path).unwrap());

        // Pick a valid Unicode character guaranteed absent from SourceHanSansCN (e.g. Deseret U+10400 + Private/rare symbol).
        let absent_bmp = '\u{2603}'; // snowman (check absence; fallback to U+05D0 Hebrew Alef if present)
        let absent_1 = if face.has_glyph(absent_bmp) == 0 {
            absent_bmp
        } else {
            '\u{05D0}'
        };
        let absent_supp = '\u{10400}'; // Deseret Capital Letter Long I (supplementary plane)
        assert_eq!(face.has_glyph(absent_1), 0);
        assert_eq!(face.has_glyph(absent_supp), 0);

        let text = format!("力{absent_1}A{absent_supp}{absent_1}");

        let mut doc = Document::new();
        let page_id = add_test_page(&mut doc, 595.0, 842.0);
        let mut reg = FontRegistry::new();
        reg.use_on_page(&mut doc, page_id, "ocr", Arc::clone(&face))
            .unwrap();
        let encoded = reg.encode_text_with_missing_cids("ocr", &text).unwrap();
        let content = format!(
            "BT /ocr 12 Tf 3 Tr 1 0 0 1 50 700 Tm <{}> Tj ET\n",
            hex_encode(&encoded)
        );
        doc.change_page_content(page_id, content.into_bytes()).unwrap();
        reg.finish_and_subset(&mut doc).unwrap();

        let bytes = doc.save_to_bytes().unwrap();
        let reloaded = Document::load_mem(&bytes).unwrap();
        let p1 = *reloaded.get_pages().get(&1).unwrap();
        let (extracted, _, _) = extract_all_text(&reloaded, p1);
        assert_eq!(extracted, text);
    }

    #[test]
    fn inherited_resources_cow_and_normal_missing_glyph_reads_as_notdef() {
        let Some(sans_path) = cache_font_path("SourceHanSansCN-Regular.ttf") else {
            return;
        };
        let face = Arc::new(FontFace::from_file(&sans_path).unwrap());

        let mut doc = Document::new();
        // Place an inherited /Resources dictionary on the root /Pages node (1, 0).
        let mut parent_fonts = Dictionary::new();
        parent_fonts.set("Orig", Object::Reference((999, 0)));
        let mut parent_res = Dictionary::new();
        parent_res.set("Font", Object::Dictionary(parent_fonts));
        doc.get_dictionary_mut((1, 0))
            .unwrap()
            .set("Resources", Object::Dictionary(parent_res));

        let page1 = add_test_page(&mut doc, 595.0, 842.0);
        let page2 = add_test_page(&mut doc, 595.0, 842.0);

        let mut reg = FontRegistry::new();
        let id1 = reg
            .use_on_page(&mut doc, page1, "zh", Arc::clone(&face))
            .unwrap();
        let id2 = reg
            .use_on_page(&mut doc, page2, "zh", Arc::clone(&face))
            .unwrap();
        assert_eq!(id1, id2, "multiple pages must share one Type0 font object");

        // Parent /Pages /Resources must NOT have been mutated with /zh.
        let parent_font_dict = doc
            .get_dictionary((1, 0))
            .unwrap()
            .get(b"Resources")
            .unwrap()
            .as_dict()
            .unwrap()
            .get(b"Font")
            .unwrap()
            .as_dict()
            .unwrap();
        assert!(parent_font_dict.get(b"zh").is_err());

        // Page 1 must preserve inherited /Orig AND have /zh.
        let p1_fonts = doc
            .get_dictionary(page1)
            .unwrap()
            .get(b"Resources")
            .unwrap()
            .as_dict()
            .unwrap()
            .get(b"Font")
            .unwrap()
            .as_dict()
            .unwrap();
        assert_eq!(p1_fonts.get(b"Orig").unwrap(), &Object::Reference((999, 0)));
        assert_eq!(p1_fonts.get(b"zh").unwrap(), &Object::Reference(id1));

        // Normal encode_text on a missing glyph emits CID 0 (.notdef) without a /ToUnicode entry,
        // so Tracer falls back from REPLACEMENT to the raw code 0 (matching MuPDF/PyMuPDF).
        let missing = '\u{10400}';
        assert_eq!(face.has_glyph(missing), 0);
        let enc = reg.encode_text("zh", &format!("A{missing}")).unwrap();
        assert_eq!(&enc[2..4], &[0x00, 0x00]);
        let content = format!("BT /zh 12 Tf 1 0 0 1 50 700 Tm <{}> Tj ET\n", hex_encode(&enc));
        doc.change_page_content(page1, content.into_bytes()).unwrap();
        reg.finish_and_subset(&mut doc).unwrap();

        let bytes = doc.save_to_bytes().unwrap();
        let reloaded = Document::load_mem(&bytes).unwrap();
        let p1 = *reloaded.get_pages().get(&1).unwrap();
        let (_, codepoints, trace) = extract_all_text(&reloaded, p1);
        assert_eq!(codepoints, vec![u32::from('A'), 0]);
        assert_eq!(trace.glyphs.len(), 2);
        assert_ne!(trace.glyphs[0].gid, 0);
        assert_eq!(trace.glyphs[1].gid, 0);
    }

    #[test]
    fn empty_draw_font_subsets_cleanly_and_rejects_empty_or_unknown_names() {
        let Some(sans_path) = cache_font_path("SourceHanSansCN-Regular.ttf") else {
            return;
        };
        let face = Arc::new(FontFace::from_file(&sans_path).unwrap());
        let mut doc = Document::new();
        let page1 = add_test_page(&mut doc, 595.0, 842.0);
        let mut reg = FontRegistry::new();

        assert!(reg.register(&mut doc, "", Arc::clone(&face)).is_err());
        assert!(reg.ensure_helvetica(&mut doc, page1, "").is_err());
        assert!(reg.encode_text("missing", "abc").is_err());
        assert!(reg.encode_text_with_missing_cids("missing", "abc").is_err());

        // Register without drawing any characters -> finish_and_subset still produces valid PDF.
        reg.use_on_page(&mut doc, page1, "unused", face).unwrap();
        reg.finish_and_subset(&mut doc).unwrap();
        let bytes = doc.save_to_bytes().unwrap();
        let reloaded = Document::load_mem(&bytes).unwrap();
        assert_eq!(reloaded.get_pages().len(), 1);
    }
}
