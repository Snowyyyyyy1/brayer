//! [INPUT]: depends on `tiny-skia`, `ttf-parser`, and `crate::{cff, encoding, font, pdf, program, tables}`
//! [OUTPUT]: provides `ResolvedGlyph` and `RenderFontCache` (`glyph_outline`, `glyph_outline_fitted`) for
//!           extracting Y-up PDF text-space glyph outlines across embedded TrueType/OpenType, raw CFF,
//!           Type 1 (PFB/PFA), Type 3, and width-fitted/TTC-aware unembedded fallback fonts
//! [POS]: glyph outline extractor of `src/render/`, called by `render::canvas::PageRenderer` to rasterize PDF text
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::HashMap;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use tiny_skia::{Path, PathBuilder};
use ttf_parser::{Face as TtfFace, FaceParsingError, GlyphId, OutlineBuilder, RawFace, RawFaceTables, Tag};

use crate::cff::Cff;
use crate::encoding::{self, REPLACEMENT, Spec};
use crate::font::{deref, entry, number};
use crate::pdf::{Dictionary, Document, Object};
use crate::program::{self, Program, be16, be32};
use crate::tables::{ADOBE_STANDARD, MAC_ROMAN};

// ============================================================================
// Constants & Safety Limits
// ============================================================================

const MAX_DEPTH: usize = 16;
const MAX_STEPS: usize = 100_000;
const MAX_STACK: usize = 256;
const MAX_CFF_SUBRS: usize = 65_536;
const MAX_CFF_GLYPHS: usize = 65_536;
const MAX_CACHED_GLYPHS: usize = 32_768;
const MAX_T1_SUBR_IDX: i32 = 65_536;
const MAX_T1_LEN_IV: i32 = 1024;
const DEFAULT_FM: [f64; 6] = [0.001, 0.0, 0.0, 0.001, 0.0, 0.0];
const DEFAULT_FM_F32: [f32; 6] = [0.001, 0.0, 0.0, 0.001, 0.0, 0.0];

/// Minimal valid 36-byte `hhea` table used when PDF subset TrueType fonts omit `hhea`.
static DUMMY_HHEA: [u8; 36] = [0u8; 36];

/// Process-global cache of fallback TTF/TTC font bytes (caching negative lookups as `None`).
static FALLBACK_FONT_CACHE: OnceLock<Mutex<HashMap<String, Option<Arc<Vec<u8>>>>>> = OnceLock::new();

// ============================================================================
// Public API
// ============================================================================

/// Result of resolving a PDF character code into renderable geometry.
#[derive(Debug, Clone)]
pub enum ResolvedGlyph {
    /// Glyph outline path in PDF text space (Y-up, scaled by FontMatrix, e.g. 1/upem or 0.001).
    Path(Path),
    /// Type 3 font glyph: caller executes the CharProc content stream with `font_matrix` and `resources`.
    Type3 {
        charproc: Object,
        font_matrix: [f32; 6],
        resources: Option<Dictionary>,
    },
    /// Space or empty glyph (nothing to paint).
    Empty,
}

/// Per-document font & glyph outline cache for `PageRenderer`.
pub struct RenderFontCache {
    fonts: HashMap<usize, CachedFont>,
    /// Cached `(glyph, fallback_advance_1000)` where `Some(adv)` is set only for fallback fonts.
    glyphs: HashMap<(usize, u32, Option<char>), (ResolvedGlyph, Option<f32>)>,
}

impl Default for RenderFontCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderFontCache {
    /// Creates an empty font and glyph outline cache.
    pub fn new() -> Self {
        Self {
            fonts: HashMap::new(),
            glyphs: HashMap::new(),
        }
    }

    /// Resolves a PDF character `code` (and its decoded `unicode` if known, for fallback fonts)
    /// in `font_dict` (uniquely keyed for this `&Document` by `font_key = font_dict as *const Dictionary as usize`)
    /// into a cached `ResolvedGlyph`.
    pub fn glyph_outline(
        &mut self,
        doc: &Document,
        font_dict: &Dictionary,
        font_key: usize,
        code: u32,
        unicode: Option<char>,
    ) -> ResolvedGlyph {
        self.glyph_outline_fitted(doc, font_dict, font_key, code, unicode, None)
            .0
    }

    /// Resolves a PDF character `code` into a cached `ResolvedGlyph` plus a horizontal width
    /// fit factor `x_scale`. For embedded fonts `x_scale` is always `1.0`; for unembedded
    /// fallback fonts with an explicit PDF width (`pdf_width_1000` in 1/1000 em), `x_scale`
    /// scales the fallback glyph to match PDF `/Widths` when `ratio` lies in `0.5..=2.0`.
    pub fn glyph_outline_fitted(
        &mut self,
        doc: &Document,
        font_dict: &Dictionary,
        font_key: usize,
        code: u32,
        unicode: Option<char>,
        pdf_width_1000: Option<f32>,
    ) -> (ResolvedGlyph, f32) {
        let cache_key = (font_key, code, unicode);
        let (resolved, fallback_adv) = if let Some(hit) = self.glyphs.get(&cache_key) {
            hit.clone()
        } else {
            let font = self
                .fonts
                .entry(font_key)
                .or_insert_with(|| CachedFont::load(doc, font_dict));
            let entry = font.outline_with_advance(code, unicode);
            if self.glyphs.len() < MAX_CACHED_GLYPHS {
                self.glyphs.insert(cache_key, entry.clone());
            }
            entry
        };

        let x_scale = match (fallback_adv, pdf_width_1000) {
            (Some(fb_adv), Some(pdf_w))
                if fb_adv.is_finite() && pdf_w.is_finite() && fb_adv > 0.0 && pdf_w > 0.0 =>
            {
                let ratio = pdf_w / fb_adv;
                if (0.5..=2.0).contains(&ratio) {
                    ratio
                } else {
                    1.0
                }
            }
            _ => 1.0,
        };
        (resolved, x_scale)
    }
}

// ============================================================================
// Font Loader & Dispatch
// ============================================================================

enum CachedFont {
    Sfnt(SfntRenderFace),
    Cff(CffRenderFace),
    Type1(Type1RenderFace),
    Type3(Type3RenderFace),
    Fallback(FallbackRenderFace),
}

enum CidMap {
    Identity,
    Stream(Vec<u8>),
}

impl CidMap {
    fn map(&self, cid: u32) -> u32 {
        match self {
            CidMap::Identity => cid,
            CidMap::Stream(b) => be16(b, (cid as usize).saturating_mul(2))
                .map(u32::from)
                .unwrap_or(0),
        }
    }
}

impl CachedFont {
    fn load(doc: &Document, dict: &Dictionary) -> Self {
        let subtype = name_of(doc, dict, b"Subtype").unwrap_or_default();
        if subtype == "Type3" {
            return match Type3RenderFace::load(doc, dict) {
                Some(face) => CachedFont::Type3(face),
                None => CachedFont::Fallback(FallbackRenderFace::load(doc, dict, &subtype, None, false)),
            };
        }

        let (owner, cid_map, cid_ordering) = if subtype == "Type0" {
            let desc = match entry(doc, dict, b"DescendantFonts") {
                Some(Object::Array(list)) => list
                    .first()
                    .and_then(|o| deref(doc, o))
                    .and_then(|o| match o {
                        Object::Dictionary(d) => Some(d),
                        _ => None,
                    }),
                _ => None,
            };
            if let Some(desc) = desc {
                let map = match entry(doc, desc, b"CIDToGIDMap") {
                    Some(Object::Stream(s)) => s
                        .decompressed_content()
                        .ok()
                        .map(CidMap::Stream)
                        .unwrap_or(CidMap::Identity),
                    _ => CidMap::Identity,
                };
                let ordering = entry(doc, desc, b"CIDSystemInfo")
                    .and_then(|o| match o {
                        Object::Dictionary(csi) => entry(doc, csi, b"Ordering"),
                        _ => None,
                    })
                    .and_then(|o| match o {
                        Object::String(bytes, _) => Some(String::from_utf8_lossy(bytes).into_owned()),
                        Object::Name(bytes) => Some(String::from_utf8_lossy(bytes).into_owned()),
                        _ => None,
                    });
                (desc, Some(map), ordering)
            } else {
                (dict, Some(CidMap::Identity), None)
            }
        } else {
            (dict, None, None)
        };

        let descriptor = match entry(doc, owner, b"FontDescriptor") {
            Some(Object::Dictionary(d)) => Some(d),
            _ => None,
        };
        let flags = descriptor
            .and_then(|d| entry(doc, d, b"Flags"))
            .map(number)
            .unwrap_or(0.0) as i64;
        // Match MuPDF bug 703273: non-symbolic flag (32) overrides symbolic flag (4).
        let symbolic = flags & 4 != 0 && flags & 32 == 0;
        let spec = if cid_map.is_none() {
            parse_encoding_spec(doc, dict)
        } else {
            Spec::Absent
        };

        if let Some(prog) = descriptor.and_then(|d| program::load(doc, d)) {
            match prog {
                Program::Sfnt(bytes) => {
                    let names = if cid_map.is_none() {
                        encoding::simple_names(&spec, true, symbolic, vec![None; 256])
                    } else {
                        Vec::new()
                    };
                    if let Some(face) = SfntRenderFace::parse(bytes, cid_map, symbolic, names) {
                        return CachedFont::Sfnt(face);
                    }
                }
                Program::Cff(bytes) => {
                    let names = if cid_map.is_none() {
                        let builtin = Cff::parse(&bytes)
                            .map(|c| c.encoding_names())
                            .unwrap_or_else(|| vec![None; 256]);
                        encoding::simple_names(&spec, true, symbolic, builtin)
                    } else {
                        Vec::new()
                    };
                    if let Some(face) = CffRenderFace::parse(bytes, cid_map, names) {
                        return CachedFont::Cff(face);
                    }
                }
                Program::Type1(raw) => {
                    let unwrapped = unwrap_pfb(&raw).unwrap_or(raw);
                    let builtin = type1_builtin_names(&unwrapped);
                    let names = encoding::simple_names(&spec, true, symbolic, builtin);
                    if let Some(face) = Type1RenderFace::parse(&unwrapped, names) {
                        return CachedFont::Type1(face);
                    }
                }
            }
        }

        CachedFont::Fallback(FallbackRenderFace::load(
            doc,
            dict,
            &subtype,
            cid_ordering.as_deref(),
            symbolic,
        ))
    }

    fn outline_with_advance(&self, code: u32, unicode: Option<char>) -> (ResolvedGlyph, Option<f32>) {
        match self {
            CachedFont::Sfnt(f) => (f.outline(code, unicode), None),
            CachedFont::Cff(f) => (f.outline(code), None),
            CachedFont::Type1(f) => (f.outline(code), None),
            CachedFont::Type3(f) => (f.outline(code), None),
            CachedFont::Fallback(f) => f.outline_with_advance(code, unicode),
        }
    }
}

fn name_of(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<String> {
    match entry(doc, dict, key)? {
        Object::Name(n) => Some(String::from_utf8_lossy(n).into_owned()),
        _ => None,
    }
}

fn parse_encoding_spec(doc: &Document, dict: &Dictionary) -> Spec {
    match entry(doc, dict, b"Encoding") {
        Some(Object::Name(n)) => Spec::Name(String::from_utf8_lossy(n).into_owned()),
        Some(Object::Dictionary(enc)) => {
            let base = match entry(doc, enc, b"BaseEncoding") {
                Some(Object::Name(n)) => Some(String::from_utf8_lossy(n).into_owned()),
                _ => None,
            };
            let mut differences = Vec::new();
            let mut code = 0usize;
            if let Some(Object::Array(items)) = entry(doc, enc, b"Differences") {
                for item in items {
                    match deref(doc, item) {
                        Some(Object::Integer(at)) => code = (*at).max(0) as usize,
                        Some(Object::Name(n)) => {
                            differences.push((code, String::from_utf8_lossy(n).into_owned()));
                            code = code.saturating_add(1);
                        }
                        _ => {}
                    }
                }
            }
            Spec::Dict { base, differences }
        }
        _ => Spec::Absent,
    }
}

// ============================================================================
// Embedded TrueType & OpenType (ttf-parser OutlineBuilder)
// ============================================================================

/// Parses an SFNT face (`ttf`, `otf`, or `ttc` at `face_index`), supplying a synthetic `hhea` table
/// when a PDF subset font omits `hhea` (which `ttf-parser` otherwise treats as mandatory).
fn parse_ttf_face_at(bytes: &[u8], face_index: u32) -> Option<TtfFace<'_>> {
    match TtfFace::parse(bytes, face_index) {
        Ok(face) => Some(face),
        Err(FaceParsingError::NoHheaTable) => {
            let raw = RawFace::parse(bytes, face_index).ok()?;
            let mut tables = RawFaceTables::default();
            tables.head = raw.table(Tag::from_bytes(b"head"))?;
            tables.hhea = raw.table(Tag::from_bytes(b"hhea")).unwrap_or(&DUMMY_HHEA);
            tables.maxp = raw.table(Tag::from_bytes(b"maxp"))?;
            tables.cff = raw.table(Tag::from_bytes(b"CFF "));
            tables.cmap = raw.table(Tag::from_bytes(b"cmap"));
            tables.glyf = raw.table(Tag::from_bytes(b"glyf"));
            tables.loca = raw.table(Tag::from_bytes(b"loca"));
            tables.post = raw.table(Tag::from_bytes(b"post"));
            tables.hmtx = raw.table(Tag::from_bytes(b"hmtx"));
            TtfFace::from_raw_tables(tables).ok()
        }
        Err(_) => None,
    }
}

/// Parses an SFNT face (`ttf`, `otf`, or `ttc` face 0).
fn parse_ttf_face(bytes: &[u8]) -> Option<TtfFace<'_>> {
    parse_ttf_face_at(bytes, 0)
}

/// Selects the best face index inside a TrueType Collection (`.ttc`) matching `(want_bold, want_italic)`.
fn select_ttc_face_index(bytes: &[u8], want_bold: bool, want_italic: bool) -> u32 {
    let Some(count) = ttf_parser::fonts_in_collection(bytes) else {
        return 0;
    };
    if count <= 1 {
        return 0;
    }
    let mut best_idx = 0u32;
    let mut best_score = -1i32;
    for idx in 0..count.min(32) {
        let Ok(face) = TtfFace::parse(bytes, idx) else {
            continue;
        };
        let is_bold = face.is_bold();
        let is_italic = face.is_italic() || face.is_oblique();
        let mut score = 0i32;
        if is_bold == want_bold {
            score += 4;
        }
        if is_italic == want_italic {
            score += 2;
        }
        if face.width() == ttf_parser::Width::Normal {
            score += 1;
        }
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }
    best_idx
}

struct ScaledOutlineBuilder {
    pb: PathBuilder,
    scale: f32,
    valid: bool,
}

impl ScaledOutlineBuilder {
    fn new(upem: u16) -> Option<Self> {
        if upem == 0 {
            return None;
        }
        let scale = 1.0 / f32::from(upem);
        if !scale.is_finite() {
            return None;
        }
        Some(Self {
            pb: PathBuilder::new(),
            scale,
            valid: true,
        })
    }

    fn finish(self) -> ResolvedGlyph {
        if !self.valid {
            return ResolvedGlyph::Empty;
        }
        match self.pb.finish() {
            Some(path) => ResolvedGlyph::Path(path),
            None => ResolvedGlyph::Empty,
        }
    }
}

impl OutlineBuilder for ScaledOutlineBuilder {
    fn move_to(&mut self, x: f32, y: f32) {
        let (sx, sy) = (x * self.scale, y * self.scale);
        if sx.is_finite() && sy.is_finite() {
            self.pb.move_to(sx, sy);
        } else {
            self.valid = false;
        }
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let (sx, sy) = (x * self.scale, y * self.scale);
        if sx.is_finite() && sy.is_finite() {
            self.pb.line_to(sx, sy);
        } else {
            self.valid = false;
        }
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (sx1, sy1, sx, sy) = (
            x1 * self.scale,
            y1 * self.scale,
            x * self.scale,
            y * self.scale,
        );
        if sx1.is_finite() && sy1.is_finite() && sx.is_finite() && sy.is_finite() {
            self.pb.quad_to(sx1, sy1, sx, sy);
        } else {
            self.valid = false;
        }
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (sx1, sy1, sx2, sy2, sx, sy) = (
            x1 * self.scale,
            y1 * self.scale,
            x2 * self.scale,
            y2 * self.scale,
            x * self.scale,
            y * self.scale,
        );
        if sx1.is_finite()
            && sy1.is_finite()
            && sx2.is_finite()
            && sy2.is_finite()
            && sx.is_finite()
            && sy.is_finite()
        {
            self.pb.cubic_to(sx1, sy1, sx2, sy2, sx, sy);
        } else {
            self.valid = false;
        }
    }

    fn close(&mut self) {
        self.pb.close();
    }
}

fn outline_ttf_gid(face: &TtfFace<'_>, gid: u32) -> ResolvedGlyph {
    let Ok(gid16) = u16::try_from(gid) else {
        return ResolvedGlyph::Empty;
    };
    let Some(mut builder) = ScaledOutlineBuilder::new(face.units_per_em()) else {
        return ResolvedGlyph::Empty;
    };
    if face.outline_glyph(GlyphId(gid16), &mut builder).is_none() {
        return ResolvedGlyph::Empty;
    }
    builder.finish()
}

struct SfntRenderFace {
    bytes: Vec<u8>,
    num_glyphs: u32,
    unicode_cmap: Option<Range<usize>>,
    symbol_cmap: Option<Range<usize>>,
    mac_cmap: Option<Range<usize>>,
    post_names: HashMap<String, u32>,
    cid_map: Option<CidMap>,
    symbolic: bool,
    encoding_names: Vec<Option<String>>,
}

fn find_sfnt_table(bytes: &[u8], tag: &[u8; 4]) -> Option<Range<usize>> {
    let dir = if bytes.starts_with(b"ttcf") {
        be32(bytes, 12)? as usize
    } else {
        0
    };
    let num_tables = usize::from(be16(bytes, dir.checked_add(4)?)?);
    for i in 0..num_tables {
        let rec = dir.checked_add(12)?.checked_add(i.checked_mul(16)?)?;
        if bytes.get(rec..rec + 4)? == tag {
            let s = be32(bytes, rec + 8)? as usize;
            let e = s.checked_add(be32(bytes, rec + 12)? as usize)?;
            return (e <= bytes.len()).then_some(s..e);
        }
    }
    None
}

fn parse_cmap_tables(bytes: &[u8]) -> (Option<Range<usize>>, Option<Range<usize>>, Option<Range<usize>>) {
    let Some(cmap) = find_sfnt_table(bytes, b"cmap") else {
        return (None, None, None);
    };
    let mut uni: Option<(u8, Range<usize>)> = None;
    let mut sym: Option<Range<usize>> = None;
    let mut mac: Option<Range<usize>> = None;
    let count = be16(bytes, cmap.start + 2).unwrap_or(0) as usize;
    for i in 0..count {
        let Some(rec) = cmap.start.checked_add(4).and_then(|o| o.checked_add(i * 8)) else {
            break;
        };
        let (Some(pid), Some(eid), Some(off)) =
            (be16(bytes, rec), be16(bytes, rec + 2), be32(bytes, rec + 4))
        else {
            break;
        };
        let Some(s) = cmap.start.checked_add(off as usize).filter(|&s| s < cmap.end) else {
            continue;
        };
        match (pid, eid) {
            (3, 10) => uni = Some((4, s..cmap.end)),
            (0, 4) if uni.as_ref().is_none_or(|(p, _)| *p < 3) => uni = Some((3, s..cmap.end)),
            (3, 1) if uni.as_ref().is_none_or(|(p, _)| *p < 2) => uni = Some((2, s..cmap.end)),
            (0, 0..=3) if uni.is_none() => uni = Some((1, s..cmap.end)),
            (3, 0) => sym = Some(s..cmap.end),
            (1, 0) => mac = Some(s..cmap.end),
            _ => {}
        }
    }
    (uni.map(|(_, r)| r), sym, mac)
}

impl SfntRenderFace {
    fn parse(
        bytes: Vec<u8>,
        cid_map: Option<CidMap>,
        symbolic: bool,
        encoding_names: Vec<Option<String>>,
    ) -> Option<Self> {
        let face = parse_ttf_face(&bytes)?;
        if face.units_per_em() == 0 {
            return None;
        }
        let num_glyphs = u32::from(face.number_of_glyphs());
        let (unicode_cmap, symbol_cmap, mac_cmap) = parse_cmap_tables(&bytes);

        // Only populate post glyph names for non-symbolic simple fonts (avoids O(N) work on CJK Type0).
        let mut post_names = HashMap::new();
        if cid_map.is_none() && !symbolic {
            for g in 0..face.number_of_glyphs() {
                if let Some(name) = face.glyph_name(GlyphId(g)) {
                    post_names.entry(name.to_owned()).or_insert(u32::from(g));
                }
            }
        }

        Some(Self {
            bytes,
            num_glyphs,
            unicode_cmap,
            symbol_cmap,
            mac_cmap,
            post_names,
            cid_map,
            symbolic,
            encoding_names,
        })
    }

    fn cmap_lookup(&self, range: &Option<Range<usize>>, code: u32) -> Option<u32> {
        let sub = self.bytes.get(range.as_ref()?.clone())?;
        let gid = match be16(sub, 0)? {
            0 => {
                if code < 256 {
                    u32::from(*sub.get(6 + code as usize)?)
                } else {
                    return None;
                }
            }
            4 => {
                if code > 0xFFFF {
                    return None;
                }
                let sx2 = usize::from(be16(sub, 6)?);
                let (so, doff, roff) = (16 + sx2, 16 + 2 * sx2, 16 + 3 * sx2);
                let mut found = 0u32;
                for i in 0..sx2 / 2 {
                    if code > u32::from(be16(sub, 14 + i * 2)?) {
                        continue;
                    }
                    let sc = u32::from(be16(sub, so + i * 2)?);
                    if code < sc {
                        break;
                    }
                    let delta = be16(sub, doff + i * 2)?;
                    let ro = usize::from(be16(sub, roff + i * 2)?);
                    found = if ro == 0 {
                        u32::from((code as u16).wrapping_add(delta))
                    } else {
                        let raw = be16(sub, roff + i * 2 + ro + (code - sc) as usize * 2)?;
                        if raw == 0 {
                            0
                        } else {
                            u32::from(raw.wrapping_add(delta))
                        }
                    };
                    break;
                }
                found
            }
            6 => {
                let (f, c) = (u32::from(be16(sub, 6)?), u32::from(be16(sub, 8)?));
                (code >= f && code < f.saturating_add(c))
                    .then(|| be16(sub, 10 + (code - f) as usize * 2).map(u32::from))
                    .flatten()?
            }
            12 => {
                let mut lo = 0usize;
                let mut hi = (be32(sub, 12)? as usize).min(sub.len().saturating_sub(16) / 12);
                let mut found = 0u32;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let base = 16 + mid * 12;
                    let (s, e) = (be32(sub, base)?, be32(sub, base + 4)?);
                    if code < s {
                        hi = mid;
                    } else if code > e {
                        lo = mid + 1;
                    } else {
                        found = be32(sub, base + 8)?.wrapping_add(code - s);
                        break;
                    }
                }
                found
            }
            _ => return None,
        };
        (gid != 0 && gid < self.num_glyphs).then_some(gid)
    }

    /// Resolves PDF character code to GID matching `src/outline.rs` / MuPDF `pdf_font_gid`.
    fn gid(&self, code: u32, unicode: Option<char>) -> u32 {
        if let Some(cm) = &self.cid_map {
            let g = cm.map(code);
            return if g < self.num_glyphs { g } else { 0 };
        }
        if self.symbolic {
            return (code < 256)
                .then(|| self.cmap_lookup(&self.symbol_cmap, 0xF000 | code))
                .flatten()
                .or_else(|| self.cmap_lookup(&self.symbol_cmap, code))
                .or_else(|| self.cmap_lookup(&self.mac_cmap, code))
                .or_else(|| self.cmap_lookup(&self.unicode_cmap, code))
                .unwrap_or_else(|| if code < self.num_glyphs { code } else { 0 });
        }
        if let Some(Some(name)) = self.encoding_names.get(code as usize) {
            if let Some(&g) = self.post_names.get(name).filter(|&&g| g < self.num_glyphs) {
                return g;
            }
            let ucs = encoding::unicode_from_glyph_name(name);
            if ucs != REPLACEMENT {
                if let Some(g) = self.cmap_lookup(&self.unicode_cmap, ucs) {
                    return g;
                }
            }
            if let Some(mc) = MAC_ROMAN.iter().position(|&m| m == name) {
                if let Some(g) = self.cmap_lookup(&self.mac_cmap, mc as u32) {
                    return g;
                }
            }
        }
        self.cmap_lookup(&self.unicode_cmap, code)
            .or_else(|| self.cmap_lookup(&self.mac_cmap, code))
            .or_else(|| {
                (code < 256)
                    .then(|| self.cmap_lookup(&self.symbol_cmap, 0xF000 | code))
                    .flatten()
            })
            .or_else(|| self.cmap_lookup(&self.symbol_cmap, code))
            .or_else(|| {
                unicode
                    .filter(|&c| c != '\u{FFFD}')
                    .and_then(|c| self.cmap_lookup(&self.unicode_cmap, u32::from(c)))
            })
            .unwrap_or(0)
    }

    fn outline(&self, code: u32, unicode: Option<char>) -> ResolvedGlyph {
        let Some(face) = parse_ttf_face(&self.bytes) else {
            return ResolvedGlyph::Empty;
        };
        let gid = self.gid(code, unicode);
        outline_ttf_gid(&face, gid)
    }
}

// ============================================================================
// Shared CharString Path Pen (Type 1 & Type 2)
// ============================================================================

/// Accumulates 2D glyph contours into `tiny_skia::PathBuilder`, transforming charstring
/// coordinates through `FontMatrix` (Y-up PDF text space).
struct PathPen {
    m: [f64; 6],
    ox: f64,
    oy: f64,
    x: f64,
    y: f64,
    pb: PathBuilder,
    subpath_open: bool,
    pending_move: Option<(f64, f64)>,
    valid: bool,
}

impl PathPen {
    fn new(m: [f64; 6]) -> Self {
        Self {
            m,
            ox: 0.0,
            oy: 0.0,
            x: 0.0,
            y: 0.0,
            pb: PathBuilder::new(),
            subpath_open: false,
            pending_move: None,
            valid: true,
        }
    }

    fn transform(&self, px: f64, py: f64) -> Option<(f32, f32)> {
        let ax = px + self.ox;
        let ay = py + self.oy;
        let tx = (self.m[0] * ax + self.m[2] * ay + self.m[4]) as f32;
        let ty = (self.m[1] * ax + self.m[3] * ay + self.m[5]) as f32;
        if tx.is_finite() && ty.is_finite() {
            Some((tx, ty))
        } else {
            None
        }
    }

    fn flush_move(&mut self) {
        if let Some((mx, my)) = self.pending_move.take() {
            if let Some((tx, ty)) = self.transform(mx, my) {
                self.pb.move_to(tx, ty);
                self.subpath_open = true;
            } else {
                self.valid = false;
            }
        } else if !self.subpath_open {
            if let Some((tx, ty)) = self.transform(self.x, self.y) {
                self.pb.move_to(tx, ty);
                self.subpath_open = true;
            } else {
                self.valid = false;
            }
        }
    }

    fn move_rel(&mut self, dx: f64, dy: f64) {
        if self.subpath_open {
            self.pb.close();
            self.subpath_open = false;
        }
        self.x += dx;
        self.y += dy;
        self.pending_move = Some((self.x, self.y));
    }

    fn line_rel(&mut self, dx: f64, dy: f64) {
        self.flush_move();
        self.x += dx;
        self.y += dy;
        if let Some((tx, ty)) = self.transform(self.x, self.y) {
            self.pb.line_to(tx, ty);
        } else {
            self.valid = false;
        }
    }

    fn curve_rel(&mut self, dx1: f64, dy1: f64, dx2: f64, dy2: f64, dx3: f64, dy3: f64) {
        self.flush_move();
        let (x1, y1) = (self.x + dx1, self.y + dy1);
        let (x2, y2) = (x1 + dx2, y1 + dy2);
        let (x3, y3) = (x2 + dx3, y2 + dy3);
        self.x = x3;
        self.y = y3;
        if let (Some((tx1, ty1)), Some((tx2, ty2)), Some((tx3, ty3))) = (
            self.transform(x1, y1),
            self.transform(x2, y2),
            self.transform(x3, y3),
        ) {
            self.pb.cubic_to(tx1, ty1, tx2, ty2, tx3, ty3);
        } else {
            self.valid = false;
        }
    }

    fn curve_abs(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64) {
        self.flush_move();
        self.x = x3;
        self.y = y3;
        if let (Some((tx1, ty1)), Some((tx2, ty2)), Some((tx3, ty3))) = (
            self.transform(x1, y1),
            self.transform(x2, y2),
            self.transform(x3, y3),
        ) {
            self.pb.cubic_to(tx1, ty1, tx2, ty2, tx3, ty3);
        } else {
            self.valid = false;
        }
    }

    /// Closes the current subpath without altering `(x, y)` (PostScript Type 1 `closepath` semantics).
    fn close_subpath(&mut self) {
        if self.subpath_open {
            self.pb.close();
            self.subpath_open = false;
        }
        self.pending_move = None;
    }

    /// Closes any open subpath and resets the local pen origin for a composite (`seac`) component.
    fn reset_for_component(&mut self) {
        self.close_subpath();
        self.x = 0.0;
        self.y = 0.0;
    }

    fn finish(mut self) -> ResolvedGlyph {
        if !self.valid {
            return ResolvedGlyph::Empty;
        }
        if self.subpath_open {
            self.pb.close();
            self.subpath_open = false;
        }
        match self.pb.finish() {
            Some(path) => ResolvedGlyph::Path(path),
            None => ResolvedGlyph::Empty,
        }
    }

    /// Applies shared Type 1 / Type 2 line and curve path operators and clears `s`.
    fn apply_path(&mut self, op: u8, s: &mut Vec<f64>) -> bool {
        match op {
            5 => {
                for p in s.chunks_exact(2) {
                    self.line_rel(p[0], p[1]);
                }
            }
            6 | 7 => {
                let mut horiz = op == 6;
                for &d in s.iter() {
                    if horiz {
                        self.line_rel(d, 0.0);
                    } else {
                        self.line_rel(0.0, d);
                    }
                    horiz = !horiz;
                }
            }
            8 => {
                for c in s.chunks_exact(6) {
                    self.curve_rel(c[0], c[1], c[2], c[3], c[4], c[5]);
                }
            }
            24 => {
                let mut i = 0;
                while i + 8 <= s.len() {
                    self.curve_rel(s[i], s[i + 1], s[i + 2], s[i + 3], s[i + 4], s[i + 5]);
                    i += 6;
                }
                if i + 2 <= s.len() {
                    self.line_rel(s[i], s[i + 1]);
                }
            }
            25 => {
                let mut i = 0;
                while i + 8 <= s.len() {
                    self.line_rel(s[i], s[i + 1]);
                    i += 2;
                }
                if i + 6 <= s.len() {
                    self.curve_rel(s[i], s[i + 1], s[i + 2], s[i + 3], s[i + 4], s[i + 5]);
                }
            }
            26 | 27 => {
                let (mut i, mut ex) = if s.len() % 4 == 1 { (1, s[0]) } else { (0, 0.0) };
                while i + 4 <= s.len() {
                    if op == 26 {
                        self.curve_rel(ex, s[i], s[i + 1], s[i + 2], 0.0, s[i + 3]);
                    } else {
                        self.curve_rel(s[i], ex, s[i + 1], s[i + 2], s[i + 3], 0.0);
                    }
                    ex = 0.0;
                    i += 4;
                }
            }
            30 | 31 => {
                let (mut vert, mut i) = (op == 30, 0);
                while i + 4 <= s.len() {
                    let rem = s.len() - i;
                    let ex = if rem == 5 { s[i + 4] } else { 0.0 };
                    if vert {
                        self.curve_rel(0.0, s[i], s[i + 1], s[i + 2], s[i + 3], ex);
                    } else {
                        self.curve_rel(s[i], 0.0, s[i + 1], s[i + 2], ex, s[i + 3]);
                    }
                    i += if rem == 5 { 5 } else { 4 };
                    vert = !vert;
                }
            }
            _ => return false,
        }
        s.clear();
        true
    }
}

/// Decodes a Type 1 (`is_t2 == false`) or Type 2 (`is_t2 == true`) charstring number token.
fn read_cs_num(cs: &[u8], at: &mut usize, b0: u8, is_t2: bool) -> Option<f64> {
    match b0 {
        28 if is_t2 => {
            let v = f64::from(i16::from_be_bytes([*cs.get(*at)?, *cs.get(*at + 1)?]));
            *at += 2;
            Some(v)
        }
        32..=246 => Some(f64::from(i32::from(b0) - 139)),
        247..=250 => {
            let b1 = *cs.get(*at)?;
            *at += 1;
            Some(f64::from((i32::from(b0) - 247) * 256 + i32::from(b1) + 108))
        }
        251..=254 => {
            let b1 = *cs.get(*at)?;
            *at += 1;
            Some(f64::from(-(i32::from(b0) - 251) * 256 - i32::from(b1) - 108))
        }
        255 => {
            let s = cs.get(*at..*at + 4)?;
            *at += 4;
            let v = f64::from(i32::from_be_bytes([s[0], s[1], s[2], s[3]]));
            Some(if is_t2 { v / 65536.0 } else { v })
        }
        _ => None,
    }
}

fn finite_matrix6(v: &[f64]) -> Option<[f64; 6]> {
    if v.len() < 6 {
        return None;
    }
    let m = [v[0], v[1], v[2], v[3], v[4], v[5]];
    m.iter().all(|x| x.is_finite()).then_some(m)
}

// ============================================================================
// Embedded Raw CFF (Adobe TN 5176 & Type 2 CharStrings TN 5177)
// ============================================================================

struct CffFd {
    matrix: Option<[f64; 6]>,
    local_subrs: Arc<Vec<Range<usize>>>,
}

enum FdSelect {
    Single,
    Format0(Range<usize>),
    Format3(Vec<(u16, u8)>),
}

impl FdSelect {
    fn fd_of(&self, bytes: &[u8], gid: u32) -> usize {
        match self {
            FdSelect::Single => 0,
            FdSelect::Format0(r) => bytes
                .get(r.start.saturating_add(gid as usize))
                .copied()
                .map(usize::from)
                .unwrap_or(0),
            FdSelect::Format3(rs) => {
                let Ok(gid16) = u16::try_from(gid) else {
                    return 0;
                };
                let i = rs.partition_point(|&(f, _)| f <= gid16);
                if i == 0 {
                    0
                } else {
                    usize::from(rs[i - 1].1)
                }
            }
        }
    }
}

struct CffRenderFace {
    bytes: Vec<u8>,
    top_matrix: Option<[f64; 6]>,
    global_subrs: Vec<Range<usize>>,
    charstrings: Vec<Range<usize>>,
    fds: Vec<CffFd>,
    fd_select: FdSelect,
    is_cid: bool,
    cid_map: Option<CidMap>,
    cid_to_gid: HashMap<u32, u32>,
    name_to_gid: HashMap<String, u32>,
    encoding_names: Vec<Option<String>>,
}

fn cff_index(bytes: &[u8], at: usize) -> Option<(Vec<Range<usize>>, usize)> {
    let count = usize::from(be16(bytes, at)?);
    if count == 0 {
        return Some((Vec::new(), at.checked_add(2)?));
    }
    let sz = usize::from(*bytes.get(at.checked_add(2)?)?);
    if !(1..=4).contains(&sz) {
        return None;
    }
    let off_table_end = at.checked_add(3)?.checked_add((count + 1).checked_mul(sz)?)?;
    if off_table_end > bytes.len() {
        return None;
    }
    let off = |i: usize| -> Option<usize> {
        let b = at.checked_add(3)?.checked_add(i.checked_mul(sz)?)?;
        (0..sz).try_fold(0usize, |acc, k| Some((acc << 8) | usize::from(*bytes.get(b + k)?)))
    };
    let data = off_table_end.checked_sub(1)?;
    let mut items = Vec::with_capacity(count);
    let mut prev = off(0)?;
    for i in 0..count {
        let next = off(i + 1)?;
        let (s, e) = (data.checked_add(prev)?, data.checked_add(next)?);
        if s > e || e > bytes.len() {
            return None;
        }
        items.push(s..e);
        prev = next;
    }
    Some((items, data.checked_add(prev)?))
}

fn cff_dict(data: &[u8]) -> Option<HashMap<u32, Vec<f64>>> {
    let mut out = HashMap::new();
    let mut ops = Vec::new();
    let mut at = 0;
    while at < data.len() {
        let b0 = data[at];
        at += 1;
        if matches!(b0, 28 | 32..=254) {
            ops.push(read_cs_num(data, &mut at, b0, true)?);
            continue;
        }
        match b0 {
            0..=21 => {
                let op = if b0 == 12 {
                    let b1 = *data.get(at)?;
                    at += 1;
                    1200 + u32::from(b1)
                } else {
                    u32::from(b0)
                };
                out.insert(op, std::mem::take(&mut ops));
            }
            29 => {
                let v = i32::from_be_bytes([
                    *data.get(at)?,
                    *data.get(at + 1)?,
                    *data.get(at + 2)?,
                    *data.get(at + 3)?,
                ]);
                at += 4;
                ops.push(f64::from(v));
            }
            30 => {
                let mut s = String::new();
                'nib: loop {
                    if s.len() > 64 {
                        return None;
                    }
                    let b = *data.get(at)?;
                    at += 1;
                    for n in [b >> 4, b & 0x0f] {
                        match n {
                            0..=9 => s.push((b'0' + n) as char),
                            10 => s.push('.'),
                            11 => s.push('E'),
                            12 => s.push_str("E-"),
                            14 => s.push('-'),
                            15 => break 'nib,
                            _ => {}
                        }
                    }
                }
                let val: f64 = s.parse().ok()?;
                if !val.is_finite() {
                    return None;
                }
                ops.push(val);
            }
            _ => return None,
        }
    }
    Some(out)
}

fn dict_usize(d: &HashMap<u32, Vec<f64>>, op: u32) -> Option<usize> {
    d.get(&op)?
        .first()
        .filter(|&&v| v >= 0.0 && v.is_finite())
        .map(|&v| v as usize)
}

fn cff_matrix(d: &HashMap<u32, Vec<f64>>) -> Option<[f64; 6]> {
    d.get(&1207).and_then(|v| finite_matrix6(v))
}

fn cff_local_subrs(
    bytes: &[u8],
    d: &HashMap<u32, Vec<f64>>,
    cache: &mut HashMap<usize, Arc<Vec<Range<usize>>>>,
) -> Arc<Vec<Range<usize>>> {
    let Some(p) = d
        .get(&18)
        .filter(|v| v.len() >= 2 && v[0] >= 0.0 && v[1] >= 0.0 && v[0].is_finite() && v[1].is_finite())
    else {
        return Arc::new(Vec::new());
    };
    let (sz, off) = (p[0] as usize, p[1] as usize);
    let Some(at) = bytes
        .get(off..off.saturating_add(sz))
        .and_then(cff_dict)
        .and_then(|pd| dict_usize(&pd, 19))
        .and_then(|rel| off.checked_add(rel))
    else {
        return Arc::new(Vec::new());
    };
    if let Some(hit) = cache.get(&at) {
        return Arc::clone(hit);
    }
    let subrs = cff_index(bytes, at)
        .filter(|(v, _)| v.len() <= MAX_CFF_SUBRS)
        .map(|(v, _)| v)
        .unwrap_or_default();
    let arc = Arc::new(subrs);
    cache.insert(at, Arc::clone(&arc));
    arc
}

fn cff_charset(bytes: &[u8], off: usize, count: usize) -> Option<Vec<u32>> {
    if count > MAX_CFF_GLYPHS {
        return None;
    }
    if off == 0 {
        return Some((0..count.min(229) as u32).collect());
    }
    if off <= 2 {
        return Some(vec![0]);
    }
    let fmt = *bytes.get(off)?;
    let mut at = off + 1;
    let mut ids = Vec::with_capacity(count.min(1024));
    ids.push(0);
    while ids.len() < count {
        match fmt {
            0 => {
                ids.push(u32::from(be16(bytes, at)?));
                at += 2;
            }
            1 | 2 => {
                let first = u32::from(be16(bytes, at)?);
                let left = if fmt == 1 {
                    u32::from(*bytes.get(at + 2)?)
                } else {
                    u32::from(be16(bytes, at + 2)?)
                };
                at += if fmt == 1 { 3 } else { 4 };
                for id in first..=first.saturating_add(left) {
                    ids.push(id);
                    if ids.len() >= count {
                        break;
                    }
                }
            }
            _ => return None,
        }
    }
    ids.truncate(count);
    Some(ids)
}

impl CffRenderFace {
    fn parse(bytes: Vec<u8>, cid_map: Option<CidMap>, encoding_names: Vec<Option<String>>) -> Option<Self> {
        let parsed = Cff::parse(&bytes)?;
        let (_, a1) = cff_index(&bytes, usize::from(*bytes.get(2)?))?;
        let (_, a2) = cff_index(&bytes, a1)?;
        let (_, a3) = cff_index(&bytes, a2)?;
        let (global_subrs, _) = cff_index(&bytes, a3)?;
        if global_subrs.len() > MAX_CFF_SUBRS {
            return None;
        }
        let top = &parsed.top;
        let (charstrings, _) = cff_index(&bytes, dict_usize(top, 17)?)?;
        let count = charstrings.len();
        if count == 0 || count > MAX_CFF_GLYPHS {
            return None;
        }
        let top_matrix = cff_matrix(top);
        let is_cid = top.contains_key(&1230);
        let mut subr_cache: HashMap<usize, Arc<Vec<Range<usize>>>> = HashMap::new();
        let (fds, fd_select) = if is_cid {
            let mut fds = Vec::new();
            if let Some((rs, _)) = dict_usize(top, 1236).and_then(|o| cff_index(&bytes, o)) {
                for r in rs.into_iter().take(256) {
                    if let Some(d) = bytes.get(r).and_then(cff_dict) {
                        fds.push(CffFd {
                            matrix: cff_matrix(&d),
                            local_subrs: cff_local_subrs(&bytes, &d, &mut subr_cache),
                        });
                    }
                }
            }
            if fds.is_empty() {
                fds.push(CffFd {
                    matrix: None,
                    local_subrs: Arc::new(Vec::new()),
                });
            }
            let sel = dict_usize(top, 1237)
                .and_then(|off| match *bytes.get(off)? {
                    0 => {
                        let e = (off + 1).checked_add(count)?;
                        (e <= bytes.len()).then_some(FdSelect::Format0(off + 1..e))
                    }
                    3 => {
                        let n = usize::from(be16(&bytes, off + 1)?)
                            .min(bytes.len().saturating_sub(off + 3) / 3);
                        let ranges: Option<Vec<(u16, u8)>> = (0..n)
                            .map(|i| {
                                let p = off + 3 + i * 3;
                                Some((be16(&bytes, p)?, *bytes.get(p + 2)?))
                            })
                            .collect();
                        Some(FdSelect::Format3(ranges?))
                    }
                    _ => None,
                })
                .unwrap_or(FdSelect::Single);
            (fds, sel)
        } else {
            (
                vec![CffFd {
                    matrix: None,
                    local_subrs: cff_local_subrs(&bytes, top, &mut subr_cache),
                }],
                FdSelect::Single,
            )
        };

        let ids = cff_charset(&bytes, dict_usize(top, 15).unwrap_or(0), count).unwrap_or_default();
        let (mut cid_to_gid, mut name_to_gid) = (HashMap::new(), HashMap::new());
        if is_cid {
            for (g, &cid) in ids.iter().enumerate() {
                cid_to_gid.entry(cid).or_insert(g as u32);
            }
        } else {
            for (g, &sid) in ids.iter().enumerate() {
                if let Some(n) = parsed.string(sid as usize) {
                    name_to_gid.entry(n.to_owned()).or_insert(g as u32);
                }
            }
        }

        Some(Self {
            bytes,
            top_matrix,
            global_subrs,
            charstrings,
            fds,
            fd_select,
            is_cid,
            cid_map,
            cid_to_gid,
            name_to_gid,
            encoding_names,
        })
    }

    fn gid(&self, code: u32) -> u32 {
        let n = self.charstrings.len() as u32;
        if let Some(cm) = &self.cid_map {
            let g = match cm {
                CidMap::Stream(_) => cm.map(code),
                CidMap::Identity if self.is_cid => self.cid_to_gid.get(&code).copied().unwrap_or(0),
                CidMap::Identity => code,
            };
            return if g < n { g } else { 0 };
        }
        self.encoding_names
            .get(code as usize)
            .and_then(|n| n.as_deref())
            .and_then(|n| self.name_to_gid.get(n).copied())
            .unwrap_or(0)
    }

    fn matrix_for(&self, fd: usize) -> [f64; 6] {
        match (self.top_matrix, self.fds.get(fd).and_then(|f| f.matrix)) {
            (Some(t), Some(f)) => {
                let m = [
                    f[0] * t[0] + f[1] * t[2],
                    f[0] * t[1] + f[1] * t[3],
                    f[2] * t[0] + f[3] * t[2],
                    f[2] * t[1] + f[3] * t[3],
                    f[4] * t[0] + f[5] * t[2] + t[4],
                    f[4] * t[1] + f[5] * t[3] + t[5],
                ];
                if m.iter().all(|x| x.is_finite()) {
                    m
                } else {
                    DEFAULT_FM
                }
            }
            (Some(t), None) => t,
            (None, Some(f)) => f,
            (None, None) => DEFAULT_FM,
        }
    }

    fn outline(&self, code: u32) -> ResolvedGlyph {
        let gid = self.gid(code);
        let Some(range) = self.charstrings.get(gid as usize) else {
            return ResolvedGlyph::Empty;
        };
        let Some(cs) = self.bytes.get(range.clone()) else {
            return ResolvedGlyph::Empty;
        };
        let fd = self.fd_select.fd_of(&self.bytes, gid);
        let mut st = T2State {
            pen: PathPen::new(self.matrix_for(fd)),
            stack: Vec::with_capacity(48),
            transient: [0.0; 32],
            seen_width: false,
            n_stems: 0,
            steps: 0,
            done: false,
        };
        self.eval_t2(cs, fd, &mut st, 0);
        st.pen.finish()
    }

    fn eval_t2(&self, cs: &[u8], fd: usize, st: &mut T2State, depth: usize) {
        if depth >= MAX_DEPTH {
            return;
        }
        let local = self
            .fds
            .get(fd)
            .map(|f| f.local_subrs.as_slice())
            .unwrap_or(&[]);
        let mut at = 0;
        while at < cs.len() && !st.done && st.steps < MAX_STEPS {
            st.steps += 1;
            let b0 = cs[at];
            at += 1;
            if let Some(num) = read_cs_num(cs, &mut at, b0, true) {
                if st.stack.len() < MAX_STACK {
                    st.stack.push(num);
                }
                continue;
            }
            if st.pen.apply_path(b0, &mut st.stack) {
                continue;
            }
            match b0 {
                1 | 3 | 18 | 23 => {
                    st.strip_odd();
                    st.n_stems += st.stack.len() / 2;
                    st.stack.clear();
                }
                19 | 20 => {
                    st.strip_odd();
                    st.n_stems += st.stack.len() / 2;
                    st.stack.clear();
                    at = at.saturating_add(st.n_stems.div_ceil(8));
                }
                21 => {
                    st.strip_gt(2);
                    if st.stack.len() >= 2 {
                        st.pen.move_rel(st.stack[0], st.stack[1]);
                    }
                    st.stack.clear();
                }
                22 => {
                    st.strip_gt(1);
                    if let Some(&dx) = st.stack.first() {
                        st.pen.move_rel(dx, 0.0);
                    }
                    st.stack.clear();
                }
                4 => {
                    st.strip_gt(1);
                    if let Some(&dy) = st.stack.first() {
                        st.pen.move_rel(0.0, dy);
                    }
                    st.stack.clear();
                }
                10 | 29 => {
                    let tbl = if b0 == 10 {
                        local
                    } else {
                        self.global_subrs.as_slice()
                    };
                    if let Some(n) = st.stack.pop() {
                        let bias = if tbl.len() < 1240 {
                            107
                        } else if tbl.len() < 33900 {
                            1131
                        } else {
                            32768
                        };
                        if let Some(sub) = (n as i32)
                            .checked_add(bias)
                            .and_then(|i| usize::try_from(i).ok())
                            .and_then(|i| tbl.get(i))
                            .and_then(|r| self.bytes.get(r.clone()))
                        {
                            self.eval_t2(sub, fd, st, depth + 1);
                        }
                    }
                }
                11 => return,
                14 => {
                    if !st.seen_width && (st.stack.len() == 1 || st.stack.len() == 5) {
                        st.stack.remove(0);
                    }
                    st.seen_width = true;
                    if st.stack.len() >= 4 && depth + 1 < MAX_DEPTH {
                        let (adx, ady, bc, ac) = (
                            st.stack[0],
                            st.stack[1],
                            st.stack[2] as usize,
                            st.stack[3] as usize,
                        );
                        let lookup = |c: usize| {
                            ADOBE_STANDARD
                                .get(c)
                                .and_then(|&n| self.name_to_gid.get(n))
                                .and_then(|&g| self.charstrings.get(g as usize))
                                .and_then(|r| self.bytes.get(r.clone()))
                        };
                        if let Some(bcs) = lookup(bc) {
                            let (ox, oy) = (st.pen.ox, st.pen.oy);
                            st.reset_pen();
                            self.eval_t2(bcs, fd, st, depth + 1);
                            st.done = false;
                            if let Some(acs) = lookup(ac) {
                                st.pen.ox = ox + adx;
                                st.pen.oy = oy + ady;
                                st.reset_pen();
                                self.eval_t2(acs, fd, st, depth + 1);
                            }
                            st.pen.ox = ox;
                            st.pen.oy = oy;
                        }
                    }
                    st.done = true;
                    return;
                }
                12 => {
                    let Some(&b1) = cs.get(at) else { break };
                    at += 1;
                    eval_t2_esc(b1, st);
                }
                _ => st.stack.clear(),
            }
        }
    }
}

struct T2State {
    pen: PathPen,
    stack: Vec<f64>,
    transient: [f64; 32],
    seen_width: bool,
    n_stems: usize,
    steps: usize,
    done: bool,
}

impl T2State {
    fn strip_odd(&mut self) {
        if !self.seen_width && self.stack.len() % 2 == 1 {
            self.stack.remove(0);
        }
        self.seen_width = true;
    }

    fn strip_gt(&mut self, n: usize) {
        if !self.seen_width && self.stack.len() > n {
            self.stack.remove(0);
        }
        self.seen_width = true;
    }

    fn reset_pen(&mut self) {
        self.pen.reset_for_component();
        self.seen_width = false;
        self.n_stems = 0;
        self.stack.clear();
    }
}

fn eval_t2_esc(op: u8, st: &mut T2State) {
    let s = &mut st.stack;
    match op {
        34 if s.len() >= 7 => {
            st.pen.curve_rel(s[0], 0.0, s[1], s[2], s[3], 0.0);
            st.pen.curve_rel(s[4], 0.0, s[5], -s[2], s[6], 0.0);
            s.clear();
        }
        35 if s.len() >= 12 => {
            st.pen.curve_rel(s[0], s[1], s[2], s[3], s[4], s[5]);
            st.pen.curve_rel(s[6], s[7], s[8], s[9], s[10], s[11]);
            s.clear();
        }
        36 if s.len() >= 9 => {
            st.pen.curve_rel(s[0], s[1], s[2], s[3], s[4], 0.0);
            st.pen
                .curve_rel(s[5], 0.0, s[6], s[7], s[8], -(s[1] + s[3] + s[7]));
            s.clear();
        }
        37 if s.len() >= 11 => {
            let sx = s[0] + s[2] + s[4] + s[6] + s[8];
            let sy = s[1] + s[3] + s[5] + s[7] + s[9];
            let (dx6, dy6) = if sx.abs() > sy.abs() {
                (s[10], -sy)
            } else {
                (-sx, s[10])
            };
            st.pen.curve_rel(s[0], s[1], s[2], s[3], s[4], s[5]);
            st.pen.curve_rel(s[6], s[7], s[8], s[9], dx6, dy6);
            s.clear();
        }
        3 | 4 | 10 | 11 | 12 | 15 | 24 => {
            if let (Some(b), Some(a)) = (s.pop(), s.pop()) {
                let res = match op {
                    3 => f64::from(u8::from(a != 0.0 && b != 0.0)),
                    4 => f64::from(u8::from(a != 0.0 || b != 0.0)),
                    10 => a + b,
                    11 => a - b,
                    12 => {
                        if b != 0.0 {
                            a / b
                        } else {
                            0.0
                        }
                    }
                    15 => f64::from(u8::from(a == b)),
                    _ => a * b,
                };
                s.push(if res.is_finite() { res } else { 0.0 });
            }
        }
        5 => {
            if let Some(a) = s.pop() {
                s.push(f64::from(u8::from(a == 0.0)));
            }
        }
        9 => {
            if let Some(a) = s.last_mut() {
                *a = a.abs();
            }
        }
        14 => {
            if let Some(a) = s.last_mut() {
                *a = -*a;
            }
        }
        18 => {
            s.pop();
        }
        20 => {
            if let (Some(i), Some(v)) = (s.pop(), s.pop()) {
                if i >= 0.0 && i.is_finite() {
                    if let Some(slot) = st.transient.get_mut(i as usize) {
                        *slot = v;
                    }
                }
            }
        }
        21 => {
            if let Some(i) = s.pop() {
                let v = if i >= 0.0 && i.is_finite() {
                    st.transient.get(i as usize).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                s.push(v);
            }
        }
        22 => {
            if s.len() >= 4 {
                let v2 = s.pop().unwrap_or(0.0);
                let v1 = s.pop().unwrap_or(0.0);
                let s2 = s.pop().unwrap_or(0.0);
                let s1 = s.pop().unwrap_or(0.0);
                s.push(if v1 <= v2 { s1 } else { s2 });
            }
        }
        23 => {
            if s.len() < MAX_STACK {
                s.push(0.5);
            }
        }
        26 => {
            if let Some(a) = s.last_mut() {
                *a = if *a >= 0.0 { a.sqrt() } else { 0.0 };
            }
        }
        27 => {
            if let Some(&a) = s.last() {
                if s.len() < MAX_STACK {
                    s.push(a);
                }
            }
        }
        28 => {
            if s.len() >= 2 {
                let n = s.len();
                s.swap(n - 2, n - 1);
            }
        }
        29 => {
            if let Some(i) = s.pop() {
                let k = (i as isize).max(0) as usize;
                if let Some(&v) = s.len().checked_sub(1 + k).and_then(|j| s.get(j)) {
                    s.push(v);
                }
            }
        }
        30 => {
            if let (Some(j), Some(n)) = (s.pop(), s.pop()) {
                let nu = if n >= 1.0 && n.is_finite() { n as usize } else { 0 };
                if nu > 0 && nu <= s.len() {
                    let si = s.len() - nu;
                    let rot = (j as i32).rem_euclid(nu as i32) as usize;
                    s[si..].rotate_right(rot);
                }
            }
        }
        _ => s.clear(),
    }
}

// ============================================================================
// Embedded Type 1 (PFB/PFA unwrap, eexec decrypt, CharStrings + flex + seac)
// ============================================================================

struct Type1RenderFace {
    matrix: [f64; 6],
    subrs: Vec<Vec<u8>>,
    charstrings: Vec<Vec<u8>>,
    name_to_gid: HashMap<String, u32>,
    encoding_names: Vec<Option<String>>,
}

fn unwrap_pfb(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.get(..2) != Some(&[0x80, 0x01]) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at + 2 <= bytes.len() && bytes[at] == 0x80 {
        let k = bytes[at + 1];
        if k == 3 {
            break;
        } else if k != 1 && k != 2 {
            return None;
        }
        let len = u32::from_le_bytes([
            *bytes.get(at + 2)?,
            *bytes.get(at + 3)?,
            *bytes.get(at + 4)?,
            *bytes.get(at + 5)?,
        ]) as usize;
        at += 6;
        out.extend_from_slice(bytes.get(at..at.checked_add(len)?)?);
        at += len;
    }
    Some(out)
}

fn t1_decrypt(cipher: &[u8], mut r: u16, skip: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(cipher.len().saturating_sub(skip));
    for (i, &c) in cipher.iter().enumerate() {
        let p = c ^ (r >> 8) as u8;
        r = u16::from(c)
            .wrapping_add(r)
            .wrapping_mul(52845)
            .wrapping_add(22719);
        if i >= skip {
            out.push(p);
        }
    }
    out
}

fn find_eexec_body(bytes: &[u8]) -> Option<Vec<u8>> {
    let is_ws = |b: u8| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0c);
    let at = bytes.windows(5).enumerate().find_map(|(i, w)| {
        (w == b"eexec"
            && (i == 0 || is_ws(bytes[i - 1]))
            && bytes.get(i + 5).is_some_and(|&b| is_ws(b)))
        .then_some(i + 5)
    })?;
    let start = if bytes.get(at..at + 2) == Some(b"\r\n") {
        at + 2
    } else {
        at + 1
    };
    let rest = bytes.get(start..)?;
    let (mut hex_n, mut ws_n, mut is_hex) = (0usize, 0usize, false);
    for &b in rest {
        if is_ws(b) {
            ws_n += 1;
            if ws_n > 16 && hex_n == 0 {
                break;
            }
        } else if b.is_ascii_hexdigit() {
            hex_n += 1;
            if hex_n == 8 {
                is_hex = true;
                break;
            }
        } else {
            break;
        }
    }
    if !is_hex {
        return Some(t1_decrypt(rest, 55665, 4));
    }
    let mut dec = Vec::with_capacity(rest.len() / 2);
    let mut hi: Option<u8> = None;
    for &b in rest {
        if is_ws(b) {
            continue;
        }
        let v = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => break,
        };
        match hi.take() {
            None => hi = Some(v),
            Some(h) => dec.push((h << 4) | v),
        }
    }
    Some(t1_decrypt(&dec, 55665, 4))
}

struct PsScan<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> PsScan<'a> {
    fn next_tok(&mut self) -> Option<&'a [u8]> {
        while let Some(&b) = self.data.get(self.at) {
            if matches!(b, 0 | 9 | 10 | 12 | 13 | 32) {
                self.at += 1;
            } else if b == b'%' {
                while self.data.get(self.at).is_some_and(|&c| c != 10 && c != 13) {
                    self.at += 1;
                }
            } else {
                break;
            }
        }
        let start = self.at;
        let &b = self.data.get(self.at)?;
        if b == b'(' {
            self.at += 1;
            let mut depth = 1usize;
            while let Some(&c) = self.data.get(self.at) {
                self.at += 1;
                match c {
                    b'\\' => self.at = (self.at + 1).min(self.data.len()),
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            return Some(&self.data[start..self.at]);
        }
        let delim = |c: u8| {
            matches!(
                c,
                0 | 9 | 10 | 12 | 13 | 32 | b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
            )
        };
        if b == b'/' {
            self.at += 1;
            while self.data.get(self.at).is_some_and(|&c| !delim(c)) {
                self.at += 1;
            }
            return Some(&self.data[start..self.at]);
        }
        if delim(b) {
            self.at += 1;
            return Some(&self.data[start..self.at]);
        }
        while self.data.get(self.at).is_some_and(|&c| !delim(c)) {
            self.at += 1;
        }
        Some(&self.data[start..self.at])
    }

    fn read_int(&mut self) -> Option<i32> {
        std::str::from_utf8(self.next_tok()?).ok()?.parse().ok()
    }

    fn read_bin(&mut self, len: usize) -> Option<Range<usize>> {
        let s = self.at.checked_add(1)?;
        let e = s.checked_add(len)?;
        (e <= self.data.len()).then(|| {
            self.at = e;
            s..e
        })
    }
}

fn type1_builtin_names(bytes: &[u8]) -> Vec<Option<String>> {
    let mut names: Vec<Option<String>> = vec![None; 256];
    let hdr_len = bytes.len().min(65_536);
    let end = bytes[..hdr_len]
        .windows(5)
        .position(|w| w == b"eexec")
        .unwrap_or(hdr_len);
    let mut scan = PsScan {
        data: &bytes[..end],
        at: 0,
    };
    while let Some(tok) = scan.next_tok() {
        if tok != b"/Encoding" {
            continue;
        }
        let Some(first) = scan.next_tok() else {
            break;
        };
        if first == b"StandardEncoding" {
            for (code, name) in ADOBE_STANDARD.iter().enumerate() {
                if !name.is_empty() {
                    names[code] = Some((*name).to_owned());
                }
            }
            return names;
        }
        while let Some(t) = scan.next_tok() {
            match t {
                b"dup" => {
                    if let (Some(code), Some(name_tok)) = (scan.read_int(), scan.next_tok()) {
                        if (0..256).contains(&code)
                            && name_tok.starts_with(b"/")
                            && name_tok.len() > 1
                        {
                            names[code as usize] =
                                Some(String::from_utf8_lossy(&name_tok[1..]).into_owned());
                        }
                    }
                }
                b"def" | b"readonly" => break,
                _ => {}
            }
        }
        break;
    }
    names
}

fn parse_t1_matrix(header: &[u8]) -> [f64; 6] {
    let text = String::from_utf8_lossy(&header[..header.len().min(32_768)]);
    let Some(rest) = text.find("/FontMatrix").map(|at| &text[at + 11..]) else {
        return DEFAULT_FM;
    };
    let Some(o) = rest.find(['[', '{']) else {
        return DEFAULT_FM;
    };
    let Some(c) = rest[o..].find([']', '}']).map(|c| o + c) else {
        return DEFAULT_FM;
    };
    let v: Vec<f64> = rest[o + 1..c]
        .split_whitespace()
        .filter_map(|w| w.parse().ok())
        .collect();
    finite_matrix6(&v).unwrap_or(DEFAULT_FM)
}

struct T1State {
    pen: PathPen,
    stack: Vec<f64>,
    ps_stack: Vec<f64>,
    flex_active: bool,
    flex_pts: Vec<(f64, f64)>,
    sbx: f64,
    steps: usize,
    done: bool,
}

impl Type1RenderFace {
    fn parse(bytes: &[u8], encoding_names: Vec<Option<String>>) -> Option<Self> {
        let matrix = parse_t1_matrix(bytes);
        let plain = find_eexec_body(bytes)?;
        let mut scan = PsScan { data: &plain, at: 0 };
        let mut len_iv = 4i32;
        let mut raw_subrs: Vec<(usize, Range<usize>)> = Vec::new();
        let mut raw_chars: Vec<(String, Range<usize>)> = Vec::new();

        while let Some(tok) = scan.next_tok() {
            match tok {
                b"/lenIV" => {
                    if let Some(v) = scan.read_int().filter(|&v| v <= MAX_T1_LEN_IV) {
                        len_iv = v;
                    }
                }
                b"/Subrs" => {
                    while let Some(t) = scan.next_tok() {
                        match t {
                            b"dup" => {
                                let (Some(idx), Some(len), Some(_)) =
                                    (scan.read_int(), scan.read_int(), scan.next_tok())
                                else {
                                    break;
                                };
                                if idx < 0 || len < 0 || idx > MAX_T1_SUBR_IDX {
                                    break;
                                }
                                let Some(r) = scan.read_bin(len as usize) else {
                                    break;
                                };
                                raw_subrs.push((idx as usize, r));
                            }
                            b"def" | b"ND" | b"|-" => break,
                            b"/CharStrings" => {
                                scan.at -= t.len();
                                break;
                            }
                            _ => {}
                        }
                    }
                }
                b"/CharStrings" => {
                    while let Some(t) = scan.next_tok() {
                        if t == b"begin" {
                            break;
                        }
                    }
                    while let Some(t) = scan.next_tok() {
                        if t == b"end" {
                            break;
                        }
                        if t.starts_with(b"/") {
                            let Some(len) = scan.read_int().filter(|&l| l >= 0) else {
                                continue;
                            };
                            if scan.next_tok().is_none() {
                                break;
                            }
                            let Some(r) = scan.read_bin(len as usize) else {
                                break;
                            };
                            raw_chars.push((String::from_utf8_lossy(&t[1..]).into_owned(), r));
                        }
                    }
                }
                _ => {}
            }
        }

        if raw_chars.is_empty() {
            return None;
        }
        let dec = |r: Range<usize>| {
            if len_iv < 0 {
                plain[r].to_vec()
            } else {
                t1_decrypt(&plain[r], 4330, len_iv as usize)
            }
        };
        let mut subrs = Vec::new();
        for (idx, r) in raw_subrs {
            if idx >= subrs.len() {
                subrs.resize(idx + 1, Vec::new());
            }
            subrs[idx] = dec(r);
        }
        let mut charstrings = vec![Vec::new()];
        let mut name_to_gid = HashMap::from([(".notdef".to_owned(), 0u32)]);
        for (name, r) in raw_chars {
            let cs = dec(r);
            if name == ".notdef" {
                charstrings[0] = cs;
            } else if !name_to_gid.contains_key(&name) {
                name_to_gid.insert(name, charstrings.len() as u32);
                charstrings.push(cs);
            }
        }
        Some(Self {
            matrix,
            subrs,
            charstrings,
            name_to_gid,
            encoding_names,
        })
    }

    fn gid(&self, code: u32) -> u32 {
        self.encoding_names
            .get(code as usize)
            .and_then(|n| n.as_deref())
            .and_then(|n| self.name_to_gid.get(n).copied())
            .unwrap_or(0)
    }

    fn outline(&self, code: u32) -> ResolvedGlyph {
        let Some(cs) = self.charstrings.get(self.gid(code) as usize) else {
            return ResolvedGlyph::Empty;
        };
        let mut st = T1State {
            pen: PathPen::new(self.matrix),
            stack: Vec::with_capacity(24),
            ps_stack: Vec::with_capacity(8),
            flex_active: false,
            flex_pts: Vec::new(),
            sbx: 0.0,
            steps: 0,
            done: false,
        };
        self.eval_t1(cs, &mut st, 0);
        st.pen.finish()
    }

    fn eval_t1(&self, cs: &[u8], st: &mut T1State, depth: usize) {
        if depth >= MAX_DEPTH {
            return;
        }
        let mut at = 0;
        while at < cs.len() && !st.done && st.steps < MAX_STEPS {
            st.steps += 1;
            let b0 = cs[at];
            at += 1;
            if let Some(num) = read_cs_num(cs, &mut at, b0, false) {
                if st.stack.len() < MAX_STACK {
                    st.stack.push(num);
                }
                continue;
            }
            if matches!(b0, 5..=8 | 30 | 31) && st.pen.apply_path(b0, &mut st.stack) {
                continue;
            }
            match b0 {
                1 | 3 => st.stack.clear(),
                9 => {
                    st.pen.close_subpath();
                    st.stack.clear();
                }
                13 => {
                    if let Some(&sbx) = st.stack.first() {
                        st.sbx = sbx;
                        st.pen.x = sbx;
                        st.pen.y = 0.0;
                    }
                    st.stack.clear();
                }
                21 | 22 | 4 => {
                    let (dx, dy) = match b0 {
                        21 if st.stack.len() >= 2 => (st.stack[0], st.stack[1]),
                        22 if !st.stack.is_empty() => (st.stack[0], 0.0),
                        4 if !st.stack.is_empty() => (0.0, st.stack[0]),
                        _ => (0.0, 0.0),
                    };
                    if st.flex_active {
                        st.pen.x += dx;
                        st.pen.y += dy;
                    } else {
                        st.pen.move_rel(dx, dy);
                    }
                    st.stack.clear();
                }
                10 => {
                    if let Some(n) = st.stack.pop() {
                        if let Some(sub) = usize::try_from(n as i32)
                            .ok()
                            .and_then(|i| self.subrs.get(i))
                        {
                            self.eval_t1(sub, st, depth + 1);
                        }
                    }
                }
                11 => return,
                14 => {
                    st.done = true;
                    return;
                }
                12 => {
                    let Some(&b1) = cs.get(at) else { break };
                    at += 1;
                    match b1 {
                        0 | 1 | 2 => st.stack.clear(),
                        7 => {
                            if st.stack.len() >= 2 {
                                st.sbx = st.stack[0];
                                st.pen.x = st.stack[0];
                                st.pen.y = st.stack[1];
                            }
                            st.stack.clear();
                        }
                        12 => {
                            if let (Some(b), Some(a)) = (st.stack.pop(), st.stack.pop()) {
                                let res = if b != 0.0 { a / b } else { 0.0 };
                                st.stack.push(if res.is_finite() { res } else { 0.0 });
                            }
                        }
                        16 => {
                            let (Some(osub), Some(argc)) = (st.stack.pop(), st.stack.pop()) else {
                                continue;
                            };
                            let count = (argc as isize).max(0).min(st.stack.len() as isize) as usize;
                            let args: Vec<f64> = (0..count)
                                .map(|_| st.stack.pop().unwrap_or(0.0))
                                .collect();
                            match osub as i32 {
                                1 => {
                                    st.flex_active = true;
                                    st.flex_pts.clear();
                                }
                                2 => {
                                    if st.flex_active {
                                        st.flex_pts.push((st.pen.x, st.pen.y));
                                    }
                                }
                                0 => {
                                    if st.flex_pts.len() >= 7 {
                                        let p = &st.flex_pts;
                                        st.pen.curve_abs(
                                            p[1].0, p[1].1, p[2].0, p[2].1, p[3].0, p[3].1,
                                        );
                                        st.pen.curve_abs(
                                            p[4].0, p[4].1, p[5].0, p[5].1, p[6].0, p[6].1,
                                        );
                                    }
                                    st.flex_active = false;
                                    st.flex_pts.clear();
                                    st.ps_stack.push(args.first().copied().unwrap_or(0.0));
                                    st.ps_stack.push(args.get(1).copied().unwrap_or(0.0));
                                }
                                _ => st.ps_stack.extend(args),
                            }
                        }
                        17 => {
                            if st.stack.len() < MAX_STACK {
                                st.stack.push(st.ps_stack.pop().unwrap_or(0.0));
                            }
                        }
                        33 => {
                            if st.stack.len() >= 2 {
                                st.pen.x = st.stack[0];
                                st.pen.y = st.stack[1];
                            }
                            st.stack.clear();
                        }
                        6 if st.stack.len() >= 5 && depth + 1 < MAX_DEPTH => {
                            let (asb, adx, ady, bc, ac) = (
                                st.stack[0],
                                st.stack[1],
                                st.stack[2],
                                st.stack[3] as usize,
                                st.stack[4] as usize,
                            );
                            st.stack.clear();
                            let lookup = |c: usize| {
                                ADOBE_STANDARD
                                    .get(c)
                                    .and_then(|&n| self.name_to_gid.get(n))
                                    .and_then(|&g| self.charstrings.get(g as usize))
                            };
                            if let Some(bcs) = lookup(bc) {
                                let (ox, oy) = (st.pen.ox, st.pen.oy);
                                st.pen.reset_for_component();
                                self.eval_t1(bcs, st, depth + 1);
                                let bsbx = st.sbx;
                                st.done = false;
                                if let Some(acs) = lookup(ac) {
                                    st.pen.ox = ox + adx - asb + bsbx;
                                    st.pen.oy = oy + ady;
                                    st.pen.reset_for_component();
                                    self.eval_t1(acs, st, depth + 1);
                                }
                                st.pen.ox = ox;
                                st.pen.oy = oy;
                            }
                            st.done = true;
                            return;
                        }
                        _ => st.stack.clear(),
                    }
                }
                _ => st.stack.clear(),
            }
        }
    }
}

// ============================================================================
// Type 3 Font (/CharProcs + /FontMatrix + /Resources)
// ============================================================================

struct Type3RenderFace {
    font_matrix: [f32; 6],
    resources: Option<Dictionary>,
    encoding_names: Vec<Option<String>>,
    charprocs: HashMap<String, Object>,
}

impl Type3RenderFace {
    fn load(doc: &Document, dict: &Dictionary) -> Option<Self> {
        let Object::Dictionary(procs) = entry(doc, dict, b"CharProcs")? else {
            return None;
        };
        let font_matrix = match entry(doc, dict, b"FontMatrix") {
            Some(Object::Array(m)) if m.len() >= 6 => {
                let mut vals = [0.0f32; 6];
                let mut all_finite = true;
                for (slot, obj) in vals.iter_mut().zip(m.iter().take(6)) {
                    let v = deref(doc, obj).map(number).unwrap_or(0.0) as f32;
                    if !v.is_finite() {
                        all_finite = false;
                        break;
                    }
                    *slot = v;
                }
                if all_finite { vals } else { DEFAULT_FM_F32 }
            }
            _ => DEFAULT_FM_F32,
        };
        let resources = match entry(doc, dict, b"Resources") {
            Some(Object::Dictionary(res)) => Some(res.clone()),
            _ => None,
        };
        let encoding_names =
            encoding::simple_names(&parse_encoding_spec(doc, dict), true, false, vec![None; 256]);
        let mut charprocs = HashMap::new();
        for (k, v) in procs.iter() {
            let resolved = deref(doc, v).unwrap_or(v).clone();
            charprocs.insert(String::from_utf8_lossy(k).into_owned(), resolved);
        }
        Some(Self {
            font_matrix,
            resources,
            encoding_names,
            charprocs,
        })
    }

    fn outline(&self, code: u32) -> ResolvedGlyph {
        let Some(name) = self
            .encoding_names
            .get(code as usize)
            .and_then(|n| n.as_deref())
        else {
            return ResolvedGlyph::Empty;
        };
        let Some(charproc) = self.charprocs.get(name) else {
            return ResolvedGlyph::Empty;
        };
        ResolvedGlyph::Type3 {
            charproc: charproc.clone(),
            font_matrix: self.font_matrix,
            resources: self.resources.clone(),
        }
    }
}

// ============================================================================
// Unembedded Standard 14 & CJK Fallback Font Resolution
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FallbackFamily {
    Helvetica,
    Arial,
    Sans,
    Serif,
    Mono,
    CjkSans,
    CjkSerif,
    Symbol,
    Dingbats,
}

struct FallbackRenderFace {
    family: FallbackFamily,
    bold: bool,
    italic: bool,
    primary_bytes: Option<Arc<Vec<u8>>>,
    primary_face_index: u32,
    encoding_names: Vec<Option<String>>,
}

impl FallbackRenderFace {
    fn load(
        doc: &Document,
        dict: &Dictionary,
        subtype: &str,
        cid_ordering: Option<&str>,
        symbolic: bool,
    ) -> Self {
        let raw_name = name_of(doc, dict, b"BaseFont")
            .or_else(|| name_of(doc, dict, b"Name"))
            .unwrap_or_default();
        let clean = strip_subset_prefix(&raw_name);
        let descriptor = match entry(doc, dict, b"FontDescriptor") {
            Some(Object::Dictionary(d)) => Some(d),
            _ => None,
        };
        let flags = descriptor
            .and_then(|d| entry(doc, d, b"Flags"))
            .map(number)
            .unwrap_or(0.0) as i64;
        let (family, bold, italic) = classify_fallback_font(clean, flags, cid_ordering);

        let primary_bytes = fallback_candidates(family, bold, italic)
            .iter()
            .find_map(|&filename| load_fallback_font_bytes(filename));
        let primary_face_index = primary_bytes
            .as_deref()
            .map(|b| select_ttc_face_index(b, bold, italic))
            .unwrap_or(0);

        let encoding_names = if subtype != "Type0" {
            let spec = parse_encoding_spec(doc, dict);
            encoding::simple_names(&spec, false, symbolic, vec![None; 256])
        } else {
            Vec::new()
        };

        Self {
            family,
            bold,
            italic,
            primary_bytes,
            primary_face_index,
            encoding_names,
        }
    }

    fn resolve_char(&self, code: u32, unicode: Option<char>) -> Option<char> {
        if let Some(ch) = unicode.filter(|&c| c != '\u{FFFD}' && c != '\0') {
            return Some(ch);
        }
        if self.family == FallbackFamily::Symbol {
            if let Some(ch) = symbol_code_to_char(code) {
                return Some(ch);
            }
        }
        if let Some(Some(name)) = self.encoding_names.get(code as usize) {
            let ucs = encoding::unicode_from_glyph_name(name);
            if ucs != REPLACEMENT {
                if let Some(ch) = char::from_u32(ucs) {
                    return Some(ch);
                }
            }
        }
        if (0x20..=0x7E).contains(&code) {
            return char::from_u32(code);
        }
        None
    }

    fn outline_with_advance(
        &self,
        code: u32,
        unicode: Option<char>,
    ) -> (ResolvedGlyph, Option<f32>) {
        let Some(ch) = self.resolve_char(code, unicode) else {
            return (ResolvedGlyph::Empty, None);
        };
        if ch.is_control() {
            return (ResolvedGlyph::Empty, None);
        }
        if let Some(bytes) = &self.primary_bytes {
            if let Some(face) = parse_ttf_face_at(bytes, self.primary_face_index) {
                if let Some(gid) = face.glyph_index(ch).filter(|g| g.0 != 0) {
                    let adv = fallback_advance_1000(&face, gid);
                    return (outline_ttf_gid(&face, u32::from(gid.0)), adv);
                }
            }
        }
        // Universal fallback for glyphs absent from the primary font (e.g., CJK or math symbols).
        const UNIVERSAL: &[&str] = &[
            "SourceHanSansCN-Regular.ttf",
            "SourceHanSerifCN-Regular.ttf",
            "GoNotoKurrent-Regular.ttf",
            "Hiragino Sans GB.ttc",
            "STHeiti Medium.ttc",
            "NotoSans-Regular.ttf",
            "Arial Unicode.ttf",
        ];
        for &filename in UNIVERSAL {
            if let Some(bytes) = load_fallback_font_bytes(filename) {
                let face_idx = select_ttc_face_index(&bytes, self.bold, self.italic);
                if let Some(face) = parse_ttf_face_at(&bytes, face_idx) {
                    if let Some(gid) = face.glyph_index(ch).filter(|g| g.0 != 0) {
                        let adv = fallback_advance_1000(&face, gid);
                        return (outline_ttf_gid(&face, u32::from(gid.0)), adv);
                    }
                }
            }
        }
        (ResolvedGlyph::Empty, None)
    }
}

fn fallback_advance_1000(face: &TtfFace<'_>, gid: GlyphId) -> Option<f32> {
    let upem = face.units_per_em();
    if upem == 0 {
        return None;
    }
    let adv = face.glyph_hor_advance(gid)?;
    if adv == 0 {
        return None;
    }
    let val = (f32::from(adv) / f32::from(upem)) * 1000.0;
    val.is_finite().then_some(val)
}

fn strip_subset_prefix(name: &str) -> &str {
    let b = name.as_bytes();
    if b.len() > 7 && b[6] == b'+' && b[..6].iter().all(u8::is_ascii_uppercase) {
        &name[7..]
    } else {
        name
    }
}

fn classify_fallback_font(
    name: &str,
    flags: i64,
    cid_ordering: Option<&str>,
) -> (FallbackFamily, bool, bool) {
    let lower = name.to_ascii_lowercase();
    let bold = lower.contains("bold")
        || lower.contains("heavy")
        || lower.contains("black")
        || lower.contains("demi")
        || lower.contains("semibold")
        || lower.ends_with("-b")
        || lower.ends_with(",b");
    let italic = lower.contains("italic")
        || lower.contains("oblique")
        || lower.contains("slant")
        || (flags & 64 != 0);

    let is_cjk_ordering = cid_ordering.is_some_and(|ord| {
        let o = ord.to_ascii_lowercase();
        o.contains("gb1") || o.contains("cns1") || o.contains("japan1") || o.contains("korea1")
    });

    let family = if lower == "symbol"
        || lower.starts_with("symbol-")
        || lower.starts_with("symbol,")
        || lower == "symbolmt"
    {
        FallbackFamily::Symbol
    } else if lower.contains("zapfdingbats") || lower.contains("dingbats") {
        FallbackFamily::Dingbats
    } else if lower.contains("song")
        || lower.contains("simsun")
        || lower.contains("ming")
        || lower.contains("kaiti")
        || lower.contains("mincho")
        || lower.contains("batang")
        || lower.contains("sourcehanserif")
        || lower.contains("notoserifcjk")
        || lower.contains("serifcn")
        || lower.contains("serifsc")
        || lower.contains("seriftc")
        || lower.contains("serifjp")
        || lower.contains("serifkr")
    {
        FallbackFamily::CjkSerif
    } else if lower.contains("simhei")
        || lower.contains("heiti")
        || lower.contains("yahei")
        || lower.contains("msyh")
        || lower.contains("pingfang")
        || lower.contains("hiragino")
        || lower.contains("gothic")
        || lower.contains("gulim")
        || lower.contains("dotum")
        || lower.contains("malgun")
        || lower.contains("meiryo")
        || lower.contains("sourcehansans")
        || lower.contains("notosanscjk")
        || lower.contains("sanscn")
        || lower.contains("sanssc")
        || lower.contains("sanstc")
        || lower.contains("dengxian")
        || lower.contains("youyuan")
        || lower.contains("wqy")
    {
        FallbackFamily::CjkSans
    } else if is_cjk_ordering {
        if flags & 2 != 0 {
            FallbackFamily::CjkSerif
        } else {
            FallbackFamily::CjkSans
        }
    } else if lower.contains("courier")
        || lower.contains("mono")
        || lower.contains("consolas")
        || lower.contains("menlo")
        || lower.contains("monaco")
        || lower.contains("inconsolata")
        || lower.contains("typewriter")
        || lower.starts_with("cmtt")
        || lower.starts_with("lmtt")
        || (flags & 1 != 0)
    {
        FallbackFamily::Mono
    } else if lower.contains("times")
        || lower.contains("serif")
        || lower.contains("georgia")
        || lower.contains("garamond")
        || lower.contains("palatino")
        || lower.contains("cambria")
        || lower.contains("bookman")
        || lower.contains("century")
        || lower.contains("baskerville")
        || lower.contains("caslon")
        || lower.contains("minion")
        || lower.contains("charter")
        || lower.starts_with("cmr")
        || lower.starts_with("cmbx")
        || lower.starts_with("cmti")
        || lower.starts_with("lmroman")
        || lower.contains("nimbusrom")
        || (flags & 2 != 0)
    {
        FallbackFamily::Serif
    } else if lower.contains("helvetica") || lower.contains("nimbussan") {
        FallbackFamily::Helvetica
    } else if lower.contains("arial") {
        FallbackFamily::Arial
    } else {
        FallbackFamily::Sans
    };

    (family, bold, italic)
}

fn fallback_candidates(family: FallbackFamily, bold: bool, italic: bool) -> &'static [&'static str] {
    match (family, bold, italic) {
        (FallbackFamily::Helvetica, true, true) => &[
            "Helvetica.ttc",
            "Arial Bold Italic.ttf",
            "arialbi.ttf",
            "NotoSans-BoldItalic.ttf",
            "NotoSans-Bold.ttf",
            "NotoSans-Regular.ttf",
        ],
        (FallbackFamily::Helvetica, true, false) => &[
            "Helvetica.ttc",
            "Arial Bold.ttf",
            "arialbd.ttf",
            "NotoSans-Bold.ttf",
            "NotoSans-Regular.ttf",
        ],
        (FallbackFamily::Helvetica, false, true) => &[
            "Helvetica.ttc",
            "Arial Italic.ttf",
            "ariali.ttf",
            "NotoSans-Italic.ttf",
            "NotoSans-Regular.ttf",
        ],
        (FallbackFamily::Helvetica, false, false) => &[
            "Helvetica.ttc",
            "Arial.ttf",
            "arial.ttf",
            "NotoSans-Regular.ttf",
            "LiberationSans-Regular.ttf",
            "DejaVuSans.ttf",
        ],
        (FallbackFamily::Arial, true, true) => &[
            "Arial Bold Italic.ttf",
            "arialbi.ttf",
            "Helvetica.ttc",
            "NotoSans-BoldItalic.ttf",
            "NotoSans-Bold.ttf",
            "NotoSans-Regular.ttf",
        ],
        (FallbackFamily::Arial, true, false) => &[
            "Arial Bold.ttf",
            "arialbd.ttf",
            "Helvetica.ttc",
            "NotoSans-Bold.ttf",
            "NotoSans-Regular.ttf",
        ],
        (FallbackFamily::Arial, false, true) => &[
            "Arial Italic.ttf",
            "ariali.ttf",
            "Helvetica.ttc",
            "NotoSans-Italic.ttf",
            "NotoSans-Regular.ttf",
        ],
        (FallbackFamily::Arial, false, false) => &[
            "Arial.ttf",
            "arial.ttf",
            "Helvetica.ttc",
            "NotoSans-Regular.ttf",
            "LiberationSans-Regular.ttf",
            "DejaVuSans.ttf",
        ],
        (FallbackFamily::Sans, true, true) => &[
            "NotoSans-BoldItalic.ttf",
            "Arial Bold Italic.ttf",
            "arialbi.ttf",
            "Helvetica.ttc",
            "NotoSans-Bold.ttf",
            "NotoSans-Regular.ttf",
        ],
        (FallbackFamily::Sans, true, false) => &[
            "NotoSans-Bold.ttf",
            "Arial Bold.ttf",
            "arialbd.ttf",
            "Helvetica.ttc",
            "NotoSans-Regular.ttf",
        ],
        (FallbackFamily::Sans, false, true) => &[
            "NotoSans-Italic.ttf",
            "Arial Italic.ttf",
            "ariali.ttf",
            "Helvetica.ttc",
            "NotoSans-Regular.ttf",
        ],
        (FallbackFamily::Sans, false, false) => &[
            "NotoSans-Regular.ttf",
            "Helvetica.ttc",
            "Arial.ttf",
            "arial.ttf",
            "LiberationSans-Regular.ttf",
            "DejaVuSans.ttf",
        ],
        (FallbackFamily::Serif, true, true) => &[
            "Times.ttc",
            "Times New Roman Bold Italic.ttf",
            "timesbi.ttf",
            "NotoSerif-BoldItalic.ttf",
            "NotoSerif-Bold.ttf",
            "NotoSerif-Regular.ttf",
        ],
        (FallbackFamily::Serif, true, false) => &[
            "Times.ttc",
            "Times New Roman Bold.ttf",
            "timesbd.ttf",
            "NotoSerif-Bold.ttf",
            "NotoSerif-Regular.ttf",
        ],
        (FallbackFamily::Serif, false, true) => &[
            "Times.ttc",
            "Times New Roman Italic.ttf",
            "timesi.ttf",
            "NotoSerif-Italic.ttf",
            "NotoSerif-Regular.ttf",
        ],
        (FallbackFamily::Serif, false, false) => &[
            "Times.ttc",
            "Times New Roman.ttf",
            "times.ttf",
            "NotoSerif-Regular.ttf",
            "LiberationSerif-Regular.ttf",
            "DejaVuSerif.ttf",
        ],
        (FallbackFamily::Mono, true, true) => &[
            "Courier New Bold Italic.ttf",
            "courbi.ttf",
            "Menlo.ttc",
            "Courier.ttc",
            "DejaVuSansMono-BoldOblique.ttf",
            "NotoSans-BoldItalic.ttf",
            "NotoSans-Regular.ttf",
        ],
        (FallbackFamily::Mono, true, false) => &[
            "Courier New Bold.ttf",
            "courbd.ttf",
            "Menlo.ttc",
            "Courier.ttc",
            "DejaVuSansMono-Bold.ttf",
            "NotoSans-Bold.ttf",
            "NotoSans-Regular.ttf",
        ],
        (FallbackFamily::Mono, false, true) => &[
            "Courier New Italic.ttf",
            "couri.ttf",
            "Menlo.ttc",
            "Courier.ttc",
            "DejaVuSansMono-Oblique.ttf",
            "NotoSans-Italic.ttf",
            "NotoSans-Regular.ttf",
        ],
        (FallbackFamily::Mono, false, false) => &[
            "Courier New.ttf",
            "cour.ttf",
            "Menlo.ttc",
            "Courier.ttc",
            "LiberationMono-Regular.ttf",
            "DejaVuSansMono.ttf",
            "NotoSans-Regular.ttf",
        ],
        (FallbackFamily::CjkSans, true, _) => &[
            "SourceHanSansCN-Bold.ttf",
            "SourceHanSansCN-Regular.ttf",
            "GoNotoKurrent-Bold.ttf",
            "GoNotoKurrent-Regular.ttf",
            "Hiragino Sans GB.ttc",
            "STHeiti Medium.ttc",
            "PingFang.ttc",
            "msyhbd.ttc",
            "simhei.ttf",
        ],
        (FallbackFamily::CjkSans, false, _) => &[
            "SourceHanSansCN-Regular.ttf",
            "GoNotoKurrent-Regular.ttf",
            "Hiragino Sans GB.ttc",
            "STHeiti Light.ttc",
            "STHeiti Medium.ttc",
            "PingFang.ttc",
            "msyh.ttc",
            "simhei.ttf",
        ],
        (FallbackFamily::CjkSerif, true, _) => &[
            "SourceHanSerifCN-Bold.ttf",
            "SourceHanSerifCN-Regular.ttf",
            "SourceHanSansCN-Bold.ttf",
            "GoNotoKurrent-Regular.ttf",
            "Songti.ttc",
            "Hiragino Sans GB.ttc",
            "simsun.ttc",
        ],
        (FallbackFamily::CjkSerif, false, _) => &[
            "SourceHanSerifCN-Regular.ttf",
            "SourceHanSansCN-Regular.ttf",
            "GoNotoKurrent-Regular.ttf",
            "Songti.ttc",
            "Hiragino Sans GB.ttc",
            "simsun.ttc",
        ],
        (FallbackFamily::Symbol, _, _) => &[
            "GoNotoKurrent-Regular.ttf",
            "NotoSans-Regular.ttf",
            "Symbol.ttf",
            "Apple Symbols.ttf",
        ],
        (FallbackFamily::Dingbats, _, _) => &[
            "GoNotoKurrent-Regular.ttf",
            "NotoSans-Regular.ttf",
            "ZapfDingbats.ttf",
        ],
    }
}

fn fallback_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(custom) = std::env::var("PDF2ZH_FONTS_DIR") {
        if !custom.trim().is_empty() {
            dirs.push(PathBuf::from(custom));
        }
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"));
    if let Some(h) = home {
        let h = PathBuf::from(h);
        dirs.push(h.join(".cache").join("brayer").join("fonts"));
        dirs.push(h.join(".cache").join("babeldoc").join("fonts"));
    }
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/System/Library/Fonts"));
        dirs.push(PathBuf::from("/System/Library/Fonts/Supplemental"));
        dirs.push(PathBuf::from("/Library/Fonts"));
    }
    #[cfg(target_os = "windows")]
    {
        let windir = std::env::var_os("WINDIR")
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| std::ffi::OsString::from(r"C:\Windows"));
        dirs.push(PathBuf::from(windir).join("Fonts"));
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        dirs.push(PathBuf::from("/usr/share/fonts/truetype/noto"));
        dirs.push(PathBuf::from("/usr/share/fonts/truetype/dejavu"));
        dirs.push(PathBuf::from("/usr/share/fonts/truetype/liberation"));
        dirs.push(PathBuf::from("/usr/share/fonts/opentype/noto"));
        dirs.push(PathBuf::from("/usr/share/fonts/truetype"));
        dirs.push(PathBuf::from("/usr/share/fonts"));
    }
    dirs
}

/// Loads fallback font bytes by filename, caching both hits and misses process-wide.
fn load_fallback_font_bytes(filename: &str) -> Option<Arc<Vec<u8>>> {
    let cache = FALLBACK_FONT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(entry) = guard.get(filename) {
            return entry.clone();
        }
    }
    let mut found: Option<Arc<Vec<u8>>> = None;
    for dir in fallback_search_dirs() {
        let candidate = dir.join(filename);
        if candidate.is_file() {
            if let Ok(bytes) = std::fs::read(&candidate) {
                found = Some(Arc::new(bytes));
                break;
            }
        }
    }
    if let Ok(mut guard) = cache.lock() {
        guard.insert(filename.to_owned(), found.clone());
    }
    found
}

/// Standard 14 Adobe Symbol encoding subset (Greek alphabet + common math operators).
fn symbol_code_to_char(code: u32) -> Option<char> {
    let ch = match code {
        0x20 => ' ',
        0x21 => '!',
        0x22 => '\u{2200}', // forall
        0x24 => '\u{2203}', // exist
        0x25 => '%',
        0x26 => '&',
        0x28 => '(',
        0x29 => ')',
        0x2A => '\u{2217}', // asteriskmath
        0x2B => '+',
        0x2C => ',',
        0x2D => '\u{2212}', // minus
        0x2E => '.',
        0x2F => '/',
        0x30..=0x39 => char::from_u32(code)?,
        0x3A => ':',
        0x3B => ';',
        0x3C => '<',
        0x3D => '=',
        0x3E => '>',
        0x3F => '?',
        0x40 => '\u{2245}', // congruent
        0x41 => '\u{0391}', // Alpha
        0x42 => '\u{0392}', // Beta
        0x43 => '\u{03A7}', // Chi
        0x44 => '\u{0394}', // Delta
        0x45 => '\u{0395}', // Epsilon
        0x46 => '\u{03A6}', // Phi
        0x47 => '\u{0393}', // Gamma
        0x48 => '\u{0397}', // Eta
        0x49 => '\u{0399}', // Iota
        0x4B => '\u{039A}', // Kappa
        0x4C => '\u{039B}', // Lambda
        0x4D => '\u{039C}', // Mu
        0x4E => '\u{039D}', // Nu
        0x4F => '\u{039F}', // Omicron
        0x50 => '\u{03A0}', // Pi
        0x51 => '\u{0398}', // Theta
        0x52 => '\u{03A1}', // Rho
        0x53 => '\u{03A3}', // Sigma
        0x54 => '\u{03A4}', // Tau
        0x55 => '\u{03A5}', // Upsilon
        0x57 => '\u{03A9}', // Omega
        0x58 => '\u{039E}', // Xi
        0x59 => '\u{03A8}', // Psi
        0x5A => '\u{0396}', // Zeta
        0x61 => '\u{03B1}', // alpha
        0x62 => '\u{03B2}', // beta
        0x63 => '\u{03C7}', // chi
        0x64 => '\u{03B4}', // delta
        0x65 => '\u{03B5}', // epsilon
        0x66 => '\u{03C6}', // phi
        0x67 => '\u{03B3}', // gamma
        0x68 => '\u{03B7}', // eta
        0x69 => '\u{03B9}', // iota
        0x6B => '\u{03BA}', // kappa
        0x6C => '\u{03BB}', // lambda
        0x6D => '\u{03BC}', // mu
        0x6E => '\u{03BD}', // nu
        0x6F => '\u{03BF}', // omicron
        0x70 => '\u{03C0}', // pi
        0x71 => '\u{03B8}', // theta
        0x72 => '\u{03C1}', // rho
        0x73 => '\u{03C3}', // sigma
        0x74 => '\u{03C4}', // tau
        0x75 => '\u{03C5}', // upsilon
        0x77 => '\u{03C9}', // omega
        0x78 => '\u{03BE}', // xi
        0x79 => '\u{03C8}', // psi
        0x7A => '\u{03B6}', // zeta
        0xA3 => '\u{2264}', // <=
        0xA5 => '\u{221E}', // infinity
        0xAB => '\u{2194}', // <->
        0xAC => '\u{2190}', // <-
        0xAE => '\u{2192}', // ->
        0xB0 => '\u{00B0}', // degree
        0xB1 => '\u{00B1}', // +-
        0xB3 => '\u{2265}', // >=
        0xB4 => '\u{00D7}', // multiply
        0xB5 => '\u{221D}', // proportional
        0xB6 => '\u{2202}', // partialdiff
        0xB7 => '\u{2022}', // bullet
        0xB8 => '\u{00F7}', // divide
        0xB9 => '\u{2260}', // !=
        0xBA => '\u{2261}', // equivalence
        0xBB => '\u{2248}', // approxequal
        0xD1 => '\u{2207}', // gradient
        0xD5 => '\u{220F}', // product
        0xD6 => '\u{221A}', // radical
        0xD7 => '\u{22C5}', // dotmath
        0xE5 => '\u{2211}', // summation
        0xF2 => '\u{222B}', // integral
        _ => return None,
    };
    Some(ch)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::Stream;

    fn empty_doc() -> Document {
        Document::load_mem(
            b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n",
        )
        .unwrap()
    }

    fn build_sfnt(tables: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut out = vec![0, 1, 0, 0, 0, tables.len() as u8, 0, 0, 0, 0, 0, 0];
        let mut off = 12 + tables.len() * 16;
        for (tag, data) in tables {
            out.extend_from_slice(*tag);
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&(off as u32).to_be_bytes());
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            off += (data.len() + 3) & !3;
        }
        for (_, data) in tables {
            out.extend_from_slice(data);
            while out.len() % 4 != 0 {
                out.push(0);
            }
        }
        out
    }

    /// Builds a minimal valid TrueType font (WITHOUT `hhea` to test PDF subset resilience!)
    /// with GID 0 empty and GID 1 as a 500x700 rectangle at (0, 0)..(500, 700), upem=1000.
    fn build_minimal_ttf_no_hhea() -> Vec<u8> {
        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm = 1000
        head[50..52].copy_from_slice(&1u16.to_be_bytes()); // indexToLocFormat = long (32-bit)

        let mut maxp = vec![0u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&2u16.to_be_bytes()); // numGlyphs = 2

        // Simple glyph 1: 1 contour, 4 on-curve points: (0,0) -> (500,0) -> (500,700) -> (0,700).
        let mut g1 = Vec::new();
        g1.extend_from_slice(&1i16.to_be_bytes()); // numberOfContours = 1
        g1.extend_from_slice(&0i16.to_be_bytes()); // xMin
        g1.extend_from_slice(&0i16.to_be_bytes()); // yMin
        g1.extend_from_slice(&500i16.to_be_bytes()); // xMax
        g1.extend_from_slice(&700i16.to_be_bytes()); // yMax
        g1.extend_from_slice(&3u16.to_be_bytes()); // endPtsOfContours[0] = 3
        g1.extend_from_slice(&0u16.to_be_bytes()); // instructionLength = 0
        // Flags: 4 points, all on-curve (0x01), 16-bit signed delta coords
        g1.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]);
        // dx: 0, +500, 0, -500
        for dx in [0i16, 500, 0, -500] {
            g1.extend_from_slice(&dx.to_be_bytes());
        }
        // dy: 0, 0, +700, 0
        for dy in [0i16, 0, 700, 0] {
            g1.extend_from_slice(&dy.to_be_bytes());
        }
        while g1.len() % 4 != 0 {
            g1.push(0);
        }

        let loca: Vec<u8> = [0u32, 0, g1.len() as u32]
            .iter()
            .flat_map(|o| o.to_be_bytes())
            .collect();

        build_sfnt(&[
            (b"glyf", g1),
            (b"head", head),
            (b"loca", loca),
            (b"maxp", maxp),
        ])
    }

    #[test]
    fn truetype_synthetic_without_hhea_outlines_correctly() {
        let ttf = build_minimal_ttf_no_hhea();
        let face = SfntRenderFace::parse(ttf, Some(CidMap::Identity), false, Vec::new())
            .expect("subset TTF without hhea must parse");
        assert!(matches!(face.outline(0, None), ResolvedGlyph::Empty));
        let ResolvedGlyph::Path(path) = face.outline(1, None) else {
            panic!("expected non-empty outline path for GID 1");
        };
        let b = path.bounds();
        assert!((b.left() - 0.0).abs() < 1e-4);
        assert!((b.right() - 0.5).abs() < 1e-4);
        assert!((b.top() - 0.0).abs() < 1e-4);
        assert!((b.bottom() - 0.7).abs() < 1e-4);
    }

    #[test]
    fn truetype_real_cached_font_if_present() {
        let Some(bytes) = load_fallback_font_bytes("NotoSans-Regular.ttf")
            .or_else(|| load_fallback_font_bytes("SourceHanSansCN-Regular.ttf"))
        else {
            return;
        };
        let face = parse_ttf_face(&bytes).expect("parse cached TTF");
        let gid = face.glyph_index('A').expect("glyph index for A");
        let ResolvedGlyph::Path(path) = outline_ttf_gid(&face, u32::from(gid.0)) else {
            panic!("expected outline for 'A'");
        };
        let b = path.bounds();
        assert!(b.width() > 0.3 && b.height() > 0.5, "unexpected 'A' bounds: {b:?}");
    }

    fn cff_pack_index(items: &[&[u8]]) -> Vec<u8> {
        let mut out = (items.len() as u16).to_be_bytes().to_vec();
        if items.is_empty() {
            return out;
        }
        out.push(2);
        let mut off = 1u16;
        out.extend_from_slice(&off.to_be_bytes());
        for it in items {
            off += it.len() as u16;
            out.extend_from_slice(&off.to_be_bytes());
        }
        for it in items {
            out.extend_from_slice(it);
        }
        out
    }

    #[test]
    fn cff_type2_line_curve_hintmask_and_subr_path() {
        // Subr 0: 300 vlineto return
        let sub0: &[u8] = &[247, 192, 7, 11];
        // CharString 1: width=500, hstem(0,100), hintmask(0x80), rmoveto(0,-100),
        // callsubr(-107 -> sub0 -> vlineto 300 to y=200), rrcurveto(0,200, 100,100, 100,-50), endchar
        let cs1: &[u8] = &[
            248, 136, 139, 239, 1, 19, 0x80, 139, 39, 21, 32, 10, 139, 247, 92, 239, 239, 239, 89,
            8, 14,
        ];
        let hdr = vec![1u8, 0, 4, 1];
        let name_i = cff_pack_index(&[b"T"]);
        let str_i = cff_pack_index(&[]);
        let gs_i = cff_pack_index(&[]);
        let cs_i = cff_pack_index(&[&[14], cs1]);
        let ls_i = cff_pack_index(&[sub0]);
        let priv_d = vec![141u8, 19]; // local subrs offset = 2
        let cs_off = hdr.len() + name_i.len() + 24 + str_i.len() + gs_i.len();
        let mut top = vec![29];
        top.extend_from_slice(&(cs_off as i32).to_be_bytes());
        top.extend_from_slice(&[17, 29]);
        top.extend_from_slice(&(priv_d.len() as i32).to_be_bytes());
        top.push(29);
        top.extend_from_slice(&((cs_off + cs_i.len()) as i32).to_be_bytes());
        top.push(18);
        let cff_bytes = [hdr, name_i, cff_pack_index(&[&top]), str_i, gs_i, cs_i, priv_d, ls_i].concat();

        let face = CffRenderFace::parse(cff_bytes, Some(CidMap::Identity), Vec::new())
            .expect("parse CFF");
        assert!(matches!(face.outline(0), ResolvedGlyph::Empty));
        let ResolvedGlyph::Path(path) = face.outline(1) else {
            panic!("expected outline for CFF GID 1");
        };
        let b = path.bounds();
        assert!((b.left() - 0.0).abs() < 1e-4);
        assert!((b.right() - 0.2).abs() < 1e-4);
        assert!((b.top() - (-0.1)).abs() < 1e-4);
        assert!(b.bottom() > 0.35 && b.bottom() <= 0.501, "y bounds: {b:?}");
    }

    fn t1_encrypt(plain: &[u8], mut r: u16) -> Vec<u8> {
        plain
            .iter()
            .map(|&p| {
                let c = p ^ (r >> 8) as u8;
                r = u16::from(c)
                    .wrapping_add(r)
                    .wrapping_mul(52845)
                    .wrapping_add(22719);
                c
            })
            .collect()
    }

    #[test]
    fn type1_pfb_eexec_and_flex_path() {
        let s0: &[u8] = &[142, 139, 12, 16, 12, 17, 12, 17, 12, 33, 11];
        let s1: &[u8] = &[139, 140, 12, 16, 11];
        let s2: &[u8] = &[139, 141, 12, 16, 11];
        let mut cs_a = vec![139, 248, 136, 13, 139, 139, 21, 140, 10];
        for (dx, dy) in [
            (0i32, 50i32),
            (10, 50),
            (10, 100),
            (10, -50),
            (10, -50),
            (10, -50),
            (10, -50),
        ] {
            cs_a.extend_from_slice(&[(dx + 139) as u8, (dy + 139) as u8, 21, 141, 10]);
        }
        cs_a.extend_from_slice(&[189, 199, 139, 139, 10, 248, 36, 7, 9, 14]);

        let mut body = b"dup /Private 8 dict dup begin /lenIV 0 def /Subrs 3 array\n".to_vec();
        for (i, sub) in [s0, s1, s2].iter().enumerate() {
            let e = t1_encrypt(sub, 4330);
            body.extend_from_slice(format!("dup {i} {} RD ", e.len()).as_bytes());
            body.extend_from_slice(&e);
            body.extend_from_slice(b" NP\n");
        }
        let enc_a = t1_encrypt(&cs_a, 4330);
        body.extend_from_slice(format!("ND /CharStrings 1 dict dup begin\n/A {} RD ", enc_a.len()).as_bytes());
        body.extend_from_slice(&enc_a);
        body.extend_from_slice(b" ND\nend end\n");

        let eexec_bin = t1_encrypt(&[&[0x11, 0x22, 0x33, 0x44][..], &body].concat(), 55665);
        let ascii_hdr = b"%!PS-AdobeFont-1.0\n/FontMatrix [0.001 0 0 0.001 0 0] def\n/Encoding 256 array dup 65 /A put def\ncurrentfile eexec\n";
        // Wrap as PFB (ASCII segment 1 + binary segment 2 + EOF segment 3)
        let mut pfb = Vec::new();
        pfb.extend_from_slice(&[0x80, 0x01]);
        pfb.extend_from_slice(&(ascii_hdr.len() as u32).to_le_bytes());
        pfb.extend_from_slice(ascii_hdr);
        pfb.extend_from_slice(&[0x80, 0x02]);
        pfb.extend_from_slice(&(eexec_bin.len() as u32).to_le_bytes());
        pfb.extend_from_slice(&eexec_bin);
        pfb.extend_from_slice(&[0x80, 0x03]);

        let unwrapped = unwrap_pfb(&pfb).expect("unwrap PFB");
        let face = Type1RenderFace::parse(&unwrapped, program::type1_names(&unwrapped))
            .expect("parse Type 1");
        let ResolvedGlyph::Path(path) = face.outline(65) else {
            panic!("expected outline for Type 1 /A");
        };
        let b = path.bounds();
        assert!(b.width() > 0.05 && b.bottom() > 0.35, "Type 1 bounds: {b:?}");
    }

    #[test]
    fn type3_charproc_lookup_and_resources() {
        let doc = empty_doc();
        let mut procs = Dictionary::new();
        procs.set(
            b"a".to_vec(),
            Object::Stream(Stream::new(Dictionary::new(), b"0 0 500 500 re f".to_vec())),
        );
        let mut enc = Dictionary::new();
        enc.set(
            b"Differences".to_vec(),
            Object::Array(vec![Object::Integer(97), Object::Name(b"a".to_vec())]),
        );
        let mut res = Dictionary::new();
        res.set(b"ColorSpace".to_vec(), Object::Dictionary(Dictionary::new()));
        let mut font = Dictionary::new();
        font.set(b"Subtype".to_vec(), Object::Name(b"Type3".to_vec()));
        font.set(
            b"FontMatrix".to_vec(),
            Object::Array(vec![
                Object::Real(0.002),
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(0.002),
                Object::Real(0.0),
                Object::Real(0.0),
            ]),
        );
        font.set(b"Encoding".to_vec(), Object::Dictionary(enc));
        font.set(b"CharProcs".to_vec(), Object::Dictionary(procs));
        font.set(b"Resources".to_vec(), Object::Dictionary(res));

        let mut cache = RenderFontCache::new();
        let fk = &font as *const Dictionary as usize;
        match cache.glyph_outline(&doc, &font, fk, 97, Some('a')) {
            ResolvedGlyph::Type3 {
                charproc,
                font_matrix,
                resources,
            } => {
                assert!(matches!(charproc, Object::Stream(_)));
                assert!((font_matrix[0] - 0.002).abs() < 1e-6);
                assert!(resources.is_some());
            }
            other => panic!("expected Type3, got {other:?}"),
        }
        assert!(matches!(
            cache.glyph_outline(&doc, &font, fk, 98, Some('b')),
            ResolvedGlyph::Empty
        ));
    }

    #[test]
    fn unembedded_helvetica_and_cjk_fallback() {
        let doc = empty_doc();
        let mut helv = Dictionary::new();
        helv.set(b"Subtype".to_vec(), Object::Name(b"Type1".to_vec()));
        helv.set(b"BaseFont".to_vec(), Object::Name(b"Helvetica-Bold".to_vec()));
        helv.set(b"Encoding".to_vec(), Object::Name(b"WinAnsiEncoding".to_vec()));

        let mut cache = RenderFontCache::new();
        let fk = &helv as *const Dictionary as usize;
        let glyph = cache.glyph_outline(&doc, &helv, fk, b'H' as u32, Some('H'));
        if load_fallback_font_bytes("NotoSans-Bold.ttf").is_some()
            || load_fallback_font_bytes("Helvetica.ttc").is_some()
        {
            let ResolvedGlyph::Path(path) = glyph else {
                panic!("expected fallback path for Helvetica-Bold 'H'");
            };
            let b = path.bounds();
            assert!(b.width() > 0.3 && b.height() > 0.5, "Helvetica 'H' bounds: {b:?}");
            // Second call must hit cache cleanly.
            assert!(matches!(
                cache.glyph_outline(&doc, &helv, fk, b'H' as u32, Some('H')),
                ResolvedGlyph::Path(_)
            ));
        }
        // Space must always resolve to Empty.
        assert!(matches!(
            cache.glyph_outline(&doc, &helv, fk, b' ' as u32, Some(' ')),
            ResolvedGlyph::Empty
        ));
    }

    #[test]
    fn adversarial_malformed_charstrings_and_non_finite_matrix_do_not_panic() {
        // Infinite self-recursive Type 2 subr must terminate cleanly via MAX_DEPTH.
        let sub0: &[u8] = &[32, 10, 11]; // callsubr(0) return
        let cs1: &[u8] = &[32, 10, 14];
        let hdr = vec![1u8, 0, 4, 1];
        let name_i = cff_pack_index(&[b"T"]);
        let str_i = cff_pack_index(&[]);
        let gs_i = cff_pack_index(&[]);
        let cs_i = cff_pack_index(&[&[14], cs1]);
        let ls_i = cff_pack_index(&[sub0]);
        let priv_d = vec![141u8, 19];
        let cs_off = hdr.len() + name_i.len() + 24 + str_i.len() + gs_i.len();
        let mut top = vec![29];
        top.extend_from_slice(&(cs_off as i32).to_be_bytes());
        top.extend_from_slice(&[17, 29]);
        top.extend_from_slice(&(priv_d.len() as i32).to_be_bytes());
        top.push(29);
        top.extend_from_slice(&((cs_off + cs_i.len()) as i32).to_be_bytes());
        top.push(18);
        let cff_bytes = [hdr, name_i, cff_pack_index(&[&top]), str_i, gs_i, cs_i, priv_d, ls_i].concat();
        let face = CffRenderFace::parse(cff_bytes, Some(CidMap::Identity), Vec::new()).unwrap();
        assert!(matches!(face.outline(1), ResolvedGlyph::Empty));

        // Non-finite PathPen coordinates must yield Empty rather than NaN/inf paths.
        let mut pen = PathPen::new([f64::NAN, 0.0, 0.0, 0.001, 0.0, 0.0]);
        pen.move_rel(0.0, 0.0);
        pen.line_rel(100.0, 0.0);
        pen.line_rel(0.0, 100.0);
        assert!(matches!(pen.finish(), ResolvedGlyph::Empty));
    }

    #[test]
    fn type0_cid_to_gid_map_stream_resolves_truetype_glyph() {
        let doc = empty_doc();
        let ttf = build_minimal_ttf_no_hhea();
        // CIDToGIDMap stream: 6 entries (CID 0..=5), mapping CID 5 -> GID 1.
        let mut cid_map_bytes = vec![0u8; 12];
        cid_map_bytes[10] = 0;
        cid_map_bytes[11] = 1;

        let mut descriptor = Dictionary::new();
        descriptor.set(
            b"FontFile2".to_vec(),
            Object::Stream(Stream::new(Dictionary::new(), ttf)),
        );
        let mut descendant = Dictionary::new();
        descendant.set(b"Subtype".to_vec(), Object::Name(b"CIDFontType2".to_vec()));
        descendant.set(b"FontDescriptor".to_vec(), Object::Dictionary(descriptor));
        descendant.set(
            b"CIDToGIDMap".to_vec(),
            Object::Stream(Stream::new(Dictionary::new(), cid_map_bytes)),
        );
        let mut font = Dictionary::new();
        font.set(b"Subtype".to_vec(), Object::Name(b"Type0".to_vec()));
        font.set(b"BaseFont".to_vec(), Object::Name(b"ABCDEF+TestSubset".to_vec()));
        font.set(
            b"DescendantFonts".to_vec(),
            Object::Array(vec![Object::Dictionary(descendant)]),
        );

        let mut cache = RenderFontCache::new();
        let fk = &font as *const Dictionary as usize;
        assert!(matches!(
            cache.glyph_outline(&doc, &font, fk, 1, None),
            ResolvedGlyph::Empty
        ));
        let ResolvedGlyph::Path(path) = cache.glyph_outline(&doc, &font, fk, 5, None) else {
            panic!("expected CID 5 -> GID 1 outline via CIDToGIDMap stream");
        };
        let b = path.bounds();
        assert!((b.right() - 0.5).abs() < 1e-4 && (b.bottom() - 0.7).abs() < 1e-4);
    }

    #[test]
    fn type1_seac_composite_and_nospace_encoding() {
        // /A: 100x200 box at (0,0)..(100,200); /acute: 40x60 box at (0,0)..(40,60);
        // /Aacute: seac(asb=0, adx=30, ady=250, bchar=65 'A', achar=194 'acute')
        let cs_a: &[u8] = &[
            139, 248, 136, 13, // hsbw(0, 500)
            139, 139, 21, // rmoveto(0, 0)
            239, 6, // hlineto(100)
            247, 92, 7, // vlineto(200)
            39, 6, // hlineto(-100)
            9, 14, // closepath endchar
        ];
        let cs_acute: &[u8] = &[
            139, 139, 13, // hsbw(0, 0)
            139, 139, 21, // rmoveto(0, 0)
            179, 6, // hlineto(40)
            199, 7, // vlineto(60)
            99, 6, // hlineto(-40)
            9, 14, // closepath endchar
        ];
        // Adobe Standard Encoding: 65 = "A", 194 = "acute"
        let cs_aacute: &[u8] = &[
            139, 248, 136, 13, // hsbw(0, 500)
            139, // asb = 0
            169, // adx = 30
            247, 142, // ady = 250 (108 + 142)
            204, // bchar = 65 (65 + 139)
            247, 86, // achar = 194 (108 + 86)
            12, 6, // seac
        ];

        let mut body = b"dup /Private 4 dict dup begin /lenIV 0 def /CharStrings 3 dict dup begin\n".to_vec();
        for (name, cs) in [("A", cs_a), ("acute", cs_acute), ("Aacute", cs_aacute)] {
            let enc = t1_encrypt(cs, 4330);
            body.extend_from_slice(format!("/{name} {} RD ", enc.len()).as_bytes());
            body.extend_from_slice(&enc);
            body.extend_from_slice(b" ND\n");
        }
        body.extend_from_slice(b"end end\n");
        let eexec_bin = t1_encrypt(&[&[0xaa, 0xbb, 0xcc, 0xdd][..], &body].concat(), 55665);
        // Deliberately omit space before `/Aacute` to exercise PsScan tokenizer!
        let mut pfa = b"%!PS-AdobeFont-1.0\n/FontMatrix [0.001 0 0 0.001 0 0] def\n/Encoding 256 array dup 193/Aacute put def\ncurrentfile eexec\n".to_vec();
        pfa.extend_from_slice(&eexec_bin);

        let names = type1_builtin_names(&pfa);
        assert_eq!(names[193].as_deref(), Some("Aacute"));
        let face = Type1RenderFace::parse(&pfa, names).expect("parse Type 1 seac font");
        let ResolvedGlyph::Path(path) = face.outline(193) else {
            panic!("expected outline for seac /Aacute");
        };
        let b = path.bounds();
        // Base A reaches y=0.200; acute shifted by ady=250 reaches y=0.310!
        assert!((b.top() - 0.0).abs() < 1e-4 && (b.bottom() - 0.31).abs() < 1e-4, "seac bounds: {b:?}");
    }

    #[test]
    fn unembedded_cjk_and_symbol_fallback() {
        let doc = empty_doc();
        let mut cjk = Dictionary::new();
        cjk.set(b"Subtype".to_vec(), Object::Name(b"Type0".to_vec()));
        cjk.set(b"BaseFont".to_vec(), Object::Name(b"STSong-Light".to_vec()));
        let mut sym = Dictionary::new();
        sym.set(b"Subtype".to_vec(), Object::Name(b"Type1".to_vec()));
        sym.set(b"BaseFont".to_vec(), Object::Name(b"Symbol".to_vec()));

        let mut cache = RenderFontCache::new();
        if load_fallback_font_bytes("SourceHanSerifCN-Regular.ttf").is_some()
            || load_fallback_font_bytes("SourceHanSansCN-Regular.ttf").is_some()
        {
            let fk = &cjk as *const Dictionary as usize;
            let ResolvedGlyph::Path(path) = cache.glyph_outline(&doc, &cjk, fk, 0x4E2D, Some('中')) else {
                panic!("expected fallback path for unembedded STSong-Light '中'");
            };
            assert!(path.bounds().width() > 0.5 && path.bounds().height() > 0.5);
        }
        if load_fallback_font_bytes("GoNotoKurrent-Regular.ttf").is_some()
            || load_fallback_font_bytes("NotoSans-Regular.ttf").is_some()
        {
            let fk = &sym as *const Dictionary as usize;
            let ResolvedGlyph::Path(path) = cache.glyph_outline(&doc, &sym, fk, 0x61, None) else {
                panic!("expected fallback path for Symbol 0x61 ('α')");
            };
            assert!(path.bounds().width() > 0.2 && path.bounds().height() > 0.2);
        }
    }

    #[test]
    fn math_page_fixture_extracts_embedded_glyph_paths() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/math-page.pdf");
        let doc = Document::load(path).expect("load math-page.pdf");
        let (_, page_id) = doc.get_pages().into_iter().next().expect("first page");
        let Object::Dictionary(page_dict) = doc.get_object(page_id).expect("page obj") else {
            panic!("page must be dict");
        };
        let Object::Dictionary(resources) = entry(&doc, page_dict, b"Resources").expect("Resources") else {
            panic!("Resources must be dict");
        };
        let Object::Dictionary(fonts) = entry(&doc, resources, b"Font").expect("Font dict") else {
            panic!("Font must be dict");
        };
        let mut cache = RenderFontCache::new();
        let mut outlined_fonts = 0usize;
        let mut total_paths = 0usize;
        for (_, font_obj) in fonts.iter() {
            let Some(Object::Dictionary(fdict)) = deref(&doc, font_obj) else {
                continue;
            };
            let fk = fdict as *const Dictionary as usize;
            let mut found_for_font = false;
            for code in 1u32..128 {
                if let ResolvedGlyph::Path(p) = cache.glyph_outline(&doc, fdict, fk, code, None) {
                    assert!(p.bounds().left().is_finite() && p.bounds().bottom().is_finite());
                    total_paths += 1;
                    found_for_font = true;
                }
            }
            if found_for_font {
                outlined_fonts += 1;
            }
        }
        assert!(
            outlined_fonts > 0 && total_paths > 20,
            "expected real math-page.pdf fonts to yield glyph paths, got {outlined_fonts} fonts / {total_paths} paths"
        );
    }

    #[test]
    fn fallback_ttc_bold_selection_and_width_fitting() {
        // Verify Helvetica.ttc bold selection on macOS when present.
        if let Some(bytes) = load_fallback_font_bytes("Helvetica.ttc") {
            let reg_idx = select_ttc_face_index(&bytes, false, false);
            let bold_idx = select_ttc_face_index(&bytes, true, false);
            if ttf_parser::fonts_in_collection(&bytes).unwrap_or(1) > 1 {
                let bold_face = parse_ttf_face_at(&bytes, bold_idx).expect("bold face");
                assert!(bold_face.is_bold(), "selected face {bold_idx} should be bold");
                assert_ne!(reg_idx, bold_idx, "bold index should differ from regular index");
            }
        }

        // Verify fallback horizontal scaling fits within [0.5, 2.0] and ignores extreme ratios.
        let doc = empty_doc();
        let mut helv = Dictionary::new();
        helv.set(b"Subtype".to_vec(), Object::Name(b"Type1".to_vec()));
        helv.set(b"BaseFont".to_vec(), Object::Name(b"Helvetica".to_vec()));
        helv.set(b"Encoding".to_vec(), Object::Name(b"WinAnsiEncoding".to_vec()));
        let mut cache = RenderFontCache::new();
        let fk = &helv as *const Dictionary as usize;
        if let (ResolvedGlyph::Path(_), _) =
            cache.glyph_outline_fitted(&doc, &helv, fk, b'H' as u32, Some('H'), None)
        {
            // 'H' in Helvetica has native advance ~722; requesting 900 yields ~1.25 (in 0.5..=2.0).
            let (_, scale_wide) = cache.glyph_outline_fitted(
                &doc,
                &helv,
                fk,
                b'H' as u32,
                Some('H'),
                Some(900.0),
            );
            assert!(scale_wide > 1.1 && scale_wide < 1.5, "scale_wide={scale_wide}");

            // Extreme ratio (> 2.0 or < 0.5) must fall back to 1.0.
            let (_, scale_extreme) = cache.glyph_outline_fitted(
                &doc,
                &helv,
                fk,
                b'H' as u32,
                Some('H'),
                Some(5000.0),
            );
            assert_eq!(scale_extreme, 1.0);
        }
    }
}
