//! [INPUT]: depends on crate::{cff, content, encoding, font, geom, interp, pdf, program, rule, tables}
//! [OUTPUT]: provides Face with embedded glyph GID lookup and FT_Outline_Get_CBox vertical extents for TrueType, CFF, Type 1, and Type 3 fonts
//! [POS]: embedded font outline vertical-extent and GID resolver called by interp::Tracer when ink bounding boxes are requested
//! [PROTOCOL]: Update this header on change, then check ../README.md

use crate::cff::Cff;
use crate::content::{self, Arg};
use crate::encoding::{self, REPLACEMENT, Spec};
use crate::font::{deref, entry, number};
use crate::geom;
use crate::interp::{self, Matrix};
use crate::pdf::{Dictionary, Document, Object, Stream};
use crate::program::{self, Program, be16, be32};
use crate::rule::Path;
use crate::tables::{ADOBE_STANDARD, MAC_ROMAN};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;
use std::rc::Rc;

const MAX_DEPTH: usize = 16;
const MAX_STEPS: usize = 100_000;
const MAX_TT_STEPS: usize = 2048;
const MAX_CFF_SUBRS: usize = 65_536;
const DEFAULT_FM: [f64; 6] = [0.001, 0.0, 0.0, 0.001, 0.0, 0.0];

// --- Public API & Shared Outline Helpers ---

/// Embedded glyph outline face for GID lookup and vertical control-point extent (`y0`, `y1`) in ems.
pub struct Face { kind: FaceKind, y_cache: RefCell<HashMap<u32, Option<(f32, f32)>>> }
enum FaceKind { Sfnt(SfntFace), Cff(CffFace), Type1(Type1Face), Type3(Type3Face) }
enum CidMap { Identity, Stream(Vec<u8>) }

impl CidMap {
    fn map(&self, cid: u32) -> u32 {
        match self { CidMap::Identity => cid, CidMap::Stream(b) => be16(b, (cid as usize).saturating_mul(2)).map(u32::from).unwrap_or(0) }
    }
}

impl Face {
    /// Loads embedded glyph outline & GID mapping for `dict` (`subtype` is e.g. "Type0", "TrueType",
    /// "Type1", "Type3"). Returns `None` when the font has no embedded outline program.
    pub fn load(doc: &Document, dict: &Dictionary, subtype: &str) -> Option<Self> {
        if subtype == "Type3" { return Some(Face { kind: FaceKind::Type3(Type3Face::load(doc, dict)?), y_cache: RefCell::new(HashMap::new()) }); }
        let (owner, cid_map) = if subtype == "Type0" {
            let Object::Array(list) = entry(doc, dict, b"DescendantFonts")? else { return None };
            let Object::Dictionary(desc) = list.first().and_then(|o| deref(doc, o))? else { return None };
            let map = match entry(doc, desc, b"CIDToGIDMap") { Some(Object::Stream(s)) => s.decompressed_content().ok().map(CidMap::Stream).unwrap_or(CidMap::Identity), _ => CidMap::Identity };
            (desc, Some(map))
        } else { (dict, None) };
        let Object::Dictionary(descriptor) = entry(doc, owner, b"FontDescriptor")? else { return None };
        let prog = program::load(doc, descriptor)?;
        let flags = entry(doc, descriptor, b"Flags").map(number).unwrap_or(0.0) as i64;
        let symbolic = flags & 4 != 0 && flags & 32 == 0;
        let spec = if cid_map.is_none() { parse_encoding_spec(doc, dict) } else { Spec::Absent };
        let kind = match prog {
            Program::Sfnt(b) => {
                let names = if cid_map.is_none() { encoding::simple_names(&spec, true, symbolic, vec![None; 256]) } else { Vec::new() };
                FaceKind::Sfnt(SfntFace::parse(b, cid_map, symbolic, names)?)
            }
            Program::Cff(b) => {
                let names = if cid_map.is_none() { encoding::simple_names(&spec, true, symbolic, Cff::parse(&b).map(|c| c.encoding_names()).unwrap_or_else(|| vec![None; 256])) } else { Vec::new() };
                FaceKind::Cff(CffFace::parse(b, cid_map, names)?)
            }
            Program::Type1(raw) => { let b = unwrap_pfb(&raw).unwrap_or(raw); FaceKind::Type1(Type1Face::parse(&b, encoding::simple_names(&spec, true, symbolic, program::type1_names(&b)))?) }
        };
        Some(Face { kind, y_cache: RefCell::new(HashMap::new()) })
    }
    /// Resolves PDF character code to glyph index (`0` = `.notdef`).
    pub fn gid(&self, code: u32) -> u32 {
        match &self.kind { FaceKind::Sfnt(f) => f.gid(code), FaceKind::Cff(f) => f.gid(code), FaceKind::Type1(f) => f.gid(code), FaceKind::Type3(f) => f.gid(code) }
    }
    /// Returns the glyph's outline control-point vertical extent `(y0, y1)` in ems (matching MuPDF's
    /// `FT_Outline_Get_CBox`). Returns `Some((0.0, 0.0))` for empty outlines, or `None` if unresolved.
    pub fn y_extent(&self, code: u32, _expected_width_thousandths: Option<f32>) -> Option<(f32, f32)> {
        if let Some(&cached) = self.y_cache.borrow().get(&code) { return cached; }
        let val = match &self.kind { FaceKind::Sfnt(f) => f.y_extent(code), FaceKind::Cff(f) => f.y_extent(code), FaceKind::Type1(f) => f.y_extent(code), FaceKind::Type3(f) => f.y_extent(code) };
        self.y_cache.borrow_mut().insert(code, val);
        val
    }
}

fn parse_encoding_spec(doc: &Document, dict: &Dictionary) -> Spec {
    match entry(doc, dict, b"Encoding") {
        Some(Object::Name(n)) => Spec::Name(String::from_utf8_lossy(n).into_owned()),
        Some(Object::Dictionary(enc)) => {
            let base = match entry(doc, enc, b"BaseEncoding") { Some(Object::Name(n)) => Some(String::from_utf8_lossy(n).into_owned()), _ => None };
            let (mut differences, mut code) = (Vec::new(), 0usize);
            if let Some(Object::Array(items)) = entry(doc, enc, b"Differences") {
                for item in items { match deref(doc, item) {
                    Some(Object::Integer(at)) => code = (*at).max(0) as usize,
                    Some(Object::Name(n)) => { differences.push((code, String::from_utf8_lossy(n).into_owned())); code += 1; }
                    _ => {}
                } }
            }
            Spec::Dict { base, differences }
        }
        _ => Spec::Absent,
    }
}

/// Control-point vertical bounding-box accumulator (`FT_Outline_Get_CBox`) in ems via `FontMatrix`.
struct CBox { m: [f64; 6], ox: f64, oy: f64, x: f64, y: f64, pending: Option<(f64, f64)>, has_ink: bool, ymin: f64, ymax: f64 }
impl CBox {
    fn new(m: [f64; 6]) -> Self { Self { m, ox: 0.0, oy: 0.0, x: 0.0, y: 0.0, pending: None, has_ink: false, ymin: f64::INFINITY, ymax: f64::NEG_INFINITY } }
    fn include(&mut self, px: f64, py: f64) {
        let ty = self.m[1] * (px + self.ox) + self.m[3] * (py + self.oy) + self.m[5];
        if ty.is_finite() { self.ymin = self.ymin.min(ty); self.ymax = self.ymax.max(ty); self.has_ink = true; }
    }
    fn flush(&mut self) { if let Some((mx, my)) = self.pending.take() { self.include(mx, my); } }
    fn move_rel(&mut self, dx: f64, dy: f64) { self.x += dx; self.y += dy; self.pending = Some((self.x, self.y)); }
    fn line_rel(&mut self, dx: f64, dy: f64) { self.flush(); self.x += dx; self.y += dy; self.include(self.x, self.y); }
    fn curve_rel(&mut self, dx1: f64, dy1: f64, dx2: f64, dy2: f64, dx3: f64, dy3: f64) {
        self.flush();
        let (x1, y1) = (self.x + dx1, self.y + dy1); let (x2, y2) = (x1 + dx2, y1 + dy2); let (x3, y3) = (x2 + dx3, y2 + dy3);
        self.include(x1, y1); self.include(x2, y2); self.include(x3, y3); self.x = x3; self.y = y3;
    }
    fn finish(&self) -> (f32, f32) { if self.has_ink { (self.ymin as f32, self.ymax as f32) } else { (0.0, 0.0) } }
    /// Applies shared Type 1 / Type 2 line and curve path operators and clears `s`.
    fn apply_path(&mut self, op: u8, s: &mut Vec<f64>) -> bool {
        match op {
            5 => for p in s.chunks_exact(2) { self.line_rel(p[0], p[1]); },
            6 | 7 => { let mut h = op == 6; for &d in s.iter() { if h { self.line_rel(d, 0.0) } else { self.line_rel(0.0, d) }; h = !h; } }
            8 => for c in s.chunks_exact(6) { self.curve_rel(c[0], c[1], c[2], c[3], c[4], c[5]); },
            24 => { let mut i = 0; while i + 8 <= s.len() { self.curve_rel(s[i], s[i+1], s[i+2], s[i+3], s[i+4], s[i+5]); i += 6; } if i + 2 <= s.len() { self.line_rel(s[i], s[i+1]); } }
            25 => { let mut i = 0; while i + 8 <= s.len() { self.line_rel(s[i], s[i+1]); i += 2; } if i + 6 <= s.len() { self.curve_rel(s[i], s[i+1], s[i+2], s[i+3], s[i+4], s[i+5]); } }
            26 | 27 => {
                let (mut i, mut ex) = if s.len() % 4 == 1 { (1, s[0]) } else { (0, 0.0) };
                while i + 4 <= s.len() {
                    if op == 26 { self.curve_rel(ex, s[i], s[i+1], s[i+2], 0.0, s[i+3]); } else { self.curve_rel(s[i], ex, s[i+1], s[i+2], s[i+3], 0.0); }
                    ex = 0.0; i += 4;
                }
            }
            30 | 31 => {
                let (mut vert, mut i) = (op == 30, 0);
                while i + 4 <= s.len() {
                    let (rem, ex) = (s.len() - i, if s.len() - i == 5 { s[i + 4] } else { 0.0 });
                    if vert { self.curve_rel(0.0, s[i], s[i+1], s[i+2], s[i+3], ex); } else { self.curve_rel(s[i], 0.0, s[i+1], s[i+2], ex, s[i+3]); }
                    i += if rem == 5 { 5 } else { 4 }; vert = !vert;
                }
            }
            _ => return false,
        }
        s.clear(); true
    }
}

/// Decodes a Type 1 (`is_t2 == false`) or Type 2 (`is_t2 == true`) charstring number token.
fn read_cs_num(cs: &[u8], at: &mut usize, b0: u8, is_t2: bool) -> Option<f64> {
    match b0 {
        28 if is_t2 => { let v = f64::from(i16::from_be_bytes([*cs.get(*at)?, *cs.get(*at + 1)?])); *at += 2; Some(v) }
        32..=246 => Some(f64::from(i32::from(b0) - 139)),
        247..=250 => { let b1 = *cs.get(*at)?; *at += 1; Some(f64::from((i32::from(b0) - 247) * 256 + i32::from(b1) + 108)) }
        251..=254 => { let b1 = *cs.get(*at)?; *at += 1; Some(f64::from(-(i32::from(b0) - 251) * 256 - i32::from(b1) - 108)) }
        255 => { let s = cs.get(*at..*at + 4)?; *at += 4; let v = f64::from(i32::from_be_bytes([s[0], s[1], s[2], s[3]])); Some(if is_t2 { v / 65536.0 } else { v }) }
        _ => None,
    }
}

// --- TrueType (sfnt: head / maxp / loca / glyf / cmap / post) ---
struct SfntFace {
    bytes: Vec<u8>, upem: f32, long_loca: bool, num_glyphs: u32, loca: Range<usize>, glyf: Range<usize>,
    unicode_cmap: Option<Range<usize>>, symbol_cmap: Option<Range<usize>>, mac_cmap: Option<Range<usize>>,
    post_names: HashMap<String, u32>, cid_map: Option<CidMap>, symbolic: bool, encoding_names: Vec<Option<String>>,
    gid_y_cache: RefCell<HashMap<u32, Option<(f32, f32)>>>,
}
fn find_sfnt_table(bytes: &[u8], tag: &[u8; 4]) -> Option<Range<usize>> {
    let dir = if bytes.starts_with(b"ttcf") { be32(bytes, 12)? as usize } else { 0 };
    for i in 0..usize::from(be16(bytes, dir.checked_add(4)?)?) {
        let rec = dir.checked_add(12)?.checked_add(i.checked_mul(16)?)?;
        if bytes.get(rec..rec + 4)? == tag { let s = be32(bytes, rec + 8)? as usize; let e = s.checked_add(be32(bytes, rec + 12)? as usize)?; return (e <= bytes.len()).then_some(s..e); }
    }
    None
}
impl SfntFace {
    fn parse(bytes: Vec<u8>, cid_map: Option<CidMap>, symbolic: bool, encoding_names: Vec<Option<String>>) -> Option<Self> {
        let (head, maxp, loca, glyf) = (find_sfnt_table(&bytes, b"head")?, find_sfnt_table(&bytes, b"maxp")?, find_sfnt_table(&bytes, b"loca")?, find_sfnt_table(&bytes, b"glyf")?);
        let upem = be16(&bytes, head.start + 18)?;
        if upem == 0 { return None; }
        let (unicode_cmap, symbol_cmap, mac_cmap) = parse_cmap_tables(&bytes);
        Some(Self { long_loca: be16(&bytes, head.start + 50)? != 0, num_glyphs: u32::from(be16(&bytes, maxp.start + 4)?), post_names: parse_post_names(&bytes), bytes, upem: f32::from(upem), loca, glyf, unicode_cmap, symbol_cmap, mac_cmap, cid_map, symbolic, encoding_names, gid_y_cache: RefCell::new(HashMap::new()) })
    }
    fn cmap_lookup(&self, range: &Option<Range<usize>>, code: u32) -> Option<u32> {
        let sub = self.bytes.get(range.as_ref()?.clone())?;
        let gid = match be16(sub, 0)? {
            0 => if code < 256 { u32::from(*sub.get(6 + code as usize)?) } else { return None },
            4 => {
                if code > 0xFFFF { return None; }
                let sx2 = usize::from(be16(sub, 6)?);
                let (so, doff, roff, mut found) = (16 + sx2, 16 + 2 * sx2, 16 + 3 * sx2, 0u32);
                for i in 0..sx2 / 2 {
                    if code > u32::from(be16(sub, 14 + i * 2)?) { continue; }
                    let sc = u32::from(be16(sub, so + i * 2)?);
                    if code < sc { break; }
                    let (delta, ro) = (be16(sub, doff + i * 2)?, usize::from(be16(sub, roff + i * 2)?));
                    found = if ro == 0 { u32::from((code as u16).wrapping_add(delta)) }
                        else { let raw = be16(sub, roff + i * 2 + ro + (code - sc) as usize * 2)?; if raw == 0 { 0 } else { u32::from(raw.wrapping_add(delta)) } };
                    break;
                }
                found
            }
            6 => { let (f, c) = (u32::from(be16(sub, 6)?), u32::from(be16(sub, 8)?)); (code >= f && code < f.saturating_add(c)).then(|| be16(sub, 10 + (code - f) as usize * 2).map(u32::from)).flatten()? }
            12 => {
                let (mut lo, mut hi, mut found) = (0usize, (be32(sub, 12)? as usize).min(sub.len().saturating_sub(16) / 12), 0u32);
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let base = 16 + mid * 12;
                    let (s, e) = (be32(sub, base)?, be32(sub, base + 4)?);
                    if code < s { hi = mid; } else if code > e { lo = mid + 1; } else { found = be32(sub, base + 8)?.wrapping_add(code - s); break; }
                }
                found
            }
            _ => return None,
        };
        (gid != 0 && gid < self.num_glyphs).then_some(gid)
    }
    fn gid(&self, code: u32) -> u32 {
        if let Some(cm) = &self.cid_map { let g = cm.map(code); return if g < self.num_glyphs { g } else { 0 }; }
        if self.symbolic {
            return (code < 256).then(|| self.cmap_lookup(&self.symbol_cmap, 0xF000 | code)).flatten()
                .or_else(|| self.cmap_lookup(&self.symbol_cmap, code)).or_else(|| self.cmap_lookup(&self.mac_cmap, code))
                .or_else(|| self.cmap_lookup(&self.unicode_cmap, code)).unwrap_or_else(|| if code < self.num_glyphs { code } else { 0 });
        }
        if let Some(Some(name)) = self.encoding_names.get(code as usize) {
            if let Some(&g) = self.post_names.get(name).filter(|&&g| g < self.num_glyphs) { return g; }
            let ucs = encoding::unicode_from_glyph_name(name);
            if ucs != REPLACEMENT { if let Some(g) = self.cmap_lookup(&self.unicode_cmap, ucs) { return g; } }
            if let Some(mc) = MAC_ROMAN.iter().position(|&m| m == name) { if let Some(g) = self.cmap_lookup(&self.mac_cmap, mc as u32) { return g; } }
        }
        self.cmap_lookup(&self.unicode_cmap, code).or_else(|| self.cmap_lookup(&self.mac_cmap, code))
            .or_else(|| (code < 256).then(|| self.cmap_lookup(&self.symbol_cmap, 0xF000 | code)).flatten())
            .or_else(|| self.cmap_lookup(&self.symbol_cmap, code)).unwrap_or(0)
    }
    fn glyf_raw_y(&self, gid: u32, depth: usize, budget: &mut usize) -> Option<(f32, f32)> {
        if gid >= self.num_glyphs || depth >= MAX_DEPTH || *budget == 0 { return None; }
        if let Some(&cached) = self.gid_y_cache.borrow().get(&gid) { return cached; }
        *budget -= 1;
        let (loca, glyf) = (self.bytes.get(self.loca.clone())?, self.bytes.get(self.glyf.clone())?);
        let (start, end) = if self.long_loca { let o = (gid as usize).checked_mul(4)?; (be32(loca, o)? as usize, be32(loca, o + 4)? as usize) }
            else { let o = (gid as usize).checked_mul(2)?; (usize::from(be16(loca, o)?) * 2, usize::from(be16(loca, o + 2)?) * 2) };
        if start >= end { self.gid_y_cache.borrow_mut().insert(gid, Some((0.0, 0.0))); return Some((0.0, 0.0)); }
        let g = glyf.get(start..end)?;
        if g.len() < 10 { self.gid_y_cache.borrow_mut().insert(gid, Some((0.0, 0.0))); return Some((0.0, 0.0)); }
        let (nc, ymin, ymax) = (be16(g, 0)? as i16, be16(g, 4)? as i16, be16(g, 8)? as i16);
        if nc == 0 { self.gid_y_cache.borrow_mut().insert(gid, Some((0.0, 0.0))); return Some((0.0, 0.0)); }
        if nc > 0 || ymin != 0 || ymax != 0 {
            let (a, b) = (f32::from(ymin), f32::from(ymax));
            let res = Some((a.min(b), a.max(b)));
            self.gid_y_cache.borrow_mut().insert(gid, res);
            return res;
        }
        let (mut at, mut lo, mut hi, mut any) = (10usize, f32::INFINITY, f32::NEG_INFINITY, false);
        loop {
            let (flags, comp_gid) = (be16(g, at)?, u32::from(be16(g, at + 2)?)); at += 4;
            let a2 = if flags & 1 != 0 { let v = be16(g, at + 2)? as i16 as f32; at += 4; v } else { let v = *g.get(at + 1)? as i8 as f32; at += 2; v };
            let dy = if flags & 2 != 0 { a2 } else { 0.0 };
            let sy = if flags & 0x0008 != 0 { let s = (be16(g, at)? as i16) as f32 / 16384.0; at += 2; s }
                else if flags & 0x0040 != 0 { let s = (be16(g, at + 2)? as i16) as f32 / 16384.0; at += 4; s }
                else if flags & 0x0080 != 0 { let s = (be16(g, at + 6)? as i16) as f32 / 16384.0; at += 8; s } else { 1.0 };
            if let Some((cy0, cy1)) = self.glyf_raw_y(comp_gid, depth + 1, budget).filter(|&(a, b)| a != 0.0 || b != 0.0) {
                let (y0, y1) = (cy0 * sy + dy, cy1 * sy + dy); lo = lo.min(y0.min(y1)); hi = hi.max(y0.max(y1)); any = true;
            }
            if flags & 0x0020 == 0 || *budget == 0 { break; }
        }
        let res = Some(if any { (lo, hi) } else { (0.0, 0.0) });
        if *budget > 0 { self.gid_y_cache.borrow_mut().insert(gid, res); }
        res
    }
    fn y_extent(&self, code: u32) -> Option<(f32, f32)> {
        let mut budget = MAX_TT_STEPS;
        let (y0, y1) = self.glyf_raw_y(self.gid(code), 0, &mut budget)?;
        Some((y0 / self.upem, y1 / self.upem))
    }
}

fn parse_cmap_tables(bytes: &[u8]) -> (Option<Range<usize>>, Option<Range<usize>>, Option<Range<usize>>) {
    let Some(cmap) = find_sfnt_table(bytes, b"cmap") else { return (None, None, None) };
    let (mut uni, mut sym, mut mac): (Option<(u8, Range<usize>)>, _, _) = (None, None, None);
    for i in 0..be16(bytes, cmap.start + 2).unwrap_or(0) as usize {
        let Some(rec) = cmap.start.checked_add(4).and_then(|o| o.checked_add(i * 8)) else { break };
        let (Some(pid), Some(eid), Some(off)) = (be16(bytes, rec), be16(bytes, rec + 2), be32(bytes, rec + 4)) else { break };
        let Some(s) = cmap.start.checked_add(off as usize).filter(|&s| s < cmap.end) else { continue };
        match (pid, eid) {
            (3, 10) => uni = Some((4, s..cmap.end)),
            (0, 4) if uni.as_ref().is_none_or(|(p, _)| *p < 3) => uni = Some((3, s..cmap.end)),
            (3, 1) if uni.as_ref().is_none_or(|(p, _)| *p < 2) => uni = Some((2, s..cmap.end)),
            (0, 0..=3) if uni.is_none() => uni = Some((1, s..cmap.end)),
            (3, 0) => sym = Some(s..cmap.end), (1, 0) => mac = Some(s..cmap.end), _ => {}
        }
    }
    (uni.map(|(_, r)| r), sym, mac)
}

fn parse_post_names(bytes: &[u8]) -> HashMap<String, u32> {
    let mut map = HashMap::new();
    let Some(t) = find_sfnt_table(bytes, b"post").and_then(|r| bytes.get(r)).filter(|t| be32(t, 0) == Some(0x0002_0000)) else { return map };
    let Some(n) = be16(t, 32).map(usize::from) else { return map };
    let (mut pascal, mut at) = (Vec::new(), 34 + n * 2);
    while let Some(&len) = t.get(at) {
        let Some(end) = at.checked_add(1 + usize::from(len)) else { break };
        let Some(s) = t.get(at + 1..end) else { break };
        pascal.push(String::from_utf8_lossy(s).into_owned()); at = end;
    }
    for gid in 0..n {
        let Some(idx) = be16(t, 34 + gid * 2).map(usize::from) else { break };
        let name = match idx { 0 => Some(".notdef".to_owned()), 3..=97 => MAC_ROMAN.get(idx + 29).filter(|s| !s.is_empty()).map(|s| (*s).to_owned()), k if k >= 258 => pascal.get(k - 258).cloned(), _ => None };
        if let Some(name) = name { map.entry(name).or_insert(gid as u32); }
    }
    map
}

// --- CFF / OpenType CFF (Adobe TN 5176 & Type 2 CharStrings TN 5177) ---
struct CffFd { matrix: Option<[f64; 6]>, local_subrs: Rc<Vec<Range<usize>>> }
enum FdSelect { Single, Format0(Range<usize>), Format3(Vec<(u16, u8)>) }
impl FdSelect {
    fn fd_of(&self, bytes: &[u8], gid: u32) -> usize {
        match self {
            FdSelect::Single => 0,
            FdSelect::Format0(r) => bytes.get(r.start + gid as usize).copied().map(usize::from).unwrap_or(0),
            FdSelect::Format3(rs) => { let i = rs.partition_point(|&(f, _)| f <= gid as u16); if i == 0 { 0 } else { usize::from(rs[i - 1].1) } }
        }
    }
}
struct CffFace {
    bytes: Vec<u8>, top_matrix: Option<[f64; 6]>, global_subrs: Vec<Range<usize>>, charstrings: Vec<Range<usize>>,
    fds: Vec<CffFd>, fd_select: FdSelect, is_cid: bool, cid_map: Option<CidMap>,
    cid_to_gid: HashMap<u32, u32>, name_to_gid: HashMap<String, u32>, encoding_names: Vec<Option<String>>,
}
fn cff_index(bytes: &[u8], at: usize) -> Option<(Vec<Range<usize>>, usize)> {
    let count = usize::from(be16(bytes, at)?);
    if count == 0 { return Some((Vec::new(), at.checked_add(2)?)); }
    let sz = usize::from(*bytes.get(at.checked_add(2)?)?);
    if !(1..=4).contains(&sz) { return None; }
    let off = |i: usize| -> Option<usize> { let b = at.checked_add(3)?.checked_add(i.checked_mul(sz)?)?; (0..sz).try_fold(0usize, |a, k| Some((a << 8) | usize::from(*bytes.get(b + k)?))) };
    let data = at.checked_add(3)?.checked_add((count + 1).checked_mul(sz)?)?.checked_sub(1)?;
    let (mut items, mut prev) = (Vec::with_capacity(count), off(0)?);
    for i in 0..count {
        let next = off(i + 1)?; let (s, e) = (data.checked_add(prev)?, data.checked_add(next)?);
        if s > e || e > bytes.len() { return None; }
        items.push(s..e); prev = next;
    }
    Some((items, data.checked_add(prev)?))
}
fn cff_dict(data: &[u8]) -> Option<HashMap<u32, Vec<f64>>> {
    let (mut out, mut ops, mut at) = (HashMap::new(), Vec::new(), 0);
    while at < data.len() {
        let b0 = data[at]; at += 1;
        if matches!(b0, 28 | 32..=254) { ops.push(read_cs_num(data, &mut at, b0, true)?); continue; }
        match b0 {
            0..=21 => { let op = if b0 == 12 { let b1 = *data.get(at)?; at += 1; 1200 + u32::from(b1) } else { u32::from(b0) }; out.insert(op, std::mem::take(&mut ops)); }
            29 => { ops.push(f64::from(i32::from_be_bytes([*data.get(at)?, *data.get(at+1)?, *data.get(at+2)?, *data.get(at+3)?]))); at += 4; }
            30 => {
                let mut s = String::new();
                'nib: loop { let b = *data.get(at)?; at += 1; for n in [b >> 4, b & 0x0f] { match n { 0..=9 => s.push((b'0'+n) as char), 10 => s.push('.'), 11 => s.push('E'), 12 => s.push_str("E-"), 14 => s.push('-'), 15 => break 'nib, _ => {} } } }
                ops.push(s.parse().ok()?);
            }
            _ => return None,
        }
    }
    Some(out)
}
fn dict_usize(d: &HashMap<u32, Vec<f64>>, op: u32) -> Option<usize> { d.get(&op)?.first().filter(|&&v| v >= 0.0).map(|&v| v as usize) }
fn cff_matrix(d: &HashMap<u32, Vec<f64>>) -> Option<[f64; 6]> { d.get(&1207).filter(|v| v.len() >= 6).map(|v| [v[0], v[1], v[2], v[3], v[4], v[5]]) }
fn cff_local_subrs(bytes: &[u8], d: &HashMap<u32, Vec<f64>>, cache: &mut HashMap<usize, Rc<Vec<Range<usize>>>>) -> Rc<Vec<Range<usize>>> {
    let Some(p) = d.get(&18).filter(|v| v.len() >= 2 && v[0] >= 0.0 && v[1] >= 0.0) else { return Rc::new(Vec::new()) };
    let (sz, off) = (p[0] as usize, p[1] as usize);
    let Some(at) = bytes.get(off..off.saturating_add(sz)).and_then(cff_dict).and_then(|pd| dict_usize(&pd, 19)).and_then(|rel| off.checked_add(rel)) else { return Rc::new(Vec::new()) };
    if let Some(hit) = cache.get(&at) { return Rc::clone(hit); }
    let subrs = cff_index(bytes, at).filter(|(v, _)| v.len() <= MAX_CFF_SUBRS).map(|(v, _)| v).unwrap_or_default();
    let rc = Rc::new(subrs);
    cache.insert(at, Rc::clone(&rc));
    rc
}
fn cff_charset(bytes: &[u8], off: usize, count: usize) -> Option<Vec<u32>> {
    if off == 0 { return Some((0..count.min(229) as u32).collect()); }
    if off <= 2 { return Some(vec![0]); }
    let (fmt, mut at, mut ids) = (*bytes.get(off)?, off + 1, Vec::with_capacity(count));
    ids.push(0);
    while ids.len() < count {
        match fmt {
            0 => { ids.push(u32::from(be16(bytes, at)?)); at += 2; }
            1 | 2 => {
                let first = u32::from(be16(bytes, at)?);
                let left = if fmt == 1 { u32::from(*bytes.get(at + 2)?) } else { u32::from(be16(bytes, at + 2)?) };
                at += if fmt == 1 { 3 } else { 4 };
                for id in first..=first.saturating_add(left) { ids.push(id); if ids.len() >= count { break; } }
            }
            _ => return None,
        }
    }
    ids.truncate(count); Some(ids)
}

impl CffFace {
    fn parse(bytes: Vec<u8>, cid_map: Option<CidMap>, encoding_names: Vec<Option<String>>) -> Option<Self> {
        let parsed = Cff::parse(&bytes)?;
        let (_, a1) = cff_index(&bytes, usize::from(*bytes.get(2)?))?; let (_, a2) = cff_index(&bytes, a1)?; let (_, a3) = cff_index(&bytes, a2)?;
        let (global_subrs, _) = cff_index(&bytes, a3)?;
        let top = &parsed.top;
        let (charstrings, _) = cff_index(&bytes, dict_usize(top, 17)?)?;
        let (count, top_matrix, is_cid) = (charstrings.len(), cff_matrix(top), top.contains_key(&1230));
        let mut subr_cache: HashMap<usize, Rc<Vec<Range<usize>>>> = HashMap::new();
        let (fds, fd_select) = if is_cid {
            let mut fds = Vec::new();
            if let Some((rs, _)) = dict_usize(top, 1236).and_then(|o| cff_index(&bytes, o)) {
                for r in rs.into_iter().take(256) { if let Some(d) = bytes.get(r).and_then(cff_dict) { fds.push(CffFd { matrix: cff_matrix(&d), local_subrs: cff_local_subrs(&bytes, &d, &mut subr_cache) }); } }
            }
            if fds.is_empty() { fds.push(CffFd { matrix: None, local_subrs: Rc::new(Vec::new()) }); }
            let sel = dict_usize(top, 1237).and_then(|off| match *bytes.get(off)? {
                0 => { let e = (off + 1).checked_add(count)?; (e <= bytes.len()).then_some(FdSelect::Format0(off + 1..e)) }
                3 => { let n = usize::from(be16(&bytes, off + 1)?).min(bytes.len().saturating_sub(off + 3) / 3); Some(FdSelect::Format3((0..n).map(|i| { let p = off + 3 + i * 3; Some((be16(&bytes, p)?, *bytes.get(p + 2)?)) }).collect::<Option<_>>()?)) }
                _ => None,
            }).unwrap_or(FdSelect::Single);
            (fds, sel)
        } else { (vec![CffFd { matrix: None, local_subrs: cff_local_subrs(&bytes, top, &mut subr_cache) }], FdSelect::Single) };
        let ids = cff_charset(&bytes, dict_usize(top, 15).unwrap_or(0), count).unwrap_or_default();
        let (mut cid_to_gid, mut name_to_gid) = (HashMap::new(), HashMap::new());
        if is_cid { for (g, &cid) in ids.iter().enumerate() { cid_to_gid.entry(cid).or_insert(g as u32); } }
        else { for (g, &sid) in ids.iter().enumerate() { if let Some(n) = parsed.string(sid as usize) { name_to_gid.entry(n.to_owned()).or_insert(g as u32); } } }
        Some(Self { bytes, top_matrix, global_subrs, charstrings, fds, fd_select, is_cid, cid_map, cid_to_gid, name_to_gid, encoding_names })
    }
    fn gid(&self, code: u32) -> u32 {
        let n = self.charstrings.len() as u32;
        if let Some(cm) = &self.cid_map {
            let g = match cm { CidMap::Stream(_) => cm.map(code), CidMap::Identity if self.is_cid => self.cid_to_gid.get(&code).copied().unwrap_or(0), CidMap::Identity => code };
            return if g < n { g } else { 0 };
        }
        self.encoding_names.get(code as usize).and_then(|n| n.as_deref()).and_then(|n| self.name_to_gid.get(n).copied()).unwrap_or(0)
    }
    fn matrix_for(&self, fd: usize) -> [f64; 6] {
        match (self.top_matrix, self.fds.get(fd).and_then(|f| f.matrix)) {
            (Some(t), Some(f)) => [f[0]*t[0]+f[1]*t[2], f[0]*t[1]+f[1]*t[3], f[2]*t[0]+f[3]*t[2], f[2]*t[1]+f[3]*t[3], f[4]*t[0]+f[5]*t[2]+t[4], f[4]*t[1]+f[5]*t[3]+t[5]],
            (Some(t), None) => t, (None, Some(f)) => f, (None, None) => DEFAULT_FM,
        }
    }
    fn y_extent(&self, code: u32) -> Option<(f32, f32)> {
        let gid = self.gid(code);
        let fd = self.fd_select.fd_of(&self.bytes, gid);
        let mut st = T2State { cbox: CBox::new(self.matrix_for(fd)), stack: Vec::with_capacity(48), transient: [0.0; 32], seen_width: false, n_stems: 0, steps: 0, done: false };
        self.eval_t2(self.bytes.get(self.charstrings.get(gid as usize)?.clone())?, fd, &mut st, 0);
        Some(st.cbox.finish())
    }
    fn eval_t2(&self, cs: &[u8], fd: usize, st: &mut T2State, depth: usize) {
        if depth >= MAX_DEPTH { return; }
        let local = self.fds.get(fd).map(|f| f.local_subrs.as_slice()).unwrap_or(&[]);
        let mut at = 0;
        while at < cs.len() && !st.done && st.steps < MAX_STEPS {
            st.steps += 1;
            let b0 = cs[at]; at += 1;
            if let Some(num) = read_cs_num(cs, &mut at, b0, true) { st.stack.push(num); continue; }
            if st.cbox.apply_path(b0, &mut st.stack) { continue; }
            match b0 {
                1 | 3 | 18 | 23 => { st.strip_odd(); st.n_stems += st.stack.len() / 2; st.stack.clear(); }
                19 | 20 => { st.strip_odd(); st.n_stems += st.stack.len() / 2; st.stack.clear(); at = at.saturating_add(st.n_stems.div_ceil(8)); }
                21 => { st.strip_gt(2); if st.stack.len() >= 2 { st.cbox.move_rel(st.stack[0], st.stack[1]); } st.stack.clear(); }
                22 => { st.strip_gt(1); if let Some(&dx) = st.stack.first() { st.cbox.move_rel(dx, 0.0); } st.stack.clear(); }
                4 => { st.strip_gt(1); if let Some(&dy) = st.stack.first() { st.cbox.move_rel(0.0, dy); } st.stack.clear(); }
                10 | 29 => {
                    let tbl = if b0 == 10 { local } else { self.global_subrs.as_slice() };
                    if let Some(n) = st.stack.pop() {
                        let bias = if tbl.len() < 1240 { 107 } else if tbl.len() < 33900 { 1131 } else { 32768 };
                        if let Some(sub) = (n as i32).checked_add(bias).and_then(|i| usize::try_from(i).ok()).and_then(|i| tbl.get(i)).and_then(|r| self.bytes.get(r.clone())) { self.eval_t2(sub, fd, st, depth + 1); }
                    }
                }
                11 => return,
                14 => {
                    if !st.seen_width && (st.stack.len() == 1 || st.stack.len() == 5) { st.stack.remove(0); }
                    st.seen_width = true;
                    if st.stack.len() >= 4 && depth + 1 < MAX_DEPTH {
                        let (adx, ady, bc, ac) = (st.stack[0], st.stack[1], st.stack[2] as usize, st.stack[3] as usize);
                        let lookup = |c: usize| ADOBE_STANDARD.get(c).and_then(|&n| self.name_to_gid.get(n)).and_then(|&g| self.charstrings.get(g as usize)).and_then(|r| self.bytes.get(r.clone()));
                        if let Some(bcs) = lookup(bc) {
                            let (ox, oy) = (st.cbox.ox, st.cbox.oy);
                            st.reset_pen(); self.eval_t2(bcs, fd, st, depth + 1); st.done = false;
                            if let Some(acs) = lookup(ac) { st.cbox.ox = ox + adx; st.cbox.oy = oy + ady; st.reset_pen(); self.eval_t2(acs, fd, st, depth + 1); }
                            st.cbox.ox = ox; st.cbox.oy = oy;
                        }
                    }
                    st.done = true; return;
                }
                12 => { let Some(&b1) = cs.get(at) else { break }; at += 1; eval_t2_esc(b1, st); }
                _ => st.stack.clear(),
            }
        }
    }
}

struct T2State { cbox: CBox, stack: Vec<f64>, transient: [f64; 32], seen_width: bool, n_stems: usize, steps: usize, done: bool }
impl T2State {
    fn strip_odd(&mut self) { if !self.seen_width && self.stack.len() % 2 == 1 { self.stack.remove(0); } self.seen_width = true; }
    fn strip_gt(&mut self, n: usize) { if !self.seen_width && self.stack.len() > n { self.stack.remove(0); } self.seen_width = true; }
    fn reset_pen(&mut self) { self.cbox.x = 0.0; self.cbox.y = 0.0; self.cbox.pending = None; self.seen_width = false; self.n_stems = 0; self.stack.clear(); }
}

fn eval_t2_esc(op: u8, st: &mut T2State) {
    let s = &mut st.stack;
    match op {
        34 if s.len() >= 7 => { st.cbox.curve_rel(s[0], 0.0, s[1], s[2], s[3], 0.0); st.cbox.curve_rel(s[4], 0.0, s[5], -s[2], s[6], 0.0); s.clear(); }
        35 if s.len() >= 12 => { st.cbox.curve_rel(s[0], s[1], s[2], s[3], s[4], s[5]); st.cbox.curve_rel(s[6], s[7], s[8], s[9], s[10], s[11]); s.clear(); }
        36 if s.len() >= 9 => { st.cbox.curve_rel(s[0], s[1], s[2], s[3], s[4], 0.0); st.cbox.curve_rel(s[5], 0.0, s[6], s[7], s[8], -(s[1]+s[3]+s[7])); s.clear(); }
        37 if s.len() >= 11 => {
            let (sx, sy) = (s[0]+s[2]+s[4]+s[6]+s[8], s[1]+s[3]+s[5]+s[7]+s[9]);
            let (dx6, dy6) = if sx.abs() > sy.abs() { (s[10], -sy) } else { (-sx, s[10]) };
            st.cbox.curve_rel(s[0], s[1], s[2], s[3], s[4], s[5]); st.cbox.curve_rel(s[6], s[7], s[8], s[9], dx6, dy6); s.clear();
        }
        3 | 4 | 10 | 11 | 12 | 15 | 24 => if let (Some(b), Some(a)) = (s.pop(), s.pop()) {
            s.push(match op { 3 => f64::from(u8::from(a != 0.0 && b != 0.0)), 4 => f64::from(u8::from(a != 0.0 || b != 0.0)), 10 => a + b, 11 => a - b, 12 => if b != 0.0 { a / b } else { 0.0 }, 15 => f64::from(u8::from(a == b)), _ => a * b });
        },
        5 => if let Some(a) = s.pop() { s.push(f64::from(u8::from(a == 0.0))); },
        9 => if let Some(a) = s.last_mut() { *a = a.abs(); },
        14 => if let Some(a) = s.last_mut() { *a = -*a; },
        18 => { s.pop(); }
        20 => if let (Some(i), Some(v)) = (s.pop(), s.pop()) { if i >= 0.0 { if let Some(slot) = st.transient.get_mut(i as usize) { *slot = v; } } },
        21 => if let Some(i) = s.pop() { s.push(if i >= 0.0 { st.transient.get(i as usize).copied().unwrap_or(0.0) } else { 0.0 }); },
        22 => if s.len() >= 4 { let (v2, v1, s2, s1) = (s.pop().unwrap(), s.pop().unwrap(), s.pop().unwrap(), s.pop().unwrap()); s.push(if v1 <= v2 { s1 } else { s2 }); },
        23 => s.push(0.5),
        26 => if let Some(a) = s.last_mut() { *a = if *a >= 0.0 { a.sqrt() } else { 0.0 }; },
        27 => if let Some(&a) = s.last() { s.push(a); },
        28 => if s.len() >= 2 { let n = s.len(); s.swap(n - 2, n - 1); },
        29 => if let Some(i) = s.pop() { let k = (i as isize).max(0) as usize; if let Some(&v) = s.len().checked_sub(1 + k).and_then(|j| s.get(j)) { s.push(v); } },
        30 => if let (Some(j), Some(n)) = (s.pop(), s.pop()) { let nu = if n >= 1.0 && n.is_finite() { n as usize } else { 0 }; if nu > 0 && nu <= s.len() { let si = s.len() - nu; s[si..].rotate_right((j as i32).rem_euclid(nu as i32) as usize); } },
        _ => s.clear(),
    }
}

// --- Type 1 (PFB unwrap, binary/ASCII-hex eexec decrypt, CharStrings + flex) ---

struct Type1Face { matrix: [f64; 6], subrs: Vec<Vec<u8>>, charstrings: Vec<Vec<u8>>, name_to_gid: HashMap<String, u32>, encoding_names: Vec<Option<String>> }

fn unwrap_pfb(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.get(..2) != Some(&[0x80, 0x01]) { return None; }
    let (mut out, mut at) = (Vec::with_capacity(bytes.len()), 0);
    while at + 2 <= bytes.len() && bytes[at] == 0x80 {
        let k = bytes[at + 1]; if k == 3 { break; } else if k != 1 && k != 2 { return None; }
        let len = u32::from_le_bytes([*bytes.get(at+2)?, *bytes.get(at+3)?, *bytes.get(at+4)?, *bytes.get(at+5)?]) as usize;
        at += 6; out.extend_from_slice(bytes.get(at..at.checked_add(len)?)?); at += len;
    }
    Some(out)
}
fn t1_decrypt(cipher: &[u8], mut r: u16, skip: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(cipher.len().saturating_sub(skip));
    for (i, &c) in cipher.iter().enumerate() { let p = c ^ (r >> 8) as u8; r = u16::from(c).wrapping_add(r).wrapping_mul(52845).wrapping_add(22719); if i >= skip { out.push(p); } }
    out
}
fn find_eexec_body(bytes: &[u8]) -> Option<Vec<u8>> {
    let is_ws = |b: u8| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0c);
    let at = bytes.windows(5).enumerate().find_map(|(i, w)| (w == b"eexec" && (i == 0 || is_ws(bytes[i - 1])) && bytes.get(i + 5).is_some_and(|&b| is_ws(b))).then_some(i + 5))?;
    let rest = bytes.get(if bytes.get(at..at + 2) == Some(b"\r\n") { at + 2 } else { at + 1 }..)?;
    let (mut hex_n, mut ws_n, mut is_hex) = (0usize, 0usize, false);
    for &b in rest { if is_ws(b) { ws_n += 1; if ws_n > 16 && hex_n == 0 { break; } } else if b.is_ascii_hexdigit() { hex_n += 1; if hex_n == 8 { is_hex = true; break; } } else { break; } }
    if !is_hex { return Some(t1_decrypt(rest, 55665, 4)); }
    let (mut dec, mut hi) = (Vec::with_capacity(rest.len() / 2), None);
    for &b in rest {
        if is_ws(b) { continue; }
        let v = match b { b'0'..=b'9' => b - b'0', b'a'..=b'f' => b - b'a' + 10, b'A'..=b'F' => b - b'A' + 10, _ => break };
        match hi.take() { None => hi = Some(v), Some(h) => dec.push((h << 4) | v) }
    }
    Some(t1_decrypt(&dec, 55665, 4))
}
struct PsScan<'a> { data: &'a [u8], at: usize }
impl<'a> PsScan<'a> {
    fn next_tok(&mut self) -> Option<&'a [u8]> {
        while let Some(&b) = self.data.get(self.at) { if matches!(b, 0 | 9 | 10 | 12 | 13 | 32) { self.at += 1; } else if b == b'%' { while self.data.get(self.at).is_some_and(|&c| c != 10 && c != 13) { self.at += 1; } } else { break; } }
        let (start, &b) = (self.at, self.data.get(self.at)?);
        if b == b'(' {
            self.at += 1; let mut depth = 1usize;
            while let Some(&c) = self.data.get(self.at) { self.at += 1; match c { b'\\' => self.at = (self.at + 1).min(self.data.len()), b'(' => depth += 1, b')' => { depth -= 1; if depth == 0 { break; } } _ => {} } }
            return Some(&self.data[start..self.at]);
        }
        let delim = |c: u8| matches!(c, 0 | 9 | 10 | 12 | 13 | 32 | b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%');
        if b == b'/' { self.at += 1; while self.data.get(self.at).is_some_and(|&c| !delim(c)) { self.at += 1; } return Some(&self.data[start..self.at]); }
        if delim(b) { self.at += 1; return Some(&self.data[start..self.at]); }
        while self.data.get(self.at).is_some_and(|&c| !delim(c)) { self.at += 1; }
        Some(&self.data[start..self.at])
    }
    fn read_int(&mut self) -> Option<i32> { std::str::from_utf8(self.next_tok()?).ok()?.parse().ok() }
    fn read_bin(&mut self, len: usize) -> Option<Range<usize>> { let s = self.at.checked_add(1)?; let e = s.checked_add(len)?; (e <= self.data.len()).then(|| { self.at = e; s..e }) }
}
fn parse_t1_matrix(header: &[u8]) -> [f64; 6] {
    let text = String::from_utf8_lossy(&header[..header.len().min(32_768)]);
    let Some(rest) = text.find("/FontMatrix").map(|at| &text[at + 11..]) else { return DEFAULT_FM };
    let (Some(o), Some(c)) = (rest.find(['[', '{']), rest.find(['[', '{']).and_then(|o| rest[o..].find([']', '}']).map(|c| o + c))) else { return DEFAULT_FM };
    let v: Vec<f64> = rest[o + 1..c].split_whitespace().filter_map(|w| w.parse().ok()).collect();
    if v.len() >= 6 { [v[0], v[1], v[2], v[3], v[4], v[5]] } else { DEFAULT_FM }
}
impl Type1Face {
    fn parse(bytes: &[u8], encoding_names: Vec<Option<String>>) -> Option<Self> {
        let (matrix, plain) = (parse_t1_matrix(bytes), find_eexec_body(bytes)?);
        let (mut scan, mut len_iv, mut raw_subrs, mut raw_chars) = (PsScan { data: &plain, at: 0 }, 4i32, Vec::new(), Vec::new());
        while let Some(tok) = scan.next_tok() {
            match tok {
                b"/lenIV" => if let Some(v) = scan.read_int() { len_iv = v; },
                b"/Subrs" => while let Some(t) = scan.next_tok() {
                    match t {
                        b"dup" => {
                            let (Some(idx), Some(len), Some(_)) = (scan.read_int(), scan.read_int(), scan.next_tok()) else { break };
                            if idx < 0 || len < 0 || idx > 65_536 { break; }
                            let Some(r) = scan.read_bin(len as usize) else { break };
                            raw_subrs.push((idx as usize, r));
                        }
                        b"def" | b"ND" | b"|-" => break,
                        b"/CharStrings" => { scan.at -= t.len(); break; }
                        _ => {}
                    }
                },
                b"/CharStrings" => {
                    while let Some(t) = scan.next_tok() { if t == b"begin" { break; } }
                    while let Some(t) = scan.next_tok() {
                        if t == b"end" { break; }
                        if t.starts_with(b"/") {
                            let Some(len) = scan.read_int().filter(|&l| l >= 0) else { continue };
                            if scan.next_tok().is_none() { break; }
                            let Some(r) = scan.read_bin(len as usize) else { break };
                            raw_chars.push((String::from_utf8_lossy(&t[1..]).into_owned(), r));
                        }
                    }
                }
                _ => {}
            }
        }
        if raw_chars.is_empty() { return None; }
        let dec = |r: Range<usize>| if len_iv < 0 { plain[r].to_vec() } else { t1_decrypt(&plain[r], 4330, len_iv as usize) };
        let mut subrs = Vec::new();
        for (idx, r) in raw_subrs { if idx >= subrs.len() { subrs.resize(idx + 1, Vec::new()); } subrs[idx] = dec(r); }
        let (mut charstrings, mut name_to_gid) = (vec![Vec::new()], HashMap::from([(".notdef".to_owned(), 0u32)]));
        for (name, r) in raw_chars { let cs = dec(r); if name == ".notdef" { charstrings[0] = cs; } else if !name_to_gid.contains_key(&name) { name_to_gid.insert(name, charstrings.len() as u32); charstrings.push(cs); } }
        Some(Self { matrix, subrs, charstrings, name_to_gid, encoding_names })
    }
    fn gid(&self, code: u32) -> u32 {
        self.encoding_names.get(code as usize).and_then(|n| n.as_deref()).and_then(|n| self.name_to_gid.get(n).copied()).unwrap_or(0)
    }
    fn y_extent(&self, code: u32) -> Option<(f32, f32)> {
        let cs = self.charstrings.get(self.gid(code) as usize)?;
        let mut st = T1State { cbox: CBox::new(self.matrix), stack: Vec::with_capacity(24), ps_stack: Vec::with_capacity(8), flex_active: false, flex_pts: Vec::new(), sbx: 0.0, steps: 0, done: false };
        self.eval_t1(cs, &mut st, 0);
        Some(st.cbox.finish())
    }
    fn eval_t1(&self, cs: &[u8], st: &mut T1State, depth: usize) {
        if depth >= MAX_DEPTH { return; }
        let mut at = 0;
        while at < cs.len() && !st.done && st.steps < MAX_STEPS {
            st.steps += 1; let b0 = cs[at]; at += 1;
            if let Some(num) = read_cs_num(cs, &mut at, b0, false) { st.stack.push(num); continue; }
            if matches!(b0, 5..=8 | 30 | 31) && st.cbox.apply_path(b0, &mut st.stack) { continue; }
            match b0 {
                1 | 3 | 9 => st.stack.clear(),
                13 => { if let Some(&sbx) = st.stack.first() { st.sbx = sbx; st.cbox.x = sbx; st.cbox.y = 0.0; } st.stack.clear(); }
                21 | 22 | 4 => {
                    let (dx, dy) = match b0 { 21 if st.stack.len() >= 2 => (st.stack[0], st.stack[1]), 22 if !st.stack.is_empty() => (st.stack[0], 0.0), 4 if !st.stack.is_empty() => (0.0, st.stack[0]), _ => (0.0, 0.0) };
                    if st.flex_active { st.cbox.x += dx; st.cbox.y += dy; } else { st.cbox.move_rel(dx, dy); }
                    st.stack.clear();
                }
                10 => if let Some(n) = st.stack.pop() { if let Some(sub) = usize::try_from(n as i32).ok().and_then(|i| self.subrs.get(i)) { self.eval_t1(sub, st, depth + 1); } },
                11 => return,
                14 => { st.done = true; return; }
                12 => {
                    let Some(&b1) = cs.get(at) else { break }; at += 1;
                    match b1 {
                        0 | 1 | 2 => st.stack.clear(),
                        7 => { if st.stack.len() >= 2 { st.sbx = st.stack[0]; st.cbox.x = st.stack[0]; st.cbox.y = st.stack[1]; } st.stack.clear(); }
                        12 => if let (Some(b), Some(a)) = (st.stack.pop(), st.stack.pop()) { st.stack.push(if b != 0.0 { a / b } else { 0.0 }); },
                        16 => {
                            let (Some(osub), Some(argc)) = (st.stack.pop(), st.stack.pop()) else { continue };
                            let count = (argc as isize).max(0).min(st.stack.len() as isize) as usize;
                            let args: Vec<f64> = (0..count).map(|_| st.stack.pop().unwrap_or(0.0)).collect();
                            match osub as i32 {
                                1 => { st.flex_active = true; st.flex_pts.clear(); }
                                2 => if st.flex_active { st.flex_pts.push((st.cbox.x, st.cbox.y)); },
                                0 => {
                                    if st.flex_pts.len() >= 7 { st.cbox.flush(); for &(px, py) in &st.flex_pts[1..=6] { st.cbox.include(px, py); } }
                                    st.flex_active = false; st.flex_pts.clear();
                                    st.ps_stack.push(args.first().copied().unwrap_or(0.0)); st.ps_stack.push(args.get(1).copied().unwrap_or(0.0));
                                }
                                _ => st.ps_stack.extend(args),
                            }
                        }
                        17 => st.stack.push(st.ps_stack.pop().unwrap_or(0.0)),
                        33 => { if st.stack.len() >= 2 { st.cbox.x = st.stack[0]; st.cbox.y = st.stack[1]; } st.stack.clear(); }
                        6 if st.stack.len() >= 5 && depth + 1 < MAX_DEPTH => {
                            let (asb, adx, ady, bc, ac) = (st.stack[0], st.stack[1], st.stack[2], st.stack[3] as usize, st.stack[4] as usize); st.stack.clear();
                            let lookup = |c: usize| ADOBE_STANDARD.get(c).and_then(|&n| self.name_to_gid.get(n)).and_then(|&g| self.charstrings.get(g as usize));
                            if let Some(bcs) = lookup(bc) {
                                let (ox, oy) = (st.cbox.ox, st.cbox.oy);
                                st.cbox.x = 0.0; st.cbox.y = 0.0; st.cbox.pending = None; self.eval_t1(bcs, st, depth + 1); let bsbx = st.sbx; st.done = false;
                                if let Some(acs) = lookup(ac) { st.cbox.ox = ox + adx - asb + bsbx; st.cbox.oy = oy + ady; st.cbox.x = 0.0; st.cbox.y = 0.0; st.cbox.pending = None; self.eval_t1(acs, st, depth + 1); }
                                st.cbox.ox = ox; st.cbox.oy = oy;
                            }
                            st.done = true; return;
                        }
                        _ => st.stack.clear(),
                    }
                }
                _ => st.stack.clear(),
            }
        }
    }
}
struct T1State { cbox: CBox, stack: Vec<f64>, ps_stack: Vec<f64>, flex_active: bool, flex_pts: Vec<(f64, f64)>, sbx: f64, steps: usize, done: bool }

// --- Type 3 (/CharProcs lazy stream decompression + d1 fallback) ---
struct Type3Face { matrix: Matrix, encoding_names: Vec<Option<String>>, charprocs: HashMap<String, Stream> }
impl Type3Face {
    fn load(doc: &Document, dict: &Dictionary) -> Option<Self> {
        let Object::Dictionary(procs) = entry(doc, dict, b"CharProcs")? else { return None };
        let matrix = match entry(doc, dict, b"FontMatrix") {
            Some(Object::Array(m)) if m.len() >= 6 => { let v: Vec<f32> = m.iter().take(6).map(|o| deref(doc, o).map(number).unwrap_or(0.0) as f32).collect(); [v[0], v[1], v[2], v[3], v[4], v[5]] }
            _ => [0.001, 0.0, 0.0, 0.001, 0.0, 0.0],
        };
        let encoding_names = encoding::simple_names(&parse_encoding_spec(doc, dict), true, false, vec![None; 256]);
        let mut charprocs = HashMap::new();
        for (k, v) in procs.iter() { if let Some(Object::Stream(s)) = deref(doc, v) { charprocs.insert(String::from_utf8_lossy(k).into_owned(), s.clone()); } }
        Some(Self { matrix, encoding_names, charprocs })
    }
    fn gid(&self, code: u32) -> u32 { match self.encoding_names.get(code as usize).and_then(|n| n.as_deref()) { Some(name) if self.charprocs.contains_key(name) => if code == 0 { 256 } else { code }, _ => 0 } }
    fn y_extent(&self, code: u32) -> Option<(f32, f32)> {
        let bytes = self.charprocs.get(self.encoding_names.get(code as usize)?.as_deref()?)?.decompressed_content().ok()?;
        let (mut ctm, mut stack, mut path) = (self.matrix, Vec::new(), Path::default());
        let (mut ymin, mut ymax, mut has_ink, mut d1_y) = (f32::INFINITY, f32::NEG_INFINITY, false, None);
        for op in &content::parse(&bytes) {
            let n = |i: usize| match op.args.get(i) { Some(Arg::Num(v)) => *v as f32, _ => 0.0 };
            match op.name.as_str() {
                "q" => stack.push(ctm), "Q" => if let Some(saved) = stack.pop() { ctm = saved; },
                "cm" => ctm = interp::then(&[n(0), n(1), n(2), n(3), n(4), n(5)], &ctm),
                "d1" if op.args.len() >= 6 => { let r = geom::transform([n(2).min(n(4)), n(3).min(n(5)), n(2).max(n(4)), n(3).max(n(5))], &self.matrix); d1_y = Some((r[1].min(r[3]), r[1].max(r[3]))); }
                "m" => path.move_to(n(0), n(1)), "l" => path.line_to(n(0), n(1)), "h" => path.close(), "re" => path.rect(n(0), n(1), n(2), n(3)),
                "c" => path.curve_to((n(0), n(1)), (n(2), n(3)), (n(4), n(5))),
                "v" => path.curve_to(path.pen(), (n(0), n(1)), (n(2), n(3))), "y" => path.curve_to((n(0), n(1)), (n(2), n(3)), (n(2), n(3))),
                "f" | "F" | "f*" | "S" | "s" | "B" | "B*" | "b" | "b*" => {
                    if matches!(op.name.as_str(), "s" | "b" | "b*") { path.close(); }
                    let p = std::mem::take(&mut path);
                    if !p.is_empty() { let b = p.bound(&ctm); if b != geom::EMPTY { ymin = ymin.min(b[1].min(b[3])); ymax = ymax.max(b[1].max(b[3])); has_ink = true; } }
                }
                "n" => path = Path::default(),
                "BI" => { let b = geom::transform([0.0, 0.0, 1.0, 1.0], &ctm); ymin = ymin.min(b[1].min(b[3])); ymax = ymax.max(b[1].max(b[3])); has_ink = true; }
                _ => {}
            }
        }
        Some(if has_ink { (ymin, ymax) } else { d1_y.unwrap_or((0.0, 0.0)) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::Stream;
    fn build_sfnt(tables: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut out = vec![0, 1, 0, 0, 0, tables.len() as u8, 0, 0, 0, 0, 0, 0];
        let mut off = 12 + tables.len() * 16;
        for (tag, data) in tables { out.extend_from_slice(*tag); out.extend_from_slice(&0u32.to_be_bytes()); out.extend_from_slice(&(off as u32).to_be_bytes()); out.extend_from_slice(&(data.len() as u32).to_be_bytes()); off += (data.len() + 3) & !3; }
        for (_, data) in tables { out.extend_from_slice(data); while out.len() % 4 != 0 { out.push(0); } }
        out
    }
    #[test]
    fn truetype_simple_composite_and_empty() {
        let (mut head, mut maxp, mut g1, mut g3) = (vec![0u8; 54], vec![0u8; 6], vec![0u8; 10], vec![0u8; 18]);
        head[18..20].copy_from_slice(&1000u16.to_be_bytes()); head[50..52].copy_from_slice(&1u16.to_be_bytes()); maxp[4..6].copy_from_slice(&4u16.to_be_bytes());
        g1[0..2].copy_from_slice(&1i16.to_be_bytes()); g1[4..6].copy_from_slice(&(-200i16).to_be_bytes()); g1[8..10].copy_from_slice(&700i16.to_be_bytes());
        g3[0..2].copy_from_slice(&(-1i16).to_be_bytes()); g3[10..12].copy_from_slice(&0x0003u16.to_be_bytes()); g3[12..14].copy_from_slice(&1u16.to_be_bytes()); g3[16..18].copy_from_slice(&150i16.to_be_bytes());
        let loca: Vec<u8> = [0u32, 0, 10, 10, 28].iter().flat_map(|o| o.to_be_bytes()).collect();
        let face = SfntFace::parse(build_sfnt(&[(b"head", head), (b"maxp", maxp), (b"loca", loca), (b"glyf", [&g1[..], &g3[..]].concat())]), Some(CidMap::Identity), false, Vec::new()).unwrap();
        assert_eq!((face.y_extent(1), face.y_extent(2), face.y_extent(3)), (Some((-0.2, 0.7)), Some((0.0, 0.0)), Some((-0.05, 0.85))));
    }
    fn cff_pack_index(items: &[&[u8]]) -> Vec<u8> {
        let mut out = (items.len() as u16).to_be_bytes().to_vec();
        if items.is_empty() { return out; }
        out.push(2); let mut off = 1u16; out.extend_from_slice(&off.to_be_bytes());
        for it in items { off += it.len() as u16; out.extend_from_slice(&off.to_be_bytes()); }
        for it in items { out.extend_from_slice(it); }
        out
    }
    #[test]
    fn cff_type2_line_curve_hintmask_and_subr() {
        let sub0: &[u8] = &[247, 192, 7, 11]; // 300 vlineto return
        let cs1: &[u8] = &[248, 136, 139, 239, 1, 19, 0x80, 139, 39, 21, 32, 10, 139, 247, 92, 239, 239, 239, 89, 8, 14];
        let (hdr, name_i, str_i, gs_i, cs_i, ls_i) = (vec![1u8, 0, 4, 1], cff_pack_index(&[b"T"]), cff_pack_index(&[]), cff_pack_index(&[]), cff_pack_index(&[&[14], cs1]), cff_pack_index(&[sub0]));
        let (priv_d, cs_off) = (vec![141u8, 19], hdr.len() + name_i.len() + 24 + str_i.len() + gs_i.len());
        let mut top = vec![29]; top.extend_from_slice(&(cs_off as i32).to_be_bytes()); top.extend_from_slice(&[17, 29]);
        top.extend_from_slice(&(priv_d.len() as i32).to_be_bytes()); top.push(29); top.extend_from_slice(&((cs_off + cs_i.len()) as i32).to_be_bytes()); top.push(18);
        let face = CffFace::parse([hdr, name_i, cff_pack_index(&[&top]), str_i, gs_i, cs_i, priv_d, ls_i].concat(), Some(CidMap::Identity), Vec::new()).unwrap();
        assert_eq!((face.y_extent(0), face.y_extent(1)), (Some((0.0, 0.0)), Some((-0.1, 0.5))));
    }
    fn t1_encrypt(plain: &[u8], mut r: u16) -> Vec<u8> { plain.iter().map(|&p| { let c = p ^ (r >> 8) as u8; r = u16::from(c).wrapping_add(r).wrapping_mul(52845).wrapping_add(22719); c }).collect() }
    #[test]
    fn type1_eexec_hex_and_flex() {
        let (s0, s1, s2) = ([142u8, 139, 12, 16, 12, 17, 12, 17, 12, 33, 11], [139u8, 140, 12, 16, 11], [139u8, 141, 12, 16, 11]);
        let mut cs_a = vec![139, 248, 136, 13, 139, 139, 21, 140, 10];
        for (dx, dy) in [(0, 50), (10, 50), (10, 100), (10, -50), (10, -50), (10, -50), (10, -50)] { cs_a.extend_from_slice(&[(dx + 139) as u8, (dy + 139) as u8, 21, 141, 10]); }
        cs_a.extend_from_slice(&[189, 199, 139, 139, 10, 248, 36, 7, 14]);
        let mut body = b"dup /Private 8 dict dup begin /lenIV 0 def /Subrs 3 array\n".to_vec();
        for (i, sub) in [&s0[..], &s1[..], &s2[..]].iter().enumerate() { let e = t1_encrypt(sub, 4330); body.extend_from_slice(format!("dup {i} {} RD ", e.len()).as_bytes()); body.extend_from_slice(&e); body.extend_from_slice(b" NP\n"); }
        let enc_a = t1_encrypt(&cs_a, 4330);
        body.extend_from_slice(format!("ND /CharStrings 1 dict dup begin\n/A {} RD ", enc_a.len()).as_bytes()); body.extend_from_slice(&enc_a); body.extend_from_slice(b" ND\nend end\n");
        let eexec = t1_encrypt(&[&[0x11, 0x22, 0x33, 0x44][..], &body].concat(), 55665);
        let mut pfa = b"%!PS-AdobeFont-1.0\n/FontMatrix [0.001 0 0 0.001 0 0] def\n/Encoding 256 array dup 65 /A put def\ncurrentfile eexec\n".to_vec();
        for b in &eexec { pfa.extend_from_slice(format!("{b:02x}").as_bytes()); }
        let face = Type1Face::parse(&pfa, program::type1_names(&pfa)).unwrap();
        assert_eq!((face.gid(65), face.y_extent(65)), (1, Some((0.0, 0.4))));
    }
    #[test]
    fn type3_charproc_and_d1_fallback() {
        let doc = Document::load_mem(b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n").unwrap();
        let (mut procs, mut enc, mut font) = (Dictionary::new(), Dictionary::new(), Dictionary::new());
        procs.set(b"a".to_vec(), Object::Stream(Stream::new(Dictionary::new(), b"0 -100 500 600 re f".to_vec())));
        procs.set(b"b".to_vec(), Object::Stream(Stream::new(Dictionary::new(), b"500 0 0 -50 500 350 d1".to_vec())));
        procs.set(b"space".to_vec(), Object::Stream(Stream::new(Dictionary::new(), b"250 0 d0".to_vec())));
        enc.set(b"Differences".to_vec(), Object::Array(vec![Object::Integer(32), Object::Name(b"space".to_vec()), Object::Integer(97), Object::Name(b"a".to_vec()), Object::Name(b"b".to_vec())]));
        font.set(b"FontMatrix".to_vec(), Object::Array(vec![Object::Real(0.001), Object::Real(0.0), Object::Real(0.0), Object::Real(0.001), Object::Real(0.0), Object::Real(0.0)]));
        font.set(b"Encoding".to_vec(), Object::Dictionary(enc)); font.set(b"CharProcs".to_vec(), Object::Dictionary(procs));
        let face = Face::load(&doc, &font, "Type3").unwrap();
        let (ya, yb, ys) = (face.y_extent(97, None).unwrap(), face.y_extent(98, None).unwrap(), face.y_extent(32, None).unwrap());
        assert_eq!(face.gid(97), 97);
        assert!((ya.0 + 0.1).abs() < 1e-5 && (ya.1 - 0.5).abs() < 1e-5);
        assert!((yb.0 + 0.05).abs() < 1e-5 && (yb.1 - 0.35).abs() < 1e-5);
        assert_eq!(ys, (0.0, 0.0));
    }
    #[test]
    fn math_page_fixture_loads_outlines() {
        let doc = Document::load(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/math-page.pdf")).expect("load math-page.pdf");
        let (_, page_id) = doc.get_pages().into_iter().next().expect("first page");
        let trace = interp::Tracer::new(&doc).with_ink(true).page(page_id);
        let non_blank: Vec<_> = trace.glyphs.iter().filter(|g| !g.blank).collect();
        let with_ink = non_blank.iter().filter(|g| g.ink_y.is_some_and(|(y0, y1)| y1 > y0)).count();
        assert!(!non_blank.is_empty() && with_ink * 2 > non_blank.len(), "expected most non-blank glyphs to have outline y_extent, got {with_ink}/{}", non_blank.len());
    }
}
