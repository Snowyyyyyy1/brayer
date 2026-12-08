//! [INPUT]: depends on crate::pdf::object::{Dictionary, Object, ObjectId, PdfError}, crate::pdf::lexer::{Parser, is_delimiter, is_whitespace}, and crate::pdf::filter::decode
//! [OUTPUT]: provides Entry, XrefTable, load_xref, repair, and parse_objstm
//! [POS]: cross-reference loader, recovery scanner, and object-stream unpacker of src/pdf/; invoked by Document::load in mod.rs before decryption and object resolution
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::{BTreeMap, HashSet};

use crate::pdf::filter;
use crate::pdf::lexer::{Parser, is_delimiter, is_whitespace};
use crate::pdf::object::{Dictionary, Object, ObjectId, PdfError};

const HEADER_SCAN_LIMIT: usize = 1024;
const MAX_XREF_DEPTH: usize = 128;
/// Maximum valid PDF object number (matching MuPDF's `PDF_MAX_OBJECT_NUMBER`).
pub const PDF_MAX_OBJECT_NUMBER: u32 = 8_388_607;
const TRAILER_KEYS: &[&[u8]] = &[b"Root", b"Info", b"ID", b"Encrypt", b"Size"];

/// A single cross-reference table entry locating an indirect PDF object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Entry {
    Free,
    InFile { offset: usize, r#gen: u16 },
    InStream { stream: u32, index: u32 },
}

/// Merged cross-reference table, trailer dictionary, and file header metadata.
#[derive(Debug, Clone)]
pub struct XrefTable {
    pub entries: BTreeMap<u32, Entry>,
    pub trailer: Dictionary,
    pub header_offset: usize,
    pub version: String,
    /// True when the table was reconstructed via linear file scan (`repair`) rather than xref.
    pub repaired: bool,
}

struct XrefSection {
    entries: BTreeMap<u32, Entry>,
    trailer: Dictionary,
}

/// Loads the cross-reference table and trailer from raw PDF bytes, walking `/Prev` chains,
/// resolving hybrid `/XRefStm` streams, verifying all `InFile` object offsets, and falling back
/// to [`repair`] when the cross-reference structure is missing or corrupt.
pub fn load_xref(data: &[u8]) -> Result<XrefTable, PdfError> {
    let (header_offset, version) = detect_header(data);
    let mut partial_trailer: Option<Dictionary> = None;

    if let Some(startxref_raw) = find_startxref(data)
        && let Ok((mut entries, trailer)) = load_xref_chain(data, startxref_raw, header_offset)
    {
        if has_valid_root(&trailer) && verify_entries(data, &mut entries, header_offset) {
            return Ok(XrefTable { entries, trailer, header_offset, version, repaired: false });
        }
        partial_trailer = Some(trailer);
    }

    let mut repaired = repair(data)?;
    if let Some(partial) = partial_trailer {
        merge_trailer_keys(&mut repaired.trailer, &partial);
    }
    Ok(repaired)
}

/// Scans raw PDF bytes linearly from `header_offset` to rebuild an [`XrefTable`] without relying
/// on `startxref` or existing xref tables, skipping `stream ... endstream` payloads so embedded
/// bytes cannot masquerade as indirect object headers.
pub fn repair(data: &[u8]) -> Result<XrefTable, PdfError> {
    let (header_offset, version) = detect_header(data);
    let mut entries: BTreeMap<u32, Entry> = BTreeMap::new();
    let mut trailers: Vec<Dictionary> = Vec::new();
    let mut catalog_ref: Option<ObjectId> = None;

    let mut pos = header_offset;
    while pos < data.len() {
        let start_pos = pos;
        let b = data[pos];

        if is_whitespace(b) {
            pos += 1;
        } else if b == b'%' {
            pos = skip_line(data, pos);
        } else if starts_with_keyword(data, pos, b"trailer") {
            let mut p = Parser::new(data, pos + 7);
            p.skip_ws();
            if let Ok(Object::Dictionary(dict)) = p.parse_object() {
                trailers.push(dict);
                pos = p.pos().max(start_pos + 7);
            } else {
                pos += 7;
            }
        } else if starts_with_keyword(data, pos, b"stream") {
            let after_kw = pos + 6;
            pos = skip_stream_eol(data, after_kw)
                .map_or(after_kw, |s| find_endstream(data, s).unwrap_or(data.len()));
        } else if b.is_ascii_digit()
            && let Some((obj_num, gen_num, after_obj)) = match_obj_header(data, pos)
        {
            if obj_num <= PDF_MAX_OBJECT_NUMBER {
                entries.insert(obj_num, Entry::InFile { offset: pos, r#gen: gen_num });
            }
            pos = scan_object_body(data, after_obj, (obj_num, gen_num), &mut trailers, &mut catalog_ref)
                .max(after_obj);
        } else if is_delimiter(b) {
            pos += 1;
        } else {
            while pos < data.len() && !is_whitespace(data[pos]) && !is_delimiter(data[pos]) {
                pos += 1;
            }
        }

        if pos <= start_pos {
            pos = start_pos + 1;
        }
    }

    let mut trailer = Dictionary::new();
    for dict in trailers.iter().rev() {
        merge_trailer_keys(&mut trailer, dict);
    }
    if !has_valid_root(&trailer)
        && let Some(cat_id) = catalog_ref
    {
        trailer.set("Root", Object::Reference(cat_id));
    }
    if !trailer.has(b"Size") && !entries.is_empty() {
        let next_size = entries.keys().next_back().map_or(0u64, |&k| u64::from(k) + 1);
        trailer.set("Size", next_size as i64);
    }
    if entries.is_empty() && !has_valid_root(&trailer) {
        return Err(xref_err("repair failed: no indirect objects or catalog found"));
    }

    Ok(XrefTable { entries, trailer, header_offset, version, repaired: true })
}

/// Unpacks `n` compressed indirect objects from an already-decoded `/ObjStm` payload whose
/// object-number/offset header occupies `&decoded[..first]`.
pub fn parse_objstm(decoded: &[u8], n: usize, first: usize) -> Result<Vec<(u32, Object)>, PdfError> {
    if first > decoded.len() {
        return Err(xref_err(format!("ObjStm /First {first} exceeds decoded length {}", decoded.len())));
    }
    if n == 0 { return Ok(Vec::new()); }

    let mut hdr = Parser::new(&decoded[..first], 0);
    let mut pairs: Vec<(u32, usize)> = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        hdr.skip_ws();
        if hdr.is_eof() {
            if pairs.is_empty() { return Err(xref_err("ObjStm header truncated before first entry")); }
            break;
        }
        let obj_num = hdr.parse_object()?.as_int_lenient().and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| xref_err("invalid object number in ObjStm header"))?;
        hdr.skip_ws();
        let rel_offset = hdr.parse_object()?.as_int_lenient().and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| xref_err("invalid relative offset in ObjStm header"))?;
        pairs.push((obj_num, rel_offset));
    }

    let mut objects = Vec::with_capacity(pairs.len());
    for (obj_num, rel_offset) in pairs {
        let Some(abs) = first.checked_add(rel_offset).filter(|&o| o < decoded.len()) else { continue };
        let mut body = Parser::new(decoded, abs);
        body.skip_ws();
        if !body.is_eof() && let Ok(obj) = body.parse_object() {
            objects.push((obj_num, obj));
        }
    }
    Ok(objects)
}

// ============================================================================
// Header & startxref detection
// ============================================================================

fn detect_header(data: &[u8]) -> (usize, String) {
    const MARKER: &[u8] = b"%PDF-";
    let prefix = &data[..data.len().min(HEADER_SCAN_LIMIT)];
    let Some(idx) = prefix.windows(MARKER.len()).position(|w| w == MARKER) else {
        return (0, "1.4".to_string());
    };
    let after = &data[idx + MARKER.len()..];
    let ver_len = after.iter().take(8).take_while(|&&b| b.is_ascii_digit() || b == b'.').count();
    let ver = &after[..ver_len];
    let version = if ver.contains(&b'.')
        && ver.first().is_some_and(u8::is_ascii_digit)
        && ver.last().is_some_and(u8::is_ascii_digit)
    {
        String::from_utf8_lossy(ver).into_owned()
    } else {
        "1.4".to_string()
    };
    (idx, version)
}

fn find_startxref(data: &[u8]) -> Option<usize> {
    let len = data.len();
    let windows = [
        (len.saturating_sub(4096), len),
        (len.saturating_sub(65536), len.min(len.saturating_sub(4096).saturating_add(16))),
        (0, len.min(len.saturating_sub(65536).saturating_add(16))),
    ];
    for (lo, hi) in windows {
        if lo < hi && let Some(off) = find_startxref_in_range(data, lo, hi) {
            return Some(off);
        }
    }
    None
}

fn find_startxref_in_range(data: &[u8], lo: usize, hi: usize) -> Option<usize> {
    const NEEDLE: &[u8] = b"startxref";
    let mut search_hi = hi;
    while search_hi.saturating_sub(lo) >= NEEDLE.len() {
        let pos = lo + data[lo..search_hi].windows(NEEDLE.len()).rposition(|w| w == NEEDLE)?;
        search_hi = pos;
        let prev_ok = pos == 0 || is_whitespace(data[pos - 1]) || is_delimiter(data[pos - 1]);
        let after_kw = pos + NEEDLE.len();
        if !prev_ok || !data.get(after_kw).is_some_and(|&b| is_whitespace(b)) { continue; }
        let mut p = Parser::new(data, after_kw);
        p.skip_ws();
        if let Some(off) = parse_ascii_uint::<usize>(p.read_word()) { return Some(off); }
    }
    None
}

// ============================================================================
// XRef chain walking & section parsing
// ============================================================================

fn load_xref_chain(
    data: &[u8],
    startxref_raw: usize,
    header_offset: usize,
) -> Result<(BTreeMap<u32, Entry>, Dictionary), PdfError> {
    let mut entries: BTreeMap<u32, Entry> = BTreeMap::new();
    let mut merged_trailer: Option<Dictionary> = None;
    let mut visited: HashSet<usize> = HashSet::new();
    let mut current_raw = startxref_raw;

    for depth in 0..MAX_XREF_DEPTH {
        let Some(pos) = resolve_section_offset(data, current_raw, header_offset) else {
            if depth == 0 {
                return Err(xref_err(format!("startxref {current_raw} is not an xref section")));
            }
            break;
        };
        if !visited.insert(pos) {
            break;
        }
        let section = match parse_xref_section(data, pos, header_offset) {
            Ok(sec) => sec,
            Err(err) if depth == 0 => return Err(err),
            Err(_) => break,
        };
        // Newer section wins: only fill object numbers absent from newer revisions.
        for (obj_num, entry) in section.entries {
            entries.entry(obj_num).or_insert(entry);
        }
        let next_prev = section.trailer.get_int(b"Prev").and_then(|v| usize::try_from(v).ok());
        if let Some(target) = merged_trailer.as_mut() {
            merge_trailer_keys(target, &section.trailer);
        } else {
            merged_trailer = Some(section.trailer);
        }
        let Some(prev_off) = next_prev else { break };
        current_raw = prev_off;
    }

    let trailer = merged_trailer.ok_or_else(|| xref_err("no xref sections could be loaded"))?;
    Ok((entries, trailer))
}

fn resolve_section_offset(data: &[u8], raw_offset: usize, header_offset: usize) -> Option<usize> {
    let is_start = |off: usize| {
        if off >= data.len() { return false; }
        let mut p = Parser::new(data, off);
        p.skip_ws();
        starts_with_keyword(data, p.pos(), b"xref") || match_obj_header(data, p.pos()).is_some()
    };
    raw_offset.checked_add(header_offset).filter(|&o| is_start(o))
        .or_else(|| (header_offset > 0 && is_start(raw_offset)).then_some(raw_offset))
}

fn parse_xref_section(data: &[u8], pos: usize, header_offset: usize) -> Result<XrefSection, PdfError> {
    let mut p = Parser::new(data, pos);
    p.skip_ws();
    if starts_with_keyword(data, p.pos(), b"xref") {
        parse_classic_xref(data, p.pos(), header_offset)
    } else if match_obj_header(data, p.pos()).is_some() {
        parse_xref_stream(data, p.pos(), header_offset)
    } else {
        Err(xref_err(format!("expected 'xref' or xref stream at byte {pos}")))
    }
}

fn parse_classic_xref(data: &[u8], pos: usize, header_offset: usize) -> Result<XrefSection, PdfError> {
    let mut parser = Parser::new(data, pos);
    if parser.read_word() != b"xref" {
        return Err(xref_err(format!("expected 'xref' keyword at byte {pos}")));
    }

    let mut entries: BTreeMap<u32, Entry> = BTreeMap::new();
    let mut saw_trailer = false;

    loop {
        parser.skip_ws();
        if parser.is_eof() { break; }
        let saved = parser.pos();
        let first_word = parser.read_word();
        if first_word == b"trailer" {
            saw_trailer = true;
            break;
        }
        if first_word.is_empty() {
            if parser.peek_byte() == Some(b'<') {
                parser.set_pos(saved);
                saw_trailer = true;
                break;
            }
            return Err(xref_err(format!("unexpected token in classic xref at byte {saved}")));
        }

        let first_obj = parse_ascii_uint::<u32>(first_word)
            .ok_or_else(|| xref_err(format!("invalid xref subsection start at byte {saved}")))?;
        parser.skip_ws();
        let count = parse_ascii_uint::<u32>(parser.read_word())
            .ok_or_else(|| xref_err(format!("invalid xref subsection count at byte {}", parser.pos())))?;
        if (count as usize).saturating_mul(5) > data.len().saturating_sub(parser.pos()) {
            return Err(xref_err(format!("xref subsection count {count} exceeds file size")));
        }

        let mut obj_shift: u32 = 0;
        for i in 0..count {
            parser.skip_ws();
            let entry_start = parser.pos();
            let off_word = parser.read_word();
            if off_word == b"trailer" || (off_word.is_empty() && parser.peek_byte() == Some(b'<')) {
                parser.set_pos(entry_start);
                break;
            }
            let raw_offset = parse_ascii_u64(off_word)
                .ok_or_else(|| xref_err(format!("invalid xref offset at byte {entry_start}")))?;
            parser.skip_ws();
            let gen_num = parse_ascii_uint::<u32>(parser.read_word())
                .ok_or_else(|| xref_err(format!("invalid xref gen at byte {entry_start}")))?
                .min(u32::from(u16::MAX)) as u16;
            parser.skip_ws();
            let in_use = match parser.read_word() {
                b"n" | b"N" => true,
                b"f" | b"F" => false,
                _ => return Err(xref_err(format!("invalid xref flag at byte {entry_start}"))),
            };

            // Real-world off-by-one quirk: `0 N` starting with an in-use entry at offset > 0.
            if i == 0 && first_obj == 0 && in_use && raw_offset > 0 {
                obj_shift = 1;
            }
            let obj_num = first_obj.checked_add(obj_shift).and_then(|v| v.checked_add(i))
                .ok_or_else(|| xref_err("xref object number overflow"))?;
            if obj_num > PDF_MAX_OBJECT_NUMBER {
                return Err(xref_err(format!("xref object number {obj_num} exceeds limit")));
            }

            // Treat offset-0 in-use entries as Free (matching MuPDF's `pdf_load_xref`).
            if in_use && raw_offset > 0 {
                let offset = usize::try_from(raw_offset).ok()
                    .and_then(|v| v.checked_add(header_offset))
                    .ok_or_else(|| xref_err("xref entry offset overflow"))?;
                entries.insert(obj_num, Entry::InFile { offset, r#gen: gen_num });
            } else {
                entries.insert(obj_num, Entry::Free);
            }
        }
    }

    if !saw_trailer {
        return Err(xref_err("missing trailer after classic xref table"));
    }
    parser.skip_ws();
    let Object::Dictionary(mut trailer) = parser.parse_object()? else {
        return Err(xref_err("trailer after classic xref is not a dictionary"));
    };

    // Hybrid-reference PDF (ISO 32000-1 §7.5.8.4): merge /XRefStm within the same revision.
    if let Some(stm_raw) = trailer.get_int(b"XRefStm").and_then(|v| usize::try_from(v).ok())
        && let Some(stm_pos) = resolve_section_offset(data, stm_raw, header_offset)
        && let Ok(stm) = parse_xref_stream(data, stm_pos, header_offset)
    {
        for (obj_num, stm_entry) in stm.entries {
            match entries.get(&obj_num) {
                None => { entries.insert(obj_num, stm_entry); }
                Some(Entry::Free) if !matches!(stm_entry, Entry::Free) => {
                    entries.insert(obj_num, stm_entry);
                }
                _ => {}
            }
        }
        merge_trailer_keys(&mut trailer, &stm.trailer);
    }

    Ok(XrefSection { entries, trailer })
}

fn parse_xref_stream(data: &[u8], pos: usize, header_offset: usize) -> Result<XrefSection, PdfError> {
    let mut parser = Parser::new(data, pos);
    let (_id, obj) = parser.parse_indirect(&|_| None)?;
    let Object::Stream(stream) = obj else {
        return Err(xref_err(format!("object at byte {pos} is not an XRef stream")));
    };
    if let Ok(type_obj) = stream.dict.get(b"Type") {
        if type_obj.as_name().ok() != Some(b"XRef") {
            return Err(xref_err(format!("stream at byte {pos} lacks /Type /XRef")));
        }
    } else if !stream.dict.has(b"W") {
        return Err(xref_err(format!("stream at byte {pos} lacks /Type /XRef and /W")));
    }

    let (decoded, _warn) = filter::decode(&stream.dict, &stream.content)?;
    let w_arr = stream.dict.get(b"W")?.as_array()?;
    if w_arr.len() != 3 { return Err(xref_err("XRef stream /W must have 3 elements")); }
    let mut w = [0usize; 3];
    for (slot, item) in w.iter_mut().zip(w_arr.iter()) {
        let val = item.as_int_lenient().ok_or_else(|| xref_err("non-integer in XRef /W"))?;
        if !(0..=8).contains(&val) {
            return Err(xref_err(format!("XRef /W width {val} out of range 0..=8")));
        }
        *slot = val as usize;
    }
    let row_len = w[0] + w[1] + w[2];
    if row_len == 0 { return Err(xref_err("XRef stream /W widths sum to zero")); }

    let index_pairs = parse_xref_index(&stream.dict)?;
    let mut entries: BTreeMap<u32, Entry> = BTreeMap::new();
    let mut cursor = 0usize;

    'outer: for (start, count) in index_pairs {
        for i in 0..count {
            let Some(next) = cursor.checked_add(row_len).filter(|&c| c <= decoded.len()) else { break 'outer };
            let f1 = if w[0] == 0 { 1 } else { read_be_u64(&decoded[cursor..cursor + w[0]]) };
            let f2 = read_be_u64(&decoded[cursor + w[0]..cursor + w[0] + w[1]]);
            let f3 = read_be_u64(&decoded[cursor + w[0] + w[1]..next]);
            cursor = next;

            let Some(obj_num) = start.checked_add(i).filter(|&n| n <= PDF_MAX_OBJECT_NUMBER) else { break 'outer };
            let entry = match f1 {
                0 => Entry::Free,
                1 if f2 == 0 => Entry::Free,
                1 => {
                    let offset = usize::try_from(f2).ok()
                        .and_then(|v| v.checked_add(header_offset))
                        .ok_or_else(|| xref_err("XRef stream offset overflow"))?;
                    Entry::InFile { offset, r#gen: u16::try_from(f3).unwrap_or(u16::MAX) }
                }
                2 => Entry::InStream {
                    stream: u32::try_from(f2).map_err(|_| xref_err("XRef /ObjStm id overflow"))?,
                    index: u32::try_from(f3).map_err(|_| xref_err("XRef /ObjStm index overflow"))?,
                },
                _ => Entry::Free,
            };
            entries.insert(obj_num, entry);
        }
    }
    Ok(XrefSection { entries, trailer: stream.dict })
}

fn parse_xref_index(dict: &Dictionary) -> Result<Vec<(u32, u32)>, PdfError> {
    if let Ok(index_obj) = dict.get(b"Index") {
        let arr = index_obj.as_array()?;
        if arr.len() % 2 != 0 { return Err(xref_err("XRef /Index must have even length")); }
        return arr.chunks_exact(2).map(|c| {
            let start = c[0].as_int_lenient().and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| xref_err("invalid start in XRef /Index"))?;
            let count = c[1].as_int_lenient().and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| xref_err("invalid count in XRef /Index"))?;
            Ok((start, count))
        }).collect();
    }
    let size = dict.get_int(b"Size").and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| xref_err("XRef stream missing valid /Size"))?;
    Ok(vec![(0, size)])
}

// ============================================================================
// Offset verification & repair helpers
// ============================================================================

fn verify_entries(data: &[u8], entries: &mut BTreeMap<u32, Entry>, header_offset: usize) -> bool {
    let valid = |off: usize, obj_num: u32| {
        if off >= data.len() { return false; }
        let mut p = Parser::new(data, off);
        p.skip_ws();
        match_obj_header(data, p.pos()).is_some_and(|(num, _, _)| num == obj_num)
    };
    for (&obj_num, entry) in entries.iter_mut() {
        let Entry::InFile { offset, .. } = entry else { continue };
        if valid(*offset, obj_num) {
            continue;
        }
        if header_offset > 0
            && let Some(raw) = offset.checked_sub(header_offset)
            && valid(raw, obj_num)
        {
            *offset = raw;
            continue;
        }
        return false;
    }
    true
}

fn scan_object_body(
    data: &[u8],
    after_obj: usize,
    id: ObjectId,
    trailers: &mut Vec<Dictionary>,
    catalog_ref: &mut Option<ObjectId>,
) -> usize {
    let mut p = Parser::new(data, after_obj);
    p.skip_ws();
    let mut inspect = |d: &Dictionary| match d.get(b"Type").and_then(Object::as_name).ok() {
        Some(b"Catalog") => *catalog_ref = Some(id),
        Some(b"XRef") => trailers.push(d.clone()),
        _ => {}
    };
    match p.parse_object() {
        Ok(Object::Dictionary(dict)) => {
            inspect(&dict);
            p.skip_ws();
            if starts_with_keyword(data, p.pos(), b"stream") {
                let start = skip_stream_eol(data, p.pos() + 6).unwrap_or(p.pos() + 6);
                p.set_pos(skip_stream_payload(data, start, &dict));
                p.skip_ws();
            }
        }
        Ok(Object::Stream(stream)) => {
            inspect(&stream.dict);
            p.skip_ws();
        }
        Ok(_) => p.skip_ws(),
        Err(_) => return after_obj,
    }
    if starts_with_keyword(data, p.pos(), b"endobj") { p.pos() + 6 } else { p.pos() }
}

fn skip_stream_payload(data: &[u8], stream_start: usize, dict: &Dictionary) -> usize {
    if let Some(len) = dict.get_int(b"Length").and_then(|v| usize::try_from(v).ok())
        && let Some(end_pos) = stream_start.checked_add(len).filter(|&e| e <= data.len())
    {
        let mut check = Parser::new(data, end_pos);
        check.skip_ws();
        if starts_with_keyword(data, check.pos(), b"endstream") {
            return check.pos() + 9;
        }
    }
    find_endstream(data, stream_start).unwrap_or(data.len())
}

fn skip_stream_eol(data: &[u8], mut cur: usize) -> Option<usize> {
    while cur < data.len() && data[cur] == b' ' {
        cur += 1;
    }
    if data.get(cur..cur + 2) == Some(b"\r\n") { Some(cur + 2) }
    else if matches!(data.get(cur), Some(b'\n' | b'\r')) { Some(cur + 1) }
    else { None }
}

fn find_endstream(data: &[u8], mut cur: usize) -> Option<usize> {
    const NEEDLE: &[u8] = b"endstream";
    while cur + NEEDLE.len() <= data.len() {
        let hit = cur + data[cur..].windows(NEEDLE.len()).position(|w| w == NEEDLE)?;
        let after = hit + NEEDLE.len();
        if data.get(after).is_none_or(|&b| is_whitespace(b) || is_delimiter(b)) {
            return Some(after);
        }
        cur = hit + 1;
    }
    None
}

// ============================================================================
// Low-level token & byte helpers
// ============================================================================

fn match_obj_header(data: &[u8], pos: usize) -> Option<(u32, u16, usize)> {
    if !data.get(pos).is_some_and(u8::is_ascii_digit) { return None; }
    let mut p = Parser::new(data, pos);
    let obj_num = parse_ascii_uint::<u32>(p.read_word())?;
    let ws1 = p.pos();
    p.skip_ws();
    if p.pos() == ws1 { return None; }
    let gen_num = parse_ascii_uint::<u16>(p.read_word())?;
    let ws2 = p.pos();
    p.skip_ws();
    if p.pos() == ws2 || !starts_with_keyword(data, p.pos(), b"obj") { return None; }
    Some((obj_num, gen_num, p.pos() + 3))
}

fn merge_trailer_keys(target: &mut Dictionary, source: &Dictionary) {
    for &key in TRAILER_KEYS {
        if target.get(key).map_or(true, Object::is_null)
            && let Ok(val) = source.get(key)
            && !val.is_null()
        {
            target.set(key, val.clone());
        }
    }
}

fn has_valid_root(trailer: &Dictionary) -> bool {
    matches!(trailer.get(b"Root"), Ok(Object::Reference(_)))
}

fn starts_with_keyword(data: &[u8], pos: usize, kw: &[u8]) -> bool {
    let Some(end) = pos.checked_add(kw.len()) else { return false };
    data.get(pos..end) == Some(kw) && data.get(end).is_none_or(|&b| is_whitespace(b) || is_delimiter(b))
}

fn skip_line(data: &[u8], mut pos: usize) -> usize {
    while pos < data.len() && data[pos] != b'\n' && data[pos] != b'\r' { pos += 1; }
    if data.get(pos..pos + 2) == Some(b"\r\n") { pos + 2 } else { (pos + 1).min(data.len()) }
}

fn read_be_u64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0u64, |acc, &b| (acc << 8) | u64::from(b))
}

fn parse_ascii_u64(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) { return None; }
    bytes.iter().try_fold(0u64, |acc, &b| acc.checked_mul(10)?.checked_add(u64::from(b - b'0')))
}

fn parse_ascii_uint<T: TryFrom<u64>>(bytes: &[u8]) -> Option<T> {
    parse_ascii_u64(bytes).and_then(|v| T::try_from(v).ok())
}

fn xref_err(msg: impl Into<String>) -> PdfError { PdfError::XRef(msg.into()) }

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{Compression, write::ZlibEncoder};
    use std::io::Write;

    fn push_obj(out: &mut Vec<u8>, id: u32, body: &str) -> usize {
        let off = out.len();
        out.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
        off
    }

    fn push_xref_stm(out: &mut Vec<u8>, id: u32, extra: &str, payload: &[u8]) -> usize {
        let off = out.len();
        out.extend_from_slice(
            format!("{id} 0 obj\n<< /Type /XRef {extra} /Length {} >>\nstream\n", payload.len()).as_bytes(),
        );
        out.extend_from_slice(payload);
        out.extend_from_slice(b"\nendstream\nendobj\n");
        off
    }

    #[test]
    fn classic_xref_and_header_offset() {
        let mut pdf = b"JUNK_PREFIX!%PDF-1.7\n".to_vec();
        let hdr = 12usize;
        let off1 = push_obj(&mut pdf, 1, "<< /Type /Catalog /Pages 2 0 R >>") - hdr;
        let off2 = push_obj(&mut pdf, 2, "<< /Type /Pages /Count 0 /Kids [] >>") - hdr;
        let xref_rel = pdf.len() - hdr;
        pdf.extend_from_slice(
            format!("xref\n0 3\n0000000000 65535 f \n{off1:010} 00000 n \n{off2:010} 00000 n \ntrailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref_rel}\n%%EOF\n").as_bytes(),
        );

        let table = load_xref(&pdf).expect("classic xref should load");
        assert_eq!((table.header_offset, table.version.as_str()), (hdr, "1.7"));
        assert_eq!(table.entries.get(&0), Some(&Entry::Free));
        assert_eq!(table.entries.get(&1), Some(&Entry::InFile { offset: off1 + hdr, r#gen: 0 }));
        assert_eq!(table.entries.get(&2), Some(&Entry::InFile { offset: off2 + hdr, r#gen: 0 }));
        assert_eq!(table.trailer.get(b"Root").unwrap(), &Object::Reference((1, 0)));
    }

    #[test]
    fn classic_xref_off_by_one_zero_subsection() {
        let mut out = b"%PDF-1.4\n".to_vec();
        let off1 = push_obj(&mut out, 1, "<< /Type /Catalog /Pages 2 0 R >>");
        let off2 = push_obj(&mut out, 2, "<< /Type /Pages /Count 0 /Kids [] >>");
        let xref = out.len();
        out.extend_from_slice(
            format!("xref\n0 2\n{off1:010} 00000 n \n{off2:010} 00000 n \ntrailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        let table = load_xref(&out).expect("off-by-one xref should shift to 1..=2");
        assert_eq!(table.entries.get(&1), Some(&Entry::InFile { offset: off1, r#gen: 0 }));
        assert_eq!(table.entries.get(&2), Some(&Entry::InFile { offset: off2, r#gen: 0 }));
    }

    #[test]
    fn xref_stream_w_1_2_1_and_w_0_2_0() {
        let mut out = b"%PDF-1.5\n".to_vec();
        let off1 = push_obj(&mut out, 1, "<< /Type /Catalog /Pages 2 0 R >>");
        let mut raw = vec![0, 0, 0, 255, 1];
        raw.extend_from_slice(&(off1 as u16).to_be_bytes());
        raw.extend_from_slice(&[0, 2, 0, 4, 3]);
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&raw).unwrap();
        let compressed = enc.finish().unwrap();
        let xref = push_xref_stm(&mut out, 3, "/Size 3 /W [1 2 1] /Root 1 0 R /Filter /FlateDecode", &compressed);
        out.extend_from_slice(format!("startxref\n{xref}\n%%EOF\n").as_bytes());

        let table = load_xref(&out).expect("Flate XRef stream should load");
        assert_eq!(table.entries.get(&0), Some(&Entry::Free));
        assert_eq!(table.entries.get(&1), Some(&Entry::InFile { offset: off1, r#gen: 0 }));
        assert_eq!(table.entries.get(&2), Some(&Entry::InStream { stream: 4, index: 3 }));

        let mut out2 = b"%PDF-1.6\n".to_vec();
        let off_a = push_obj(&mut out2, 1, "<< /Type /Catalog >>");
        let xref2 = push_xref_stm(&mut out2, 2, "/Size 2 /Index [1 1] /W [0 2 0] /Root 1 0 R", &(off_a as u16).to_be_bytes());
        out2.extend_from_slice(format!("startxref\n{xref2}\n%%EOF\n").as_bytes());
        let table2 = load_xref(&out2).expect("W [0 2 0] XRef stream should load");
        assert_eq!(table2.entries.get(&1), Some(&Entry::InFile { offset: off_a, r#gen: 0 }));
    }

    #[test]
    fn hybrid_xrefstm_overrides_free_but_keeps_in_file() {
        let mut out = b"%PDF-1.5\n".to_vec();
        let off1 = push_obj(&mut out, 1, "<< /Type /Catalog /Pages 2 0 R >>");
        let stm_off = push_xref_stm(&mut out, 3, "/Size 4 /Index [1 2] /W [1 2 1]", &[2, 0, 9, 0, 2, 0, 9, 1]);
        let xref = out.len();
        out.extend_from_slice(
            format!("xref\n0 3\n0000000000 65535 f \n{off1:010} 00000 n \n0000000000 65535 f \ntrailer\n<< /Size 4 /Root 1 0 R /XRefStm {stm_off} >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        let table = load_xref(&out).expect("hybrid xref should load");
        assert_eq!(table.entries.get(&1), Some(&Entry::InFile { offset: off1, r#gen: 0 }));
        assert_eq!(table.entries.get(&2), Some(&Entry::InStream { stream: 9, index: 1 }));
    }

    #[test]
    fn prev_incremental_update_garbage_and_cycle() {
        let mut out = b"%PDF-1.4\n".to_vec();
        let off1 = push_obj(&mut out, 1, "<< /Type /Catalog /Pages 2 0 R >>");
        let off2_old = push_obj(&mut out, 2, "<< /Type /Pages /Count 0 >>");
        let off3_old = push_obj(&mut out, 3, "<< /Title (Old) >>");
        let xref1 = out.len();
        out.extend_from_slice(
            format!("xref\n0 4\n0000000000 65535 f \n{off1:010} 00000 n \n{off2_old:010} 00000 n \n{off3_old:010} 00000 n \ntrailer\n<< /Size 4 /Root 1 0 R /Info 3 0 R /Prev 999999 >>\nstartxref\n{xref1}\n%%EOF\n").as_bytes(),
        );
        let off2_new = push_obj(&mut out, 2, "<< /Type /Pages /Count 1 >>");
        let xref2 = out.len();
        out.extend_from_slice(
            format!("xref\n2 2\n{off2_new:010} 00000 n \n0000000000 65535 f \ntrailer\n<< /Size 4 /Prev {xref1} >>\nstartxref\n{xref2}\n%%EOF\n").as_bytes(),
        );

        let table = load_xref(&out).expect("incremental xref with garbage older /Prev should load");
        assert_eq!(table.entries.get(&1), Some(&Entry::InFile { offset: off1, r#gen: 0 }));
        assert_eq!(table.entries.get(&2), Some(&Entry::InFile { offset: off2_new, r#gen: 0 }));
        assert_eq!(table.entries.get(&3), Some(&Entry::Free));
        assert_eq!(table.trailer.get(b"Root").unwrap(), &Object::Reference((1, 0)));
        assert_eq!(table.trailer.get(b"Info").unwrap(), &Object::Reference((3, 0)));

        let mut cyc = b"%PDF-1.4\n".to_vec();
        let c1 = push_obj(&mut cyc, 1, "<< /Type /Catalog >>");
        let cx = cyc.len();
        cyc.extend_from_slice(
            format!("xref\n0 2\n0000000000 65535 f \n{c1:010} 00000 n \ntrailer\n<< /Size 2 /Root 1 0 R /Prev {cx} >>\nstartxref\n{cx}\n%%EOF\n").as_bytes(),
        );
        assert_eq!(load_xref(&cyc).unwrap().entries.get(&1), Some(&Entry::InFile { offset: c1, r#gen: 0 }));
    }

    #[test]
    fn damaged_xref_triggers_repair_ignoring_fake_stream_objects_and_synthesizing_root() {
        let fake = b"1 0 obj\n<< /Type /Catalog /Fake true >>\nendobj\n";
        let mut out = b"%PDF-1.7\n".to_vec();
        let off1 = out.len();
        out.extend_from_slice(format!("1 0 obj\n<< /Length {} >>\nstream\n", fake.len()).as_bytes());
        out.extend_from_slice(fake);
        out.extend_from_slice(b"\nendstream\nendobj\n");
        let off2 = push_obj(&mut out, 2, "<< /Type /Catalog /Pages 3 0 R >>");
        out.extend_from_slice(b"startxref\n123456\n%%EOF\n");

        let table = load_xref(&out).expect("damaged xref should fall back to repair");
        assert_eq!(table.entries.get(&1), Some(&Entry::InFile { offset: off1, r#gen: 0 }));
        assert_eq!(table.entries.get(&2), Some(&Entry::InFile { offset: off2, r#gen: 0 }));
        assert_eq!(table.trailer.get(b"Root").unwrap(), &Object::Reference((2, 0)));
    }

    #[test]
    fn parse_objstm_normal_and_edge_cases() {
        let body = b"<< /Key /Value >> [1 2 3] 42";
        let off_arr = body.iter().position(|&b| b == b'[').unwrap();
        let off_int = body.iter().position(|&b| b == b'4').unwrap();
        let header = format!("10 0 11 {off_arr} 12 {off_int} ");
        let first = header.len();
        let mut decoded = header.into_bytes();
        decoded.extend_from_slice(body);

        let items = parse_objstm(&decoded, 3, first).expect("ObjStm should parse");
        assert_eq!(items.len(), 3);
        assert_eq!(items[0].0, 10);
        assert_eq!(items[0].1.as_dict().unwrap().get(b"Key").unwrap().as_name().unwrap(), b"Value");
        assert_eq!(items[1].0, 11);
        assert_eq!(items[1].1.as_array().unwrap().len(), 3);
        assert_eq!(items[2], (12, Object::Integer(42)));

        assert!(parse_objstm(&decoded, 1, decoded.len() + 1).is_err());
        assert_eq!(parse_objstm(b"10 0 11 999 42", 2, 12).unwrap(), vec![(10, Object::Integer(42))]);
    }
}
