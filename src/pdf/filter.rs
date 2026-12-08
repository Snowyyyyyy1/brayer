//! [INPUT]: depends on flate2 (Decompress, FlushDecompress, Status, ZlibEncoder, Compression) and crate::pdf::object::{Dictionary, Object, PdfError}
//! [OUTPUT]: provides MAX_DECODED_BYTES, decode, and encode_flate
//! [POS]: stream decompression and compression pipeline of src/pdf/; called by Stream::decompressed_content, xref/objstm parsing, and writer
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::borrow::Cow;
use std::io::Write;

use flate2::write::ZlibEncoder;
use flate2::{Compression, Decompress, FlushDecompress, Status};

use crate::pdf::object::{Dictionary, Object, PdfError};

/// Maximum decoded stream size (256 MiB) to guard against decompression bombs.
pub const MAX_DECODED_BYTES: usize = 256 * 1024 * 1024;

// --- Public API ---

/// Decodes `data` through the `/Filter` and `/DecodeParms` (or legacy `/DP`) pipeline in `dict`.
/// Returns `(decoded_bytes, had_warning)` where `had_warning` signals recoverable stream quirks
/// such as partial Flate recovery, raw deflate fallback, missing EOD markers, or truncated rows.
pub fn decode(dict: &Dictionary, data: &[u8]) -> Result<(Vec<u8>, bool), PdfError> {
    let filter_obj = match dict.get(b"Filter") {
        Ok(obj) if !obj.is_null() => obj,
        _ => return Ok((data.to_vec(), false)),
    };
    let parms_obj = dict
        .get(b"DecodeParms")
        .or_else(|_| dict.get(b"DP"))
        .ok()
        .filter(|o| !o.is_null());

    let pipeline = collect_pipeline(filter_obj, parms_obj)?;
    if pipeline.is_empty() {
        return Ok((data.to_vec(), false));
    }

    let mut current: Cow<'_, [u8]> = Cow::Borrowed(data);
    let mut had_warning = false;
    for (filter_name, parms) in pipeline {
        let (next, warn) = apply_filter(filter_name, parms, &current)?;
        had_warning |= warn;
        current = Cow::Owned(next);
    }
    Ok((current.into_owned(), had_warning))
}

/// Compresses `data` with standard zlib framing (`FlateDecode`) at default compression level.
pub fn encode_flate(data: &[u8]) -> Result<Vec<u8>, PdfError> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data)?;
    Ok(encoder.finish()?)
}

// --- Pipeline Resolution & Shared Helpers ---

fn collect_pipeline<'a>(
    filter_obj: &'a Object,
    parms_obj: Option<&'a Object>,
) -> Result<Vec<(&'a [u8], Option<&'a Dictionary>)>, PdfError> {
    match filter_obj {
        Object::Name(name) => {
            let parms = match parms_obj {
                Some(Object::Dictionary(d)) => Some(d),
                Some(Object::Array(arr)) => arr.first().and_then(|o| o.as_dict().ok()),
                _ => None,
            };
            Ok(vec![(name.as_slice(), parms)])
        }
        Object::Array(arr) => {
            let mut stages = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                match item {
                    Object::Null => continue,
                    Object::Name(name) => {
                        let parms = match parms_obj {
                            Some(Object::Array(p)) => p.get(i).and_then(|o| o.as_dict().ok()),
                            Some(Object::Dictionary(d)) if i == 0 => Some(d),
                            _ => None,
                        };
                        stages.push((name.as_slice(), parms));
                    }
                    _ => return Err(PdfError::Filter("invalid /Filter array element".into())),
                }
            }
            Ok(stages)
        }
        _ => Err(PdfError::Filter("invalid /Filter entry (expected Name or Array)".into())),
    }
}

fn apply_filter(
    name: &[u8],
    parms: Option<&Dictionary>,
    data: &[u8],
) -> Result<(Vec<u8>, bool), PdfError> {
    match name {
        b"FlateDecode" | b"Fl" => {
            let (decoded, w1) = decode_flate(data)?;
            let (out, w2) = apply_predictor(decoded, parms)?;
            Ok((out, w1 || w2))
        }
        b"LZWDecode" | b"LZW" => {
            let early_change = parms.and_then(|d| d.get_int(b"EarlyChange")).unwrap_or(1) != 0;
            let (decoded, w1) = decode_lzw(data, early_change)?;
            let (out, w2) = apply_predictor(decoded, parms)?;
            Ok((out, w1 || w2))
        }
        b"ASCII85Decode" | b"A85" => decode_ascii85(data),
        b"ASCIIHexDecode" | b"AHx" => decode_ascii_hex(data),
        b"RunLengthDecode" | b"RL" => decode_run_length(data),
        b"Crypt" => Ok((data.to_vec(), false)),
        other => Err(PdfError::Filter(format!(
            "unsupported filter: {}",
            String::from_utf8_lossy(other)
        ))),
    }
}

fn is_pdf_whitespace(b: u8) -> bool {
    matches!(b, 0x00 | 0x09 | 0x0A | 0x0C | 0x0D | 0x20)
}

fn skip_leading_whitespace(data: &[u8]) -> &[u8] {
    let start = data.iter().position(|&b| !is_pdf_whitespace(b)).unwrap_or(data.len());
    &data[start..]
}

fn check_limit(cur_len: usize, add: usize, filter: &str) -> Result<(), PdfError> {
    if cur_len.saturating_add(add) > MAX_DECODED_BYTES {
        return Err(PdfError::Filter(format!("{filter} output exceeds MAX_DECODED_BYTES")));
    }
    Ok(())
}

// --- FlateDecode ---

enum DecompressOutcome {
    Ok(Vec<u8>),
    Partial { data: Vec<u8>, err: String },
    LimitExceeded,
}

/// Decompresses via `flate2::Decompress` so bytes decoded before a bad Adler32 checksum or
/// mid-stream truncation are preserved even inside a single buffer fill.
fn decompress_limited(data: &[u8], zlib_header: bool) -> DecompressOutcome {
    let mut dec = Decompress::new(zlib_header);
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];

    loop {
        let in_pos = (dec.total_in() as usize).min(data.len());
        let before_out = dec.total_out();
        let input = &data[in_pos..];
        let flush = if input.is_empty() { FlushDecompress::Finish } else { FlushDecompress::None };
        let res = dec.decompress(input, &mut buf, flush);
        let produced = ((dec.total_out() - before_out) as usize).min(buf.len());
        let consumed = (dec.total_in() as usize).saturating_sub(in_pos);

        if produced > 0 {
            if out.len().saturating_add(produced) > MAX_DECODED_BYTES {
                return DecompressOutcome::LimitExceeded;
            }
            out.extend_from_slice(&buf[..produced]);
        }

        match res {
            Ok(Status::StreamEnd) => return DecompressOutcome::Ok(out),
            Ok(Status::Ok) | Ok(Status::BufError) if consumed == 0 && produced == 0 => {
                return DecompressOutcome::Partial {
                    data: out,
                    err: "unexpected end of flate stream".into(),
                };
            }
            Ok(Status::Ok) | Ok(Status::BufError) => {}
            Err(err) => return DecompressOutcome::Partial { data: out, err: err.to_string() },
        }
    }
}

fn decode_flate(data: &[u8]) -> Result<(Vec<u8>, bool), PdfError> {
    if data.is_empty() {
        return Ok((Vec::new(), false));
    }

    let trimmed = skip_leading_whitespace(data);
    let ws_slice = if trimmed.len() < data.len() { trimmed } else { &[] };
    // Try: (1) standard zlib, (2) zlib after leading ws, (3) raw deflate, (4) raw after ws.
    let attempts = [(data, true, false), (ws_slice, true, true), (data, false, true), (ws_slice, false, true)];
    let mut first_err: Option<String> = None;
    for (candidate, zlib_header, force_warn) in attempts {
        if candidate.is_empty() { continue; }
        match decompress_limited(candidate, zlib_header) {
            DecompressOutcome::Ok(out) => return Ok((out, force_warn)),
            DecompressOutcome::LimitExceeded => {
                return Err(PdfError::Filter("FlateDecode output exceeds MAX_DECODED_BYTES".into()));
            }
            DecompressOutcome::Partial { data: out, .. } if !out.is_empty() => return Ok((out, true)),
            DecompressOutcome::Partial { err, .. } => { first_err.get_or_insert(err); }
        }
    }
    Err(PdfError::Filter(format!("FlateDecode failed: {}", first_err.unwrap_or_else(|| "invalid stream".into()))))
}

// --- LZWDecode (ISO 32000-1 Section 7.4.4) ---

struct MsbBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bits_in_buf: u8,
}

impl<'a> MsbBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, byte_pos: 0, bit_buf: 0, bits_in_buf: 0 }
    }

    fn read_bits(&mut self, width: u8) -> Option<u16> {
        while self.bits_in_buf < width {
            let byte = *self.data.get(self.byte_pos)?;
            self.byte_pos += 1;
            self.bit_buf = (self.bit_buf << 8) | u32::from(byte);
            self.bits_in_buf += 8;
        }
        self.bits_in_buf -= width;
        Some(((self.bit_buf >> self.bits_in_buf) & ((1u32 << width) - 1)) as u16)
    }
}

fn decode_lzw(data: &[u8], early_change: bool) -> Result<(Vec<u8>, bool), PdfError> {
    const CLEAR_CODE: u16 = 256;
    const EOD_CODE: u16 = 257;
    const FIRST_CODE: u16 = 258;
    const MAX_TABLE: u16 = 4096;

    if data.is_empty() {
        return Ok((Vec::new(), false));
    }

    let early = u16::from(early_change);
    let mut reader = MsbBitReader::new(data);
    let mut table = vec![(0u16, 0u8); usize::from(MAX_TABLE)];
    let mut scratch = Vec::with_capacity(256);
    let mut out = Vec::new();
    let (mut code_width, mut next_code) = (9u8, FIRST_CODE);
    let mut prev_code: Option<u16> = None;
    let mut found_eod = false;

    while let Some(code) = reader.read_bits(code_width) {
        if code == CLEAR_CODE {
            code_width = 9;
            next_code = FIRST_CODE;
            prev_code = None;
            continue;
        }
        if code == EOD_CODE {
            found_eod = true;
            break;
        }

        let first_byte = if code < CLEAR_CODE {
            check_limit(out.len(), 1, "LZWDecode")?;
            out.push(code as u8);
            code as u8
        } else if code < next_code {
            reconstruct_lzw(&table, code, &mut scratch);
            check_limit(out.len(), scratch.len(), "LZWDecode")?;
            out.extend_from_slice(&scratch);
            scratch[0]
        } else if code == next_code {
            let prev = prev_code
                .ok_or_else(|| PdfError::Filter("LZWDecode: KwKwK code without prev".into()))?;
            reconstruct_lzw(&table, prev, &mut scratch);
            let first = scratch[0];
            scratch.push(first);
            check_limit(out.len(), scratch.len(), "LZWDecode")?;
            out.extend_from_slice(&scratch);
            first
        } else {
            return Err(PdfError::Filter(format!("LZWDecode: invalid code {code} >= {next_code}")));
        };

        if let Some(prev) = prev_code {
            if next_code < MAX_TABLE {
                table[usize::from(next_code)] = (prev, first_byte);
                next_code += 1;
                if code_width < 12 && next_code == (1u16 << code_width) - early {
                    code_width += 1;
                }
            }
        }
        prev_code = Some(code);
    }

    Ok((out, !found_eod))
}

fn reconstruct_lzw(table: &[(u16, u8)], mut cur: u16, scratch: &mut Vec<u8>) {
    scratch.clear();
    while cur >= 258 {
        let (prefix, suffix) = table[usize::from(cur)];
        scratch.push(suffix);
        cur = prefix;
    }
    scratch.push(cur as u8);
    scratch.reverse();
}

// --- ASCII85Decode (ISO 32000-1 Section 7.4.3) ---

fn decode_ascii85(data: &[u8]) -> Result<(Vec<u8>, bool), PdfError> {
    let trimmed = skip_leading_whitespace(data);
    if trimmed.is_empty() {
        return Ok((Vec::new(), false));
    }
    let bytes = trimmed.strip_prefix(b"<~").unwrap_or(trimmed);

    let mut out = Vec::new();
    let (mut acc, mut count, mut i) = (0u64, 0usize, 0usize);
    let mut found_eod = false;

    while i < bytes.len() {
        let b = bytes[i];
        i += 1;
        if is_pdf_whitespace(b) {
            continue;
        }
        match b {
            b'~' => {
                while i < bytes.len() && is_pdf_whitespace(bytes[i]) {
                    i += 1;
                }
                if i < bytes.len() && bytes[i] == b'>' {
                    found_eod = true;
                    break;
                }
                return Err(PdfError::Filter("ASCII85Decode: expected '>' after '~'".into()));
            }
            b'z' => {
                if count != 0 {
                    return Err(PdfError::Filter("ASCII85Decode: 'z' inside 5-tuple".into()));
                }
                check_limit(out.len(), 4, "ASCII85Decode")?;
                out.extend_from_slice(&[0, 0, 0, 0]);
            }
            b'!'..=b'u' => {
                acc = acc * 85 + u64::from(b - b'!');
                count += 1;
                if count == 5 {
                    if acc > u64::from(u32::MAX) {
                        return Err(PdfError::Filter("ASCII85Decode: base-85 tuple overflow".into()));
                    }
                    check_limit(out.len(), 4, "ASCII85Decode")?;
                    out.extend_from_slice(&(acc as u32).to_be_bytes());
                    acc = 0;
                    count = 0;
                }
            }
            _ => return Err(PdfError::Filter(format!("ASCII85Decode: invalid byte 0x{b:02X}"))),
        }
    }

    if count == 1 {
        return Err(PdfError::Filter("ASCII85Decode: trailing single character".into()));
    }
    if count >= 2 {
        for _ in count..5 {
            acc = acc * 85 + 84;
        }
        if acc > u64::from(u32::MAX) {
            return Err(PdfError::Filter("ASCII85Decode: final partial tuple overflow".into()));
        }
        let take = count - 1;
        check_limit(out.len(), take, "ASCII85Decode")?;
        out.extend_from_slice(&(acc as u32).to_be_bytes()[..take]);
    }
    Ok((out, !found_eod))
}

// --- ASCIIHexDecode (ISO 32000-1 Section 7.4.2) ---

fn decode_ascii_hex(data: &[u8]) -> Result<(Vec<u8>, bool), PdfError> {
    let mut out = Vec::with_capacity(data.len() / 2);
    let mut high: Option<u8> = None;

    for &b in data {
        if is_pdf_whitespace(b) {
            continue;
        }
        if b == b'>' {
            break;
        }
        let nibble = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return Err(PdfError::Filter(format!("ASCIIHexDecode: invalid byte 0x{b:02X}"))),
        };
        if let Some(hi) = high.take() {
            check_limit(out.len(), 1, "ASCIIHexDecode")?;
            out.push((hi << 4) | nibble);
        } else {
            high = Some(nibble);
        }
    }
    if let Some(hi) = high {
        check_limit(out.len(), 1, "ASCIIHexDecode")?;
        out.push(hi << 4);
    }
    Ok((out, false))
}

// --- RunLengthDecode (ISO 32000-1 Section 7.4.5) ---

fn decode_run_length(data: &[u8]) -> Result<(Vec<u8>, bool), PdfError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut had_warning = false;

    while pos < data.len() {
        let len_byte = data[pos];
        pos += 1;
        match len_byte {
            0..=127 => {
                let count = usize::from(len_byte) + 1;
                let copy_len = count.min(data.len() - pos);
                had_warning |= copy_len < count;
                check_limit(out.len(), copy_len, "RunLengthDecode")?;
                out.extend_from_slice(&data[pos..pos + copy_len]);
                pos += copy_len;
                if copy_len < count {
                    break;
                }
            }
            128 => break,
            129..=255 => {
                let count = 257 - usize::from(len_byte);
                if pos >= data.len() {
                    had_warning = true;
                    break;
                }
                let val = data[pos];
                pos += 1;
                check_limit(out.len(), count, "RunLengthDecode")?;
                out.resize(out.len() + count, val);
            }
        }
    }
    Ok((out, had_warning))
}

// --- Predictors (ISO 32000-1 Section 7.4.4.4, Table 8) ---

const MAX_PREDICTOR_COLORS: i64 = 32;

fn apply_predictor(data: Vec<u8>, parms: Option<&Dictionary>) -> Result<(Vec<u8>, bool), PdfError> {
    let Some(dict) = parms else { return Ok((data, false)) };
    let predictor = dict.get_int(b"Predictor").unwrap_or(1);
    if predictor == 1 {
        return Ok((data, false));
    }
    if !(predictor == 2 || (10..=15).contains(&predictor)) {
        // Unknown predictor values (e.g. 3..=9) fall back to Predictor 1 with a warning, matching MuPDF.
        return Ok((data, true));
    }

    let colors_i = dict.get_int(b"Colors").unwrap_or(1);
    let bpc_i = dict.get_int(b"BitsPerComponent").unwrap_or(8);
    let columns_i = dict.get_int(b"Columns").unwrap_or(1);
    if !(1..=MAX_PREDICTOR_COLORS).contains(&colors_i) || columns_i < 1 || !matches!(bpc_i, 1 | 2 | 4 | 8 | 16) {
        return Err(PdfError::Filter(format!(
            "invalid predictor params: Colors={colors_i}, BitsPerComponent={bpc_i}, Columns={columns_i}"
        )));
    }

    let (colors, bpc, columns) = (colors_i as usize, bpc_i as usize, columns_i as usize);
    let bits_per_pixel = colors
        .checked_mul(bpc)
        .ok_or_else(|| PdfError::Filter("predictor parameter overflow".into()))?;
    let bits_per_row = columns
        .checked_mul(bits_per_pixel)
        .ok_or_else(|| PdfError::Filter("predictor parameter overflow".into()))?;
    let row_bytes = bits_per_row.div_ceil(8);
    let bpp = bits_per_pixel.div_ceil(8).max(1);

    match predictor {
        2 => unfilter_tiff(data, colors, bpc, columns, row_bytes),
        10..=15 => unfilter_png(&data, row_bytes, bpp),
        _ => unreachable!(),
    }
}

fn unfilter_tiff(
    mut data: Vec<u8>,
    colors: usize,
    bpc: usize,
    columns: usize,
    row_bytes: usize,
) -> Result<(Vec<u8>, bool), PdfError> {
    if data.is_empty() {
        return Ok((data, false));
    }
    let had_warning = data.len() % row_bytes != 0;

    match bpc {
        8 => {
            for row in data.chunks_mut(row_bytes) {
                for i in colors..row.len() {
                    row[i] = row[i].wrapping_add(row[i - colors]);
                }
            }
        }
        16 => {
            let mut left = vec![0u16; colors];
            for row in data.chunks_mut(row_bytes) {
                left.fill(0);
                'r16: for col in 0..columns {
                    for (c, prev) in left.iter_mut().enumerate() {
                        let idx = (col * colors + c) * 2;
                        if idx + 1 >= row.len() {
                            break 'r16;
                        }
                        let sum = u16::from_be_bytes([row[idx], row[idx + 1]]).wrapping_add(*prev);
                        [row[idx], row[idx + 1]] = sum.to_be_bytes();
                        *prev = sum;
                    }
                }
            }
        }
        1 | 2 | 4 => {
            let mask: u8 = (1u8 << bpc) - 1;
            let mut left = vec![0u8; colors];
            for row in data.chunks_mut(row_bytes) {
                left.fill(0);
                let mut bit_pos = 0usize;
                'rsub: for _ in 0..columns {
                    for prev in &mut left {
                        let byte_idx = bit_pos / 8;
                        if byte_idx >= row.len() {
                            break 'rsub;
                        }
                        let shift = 8 - bpc - (bit_pos % 8);
                        let val = ((row[byte_idx] >> shift) & mask).wrapping_add(*prev) & mask;
                        row[byte_idx] = (row[byte_idx] & !(mask << shift)) | (val << shift);
                        *prev = val;
                        bit_pos += bpc;
                    }
                }
            }
        }
        _ => unreachable!("validated bpc"),
    }
    Ok((data, had_warning))
}

fn unfilter_png(data: &[u8], row_bytes: usize, bpp: usize) -> Result<(Vec<u8>, bool), PdfError> {
    if data.is_empty() {
        return Ok((Vec::new(), false));
    }
    let encoded_row_len = row_bytes
        .checked_add(1)
        .ok_or_else(|| PdfError::Filter("PNG predictor row length overflow".into()))?;
    let full_rows = data.len() / encoded_row_len;
    let had_warning = data.len() % encoded_row_len != 0;
    // Guard against huge /Columns causing multi-gigabyte row allocations when no full row exists.
    if full_rows == 0 {
        return Ok((Vec::new(), true));
    }

    let mut out = Vec::with_capacity(full_rows.saturating_mul(row_bytes));
    let (mut prev_row, mut cur_row) = (vec![0u8; row_bytes], vec![0u8; row_bytes]);

    for r in 0..full_rows {
        let offset = r * encoded_row_len;
        let filter_type = data[offset];
        let src = &data[offset + 1..offset + encoded_row_len];
        if filter_type > 4 {
            return Err(PdfError::Filter(format!("unsupported PNG row filter: {filter_type}")));
        }
        if filter_type == 0 {
            cur_row.copy_from_slice(src);
        } else {
            for i in 0..row_bytes {
                let a = if i >= bpp { cur_row[i - bpp] } else { 0 };
                let b = prev_row[i];
                let pred = match filter_type {
                    1 => a,
                    2 => b,
                    3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                    4 => paeth_predictor(a, b, if i >= bpp { prev_row[i - bpp] } else { 0 }),
                    _ => unreachable!(),
                };
                cur_row[i] = src[i].wrapping_add(pred);
            }
        }
        out.extend_from_slice(&cur_row);
        std::mem::swap(&mut prev_row, &mut cur_row);
    }
    Ok((out, had_warning))
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let (a_i, b_i, c_i) = (i32::from(a), i32::from(b), i32::from(c));
    let p = a_i + b_i - c_i;
    let (pa, pb, pc) = ((p - a_i).abs(), (p - b_i).abs(), (p - c_i).abs());
    if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
}

// --- Unit Tests ---

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::DeflateEncoder;
    use std::collections::HashMap;

    fn fdict(name: &[u8]) -> Dictionary {
        let mut d = Dictionary::new();
        d.set("Filter", Object::Name(name.to_vec()));
        d
    }

    fn fparms(name: &[u8], parms: Dictionary) -> Dictionary {
        let mut d = fdict(name);
        d.set("DecodeParms", Object::Dictionary(parms));
        d
    }

    fn tiff_parms(colors: i64, bpc: i64, columns: i64) -> Dictionary {
        let mut p = Dictionary::new();
        p.set("Predictor", 2);
        p.set("Colors", colors);
        p.set("BitsPerComponent", bpc);
        p.set("Columns", columns);
        p
    }

    /// Minimal MSB-first PDF LZW encoder supporting both EarlyChange=1 and EarlyChange=0.
    fn encode_lzw(input: &[u8], early_change: bool, emit_eod: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let (mut bit_buf, mut bits_in_buf) = (0u32, 0u8);
        let mut push = |code: u16, width: u8| {
            bit_buf = (bit_buf << width) | u32::from(code);
            bits_in_buf += width;
            while bits_in_buf >= 8 {
                bits_in_buf -= 8;
                out.push(((bit_buf >> bits_in_buf) & 0xFF) as u8);
            }
        };
        let mut dict: HashMap<Vec<u8>, u16> = (0u16..=255).map(|b| (vec![b as u8], b)).collect();
        let (mut width, mut next_code) = (9u8, 258u16);
        push(256, width);
        if !input.is_empty() {
            let mut w = vec![input[0]];
            for &k in &input[1..] {
                let mut wk = w.clone();
                wk.push(k);
                if dict.contains_key(&wk) {
                    w = wk;
                    continue;
                }
                push(dict[&w], width);
                if next_code < 4096 {
                    dict.insert(wk, next_code);
                    next_code += 1;
                    let limit = if early_change { 1u16 << width } else { (1u16 << width) + 1 };
                    if width < 12 && next_code == limit {
                        width += 1;
                    }
                } else {
                    push(256, width);
                    dict = (0u16..=255).map(|b| (vec![b as u8], b)).collect();
                    width = 9;
                    next_code = 258;
                }
                w = vec![k];
            }
            push(dict[&w], width);
        }
        if emit_eod { push(257, width); }
        if bits_in_buf > 0 { out.push(((bit_buf << (8 - bits_in_buf)) & 0xFF) as u8); }
        out
    }

    #[test]
    fn test_flate_roundtrip_partial_recovery_and_fallbacks() {
        let payload = b"The quick brown fox jumps over the lazy dog. ".repeat(100);
        let compressed = encode_flate(&payload).unwrap();
        let d = fdict(b"FlateDecode");
        assert_eq!(decode(&Dictionary::new(), b"raw").unwrap(), (b"raw".to_vec(), false));
        let mut null_f = Dictionary::new();
        null_f.set("Filter", Object::Null);
        assert_eq!(decode(&null_f, b"raw").unwrap(), (b"raw".to_vec(), false));
        assert_eq!(decode(&d, &compressed).unwrap(), (payload.clone(), false));
        assert_eq!(decode(&fdict(b"Fl"), &[]).unwrap(), (Vec::new(), false));
        assert_eq!(decode(&fdict(b"Fl"), &encode_flate(&[]).unwrap()).unwrap(), (Vec::new(), false));

        // Bad Adler32 checksum still recovers full payload with warning.
        let mut bad_crc = compressed.clone();
        *bad_crc.last_mut().unwrap() ^= 0xFF;
        let (dec, warn) = decode(&d, &bad_crc).unwrap();
        assert!(warn && dec == payload);

        // Truncated stream recovers decoded prefix with warning.
        let (partial, warn_t) = decode(&d, &compressed[..compressed.len() - 8]).unwrap();
        assert!(warn_t && !partial.is_empty() && payload.starts_with(&partial));

        // Raw deflate fallback and leading whitespace before zlib header.
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&payload).unwrap();
        let (raw_dec, raw_warn) = decode(&d, &enc.finish().unwrap()).unwrap();
        assert!(raw_warn && raw_dec == payload);
        let mut padded = b" \r\n\t".to_vec();
        padded.extend_from_slice(&compressed);
        let (ws_dec, ws_warn) = decode(&d, &padded).unwrap();
        assert!(ws_warn && ws_dec == payload);
    }

    #[test]
    fn test_lzw_early_late_kwkwk_and_missing_eod() {
        let mut payload = Vec::new();
        for i in 0u32..1800 {
            payload.push((i % 251) as u8);
            payload.push(((i * 7 + 13) % 256) as u8);
        }
        let d_default = fdict(b"LZWDecode");
        assert_eq!(decode(&d_default, &encode_lzw(&payload, true, true)).unwrap(), (payload.clone(), false));
        let mut parms = Dictionary::new();
        parms.set("EarlyChange", 0i64);
        assert_eq!(decode(&fparms(b"LZW", parms), &encode_lzw(&payload, false, true)).unwrap(), (payload.clone(), false));
        let kw = b"ABABABABABABABAB";
        assert_eq!(decode(&d_default, &encode_lzw(kw, true, true)).unwrap(), (kw.to_vec(), false));
        let (no_eod, warn) = decode(&d_default, &encode_lzw(&payload[..200], true, false)).unwrap();
        assert!(warn && no_eod == payload[..200]);
    }

    #[test]
    fn test_ascii85_ascii_hex_and_run_length() {
        let a85 = fdict(b"ASCII85Decode");
        assert_eq!(decode(&a85, b" <~ 87cURD]j7BEbo80 ~> ").unwrap(), (b"Hello world!".to_vec(), false));
        assert_eq!(decode(&a85, b"<~z~>").unwrap(), (vec![0, 0, 0, 0], false));
        assert_eq!(decode(&a85, b"5l~>").unwrap(), (b"A".to_vec(), false));
        assert_eq!(decode(&a85, b"5sb~>").unwrap(), (b"AB".to_vec(), false));
        assert_eq!(decode(&a85, b"5sdp~>").unwrap(), (b"ABC".to_vec(), false));
        let (no_eod, warn) = decode(&fdict(b"A85"), b"87cURD]j7BEbo7").unwrap();
        assert!(warn && no_eod == b"Hello world");
        for bad in [&b"az~>"[..], b"a~>", b"uuuuu~>", b"s8W-\"~>"] {
            assert!(decode(&a85, bad).is_err());
        }

        let ahx = fdict(b"ASCIIHexDecode");
        assert_eq!(decode(&ahx, b" 48 65 6C 6c 6F > ignored").unwrap(), (b"Hello".to_vec(), false));
        assert_eq!(decode(&fdict(b"AHx"), b"41 4>").unwrap(), (vec![0x41, 0x40], false));
        assert!(decode(&ahx, b"4G>").is_err());

        let rl = fdict(b"RunLengthDecode");
        assert_eq!(decode(&rl, &[2, b'A', b'B', b'C', 253, b'X', 128, 0, b'Z']).unwrap(), (b"ABCXXXX".to_vec(), false));
        let (partial, rl_warn) = decode(&fdict(b"RL"), &[5, b'a', b'b']).unwrap();
        assert!(rl_warn && partial == b"ab");
    }

    #[test]
    fn test_tiff_and_png_predictors() {
        // TIFF Predictor 2: bpc 8, 4, 2, 1, 16
        let d8 = fparms(b"FlateDecode", tiff_parms(3, 8, 3));
        assert_eq!(decode(&d8, &encode_flate(&[10, 20, 30, 5, 10, 246, 1, 2, 3]).unwrap()).unwrap(), (vec![10, 20, 30, 15, 30, 20, 16, 32, 23], false));
        let d4 = fparms(b"FlateDecode", tiff_parms(1, 4, 4));
        assert_eq!(decode(&d4, &encode_flate(&[0x32, 0x94]).unwrap()).unwrap(), (vec![0x35, 0xE2], false));
        let d2 = fparms(b"FlateDecode", tiff_parms(1, 2, 4));
        assert_eq!(decode(&d2, &encode_flate(&[0b01_10_11_10]).unwrap()).unwrap(), (vec![0b01_11_10_00], false));
        let d1 = fparms(b"FlateDecode", tiff_parms(1, 1, 4));
        assert_eq!(decode(&d1, &encode_flate(&[0b1110_0000]).unwrap()).unwrap(), (vec![0b1011_0000], false));
        let d16 = fparms(b"FlateDecode", tiff_parms(1, 16, 2));
        assert_eq!(decode(&d16, &encode_flate(&[0x01, 0xFF, 0x00, 0x02]).unwrap()).unwrap(), (vec![0x01, 0xFF, 0x02, 0x01], false));

        // PNG Predictors (None, Sub, Up, Average, Paeth) + incomplete trailing row
        let mut rows = vec![0, 10, 20, 30, 40, 1, 5, 10, 20, 30, 2, 1, 2, 3, 4, 3, 0, 0, 0, 0, 4, 1, 1, 1, 1];
        let expected = vec![10, 20, 30, 40, 5, 15, 35, 65, 6, 17, 38, 69, 3, 10, 24, 46, 4, 11, 25, 47];
        let mut parms = Dictionary::new();
        parms.set("Predictor", 12);
        parms.set("Columns", 4);
        let d_png = fparms(b"FlateDecode", parms);
        assert_eq!(decode(&d_png, &encode_flate(&rows).unwrap()).unwrap(), (expected.clone(), false));
        rows.extend_from_slice(&[2, 99]);
        let (decoded, warn) = decode(&d_png, &encode_flate(&rows).unwrap()).unwrap();
        assert!(warn && decoded == expected);
        assert_eq!((paeth_predictor(10, 20, 20), paeth_predictor(10, 20, 10), paeth_predictor(10, 20, 15)), (10, 20, 15));
    }

    #[test]
    fn test_filter_chain_dp_alias_crypt_and_unknown_rejection() {
        let flated = encode_flate(&[2, 1, 2, 2, 1, 2]).unwrap();
        let hex: String = flated.iter().map(|b| format!("{b:02X}")).collect();
        let mut p_flate = Dictionary::new();
        p_flate.set("Predictor", 12);
        p_flate.set("Columns", 2);
        let mut d = Dictionary::new();
        d.set("Filter", Object::Array(vec![Object::Name(b"ASCIIHexDecode".to_vec()), Object::Null, Object::Name(b"FlateDecode".to_vec())]));
        d.set("DP", Object::Array(vec![Object::Null, Object::Null, Object::Dictionary(p_flate)]));
        assert_eq!(decode(&d, format!("{hex}>").as_bytes()).unwrap(), (vec![1, 2, 2, 4], false));

        assert_eq!(decode(&fdict(b"Crypt"), b"decrypted").unwrap(), (b"decrypted".to_vec(), false));
        for bad in [&b"DCTDecode"[..], b"JPXDecode", b"CCITTFaxDecode", b"JBIG2Decode", b"Unknown"] {
            assert!(matches!(decode(&fdict(bad), b"data"), Err(PdfError::Filter(_))));
        }
    }
}
