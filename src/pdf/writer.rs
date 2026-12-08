//! [INPUT]: depends on std::collections::{BTreeMap, HashMap, HashSet} and std::io::Write; depends on Dictionary, Object, PdfError, Stream, and StringFormat from crate::pdf::object
//! [OUTPUT]: provides write_document, write_document_filtered, and write_object for ISO 32000-1 classic-xref PDF serialization
//! [POS]: serialization leaf of src/pdf/; emits valid classic-xref PDF streams from in-memory object tables without mutating input objects
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{self, Write};

use crate::pdf::object::{Dictionary, Object, PdfError, Stream, StringFormat};

const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
const MAX_OBJECT_DEPTH: usize = 512;
const MAX_XREF_OFFSET: usize = 9_999_999_999;
const FREE_XREF_HEAD: &[u8] = b"0000000000 65535 f \n";

const STRIPPED_TRAILER_KEYS: &[&[u8]] = &[
    b"Type",
    b"W",
    b"Index",
    b"Filter",
    b"DecodeParms",
    b"Length",
    b"XRefStm",
    b"Prev",
    b"Encrypt",
];

// ============================================================================
// Counting writer
// ============================================================================

struct CountingWriter<'a> {
    inner: &'a mut dyn Write,
    bytes_written: usize,
}

impl<'a> CountingWriter<'a> {
    fn new(inner: &'a mut dyn Write) -> Self {
        CountingWriter { inner, bytes_written: 0 }
    }
}

impl Write for CountingWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.bytes_written = self
            .bytes_written
            .checked_add(written)
            .ok_or_else(|| io::Error::other("PDF output size overflow"))?;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

// ============================================================================
// Public serialization entry points
// ============================================================================

/// Serializes an in-memory PDF object table and trailer into a classic-xref PDF byte stream.
///
/// Objects with `/Type /XRef` or `/Type /ObjStm` (and reserved object 0) are omitted because
/// every indirect object is written unpacked with a classic cross-reference table. XRef-stream
/// and encryption keys are stripped from the cloned trailer, and `/Size` is recomputed.
pub fn write_document(
    w: &mut dyn Write,
    version: &str,
    objects: &BTreeMap<u32, (u16, Object)>,
    trailer: &Dictionary,
) -> Result<(), PdfError> {
    write_document_filtered(w, version, objects, trailer, None, None)
}

/// Serializes an in-memory PDF object table into a classic-xref stream, optionally restricting
/// output to `reachable` object numbers and substituting compressed stream `overrides` without
/// cloning unchanged indirect objects.
pub fn write_document_filtered(
    w: &mut dyn Write,
    version: &str,
    objects: &BTreeMap<u32, (u16, Object)>,
    trailer: &Dictionary,
    reachable: Option<&HashSet<u32>>,
    overrides: Option<&HashMap<u32, Object>>,
) -> Result<(), PdfError> {
    let mut writer = CountingWriter::new(w);

    let ver = version.trim();
    let ver = if ver.is_empty() { "1.7" } else { ver };
    write!(writer, "%PDF-{ver}\n")?;
    writer.write_all(b"%\xE2\xE3\xCF\xD3\n")?;

    let encrypt_obj_num = trailer
        .get(b"Encrypt")
        .ok()
        .and_then(|o| o.as_reference().ok())
        .map(|id| id.0);

    let cap = reachable.map_or(objects.len(), HashSet::len);
    let mut written: Vec<(u32, u16, usize)> = Vec::with_capacity(cap);
    for (&num, &(gen_num, ref orig_obj)) in objects {
        if reachable.is_some_and(|set| !set.contains(&num)) {
            continue;
        }
        let obj = overrides.and_then(|map| map.get(&num)).unwrap_or(orig_obj);
        if num == 0 || Some(num) == encrypt_obj_num || should_skip_object(obj) {
            continue;
        }
        let offset = writer.bytes_written;
        write!(writer, "{num} {gen_num} obj\n")?;
        write_object(&mut writer, obj)?;
        writer.write_all(b"\nendobj\n")?;
        written.push((num, gen_num, offset));
    }

    let xref_offset = writer.bytes_written;
    let size: i64 = written.last().map_or(1, |&(num, _, _)| i64::from(num) + 1);
    write_xref(&mut writer, &written)?;

    let mut out_trailer = trailer.clone();
    for key in STRIPPED_TRAILER_KEYS {
        out_trailer.remove(key);
    }
    out_trailer.set("Size", size);

    writer.write_all(b"trailer\n")?;
    write_dictionary(&mut writer, &out_trailer, 0)?;
    write!(writer, "\nstartxref\n{xref_offset}\n%%EOF\n")?;
    writer.flush()?;
    Ok(())
}

/// Serializes a single PDF object value in ISO 32000-1 syntax.
pub fn write_object(w: &mut dyn Write, obj: &Object) -> Result<(), PdfError> {
    write_object_inner(w, obj, 0)
}

// ============================================================================
// Object serialization helpers
// ============================================================================

fn write_object_inner(w: &mut dyn Write, obj: &Object, depth: usize) -> Result<(), PdfError> {
    if depth > MAX_OBJECT_DEPTH {
        return Err(PdfError::Syntax {
            offset: 0,
            message: "maximum PDF object nesting depth exceeded".to_string(),
        });
    }
    match obj {
        Object::Null => {
            w.write_all(b"null")?;
            Ok(())
        }
        Object::Boolean(v) => {
            w.write_all(if *v { b"true" } else { b"false" })?;
            Ok(())
        }
        Object::Integer(n) => {
            write!(w, "{n}")?;
            Ok(())
        }
        Object::Real(r) => write_real(w, *r),
        Object::Name(bytes) => write_name(w, bytes),
        Object::String(bytes, fmt) => write_string(w, bytes, *fmt),
        Object::Array(items) => write_array(w, items, depth + 1),
        Object::Dictionary(dict) => write_dictionary(w, dict, depth + 1),
        Object::Stream(stream) => write_stream(w, stream, depth + 1),
        Object::Reference((num, gen_num)) => {
            write!(w, "{num} {gen_num} R")?;
            Ok(())
        }
    }
}

/// Writes a PDF real number without scientific notation, `NaN`, `inf`, or `-0`.
///
/// Rust's `Display` implementation for `f32` always formats finite values in shortest-round-trip
/// decimal notation (never using `e`/`E`), preserving small matrix entries while avoiding binary
/// rounding artifacts on common coordinates.
fn write_real(w: &mut dyn Write, value: f32) -> Result<(), PdfError> {
    if !value.is_finite() || value == 0.0 {
        w.write_all(b"0")?;
        return Ok(());
    }
    write!(w, "{value}")?;
    Ok(())
}

fn is_pdf_delimiter(b: u8) -> bool {
    matches!(b, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
}

fn write_name(w: &mut dyn Write, bytes: &[u8]) -> Result<(), PdfError> {
    w.write_all(b"/")?;
    let mut run_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b < 0x21 || b > 0x7E || b == b'#' || is_pdf_delimiter(b) {
            if i > run_start {
                w.write_all(&bytes[run_start..i])?;
            }
            let escaped = [b'#', HEX_UPPER[(b >> 4) as usize], HEX_UPPER[(b & 0x0F) as usize]];
            w.write_all(&escaped)?;
            run_start = i + 1;
        }
    }
    if run_start < bytes.len() {
        w.write_all(&bytes[run_start..])?;
    }
    Ok(())
}

fn needs_hex_encoding(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .any(|&b| (b < 0x20 && !matches!(b, b'\n' | b'\r' | b'\t')) || b > 0x7E)
}

fn write_string(w: &mut dyn Write, bytes: &[u8], fmt: StringFormat) -> Result<(), PdfError> {
    if fmt == StringFormat::Hexadecimal || needs_hex_encoding(bytes) {
        write_hex_string(w, bytes)
    } else {
        write_literal_string(w, bytes)
    }
}

fn write_hex_string(w: &mut dyn Write, bytes: &[u8]) -> Result<(), PdfError> {
    w.write_all(b"<")?;
    let mut buf = [0u8; 256];
    for chunk in bytes.chunks(128) {
        for (i, &b) in chunk.iter().enumerate() {
            buf[i * 2] = HEX_UPPER[(b >> 4) as usize];
            buf[i * 2 + 1] = HEX_UPPER[(b & 0x0F) as usize];
        }
        w.write_all(&buf[..chunk.len() * 2])?;
    }
    w.write_all(b">")?;
    Ok(())
}

fn write_literal_string(w: &mut dyn Write, bytes: &[u8]) -> Result<(), PdfError> {
    w.write_all(b"(")?;
    let mut run_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let escaped: Option<&[u8]> = match b {
            b'\\' => Some(b"\\\\"),
            b'(' => Some(b"\\("),
            b')' => Some(b"\\)"),
            b'\r' => Some(b"\\r"),
            b'\n' => Some(b"\\n"),
            _ => None,
        };
        if let Some(esc) = escaped {
            if i > run_start {
                w.write_all(&bytes[run_start..i])?;
            }
            w.write_all(esc)?;
            run_start = i + 1;
        }
    }
    if run_start < bytes.len() {
        w.write_all(&bytes[run_start..])?;
    }
    w.write_all(b")")?;
    Ok(())
}

fn write_array(w: &mut dyn Write, items: &[Object], depth: usize) -> Result<(), PdfError> {
    w.write_all(b"[")?;
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            w.write_all(b" ")?;
        }
        write_object_inner(w, item, depth)?;
    }
    w.write_all(b"]")?;
    Ok(())
}

fn write_dictionary(w: &mut dyn Write, dict: &Dictionary, depth: usize) -> Result<(), PdfError> {
    w.write_all(b"<<")?;
    for (i, (key, value)) in dict.iter().enumerate() {
        if i > 0 {
            w.write_all(b" ")?;
        }
        write_name(w, key)?;
        w.write_all(b" ")?;
        write_object_inner(w, value, depth)?;
    }
    w.write_all(b">>")?;
    Ok(())
}

fn write_stream(w: &mut dyn Write, stream: &Stream, depth: usize) -> Result<(), PdfError> {
    // Strip `/Crypt` from `/Filter` (and its matching `/DecodeParms` slot) because saved PDFs are unencrypted.
    let (cleaned_filter, cleaned_parms) = strip_crypt_filter(&stream.dict);

    w.write_all(b"<<")?;
    let mut wrote_any = false;
    for (key, value) in stream.dict.iter() {
        if key == b"Length" {
            continue;
        }
        if key == b"Filter" && cleaned_filter.is_some() {
            continue;
        }
        if (key == b"DecodeParms" || key == b"DP") && cleaned_parms.is_some() {
            continue;
        }
        if wrote_any {
            w.write_all(b" ")?;
        }
        write_name(w, key)?;
        w.write_all(b" ")?;
        write_object_inner(w, value, depth)?;
        wrote_any = true;
    }
    if let Some(Some(filter_val)) = cleaned_filter {
        if wrote_any {
            w.write_all(b" ")?;
        }
        write_name(w, b"Filter")?;
        w.write_all(b" ")?;
        write_object_inner(w, &filter_val, depth)?;
        wrote_any = true;
    }
    if let Some(Some(parms_val)) = cleaned_parms {
        if wrote_any {
            w.write_all(b" ")?;
        }
        write_name(w, b"DecodeParms")?;
        w.write_all(b" ")?;
        write_object_inner(w, &parms_val, depth)?;
        wrote_any = true;
    }
    if wrote_any {
        w.write_all(b" ")?;
    }
    write!(w, "/Length {}", stream.content.len())?;
    w.write_all(b">>\nstream\n")?;
    w.write_all(&stream.content)?;
    w.write_all(b"\nendstream")?;
    Ok(())
}

/// If `dict` contains a `/Crypt` filter, returns `(Some(replacement_filter), Some(replacement_parms))`
/// where `Some(None)` means omit the key entirely. Returns `(None, None)` when untouched.
fn strip_crypt_filter(dict: &Dictionary) -> (Option<Option<Object>>, Option<Option<Object>>) {
    match dict.get(b"Filter").ok() {
        Some(Object::Name(name)) if name == b"Crypt" => (Some(None), Some(None)),
        Some(Object::Array(filters))
            if filters.iter().any(|f| matches!(f, Object::Name(n) if n == b"Crypt")) =>
        {
            let keep_indices: Vec<usize> = filters
                .iter()
                .enumerate()
                .filter_map(|(i, f)| match f {
                    Object::Name(n) if n == b"Crypt" => None,
                    _ => Some(i),
                })
                .collect();
            let new_filter = match keep_indices.len() {
                0 => None,
                1 => Some(filters[keep_indices[0]].clone()),
                _ => Some(Object::Array(keep_indices.iter().map(|&i| filters[i].clone()).collect())),
            };
            let raw_parms = dict.get(b"DecodeParms").or_else(|_| dict.get(b"DP")).ok();
            let new_parms = match (new_filter.as_ref(), raw_parms) {
                (None, _) => None,
                (_, Some(Object::Array(parms))) => {
                    let kept: Vec<Object> = keep_indices
                        .iter()
                        .map(|&i| parms.get(i).cloned().unwrap_or(Object::Null))
                        .collect();
                    if kept.iter().all(Object::is_null) {
                        None
                    } else if kept.len() == 1 {
                        Some(kept.into_iter().next().unwrap())
                    } else {
                        Some(Object::Array(kept))
                    }
                }
                (_, Some(other)) if !other.is_null() => Some(other.clone()),
                _ => None,
            };
            (Some(new_filter), Some(new_parms))
        }
        _ => (None, None),
    }
}

// ============================================================================
// Object filtering and classic xref table
// ============================================================================

fn should_skip_object(obj: &Object) -> bool {
    let dict = match obj {
        Object::Dictionary(d) => d,
        Object::Stream(s) => &s.dict,
        _ => return false,
    };
    dict.has(b"Linearized")
        || matches!(dict.get(b"Type").and_then(Object::as_name), Ok(b"XRef") | Ok(b"ObjStm"))
}

fn write_xref(w: &mut dyn Write, entries: &[(u32, u16, usize)]) -> Result<(), PdfError> {
    w.write_all(b"xref\n")?;

    let mut idx = 0;
    if entries.first().is_some_and(|&(num, _, _)| num == 1) {
        let mut run_end = 1;
        while run_end < entries.len()
            && entries[run_end - 1].0.checked_add(1) == Some(entries[run_end].0)
        {
            run_end += 1;
        }
        write!(w, "0 {}\n", run_end + 1)?;
        w.write_all(FREE_XREF_HEAD)?;
        for &(_, gen_num, offset) in &entries[..run_end] {
            write_xref_entry(w, offset, gen_num)?;
        }
        idx = run_end;
    } else {
        w.write_all(b"0 1\n")?;
        w.write_all(FREE_XREF_HEAD)?;
    }

    while idx < entries.len() {
        let start_num = entries[idx].0;
        let mut run_end = idx + 1;
        while run_end < entries.len()
            && entries[run_end - 1].0.checked_add(1) == Some(entries[run_end].0)
        {
            run_end += 1;
        }
        let count = run_end - idx;
        write!(w, "{start_num} {count}\n")?;
        for &(_, gen_num, offset) in &entries[idx..run_end] {
            write_xref_entry(w, offset, gen_num)?;
        }
        idx = run_end;
    }

    Ok(())
}

fn write_xref_entry(w: &mut dyn Write, offset: usize, gen_num: u16) -> Result<(), PdfError> {
    if offset > MAX_XREF_OFFSET {
        return Err(PdfError::XRef(format!(
            "object offset {offset} exceeds 10-digit classic xref table limit"
        )));
    }
    write!(w, "{offset:010} {gen_num:05} n \n")?;
    Ok(())
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn obj_to_string(obj: &Object) -> String {
        let mut buf = Vec::new();
        write_object(&mut buf, obj).expect("write_object failed");
        String::from_utf8(buf).expect("serialized object was not UTF-8")
    }

    fn parse_xref_section(pdf: &[u8]) -> (usize, Vec<(u32, Vec<Vec<u8>>)>) {
        let text = String::from_utf8_lossy(pdf);
        let marker = "\nstartxref\n";
        let pos = text.rfind(marker).expect("missing startxref");
        let after = &text[pos + marker.len()..];
        let offset_str = after.lines().next().expect("missing xref offset");
        let xref_offset: usize = offset_str.parse().expect("invalid xref offset");

        assert!(pdf[xref_offset..].starts_with(b"xref\n"));
        let mut cursor = xref_offset + b"xref\n".len();
        let mut subsections = Vec::new();

        while !pdf[cursor..].starts_with(b"trailer\n") {
            let nl = pdf[cursor..].iter().position(|&b| b == b'\n').expect("missing subsection EOL");
            let header_line = std::str::from_utf8(&pdf[cursor..cursor + nl]).unwrap();
            cursor += nl + 1;

            let mut parts = header_line.split(' ');
            let start: u32 = parts.next().unwrap().parse().unwrap();
            let count: usize = parts.next().unwrap().parse().unwrap();
            assert!(parts.next().is_none());

            let mut lines = Vec::with_capacity(count);
            for _ in 0..count {
                let entry = pdf[cursor..cursor + 20].to_vec();
                assert_eq!(entry.len(), 20);
                assert_eq!(entry[18], b' ');
                assert_eq!(entry[19], b'\n');
                lines.push(entry);
                cursor += 20;
            }
            subsections.push((start, lines));
        }

        (xref_offset, subsections)
    }

    #[test]
    fn serializes_primitives_and_references() {
        assert_eq!(obj_to_string(&Object::Null), "null");
        assert_eq!(obj_to_string(&Object::Boolean(true)), "true");
        assert_eq!(obj_to_string(&Object::Boolean(false)), "false");
        assert_eq!(obj_to_string(&Object::Integer(0)), "0");
        assert_eq!(obj_to_string(&Object::Integer(-42)), "-42");
        assert_eq!(obj_to_string(&Object::Integer(i64::MAX)), i64::MAX.to_string());
        assert_eq!(obj_to_string(&Object::Reference((12, 3))), "12 3 R");
    }

    #[test]
    fn formats_reals_without_scientific_notation_or_non_finite() {
        assert_eq!(obj_to_string(&Object::Real(0.0)), "0");
        assert_eq!(obj_to_string(&Object::Real(-0.0)), "0");
        assert_eq!(obj_to_string(&Object::Real(f32::NAN)), "0");
        assert_eq!(obj_to_string(&Object::Real(f32::INFINITY)), "0");
        assert_eq!(obj_to_string(&Object::Real(f32::NEG_INFINITY)), "0");

        let tiny = obj_to_string(&Object::Real(0.0000123));
        assert_eq!(tiny, "0.0000123");
        assert!(!tiny.contains(['e', 'E']));

        let neg_tiny = obj_to_string(&Object::Real(-0.0000123));
        assert_eq!(neg_tiny, "-0.0000123");

        let large = obj_to_string(&Object::Real(12_345_678.0));
        assert_eq!(large, "12345678");
        assert!(!large.contains(['e', 'E']));

        assert_eq!(obj_to_string(&Object::Real(595.28)), "595.28");
        assert_eq!(obj_to_string(&Object::Real(1.5)), "1.5");
        assert_eq!(obj_to_string(&Object::Real(1.0)), "1");

        for extreme in [1e-5_f32, 1e-12_f32, f32::MIN_POSITIVE, 1e20_f32, f32::MAX, f32::MIN] {
            let s = obj_to_string(&Object::Real(extreme));
            assert!(!s.contains(['e', 'E']), "scientific notation leaked for {extreme}: {s}");
            assert!(!s.contains("NaN") && !s.contains("inf"));
            let reparsed: f32 = s.parse().expect("real should parse back");
            assert_eq!(reparsed, extreme);
        }
    }

    #[test]
    fn escapes_pdf_names_per_iso_32000() {
        assert_eq!(obj_to_string(&Object::Name(b"Type".to_vec())), "/Type");
        assert_eq!(obj_to_string(&Object::Name(Vec::new())), "/");
        assert_eq!(obj_to_string(&Object::Name(b"A B".to_vec())), "/A#20B");
        assert_eq!(obj_to_string(&Object::Name(b"A#B".to_vec())), "/A#23B");
        assert_eq!(
            obj_to_string(&Object::Name(b"()<>[]{}/%".to_vec())),
            "/#28#29#3C#3E#5B#5D#7B#7D#2F#25"
        );
        assert_eq!(
            obj_to_string(&Object::Name(vec![0x00, 0x1F, 0x7F, 0x80, 0xFF])),
            "/#00#1F#7F#80#FF"
        );
    }

    #[test]
    fn encodes_literal_and_hex_strings() {
        assert_eq!(obj_to_string(&Object::string_literal(b"Hello World")), "(Hello World)");
        assert_eq!(obj_to_string(&Object::string_literal(b"")), "()");
        assert_eq!(obj_to_string(&Object::string_hex(b"")), "<>");
        assert_eq!(
            obj_to_string(&Object::string_literal(b"a\\b(c)d\re\nf\tg")),
            "(a\\\\b\\(c\\)d\\re\\nf\tg)"
        );
        // Explicit hex format always emits uppercase hex even for printable ASCII.
        assert_eq!(obj_to_string(&Object::string_hex(b"Ab9")), "<416239>");
        // Control and non-ASCII bytes in a literal string force uppercase hex encoding.
        assert_eq!(
            obj_to_string(&Object::string_literal(vec![0xFE, 0xFF, 0x00, 0x41])),
            "<FEFF0041>"
        );
        assert_eq!(obj_to_string(&Object::string_literal(vec![0x01, 0x7F])), "<017F>");
    }

    #[test]
    fn serializes_arrays_and_dictionaries() {
        assert_eq!(obj_to_string(&Object::Array(vec![])), "[]");
        assert_eq!(
            obj_to_string(&Object::Array(vec![
                Object::Integer(0),
                Object::Real(0.5),
                Object::Name(b"Foo".to_vec()),
            ])),
            "[0 0.5 /Foo]"
        );

        let mut dict = Dictionary::new();
        assert_eq!(obj_to_string(&Object::Dictionary(dict.clone())), "<<>>");
        dict.set("Type", Object::Name(b"Catalog".to_vec()));
        dict.set("Pages", Object::Reference((2, 0)));
        assert_eq!(
            obj_to_string(&Object::Dictionary(dict)),
            "<</Type /Catalog /Pages 2 0 R>>"
        );
    }

    #[test]
    fn stream_length_always_matches_content_without_mutating_caller() {
        let mut dict = Dictionary::new();
        dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
        dict.set("Length", Object::Reference((99, 0)));
        let stream = Stream { dict, content: vec![0x01, 0x02, 0xFF, 0x00, 0x42].into() };

        let mut out = Vec::new();
        write_object(&mut out, &Object::Stream(stream.clone())).unwrap();

        let mut expected = b"<</Filter /FlateDecode /Length 5>>\nstream\n".to_vec();
        expected.extend_from_slice(&[0x01, 0x02, 0xFF, 0x00, 0x42]);
        expected.extend_from_slice(b"\nendstream");
        assert_eq!(out, expected);

        // Caller's stream dictionary was not modified.
        assert_eq!(stream.dict.get(b"Length").unwrap(), &Object::Reference((99, 0)));

        // Empty stream still writes `/Length 0`.
        let empty = Stream { dict: Dictionary::new(), content: Vec::new().into() };
        assert_eq!(
            obj_to_string(&Object::Stream(empty)),
            "<</Length 0>>\nstream\n\nendstream"
        );
    }

    #[test]
    fn writes_header_and_defaults_empty_version_to_1_7() {
        let objects = BTreeMap::new();
        let trailer = Dictionary::new();

        let mut out_default = Vec::new();
        write_document(&mut out_default, "", &objects, &trailer).unwrap();
        assert!(out_default.starts_with(b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n"));
        let (_xref_offset, subsections) = parse_xref_section(&out_default);
        assert_eq!(subsections.len(), 1);
        assert_eq!(subsections[0].0, 0);
        assert_eq!(subsections[0].1, vec![b"0000000000 65535 f \n".to_vec()]);
        assert!(String::from_utf8_lossy(&out_default).contains("/Size 1"));

        let mut out_custom = Vec::new();
        write_document(&mut out_custom, "1.4", &objects, &trailer).unwrap();
        assert!(out_custom.starts_with(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n"));
    }

    #[test]
    fn skips_xref_and_objstm_objects_and_strips_trailer_keys() {
        let mut objects = BTreeMap::new();

        // Object 0 should never be emitted as an indirect object.
        objects.insert(0, (0, Object::Null));

        let mut catalog = Dictionary::new();
        catalog.set("Type", Object::Name(b"Catalog".to_vec()));
        catalog.set("Pages", Object::Reference((2, 0)));
        objects.insert(1, (0, Object::Dictionary(catalog)));

        let mut pages = Dictionary::new();
        pages.set("Type", Object::Name(b"Pages".to_vec()));
        pages.set("Count", Object::Integer(0));
        pages.set("Kids", Object::Array(vec![]));
        objects.insert(2, (0, Object::Dictionary(pages)));

        let mut objstm_dict = Dictionary::new();
        objstm_dict.set("Type", Object::Name(b"ObjStm".to_vec()));
        objstm_dict.set("N", Object::Integer(1));
        objstm_dict.set("First", Object::Integer(4));
        objects.insert(3, (0, Object::Stream(Stream::new(objstm_dict, b"1 0 null".to_vec()))));

        let mut xref_stream_dict = Dictionary::new();
        xref_stream_dict.set("Type", Object::Name(b"XRef".to_vec()));
        objects.insert(4, (0, Object::Stream(Stream::new(xref_stream_dict, vec![0; 10]))));

        let mut xref_dict = Dictionary::new();
        xref_dict.set("Type", Object::Name(b"XRef".to_vec()));
        objects.insert(5, (0, Object::Dictionary(xref_dict)));

        let mut trailer = Dictionary::new();
        trailer.set("Type", Object::Name(b"XRef".to_vec()));
        trailer.set("W", Object::Array(vec![Object::Integer(1), Object::Integer(2), Object::Integer(1)]));
        trailer.set("Index", Object::Array(vec![Object::Integer(0), Object::Integer(6)]));
        trailer.set("Filter", Object::Name(b"FlateDecode".to_vec()));
        trailer.set("DecodeParms", Object::Dictionary(Dictionary::new()));
        trailer.set("Length", Object::Integer(10));
        trailer.set("XRefStm", Object::Integer(1234));
        trailer.set("Prev", Object::Integer(567));
        trailer.set("Encrypt", Object::Reference((99, 0)));
        trailer.set("Size", Object::Integer(999));
        trailer.set("Root", Object::Reference((1, 0)));
        trailer.set("Info", Object::Reference((88, 0)));
        trailer.set(
            "ID",
            Object::Array(vec![Object::string_hex(b"\xAA\xBB"), Object::string_hex(b"\xCC\xDD")]),
        );

        let mut out = Vec::new();
        write_document(&mut out, "1.7", &objects, &trailer).unwrap();
        let text = String::from_utf8_lossy(&out);

        assert!(!text.contains("0 0 obj"));
        assert!(!text.contains("3 0 obj"));
        assert!(!text.contains("4 0 obj"));
        assert!(!text.contains("5 0 obj"));
        assert!(!text.contains("/ObjStm"));
        assert!(!text.contains("/XRef"));

        let trailer_start = text.rfind("trailer\n").expect("missing trailer");
        let trailer_block = &text[trailer_start..];
        for forbidden in [
            "/Type",
            "/W",
            "/Index",
            "/Filter",
            "/DecodeParms",
            "/Length",
            "/XRefStm",
            "/Prev",
            "/Encrypt",
        ] {
            assert!(
                !trailer_block.contains(forbidden),
                "forbidden key {forbidden} leaked into trailer: {trailer_block}"
            );
        }
        assert!(trailer_block.contains("/Size 3"));
        assert!(trailer_block.contains("/Root 1 0 R"));
        assert!(trailer_block.contains("/Info 88 0 R"));
        assert!(trailer_block.contains("/ID [<AABB> <CCDD>]"));
        assert!(trailer_block.ends_with("%%EOF\n"));
    }

    #[test]
    fn dense_objects_produce_single_subsection_with_exact_20_byte_xref_entries() {
        let mut objects = BTreeMap::new();
        objects.insert(1, (0, Object::Integer(10)));
        objects.insert(
            2,
            (
                3,
                Object::Stream(Stream::new(Dictionary::new(), vec![0x00, 0xFF, 0x80, 0x0A, 0x0D])),
            ),
        );
        objects.insert(3, (0, Object::Boolean(true)));

        let mut out = Vec::new();
        write_document(&mut out, "1.7", &objects, &Dictionary::new()).unwrap();

        let (_xref_offset, subsections) = parse_xref_section(&out);
        assert_eq!(subsections.len(), 1);
        assert_eq!(subsections[0].0, 0);
        assert_eq!(subsections[0].1.len(), 4);
        assert_eq!(subsections[0].1[0], b"0000000000 65535 f \n");

        for (idx, (&num, &(gen_num, _))) in objects.iter().enumerate() {
            let line = std::str::from_utf8(&subsections[0].1[idx + 1]).unwrap();
            let offset: usize = line[0..10].parse().unwrap();
            let parsed_gen: u16 = line[11..16].parse().unwrap();
            assert_eq!(parsed_gen, gen_num);
            assert_eq!(&line[16..20], " n \n");

            let prefix = format!("{num} {gen_num} obj\n");
            assert!(
                out[offset..].starts_with(prefix.as_bytes()),
                "offset {offset} did not point to `{prefix}`"
            );
        }
    }

    #[test]
    fn sparse_object_ids_produce_contiguous_subsections_and_accurate_offsets() {
        // Case 1: object 1 missing -> `0 1`, `5 2`, `100 1`, `/Size 101`.
        let mut objects = BTreeMap::new();
        objects.insert(5, (0, Object::Integer(5)));
        objects.insert(6, (2, Object::Integer(6)));
        objects.insert(100, (1, Object::Name(b"Last".to_vec())));

        let mut out = Vec::new();
        write_document(&mut out, "1.7", &objects, &Dictionary::new()).unwrap();

        let (_xref_offset, subsections) = parse_xref_section(&out);
        assert_eq!(subsections.len(), 3);
        assert_eq!((subsections[0].0, subsections[0].1.len()), (0, 1));
        assert_eq!(subsections[0].1[0], b"0000000000 65535 f \n");
        assert_eq!((subsections[1].0, subsections[1].1.len()), (5, 2));
        assert_eq!((subsections[2].0, subsections[2].1.len()), (100, 1));

        for &(sub_idx, obj_idx, expected_num, expected_gen) in
            &[(1, 0, 5u32, 0u16), (1, 1, 6, 2), (2, 0, 100, 1)]
        {
            let line = std::str::from_utf8(&subsections[sub_idx].1[obj_idx]).unwrap();
            let offset: usize = line[0..10].parse().unwrap();
            let parsed_gen: u16 = line[11..16].parse().unwrap();
            assert_eq!(parsed_gen, expected_gen);
            let prefix = format!("{expected_num} {expected_gen} obj\n");
            assert!(out[offset..].starts_with(prefix.as_bytes()));
        }

        let text = String::from_utf8_lossy(&out);
        assert!(text.contains("/Size 101"));

        // Case 2: object 1 present with later gaps -> `0 3`, `10 2`, `25 1`, `/Size 26`.
        let mut objects2 = BTreeMap::new();
        objects2.insert(1, (0, Object::Null));
        objects2.insert(2, (0, Object::Null));
        objects2.insert(10, (0, Object::Null));
        objects2.insert(11, (0, Object::Null));
        objects2.insert(25, (0, Object::Null));

        let mut out2 = Vec::new();
        write_document(&mut out2, "1.7", &objects2, &Dictionary::new()).unwrap();
        let (_xref_offset2, subsections2) = parse_xref_section(&out2);
        assert_eq!(subsections2.len(), 3);
        assert_eq!((subsections2[0].0, subsections2[0].1.len()), (0, 3));
        assert_eq!((subsections2[1].0, subsections2[1].1.len()), (10, 2));
        assert_eq!((subsections2[2].0, subsections2[2].1.len()), (25, 1));
        assert!(String::from_utf8_lossy(&out2).contains("/Size 26"));
    }
}
