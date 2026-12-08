//! [INPUT]: depends on brayer::{interp, pdf} and fixture tests/fixtures/math-page.pdf
//! [OUTPUT]: end-to-end integration and regression tests for Document::load_mem, repair, predictors, content numbers, and save_to
//! [POS]: integration test suite verifying real-world PDFs and Opus code-review regressions
//! [PROTOCOL]: Update this header on change, then check ../README.md

use brayer::interp::Tracer;
use brayer::pdf::{Dictionary, Document, Object, PdfError, Stream, filter, parse_pdf_float};

/// Builds a minimal single-page PDF with the given content stream bytes and optional extra stream dict keys.
fn minimal_pdf(content: &[u8], extra_dict: &str) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"%PDF-1.7\n");
    let mut offsets = Vec::new();

    let objs: Vec<Vec<u8>> = vec![
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_vec(),
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n".to_vec(),
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n".to_vec(),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>\nendobj\n".to_vec(),
        {
            let mut s = format!("5 0 obj\n<< /Length {} {extra_dict}>>\nstream\n", content.len()).into_bytes();
            s.extend_from_slice(content);
            s.extend_from_slice(b"\nendstream\nendobj\n");
            s
        },
    ];

    for obj in &objs {
        offsets.push(out.len());
        out.extend_from_slice(obj);
    }
    let xref_off = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n", objs.len() + 1).as_bytes(),
    );
    out
}

#[test]
fn predictor_huge_colors_and_columns_do_not_oom() {
    let flated = filter::encode_flate(b"BT /F1 12 Tf (Hi) Tj ET").unwrap();

    // P0 #1a: huge /Colors with TIFF Predictor 2 must return Err(Filter), never OOM.
    let pdf_colors = minimal_pdf(
        &flated,
        "/Filter /FlateDecode /DecodeParms << /Predictor 2 /Colors 1099511627776 /BitsPerComponent 16 >> ",
    );
    let doc = Document::load_mem(&pdf_colors).unwrap();
    let stream = doc.get_object((5, 0)).unwrap().as_stream().unwrap();
    assert!(matches!(stream.decompressed_content(), Err(PdfError::Filter(_))));

    // P0 #1b: huge /Columns with PNG Predictor 12 must not allocate multi-GB buffers.
    let pdf_cols = minimal_pdf(
        &flated,
        "/Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 1099511627776 >> ",
    );
    let doc2 = Document::load_mem(&pdf_cols).unwrap();
    let stream2 = doc2.get_object((5, 0)).unwrap().as_stream().unwrap();
    let decoded = stream2.decompressed_content().unwrap();
    assert!(decoded.is_empty());

    // Predictor 3..=9 falls back to Predictor 1 with warning instead of failing.
    let mut d = Dictionary::new();
    d.set("Filter", Object::Name(b"FlateDecode".to_vec()));
    let mut p = Dictionary::new();
    p.set("Predictor", 5);
    d.set("DecodeParms", Object::Dictionary(p));
    let (out, warn) = filter::decode(&d, &flated).unwrap();
    assert!(warn);
    assert_eq!(out, b"BT /F1 12 Tf (Hi) Tj ET");
}

#[test]
fn content_stream_bare_sign_and_dot_parse_as_zero_like_mupdf() {
    // P1 #3 regression: `10 100 Td 50 - Td (A) Tj` must put 'A' at x = 60, matching MuPDF.
    let pdf = minimal_pdf(b"BT /F1 12 Tf 10 100 Td 50 - Td (A) Tj ET", "");
    let doc = Document::load_mem(&pdf).unwrap();
    let pages = doc.get_pages();
    let trace = Tracer::new(&doc).page(pages[&1]);
    assert_eq!(trace.glyphs.len(), 1);
    assert_eq!(trace.glyphs[0].code, u32::from('A'));
    assert!((trace.glyphs[0].x - 60.0).abs() < 1e-3, "expected x=60, got {}", trace.glyphs[0].x);
}

#[test]
fn parse_pdf_float_rejects_overflow_to_infinity() {
    assert_eq!(parse_pdf_float("9999999999999999999999999999999999999999"), None);
    assert_eq!(parse_pdf_float("-"), None);
    assert_eq!(parse_pdf_float("."), None);
    assert_eq!(parse_pdf_float("0.1960784314"), Some(0.19607843));
}

#[test]
fn classic_xref_zero_offset_in_use_treated_as_free_without_repair() {
    // P1 #4: `0000000000 00000 n` for a non-zero object number should be Free, not trigger repair.
    let mut pdf = minimal_pdf(b"BT /F1 12 Tf (OK) Tj ET", "");
    let s = String::from_utf8_lossy(&pdf).into_owned();
    // Inject object 6 as `0000000000 00000 n ` in xref and bump /Size to 7.
    let patched = s
        .replace("xref\n0 6\n", "xref\n0 7\n")
        .replace("trailer\n<< /Size 6", "0000000000 00000 n \ntrailer\n<< /Size 7");
    pdf = patched.into_bytes();
    let doc = Document::load_mem(&pdf).unwrap();
    assert!(doc.get_object((6, 0)).is_err());
    assert_eq!(doc.get_pages().len(), 1);
    assert!(doc.warnings.is_empty());
}

#[test]
fn repair_mode_prefers_later_objstm_over_older_top_level_object() {
    // P1 #5: an ObjStm appearing later in the file overrides an older top-level object with the same ID.
    let mut raw = Vec::new();
    raw.extend_from_slice(b"%PDF-1.5\n");
    raw.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    raw.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    // Older top-level page 3 with MediaBox [0 0 100 100]
    raw.extend_from_slice(b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>\nendobj\n");
    // Later ObjStm (object 10) redefining object 3 with MediaBox [0 0 612 792]
    let objstm_body = b"3 0 << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>";
    let header_len = b"3 0 ".len();
    raw.extend_from_slice(
        format!(
            "10 0 obj\n<< /Type /ObjStm /N 1 /First {header_len} /Length {} >>\nstream\n",
            objstm_body.len()
        )
        .as_bytes(),
    );
    raw.extend_from_slice(objstm_body);
    raw.extend_from_slice(b"\nendstream\nendobj\n");
    // Deliberately omit xref so repair() runs.

    let doc = Document::load_mem(&raw).unwrap();
    let page3 = doc.get_dictionary((3, 0)).unwrap();
    let mb = page3.get(b"MediaBox").unwrap().as_array().unwrap();
    assert_eq!(mb[2].as_i64().unwrap(), 612);
    assert_eq!(mb[3].as_i64().unwrap(), 792);
}

#[test]
fn writer_strips_crypt_filter_and_encrypt_and_linearized_objects() {
    let mut doc = Document::load_mem(&minimal_pdf(b"BT ET", "")).unwrap();
    // Simulate a decrypted document that still carries /Encrypt, /Linearized, and /Filter [/Crypt /FlateDecode].
    let mut enc_dict = Dictionary::new();
    enc_dict.set("Filter", Object::Name(b"Standard".to_vec()));
    let enc_id = doc.add_object(enc_dict);
    doc.trailer.set("Encrypt", Object::Reference(enc_id));

    let mut lin_dict = Dictionary::new();
    lin_dict.set("Linearized", 1);
    let lin_id = doc.add_object(lin_dict);

    let flated = filter::encode_flate(b"BT /F1 12 Tf (Clean) Tj ET").unwrap();
    let mut stm_dict = Dictionary::new();
    stm_dict.set(
        "Filter",
        Object::Array(vec![Object::Name(b"Crypt".to_vec()), Object::Name(b"FlateDecode".to_vec())]),
    );
    let mut crypt_parm = Dictionary::new();
    crypt_parm.set("Name", Object::Name(b"StdCF".to_vec()));
    stm_dict.set("DecodeParms", Object::Array(vec![Object::Dictionary(crypt_parm), Object::Null]));
    let stm_id = doc.add_object(Stream::new(stm_dict, flated));
    doc.get_dictionary_mut((3, 0)).unwrap().set("Contents", Object::Reference(stm_id));

    let mut saved = Vec::new();
    doc.save_to(&mut saved).unwrap();

    let reloaded = Document::load_mem(&saved).unwrap();
    assert!(!reloaded.trailer.has(b"Encrypt"));
    assert!(reloaded.get_object(enc_id).is_err());
    assert!(reloaded.get_object(lin_id).is_err());
    let s = reloaded.get_object(stm_id).unwrap().as_stream().unwrap();
    assert_eq!(s.dict.get(b"Filter").unwrap().as_name().unwrap(), b"FlateDecode");
    assert!(!s.dict.has(b"DecodeParms"));
    assert_eq!(s.decompressed_content().unwrap(), b"BT /F1 12 Tf (Clean) Tj ET");
}

#[test]
fn math_page_fixture_save_and_reload_roundtrip_trace_identical() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/math-page.pdf");
    let doc1 = Document::load(&fixture).unwrap();
    let p1 = doc1.get_pages();
    let trace1 = Tracer::new(&doc1).page(p1[&1]);
    assert_eq!(trace1.glyphs.len(), 632);

    let rd = brayer::rawdict_pages(fixture.to_str().unwrap()).unwrap();
    let char_count: usize = rd[0]["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|b| b["lines"].as_array().unwrap())
        .flat_map(|l| l["spans"].as_array().unwrap())
        .map(|s| s["chars"].as_array().unwrap().len())
        .sum();
    assert_eq!(char_count, 775);

    let mut saved = Vec::new();
    doc1.save_to(&mut saved).unwrap();

    let doc2 = Document::load_mem(&saved).unwrap();
    let p2 = doc2.get_pages();
    let trace2 = Tracer::new(&doc2).page(p2[&1]);
    assert_eq!(trace1.glyphs.len(), trace2.glyphs.len());
    for (a, b) in trace1.glyphs.iter().zip(&trace2.glyphs) {
        assert_eq!(a.code, b.code);
        assert!((a.x - b.x).abs() < 1e-5);
        assert!((a.y - b.y).abs() < 1e-5);
    }
}

fn build_pdf(objs: &[(u32, &str)]) -> Vec<u8> {
    let max_id = objs.iter().map(|(id, _)| *id).max().unwrap_or(0) as usize;
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = vec![None; max_id + 1];
    for &(id, body) in objs {
        offsets[id as usize] = Some(out.len());
        out.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref_off = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", max_id + 1).as_bytes());
    for off in &offsets[1..] {
        match off {
            Some(o) => out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes()),
            None => out.extend_from_slice(b"0000000000 65535 f \n"),
        }
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n", max_id + 1).as_bytes(),
    );
    out
}

#[test]
fn recursive_pattern_and_form_fanout_do_not_overflow_or_hang() {
    let pat_pdf = build_pdf(&[
        (1, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /Pattern << /P1 5 0 R >> >> /Contents 4 0 R >>",
        ),
        (4, "<< /Length 34 >>\nstream\n/Pattern cs /P1 scn 0 0 50 50 re f\nendstream"),
        (
            5,
            "<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] /XStep 10 /YStep 10 /Resources << /Pattern << /P1 5 0 R >> >> /Length 34 >>\nstream\n/Pattern cs /P1 scn 0 0 10 10 re f\nendstream",
        ),
    ]);
    let doc = Document::load_mem(&pat_pdf).expect("load recursive pattern pdf");
    let pages: Vec<_> = doc.get_pages().into_values().collect();
    let trace = Tracer::new(&doc).page(pages[0]);
    assert!(trace.notes.iter().any(|n| n.contains("pattern nested")));

    let mut owned: Vec<(u32, String)> = vec![
        (1, "<< /Type /Catalog /Pages 2 0 R >>".into()),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into()),
        (
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /XObject << /F0 10 0 R >> >> /Contents 4 0 R >>".into(),
        ),
        (4, "<< /Length 6 >>\nstream\n/F0 Do\nendstream".into()),
    ];
    for level in 0u32..7 {
        let obj_id = 10 + level;
        let next_id = obj_id + 1;
        let body = format!(
            "/F{0} Do /F{0} Do /F{0} Do /F{0} Do /F{0} Do /F{0} Do",
            level + 1
        );
        owned.push((
            obj_id,
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Resources << /XObject << /F{} {} 0 R >> >> /Length {} >>\nstream\n{}\nendstream",
                level + 1, next_id, body.len(), body
            ),
        ));
    }
    owned.push((
        17,
        "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length 13 >>\nstream\n0 0 5 5 re f\nendstream".into(),
    ));
    let refs: Vec<(u32, &str)> = owned.iter().map(|(id, s)| (*id, s.as_str())).collect();
    let form_pdf = build_pdf(&refs);
    let doc2 = Document::load_mem(&form_pdf).expect("load fanout form pdf");
    let pages2: Vec<_> = doc2.get_pages().into_values().collect();
    let trace2 = Tracer::new(&doc2).page(pages2[0]);
    assert!(trace2.events.len() <= 5000);
}

#[test]
fn annotation_appearance_stream_and_invalid_cropbox_are_handled() {
    let ap_stream = "BT /F1 10 Tf 2 4 Td (WidgetText) Tj ET";
    let ap_obj = format!(
        "<< /Type /XObject /Subtype /Form /BBox [0 0 100 20] /Resources << /Font << /F1 7 0 R >> >> /Length {} >>\nstream\n{}\nendstream",
        ap_stream.len(), ap_stream
    );
    let pdf = build_pdf(&[
        (1, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /CropBox [300 300 400 400] /Rotate 91 /Annots [5 0 R] /Contents 4 0 R >>",
        ),
        (4, "<< /Length 0 >>\nstream\n\nendstream"),
        (5, "<< /Type /Annot /Subtype /Widget /Rect [10 20 110 40] /AP << /N 6 0 R >> >>"),
        (6, ap_obj.as_str()),
        (7, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
    ]);
    let doc = Document::load_mem(&pdf).expect("load annot pdf");
    let pages: Vec<_> = doc.get_pages().into_values().collect();
    let (rect, rot) = brayer::interp::page_box(&doc, pages[0]);
    assert_eq!(rect, [0.0, 0.0, 200.0, 200.0]);
    assert_eq!(rot, 90);
    let trace = Tracer::new(&doc).page(pages[0]);
    let text: String = trace.glyphs.iter().filter_map(|g| char::from_u32(g.code)).collect();
    assert_eq!(text, "WidgetText");
}
