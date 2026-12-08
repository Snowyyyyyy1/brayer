//! [INPUT]: depends on `tiny-skia`, `zune-jpeg`, `hayro-jpeg2000`, `hayro-ccitt`, `hayro-jbig2`,
//!          `crate::pdf::{Document, Dictionary, Object, Stream, filter}`,
//!          `crate::render::{RenderError, MAX_IMAGE_PIXELS}`, and `crate::render::color::PdfColorSpace`
//! [OUTPUT]: provides `decode_image_xobject` and `decode_inline_image` returning premultiplied RGBA
//!           `tiny_skia::Pixmap` buffers with OOM bomb guards and integer downsampling for oversized scans
//! [POS]: PDF image XObject and inline image decoder in `src/render/`; called by `canvas.rs` for
//!        `Do` image XObjects and `BI`/`ID`/`EI` inline images
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::borrow::Cow;

use tiny_skia::{Pixmap, PremultipliedColorU8};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace as JpegColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions as JpegDecoderOptions;

use crate::pdf::{Dictionary, Document, Object, Stream, filter};
use crate::render::color::PdfColorSpace;
use crate::render::{MAX_IMAGE_PIXELS, RenderError};

/// Maximum recursion depth for nested `/SMask` or explicit `/Mask` image XObjects.
const MAX_MASK_DEPTH: usize = 4;

/// Maximum stack-allocated component count before falling back to heap vectors.
const INLINE_MAX_COMPONENTS: usize = 16;

/// Hard maximum width or height for any single PDF image (pre-allocation bomb guard).
const MAX_IMAGE_DIM: u32 = 65_535;

/// Hard maximum raw pixel count before any decompression or allocation (400M pixels).
/// Images between `MAX_IMAGE_PIXELS` (100M) and `MAX_RAW_IMAGE_PIXELS` (400M) are
/// integer-downsampled during rasterization if their packed byte stream fits in `MAX_DECODED_BYTES`.
const MAX_RAW_IMAGE_PIXELS: u64 = 400_000_000;

/// Maximum raw decoded byte stream size (64 MiB) permitted for oversized (`> MAX_IMAGE_PIXELS`)
/// packed images (such as 1-bit 600 DPI A2 scans) that will be decimated into a bounded `Pixmap`.
const MAX_DECODED_BYTES: usize = 64 * 1024 * 1024;

/// Maximum pixel count permitted for oversized `DCTDecode` JPEGs before stride downsampling.
const MAX_DCT_OVERSIZE_PIXELS: u64 = 200_000_000;

/// Maximum decoded byte buffer size (256 MiB) permitted for oversized `DCTDecode` JPEGs.
const MAX_DCT_OVERSIZE_BYTES: u64 = 256 * 1024 * 1024;

// ============================================================================
// Public Entry Points
// ============================================================================

/// Decodes a PDF Image XObject stream into a premultiplied RGBA8888 `tiny_skia::Pixmap`.
/// Returns `Ok(None)` for empty/zero-dimension images, and `Err(RenderError)` for OOM bombs or
/// unrecoverable codec errors.
pub fn decode_image_xobject(
    doc: &Document,
    stream: &Stream,
    resources: &[&Dictionary],
    fill_rgb: [f32; 3],
    fill_alpha: f32,
) -> Result<Option<Pixmap>, RenderError> {
    decode_image_impl(
        doc,
        &stream.dict,
        &stream.content,
        resources,
        fill_rgb,
        fill_alpha,
        false,
        0,
    )
}

/// Decodes a PDF inline image (`BI` .. `ID` .. `EI`), expanding abbreviated dictionary keys,
/// color space names, and filter names per ISO 32000-1 Tables 93-94.
pub fn decode_inline_image(
    doc: &Document,
    dict: &Dictionary,
    raw_data: &[u8],
    resources: &[&Dictionary],
    fill_rgb: [f32; 3],
    fill_alpha: f32,
) -> Result<Option<Pixmap>, RenderError> {
    let normalized = normalize_inline_dict(dict);
    decode_image_impl(
        doc,
        &normalized,
        raw_data,
        resources,
        fill_rgb,
        fill_alpha,
        true,
        0,
    )
}

// ============================================================================
// Core Image Decoding Pipeline
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn decode_image_impl(
    doc: &Document,
    dict: &Dictionary,
    raw_data: &[u8],
    resources: &[&Dictionary],
    fill_rgb: [f32; 3],
    fill_alpha: f32,
    is_inline: bool,
    depth: usize,
) -> Result<Option<Pixmap>, RenderError> {
    if depth > MAX_MASK_DEPTH {
        return Err(RenderError(
            "image mask recursion exceeded maximum depth".to_string(),
        ));
    }

    let is_image_mask = resolve_bool(doc, dict, b"ImageMask").unwrap_or(false);

    // Step 1: OOM bomb protection BEFORE decompressing or allocating anything.
    let Some((pdf_w, pdf_h)) = parse_validated_dimensions(doc, dict, resources, is_image_mask)? else {
        return Ok(None);
    };

    let fill_rgb = [
        clamp_unit(fill_rgb[0]),
        clamp_unit(fill_rgb[1]),
        clamp_unit(fill_rgb[2]),
    ];
    let fill_alpha = clamp_unit(fill_alpha);

    // Step 2: Run the filter pipeline (general pre-filters + terminal image codecs).
    let decoded = run_filter_pipeline(doc, dict, raw_data, pdf_w, pdf_h)?;

    let width = decoded.width;
    let height = decoded.height;
    validate_hard_dimensions(width, height)?;
    let step = compute_downsample_step(width, height, MAX_IMAGE_PIXELS);
    let out_w = width.div_ceil(step);
    let out_h = height.div_ceil(step);
    validate_pixel_budget(out_w, out_h)?;

    // Step 3: Stencil mask fast path (`/ImageMask true`).
    if is_image_mask {
        return decode_stencil_mask(doc, dict, &decoded, fill_rgb, fill_alpha, step).map(Some);
    }

    // Step 4: Resolve color space, bits per component, and `/Decode` array.
    let (cs, n_comp) = resolve_color_space(doc, dict, resources, &decoded);
    let bpc = resolve_bpc(doc, dict, &decoded)?;
    let decode_ranges = resolve_decode_array(doc, dict, &cs, n_comp, bpc);

    // Step 5: Resolve transparency masks (`/SMask`, JPX `/SMaskInData`, or `/Mask`).
    let mut soft_mask: Option<SoftMaskData> = None;
    let mut color_key_mask: Option<Vec<(i64, i64)>> = None;
    let mut explicit_mask: Option<ExplicitMaskData> = None;

    if !is_inline
        && let Ok(smask_obj) = dict.get(b"SMask")
        && let Ok((_, Object::Stream(smask_stream))) = doc.dereference(smask_obj)
    {
        soft_mask = decode_soft_mask(doc, smask_stream, depth + 1)?;
    }

    // JPX embedded opacity channel (`/SMaskInData 1` or `2`) when no explicit `/SMask`.
    if soft_mask.is_none()
        && let Some(ref jpx_alpha) = decoded.jpx_alpha
    {
        let smask_in_data = resolve_int(doc, dict, b"SMaskInData").unwrap_or(0);
        if smask_in_data == 1 || smask_in_data == 2 {
            let alpha_f32: Vec<f32> = jpx_alpha.iter().map(|&v| f32::from(v) / 255.0).collect();
            let matte = if smask_in_data == 2 {
                Some(vec![0.0f32; n_comp])
            } else {
                None
            };
            soft_mask = Some(SoftMaskData {
                width,
                height,
                alpha: alpha_f32,
                matte,
            });
        }
    }

    // ISO 32000-1 Table 89: `/Mask` is ignored when `/SMask` is present.
    if soft_mask.is_none()
        && let Ok(mask_obj) = dict.get(b"Mask")
        && let Ok((_, resolved_mask)) = doc.dereference(mask_obj)
    {
        match resolved_mask {
            Object::Array(arr) => {
                color_key_mask = parse_color_key_mask(doc, arr, n_comp);
            }
            Object::Stream(mask_stream) if !is_inline => {
                explicit_mask = decode_explicit_mask(doc, mask_stream, depth + 1)?;
            }
            _ => {}
        }
    }

    // Step 6: Unpack samples, apply `/Decode`, `/Matte`, color space, masks, and premultiply.
    let pixmap = rasterize_color_image(
        &decoded.data,
        width,
        height,
        step,
        bpc,
        &cs,
        n_comp,
        &decode_ranges,
        soft_mask.as_ref(),
        color_key_mask.as_deref(),
        explicit_mask.as_ref(),
        fill_alpha,
    )?;

    Ok(Some(pixmap))
}

// ============================================================================
// Inline Image Normalization (ISO 32000-1 Tables 93 & 94)
// ============================================================================

fn normalize_inline_dict(dict: &Dictionary) -> Dictionary {
    let mut out = Dictionary::with_capacity(dict.len());
    for (key, val) in dict.iter() {
        let full_key: &[u8] = match key {
            b"W" => b"Width",
            b"H" => b"Height",
            b"BPC" => b"BitsPerComponent",
            b"CS" => b"ColorSpace",
            b"F" => b"Filter",
            b"DP" => b"DecodeParms",
            b"D" => b"Decode",
            b"IM" => b"ImageMask",
            b"I" => b"Interpolate",
            b"L" => b"Length",
            other => other,
        };
        let normalized_val = match full_key {
            b"ColorSpace" => normalize_inline_colorspace(val),
            b"Filter" => normalize_inline_filter_obj(val),
            _ => val.clone(),
        };
        // Full keys take precedence if both abbreviated and full keys somehow coexist.
        if !out.has(full_key) || key == full_key {
            out.set(full_key, normalized_val);
        }
    }
    out
}

fn normalize_inline_colorspace(obj: &Object) -> Object {
    match obj {
        Object::Name(name) => Object::Name(expand_inline_cs_name(name).to_vec()),
        Object::Array(items) => {
            let expanded = items
                .iter()
                .enumerate()
                .map(|(i, item)| {
                    if i <= 1 {
                        normalize_inline_colorspace(item)
                    } else {
                        item.clone()
                    }
                })
                .collect();
            Object::Array(expanded)
        }
        other => other.clone(),
    }
}

fn expand_inline_cs_name(name: &[u8]) -> &[u8] {
    match name {
        b"G" => b"DeviceGray",
        b"RGB" => b"DeviceRGB",
        b"CMYK" => b"DeviceCMYK",
        b"I" => b"Indexed",
        other => other,
    }
}

fn normalize_inline_filter_obj(obj: &Object) -> Object {
    match obj {
        Object::Name(name) => Object::Name(expand_filter_name(name).to_vec()),
        Object::Array(items) => Object::Array(
            items
                .iter()
                .map(|item| match item {
                    Object::Name(name) => Object::Name(expand_filter_name(name).to_vec()),
                    other => other.clone(),
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

fn expand_filter_name(name: &[u8]) -> &[u8] {
    match name {
        b"AHx" => b"ASCIIHexDecode",
        b"A85" => b"ASCII85Decode",
        b"LZW" => b"LZWDecode",
        b"Fl" => b"FlateDecode",
        b"RL" => b"RunLengthDecode",
        b"CCF" => b"CCITTFaxDecode",
        b"DCT" => b"DCTDecode",
        other => other,
    }
}

// ============================================================================
// Filter Pipeline & Codec Decoders
// ============================================================================

struct DecodedStream {
    data: Vec<u8>,
    width: u32,
    height: u32,
    /// Set by self-describing codecs (DCT/JPX = 8, CCITT/JBIG2 = 1).
    forced_bpc: Option<u8>,
    /// Set by multi-channel codecs (DCT/JPX) with their decoded color channel count.
    decoded_channels: Option<usize>,
    /// Embedded or inferred PDF color space name when `/ColorSpace` is omitted.
    inferred_cs: Option<&'static [u8]>,
    /// Optional 8-bit opacity plane decoded from a JPX codestream.
    jpx_alpha: Option<Vec<u8>>,
}

fn run_filter_pipeline(
    doc: &Document,
    dict: &Dictionary,
    raw_data: &[u8],
    pdf_w: u32,
    pdf_h: u32,
) -> Result<DecodedStream, RenderError> {
    let stages = collect_filter_stages(doc, dict)?;
    if stages.is_empty() {
        return Ok(DecodedStream {
            data: raw_data.to_vec(),
            width: pdf_w,
            height: pdf_h,
            forced_bpc: None,
            decoded_channels: None,
            inferred_cs: None,
            jpx_alpha: None,
        });
    }

    let mut current: Cow<'_, [u8]> = Cow::Borrowed(raw_data);
    let mut width = pdf_w;
    let mut height = pdf_h;
    let mut forced_bpc: Option<u8> = None;
    let mut decoded_channels: Option<usize> = None;
    let mut inferred_cs: Option<&'static [u8]> = None;
    let mut jpx_alpha: Option<Vec<u8>> = None;

    for (name, parms) in stages {
        let canonical = expand_filter_name(&name);
        match canonical {
            b"FlateDecode"
            | b"LZWDecode"
            | b"ASCII85Decode"
            | b"ASCIIHexDecode"
            | b"RunLengthDecode"
            | b"Crypt" => {
                let mut stage_dict = Dictionary::new();
                stage_dict.set("Filter", Object::Name(canonical.to_vec()));
                if let Some(p) = parms {
                    stage_dict.set("DecodeParms", Object::Dictionary(p));
                }
                let (next, _warn) = filter::decode(&stage_dict, &current)
                    .map_err(|e| RenderError(format!("pre-filter decode failed: {e}")))?;
                current = Cow::Owned(next);
            }
            b"DCTDecode" => {
                let dct = decode_dct(&current, parms.as_ref(), doc)?;
                width = dct.width;
                height = dct.height;
                forced_bpc = Some(8);
                decoded_channels = Some(dct.channels);
                inferred_cs = Some(dct.inferred_cs);
                current = Cow::Owned(dct.data);
            }
            b"JPXDecode" => {
                let jpx = decode_jpx(&current)?;
                width = jpx.width;
                height = jpx.height;
                forced_bpc = Some(8);
                decoded_channels = Some(jpx.color_channels);
                inferred_cs = Some(jpx.inferred_cs);
                jpx_alpha = jpx.alpha;
                current = Cow::Owned(jpx.color_data);
            }
            b"CCITTFaxDecode" => {
                let ccitt = decode_ccitt(&current, parms.as_ref(), doc, width, height)?;
                forced_bpc = Some(1);
                current = Cow::Owned(ccitt);
            }
            b"JBIG2Decode" => {
                let jbig2 = decode_jbig2(&current, parms.as_ref(), doc)?;
                width = jbig2.width;
                height = jbig2.height;
                forced_bpc = Some(1);
                current = Cow::Owned(jbig2.data);
            }
            other => {
                return Err(RenderError(format!(
                    "unsupported image filter: {}",
                    String::from_utf8_lossy(other)
                )));
            }
        }
    }

    Ok(DecodedStream {
        data: current.into_owned(),
        width,
        height,
        forced_bpc,
        decoded_channels,
        inferred_cs,
        jpx_alpha,
    })
}

fn collect_filter_stages(
    doc: &Document,
    dict: &Dictionary,
) -> Result<Vec<(Vec<u8>, Option<Dictionary>)>, RenderError> {
    let filter_obj = match dict.get(b"Filter").or_else(|_| dict.get(b"F")) {
        Ok(obj) => match doc.dereference(obj) {
            Ok((_, resolved)) if !resolved.is_null() => resolved,
            _ => return Ok(Vec::new()),
        },
        Err(_) => return Ok(Vec::new()),
    };

    let parms_obj = dict
        .get(b"DecodeParms")
        .or_else(|_| dict.get(b"DP"))
        .ok()
        .and_then(|o| doc.dereference(o).ok())
        .map(|(_, r)| r)
        .filter(|r| !r.is_null());

    match filter_obj {
        Object::Name(name) => {
            let parms = resolve_parms_at(doc, parms_obj, 0);
            Ok(vec![(name.clone(), parms)])
        }
        Object::Array(items) => {
            let mut stages = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                let (_, resolved) = doc.dereference(item)?;
                match resolved {
                    Object::Null => continue,
                    Object::Name(name) => {
                        let parms = resolve_parms_at(doc, parms_obj, i);
                        stages.push((name.clone(), parms));
                    }
                    _ => {
                        return Err(RenderError(
                            "invalid /Filter array element in image dictionary".to_string(),
                        ));
                    }
                }
            }
            Ok(stages)
        }
        _ => Err(RenderError(
            "invalid /Filter entry in image dictionary".to_string(),
        )),
    }
}

fn resolve_parms_at(
    doc: &Document,
    parms_obj: Option<&Object>,
    idx: usize,
) -> Option<Dictionary> {
    match parms_obj? {
        Object::Dictionary(d) if idx == 0 => Some(d.clone()),
        Object::Array(arr) => {
            let entry = arr.get(idx)?;
            let (_, resolved) = doc.dereference(entry).ok()?;
            resolved.as_dict().ok().cloned()
        }
        _ => None,
    }
}

// ----------------------------------------------------------------------------
// DCTDecode (JPEG via zune-jpeg)
// ----------------------------------------------------------------------------

struct DctResult {
    data: Vec<u8>,
    width: u32,
    height: u32,
    channels: usize,
    inferred_cs: &'static [u8],
}

fn decode_dct(
    raw: &[u8],
    parms: Option<&Dictionary>,
    doc: &Document,
) -> Result<DctResult, RenderError> {
    // Skip occasional leading whitespace/padding bytes before JPEG SOI (0xFF 0xD8).
    let jpeg_slice = find_jpeg_soi(raw).unwrap_or(raw);

    let app14 = inspect_jpeg_app14(jpeg_slice);
    let pdf_color_transform = parms.and_then(|d| resolve_int(doc, d, b"ColorTransform"));

    let base_opts = JpegDecoderOptions::new_fast()
        .set_max_width(65535)
        .set_max_height(65535);

    // Probe headers first so we can enforce MAX_IMAGE_PIXELS and choose the exact output
    // colorspace (preserving native CMYK/YCCK/Luma/RGB for PDF's /ColorSpace + /Decode).
    let mut probe = JpegDecoder::new_with_options(ZCursor::new(jpeg_slice), base_opts);
    probe
        .decode_headers()
        .map_err(|e| RenderError(format!("DCTDecode header error: {e}")))?;

    let info = probe
        .info()
        .ok_or_else(|| RenderError("DCTDecode missing JPEG header info".to_string()))?;
    let width = u32::from(info.width);
    let height = u32::from(info.height);
    let n_comp = usize::from(info.components);
    validate_dct_budget(width, height, n_comp)?;
    let detected_in_cs = probe.input_colorspace().unwrap_or(JpegColorSpace::YCbCr);

    // Per ISO 32000-1 §7.4.8: Adobe APP14 marker overrides /DecodeParms /ColorTransform.
    // Work around zune-jpeg 0.5.15 quirk where 3-component APP14 transform=0 sets
    // input_colorspace=CMYK and then errors with MultiBand(3): patch transform byte to 1
    // and request ColorSpace::YCbCr so zune-jpeg copies the 3 raw channels untouched.
    let mut patched_storage: Option<Vec<u8>> = None;
    let mut convert_ycck_to_cmyk = false;

    let (out_cs, inferred_cs): (JpegColorSpace, &'static [u8]) = match n_comp {
        1 => (JpegColorSpace::Luma, b"DeviceGray"),
        3 => {
            let apply_ycbcr = match app14 {
                Some((_, 0)) => false,
                Some((_, _)) => true,
                None if detected_in_cs == JpegColorSpace::RGB => false,
                None => pdf_color_transform.unwrap_or(1) != 0,
            };
            if apply_ycbcr {
                (JpegColorSpace::RGB, b"DeviceRGB")
            } else if let Some((offset, 0)) = app14 {
                let mut copy = jpeg_slice.to_vec();
                if let Some(slot) = copy.get_mut(offset) {
                    *slot = 1;
                }
                patched_storage = Some(copy);
                (JpegColorSpace::YCbCr, b"DeviceRGB")
            } else if detected_in_cs == JpegColorSpace::RGB {
                (JpegColorSpace::RGB, b"DeviceRGB")
            } else {
                // input == output == YCbCr copies 3 raw channels without conversion.
                (JpegColorSpace::YCbCr, b"DeviceRGB")
            }
        }
        4 => {
            let is_ycck = match app14 {
                Some((_, 2)) => true,
                Some((_, 0)) => false,
                Some((_, _)) => false,
                None => pdf_color_transform.unwrap_or(0) != 0,
            };
            convert_ycck_to_cmyk = is_ycck;
            // Request matching input colorspace so zune-jpeg preserves raw 4 channels verbatim.
            let target_cs = if detected_in_cs == JpegColorSpace::YCCK {
                JpegColorSpace::YCCK
            } else {
                JpegColorSpace::CMYK
            };
            (target_cs, b"DeviceCMYK")
        }
        other => {
            return Err(RenderError(format!(
                "DCTDecode unsupported component count: {other}"
            )));
        }
    };

    let decode_opts = base_opts.jpeg_set_out_colorspace(out_cs);
    let mut pixels = if let Some(ref patched) = patched_storage {
        let mut dec = JpegDecoder::new_with_options(ZCursor::new(patched.as_slice()), decode_opts);
        dec.decode()
            .map_err(|e| RenderError(format!("DCTDecode failed: {e}")))?
    } else {
        probe.set_options(decode_opts);
        probe
            .decode()
            .map_err(|e| RenderError(format!("DCTDecode failed: {e}")))?
    };

    if convert_ycck_to_cmyk && n_comp == 4 {
        ycck_to_cmyk_in_place(&mut pixels);
    }

    Ok(DctResult {
        data: pixels,
        width,
        height,
        channels: n_comp,
        inferred_cs,
    })
}

/// Finds JPEG SOI (`0xFF 0xD8`) within the leading 64 bytes of a stream.
fn find_jpeg_soi(data: &[u8]) -> Option<&[u8]> {
    let limit = data.len().min(66);
    for i in 0..limit.saturating_sub(1) {
        if data[i] == 0xFF && data[i + 1] == 0xD8 {
            return Some(&data[i..]);
        }
    }
    None
}

/// Scans JPEG header markers up to SOS (`0xFFDA`) for an Adobe APP14 segment (`0xFFEE`),
/// returning `(byte_offset_of_transform, transform_value)`.
fn inspect_jpeg_app14(data: &[u8]) -> Option<(usize, u8)> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return None;
    }
    let mut pos = 2usize;
    while pos + 1 < data.len() {
        while pos < data.len() && data[pos] != 0xFF {
            pos += 1;
        }
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            break;
        }
        let marker = data[pos];
        pos += 1;
        // Standalone markers without a length field.
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD9).contains(&marker) {
            if marker == 0xD9 {
                break;
            }
            continue;
        }
        // Start of Scan: stop scanning headers.
        if marker == 0xDA {
            break;
        }
        if pos + 2 > data.len() {
            break;
        }
        let seg_len = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
        if seg_len < 2 || pos + seg_len > data.len() {
            break;
        }
        let payload_start = pos + 2;
        let payload_len = seg_len - 2;
        if marker == 0xEE
            && payload_len >= 12
            && &data[payload_start..payload_start + 5] == b"Adobe"
        {
            let transform_offset = payload_start + 11;
            return Some((transform_offset, data[transform_offset]));
        }
        pos += seg_len;
    }
    None
}

/// Converts interleaved 8-bit Adobe YCCK `[Y, Cb, Cr, K]` in place to CMYK `[C, M, Y, K]`
/// following libjpeg's `ycck_cmyk_convert`: `R,G,B = YCbCr->RGB(Y,Cb,Cr)`, then `C,M,Y = 255 - R,G,B`.
/// This is the exact inverse of `cmyk_ycck_convert` for both normal and Adobe-inverted CMYK.
fn ycck_to_cmyk_in_place(pixels: &mut [u8]) {
    for px in pixels.chunks_exact_mut(4) {
        let y = f32::from(px[0]);
        let cb = f32::from(px[1]) - 128.0;
        let cr = f32::from(px[2]) - 128.0;
        let r = (y + 1.402 * cr).clamp(0.0, 255.0);
        let g = (y - 0.344136 * cb - 0.714136 * cr).clamp(0.0, 255.0);
        let b = (y + 1.772 * cb).clamp(0.0, 255.0);
        px[0] = (255.0 - r).round() as u8;
        px[1] = (255.0 - g).round() as u8;
        px[2] = (255.0 - b).round() as u8;
        // px[3] (K) passes through unchanged so PDF `/Decode` applies uniformly.
    }
}

// ----------------------------------------------------------------------------
// JPXDecode (JPEG 2000 via hayro-jpeg2000)
// ----------------------------------------------------------------------------

struct JpxResult {
    color_data: Vec<u8>,
    width: u32,
    height: u32,
    color_channels: usize,
    inferred_cs: &'static [u8],
    alpha: Option<Vec<u8>>,
}

fn decode_jpx(data: &[u8]) -> Result<JpxResult, RenderError> {
    let settings = hayro_jpeg2000::DecodeSettings {
        resolve_palette_indices: true,
        strict: false,
        target_resolution: None,
    };
    let image = hayro_jpeg2000::Image::new(data, &settings)
        .map_err(|e| RenderError(format!("JPXDecode parse error: {e:?}")))?;

    let width = image.width();
    let height = image.height();
    validate_pixel_budget(width, height)?;

    let has_alpha = image.has_alpha();
    let inferred_cs: &'static [u8] = match image.color_space() {
        hayro_jpeg2000::ColorSpace::Gray => b"DeviceGray",
        hayro_jpeg2000::ColorSpace::RGB => b"DeviceRGB",
        hayro_jpeg2000::ColorSpace::CMYK => b"DeviceCMYK",
        hayro_jpeg2000::ColorSpace::Unknown { num_channels }
        | hayro_jpeg2000::ColorSpace::Icc { num_channels, .. } => match num_channels {
            1 => b"DeviceGray",
            4 => b"DeviceCMYK",
            _ => b"DeviceRGB",
        },
    };

    let mut ctx = hayro_jpeg2000::DecoderContext::default();
    let decoded = image
        .decode(&mut ctx)
        .map_err(|e| RenderError(format!("JPXDecode decode error: {e:?}")))?;

    let total_channels = decoded.components().len();
    if total_channels == 0 {
        return Err(RenderError("JPXDecode produced zero channels".to_string()));
    }

    let raw_u8 = decoded.data_u8();
    let (color_channels, color_data, alpha) = if has_alpha && total_channels >= 2 {
        let color_ch = total_channels - 1;
        let px_count = raw_u8.len() / total_channels;
        let mut color = Vec::with_capacity(px_count * color_ch);
        let mut alpha_buf = Vec::with_capacity(px_count);
        for px in raw_u8.chunks_exact(total_channels) {
            color.extend_from_slice(&px[..color_ch]);
            alpha_buf.push(px[color_ch]);
        }
        (color_ch, color, Some(alpha_buf))
    } else {
        (total_channels, raw_u8, None)
    };

    Ok(JpxResult {
        color_data,
        width,
        height,
        color_channels,
        inferred_cs,
        alpha,
    })
}

// ----------------------------------------------------------------------------
// CCITTFaxDecode (Group 3 / Group 4 via hayro-ccitt)
// ----------------------------------------------------------------------------

fn decode_ccitt(
    data: &[u8],
    parms: Option<&Dictionary>,
    doc: &Document,
    pdf_w: u32,
    pdf_h: u32,
) -> Result<Vec<u8>, RenderError> {
    let k = parms
        .and_then(|d| resolve_int(doc, d, b"K"))
        .unwrap_or(0);
    let end_of_line = parms
        .and_then(|d| resolve_bool(doc, d, b"EndOfLine"))
        .unwrap_or(false);
    let byte_align = parms
        .and_then(|d| resolve_bool(doc, d, b"EncodedByteAlign"))
        .unwrap_or(false);
    let columns = parms
        .and_then(|d| resolve_int(doc, d, b"Columns"))
        .filter(|&v| v > 0)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(pdf_w);
    let rows_parm = parms
        .and_then(|d| resolve_int(doc, d, b"Rows"))
        .filter(|&v| v > 0)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(pdf_h);
    let end_of_block = parms
        .and_then(|d| resolve_bool(doc, d, b"EndOfBlock"))
        .unwrap_or(true);
    let black_is_1 = parms
        .and_then(|d| resolve_bool(doc, d, b"BlackIs1"))
        .unwrap_or(false);

    // Cap fax decode rows at pdf_h so a bogus huge /Rows cannot burn CPU or RAM.
    let decode_rows = rows_parm.min(pdf_h);
    validate_packed_1bit_budget(columns, decode_rows)?;

    let encoding = if k < 0 {
        hayro_ccitt::EncodingMode::Group4
    } else if k == 0 {
        hayro_ccitt::EncodingMode::Group3_1D
    } else {
        hayro_ccitt::EncodingMode::Group3_2D
    };

    let settings = hayro_ccitt::DecodeSettings {
        columns,
        rows: decode_rows,
        end_of_block,
        end_of_line,
        rows_are_byte_aligned: byte_align,
        encoding,
        strict: false,
    };

    let mut ctx = hayro_ccitt::DecoderContext::new(settings);
    let mut sink = CcittBitSink::new(pdf_w, pdf_h, black_is_1);

    let decode_res = hayro_ccitt::decode(data, &mut sink, &mut ctx);
    if let Err(err) = decode_res
        && sink.rows_written == 0
    {
        return Err(RenderError(format!("CCITTFaxDecode failed: {err:?}")));
    }

    Ok(sink.buf)
}

/// Packs `hayro-ccitt` run-change rows into PDF 1-bpc MSB-first byte-aligned scanlines.
/// Per ISO 32000-1 Table 11:
/// - `black_is_1 == false` (default): bit 0 = black, bit 1 = white.
/// - `black_is_1 == true`: bit 1 = black, bit 0 = white.
struct CcittBitSink {
    width: u32,
    height: u32,
    row_bytes: usize,
    black_is_1: bool,
    rows_written: u32,
    buf: Vec<u8>,
}

impl CcittBitSink {
    fn new(width: u32, height: u32, black_is_1: bool) -> Self {
        let row_bytes = (width as usize).div_ceil(8);
        // Pre-fill every pixel with white: 0xFF when BlackIs1=false, 0x00 when BlackIs1=true.
        let white_fill = if black_is_1 { 0x00u8 } else { 0xFFu8 };
        let total_bytes = row_bytes.saturating_mul(height as usize);
        Self {
            width,
            height,
            row_bytes,
            black_is_1,
            rows_written: 0,
            buf: vec![white_fill; total_bytes],
        }
    }

    #[inline]
    fn paint_black_span(&mut self, row: u32, start: u32, end: u32) {
        let start = start.min(self.width) as usize;
        let end = end.min(self.width) as usize;
        if start >= end {
            return;
        }
        let row_off = (row as usize) * self.row_bytes;
        let row_slice = &mut self.buf[row_off..row_off + self.row_bytes];
        for x in start..end {
            let byte_idx = x >> 3;
            let bit_mask = 1u8 << (7 - (x & 7));
            if self.black_is_1 {
                row_slice[byte_idx] |= bit_mask;
            } else {
                row_slice[byte_idx] &= !bit_mask;
            }
        }
    }
}

impl hayro_ccitt::Decoder for CcittBitSink {
    fn push_row(&mut self, changes: &[u32]) {
        if self.rows_written >= self.height {
            return;
        }
        let row = self.rows_written;
        self.rows_written += 1;

        // Each row starts white: [changes[0], changes[1]) is black, [changes[2], changes[3]) is black, ...
        let mut idx = 0usize;
        while idx < changes.len() {
            let start = changes[idx];
            let end = changes.get(idx + 1).copied().unwrap_or(self.width);
            self.paint_black_span(row, start, end);
            idx += 2;
        }
    }
}

// ----------------------------------------------------------------------------
// JBIG2Decode (via hayro-jbig2)
// ----------------------------------------------------------------------------

struct Jbig2Result {
    data: Vec<u8>,
    width: u32,
    height: u32,
}

fn decode_jbig2(
    data: &[u8],
    parms: Option<&Dictionary>,
    doc: &Document,
) -> Result<Jbig2Result, RenderError> {
    let settings = hayro_jbig2::DecodeSettings { strict: false };

    let globals = if let Some(p) = parms
        && let Ok(g_obj) = p.get(b"JBIG2Globals")
        && let Ok((_, Object::Stream(g_stream))) = doc.dereference(g_obj)
    {
        let g_bytes = g_stream
            .decompressed_content()
            .map_err(|e| RenderError(format!("JBIG2Globals decompression failed: {e}")))?;
        Some(
            hayro_jbig2::Globals::new(&g_bytes, &settings)
                .map_err(|e| RenderError(format!("JBIG2Globals parse failed: {e:?}")))?,
        )
    } else {
        None
    };

    let page = hayro_jbig2::Page::new_embedded(data, globals.as_ref(), &settings)
        .map_err(|e| RenderError(format!("JBIG2Decode parse failed: {e:?}")))?;

    let width = page.width();
    let height = page.height();
    validate_packed_1bit_budget(width, height)?;

    let mut sink = Jbig2BitSink::new(width, height);
    page.decode(&mut sink)
        .map_err(|e| RenderError(format!("JBIG2Decode decode failed: {e:?}")))?;

    Ok(Jbig2Result {
        data: sink.finish(),
        width,
        height,
    })
}

/// Collects `hayro-jbig2` pixels into PDF 1-bpc MSB-first byte-aligned rows.
/// Per ISO 32000-1 §7.4.7, JBIG2 bit polarity (`1 = black, 0 = white`) is inverted for PDF
/// (`0 = black, 1 = white`) so default `/Decode [0 1]` renders black text on white background.
struct Jbig2BitSink {
    row_bytes: usize,
    max_bytes: usize,
    buf: Vec<u8>,
    cur_byte: u8,
    cur_bit: u8,
}

impl Jbig2BitSink {
    fn new(width: u32, height: u32) -> Self {
        let row_bytes = (width as usize).div_ceil(8);
        let max_bytes = row_bytes.saturating_mul(height as usize);
        Self {
            row_bytes,
            max_bytes,
            buf: Vec::with_capacity(max_bytes),
            cur_byte: 0,
            cur_bit: 0,
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.cur_bit > 0 && self.buf.len() < self.max_bytes {
            self.buf.push(self.cur_byte);
        }
        if self.buf.len() < self.max_bytes {
            // Pad any missing trailing rows with white (0xFF).
            self.buf.resize(self.max_bytes, 0xFF);
        }
        self.buf
    }
}

impl hayro_jbig2::Decoder for Jbig2BitSink {
    fn push_pixel(&mut self, black: bool) {
        if !black {
            // White -> bit 1 in PDF polarity.
            self.cur_byte |= 1u8 << (7 - self.cur_bit);
        }
        self.cur_bit += 1;
        if self.cur_bit == 8 {
            if self.buf.len() < self.max_bytes {
                self.buf.push(self.cur_byte);
            }
            self.cur_byte = 0;
            self.cur_bit = 0;
        }
    }

    fn push_pixel_chunk(&mut self, black: bool, chunk_count: u32) {
        // Guaranteed byte-aligned by hayro-jbig2.
        let fill = if black { 0x00u8 } else { 0xFFu8 };
        let remaining = self.max_bytes.saturating_sub(self.buf.len());
        let to_push = (chunk_count as usize).min(remaining);
        self.buf.resize(self.buf.len() + to_push, fill);
    }

    fn next_line(&mut self) {
        if self.cur_bit > 0 {
            if self.buf.len() < self.max_bytes {
                self.buf.push(self.cur_byte);
            }
            self.cur_byte = 0;
            self.cur_bit = 0;
        }
        // Align to row_bytes if a line emitted fewer bytes than expected.
        let rem = self.buf.len() % self.row_bytes.max(1);
        if rem != 0 {
            let pad = (self.row_bytes - rem).min(self.max_bytes.saturating_sub(self.buf.len()));
            self.buf.resize(self.buf.len() + pad, 0xFF);
        }
    }
}

// ============================================================================
// Stencil Masks (`/ImageMask true`)
// ============================================================================

fn decode_stencil_mask(
    doc: &Document,
    dict: &Dictionary,
    decoded: &DecodedStream,
    fill_rgb: [f32; 3],
    fill_alpha: f32,
    step: u32,
) -> Result<Pixmap, RenderError> {
    let width = decoded.width;
    let height = decoded.height;
    let step = step.max(1);
    let out_w = width.div_ceil(step);
    let out_h = height.div_ceil(step);
    let mut pixmap = Pixmap::new(out_w, out_h)
        .ok_or_else(|| RenderError(format!("failed to allocate {out_w}x{out_h} pixmap")))?;

    let (d0, d1) = parse_two_element_decode(doc, dict).unwrap_or((0.0, 1.0));
    let painted = make_premultiplied(fill_rgb, fill_alpha);

    let bpc = decoded.forced_bpc.unwrap_or(1);
    let stride = if bpc == 1 {
        (width as usize).div_ceil(8)
    } else {
        (width as usize).saturating_mul(decoded.decoded_channels.unwrap_or(1))
    };

    let pixels = pixmap.pixels_mut();
    let step_usize = step as usize;
    let out_w_usize = out_w as usize;

    if step == 1 {
        for y in 0..height as usize {
            let row = decoded.data.get(y * stride..).unwrap_or(&[]);
            let dst_row = &mut pixels[y * out_w_usize..(y + 1) * out_w_usize];
            for (x, dst) in dst_row.iter_mut().enumerate() {
                let sample = if bpc == 1 {
                    let byte = *row.get(x >> 3).unwrap_or(&0);
                    f32::from((byte >> (7 - (x & 7))) & 1)
                } else {
                    let ch = decoded.decoded_channels.unwrap_or(1);
                    let byte = *row.get(x * ch).unwrap_or(&0);
                    f32::from(byte) / 255.0
                };
                // ISO 32000-1 §8.9.6.2: decoded 0 paints fill_rgb; decoded 1 is transparent.
                let v = d0 + sample * (d1 - d0);
                *dst = if v < 0.5 {
                    painted
                } else {
                    PremultipliedColorU8::TRANSPARENT
                };
            }
        }
    } else {
        // Box-average coverage over each `step x step` block so thin 1-bit strokes survive downsampling.
        let w_usize = width as usize;
        let h_usize = height as usize;
        for oy in 0..out_h as usize {
            let sy0 = oy * step_usize;
            let sy1 = (sy0 + step_usize).min(h_usize);
            let dst_row = &mut pixels[oy * out_w_usize..(oy + 1) * out_w_usize];
            for (ox, dst) in dst_row.iter_mut().enumerate() {
                let sx0 = ox * step_usize;
                let sx1 = (sx0 + step_usize).min(w_usize);
                let mut painted_cnt = 0u32;
                let mut total_cnt = 0u32;
                for sy in sy0..sy1 {
                    let row = decoded.data.get(sy * stride..).unwrap_or(&[]);
                    for sx in sx0..sx1 {
                        let sample = if bpc == 1 {
                            let byte = *row.get(sx >> 3).unwrap_or(&0);
                            f32::from((byte >> (7 - (sx & 7))) & 1)
                        } else {
                            let ch = decoded.decoded_channels.unwrap_or(1);
                            let byte = *row.get(sx * ch).unwrap_or(&0);
                            f32::from(byte) / 255.0
                        };
                        let v = d0 + sample * (d1 - d0);
                        if v < 0.5 {
                            painted_cnt += 1;
                        }
                        total_cnt += 1;
                    }
                }
                if painted_cnt == 0 {
                    *dst = PremultipliedColorU8::TRANSPARENT;
                } else if painted_cnt == total_cnt {
                    *dst = painted;
                } else {
                    let cov = painted_cnt as f32 / total_cnt as f32;
                    *dst = make_premultiplied(fill_rgb, fill_alpha * cov);
                }
            }
        }
    }

    Ok(pixmap)
}

// ============================================================================
// Soft Masks (`/SMask` + `/Matte`) & Explicit Masks (`/Mask`)
// ============================================================================

struct SoftMaskData {
    width: u32,
    height: u32,
    alpha: Vec<f32>,
    matte: Option<Vec<f32>>,
}

struct ExplicitMaskData {
    width: u32,
    height: u32,
    /// `true` = pixel is visible/unmasked, `false` = transparent/masked out.
    visible: Vec<bool>,
}

fn decode_soft_mask(
    doc: &Document,
    stream: &Stream,
    depth: usize,
) -> Result<Option<SoftMaskData>, RenderError> {
    if depth > MAX_MASK_DEPTH {
        return Err(RenderError(
            "soft mask recursion exceeded maximum depth".to_string(),
        ));
    }

    let Some((sm_w, sm_h)) = parse_validated_dimensions(doc, &stream.dict, &[], false)? else {
        return Ok(None);
    };

    let decoded = run_filter_pipeline(doc, &stream.dict, &stream.content, sm_w, sm_h)?;
    let width = decoded.width;
    let height = decoded.height;
    validate_hard_dimensions(width, height)?;
    let step = compute_downsample_step(width, height, MAX_IMAGE_PIXELS);
    let out_w = width.div_ceil(step);
    let out_h = height.div_ceil(step);
    validate_pixel_budget(out_w, out_h)?;

    let bpc = resolve_bpc(doc, &stream.dict, &decoded)?;
    let (d0, d1) = parse_two_element_decode(doc, &stream.dict).unwrap_or((0.0, 1.0));
    let n_ch = decoded.decoded_channels.unwrap_or(1).max(1);

    let bits_per_row = (width as usize)
        .checked_mul(n_ch)
        .and_then(|v| v.checked_mul(usize::from(bpc)))
        .ok_or_else(|| RenderError("soft mask row size overflow".to_string()))?;
    let row_bytes = bits_per_row.div_ceil(8);
    let max_sample = ((1u32 << bpc) - 1) as f32;

    let total = (out_w as usize) * (out_h as usize);
    let mut alpha = Vec::with_capacity(total);
    let step_usize = step as usize;
    let max_sx = (width as usize).saturating_sub(1);
    let max_sy = (height as usize).saturating_sub(1);
    for oy in 0..out_h as usize {
        let sy = (oy * step_usize).min(max_sy);
        let row = decoded.data.get(sy * row_bytes..).unwrap_or(&[]);
        for ox in 0..out_w as usize {
            let sx = (ox * step_usize).min(max_sx);
            let raw = extract_sample(row, sx * n_ch, bpc);
            let val = d0 + (f32::from(raw) / max_sample) * (d1 - d0);
            alpha.push(clamp_unit(val));
        }
    }

    let matte = stream
        .dict
        .get(b"Matte")
        .ok()
        .and_then(|o| doc.dereference(o).ok())
        .and_then(|(_, r)| r.as_array().ok())
        .and_then(|arr| {
            let mut vals = Vec::with_capacity(arr.len());
            for item in arr {
                let (_, r) = doc.dereference(item).ok()?;
                let f = r.as_float().ok()?;
                if !f.is_finite() {
                    return None;
                }
                vals.push(f);
            }
            (!vals.is_empty()).then_some(vals)
        });

    Ok(Some(SoftMaskData {
        width: out_w,
        height: out_h,
        alpha,
        matte,
    }))
}

fn decode_explicit_mask(
    doc: &Document,
    stream: &Stream,
    depth: usize,
) -> Result<Option<ExplicitMaskData>, RenderError> {
    if depth > MAX_MASK_DEPTH {
        return Err(RenderError(
            "explicit mask recursion exceeded maximum depth".to_string(),
        ));
    }

    let Some((mw, mh)) = parse_validated_dimensions(doc, &stream.dict, &[], true)? else {
        return Ok(None);
    };

    let decoded = run_filter_pipeline(doc, &stream.dict, &stream.content, mw, mh)?;
    let width = decoded.width;
    let height = decoded.height;
    validate_hard_dimensions(width, height)?;
    let step = compute_downsample_step(width, height, MAX_IMAGE_PIXELS);
    let out_w = width.div_ceil(step);
    let out_h = height.div_ceil(step);
    validate_pixel_budget(out_w, out_h)?;

    let (d0, d1) = parse_two_element_decode(doc, &stream.dict).unwrap_or((0.0, 1.0));
    let bpc = decoded.forced_bpc.unwrap_or(1);
    let stride = if bpc == 1 {
        (width as usize).div_ceil(8)
    } else {
        (width as usize).saturating_mul(decoded.decoded_channels.unwrap_or(1))
    };

    let mut visible = Vec::with_capacity((out_w as usize) * (out_h as usize));
    let step_usize = step as usize;
    let max_sx = (width as usize).saturating_sub(1);
    let max_sy = (height as usize).saturating_sub(1);
    for oy in 0..out_h as usize {
        let sy = (oy * step_usize).min(max_sy);
        let row = decoded.data.get(sy * stride..).unwrap_or(&[]);
        for ox in 0..out_w as usize {
            let sx = (ox * step_usize).min(max_sx);
            let sample = if bpc == 1 {
                let byte = *row.get(sx >> 3).unwrap_or(&0);
                f32::from((byte >> (7 - (sx & 7))) & 1)
            } else {
                let ch = decoded.decoded_channels.unwrap_or(1);
                let byte = *row.get(sx * ch).unwrap_or(&0);
                f32::from(byte) / 255.0
            };
            // Explicit mask follows ImageMask polarity: decoded 0 = visible, decoded 1 = masked out.
            let v = d0 + sample * (d1 - d0);
            visible.push(v < 0.5);
        }
    }

    Ok(Some(ExplicitMaskData {
        width: out_w,
        height: out_h,
        visible,
    }))
}

fn parse_color_key_mask(
    doc: &Document,
    arr: &[Object],
    n_comp: usize,
) -> Option<Vec<(i64, i64)>> {
    if arr.len() < n_comp * 2 {
        return None;
    }
    let mut ranges = Vec::with_capacity(n_comp);
    for i in 0..n_comp {
        let lo = doc
            .dereference(&arr[i * 2])
            .ok()
            .and_then(|(_, r)| r.as_int_lenient())?;
        let hi = doc
            .dereference(&arr[i * 2 + 1])
            .ok()
            .and_then(|(_, r)| r.as_int_lenient())?;
        ranges.push((lo, hi));
    }
    Some(ranges)
}

#[inline]
fn sample_soft_mask(sm: &SoftMaskData, x: u32, y: u32, dst_w: u32, dst_h: u32) -> f32 {
    if sm.width == dst_w && sm.height == dst_h {
        return sm.alpha[(y as usize) * (sm.width as usize) + (x as usize)];
    }
    let mw = sm.width;
    let mh = sm.height;
    let u = ((x as f32 + 0.5) * (mw as f32) / (dst_w as f32) - 0.5).clamp(0.0, (mw - 1) as f32);
    let v = ((y as f32 + 0.5) * (mh as f32) / (dst_h as f32) - 0.5).clamp(0.0, (mh - 1) as f32);
    let x0 = u.floor() as usize;
    let y0 = v.floor() as usize;
    let x1 = (x0 + 1).min(mw as usize - 1);
    let y1 = (y0 + 1).min(mh as usize - 1);
    let fx = u - x0 as f32;
    let fy = v - y0 as f32;

    let w_usize = mw as usize;
    let a00 = sm.alpha[y0 * w_usize + x0];
    let a10 = sm.alpha[y0 * w_usize + x1];
    let a01 = sm.alpha[y1 * w_usize + x0];
    let a11 = sm.alpha[y1 * w_usize + x1];

    let top = a00 + (a10 - a00) * fx;
    let bot = a01 + (a11 - a01) * fx;
    clamp_unit(top + (bot - top) * fy)
}

#[inline]
fn sample_explicit_mask(em: &ExplicitMaskData, x: u32, y: u32, dst_w: u32, dst_h: u32) -> bool {
    if em.width == dst_w && em.height == dst_h {
        return em.visible[(y as usize) * (em.width as usize) + (x as usize)];
    }
    let mx = ((u64::from(x) * u64::from(em.width)) / u64::from(dst_w))
        .min(u64::from(em.width - 1)) as usize;
    let my = ((u64::from(y) * u64::from(em.height)) / u64::from(dst_h))
        .min(u64::from(em.height - 1)) as usize;
    em.visible[my * (em.width as usize) + mx]
}

// ============================================================================
// Sample Unpacking, `/Decode`, `/Matte`, & Pixmap Rasterization
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn rasterize_color_image(
    data: &[u8],
    width: u32,
    height: u32,
    step: u32,
    bpc: u8,
    cs: &PdfColorSpace,
    n_comp: usize,
    decode_ranges: &[(f32, f32)],
    soft_mask: Option<&SoftMaskData>,
    color_key_mask: Option<&[(i64, i64)]>,
    explicit_mask: Option<&ExplicitMaskData>,
    fill_alpha: f32,
) -> Result<Pixmap, RenderError> {
    let step = step.max(1);
    let out_w = width.div_ceil(step);
    let out_h = height.div_ceil(step);
    let mut pixmap = Pixmap::new(out_w, out_h)
        .ok_or_else(|| RenderError(format!("failed to allocate {out_w}x{out_h} pixmap")))?;

    let bits_per_row = (width as usize)
        .checked_mul(n_comp)
        .and_then(|v| v.checked_mul(usize::from(bpc)))
        .ok_or_else(|| RenderError("image row byte size overflow".to_string()))?;
    let row_bytes = bits_per_row.div_ceil(8);

    // Fast antialiased box-average path for downsampled 1-bit grayscale scans (no Indexed/masks).
    if step > 1
        && bpc == 1
        && n_comp == 1
        && soft_mask.is_none()
        && color_key_mask.is_none()
        && explicit_mask.is_none()
        && !matches!(cs, PdfColorSpace::Indexed { .. })
    {
        let (d0, d1) = decode_ranges[0];
        let step_usize = step as usize;
        let w_usize = width as usize;
        let h_usize = height as usize;
        let out_w_usize = out_w as usize;
        let pixels = pixmap.pixels_mut();
        for oy in 0..out_h as usize {
            let sy0 = oy * step_usize;
            let sy1 = (sy0 + step_usize).min(h_usize);
            let dst_row = &mut pixels[oy * out_w_usize..(oy + 1) * out_w_usize];
            for (ox, dst) in dst_row.iter_mut().enumerate() {
                let sx0 = ox * step_usize;
                let sx1 = (sx0 + step_usize).min(w_usize);
                let mut sum = 0u32;
                let mut cnt = 0u32;
                for sy in sy0..sy1 {
                    let row = data.get(sy * row_bytes..).unwrap_or(&[]);
                    for sx in sx0..sx1 {
                        let byte = *row.get(sx >> 3).unwrap_or(&0);
                        sum += u32::from((byte >> (7 - (sx & 7))) & 1);
                        cnt += 1;
                    }
                }
                let avg = if cnt > 0 { sum as f32 / cnt as f32 } else { 0.0 };
                let val = d0 + avg * (d1 - d0);
                let rgb = cs.to_rgb(&[val]);
                *dst = make_premultiplied(rgb, fill_alpha);
            }
        }
        return Ok(pixmap);
    }

    let inv_max = 1.0f32 / (((1u32 << bpc) - 1) as f32);

    // Precompute scale = (dmax - dmin) / max_sample per component.
    let mut scales_stack = [0.0f32; INLINE_MAX_COMPONENTS];
    let mut scales_heap: Vec<f32> = Vec::new();
    let scales: &mut [f32] = if n_comp <= INLINE_MAX_COMPONENTS {
        &mut scales_stack[..n_comp]
    } else {
        scales_heap.resize(n_comp, 0.0);
        &mut scales_heap
    };
    for i in 0..n_comp {
        let (dmin, dmax) = decode_ranges[i];
        scales[i] = (dmax - dmin) * inv_max;
    }

    let mut raw_stack = [0u16; INLINE_MAX_COMPONENTS];
    let mut raw_heap: Vec<u16> = Vec::new();
    let raw_buf: &mut [u16] = if n_comp <= INLINE_MAX_COMPONENTS {
        &mut raw_stack[..n_comp]
    } else {
        raw_heap.resize(n_comp, 0);
        &mut raw_heap
    };

    let mut comp_stack = [0.0f32; INLINE_MAX_COMPONENTS];
    let mut comp_heap: Vec<f32> = Vec::new();
    let comp_buf: &mut [f32] = if n_comp <= INLINE_MAX_COMPONENTS {
        &mut comp_stack[..n_comp]
    } else {
        comp_heap.resize(n_comp, 0.0);
        &mut comp_heap
    };

    let matte_slice = soft_mask.and_then(|sm| sm.matte.as_deref());
    let matte_in_comp_space = matte_slice.is_some_and(|m| m.len() == n_comp);
    let matte_in_rgb_space = matte_slice.is_some_and(|m| m.len() == 3 && m.len() != n_comp);

    let pixels = pixmap.pixels_mut();
    let out_w_usize = out_w as usize;
    let max_sx = width.saturating_sub(1);
    let max_sy = height.saturating_sub(1);

    for oy in 0..out_h {
        let sy = (oy.saturating_mul(step)).min(max_sy);
        let row = data.get((sy as usize) * row_bytes..).unwrap_or(&[]);
        let dst_row = &mut pixels[(oy as usize) * out_w_usize..(oy as usize + 1) * out_w_usize];

        for ox in 0..out_w {
            let sx = (ox.saturating_mul(step)).min(max_sx);
            let base_sample = (sx as usize) * n_comp;

            // Unpack raw integer samples for all components of this pixel.
            for c in 0..n_comp {
                raw_buf[c] = extract_sample(row, base_sample + c, bpc);
            }

            // Color-key masking compares raw integer sample values before /Decode.
            if let Some(ck) = color_key_mask {
                let all_in_range = (0..n_comp).all(|c| {
                    let s = i64::from(raw_buf[c]);
                    s >= ck[c].0 && s <= ck[c].1
                });
                if all_in_range {
                    dst_row[ox as usize] = PremultipliedColorU8::TRANSPARENT;
                    continue;
                }
            }

            // Explicit 1-bit mask.
            if let Some(em) = explicit_mask
                && !sample_explicit_mask(em, sx, sy, width, height)
            {
                dst_row[ox as usize] = PremultipliedColorU8::TRANSPARENT;
                continue;
            }

            // Soft mask alpha (sampled before color conversion for /Matte un-premultiplication).
            let sm_alpha = match soft_mask {
                Some(sm) => sample_soft_mask(sm, sx, sy, width, height),
                None => 1.0,
            };

            let total_alpha = sm_alpha * fill_alpha;
            if total_alpha <= 0.0 {
                dst_row[ox as usize] = PremultipliedColorU8::TRANSPARENT;
                continue;
            }

            // Apply `/Decode`: val = dmin + sample * (dmax - dmin) / (2^bpc - 1).
            for c in 0..n_comp {
                comp_buf[c] = decode_ranges[c].0 + f32::from(raw_buf[c]) * scales[c];
            }

            // Un-matte in component space per ISO 32000-1 §11.6.5.3: c = (c' - m) / a + m.
            if matte_in_comp_space
                && sm_alpha > 1e-6
                && let Some(m) = matte_slice
            {
                for c in 0..n_comp {
                    let (d0, d1) = decode_ranges[c];
                    let (lo, hi) = if d0 <= d1 { (d0, d1) } else { (d1, d0) };
                    let unmatted = (comp_buf[c] - m[c]) / sm_alpha + m[c];
                    comp_buf[c] = unmatted.clamp(lo, hi);
                }
            }

            let mut rgb = cs.to_rgb(comp_buf);

            // Fallback un-matte in RGB space (e.g. Indexed color space over RGB with 3-element /Matte).
            if matte_in_rgb_space
                && sm_alpha > 1e-6
                && let Some(m) = matte_slice
            {
                for c in 0..3 {
                    rgb[c] = ((rgb[c] - m[c]) / sm_alpha + m[c]).clamp(0.0, 1.0);
                }
            }

            dst_row[ox as usize] = make_premultiplied(rgb, total_alpha);
        }
    }

    Ok(pixmap)
}

/// Extracts the `sample_idx`-th MSB-first sample of bit depth `bpc` (`1, 2, 4, 8, 16`) from a
/// single byte-aligned scanline row, returning `0` on out-of-bounds truncated rows.
#[inline]
fn extract_sample(row: &[u8], sample_idx: usize, bpc: u8) -> u16 {
    match bpc {
        8 => u16::from(*row.get(sample_idx).unwrap_or(&0)),
        16 => {
            let idx = sample_idx * 2;
            let hi = *row.get(idx).unwrap_or(&0);
            let lo = *row.get(idx + 1).unwrap_or(&0);
            u16::from_be_bytes([hi, lo])
        }
        1 => {
            let byte = *row.get(sample_idx >> 3).unwrap_or(&0);
            u16::from((byte >> (7 - (sample_idx & 7))) & 1)
        }
        2 => {
            let bit_pos = sample_idx * 2;
            let byte = *row.get(bit_pos >> 3).unwrap_or(&0);
            u16::from((byte >> (6 - (bit_pos & 7))) & 0x3)
        }
        4 => {
            let bit_pos = sample_idx * 4;
            let byte = *row.get(bit_pos >> 3).unwrap_or(&0);
            u16::from((byte >> (4 - (bit_pos & 7))) & 0xF)
        }
        _ => 0,
    }
}

// ============================================================================
// Metadata & Color Helpers
// ============================================================================

fn parse_validated_dimensions(
    doc: &Document,
    dict: &Dictionary,
    resources: &[&Dictionary],
    is_image_mask: bool,
) -> Result<Option<(u32, u32)>, RenderError> {
    let Some(w_i) = resolve_int(doc, dict, b"Width") else {
        return Ok(None);
    };
    let Some(h_i) = resolve_int(doc, dict, b"Height") else {
        return Ok(None);
    };
    if w_i <= 0 || h_i <= 0 {
        return Ok(None);
    }
    let width = u32::try_from(w_i).map_err(|_| {
        RenderError(format!(
            "image width {w_i} exceeds maximum supported dimension"
        ))
    })?;
    let height = u32::try_from(h_i).map_err(|_| {
        RenderError(format!(
            "image height {h_i} exceeds maximum supported dimension"
        ))
    })?;

    validate_hard_dimensions(width, height)?;

    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_IMAGE_PIXELS {
        // Pre-allocation guard for oversized images (> MAX_IMAGE_PIXELS): only permit
        // decoding into a decimated Pixmap when the intermediate decoded buffer is bounded.
        let stages = collect_filter_stages(doc, dict)?;
        let terminal = stages.last().map(|(n, _)| expand_filter_name(n.as_slice()));
        match terminal {
            Some(b"DCTDecode") => {
                if pixels > MAX_DCT_OVERSIZE_PIXELS {
                    return Err(RenderError(format!(
                        "DCT image {width}x{height} ({pixels} px) exceeds MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS})"
                    )));
                }
            }
            Some(b"JPXDecode") => {
                return Err(RenderError(format!(
                    "JPX image {width}x{height} ({pixels} px) exceeds MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS})"
                )));
            }
            Some(b"CCITTFaxDecode") | Some(b"JBIG2Decode") => {
                validate_packed_1bit_budget(width, height)?;
            }
            _ => {
                let (bpc, n_comp) = if is_image_mask {
                    (1u64, 1u64)
                } else {
                    let bpc_i = resolve_int(doc, dict, b"BitsPerComponent").unwrap_or(8);
                    if !matches!(bpc_i, 1 | 2 | 4 | 8) {
                        return Err(RenderError(format!(
                            "image dimensions {width}x{height} ({pixels} px) exceed MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS})"
                        )));
                    }
                    let comps = dict
                        .get(b"ColorSpace")
                        .ok()
                        .map(|o| PdfColorSpace::parse(doc, o, resources).num_components().max(1))
                        .unwrap_or(1) as u64;
                    (bpc_i as u64, comps)
                };
                let bits_per_row = u64::from(width)
                    .saturating_mul(n_comp)
                    .saturating_mul(bpc);
                let row_bytes = bits_per_row.div_ceil(8);
                let total_bytes = row_bytes.saturating_mul(u64::from(height));
                if total_bytes > MAX_DECODED_BYTES as u64 {
                    return Err(RenderError(format!(
                        "image dimensions {width}x{height} ({pixels} px, {total_bytes} raw bytes) exceed MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS})"
                    )));
                }
            }
        }
    }

    Ok(Some((width, height)))
}

fn validate_hard_dimensions(width: u32, height: u32) -> Result<(), RenderError> {
    if width == 0 || height == 0 {
        return Err(RenderError(format!(
            "invalid image dimensions {width}x{height}"
        )));
    }
    if width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
        return Err(RenderError(format!(
            "image dimensions {width}x{height} exceed maximum dimension {MAX_IMAGE_DIM} (MAX_IMAGE_PIXELS)"
        )));
    }
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| RenderError(format!("image pixel count overflow for {width}x{height}")))?;
    if pixels > MAX_RAW_IMAGE_PIXELS {
        return Err(RenderError(format!(
            "image dimensions {width}x{height} ({pixels} px) exceed MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS})"
        )));
    }
    Ok(())
}

fn validate_packed_1bit_budget(width: u32, height: u32) -> Result<(), RenderError> {
    validate_hard_dimensions(width, height)?;
    let row_bytes = u64::from(width).div_ceil(8);
    let total_bytes = row_bytes.saturating_mul(u64::from(height));
    if total_bytes > MAX_DECODED_BYTES as u64 {
        return Err(RenderError(format!(
            "1-bit image {width}x{height} ({total_bytes} bytes) exceeds MAX_IMAGE_PIXELS raw budget"
        )));
    }
    Ok(())
}

fn validate_dct_budget(width: u32, height: u32, n_comp: usize) -> Result<(), RenderError> {
    validate_hard_dimensions(width, height)?;
    let pixels = u64::from(width) * u64::from(height);
    if pixels <= MAX_IMAGE_PIXELS {
        return Ok(());
    }
    let raw_bytes = pixels.saturating_mul(n_comp.max(1) as u64);
    if pixels > MAX_DCT_OVERSIZE_PIXELS || raw_bytes > MAX_DCT_OVERSIZE_BYTES {
        return Err(RenderError(format!(
            "DCT image {width}x{height} ({pixels} px) exceeds MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS})"
        )));
    }
    Ok(())
}

fn compute_downsample_step(width: u32, height: u32, max_pixels: u64) -> u32 {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if pixels <= max_pixels {
        return 1;
    }
    let ratio = (pixels as f64) / (max_pixels as f64);
    let mut step = (ratio.sqrt().ceil() as u32).max(2);
    while u64::from(width.div_ceil(step)).saturating_mul(u64::from(height.div_ceil(step)))
        > max_pixels
    {
        step = step.saturating_add(1);
    }
    step
}

fn validate_pixel_budget(width: u32, height: u32) -> Result<(), RenderError> {
    if width == 0 || height == 0 {
        return Err(RenderError(format!(
            "invalid image dimensions {width}x{height}"
        )));
    }
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| RenderError(format!("image pixel count overflow for {width}x{height}")))?;
    if pixels > MAX_IMAGE_PIXELS {
        return Err(RenderError(format!(
            "image dimensions {width}x{height} ({pixels} px) exceed MAX_IMAGE_PIXELS ({MAX_IMAGE_PIXELS})"
        )));
    }
    Ok(())
}

fn resolve_color_space(
    doc: &Document,
    dict: &Dictionary,
    resources: &[&Dictionary],
    decoded: &DecodedStream,
) -> (PdfColorSpace, usize) {
    let parsed = dict
        .get(b"ColorSpace")
        .ok()
        .map(|obj| PdfColorSpace::parse(doc, obj, resources));

    if let Some(cs) = parsed {
        let n = cs.num_components().max(1);
        // If a self-describing codec (DCT/JPX) decoded a different channel count than the
        // declared PDF ColorSpace, fall back to a matching device space to prevent misalignment.
        if let Some(codec_ch) = decoded.decoded_channels
            && codec_ch != n
        {
            return default_cs_for_channels(doc, resources, codec_ch);
        }
        return (cs, n);
    }

    if let Some(cs_name) = decoded.inferred_cs {
        let cs = PdfColorSpace::parse(doc, &Object::Name(cs_name.to_vec()), resources);
        let n = cs.num_components().max(1);
        return (cs, n);
    }

    if let Some(ch) = decoded.decoded_channels {
        return default_cs_for_channels(doc, resources, ch);
    }

    let cs = PdfColorSpace::parse(doc, &Object::Name(b"DeviceGray".to_vec()), resources);
    let n = cs.num_components().max(1);
    (cs, n)
}

fn default_cs_for_channels(
    doc: &Document,
    resources: &[&Dictionary],
    channels: usize,
) -> (PdfColorSpace, usize) {
    let name: &[u8] = match channels {
        1 => b"DeviceGray",
        4 => b"DeviceCMYK",
        _ => b"DeviceRGB",
    };
    let cs = PdfColorSpace::parse(doc, &Object::Name(name.to_vec()), resources);
    let n = cs.num_components().max(1);
    (cs, n)
}

fn resolve_bpc(
    doc: &Document,
    dict: &Dictionary,
    decoded: &DecodedStream,
) -> Result<u8, RenderError> {
    if let Some(forced) = decoded.forced_bpc {
        return Ok(forced);
    }
    let bpc_i = resolve_int(doc, dict, b"BitsPerComponent").unwrap_or(8);
    match bpc_i {
        1 | 2 | 4 | 8 | 16 => Ok(bpc_i as u8),
        other => Err(RenderError(format!(
            "unsupported image BitsPerComponent: {other}"
        ))),
    }
}

fn resolve_decode_array(
    doc: &Document,
    dict: &Dictionary,
    cs: &PdfColorSpace,
    n_comp: usize,
    bpc: u8,
) -> Vec<(f32, f32)> {
    let mut ranges = cs.default_decode(bpc);
    if ranges.len() < n_comp {
        ranges.resize(n_comp, (0.0, 1.0));
    }
    let Ok(dec_obj) = dict.get(b"Decode") else {
        return ranges;
    };
    let Ok((_, Object::Array(arr))) = doc.dereference(dec_obj) else {
        return ranges;
    };
    if arr.len() < n_comp * 2 {
        return ranges;
    }
    for (i, slot) in ranges.iter_mut().take(n_comp).enumerate() {
        let dmin = doc
            .dereference(&arr[i * 2])
            .ok()
            .and_then(|(_, r)| r.as_float().ok())
            .filter(|v| v.is_finite());
        let dmax = doc
            .dereference(&arr[i * 2 + 1])
            .ok()
            .and_then(|(_, r)| r.as_float().ok())
            .filter(|v| v.is_finite());
        if let (Some(lo), Some(hi)) = (dmin, dmax) {
            *slot = (lo, hi);
        }
    }
    ranges
}

fn parse_two_element_decode(doc: &Document, dict: &Dictionary) -> Option<(f32, f32)> {
    let dec_obj = dict.get(b"Decode").ok()?;
    let (_, Object::Array(arr)) = doc.dereference(dec_obj).ok()? else {
        return None;
    };
    if arr.len() < 2 {
        return None;
    }
    let d0 = doc
        .dereference(&arr[0])
        .ok()
        .and_then(|(_, r)| r.as_float().ok())
        .filter(|v| v.is_finite())?;
    let d1 = doc
        .dereference(&arr[1])
        .ok()
        .and_then(|(_, r)| r.as_float().ok())
        .filter(|v| v.is_finite())?;
    Some((d0, d1))
}

fn resolve_int(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<i64> {
    let obj = dict.get(key).ok()?;
    let (_, resolved) = doc.dereference(obj).ok()?;
    resolved.as_int_lenient()
}

fn resolve_bool(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<bool> {
    let obj = dict.get(key).ok()?;
    let (_, resolved) = doc.dereference(obj).ok()?;
    resolved.as_bool().ok()
}

#[inline]
fn clamp_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn make_premultiplied(rgb: [f32; 3], alpha: f32) -> PremultipliedColorU8 {
    let a = clamp_unit(alpha);
    let a_u8 = (a * 255.0 + 0.5) as u8;
    if a_u8 == 0 {
        return PremultipliedColorU8::TRANSPARENT;
    }
    let r = (clamp_unit(rgb[0]) * a * 255.0 + 0.5) as u8;
    let g = (clamp_unit(rgb[1]) * a * 255.0 + 0.5) as u8;
    let b = (clamp_unit(rgb[2]) * a * 255.0 + 0.5) as u8;
    PremultipliedColorU8::from_rgba(r.min(a_u8), g.min(a_u8), b.min(a_u8), a_u8)
        .unwrap_or(PremultipliedColorU8::TRANSPARENT)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_image_stream(
        w: i64,
        h: i64,
        bpc: i64,
        cs: &[u8],
        data: Vec<u8>,
    ) -> Stream {
        let mut dict = Dictionary::new();
        dict.set("Type", Object::Name(b"XObject".to_vec()));
        dict.set("Subtype", Object::Name(b"Image".to_vec()));
        dict.set("Width", w);
        dict.set("Height", h);
        dict.set("BitsPerComponent", bpc);
        dict.set("ColorSpace", Object::Name(cs.to_vec()));
        Stream::new(dict, data)
    }

    fn px_rgba(pm: &Pixmap, x: u32, y: u32) -> [u8; 4] {
        let p = pm.pixel(x, y).expect("pixel in bounds");
        [p.red(), p.green(), p.blue(), p.alpha()]
    }

    /// Builds a minimal valid baseline JPEG encoding a solid color block (up to 8x8)
    /// for 1, 3, or 4 components, with optional Adobe APP14 color transform marker.
    fn build_solid_jpeg(
        width: u16,
        height: u16,
        channels: &[u8],
        app14_transform: Option<u8>,
    ) -> Vec<u8> {
        let n = channels.len() as u8;
        let mut out = Vec::new();
        // SOI
        out.extend_from_slice(&[0xFF, 0xD8]);

        // Optional Adobe APP14 marker (length = 14: 2 len + "Adobe" + ver(2) + flags0(2) + flags1(2) + transform(1))
        if let Some(transform) = app14_transform {
            out.extend_from_slice(&[0xFF, 0xEE, 0x00, 0x0E]);
            out.extend_from_slice(b"Adobe");
            out.extend_from_slice(&[0x00, 0x64, 0x00, 0x00, 0x00, 0x00, transform]);
        }

        // DQT table 0: Q[0] = 8 so DC coeff for solid value v is simply (v - 128); rest = 1.
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        out.push(8);
        out.extend_from_slice(&[1u8; 63]);

        // SOF0 (Baseline DCT)
        let sof_len = 8u16 + 3 * u16::from(n);
        out.extend_from_slice(&[0xFF, 0xC0]);
        out.extend_from_slice(&sof_len.to_be_bytes());
        out.push(8); // 8-bit precision
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&width.to_be_bytes());
        out.push(n);
        for i in 0..n {
            out.push(i + 1); // component ID 1..=n
            out.push(0x11); // 1x1 sampling
            out.push(0x00); // quant table 0
        }

        // DHT DC table 0: 9 symbols (categories 0..=8) all of length 4 -> codes 0000..1000.
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 28, 0x00]);
        let mut dc_counts = [0u8; 16];
        dc_counts[3] = 9; // 9 codes of bit length 4
        out.extend_from_slice(&dc_counts);
        out.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);

        // DHT AC table 0: 1 symbol (0x00 = EOB) of length 1 -> code 0.
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x10]);
        let mut ac_counts = [0u8; 16];
        ac_counts[0] = 1;
        out.extend_from_slice(&ac_counts);
        out.push(0x00);

        // SOS
        let sos_len = 6u16 + 2 * u16::from(n);
        out.extend_from_slice(&[0xFF, 0xDA]);
        out.extend_from_slice(&sos_len.to_be_bytes());
        out.push(n);
        for i in 0..n {
            out.push(i + 1);
            out.push(0x00); // DC table 0, AC table 0
        }
        out.extend_from_slice(&[0x00, 0x3F, 0x00]);

        // Entropy-coded MCU (1 MCU covers up to 8x8 pixels)
        struct JpegBitWriter<'a> {
            dst: &'a mut Vec<u8>,
            bit_buf: u32,
            bit_cnt: u8,
        }
        impl JpegBitWriter<'_> {
            fn push(&mut self, val: u32, len: u8) {
                self.bit_buf = (self.bit_buf << len) | (val & ((1u32 << len) - 1));
                self.bit_cnt += len;
                while self.bit_cnt >= 8 {
                    self.bit_cnt -= 8;
                    let byte = ((self.bit_buf >> self.bit_cnt) & 0xFF) as u8;
                    self.dst.push(byte);
                    if byte == 0xFF {
                        self.dst.push(0x00); // JPEG byte stuffing
                    }
                }
            }
            fn flush(&mut self) {
                if self.bit_cnt > 0 {
                    let pad_len = 8 - self.bit_cnt;
                    self.push((1u32 << pad_len) - 1, pad_len);
                }
            }
        }

        let mut bw = JpegBitWriter {
            dst: &mut out,
            bit_buf: 0,
            bit_cnt: 0,
        };

        for &ch_val in channels {
            let diff = i32::from(ch_val) - 128;
            let (cat, bits): (u8, u32) = if diff == 0 {
                (0, 0)
            } else {
                let mag = diff.unsigned_abs();
                let c = (32 - mag.leading_zeros()) as u8;
                let b = if diff > 0 {
                    mag
                } else {
                    (mag ^ ((1u32 << c) - 1)) & ((1u32 << c) - 1)
                };
                (c, b)
            };
            // DC category code (4 bits, value == cat)
            bw.push(u32::from(cat), 4);
            if cat > 0 {
                bw.push(bits, cat);
            }
            // AC EOB (1 bit, code 0)
            bw.push(0, 1);
        }

        bw.flush();

        // EOI
        out.extend_from_slice(&[0xFF, 0xD9]);
        out
    }

    #[test]
    fn test_oom_protection_and_empty_dimensions() {
        let doc = Document::new();

        // Zero / negative dimensions return Ok(None).
        let zero = make_image_stream(0, 10, 8, b"DeviceGray", vec![]);
        assert!(decode_image_xobject(&doc, &zero, &[], [0.0; 3], 1.0).unwrap().is_none());

        let neg = make_image_stream(10, -5, 8, b"DeviceGray", vec![]);
        assert!(decode_image_xobject(&doc, &neg, &[], [0.0; 3], 1.0).unwrap().is_none());

        // > MAX_IMAGE_PIXELS must fail immediately before decompression/allocation.
        let bomb = make_image_stream(20_000, 20_000, 8, b"DeviceRGB", vec![]);
        let err = decode_image_xobject(&doc, &bomb, &[], [0.0; 3], 1.0).unwrap_err();
        assert!(err.to_string().contains("MAX_IMAGE_PIXELS"));

        // Overflowing huge dimensions also rejected cleanly.
        let huge = make_image_stream(i64::MAX, i64::MAX, 8, b"DeviceGray", vec![]);
        assert!(decode_image_xobject(&doc, &huge, &[], [0.0; 3], 1.0).is_err());
    }

    #[test]
    fn test_bpc_1_2_4_8_16_unpacking_and_row_alignment() {
        let doc = Document::new();

        // 1-bpc grayscale, 3x2 (each row byte-aligned: 3 bits + 5 padding bits).
        // Row 0: 1, 0, 1 -> 0b1010_0000 = 0xA0
        // Row 1: 0, 1, 0 -> 0b0100_0000 = 0x40
        let s1 = make_image_stream(3, 2, 1, b"DeviceGray", vec![0xA0, 0x40]);
        let pm1 = decode_image_xobject(&doc, &s1, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        assert_eq!(px_rgba(&pm1, 0, 0), [255, 255, 255, 255]);
        assert_eq!(px_rgba(&pm1, 1, 0), [0, 0, 0, 255]);
        assert_eq!(px_rgba(&pm1, 2, 0), [255, 255, 255, 255]);
        assert_eq!(px_rgba(&pm1, 0, 1), [0, 0, 0, 255]);
        assert_eq!(px_rgba(&pm1, 1, 1), [255, 255, 255, 255]);
        assert_eq!(px_rgba(&pm1, 2, 1), [0, 0, 0, 255]);

        // 2-bpc grayscale, 3x2 (6 bits/row -> 1 byte/row):
        // Row 0: 0, 1, 3 -> 0b00_01_11_00 = 0x1C -> 0, 85, 255
        // Row 1: 2, 3, 0 -> 0b10_11_00_00 = 0xB0 -> 170, 255, 0
        let s2 = make_image_stream(3, 2, 2, b"DeviceGray", vec![0x1C, 0xB0]);
        let pm2 = decode_image_xobject(&doc, &s2, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        assert_eq!(px_rgba(&pm2, 0, 0), [0, 0, 0, 255]);
        assert_eq!(px_rgba(&pm2, 1, 0), [85, 85, 85, 255]);
        assert_eq!(px_rgba(&pm2, 2, 0), [255, 255, 255, 255]);
        assert_eq!(px_rgba(&pm2, 0, 1), [170, 170, 170, 255]);
        assert_eq!(px_rgba(&pm2, 1, 1), [255, 255, 255, 255]);
        assert_eq!(px_rgba(&pm2, 2, 1), [0, 0, 0, 255]);

        // 4-bpc grayscale, 3x1 (12 bits -> 2 bytes): 0x0, 0xF, 0x5 -> [0x0F, 0x50]
        let s4 = make_image_stream(3, 1, 4, b"DeviceGray", vec![0x0F, 0x50]);
        let pm4 = decode_image_xobject(&doc, &s4, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        assert_eq!(px_rgba(&pm4, 0, 0), [0, 0, 0, 255]);
        assert_eq!(px_rgba(&pm4, 1, 0), [255, 255, 255, 255]);
        assert_eq!(px_rgba(&pm4, 2, 0), [85, 85, 85, 255]);

        // 8-bpc RGB, 2x1
        let s8 = make_image_stream(2, 1, 8, b"DeviceRGB", vec![255, 0, 128, 10, 20, 30]);
        let pm8 = decode_image_xobject(&doc, &s8, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        assert_eq!(px_rgba(&pm8, 0, 0), [255, 0, 128, 255]);
        assert_eq!(px_rgba(&pm8, 1, 0), [10, 20, 30, 255]);

        // 16-bpc grayscale, 2x1: 0x0000 (black), 0xFFFF (white)
        let s16 = make_image_stream(2, 1, 16, b"DeviceGray", vec![0x00, 0x00, 0xFF, 0xFF]);
        let pm16 = decode_image_xobject(&doc, &s16, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        assert_eq!(px_rgba(&pm16, 0, 0), [0, 0, 0, 255]);
        assert_eq!(px_rgba(&pm16, 1, 0), [255, 255, 255, 255]);
    }

    #[test]
    fn test_image_mask_default_and_inverted_decode() {
        let doc = Document::new();
        // 2x1 stencil mask: bit 0 = 0, bit 1 = 1 -> 0b0100_0000 = 0x40.
        let mut dict = Dictionary::new();
        dict.set("Width", 2);
        dict.set("Height", 1);
        dict.set("ImageMask", true);
        let stream = Stream::new(dict.clone(), vec![0x40]);

        // Default /Decode [0 1]: bit 0 paints fill_rgb with fill_alpha; bit 1 is transparent.
        let pm = decode_image_xobject(&doc, &stream, &[], [1.0, 0.0, 0.0], 0.5)
            .unwrap()
            .unwrap();
        // Premultiplied (1.0, 0.0, 0.0) at alpha 0.5 -> (128, 0, 0, 128).
        assert_eq!(px_rgba(&pm, 0, 0), [128, 0, 0, 128]);
        assert_eq!(px_rgba(&pm, 1, 0), [0, 0, 0, 0]);

        // Inverted /Decode [1 0]: bit 0 is transparent; bit 1 paints fill_rgb.
        dict.set("Decode", Object::Array(vec![Object::Integer(1), Object::Integer(0)]));
        let inv_stream = Stream::new(dict, vec![0x40]);
        let pm_inv = decode_image_xobject(&doc, &inv_stream, &[], [0.0, 1.0, 0.0], 1.0)
            .unwrap()
            .unwrap();
        assert_eq!(px_rgba(&pm_inv, 0, 0), [0, 0, 0, 0]);
        assert_eq!(px_rgba(&pm_inv, 1, 0), [0, 255, 0, 255]);
    }

    #[test]
    fn test_smask_and_matte_unpremultiply() {
        let mut doc = Document::new();

        // Main 2x1 RGB image pre-blended against white matte [1.0, 1.0, 1.0]:
        // Pixel 0: true color black [0, 0, 0] at alpha 0.5 -> pre-blended [0.5, 0.5, 0.5] (~128).
        // Pixel 1: true color red [1, 0, 0] at alpha 0.5 -> pre-blended [1.0, 0.5, 0.5] (255, 128, 128).
        let mut sm_dict = Dictionary::new();
        sm_dict.set("Width", 2);
        sm_dict.set("Height", 1);
        sm_dict.set("BitsPerComponent", 8);
        sm_dict.set("ColorSpace", Object::Name(b"DeviceGray".to_vec()));
        sm_dict.set(
            "Matte",
            Object::Array(vec![
                Object::Real(1.0),
                Object::Real(1.0),
                Object::Real(1.0),
            ]),
        );
        // Alpha = 128/255 (~0.50196) for both pixels.
        let sm_id = doc.add_object(Stream::new(sm_dict, vec![128, 128]));

        let mut img_stream = make_image_stream(
            2,
            1,
            8,
            b"DeviceRGB",
            vec![128, 128, 128, 255, 128, 128],
        );
        img_stream.dict.set("SMask", Object::Reference(sm_id));

        let pm = decode_image_xobject(&doc, &img_stream, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();

        // Pixel 0: un-matted to ~[0, 0, 0], premultiplied at a=128 -> [~0, ~0, ~0, 128].
        let p0 = px_rgba(&pm, 0, 0);
        assert_eq!(p0[3], 128);
        assert!(p0[0] <= 2 && p0[1] <= 2 && p0[2] <= 2, "p0={p0:?}");

        // Pixel 1: un-matted to ~[1, 0, 0], premultiplied at a=128 -> [~128, ~0, ~0, 128].
        let p1 = px_rgba(&pm, 1, 0);
        assert_eq!(p1[3], 128);
        assert!((i32::from(p1[0]) - 128).abs() <= 2 && p1[1] <= 2 && p1[2] <= 2, "p1={p1:?}");

        // Also verify SMask resizing when SMask is 1x1 and main image is 2x2.
        let mut sm_small = Dictionary::new();
        sm_small.set("Width", 1);
        sm_small.set("Height", 1);
        sm_small.set("BitsPerComponent", 8);
        sm_small.set("ColorSpace", Object::Name(b"DeviceGray".to_vec()));
        let sm_small_id = doc.add_object(Stream::new(sm_small, vec![100]));

        let mut img2 = make_image_stream(2, 2, 8, b"DeviceRGB", vec![255; 12]);
        img2.dict.set("SMask", Object::Reference(sm_small_id));
        let pm2 = decode_image_xobject(&doc, &img2, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        for y in 0..2 {
            for x in 0..2 {
                assert_eq!(px_rgba(&pm2, x, y), [100, 100, 100, 100]);
            }
        }
    }

    #[test]
    fn test_color_key_mask_and_explicit_mask() {
        let mut doc = Document::new();

        // Color-key mask: mask out pure green [0..0, 250..255, 0..0].
        let mut s = make_image_stream(
            2,
            1,
            8,
            b"DeviceRGB",
            vec![0, 255, 0, 255, 0, 0],
        );
        s.dict.set(
            "Mask",
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(0),
                Object::Integer(250),
                Object::Integer(255),
                Object::Integer(0),
                Object::Integer(0),
            ]),
        );
        let pm = decode_image_xobject(&doc, &s, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        assert_eq!(px_rgba(&pm, 0, 0), [0, 0, 0, 0]);
        assert_eq!(px_rgba(&pm, 1, 0), [255, 0, 0, 255]);

        // Explicit 1-bit mask stream: bit 0 = 1 (masked out), bit 1 = 0 (visible).
        let mut m_dict = Dictionary::new();
        m_dict.set("Width", 2);
        m_dict.set("Height", 1);
        m_dict.set("ImageMask", true);
        let m_id = doc.add_object(Stream::new(m_dict, vec![0b1000_0000]));

        let mut s2 = make_image_stream(2, 1, 8, b"DeviceRGB", vec![10, 20, 30, 40, 50, 60]);
        s2.dict.set("Mask", Object::Reference(m_id));
        let pm2 = decode_image_xobject(&doc, &s2, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        assert_eq!(px_rgba(&pm2, 0, 0), [0, 0, 0, 0]);
        assert_eq!(px_rgba(&pm2, 1, 0), [40, 50, 60, 255]);
    }

    #[test]
    fn test_dct_jpeg_grayscale_rgb_adobe_rgb_and_ycck() {
        let doc = Document::new();

        // 1. Grayscale JPEG (value 200).
        let gray_jpg = build_solid_jpeg(2, 2, &[200], None);
        let mut s_gray = make_image_stream(2, 2, 8, b"DeviceGray", gray_jpg);
        s_gray.dict.set("Filter", Object::Name(b"DCTDecode".to_vec()));
        let pm_gray = decode_image_xobject(&doc, &s_gray, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        let g = px_rgba(&pm_gray, 0, 0);
        assert!((i32::from(g[0]) - 200).abs() <= 2 && g[3] == 255, "gray={g:?}");

        // 2. Standard YCbCr JPEG (Y=128, Cb=128, Cr=128 -> mid-gray RGB ~128,128,128).
        let ycbcr_jpg = build_solid_jpeg(2, 2, &[128, 128, 128], None);
        let mut s_rgb = make_image_stream(2, 2, 8, b"DeviceRGB", ycbcr_jpg);
        s_rgb.dict.set("Filter", Object::Name(b"DCTDecode".to_vec()));
        let pm_rgb = decode_image_xobject(&doc, &s_rgb, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        let p_rgb = px_rgba(&pm_rgb, 1, 1);
        assert!(
            (i32::from(p_rgb[0]) - 128).abs() <= 2
                && (i32::from(p_rgb[1]) - 128).abs() <= 2
                && (i32::from(p_rgb[2]) - 128).abs() <= 2,
            "rgb={p_rgb:?}"
        );

        // 3. 3-component Adobe APP14 transform=0 (raw RGB, no YCbCr conversion).
        let adobe_rgb_jpg = build_solid_jpeg(2, 2, &[220, 40, 80], Some(0));
        let mut s_argb = make_image_stream(2, 2, 8, b"DeviceRGB", adobe_rgb_jpg);
        s_argb.dict.set("Filter", Object::Name(b"DCTDecode".to_vec()));
        let pm_argb = decode_image_xobject(&doc, &s_argb, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        let p_argb = px_rgba(&pm_argb, 0, 0);
        assert!(
            (i32::from(p_argb[0]) - 220).abs() <= 3
                && (i32::from(p_argb[1]) - 40).abs() <= 3
                && (i32::from(p_argb[2]) - 80).abs() <= 3,
            "adobe_rgb={p_argb:?}"
        );

        // 4. 4-component Adobe YCCK (APP14 transform=2) + Photoshop inverted /Decode [1 0 1 0 1 0 1 0].
        // White in inverted YCCK: Y=0, Cb=128, Cr=128, K=255 -> YCCK->CMYK gives (255,255,255,255)
        // -> /Decode [1 0 ...] gives C=0,M=0,Y=0,K=0 -> RGB white (255,255,255).
        let ycck_white = build_solid_jpeg(2, 2, &[0, 128, 128, 255], Some(2));
        let mut s_cmyk = make_image_stream(2, 2, 8, b"DeviceCMYK", ycck_white);
        s_cmyk.dict.set("Filter", Object::Name(b"DCTDecode".to_vec()));
        s_cmyk.dict.set(
            "Decode",
            Object::Array(vec![
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
            ]),
        );
        let pm_cmyk = decode_image_xobject(&doc, &s_cmyk, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        let p_cmyk = px_rgba(&pm_cmyk, 0, 0);
        assert!(
            p_cmyk[0] >= 250 && p_cmyk[1] >= 250 && p_cmyk[2] >= 250 && p_cmyk[3] == 255,
            "ycck_white={p_cmyk:?}"
        );

        // 5. 4-component Adobe CMYK (APP14 transform=0) + inverted /Decode [1 0 1 0 1 0 1 0]:
        // Pure Cyan in Adobe inverted CMYK is (0, 255, 255, 255) -> /Decode gives C=1,M=0,Y=0,K=0 -> RGB (0, 255, 255).
        let cmyk_cyan = build_solid_jpeg(2, 2, &[0, 255, 255, 255], Some(0));
        let mut s_cyan = make_image_stream(2, 2, 8, b"DeviceCMYK", cmyk_cyan);
        s_cyan.dict.set("Filter", Object::Name(b"DCTDecode".to_vec()));
        s_cyan.dict.set(
            "Decode",
            Object::Array(vec![
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
            ]),
        );
        let pm_cyan = decode_image_xobject(&doc, &s_cyan, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        let p_cyan = px_rgba(&pm_cyan, 0, 0);
        assert!(
            p_cyan[0] <= 5 && p_cyan[1] >= 250 && p_cyan[2] >= 250 && p_cyan[3] == 255,
            "cmyk_cyan={p_cyan:?}"
        );

        // 6. Multi-stage filter chain [/ASCIIHexDecode /DCTDecode] (and leading whitespace before SOI).
        let mut padded_jpg = b" \r\n".to_vec();
        padded_jpg.extend_from_slice(&build_solid_jpeg(2, 2, &[180], None));
        let hex_jpg: String = padded_jpg.iter().map(|b| format!("{b:02X}")).collect();
        let mut s_chain = make_image_stream(2, 2, 8, b"DeviceGray", hex_jpg.into_bytes());
        s_chain.dict.set(
            "Filter",
            Object::Array(vec![
                Object::Name(b"ASCIIHexDecode".to_vec()),
                Object::Name(b"DCTDecode".to_vec()),
            ]),
        );
        let pm_chain = decode_image_xobject(&doc, &s_chain, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        let pc = px_rgba(&pm_chain, 0, 0);
        assert!((i32::from(pc[0]) - 180).abs() <= 2 && pc[3] == 255, "chain={pc:?}");
    }

    #[test]
    fn test_ccitt_group3_1d_group4_and_black_is_1() {
        let doc = Document::new();
        // 4x2 CCITT Group 3 1D (K=0):
        // Row 0: 2 white (0111) + 2 black (11)
        // Row 1: 4 white (1011)
        // Packed MSB-first: 0111_1110, 1100_0000 -> [0x7E, 0xC0]
        let fax_bytes = vec![0x7E, 0xC0];

        let mut parms = Dictionary::new();
        parms.set("K", 0);
        parms.set("Columns", 4);
        parms.set("Rows", 2);
        parms.set("EndOfBlock", false);
        parms.set("BlackIs1", false);

        let mut s = make_image_stream(4, 2, 1, b"DeviceGray", fax_bytes);
        s.dict.set("Filter", Object::Name(b"CCITTFaxDecode".to_vec()));
        s.dict.set("DecodeParms", Object::Dictionary(parms.clone()));

        let pm = decode_image_xobject(&doc, &s, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        // Row 0: white, white, black, black
        assert_eq!(px_rgba(&pm, 0, 0), [255, 255, 255, 255]);
        assert_eq!(px_rgba(&pm, 1, 0), [255, 255, 255, 255]);
        assert_eq!(px_rgba(&pm, 2, 0), [0, 0, 0, 255]);
        assert_eq!(px_rgba(&pm, 3, 0), [0, 0, 0, 255]);
        // Row 1: all white
        for x in 0..4 {
            assert_eq!(px_rgba(&pm, x, 1), [255, 255, 255, 255]);
        }

        // With BlackIs1=true and default Decode [0 1], white=0 (black) and black=1 (white).
        parms.set("BlackIs1", true);
        s.dict.set("DecodeParms", Object::Dictionary(parms));
        let pm_inv = decode_image_xobject(&doc, &s, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        assert_eq!(px_rgba(&pm_inv, 0, 0), [0, 0, 0, 255]);
        assert_eq!(px_rgba(&pm_inv, 2, 0), [255, 255, 255, 255]);

        // Group 4 (K = -1), 4x2:
        // Row 0 (vs all-white reference): Horizontal(001) + White(2)=0111 + Black(2)=11 -> 001_0111_11 (9 bits)
        // Row 1 (identical to Row 0): V(0)=1 (at col 2) + V(0)=1 (at col 4) -> 11 (2 bits)
        // Bits: 0010_1111, 1110_0000 -> [0x2F, 0xE0]
        let g4_bytes = vec![0x2F, 0xE0];
        let mut g4_parms = Dictionary::new();
        g4_parms.set("K", -1);
        g4_parms.set("Columns", 4);
        g4_parms.set("Rows", 2);
        g4_parms.set("EndOfBlock", false);
        let mut s_g4 = make_image_stream(4, 2, 1, b"DeviceGray", g4_bytes);
        s_g4.dict.set("Filter", Object::Name(b"CCITTFaxDecode".to_vec()));
        s_g4.dict.set("DecodeParms", Object::Dictionary(g4_parms));
        let pm_g4 = decode_image_xobject(&doc, &s_g4, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        for y in 0..2 {
            assert_eq!(px_rgba(&pm_g4, 0, y), [255, 255, 255, 255]);
            assert_eq!(px_rgba(&pm_g4, 1, y), [255, 255, 255, 255]);
            assert_eq!(px_rgba(&pm_g4, 2, y), [0, 0, 0, 255]);
            assert_eq!(px_rgba(&pm_g4, 3, y), [0, 0, 0, 255]);
        }
    }

    #[test]
    fn test_corrupt_codec_streams_return_err_without_panic() {
        let doc = Document::new();
        for filter_name in [&b"DCTDecode"[..], b"JPXDecode", b"JBIG2Decode"] {
            let mut s = make_image_stream(4, 4, 8, b"DeviceRGB", vec![0xDE, 0xAD, 0xBE, 0xEF]);
            s.dict.set("Filter", Object::Name(filter_name.to_vec()));
            assert!(
                decode_image_xobject(&doc, &s, &[], [0.0; 3], 1.0).is_err(),
                "expected RenderError for corrupt {}",
                String::from_utf8_lossy(filter_name)
            );
        }
    }

    #[test]
    fn test_inline_image_abbreviations_and_filter_chain() {
        let doc = Document::new();
        let raw_rgb = vec![10, 20, 30, 40, 50, 60];
        let flated = filter::encode_flate(&raw_rgb).unwrap();
        let hex: String = flated.iter().map(|b| format!("{b:02X}")).collect();

        let mut inline_dict = Dictionary::new();
        inline_dict.set("W", 2);
        inline_dict.set("H", 1);
        inline_dict.set("BPC", 8);
        inline_dict.set("CS", Object::Name(b"RGB".to_vec()));
        inline_dict.set(
            "F",
            Object::Array(vec![
                Object::Name(b"AHx".to_vec()),
                Object::Name(b"Fl".to_vec()),
            ]),
        );

        let pm = decode_inline_image(&doc, &inline_dict, hex.as_bytes(), &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        assert_eq!(px_rgba(&pm, 0, 0), [10, 20, 30, 255]);
        assert_eq!(px_rgba(&pm, 1, 0), [40, 50, 60, 255]);
    }

    #[test]
    fn test_truncated_stream_and_smask_cycle_safety() {
        let mut doc = Document::new();

        // Truncated RGB stream (only 2 bytes for 2x2 RGB): must pad with 0, never panic.
        let trunc = make_image_stream(2, 2, 8, b"DeviceRGB", vec![120, 60]);
        let pm = decode_image_xobject(&doc, &trunc, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        assert_eq!(px_rgba(&pm, 0, 0), [120, 60, 0, 255]);
        assert_eq!(px_rgba(&pm, 1, 1), [0, 0, 0, 255]);

        // Self-referential SMask cycle must not stack overflow.
        let cycle_id = doc.reserve_object_id();
        let mut cyc_dict = Dictionary::new();
        cyc_dict.set("Width", 1);
        cyc_dict.set("Height", 1);
        cyc_dict.set("BitsPerComponent", 8);
        cyc_dict.set("ColorSpace", Object::Name(b"DeviceGray".to_vec()));
        cyc_dict.set("SMask", Object::Reference(cycle_id));
        let cyc_stream = Stream::new(cyc_dict, vec![255]);
        doc.set_object(cycle_id, Object::Stream(cyc_stream.clone()));
        // Decoding a stream whose SMask points to itself succeeds (decode_soft_mask ignores
        // nested SMask on a soft mask itself, and depth guard bounds any deeper recursion).
        assert!(decode_image_xobject(&doc, &cyc_stream, &[], [0.0; 3], 1.0).is_ok());
    }

    #[test]
    fn test_oversized_1bit_image_subsampling_and_bomb_guard() {
        let doc = Document::new();

        // Hard bomb guard rejects 200_000 x 200_000 1-bit before any allocation.
        let bomb_1bit = make_image_stream(200_000, 200_000, 1, b"DeviceGray", vec![]);
        assert!(decode_image_xobject(&doc, &bomb_1bit, &[], [0.0; 3], 1.0).is_err());

        // Step calculation for 11000x10000 (110M px > 100M MAX_IMAGE_PIXELS): step = 2 -> 5500x5000.
        assert_eq!(compute_downsample_step(11_000, 10_000, MAX_IMAGE_PIXELS), 2);
        assert_eq!(compute_downsample_step(10_000, 10_000, MAX_IMAGE_PIXELS), 1);

        // Verify 1-bit box-average downsampling math directly on a 4x4 pattern with step = 2.
        // Top-left 2x2: all 0 (black); Top-right 2x2: all 1 (white);
        // Bottom-left 2x2: 2 bits 1, 2 bits 0 (50% gray); Bottom-right 2x2: 1 bit 1, 3 bits 0 (25% gray).
        let packed_4x4 = vec![
            0b0011_0000, // row 0: 0,0 | 1,1
            0b0011_0000, // row 1: 0,0 | 1,1
            0b1010_0000, // row 2: 1,0 | 1,0
            0b0100_0000, // row 3: 0,1 | 0,0
        ];
        let gray_cs = PdfColorSpace::parse(&doc, &Object::Name(b"DeviceGray".to_vec()), &[]);
        let pm = rasterize_color_image(
            &packed_4x4,
            4,
            4,
            2,
            1,
            &gray_cs,
            1,
            &[(0.0, 1.0)],
            None,
            None,
            None,
            1.0,
        )
        .unwrap();
        assert_eq!((pm.width(), pm.height()), (2, 2));
        assert_eq!(px_rgba(&pm, 0, 0), [0, 0, 0, 255]);
        assert_eq!(px_rgba(&pm, 1, 0), [255, 255, 255, 255]);
        assert!((i32::from(px_rgba(&pm, 0, 1)[0]) - 128).abs() <= 1);
        assert!((i32::from(px_rgba(&pm, 1, 1)[0]) - 64).abs() <= 1);

        // End-to-end oversized 1-bit scan: 11000x10000 (110M px, 13.75 MB packed) decodes cleanly
        // into a 5500x5000 Pixmap without hitting MAX_IMAGE_PIXELS error!
        let row_bytes = 11_000usize.div_ceil(8);
        let mut raw_1bit = vec![0xFFu8; row_bytes * 10_000];
        // Set top-left 2x2 pixels to black (bits 7 and 6 = 0 on rows 0 and 1).
        raw_1bit[0] = 0x3F;
        raw_1bit[row_bytes] = 0x3F;
        let scan = make_image_stream(11_000, 10_000, 1, b"DeviceGray", raw_1bit);
        let out = decode_image_xobject(&doc, &scan, &[], [0.0; 3], 1.0)
            .unwrap()
            .unwrap();
        assert_eq!((out.width(), out.height()), (5_500, 5_000));
        assert_eq!(px_rgba(&out, 0, 0), [0, 0, 0, 255]);
        assert_eq!(px_rgba(&out, 1, 0), [255, 255, 255, 255]);
    }
}
