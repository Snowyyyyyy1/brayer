//! [INPUT]: depends on `ort` (load-dynamic, api-30), `crate::vision` (`VisionError`, `ImageView`,
//!          `ImageBuf`, `init_ort`), and `crate::vision::img` (`resize_linear`,
//!          `copy_make_border_constant`, `rot90_ccw`, `rot180`, `warp_perspective_cubic`,
//!          `dilate_2x2`, `extract_min_area_rects`, `unclip_min_area_rect`, `box_score_fast`,
//!          `order_points_clockwise`)
//! [OUTPUT]: provides `OcrLine` and `OcrEngine` (`load`, `run`, `run_with_options`)
//! [POS]: RapidOCR / PP-OCR det -> cls -> rec inference pipeline inside `src/vision`; replaces
//!        Python `rapidocr` with native CPU ONNX Runtime sessions and zero OpenCV/Shapely/PyClipper
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::path::Path;
use std::sync::Mutex;

use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use super::img;
use super::{ImageBuf, ImageView, VisionError, init_ort};

// ============================================================================
// Constants (Matched to RapidOCR config.yaml)
// ============================================================================

const MIN_SIDE_LEN: usize = 30;
const MAX_SIDE_LEN: usize = 2000;

const VERTICAL_PAD_WH_RATIO: f64 = 8.0;
const VERTICAL_PAD_MIN_HEIGHT: usize = 30;

const DET_LIMIT_SIDE_LEN: usize = 736;
const DET_THRESH: f32 = 0.3;
const DET_BOX_THRESH: f32 = 0.5;
const DET_MAX_CANDIDATES: usize = 1000;
const DET_UNCLIP_RATIO: f32 = 1.6;
const DET_MIN_SIZE: f32 = 3.0;
const DET_UNCLIP_MIN_SIZE: f32 = 5.0;
const BOX_SORT_Y_THRESHOLD: f32 = 10.0;

const CROP_ROTATE_RATIO: f64 = 1.5;

const CLS_BATCH_SIZE: usize = 16;
const CLS_HEIGHT: usize = 48;
const CLS_WIDTH: usize = 192;
const CLS_THRESH: f32 = 0.9;

const REC_BATCH_SIZE: usize = 16;
const REC_HEIGHT: usize = 48;
const REC_BASE_WIDTH: usize = 320;
const TEXT_SCORE_THRESH: f32 = 0.5;

/// Upper bound on element count for intermediate image/tensor allocations (~16M elements ->
/// ~1.4 GB peak working set across ONNX Runtime activations; measured ~85 B/element).
const MAX_TENSOR_ELEMENTS: usize = 16_000_000;

// ============================================================================
// Public Types
// ============================================================================

#[derive(Debug, Clone)]
pub struct OcrLine {
    pub box_pts: [[f32; 2]; 4],
    pub text: String,
    pub score: f32,
}

struct OcrSession {
    session: Session,
    input_name: String,
}

/// Thread-safe PP-OCR pipeline (text detection, 0/180 orientation classification, and CTC
/// recognition) backed by three CPU ONNX Runtime sessions loaded in parallel.
pub struct OcrEngine {
    det: Mutex<OcrSession>,
    cls: Mutex<OcrSession>,
    rec: Mutex<OcrSession>,
    rec_chars: Vec<String>,
}

// ============================================================================
// Engine Initialization
// ============================================================================

impl OcrEngine {
    /// Load the three RapidOCR ONNX models (`det`, `cls`, `rec`) in parallel on CPU with
    /// `Level3` optimization (`det` disables CPU arena for bounded RAM on wide strips; `cls`/`rec`
    /// enable arena for fast batched small-tensor reuse).
    pub fn load(
        det_path: &Path,
        cls_path: &Path,
        rec_path: &Path,
        explicit_ort_dylib: Option<&Path>,
    ) -> Result<Self, VisionError> {
        let (env, _dylib_path) = init_ort(explicit_ort_dylib)?;
        let intra = ocr_intra_threads();

        let (det, cls, rec) = std::thread::scope(|scope| {
            let env_det = &env;
            let det_handle =
                scope.spawn(move || build_cpu_ocr_session(env_det, det_path, false, intra));
            let env_cls = &env;
            let cls_handle =
                scope.spawn(move || build_cpu_ocr_session(env_cls, cls_path, true, intra));
            let env_rec = &env;
            let rec_handle =
                scope.spawn(move || build_cpu_ocr_session(env_rec, rec_path, true, intra));
            (
                det_handle.join().expect("det loader thread panicked"),
                cls_handle.join().expect("cls loader thread panicked"),
                rec_handle.join().expect("rec loader thread panicked"),
            )
        });

        let det = det?;
        let cls = cls?;
        let rec = rec?;

        let raw_chars = rec
            .session
            .metadata()?
            .custom("character")
            .ok_or_else(|| {
                VisionError(format!(
                    "OCR recognition model '{}' is missing 'character' metadata",
                    rec_path.display()
                ))
            })?;
        let rec_chars = parse_character_dict(&raw_chars);

        Ok(Self {
            det: Mutex::new(det),
            cls: Mutex::new(cls),
            rec: Mutex::new(rec),
            rec_chars,
        })
    }

    /// Run full det -> crop -> cls -> rec OCR on an RGB `ImageView`.
    ///
    /// Channels are passed through unchanged (no RGB/BGR swap), matching `ocr_engine.py` feeding
    /// an RGB numpy array directly into RapidOCR.
    pub fn run(&self, rgb: ImageView<'_>) -> Result<Vec<OcrLine>, VisionError> {
        self.run_with_options(rgb, true)
    }

    /// Same as [`OcrEngine::run`], allowing callers on already-upright pages to skip the
    /// 0°/180° orientation classifier (`use_cls = false`) to avoid per-crop `cls` inference.
    pub fn run_with_options(
        &self,
        rgb: ImageView<'_>,
        use_cls: bool,
    ) -> Result<Vec<OcrLine>, VisionError> {
        validate_image_view(rgb)?;
        let ori_w = rgb.width;
        let ori_h = rgb.height;

        // Step 1: Resize within [30, 2000] bounds.
        let (resized_opt, ratio_h, ratio_w) =
            resize_image_within_bounds(rgb, MIN_SIDE_LEN, MAX_SIDE_LEN)?;
        let bounded_view = resized_opt.as_ref().map_or(rgb, ImageBuf::as_view);

        // Step 2: Vertical padding for short or ultra-wide strips.
        let (padded_opt, pad_top) =
            apply_vertical_padding(bounded_view, VERTICAL_PAD_WH_RATIO, VERTICAL_PAD_MIN_HEIGHT)?;
        let padded_view = padded_opt.as_ref().map_or(bounded_view, ImageBuf::as_view);

        // Step 3: Text detection (DBNet).
        let boxes = self.run_det(padded_view)?;
        if boxes.is_empty() {
            return Ok(Vec::new());
        }

        // Step 4: Perspective crop each detected quad (and rotate tall vertical strips 90 deg CCW).
        let mut crops = crop_text_regions(padded_view, &boxes);

        // Step 5: Orientation classifier (0 vs 180 deg) when requested.
        if use_cls {
            self.run_cls(&mut crops)?;
        }

        // Step 6: CTC text recognition.
        let rec_results = self.run_rec(&crops)?;

        // Step 7: Map boxes back to original coordinates and filter empty/low-score lines.
        let mut out = Vec::with_capacity(boxes.len());
        for (box_pts, (text, score)) in boxes.into_iter().zip(rec_results) {
            if text.trim().is_empty() || !score.is_finite() || score < TEXT_SCORE_THRESH {
                continue;
            }
            let mapped = map_box_to_original(box_pts, pad_top, ratio_h, ratio_w, ori_h, ori_w);
            out.push(OcrLine {
                box_pts: mapped,
                text,
                score,
            });
        }

        Ok(out)
    }

    fn run_det(&self, padded: ImageView<'_>) -> Result<Vec<[[f32; 2]; 4]>, VisionError> {
        let (ph, pw) = (padded.height, padded.width);
        let min_side = ph.min(pw);
        let ratio = if min_side < DET_LIMIT_SIDE_LEN {
            DET_LIMIT_SIDE_LEN as f64 / min_side as f64
        } else {
            1.0
        };
        let mut rh = round_to_multiple_of_32((ph as f64 * ratio) as usize);
        let mut rw = round_to_multiple_of_32((pw as f64 * ratio) as usize);
        if rh == 0 || rw == 0 {
            return Ok(Vec::new());
        }
        // Keep detection input within MAX_TENSOR_ELEMENTS on narrow/tall strips by scaling down
        // proportionally (preserving 32-pixel alignment) rather than failing the whole document.
        if (rh as u128) * (rw as u128) * 3 > MAX_TENSOR_ELEMENTS as u128 {
            let max_pixels = (MAX_TENSOR_ELEMENTS / 3) as f64;
            let shrink = (max_pixels / (rh as f64 * rw as f64)).sqrt();
            rh = round_to_multiple_of_32(((rh as f64 * shrink) as usize).max(32)).max(32);
            rw = round_to_multiple_of_32(((rw as f64 * shrink) as usize).max(32)).max(32);
            // Guarantee budget even after rounding up to 32.
            while (rh as u128) * (rw as u128) * 3 > MAX_TENSOR_ELEMENTS as u128 {
                if rh >= rw && rh > 32 {
                    rh -= 32;
                } else if rw > 32 {
                    rw -= 32;
                } else {
                    break;
                }
            }
        }
        check_tensor_budget(1, 3, rh, rw)?;

        let resized = img::resize_linear(padded, rw, rh);
        let tensor_data = hwc_to_norm_chw_f32(resized.as_view());
        let input_tensor = Tensor::from_array(([1usize, 3, rh, rw], tensor_data))?;

        let (det_w, det_h, pred) = {
            let mut guard = self
                .det
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let OcrSession {
                session,
                input_name,
            } = &mut *guard;
            let outputs = session.run(ort::inputs![input_name.as_str() => &input_tensor])?;
            if outputs.len() == 0 {
                return Err(VisionError(
                    "OCR det model returned no output tensors".to_string(),
                ));
            }
            let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
            if shape.len() != 4 || shape[0] < 1 || shape[1] < 1 || shape[2] <= 0 || shape[3] <= 0 {
                return Err(VisionError(format!(
                    "unexpected OCR det output shape: {:?}",
                    &**shape
                )));
            }
            let det_h = shape[2] as usize;
            let det_w = shape[3] as usize;
            let needed = det_h
                .checked_mul(det_w)
                .ok_or_else(|| VisionError("OCR det output dimensions overflow".to_string()))?;
            if data.len() < needed {
                return Err(VisionError(format!(
                    "OCR det output length {} shorter than expected {}",
                    data.len(),
                    needed
                )));
            }
            (det_w, det_h, data[..needed].to_vec())
        };

        // DBPostProcess: binarize -> 2x2 dilation -> minAreaRect -> score -> unclip -> clip/filter.
        let raw_mask: Vec<u8> = pred.iter().map(|&v| u8::from(v > DET_THRESH)).collect();
        let mask = img::dilate_2x2(&raw_mask, det_w, det_h);
        let rects = img::extract_min_area_rects(&mask, det_w, det_h, DET_MAX_CANDIDATES);

        let max_x = pw.saturating_sub(1) as f32;
        let max_y = ph.saturating_sub(1) as f32;
        let mut boxes = Vec::new();

        for rect in rects {
            if !rect.short_side.is_finite() || rect.short_side < DET_MIN_SIZE {
                continue;
            }
            let score = img::box_score_fast(&pred, det_w, det_h, &rect.points);
            if !score.is_finite() || score < DET_BOX_THRESH {
                continue;
            }
            let (expanded, sside) = img::unclip_min_area_rect(&rect, DET_UNCLIP_RATIO);
            if !sside.is_finite() || sside < DET_UNCLIP_MIN_SIZE {
                continue;
            }

            let mut scaled = [[0.0f32; 2]; 4];
            for (dst, src) in scaled.iter_mut().zip(expanded.iter()) {
                let sx = (src[0] as f64 / det_w as f64 * pw as f64)
                    .round_ties_even()
                    .clamp(0.0, pw as f64) as i32 as f32;
                let sy = (src[1] as f64 / det_h as f64 * ph as f64)
                    .round_ties_even()
                    .clamp(0.0, ph as f64) as i32 as f32;
                *dst = [sx, sy];
            }

            let mut ordered = img::order_points_clockwise(scaled);
            for pt in &mut ordered {
                pt[0] = (pt[0].clamp(0.0, max_x) as i32) as f32;
                pt[1] = (pt[1].clamp(0.0, max_y) as i32) as f32;
            }

            let rect_w = point_dist(ordered[0], ordered[1]) as i32;
            let rect_h = point_dist(ordered[0], ordered[3]) as i32;
            if rect_w <= 3 || rect_h <= 3 {
                continue;
            }

            boxes.push(ordered);
        }

        merge_overlapping_det_boxes(&mut boxes);
        sorted_boxes(&mut boxes);
        Ok(boxes)
    }

    fn run_cls(&self, crops: &mut [ImageBuf]) -> Result<(), VisionError> {
        let n = crops.len();
        if n == 0 {
            return Ok(());
        }

        let mut indices: Vec<usize> = (0..n).collect();
        indices.sort_by(|&a, &b| {
            let ra = crops[a].width as f64 / crops[a].height as f64;
            let rb = crops[b].width as f64 / crops[b].height as f64;
            ra.total_cmp(&rb)
        });

        for chunk in indices.chunks(CLS_BATCH_SIZE) {
            let batch_len = chunk.len();
            let item_stride = 3 * CLS_HEIGHT * CLS_WIDTH;
            let mut batch_buf = vec![0.0f32; batch_len * item_stride];

            for (b_idx, &crop_idx) in chunk.iter().enumerate() {
                let crop = &crops[crop_idx];
                let ratio = crop.width as f64 / crop.height as f64;
                let resized_w = ((CLS_HEIGHT as f64 * ratio).ceil() as usize).clamp(1, CLS_WIDTH);
                let resized = img::resize_linear(crop.as_view(), resized_w, CLS_HEIGHT);
                write_norm_padded_chw(
                    resized.as_view(),
                    &mut batch_buf[b_idx * item_stride..(b_idx + 1) * item_stride],
                    CLS_HEIGHT,
                    CLS_WIDTH,
                );
            }

            let input_tensor =
                Tensor::from_array(([batch_len, 3, CLS_HEIGHT, CLS_WIDTH], batch_buf))?;

            // Hold `self.cls` lock strictly around ONNX inference so concurrent prefetch workers
            // overlap crop resizing and 180-degree rotation outside the lock.
            let rotate_flags: Vec<bool> = {
                let mut guard = self
                    .cls
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let OcrSession {
                    session,
                    input_name,
                } = &mut *guard;
                let outputs = session.run(ort::inputs![input_name.as_str() => &input_tensor])?;
                if outputs.len() == 0 {
                    return Err(VisionError(
                        "OCR cls model returned no output tensors".to_string(),
                    ));
                }
                let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
                if shape.len() != 2 || shape[0] as usize != batch_len || shape[1] < 2 {
                    return Err(VisionError(format!(
                        "unexpected OCR cls output shape: {:?}",
                        &**shape
                    )));
                }
                let num_classes = shape[1] as usize;
                let needed = batch_len
                    .checked_mul(num_classes)
                    .ok_or_else(|| VisionError("OCR cls output size overflow".to_string()))?;
                if data.len() < needed {
                    return Err(VisionError(format!(
                        "OCR cls output length {} shorter than expected {}",
                        data.len(),
                        needed
                    )));
                }
                (0..batch_len)
                    .map(|b_idx| {
                        let base = b_idx * num_classes;
                        let p0 = data[base];
                        let p1 = data[base + 1];
                        p1.is_finite() && p0.is_finite() && p1 > p0 && p1 > CLS_THRESH
                    })
                    .collect()
            };

            for (&crop_idx, should_rot) in chunk.iter().zip(rotate_flags) {
                if should_rot {
                    crops[crop_idx] = img::rot180(crops[crop_idx].as_view());
                }
            }
        }

        Ok(())
    }

    fn run_rec(&self, crops: &[ImageBuf]) -> Result<Vec<(String, f32)>, VisionError> {
        let n = crops.len();
        let mut results = vec![(String::new(), 0.0f32); n];
        if n == 0 {
            return Ok(results);
        }

        let mut indices: Vec<usize> = (0..n).collect();
        indices.sort_by(|&a, &b| {
            let ra = crops[a].width as f64 / crops[a].height as f64;
            let rb = crops[b].width as f64 / crops[b].height as f64;
            ra.total_cmp(&rb)
        });

        for chunk in indices.chunks(REC_BATCH_SIZE) {
            let batch_len = chunk.len();
            let mut max_wh_ratio = REC_BASE_WIDTH as f64 / REC_HEIGHT as f64;
            for &crop_idx in chunk {
                let crop = &crops[crop_idx];
                let wh_ratio = crop.width as f64 / crop.height as f64;
                if wh_ratio > max_wh_ratio {
                    max_wh_ratio = wh_ratio;
                }
            }

            let img_w = ((REC_HEIGHT as f64 * max_wh_ratio) as usize).max(1);
            check_tensor_budget(batch_len, 3, REC_HEIGHT, img_w)?;

            let item_stride = 3 * REC_HEIGHT * img_w;
            let mut batch_buf = vec![0.0f32; batch_len * item_stride];

            for (b_idx, &crop_idx) in chunk.iter().enumerate() {
                let crop = &crops[crop_idx];
                let ratio = crop.width as f64 / crop.height as f64;
                let resized_w = ((REC_HEIGHT as f64 * ratio).ceil() as usize).clamp(1, img_w);
                let resized = img::resize_linear(crop.as_view(), resized_w, REC_HEIGHT);
                write_norm_padded_chw(
                    resized.as_view(),
                    &mut batch_buf[b_idx * item_stride..(b_idx + 1) * item_stride],
                    REC_HEIGHT,
                    img_w,
                );
            }

            let input_tensor =
                Tensor::from_array(([batch_len, 3, REC_HEIGHT, img_w], batch_buf))?;

            // Hold `self.rec` lock strictly around ONNX inference + output copy so resize and
            // CTC greedy decoding run concurrently across prefetch workers.
            let (time_steps, num_classes, owned_data) = {
                let mut guard = self
                    .rec
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let OcrSession {
                    session,
                    input_name,
                } = &mut *guard;
                let outputs = session.run(ort::inputs![input_name.as_str() => &input_tensor])?;
                if outputs.len() == 0 {
                    return Err(VisionError(
                        "OCR rec model returned no output tensors".to_string(),
                    ));
                }
                let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
                if shape.len() != 3 || shape[0] as usize != batch_len || shape[1] < 0 || shape[2] <= 0
                {
                    return Err(VisionError(format!(
                        "unexpected OCR rec output shape: {:?}",
                        &**shape
                    )));
                }
                let time_steps = shape[1] as usize;
                let num_classes = shape[2] as usize;
                let item_elems = time_steps
                    .checked_mul(num_classes)
                    .ok_or_else(|| VisionError("OCR rec output item size overflow".to_string()))?;
                let total_elems = batch_len
                    .checked_mul(item_elems)
                    .ok_or_else(|| VisionError("OCR rec output total size overflow".to_string()))?;
                if data.len() < total_elems {
                    return Err(VisionError(format!(
                        "OCR rec output length {} shorter than expected {}",
                        data.len(),
                        total_elems
                    )));
                }
                (time_steps, num_classes, data[..total_elems].to_vec())
            };

            let item_elems = time_steps * num_classes;
            for (b_idx, &crop_idx) in chunk.iter().enumerate() {
                let slice = &owned_data[b_idx * item_elems..(b_idx + 1) * item_elems];
                results[crop_idx] =
                    ctc_greedy_decode(slice, time_steps, num_classes, &self.rec_chars);
            }
        }

        Ok(results)
    }
}

// ============================================================================
// Session Builder & Character Dictionary
// ============================================================================

fn ocr_intra_threads() -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    cores.div_ceil(2).clamp(1, 6)
}

fn build_cpu_ocr_session(
    env: &Environment,
    model_path: &Path,
    use_arena: bool,
    intra_threads: usize,
) -> ort::Result<OcrSession> {
    let mut builder = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(intra_threads)?
        .with_inter_threads(1)?
        .with_execution_providers([ep::CPU::default().with_arena_allocator(use_arena).build()])?;
    let session = builder.commit_from_file(model_path)?;
    let input_name = session
        .inputs()
        .first()
        .map(|outlet| outlet.name().to_string())
        .unwrap_or_else(|| "x".to_string());
    Ok(OcrSession {
        session,
        input_name,
    })
}

/// Build the CTC character table matching `CTCLabelDecode::get_character`:
/// index `0` = `"blank"`, indices `1..=N` = lines of `character` metadata, index `N+1` = `" "`.
fn parse_character_dict(raw: &str) -> Vec<String> {
    let mut chars = Vec::new();
    chars.push("blank".to_string());
    chars.extend(raw.lines().map(str::to_string));
    chars.push(" ".to_string());
    chars
}

// ============================================================================
// Image Preprocessing, Padding, Cropping & Postprocessing Helpers
// ============================================================================

fn validate_image_view(view: ImageView<'_>) -> Result<(), VisionError> {
    let expected = view
        .width
        .checked_mul(view.height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| {
            VisionError(format!(
                "image dimensions overflow: {}x{}",
                view.width, view.height
            ))
        })?;
    if view.width == 0 || view.height == 0 {
        return Err(VisionError(format!(
            "image dimensions must be positive: {}x{}",
            view.width, view.height
        )));
    }
    if view.data.len() != expected {
        return Err(VisionError(format!(
            "image byte length {} does not match {}x{}x3 ({expected})",
            view.data.len(),
            view.width,
            view.height
        )));
    }
    Ok(())
}

fn check_tensor_budget(n: usize, c: usize, h: usize, w: usize) -> Result<(), VisionError> {
    let elems = n
        .checked_mul(c)
        .and_then(|v| v.checked_mul(h))
        .and_then(|v| v.checked_mul(w))
        .ok_or_else(|| VisionError(format!("tensor shape overflows usize: [{n}, {c}, {h}, {w}]")))?;
    if elems > MAX_TENSOR_ELEMENTS {
        return Err(VisionError(format!(
            "tensor shape [{n}, {c}, {h}, {w}] ({elems} elements) exceeds safety limit"
        )));
    }
    Ok(())
}

fn round_to_multiple_of_32(v: usize) -> usize {
    ((v as f64 / 32.0).round_ties_even() as usize) * 32
}

/// Match `rapidocr/utils/process_img.py::resize_image_within_bounds`.
fn resize_image_within_bounds(
    rgb: ImageView<'_>,
    min_side_len: usize,
    max_side_len: usize,
) -> Result<(Option<ImageBuf>, f64, f64), VisionError> {
    let mut ratio_h = 1.0_f64;
    let mut ratio_w = 1.0_f64;
    let mut owned: Option<ImageBuf> = None;

    let (h, w) = (rgb.height, rgb.width);
    if h.max(w) > max_side_len {
        let ratio = max_side_len as f64 / h.max(w) as f64;
        let rh = round_to_multiple_of_32((h as f64 * ratio) as usize).max(32);
        let rw = round_to_multiple_of_32((w as f64 * ratio) as usize).max(32);
        check_tensor_budget(1, 3, rh, rw)?;
        ratio_h = h as f64 / rh as f64;
        ratio_w = w as f64 / rw as f64;
        owned = Some(img::resize_linear(rgb, rw, rh));
    }

    let cur_view = owned.as_ref().map_or(rgb, ImageBuf::as_view);
    let (h, w) = (cur_view.height, cur_view.width);
    if h.min(w) < min_side_len {
        let ratio = min_side_len as f64 / h.min(w) as f64;
        let rh = round_to_multiple_of_32((h as f64 * ratio) as usize).max(32);
        let rw = round_to_multiple_of_32((w as f64 * ratio) as usize).max(32);
        check_tensor_budget(1, 3, rh, rw)?;
        // Intentionally overwrites ratio_h/ratio_w to match process_img.py:118-119.
        ratio_h = h as f64 / rh as f64;
        ratio_w = w as f64 / rw as f64;
        owned = Some(img::resize_linear(cur_view, rw, rh));
    }

    Ok((owned, ratio_h, ratio_w))
}

/// Compute top/bottom zero-padding height matching `rapidocr/utils/process_img.py::apply_vertical_padding`.
fn compute_vertical_padding(
    height: usize,
    width: usize,
    width_height_ratio: f64,
    min_height: usize,
) -> usize {
    if height <= min_height || (width as f64 / height as f64) > width_height_ratio {
        let new_h = ((width as f64 / width_height_ratio) as usize).max(min_height) * 2;
        new_h.abs_diff(height) / 2
    } else {
        0
    }
}

fn apply_vertical_padding(
    view: ImageView<'_>,
    width_height_ratio: f64,
    min_height: usize,
) -> Result<(Option<ImageBuf>, usize), VisionError> {
    let pad_h = compute_vertical_padding(view.height, view.width, width_height_ratio, min_height);
    if pad_h == 0 {
        return Ok((None, 0));
    }
    let out_h = view
        .height
        .checked_add(pad_h.saturating_mul(2))
        .ok_or_else(|| VisionError("vertical padding height overflow".to_string()))?;
    check_tensor_budget(1, 3, out_h, view.width)?;
    let padded = img::copy_make_border_constant(view, pad_h, pad_h, 0, 0, [0, 0, 0]);
    Ok((Some(padded), pad_h))
}

/// Exact precomputed LUT for `(v as f32 * (1.0 / 255.0) - 0.5) / 0.5`.
fn norm_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let inv = 1.0f32 / 255.0;
        let mut t = [0.0f32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = (i as f32 * inv - 0.5) / 0.5;
        }
        t
    })
}

/// Convert contiguous HWC `u8` image into CHW `f32` normalized with `(v / 255.0 - 0.5) / 0.5`.
/// Channels are preserved in their input order (0, 1, 2).
fn hwc_to_norm_chw_f32(view: ImageView<'_>) -> Vec<f32> {
    let plane = view.width * view.height;
    let mut out = vec![0.0f32; 3 * plane];
    let (c0, rest) = out.split_at_mut(plane);
    let (c1, c2) = rest.split_at_mut(plane);
    let lut = norm_lut();

    for (i, px) in view.data.chunks_exact(3).enumerate() {
        c0[i] = lut[px[0] as usize];
        c1[i] = lut[px[1] as usize];
        c2[i] = lut[px[2] as usize];
    }
    out
}

/// Write a resized HWC `u8` crop normalized with `(v / 255.0 - 0.5) / 0.5` into the left
/// `view.width` columns of a zero-initialized `[3, dst_h, dst_w]` CHW buffer.
fn write_norm_padded_chw(view: ImageView<'_>, dst: &mut [f32], dst_h: usize, dst_w: usize) {
    debug_assert_eq!(view.height, dst_h);
    debug_assert!(view.width <= dst_w);
    let plane = dst_h * dst_w;
    let (c0, rest) = dst.split_at_mut(plane);
    let (c1, c2) = rest.split_at_mut(plane);
    let lut = norm_lut();
    let src_w = view.width;

    for y in 0..dst_h {
        let src_row = &view.data[y * src_w * 3..(y + 1) * src_w * 3];
        let dst_off = y * dst_w;
        let r0 = &mut c0[dst_off..dst_off + src_w];
        let r1 = &mut c1[dst_off..dst_off + src_w];
        let r2 = &mut c2[dst_off..dst_off + src_w];
        for (x, px) in src_row.chunks_exact(3).enumerate() {
            r0[x] = lut[px[0] as usize];
            r1[x] = lut[px[1] as usize];
            r2[x] = lut[px[2] as usize];
        }
    }
}

fn point_dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx.hypot(dy)
}

/// Sort detected boxes top-to-bottom then left-to-right within lines whose consecutive `y`
/// deltas are `< 10.0`, matching `rapidocr/ch_ppocr_det/main.py::sorted_boxes`.
/// Merges nearly-horizontal DBNet detection boxes on the same visual line that horizontally
/// overlap (or touch within `0.05 * min_h`). DBNet's unclip expansion frequently splits wide
/// large-font slide titles (e.g. "Logistics:" + ":Communication") into two overlapping quads
/// that otherwise duplicate characters and translate separately with a mid-title gap.
fn merge_overlapping_det_boxes(boxes: &mut Vec<[[f32; 2]; 4]>) {
    if boxes.len() < 2 {
        return;
    }
    let compute_bounds = |q: &[[f32; 2]; 4]| -> (f32, f32, f32, f32, bool) {
        let mut x0 = f32::INFINITY;
        let mut y0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        for &[px, py] in q {
            x0 = x0.min(px);
            y0 = y0.min(py);
            x1 = x1.max(px);
            y1 = y1.max(py);
        }
        let top_dx = (q[1][0] - q[0][0]).abs();
        let top_dy = (q[1][1] - q[0][1]).abs();
        let horiz = top_dx > 0.0 && top_dy <= 0.15 * top_dx;
        (x0, y0, x1, y1, horiz)
    };

    let mut bnds: Vec<(f32, f32, f32, f32, bool)> = boxes.iter().map(compute_bounds).collect();
    let mut i = 0;
    while i < boxes.len() {
        let (mut ax0, mut ay0, mut ax1, mut ay1, ah_ok) = bnds[i];
        if !ah_ok || ay1 <= ay0 {
            i += 1;
            continue;
        }
        let mut merged_i = false;
        let mut j = i + 1;
        while j < boxes.len() {
            let (bx0, by0, bx1, by1, bh_ok) = bnds[j];
            let bh = by1 - by0;
            if !bh_ok || bh <= 0.0 {
                j += 1;
                continue;
            }
            let ah = ay1 - ay0;
            let min_h = ah.min(bh);
            let max_h = ah.max(bh);
            if max_h <= 1.35 * min_h {
                let v_ov = ay1.min(by1) - ay0.max(by0);
                if v_ov >= 0.7 * min_h {
                    let h_gap = ax0.max(bx0) - ax1.min(bx1);
                    if h_gap <= 0.05 * min_h {
                        ax0 = ax0.min(bx0);
                        ay0 = ay0.min(by0);
                        ax1 = ax1.max(bx1);
                        ay1 = ay1.max(by1);
                        boxes[i] = [[ax0, ay0], [ax1, ay0], [ax1, ay1], [ax0, ay1]];
                        bnds[i] = (ax0, ay0, ax1, ay1, true);
                        boxes.remove(j);
                        bnds.remove(j);
                        merged_i = true;
                        continue;
                    }
                }
            }
            j += 1;
        }
        if !merged_i {
            i += 1;
        }
    }
}

fn sorted_boxes(boxes: &mut [[[f32; 2]; 4]]) {
    if boxes.len() <= 1 {
        return;
    }

    // Step 1: Stable sort by p0.y ascending.
    boxes.sort_by(|a, b| a[0][1].total_cmp(&b[0][1]));

    // Step 2: Assign line IDs whenever adjacent y delta >= 10.0.
    let mut tagged: Vec<(usize, [[f32; 2]; 4])> = Vec::with_capacity(boxes.len());
    let mut line_id = 0usize;
    tagged.push((0, boxes[0]));
    for i in 1..boxes.len() {
        if boxes[i][0][1] - boxes[i - 1][0][1] >= BOX_SORT_Y_THRESHOLD {
            line_id += 1;
        }
        tagged.push((line_id, boxes[i]));
    }

    // Step 3: Stable sort by (line_id, p0.x).
    tagged.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1[0][0].total_cmp(&b.1[0][0]))
    });

    for (dst, (_, b)) in boxes.iter_mut().zip(tagged) {
        *dst = b;
    }
}

fn crop_one_region(padded: ImageView<'_>, box_pts: [[f32; 2]; 4]) -> ImageBuf {
    let crop_w = (point_dist(box_pts[0], box_pts[1])
        .max(point_dist(box_pts[2], box_pts[3])) as usize)
        .max(1);
    let crop_h = (point_dist(box_pts[0], box_pts[3])
        .max(point_dist(box_pts[1], box_pts[2])) as usize)
        .max(1);
    let mut crop = img::warp_perspective_cubic(padded, box_pts, crop_w, crop_h);
    if (crop.height as f64 / crop.width as f64) >= CROP_ROTATE_RATIO {
        crop = img::rot90_ccw(crop.as_view());
    }
    crop
}

fn crop_text_regions(padded: ImageView<'_>, boxes: &[[[f32; 2]; 4]]) -> Vec<ImageBuf> {
    if boxes.len() < 12 {
        return boxes
            .iter()
            .map(|&box_pts| crop_one_region(padded, box_pts))
            .collect();
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(4)
        .min(boxes.len());
    if workers <= 1 {
        return boxes
            .iter()
            .map(|&box_pts| crop_one_region(padded, box_pts))
            .collect();
    }
    let chunk_len = boxes.len().div_ceil(workers);
    let mut out = Vec::with_capacity(boxes.len());
    std::thread::scope(|scope| {
        let handles: Vec<_> = boxes
            .chunks(chunk_len)
            .map(|slice| {
                scope.spawn(move || {
                    slice
                        .iter()
                        .map(|&b| crop_one_region(padded, b))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for handle in handles {
            out.extend(handle.join().expect("crop_text_regions worker panicked"));
        }
    });
    out
}

/// CTC greedy decode over a `[time_steps, num_classes]` probability slice.
///
/// Drops blanks (index 0) and consecutive duplicate class indices, appends bounds-checked
/// characters from `chars`, and averages kept probabilities rounded to 5 decimal places.
fn ctc_greedy_decode(
    probs: &[f32],
    time_steps: usize,
    num_classes: usize,
    chars: &[String],
) -> (String, f32) {
    if time_steps == 0 || num_classes == 0 {
        return (String::new(), 0.0);
    }

    let mut text = String::new();
    let mut prob_sum = 0.0_f64;
    let mut prob_count = 0usize;
    let mut prev_idx = 0usize;

    for t in 0..time_steps {
        let row = &probs[t * num_classes..(t + 1) * num_classes];
        let mut best_idx = 0usize;
        let mut best_prob = f32::NEG_INFINITY;
        for (c, &val) in row.iter().enumerate() {
            if val > best_prob {
                best_prob = val;
                best_idx = c;
            }
        }

        let keep = best_idx != 0 && (t == 0 || best_idx != prev_idx);
        prev_idx = best_idx;

        if keep
            && let Some(ch) = chars.get(best_idx)
            && best_prob.is_finite()
        {
            text.push_str(ch);
            prob_sum += best_prob as f64;
            prob_count += 1;
        }
    }

    let score = if prob_count == 0 {
        0.0
    } else {
        let mean = prob_sum / prob_count as f64;
        ((mean * 1e5).round() / 1e5) as f32
    };
    (text, score)
}

/// Map a quad from padded/resized detection space back to original image coordinates,
/// matching `rapidocr/utils/process_img.py::map_boxes_to_original`.
fn map_box_to_original(
    box_pts: [[f32; 2]; 4],
    pad_top: usize,
    ratio_h: f64,
    ratio_w: f64,
    ori_h: usize,
    ori_w: usize,
) -> [[f32; 2]; 4] {
    let mut out = [[0.0f32; 2]; 4];
    for (dst, src) in out.iter_mut().zip(box_pts.iter()) {
        let x = ((src[0] as f64) * ratio_w).clamp(0.0, ori_w as f64) as f32;
        let y = ((src[1] as f64 - pad_top as f64) * ratio_h).clamp(0.0, ori_h as f64) as f32;
        *dst = [x, y];
    }
    out
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn rect_quad(x: f32, y: f32, w: f32, h: f32) -> [[f32; 2]; 4] {
        [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
    }

    #[test]
    fn parse_character_dict_inserts_blank_and_trailing_space() {
        let dict = parse_character_dict("a\nb\r\n中\n");
        assert_eq!(dict, vec!["blank", "a", "b", "中", " "]);
    }

    #[test]
    fn sorted_boxes_groups_same_line_and_sorts_by_x() {
        let mut boxes = vec![
            rect_quad(200.0, 52.0, 40.0, 12.0), // line 1, right
            rect_quad(100.0, 14.0, 40.0, 12.0), // line 0, right (dy = 4 < 10)
            rect_quad(20.0, 10.0, 40.0, 12.0),  // line 0, left
            rect_quad(30.0, 48.0, 40.0, 12.0),  // line 1, left (dy from 14 = 34 >= 10, dy to 52 = 4 < 10)
        ];
        sorted_boxes(&mut boxes);
        let origins: Vec<(f32, f32)> = boxes.iter().map(|b| (b[0][0], b[0][1])).collect();
        assert_eq!(
            origins,
            vec![(20.0, 10.0), (100.0, 14.0), (30.0, 48.0), (200.0, 52.0)]
        );
    }

    #[test]
    fn sorted_boxes_splits_at_exact_threshold_10() {
        let mut boxes = vec![
            rect_quad(100.0, 10.0, 20.0, 10.0),
            rect_quad(10.0, 20.0, 20.0, 10.0), // dy == 10.0 -> new line
        ];
        sorted_boxes(&mut boxes);
        assert_eq!(boxes[0][0], [100.0, 10.0]);
        assert_eq!(boxes[1][0], [10.0, 20.0]);
    }

    #[test]
    fn ctc_greedy_decode_collapses_duplicates_and_blanks() {
        // chars: 0="blank", 1="A", 2="B", 3=" "
        let chars = parse_character_dict("A\nB");
        assert_eq!(chars.len(), 4);

        // Sequence of argmax indices: [0, 1, 1, 0, 1, 2, 2, 3]
        // Expected kept steps: t=1 (A, 0.9), t=4 (A, 0.8), t=5 (B, 0.7), t=7 (" ", 0.6)
        // Result: "AAB ", mean = (0.9 + 0.8 + 0.7 + 0.6) / 4 = 0.75
        let rows: [[f32; 4]; 8] = [
            [0.95, 0.01, 0.02, 0.02], // blank
            [0.05, 0.90, 0.03, 0.02], // A (keep)
            [0.05, 0.85, 0.05, 0.05], // A (dup, skip)
            [0.99, 0.00, 0.01, 0.00], // blank
            [0.05, 0.80, 0.10, 0.05], // A after blank (keep)
            [0.10, 0.10, 0.70, 0.10], // B (keep)
            [0.10, 0.10, 0.75, 0.05], // B (dup, skip)
            [0.10, 0.10, 0.20, 0.60], // space (keep)
        ];
        let flat: Vec<f32> = rows.into_iter().flatten().collect();
        let (text, score) = ctc_greedy_decode(&flat, 8, 4, &chars);
        assert_eq!(text, "AAB ");
        assert!((score - 0.75).abs() < 1e-5);
    }

    #[test]
    fn ctc_greedy_decode_all_blanks_and_oob_safe() {
        let chars = parse_character_dict("X"); // len = 3: ["blank", "X", " "]
        // All blanks
        let blanks = vec![0.9, 0.05, 0.05, 0.8, 0.1, 0.1];
        let (text, score) = ctc_greedy_decode(&blanks, 2, 3, &chars);
        assert_eq!(text, "");
        assert_eq!(score, 0.0);

        // Out-of-bounds class index 3 when chars.len() == 3 must not panic.
        let oob = vec![0.0, 0.1, 0.1, 0.8];
        let (text, score) = ctc_greedy_decode(&oob, 1, 4, &chars);
        assert_eq!(text, "");
        assert_eq!(score, 0.0);
    }

    #[test]
    fn ctc_greedy_decode_rounds_score_to_5_decimals() {
        let chars = parse_character_dict("A\nB\nC");
        let rows: [[f32; 5]; 3] = [
            [0.0, 0.999991, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.999992, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.999993, 0.0],
        ];
        let flat: Vec<f32> = rows.into_iter().flatten().collect();
        let (text, score) = ctc_greedy_decode(&flat, 3, 5, &chars);
        assert_eq!(text, "ABC");
        assert_eq!(score, 0.99999);
    }

    #[test]
    fn vertical_padding_matches_rapidocr_math() {
        // Normal page (1240 x 1754): h > 30 and w/h < 8 -> 0 pad
        assert_eq!(compute_vertical_padding(1754, 1240, 8.0, 30), 0);

        // Short image (h = 20, w = 100): new_h = max(12, 30) * 2 = 60, pad = |60 - 20| / 2 = 20
        assert_eq!(compute_vertical_padding(20, 100, 8.0, 30), 20);

        // Ultra-wide strip (h = 40, w = 800): w/h = 20 > 8 -> new_h = max(100, 30) * 2 = 200,
        // pad = |200 - 40| / 2 = 80
        assert_eq!(compute_vertical_padding(40, 800, 8.0, 30), 80);

        // Boundary: h == 30 triggers padding (h <= min_height)
        assert_eq!(compute_vertical_padding(30, 100, 8.0, 30), 15);
    }

    #[test]
    fn map_box_to_original_subtracts_pad_scales_and_clamps() {
        let quad = [
            [-5.0, 15.0],
            [510.0, 15.0],
            [510.0, 120.0],
            [-5.0, 120.0],
        ];
        // pad_top = 20, ratio_h = 2.0, ratio_w = 1.5, ori = (200, 600)
        // x: -5 * 1.5 -> 0; 510 * 1.5 = 765 -> clamped to 600
        // y: (15 - 20) * 2 = -10 -> 0; (120 - 20) * 2 = 200 -> 200
        let mapped = map_box_to_original(quad, 20, 2.0, 1.5, 200, 600);
        assert_eq!(
            mapped,
            [[0.0, 0.0], [600.0, 0.0], [600.0, 200.0], [0.0, 200.0]]
        );
    }

    #[test]
    fn merge_overlapping_det_boxes_unifies_split_titles_without_merging_columns() {
        // Overlapping same-line title fragments (e.g. "Logistics:" + ":Communication") merge into one quad.
        let mut boxes = vec![
            [[44.0, 26.0], [252.0, 26.0], [252.0, 72.0], [44.0, 72.0]],
            [[219.0, 26.0], [543.0, 26.0], [543.0, 72.0], [219.0, 72.0]],
            // Distinct diagram columns on the same line (gap = 22px > 0.05 * 14px) stay separate.
            [[143.0, 227.0], [235.0, 227.0], [235.0, 241.0], [143.0, 241.0]],
            [[257.0, 227.0], [395.0, 227.0], [395.0, 241.0], [257.0, 241.0]],
        ];
        merge_overlapping_det_boxes(&mut boxes);
        assert_eq!(boxes.len(), 3);
        assert_eq!(boxes[0], [[44.0, 26.0], [543.0, 26.0], [543.0, 72.0], [44.0, 72.0]]);
        assert_eq!(boxes[1][0][0], 143.0);
        assert_eq!(boxes[2][0][0], 257.0);
    }
}
