//! [INPUT]: depends on `ort` (load-dynamic, api-30, coreml, directml), `crate::vision`
//!          (`VisionError`, `ImageView`, `init_ort`, `coreml_cache_dir`, `is_coreml_available`,
//!          `is_directml_available`), and `crate::vision::img` (`resize_linear`,
//!          `copy_make_border_constant`)
//! [OUTPUT]: provides `LayoutBox` and `LayoutModel` (`load`, `provider`, `predict`)
//! [POS]: DocLayout-YOLO ONNX inference module inside `src/vision` with static 1024x1024
//!        input shapes, CoreML/DirectML GPU acceleration, and automatic CPU fallback
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use super::img;
use super::{ImageView, VisionError, init_ort};

// ============================================================================
// Constants & Default Labels
// ============================================================================

const INPUT_SIZE: usize = 1024;
const MAX_LABEL_INDEX: usize = 10_000;

const PROVIDER_CPU: u8 = 0;
const PROVIDER_COREML: u8 = 1;
const PROVIDER_DML: u8 = 2;

const DEFAULT_NAMES: &[&str] = &[
    "title",
    "plain text",
    "abandon",
    "figure",
    "figure_caption",
    "table",
    "table_caption",
    "table_footnote",
    "isolate_formula",
    "formula_caption",
];

// ============================================================================
// Public Types
// ============================================================================

#[derive(Debug, Clone)]
pub struct LayoutBox {
    pub label: String,
    pub class_id: usize,
    pub conf: f32,
    pub xyxy: [f32; 4],
}

struct LayoutInner {
    session: Session,
    input_name: String,
    on_directml: bool,
}

/// Thread-safe DocLayout-YOLO ONNX session with hardware acceleration and CPU fallback.
///
/// Inference calls are serialized via an internal `Mutex` so DirectML (which forbids concurrent
/// runs on a single session) and `ort::Session::run(&mut self)` can be shared safely across
/// threads via `&self`.
pub struct LayoutModel {
    inner: Mutex<LayoutInner>,
    provider_id: AtomicU8,
    fallback_reason: Option<String>,
    names: Vec<String>,
    model_path: PathBuf,
    env: Environment,
}

// ============================================================================
// Model Loading & Execution Provider Selection
// ============================================================================

impl LayoutModel {
    /// Load a DocLayout-YOLO ONNX model with platform-appropriate execution provider selection:
    /// - `PDF2ZH_NO_GPU=1` forces CPU on all platforms.
    /// - macOS: CoreML EP with cached static `[1, 3, 1024, 1024]` input, falling back to CPU.
    /// - Windows: DirectML EP with static `[1, 3, 1024, 1024]` input and runtime CPU fallback.
    /// - Other platforms (or when GPU EP initialization fails): CPU EP.
    pub fn load(
        model_path: &Path,
        explicit_ort_dylib: Option<&Path>,
    ) -> Result<Self, VisionError> {
        let (env, dylib_path) = init_ort(explicit_ort_dylib)?;
        let no_gpu = std::env::var("PDF2ZH_NO_GPU").ok().as_deref() == Some("1");
        let _ = (&dylib_path, no_gpu);

        let mut loaded: Option<(Session, u8, bool)> = None;
        let mut fallback_reason: Option<String> = None;

        #[cfg(target_os = "macos")]
        if !no_gpu {
            if super::is_coreml_available() {
                match build_coreml_session(&env, model_path, &dylib_path) {
                    Ok(session) => loaded = Some((session, PROVIDER_COREML, false)),
                    Err(err) => {
                        fallback_reason = Some(format!("CoreML session init failed: {err}"));
                    }
                }
            } else {
                fallback_reason = Some("CoreMLExecutionProvider not available in ORT build".to_string());
            }
        }

        #[cfg(target_os = "windows")]
        if !no_gpu {
            if super::is_directml_available() {
                match build_directml_session(&env, model_path) {
                    Ok(session) => loaded = Some((session, PROVIDER_DML, true)),
                    Err(err) => {
                        fallback_reason = Some(format!("DirectML session init failed: {err}"));
                    }
                }
            } else {
                fallback_reason = Some("DmlExecutionProvider not available in ORT build".to_string());
            }
        }

        let (session, provider_id, on_directml) = match loaded {
            Some(tuple) => tuple,
            None => {
                let session = build_cpu_session(&env, model_path)?;
                (session, PROVIDER_CPU, false)
            }
        };

        let names = session
            .metadata()
            .ok()
            .and_then(|meta| meta.custom("names"))
            .and_then(|raw| parse_names_metadata(&raw))
            .unwrap_or_else(default_names);

        let input_name = session
            .inputs()
            .first()
            .map(|outlet| outlet.name().to_string())
            .unwrap_or_else(|| "images".to_string());

        Ok(Self {
            inner: Mutex::new(LayoutInner {
                session,
                input_name,
                on_directml,
            }),
            provider_id: AtomicU8::new(provider_id),
            fallback_reason,
            names,
            model_path: model_path.to_path_buf(),
            env,
        })
    }

    /// Name of the active ONNX Runtime execution provider.
    pub fn provider(&self) -> &str {
        match self.provider_id.load(Ordering::Relaxed) {
            PROVIDER_COREML => "CoreMLExecutionProvider",
            PROVIDER_DML => "DmlExecutionProvider",
            _ => "CPUExecutionProvider",
        }
    }

    /// Diagnostic reason if hardware EP initialization fell back to CPU (`None` otherwise).
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    /// Run DocLayout-YOLO detection on an RGB `ImageView`, returning boxes in input pixel
    /// coordinates with `conf > conf_thresh`.
    pub fn predict(
        &self,
        rgb: ImageView<'_>,
        conf_thresh: f32,
    ) -> Result<Vec<LayoutBox>, VisionError> {
        validate_image_view(rgb)?;
        if !conf_thresh.is_finite() {
            return Err(VisionError(format!(
                "invalid confidence threshold: {conf_thresh}"
            )));
        }

        let orig_w = rgb.width;
        let orig_h = rgb.height;

        // Letterbox resize + pad (114, 114, 114) + HWC RGB -> CHW BGR [0, 1] in a single tensor pass.
        let r = (INPUT_SIZE as f64 / orig_h as f64).min(INPUT_SIZE as f64 / orig_w as f64);
        let resized_h = ((orig_h as f64 * r).round_ties_even() as usize).clamp(1, INPUT_SIZE);
        let resized_w = ((orig_w as f64 * r).round_ties_even() as usize).clamp(1, INPUT_SIZE);

        let pad_w = INPUT_SIZE - resized_w;
        let pad_h = INPUT_SIZE - resized_h;
        let top = pad_h / 2;
        let left = pad_w / 2;
        let tensor_data = if resized_w == orig_w && resized_h == orig_h {
            letterbox_rgb_to_bgr_chw_f32(rgb, top, left, INPUT_SIZE)
        } else {
            let resized = img::resize_linear(rgb, resized_w, resized_h);
            letterbox_rgb_to_bgr_chw_f32(resized.as_view(), top, left, INPUT_SIZE)
        };
        let input_tensor = Tensor::from_array(([1usize, 3, INPUT_SIZE, INPUT_SIZE], tensor_data))?;

        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let raw_rows = run_with_dml_fallback(
            &mut guard,
            &self.env,
            &self.model_path,
            &self.provider_id,
            &input_tensor,
        )?;

        let mut out = Vec::new();
        for row in raw_rows {
            let conf = row[4];
            if !conf.is_finite() || conf <= conf_thresh {
                continue;
            }
            let raw_xyxy = [row[0], row[1], row[2], row[3]];
            let raw_cls = row[5];
            if !raw_cls.is_finite() || raw_xyxy.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let xyxy = scale_boxes(raw_xyxy, (INPUT_SIZE, INPUT_SIZE), (orig_h, orig_w));
            if xyxy.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let class_id = raw_cls.round().max(0.0) as usize;
            let label = self
                .names
                .get(class_id)
                .cloned()
                .unwrap_or_else(|| class_id.to_string());
            out.push(LayoutBox {
                label,
                class_id,
                conf,
                xyxy,
            });
        }

        // Sort detections by confidence descending.
        out.sort_by(|a, b| b.conf.total_cmp(&a.conf));
        Ok(out)
    }
}

// ============================================================================
// Session Builders & Runtime Fallback
// ============================================================================

#[cfg(target_os = "macos")]
fn build_coreml_session(
    env: &Environment,
    model_path: &Path,
    dylib_path: &Path,
) -> Result<Session, VisionError> {
    let cache_dir = super::coreml_cache_dir(model_path, dylib_path)?;
    let cache_dir_str = cache_dir.to_string_lossy().into_owned();
    let session = build_coreml_session_ort(env, model_path, &cache_dir_str)?;
    Ok(session)
}

#[cfg(target_os = "macos")]
fn build_coreml_session_ort(
    env: &Environment,
    model_path: &Path,
    cache_dir: &str,
) -> ort::Result<Session> {
    // Prefer MLProgram (macOS 12+): 670/681 nodes in 4 partitions, ~5.7x faster cold compile
    // and ~1.36x faster per-page inference than legacy NeuralNetwork format. Fall back cleanly
    // to NeuralNetwork if an older macOS rejects MLProgram.
    let mlprogram = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_dimension_override("batch", 1)?
        .with_dimension_override("height", INPUT_SIZE as i64)?
        .with_dimension_override("width", INPUT_SIZE as i64)?
        .with_execution_providers([
            ep::CoreML::default()
                .with_model_format(ep::coreml::ModelFormat::MLProgram)
                .with_compute_units(ep::coreml::ComputeUnits::All)
                .with_model_cache_dir(cache_dir)
                .build()
                .error_on_failure(),
            ep::CPU::default().build(),
        ])?
        .commit_from_file(model_path);
    if mlprogram.is_ok() {
        return mlprogram;
    }

    let mut builder = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_dimension_override("batch", 1)?
        .with_dimension_override("height", INPUT_SIZE as i64)?
        .with_dimension_override("width", INPUT_SIZE as i64)?
        .with_execution_providers([
            ep::CoreML::default()
                .with_model_cache_dir(cache_dir)
                .build()
                .error_on_failure(),
            ep::CPU::default().build(),
        ])?;
    builder.commit_from_file(model_path)
}

#[cfg(target_os = "windows")]
fn build_directml_session(env: &Environment, model_path: &Path) -> ort::Result<Session> {
    let mut builder = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_memory_pattern(false)?
        .with_parallel_execution(false)?
        .with_dimension_override("batch", 1)?
        .with_dimension_override("height", INPUT_SIZE as i64)?
        .with_dimension_override("width", INPUT_SIZE as i64)?
        .with_execution_providers([
            ep::DirectML::default().build().error_on_failure(),
            ep::CPU::default().build(),
        ])?;
    builder.commit_from_file(model_path)
}

fn build_cpu_session(env: &Environment, model_path: &Path) -> ort::Result<Session> {
    let mut builder = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_execution_providers([ep::CPU::default().build()])?;
    builder.commit_from_file(model_path)
}

/// Generic one-shot GPU -> CPU fallback execution helper, shared by `run_with_dml_fallback` and
/// tested directly with mock sessions without requiring a Windows GPU.
fn run_with_gpu_fallback<S, T, RunFn, RebuildFn>(
    session: &mut S,
    on_gpu: &mut bool,
    mut run: RunFn,
    mut rebuild_cpu: RebuildFn,
) -> Result<T, VisionError>
where
    RunFn: FnMut(&mut S) -> Result<T, VisionError>,
    RebuildFn: FnMut() -> Result<S, VisionError>,
{
    match run(session) {
        Ok(val) => Ok(val),
        Err(first_err) if *on_gpu => {
            let cpu_session = rebuild_cpu().map_err(|rebuild_err| {
                VisionError(format!(
                    "DirectML run failed ({first_err}) and CPU fallback failed ({rebuild_err})"
                ))
            })?;
            *session = cpu_session;
            *on_gpu = false;
            run(session)
        }
        Err(err) => Err(err),
    }
}

fn run_with_dml_fallback(
    inner: &mut LayoutInner,
    env: &Environment,
    model_path: &Path,
    provider_id: &AtomicU8,
    input_tensor: &Tensor<f32>,
) -> Result<Vec<[f32; 6]>, VisionError> {
    let mut on_dml = inner.on_directml;
    let res = run_with_gpu_fallback(
        inner,
        &mut on_dml,
        |state| run_session_once(state, input_tensor),
        || {
            let cpu_session = build_cpu_session(env, model_path).map_err(VisionError::from)?;
            let input_name = cpu_session
                .inputs()
                .first()
                .map(|outlet| outlet.name().to_string())
                .unwrap_or_else(|| "images".to_string());
            provider_id.store(PROVIDER_CPU, Ordering::Relaxed);
            Ok(LayoutInner {
                session: cpu_session,
                input_name,
                on_directml: false,
            })
        },
    );
    inner.on_directml = on_dml;
    res
}

fn run_session_once(
    inner: &mut LayoutInner,
    input_tensor: &Tensor<f32>,
) -> Result<Vec<[f32; 6]>, VisionError> {
    let LayoutInner {
        session,
        input_name,
        ..
    } = inner;
    let outputs = session.run(ort::inputs![input_name.as_str() => input_tensor])?;
    if outputs.len() == 0 {
        return Err(VisionError(
            "DocLayout model returned no output tensors".to_string(),
        ));
    }
    let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
    if shape.len() != 3 || shape[0] < 1 || shape[1] < 0 || shape[2] < 6 {
        return Err(VisionError(format!(
            "unexpected DocLayout output tensor shape: {:?}",
            &**shape
        )));
    }

    let num_boxes = shape[1] as usize;
    let cols = shape[2] as usize;
    let required = num_boxes
        .checked_mul(cols)
        .ok_or_else(|| VisionError("DocLayout output tensor size overflow".to_string()))?;
    if data.len() < required {
        return Err(VisionError(format!(
            "DocLayout output data length {} shorter than expected {}",
            data.len(),
            required
        )));
    }

    let mut rows = Vec::with_capacity(num_boxes);
    for i in 0..num_boxes {
        let base = i * cols;
        rows.push([
            data[base],
            data[base + 1],
            data[base + 2],
            data[base + 3],
            data[base + 4],
            data[base + 5],
        ]);
    }
    Ok(rows)
}

// ============================================================================
// Preprocessing, Box Scaling & Metadata Parsing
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

/// Fused letterbox constant-border padding (`114/255`) + HWC RGB -> CHW BGR `[0, 1]` conversion.
fn letterbox_rgb_to_bgr_chw_f32(
    view: ImageView<'_>,
    top: usize,
    left: usize,
    side: usize,
) -> Vec<f32> {
    const INV_255: f32 = 1.0f32 / 255.0;
    const PAD_VAL: f32 = 114.0f32 * INV_255;
    let plane = side * side;
    let mut out = vec![PAD_VAL; 3 * plane];
    let (ch_b, rest) = out.split_at_mut(plane);
    let (ch_g, ch_r) = rest.split_at_mut(plane);

    let src_w = view.width;
    let src_stride = src_w * 3;
    for y in 0..view.height {
        let src_row = &view.data[y * src_stride..(y + 1) * src_stride];
        let dst_off = (top + y) * side + left;
        let b_row = &mut ch_b[dst_off..dst_off + src_w];
        let g_row = &mut ch_g[dst_off..dst_off + src_w];
        let r_row = &mut ch_r[dst_off..dst_off + src_w];
        for (x, px) in src_row.chunks_exact(3).enumerate() {
            b_row[x] = px[2] as f32 * INV_255;
            g_row[x] = px[1] as f32 * INV_255;
            r_row[x] = px[0] as f32 * INV_255;
        }
    }
    out
}

#[cfg(test)]
fn rgb_hwc_to_bgr_chw_f32(view: ImageView<'_>) -> Vec<f32> {
    let plane = view.width * view.height;
    let mut out = vec![0.0f32; 3 * plane];
    let (ch_b, rest) = out.split_at_mut(plane);
    let (ch_g, ch_r) = rest.split_at_mut(plane);
    let inv = 1.0f32 / 255.0;

    for (i, px) in view.data.chunks_exact(3).enumerate() {
        ch_b[i] = px[2] as f32 * inv;
        ch_g[i] = px[1] as f32 * inv;
        ch_r[i] = px[0] as f32 * inv;
    }
    out
}

/// Rescale `[x1, y1, x2, y2]` from padded model space `(img1_h, img1_w)` back to original image
/// space `(img0_h, img0_w)` by removing letterbox padding and rescaling.
fn scale_boxes(
    xyxy: [f32; 4],
    img1_shape: (usize, usize),
    img0_shape: (usize, usize),
) -> [f32; 4] {
    let (img1_h, img1_w) = (img1_shape.0 as f64, img1_shape.1 as f64);
    let (img0_h, img0_w) = (img0_shape.0 as f64, img0_shape.1 as f64);

    let gain = (img1_h / img0_h).min(img1_w / img0_w);
    let pad_x = ((img1_w - img0_w * gain) / 2.0 - 0.1).round_ties_even();
    let pad_y = ((img1_h - img0_h * gain) / 2.0 - 0.1).round_ties_even();

    [
        ((xyxy[0] as f64 - pad_x) / gain) as f32,
        ((xyxy[1] as f64 - pad_y) / gain) as f32,
        ((xyxy[2] as f64 - pad_x) / gain) as f32,
        ((xyxy[3] as f64 - pad_y) / gain) as f32,
    ]
}

fn default_names() -> Vec<String> {
    DEFAULT_NAMES.iter().map(|s| (*s).to_string()).collect()
}

/// Parse a Python-style integer-to-string dict literal such as
/// `{0: 'title', 1: 'plain text', 2: 'abandon'}` into a dense `Vec<String>` indexed by class ID.
fn parse_names_metadata(raw: &str) -> Option<Vec<String>> {
    let trimmed = raw.trim();
    let inner = trimmed.strip_prefix('{')?.strip_suffix('}')?.trim();
    if inner.is_empty() {
        return None;
    }

    let bytes = inner.as_bytes();
    let mut pos = 0usize;
    let mut entries: Vec<(usize, String)> = Vec::new();
    let mut max_idx = 0usize;

    while pos < bytes.len() {
        skip_ws(bytes, &mut pos);
        if pos >= bytes.len() {
            break;
        }

        // Parse integer key.
        let key_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos == key_start {
            return None;
        }
        let idx: usize = inner[key_start..pos].parse().ok()?;
        if idx > MAX_LABEL_INDEX {
            return None;
        }

        skip_ws(bytes, &mut pos);
        if pos >= bytes.len() || bytes[pos] != b':' {
            return None;
        }
        pos += 1;

        skip_ws(bytes, &mut pos);
        let label = parse_quoted_string(inner, &mut pos)?;
        max_idx = max_idx.max(idx);
        entries.push((idx, label));

        skip_ws(bytes, &mut pos);
        if pos < bytes.len() {
            if bytes[pos] == b',' {
                pos += 1;
            } else {
                return None;
            }
        }
    }

    if entries.is_empty() {
        return None;
    }

    let mut out: Vec<String> = (0..=max_idx).map(|i| i.to_string()).collect();
    for (idx, label) in entries {
        out[idx] = label;
    }
    Some(out)
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn parse_quoted_string(src: &str, pos: &mut usize) -> Option<String> {
    let bytes = src.as_bytes();
    if *pos >= bytes.len() {
        return None;
    }
    let quote = bytes[*pos];
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    *pos += 1;

    let mut out = String::new();
    let mut chars = src[*pos..].char_indices();
    while let Some((rel_idx, ch)) = chars.next() {
        if ch == '\\' {
            let (_, escaped) = chars.next()?;
            match escaped {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '\\' => out.push('\\'),
                '\'' => out.push('\''),
                '"' => out.push('"'),
                other => out.push(other),
            }
        } else if ch == quote as char {
            *pos += rel_idx + 1;
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_docstructbench_names_dict() {
        let meta = "{0: 'title', 1: 'plain text', 2: 'abandon', 3: 'figure', 4: 'figure_caption', \
                    5: 'table', 6: 'table_caption', 7: 'table_footnote', 8: 'isolate_formula', \
                    9: 'formula_caption'}";
        let names = parse_names_metadata(meta).expect("should parse standard metadata");
        assert_eq!(names.len(), 10);
        assert_eq!(names[0], "title");
        assert_eq!(names[1], "plain text");
        assert_eq!(names[8], "isolate_formula");
        assert_eq!(names[9], "formula_caption");
        assert_eq!(names, default_names());
    }

    #[test]
    fn parse_names_handles_double_quotes_escapes_and_out_of_order_keys() {
        let meta = r#"{ 2 : "can't stop", 0: 'alpha\'beta', 1: "plain", }"#;
        let names = parse_names_metadata(meta).expect("should parse flexible dict");
        assert_eq!(names, vec!["alpha'beta", "plain", "can't stop"]);
    }

    #[test]
    fn parse_names_rejects_malformed_and_huge_indices() {
        assert!(parse_names_metadata("").is_none());
        assert!(parse_names_metadata("{}").is_none());
        assert!(parse_names_metadata("not a dict").is_none());
        assert!(parse_names_metadata("{0: 'unterminated}").is_none());
        assert!(parse_names_metadata("{99999999: 'oom'}").is_none());
        assert!(parse_names_metadata("{-1: 'neg'}").is_none());
    }

    #[test]
    fn scale_boxes_portrait_page_removes_horizontal_pad() {
        // Typical A4 portrait at 150 DPI: 1240 x 1754 (width x height)
        let img1 = (1024, 1024);
        let img0 = (1754, 1240);
        let gain = 1024.0_f64 / 1754.0_f64;
        let pad_x = ((1024.0 - 1240.0 * gain) / 2.0 - 0.1).round_ties_even();
        let pad_y = ((1024.0 - 1754.0 * gain) / 2.0 - 0.1).round_ties_even();
        assert_eq!(pad_y, 0.0);
        assert_eq!(pad_x, 150.0);

        let box_in_1024 = [pad_x as f32, 0.0, (1024.0 - pad_x) as f32, 1024.0];
        let scaled = scale_boxes(box_in_1024, img1, img0);
        assert!((scaled[0] - 0.0).abs() < 1e-4);
        assert!((scaled[1] - 0.0).abs() < 1e-4);
        assert!((scaled[2] - 1240.0).abs() < 1.5);
        assert!((scaled[3] - 1754.0).abs() < 1e-3);
    }

    #[test]
    fn scale_boxes_landscape_page_removes_vertical_pad() {
        let img1 = (1024, 1024);
        let img0 = (512, 1024); // gain = 1.0, pad_x = 0, pad_y = round(256 - 0.1) = 256
        let scaled = scale_boxes([10.0, 266.0, 100.0, 366.0], img1, img0);
        assert_eq!(scaled, [10.0, 10.0, 100.0, 110.0]);
    }

    #[test]
    fn rgb_hwc_to_bgr_chw_swaps_r_and_b() {
        // 2x1 RGB image: pixel 0 = (255, 128, 0), pixel 1 = (0, 64, 255)
        let data = vec![255u8, 128, 0, 0, 64, 255];
        let view = ImageView::new(&data, 2, 1).unwrap();
        let chw = rgb_hwc_to_bgr_chw_f32(view);
        assert_eq!(chw.len(), 6);
        // Channel 0 = B: [0.0, 1.0]
        assert!((chw[0] - 0.0).abs() < 1e-6);
        assert!((chw[1] - 1.0).abs() < 1e-6);
        // Channel 1 = G: [128/255, 64/255]
        assert!((chw[2] - 128.0 / 255.0).abs() < 1e-6);
        assert!((chw[3] - 64.0 / 255.0).abs() < 1e-6);
        // Channel 2 = R: [1.0, 0.0]
        assert!((chw[4] - 1.0).abs() < 1e-6);
        assert!((chw[5] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn gpu_fallback_switches_permanently_to_cpu_and_propagates_cpu_errors() {
        struct MockSess {
            provider: &'static str,
            fail: bool,
            runs: usize,
        }

        let mut sess = MockSess {
            provider: "DmlExecutionProvider",
            fail: false,
            runs: 0,
        };
        let mut on_gpu = true;
        let mut rebuilds = 0usize;

        // 1. Healthy GPU run succeeds without rebuilding.
        let r1 = run_with_gpu_fallback(
            &mut sess,
            &mut on_gpu,
            |s| {
                s.runs += 1;
                if s.fail {
                    Err(VisionError("DXGI_ERROR_DEVICE_REMOVED".to_string()))
                } else {
                    Ok(s.provider)
                }
            },
            || {
                rebuilds += 1;
                Ok(MockSess {
                    provider: "CPUExecutionProvider",
                    fail: false,
                    runs: 0,
                })
            },
        )
        .unwrap();
        assert_eq!(r1, "DmlExecutionProvider");
        assert!(on_gpu);
        assert_eq!(rebuilds, 0);

        // 2. First GPU failure rebuilds CPU session once and retries on CPU.
        sess.fail = true;
        let r2 = run_with_gpu_fallback(
            &mut sess,
            &mut on_gpu,
            |s| {
                s.runs += 1;
                if s.fail {
                    Err(VisionError("DXGI_ERROR_DEVICE_REMOVED".to_string()))
                } else {
                    Ok(s.provider)
                }
            },
            || {
                rebuilds += 1;
                Ok(MockSess {
                    provider: "CPUExecutionProvider",
                    fail: false,
                    runs: 0,
                })
            },
        )
        .unwrap();
        assert_eq!(r2, "CPUExecutionProvider");
        assert!(!on_gpu);
        assert_eq!(rebuilds, 1);

        // 3. Subsequent run stays on CPU without touching GPU.
        let r3 = run_with_gpu_fallback(
            &mut sess,
            &mut on_gpu,
            |s| {
                s.runs += 1;
                Ok(s.provider)
            },
            || {
                rebuilds += 1;
                unreachable!("must not rebuild once already on CPU")
            },
        )
        .unwrap();
        assert_eq!(r3, "CPUExecutionProvider");
        assert_eq!(rebuilds, 1);

        // 4. Failure on CPU propagates to caller without triggering another rebuild.
        sess.fail = true;
        let err = run_with_gpu_fallback(
            &mut sess,
            &mut on_gpu,
            |s| {
                s.runs += 1;
                if s.fail {
                    Err(VisionError("cpu runtime error".to_string()))
                } else {
                    Ok(s.provider)
                }
            },
            || {
                rebuilds += 1;
                unreachable!("must not rebuild on CPU failure")
            },
        )
        .unwrap_err();
        assert!(err.0.contains("cpu runtime error"));
        assert_eq!(rebuilds, 1);
    }

    #[test]
    fn fused_letterbox_rgb_to_bgr_chw_matches_two_step_exact() {
        let w = 5usize;
        let h = 3usize;
        let data: Vec<u8> = (0..(w * h * 3)).map(|i| ((i * 37) % 256) as u8).collect();
        let view = ImageView::new(&data, w, h).unwrap();
        let side = 8usize;
        let top = (side - h) / 2;
        let bottom = side - h - top;
        let left = (side - w) / 2;
        let right = side - w - left;

        let padded = img::copy_make_border_constant(view, top, bottom, left, right, [114, 114, 114]);
        let expected = rgb_hwc_to_bgr_chw_f32(padded.as_view());
        let actual = letterbox_rgb_to_bgr_chw_f32(view, top, left, side);
        assert_eq!(actual, expected);
    }
}
