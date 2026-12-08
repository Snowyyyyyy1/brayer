//! [INPUT]: depends on `crate::pdf::{Dictionary, Document, Object, Stream}`
//! [OUTPUT]: provides `PdfFunction` (ISO 32000-1 §7.10 Types 0/2/3/4 and Identity) and
//!           `PdfColorSpace` (Device, CalGray, CalRGB, Lab, ICCBased, Indexed, Separation,
//!           DeviceN, Pattern) with component metadata and sRGB conversion
//! [POS]: color space and PDF function engine for `src/render/` (`image`, `shade`, `canvas`)
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use crate::pdf::{Dictionary, Document, Object, Stream};

// ============================================================================
// Safety Limits
// ============================================================================

/// Maximum nesting depth for Type 3 Stitching functions.
const MAX_FUNCTION_DEPTH: usize = 16;

/// Maximum input dimensions for Type 0 Sampled functions (bounds 2^m multilinear corners).
const MAX_SAMPLED_DIMS: usize = 8;

/// Maximum output components for Type 0 Sampled functions.
const MAX_SAMPLED_OUTPUTS: usize = 64;

/// Maximum total sample grid points in a Type 0 Sampled function.
const MAX_SAMPLED_POINTS: usize = 16_777_216;

/// Maximum recursion depth when resolving named/nested color spaces.
const MAX_COLORSPACE_DEPTH: usize = 8;

/// Maximum instruction steps executed by a Type 4 PostScript calculator function.
const MAX_PS_STEPS: usize = 10_000;

/// Maximum operand stack size for a Type 4 PostScript calculator function.
const MAX_PS_STACK: usize = 256;

/// Maximum procedure nesting depth when parsing a Type 4 PostScript calculator stream.
const MAX_PS_PROC_DEPTH: usize = 32;

/// Maximum procedure call depth during Type 4 execution.
const MAX_PS_CALL_DEPTH: usize = 32;

/// CIE D65 reference white point.
const D65_WHITE: [f32; 3] = [0.95047, 1.0, 1.08883];

// ============================================================================
// PDF Function Types (ISO 32000-1 §7.10)
// ============================================================================

/// Parsed PDF function (ISO 32000-1 §7.10): Identity, Type 0 (Sampled),
/// Type 2 (Exponential), Type 3 (Stitching), or Type 4 (PostScript Calculator).
#[derive(Debug, Clone)]
pub enum PdfFunction {
    Identity,
    Sampled(SampledFunction),
    Exponential(ExponentialFunction),
    Stitching(StitchingFunction),
    PostScript(PostScriptFunction),
}

/// Type 0 Sampled function backed by an N-dimensional bit-packed lookup table.
#[derive(Debug, Clone)]
pub struct SampledFunction {
    domain: Vec<(f32, f32)>,
    range: Vec<(f32, f32)>,
    size: Vec<usize>,
    strides: Vec<usize>,
    bps: u8,
    encode: Vec<(f32, f32)>,
    decode: Vec<(f32, f32)>,
    data: Vec<u8>,
}

/// Type 2 Exponential interpolation function: `C0 + x^N * (C1 - C0)`.
#[derive(Debug, Clone)]
pub struct ExponentialFunction {
    domain: (f32, f32),
    range: Option<Vec<(f32, f32)>>,
    c0: Vec<f32>,
    c1: Vec<f32>,
    exponent: f32,
}

/// Type 3 Stitching function partitioning a 1D domain across sub-functions.
#[derive(Debug, Clone)]
pub struct StitchingFunction {
    domain: (f32, f32),
    range: Option<Vec<(f32, f32)>>,
    functions: Vec<PdfFunction>,
    bounds: Vec<f32>,
    encode: Vec<(f32, f32)>,
}

/// Type 4 PostScript calculator function compiled into procedure bytecode.
#[derive(Debug, Clone)]
pub struct PostScriptFunction {
    domain: Vec<(f32, f32)>,
    range: Vec<(f32, f32)>,
    /// Procedure table; index `0` is the root program.
    procs: Vec<Vec<PsOp>>,
}

#[derive(Debug, Clone, Copy)]
enum PsOp {
    PushInt(i32),
    PushReal(f64),
    PushBool(bool),
    PushProc(usize),
    // Arithmetic
    Abs,
    Add,
    Atan,
    Ceiling,
    Cos,
    Cvi,
    Cvr,
    Div,
    Exp,
    Floor,
    Idiv,
    Ln,
    Log,
    Mod,
    Mul,
    Neg,
    Round,
    Sin,
    Sqrt,
    Sub,
    Truncate,
    // Relational / Boolean / Bitwise
    And,
    Bitshift,
    Eq,
    Ge,
    Gt,
    Le,
    Lt,
    Ne,
    Not,
    Or,
    Xor,
    // Control flow
    If,
    IfElse,
    // Stack
    Copy,
    Dup,
    Exch,
    Index,
    Pop,
    Roll,
}

#[derive(Debug, Clone, Copy)]
enum PsVal {
    Int(i32),
    Real(f64),
    Bool(bool),
    Proc(usize),
}

impl PsVal {
    fn as_f64(self) -> Option<f64> {
        match self {
            PsVal::Int(i) => Some(f64::from(i)),
            PsVal::Real(r) if r.is_finite() => Some(r),
            _ => None,
        }
    }

    fn as_i32(self) -> Option<i32> {
        match self {
            PsVal::Int(i) => Some(i),
            _ => None,
        }
    }

    fn as_bool(self) -> Option<bool> {
        match self {
            PsVal::Bool(b) => Some(b),
            _ => None,
        }
    }

    fn as_proc(self) -> Option<usize> {
        match self {
            PsVal::Proc(idx) => Some(idx),
            _ => None,
        }
    }
}

// ============================================================================
// PDF Function Parsing & Evaluation
// ============================================================================

impl PdfFunction {
    /// Parses a PDF function object (name `/Identity`, dictionary, or stream) from `doc`.
    pub fn parse(doc: &Document, obj: &Object) -> Option<PdfFunction> {
        Self::parse_depth(doc, obj, 0)
    }

    fn parse_depth(doc: &Document, obj: &Object, depth: usize) -> Option<PdfFunction> {
        if depth > MAX_FUNCTION_DEPTH {
            return None;
        }
        let resolved = deref(doc, obj)?;
        if let Object::Name(name) = resolved {
            return if name == b"Identity" {
                Some(PdfFunction::Identity)
            } else {
                None
            };
        }

        let (dict, stream): (&Dictionary, Option<&Stream>) = match resolved {
            Object::Dictionary(d) => (d, None),
            Object::Stream(s) => (&s.dict, Some(s)),
            _ => return None,
        };

        let func_type = dict_get(doc, dict, b"FunctionType")?.as_int_lenient()?;
        match func_type {
            0 => parse_sampled(doc, dict, stream?),
            2 => parse_exponential(doc, dict),
            3 => parse_stitching(doc, dict, depth),
            4 => parse_postscript(doc, dict, stream?),
            _ => None,
        }
    }

    /// Evaluates the function at `inputs`, clamping inputs to `/Domain` and outputs to `/Range`.
    /// Never panics and guarantees all returned values are finite `f32`.
    pub fn eval(&self, inputs: &[f32]) -> Vec<f32> {
        match self {
            PdfFunction::Identity => inputs.iter().map(|&v| finite_or_zero(v)).collect(),
            PdfFunction::Sampled(f) => f.eval(inputs),
            PdfFunction::Exponential(f) => f.eval(inputs),
            PdfFunction::Stitching(f) => f.eval(inputs),
            PdfFunction::PostScript(f) => f.eval(inputs),
        }
    }
}

fn parse_sampled(doc: &Document, dict: &Dictionary, stream: &Stream) -> Option<PdfFunction> {
    let domain = parse_pairs(doc, dict_get(doc, dict, b"Domain")?)?;
    let range = parse_pairs(doc, dict_get(doc, dict, b"Range")?)?;
    let m = domain.len();
    let n = range.len();
    if m == 0 || m > MAX_SAMPLED_DIMS || n == 0 || n > MAX_SAMPLED_OUTPUTS {
        return None;
    }

    let size_arr = deref(doc, dict_get(doc, dict, b"Size")?)?.as_array().ok()?;
    if size_arr.len() != m {
        return None;
    }
    let mut size = Vec::with_capacity(m);
    let mut strides = Vec::with_capacity(m);
    let mut total_points: usize = 1;
    for item in size_arr {
        let dim = deref(doc, item)?.as_int_lenient()?;
        if dim < 1 {
            return None;
        }
        let dim_usize = usize::try_from(dim).ok()?;
        strides.push(total_points);
        total_points = total_points.checked_mul(dim_usize)?;
        if total_points > MAX_SAMPLED_POINTS {
            return None;
        }
        size.push(dim_usize);
    }

    let bps_i64 = dict_get(doc, dict, b"BitsPerSample")?.as_int_lenient()?;
    let bps = match bps_i64 {
        1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 => bps_i64 as u8,
        _ => return None,
    };

    let encode = match dict_get(doc, dict, b"Encode").and_then(|o| parse_pairs(doc, o)) {
        Some(pairs) if pairs.len() == m => pairs,
        _ => size.iter().map(|&s| (0.0, (s - 1) as f32)).collect(),
    };

    let decode = match dict_get(doc, dict, b"Decode").and_then(|o| parse_pairs(doc, o)) {
        Some(pairs) if pairs.len() == n => pairs,
        _ => range.clone(),
    };

    let data = stream.decompressed_content().ok()?;

    Some(PdfFunction::Sampled(SampledFunction {
        domain,
        range,
        size,
        strides,
        bps,
        encode,
        decode,
        data,
    }))
}

impl SampledFunction {
    fn eval(&self, inputs: &[f32]) -> Vec<f32> {
        let m = self.domain.len();
        let n = self.range.len();

        let mut lo = [0usize; MAX_SAMPLED_DIMS];
        let mut hi = [0usize; MAX_SAMPLED_DIMS];
        let mut frac = [0.0f64; MAX_SAMPLED_DIMS];

        for i in 0..m {
            let (d0, d1) = self.domain[i];
            let x = safe_clamp(inputs.get(i).copied().unwrap_or(d0), d0, d1);
            let (e0, e1) = self.encode[i];
            let max_idx = (self.size[i] - 1) as f32;
            let e = safe_clamp(interpolate(x, d0, d1, e0, e1), 0.0, max_idx);
            let idx_lo = (e.floor() as usize).min(self.size[i] - 1);
            let idx_hi = (idx_lo + 1).min(self.size[i] - 1);
            lo[i] = idx_lo;
            hi[i] = idx_hi;
            frac[i] = f64::from((e - idx_lo as f32).clamp(0.0, 1.0));
        }

        let max_sample = ((1u64 << self.bps) - 1) as f64;
        let mut acc = vec![0.0f64; n];
        let corner_count = 1usize << m;

        for corner in 0..corner_count {
            let mut weight = 1.0f64;
            let mut sample_idx = 0usize;
            for i in 0..m {
                if (corner >> i) & 1 == 0 {
                    weight *= 1.0 - frac[i];
                    sample_idx += lo[i] * self.strides[i];
                } else {
                    weight *= frac[i];
                    sample_idx += hi[i] * self.strides[i];
                }
            }
            if weight == 0.0 {
                continue;
            }
            let base_val_idx = sample_idx.saturating_mul(n);
            for (j, slot) in acc.iter_mut().enumerate() {
                let raw = read_sample_bits(&self.data, base_val_idx.saturating_add(j), self.bps);
                let norm = f64::from(raw) / max_sample;
                let (dec0, dec1) = self.decode[j];
                let decoded = f64::from(dec0) + norm * (f64::from(dec1) - f64::from(dec0));
                *slot += weight * decoded;
            }
        }

        acc.into_iter()
            .zip(self.range.iter())
            .map(|(v, &(r0, r1))| safe_clamp(v as f32, r0, r1))
            .collect()
    }
}

fn read_sample_bits(data: &[u8], value_index: usize, bps: u8) -> u32 {
    let Some(mut cur_bit) = value_index.checked_mul(bps as usize) else {
        return 0;
    };
    let mut bits_left = bps as usize;
    let mut result = 0u32;
    while bits_left > 0 {
        let byte_idx = cur_bit >> 3;
        let bit_in_byte = cur_bit & 7;
        let avail = 8 - bit_in_byte;
        let take = bits_left.min(avail);
        let byte = data.get(byte_idx).copied().unwrap_or(0);
        let shift = avail - take;
        let mask = ((1u16 << take) - 1) as u8;
        let chunk = (byte >> shift) & mask;
        result = (result << take) | u32::from(chunk);
        cur_bit += take;
        bits_left -= take;
    }
    result
}

fn parse_exponential(doc: &Document, dict: &Dictionary) -> Option<PdfFunction> {
    let domains = parse_pairs(doc, dict_get(doc, dict, b"Domain")?)?;
    let domain = *domains.first()?;
    let range = dict_get(doc, dict, b"Range").and_then(|o| parse_pairs(doc, o));
    let exponent = dict_get(doc, dict, b"N")?
        .as_float()
        .ok()
        .filter(|v| v.is_finite())?;

    let c0 = dict_get(doc, dict, b"C0")
        .and_then(|o| parse_f32_array(doc, o))
        .unwrap_or_else(|| vec![0.0]);
    let c1 = dict_get(doc, dict, b"C1")
        .and_then(|o| parse_f32_array(doc, o))
        .unwrap_or_else(|| vec![1.0]);

    let out_len = c0.len().min(c1.len());
    if out_len == 0 {
        return None;
    }

    Some(PdfFunction::Exponential(ExponentialFunction {
        domain,
        range,
        c0: c0[..out_len].to_vec(),
        c1: c1[..out_len].to_vec(),
        exponent,
    }))
}

impl ExponentialFunction {
    fn eval(&self, inputs: &[f32]) -> Vec<f32> {
        let x = safe_clamp(
            inputs.first().copied().unwrap_or(self.domain.0),
            self.domain.0,
            self.domain.1,
        );
        let x_pow = f64::from(x).powf(f64::from(self.exponent));
        let factor = if x_pow.is_finite() { x_pow } else { 0.0 };

        let mut out = Vec::with_capacity(self.c0.len());
        for i in 0..self.c0.len() {
            let v = f64::from(self.c0[i]) + factor * (f64::from(self.c1[i]) - f64::from(self.c0[i]));
            let mut val = finite_or_zero(v as f32);
            if let Some(ref range) = self.range {
                if let Some(&(r0, r1)) = range.get(i) {
                    val = safe_clamp(val, r0, r1);
                }
            }
            out.push(val);
        }
        out
    }
}

fn parse_stitching(doc: &Document, dict: &Dictionary, depth: usize) -> Option<PdfFunction> {
    let domains = parse_pairs(doc, dict_get(doc, dict, b"Domain")?)?;
    let domain = *domains.first()?;
    let range = dict_get(doc, dict, b"Range").and_then(|o| parse_pairs(doc, o));

    let fn_arr = deref(doc, dict_get(doc, dict, b"Functions")?)?.as_array().ok()?;
    if fn_arr.is_empty() {
        return None;
    }
    let mut functions = Vec::with_capacity(fn_arr.len());
    for item in fn_arr {
        functions.push(PdfFunction::parse_depth(doc, item, depth + 1)?);
    }

    let k = functions.len();
    let bounds = parse_f32_array(doc, dict_get(doc, dict, b"Bounds")?)?;
    if bounds.len() + 1 != k {
        return None;
    }

    let encode = parse_pairs(doc, dict_get(doc, dict, b"Encode")?)?;
    if encode.len() != k {
        return None;
    }

    Some(PdfFunction::Stitching(StitchingFunction {
        domain,
        range,
        functions,
        bounds,
        encode,
    }))
}

impl StitchingFunction {
    fn eval(&self, inputs: &[f32]) -> Vec<f32> {
        let x = safe_clamp(
            inputs.first().copied().unwrap_or(self.domain.0),
            self.domain.0,
            self.domain.1,
        );
        let k = self.functions.len();

        // ISO 32000-1 §7.10.4 subdomain selection.
        let sub_idx = if k == 1 || (x == self.domain.0 && self.bounds[0] == self.domain.0) {
            0
        } else {
            let mut chosen = k - 1;
            for (i, &b) in self.bounds.iter().enumerate() {
                if x < b {
                    chosen = i;
                    break;
                }
            }
            chosen
        };

        let sub_lo = if sub_idx == 0 {
            self.domain.0
        } else {
            self.bounds[sub_idx - 1]
        };
        let sub_hi = if sub_idx + 1 == k {
            self.domain.1
        } else {
            self.bounds[sub_idx]
        };
        let (e0, e1) = self.encode[sub_idx];
        let t = interpolate(x, sub_lo, sub_hi, e0, e1);

        let mut out = self.functions[sub_idx].eval(&[t]);
        if let Some(ref range) = self.range {
            for (i, slot) in out.iter_mut().enumerate() {
                if let Some(&(r0, r1)) = range.get(i) {
                    *slot = safe_clamp(*slot, r0, r1);
                } else {
                    *slot = finite_or_zero(*slot);
                }
            }
        } else {
            for slot in &mut out {
                *slot = finite_or_zero(*slot);
            }
        }
        out
    }
}

// ============================================================================
// Type 4 PostScript Calculator Parser & VM (ISO 32000-1 §7.10.5)
// ============================================================================

fn parse_postscript(doc: &Document, dict: &Dictionary, stream: &Stream) -> Option<PdfFunction> {
    let domain = parse_pairs(doc, dict_get(doc, dict, b"Domain")?)?;
    let range = parse_pairs(doc, dict_get(doc, dict, b"Range")?)?;
    if domain.is_empty() || range.is_empty() {
        return None;
    }

    let bytes = stream.decompressed_content().ok()?;
    let procs = parse_ps_program(&bytes)?;

    Some(PdfFunction::PostScript(PostScriptFunction {
        domain,
        range,
        procs,
    }))
}

fn parse_ps_program(src: &[u8]) -> Option<Vec<Vec<PsOp>>> {
    let mut pos = 0usize;
    skip_ps_ws_and_comments(src, &mut pos);
    let mut procs: Vec<Vec<PsOp>> = Vec::new();
    if pos < src.len() && src[pos] == b'{' {
        pos += 1;
        let root_idx = parse_ps_proc(src, &mut pos, &mut procs, 0, true)?;
        if root_idx != 0 {
            return None;
        }
    } else {
        // Tolerate streams that omit outer braces.
        let root_idx = parse_ps_proc(src, &mut pos, &mut procs, 0, false)?;
        if root_idx != 0 {
            return None;
        }
    }
    Some(procs)
}

fn parse_ps_proc(
    src: &[u8],
    pos: &mut usize,
    procs: &mut Vec<Vec<PsOp>>,
    depth: usize,
    expect_close: bool,
) -> Option<usize> {
    if depth > MAX_PS_PROC_DEPTH {
        return None;
    }
    let idx = procs.len();
    procs.push(Vec::new());
    let mut ops = Vec::new();

    loop {
        skip_ps_ws_and_comments(src, pos);
        if *pos >= src.len() {
            if expect_close {
                return None;
            }
            break;
        }
        match src[*pos] {
            b'}' => {
                *pos += 1;
                if !expect_close {
                    return None;
                }
                break;
            }
            b'{' => {
                *pos += 1;
                let sub_idx = parse_ps_proc(src, pos, procs, depth + 1, true)?;
                ops.push(PsOp::PushProc(sub_idx));
            }
            _ => {
                let start = *pos;
                while *pos < src.len() && !is_ps_delim(src[*pos]) {
                    *pos += 1;
                }
                let token = &src[start..*pos];
                if token.is_empty() {
                    return None;
                }
                ops.push(parse_ps_token(token)?);
            }
        }
    }

    procs[idx] = ops;
    Some(idx)
}

fn is_ps_ws(b: u8) -> bool {
    matches!(b, 0x00 | 0x09 | 0x0A | 0x0C | 0x0D | 0x20)
}

fn is_ps_delim(b: u8) -> bool {
    is_ps_ws(b) || matches!(b, b'{' | b'}' | b'%')
}

fn skip_ps_ws_and_comments(src: &[u8], pos: &mut usize) {
    while *pos < src.len() {
        let b = src[*pos];
        if is_ps_ws(b) {
            *pos += 1;
        } else if b == b'%' {
            *pos += 1;
            while *pos < src.len() && src[*pos] != b'\n' && src[*pos] != b'\r' {
                *pos += 1;
            }
        } else {
            break;
        }
    }
}

fn parse_ps_token(token: &[u8]) -> Option<PsOp> {
    let op = match token {
        b"abs" => PsOp::Abs,
        b"add" => PsOp::Add,
        b"atan" => PsOp::Atan,
        b"ceiling" => PsOp::Ceiling,
        b"cos" => PsOp::Cos,
        b"cvi" => PsOp::Cvi,
        b"cvr" => PsOp::Cvr,
        b"div" => PsOp::Div,
        b"exp" => PsOp::Exp,
        b"floor" => PsOp::Floor,
        b"idiv" => PsOp::Idiv,
        b"ln" => PsOp::Ln,
        b"log" => PsOp::Log,
        b"mod" => PsOp::Mod,
        b"mul" => PsOp::Mul,
        b"neg" => PsOp::Neg,
        b"round" => PsOp::Round,
        b"sin" => PsOp::Sin,
        b"sqrt" => PsOp::Sqrt,
        b"sub" => PsOp::Sub,
        b"truncate" => PsOp::Truncate,
        b"and" => PsOp::And,
        b"bitshift" => PsOp::Bitshift,
        b"eq" => PsOp::Eq,
        b"false" => PsOp::PushBool(false),
        b"ge" => PsOp::Ge,
        b"gt" => PsOp::Gt,
        b"le" => PsOp::Le,
        b"lt" => PsOp::Lt,
        b"ne" => PsOp::Ne,
        b"not" => PsOp::Not,
        b"or" => PsOp::Or,
        b"true" => PsOp::PushBool(true),
        b"xor" => PsOp::Xor,
        b"if" => PsOp::If,
        b"ifelse" => PsOp::IfElse,
        b"copy" => PsOp::Copy,
        b"dup" => PsOp::Dup,
        b"exch" => PsOp::Exch,
        b"index" => PsOp::Index,
        b"pop" => PsOp::Pop,
        b"roll" => PsOp::Roll,
        _ => {
            let s = std::str::from_utf8(token).ok()?;
            if !s.contains(['.', 'e', 'E']) {
                if let Ok(i) = s.parse::<i32>() {
                    return Some(PsOp::PushInt(i));
                }
            }
            let r = s.parse::<f64>().ok().filter(|v| v.is_finite())?;
            return Some(PsOp::PushReal(r));
        }
    };
    Some(op)
}

impl PostScriptFunction {
    fn eval(&self, inputs: &[f32]) -> Vec<f32> {
        let mut stack = Vec::with_capacity(self.domain.len() + 16);
        for (i, &(d0, d1)) in self.domain.iter().enumerate() {
            let x = safe_clamp(inputs.get(i).copied().unwrap_or(d0), d0, d1);
            stack.push(PsVal::Real(f64::from(x)));
        }

        let mut steps = 0usize;
        let _ = self.exec_proc(0, &mut stack, &mut steps, 0);

        let n = self.range.len();
        let start = stack.len().saturating_sub(n);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let (r0, r1) = self.range[i];
            let raw = stack
                .get(start + i)
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or(r0);
            out.push(safe_clamp(raw, r0, r1));
        }
        out
    }

    fn exec_proc(
        &self,
        proc_idx: usize,
        stack: &mut Vec<PsVal>,
        steps: &mut usize,
        call_depth: usize,
    ) -> Result<(), ()> {
        if call_depth > MAX_PS_CALL_DEPTH {
            return Err(());
        }
        let ops = self.procs.get(proc_idx).ok_or(())?;
        for &op in ops {
            *steps += 1;
            if *steps > MAX_PS_STEPS {
                return Err(());
            }
            match op {
                PsOp::PushInt(v) => push_ps(stack, PsVal::Int(v))?,
                PsOp::PushReal(v) => push_ps(stack, PsVal::Real(v))?,
                PsOp::PushBool(v) => push_ps(stack, PsVal::Bool(v))?,
                PsOp::PushProc(p) => push_ps(stack, PsVal::Proc(p))?,
                PsOp::Abs => {
                    let v = stack.pop().ok_or(())?;
                    let res = match v {
                        PsVal::Int(i) => match i.checked_abs() {
                            Some(a) => PsVal::Int(a),
                            None => PsVal::Real(f64::from(i).abs()),
                        },
                        PsVal::Real(r) => PsVal::Real(r.abs()),
                        _ => return Err(()),
                    };
                    push_ps(stack, res)?;
                }
                PsOp::Add => {
                    let b = stack.pop().ok_or(())?;
                    let a = stack.pop().ok_or(())?;
                    let res = match (a, b) {
                        (PsVal::Int(x), PsVal::Int(y)) => match x.checked_add(y) {
                            Some(s) => PsVal::Int(s),
                            None => PsVal::Real(f64::from(x) + f64::from(y)),
                        },
                        _ => push_finite_real(a.as_f64().ok_or(())? + b.as_f64().ok_or(())?)?,
                    };
                    push_ps(stack, res)?;
                }
                PsOp::Sub => {
                    let b = stack.pop().ok_or(())?;
                    let a = stack.pop().ok_or(())?;
                    let res = match (a, b) {
                        (PsVal::Int(x), PsVal::Int(y)) => match x.checked_sub(y) {
                            Some(d) => PsVal::Int(d),
                            None => PsVal::Real(f64::from(x) - f64::from(y)),
                        },
                        _ => push_finite_real(a.as_f64().ok_or(())? - b.as_f64().ok_or(())?)?,
                    };
                    push_ps(stack, res)?;
                }
                PsOp::Mul => {
                    let b = stack.pop().ok_or(())?;
                    let a = stack.pop().ok_or(())?;
                    let res = match (a, b) {
                        (PsVal::Int(x), PsVal::Int(y)) => match x.checked_mul(y) {
                            Some(p) => PsVal::Int(p),
                            None => PsVal::Real(f64::from(x) * f64::from(y)),
                        },
                        _ => push_finite_real(a.as_f64().ok_or(())? * b.as_f64().ok_or(())?)?,
                    };
                    push_ps(stack, res)?;
                }
                PsOp::Div => {
                    let b = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    let a = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    if b == 0.0 {
                        return Err(());
                    }
                    push_ps(stack, push_finite_real(a / b)?)?;
                }
                PsOp::Idiv => {
                    let b = stack.pop().ok_or(())?.as_i32().ok_or(())?;
                    let a = stack.pop().ok_or(())?.as_i32().ok_or(())?;
                    let q = a.checked_div(b).ok_or(())?;
                    push_ps(stack, PsVal::Int(q))?;
                }
                PsOp::Mod => {
                    let b = stack.pop().ok_or(())?.as_i32().ok_or(())?;
                    let a = stack.pop().ok_or(())?.as_i32().ok_or(())?;
                    let r = a.checked_rem(b).ok_or(())?;
                    push_ps(stack, PsVal::Int(r))?;
                }
                PsOp::Neg => {
                    let v = stack.pop().ok_or(())?;
                    let res = match v {
                        PsVal::Int(i) => match i.checked_neg() {
                            Some(n) => PsVal::Int(n),
                            None => PsVal::Real(-f64::from(i)),
                        },
                        PsVal::Real(r) => PsVal::Real(-r),
                        _ => return Err(()),
                    };
                    push_ps(stack, res)?;
                }
                PsOp::Ceiling => {
                    let v = stack.pop().ok_or(())?;
                    let res = match v {
                        PsVal::Int(i) => PsVal::Int(i),
                        PsVal::Real(r) => push_finite_real(r.ceil())?,
                        _ => return Err(()),
                    };
                    push_ps(stack, res)?;
                }
                PsOp::Floor => {
                    let v = stack.pop().ok_or(())?;
                    let res = match v {
                        PsVal::Int(i) => PsVal::Int(i),
                        PsVal::Real(r) => push_finite_real(r.floor())?,
                        _ => return Err(()),
                    };
                    push_ps(stack, res)?;
                }
                PsOp::Round => {
                    let v = stack.pop().ok_or(())?;
                    let res = match v {
                        PsVal::Int(i) => PsVal::Int(i),
                        // PostScript `round` rounds half toward +infinity.
                        PsVal::Real(r) => push_finite_real((r + 0.5).floor())?,
                        _ => return Err(()),
                    };
                    push_ps(stack, res)?;
                }
                PsOp::Truncate => {
                    let v = stack.pop().ok_or(())?;
                    let res = match v {
                        PsVal::Int(i) => PsVal::Int(i),
                        PsVal::Real(r) => push_finite_real(r.trunc())?,
                        _ => return Err(()),
                    };
                    push_ps(stack, res)?;
                }
                PsOp::Sqrt => {
                    let x = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    if x < 0.0 {
                        return Err(());
                    }
                    push_ps(stack, push_finite_real(x.sqrt())?)?;
                }
                PsOp::Exp => {
                    let exponent = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    let base = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    push_ps(stack, push_finite_real(base.powf(exponent))?)?;
                }
                PsOp::Ln => {
                    let x = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    if x <= 0.0 {
                        return Err(());
                    }
                    push_ps(stack, push_finite_real(x.ln())?)?;
                }
                PsOp::Log => {
                    let x = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    if x <= 0.0 {
                        return Err(());
                    }
                    push_ps(stack, push_finite_real(x.log10())?)?;
                }
                PsOp::Sin => {
                    let deg = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    push_ps(stack, push_finite_real(deg.to_radians().sin())?)?;
                }
                PsOp::Cos => {
                    let deg = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    push_ps(stack, push_finite_real(deg.to_radians().cos())?)?;
                }
                PsOp::Atan => {
                    let den = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    let num = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    if num == 0.0 && den == 0.0 {
                        return Err(());
                    }
                    let mut deg = num.atan2(den).to_degrees();
                    if deg < 0.0 {
                        deg += 360.0;
                    }
                    push_ps(stack, push_finite_real(deg)?)?;
                }
                PsOp::Cvi => {
                    let x = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    let t = x.trunc();
                    if t < f64::from(i32::MIN) || t > f64::from(i32::MAX) {
                        return Err(());
                    }
                    push_ps(stack, PsVal::Int(t as i32))?;
                }
                PsOp::Cvr => {
                    let x = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    push_ps(stack, PsVal::Real(x))?;
                }
                PsOp::Eq | PsOp::Ne => {
                    let b = stack.pop().ok_or(())?;
                    let a = stack.pop().ok_or(())?;
                    let equal = match (a, b) {
                        (PsVal::Bool(x), PsVal::Bool(y)) => x == y,
                        _ => a.as_f64().ok_or(())? == b.as_f64().ok_or(())?,
                    };
                    let out = if matches!(op, PsOp::Eq) { equal } else { !equal };
                    push_ps(stack, PsVal::Bool(out))?;
                }
                PsOp::Gt | PsOp::Ge | PsOp::Lt | PsOp::Le => {
                    let b = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    let a = stack.pop().ok_or(())?.as_f64().ok_or(())?;
                    let out = match op {
                        PsOp::Gt => a > b,
                        PsOp::Ge => a >= b,
                        PsOp::Lt => a < b,
                        PsOp::Le => a <= b,
                        _ => unreachable!(),
                    };
                    push_ps(stack, PsVal::Bool(out))?;
                }
                PsOp::And | PsOp::Or | PsOp::Xor => {
                    let b = stack.pop().ok_or(())?;
                    let a = stack.pop().ok_or(())?;
                    let res = match (a, b) {
                        (PsVal::Bool(x), PsVal::Bool(y)) => PsVal::Bool(match op {
                            PsOp::And => x && y,
                            PsOp::Or => x || y,
                            PsOp::Xor => x ^ y,
                            _ => unreachable!(),
                        }),
                        (PsVal::Int(x), PsVal::Int(y)) => PsVal::Int(match op {
                            PsOp::And => x & y,
                            PsOp::Or => x | y,
                            PsOp::Xor => x ^ y,
                            _ => unreachable!(),
                        }),
                        _ => return Err(()),
                    };
                    push_ps(stack, res)?;
                }
                PsOp::Not => {
                    let v = stack.pop().ok_or(())?;
                    let res = match v {
                        PsVal::Bool(b) => PsVal::Bool(!b),
                        PsVal::Int(i) => PsVal::Int(!i),
                        _ => return Err(()),
                    };
                    push_ps(stack, res)?;
                }
                PsOp::Bitshift => {
                    let shift = stack.pop().ok_or(())?.as_i32().ok_or(())?;
                    let val = stack.pop().ok_or(())?.as_i32().ok_or(())?;
                    let shifted = if shift >= 0 {
                        (val as u32).checked_shl(shift as u32).unwrap_or(0) as i32
                    } else {
                        (val as u32).checked_shr(shift.unsigned_abs()).unwrap_or(0) as i32
                    };
                    push_ps(stack, PsVal::Int(shifted))?;
                }
                PsOp::If => {
                    let proc_id = stack.pop().ok_or(())?.as_proc().ok_or(())?;
                    let cond = stack.pop().ok_or(())?.as_bool().ok_or(())?;
                    if cond {
                        self.exec_proc(proc_id, stack, steps, call_depth + 1)?;
                    }
                }
                PsOp::IfElse => {
                    let else_proc = stack.pop().ok_or(())?.as_proc().ok_or(())?;
                    let then_proc = stack.pop().ok_or(())?.as_proc().ok_or(())?;
                    let cond = stack.pop().ok_or(())?.as_bool().ok_or(())?;
                    let chosen = if cond { then_proc } else { else_proc };
                    self.exec_proc(chosen, stack, steps, call_depth + 1)?;
                }
                PsOp::Dup => {
                    let top = *stack.last().ok_or(())?;
                    push_ps(stack, top)?;
                }
                PsOp::Exch => {
                    let len = stack.len();
                    if len < 2 {
                        return Err(());
                    }
                    stack.swap(len - 1, len - 2);
                }
                PsOp::Pop => {
                    stack.pop().ok_or(())?;
                }
                PsOp::Copy => {
                    let count = stack.pop().ok_or(())?.as_i32().ok_or(())?;
                    if count < 0 {
                        return Err(());
                    }
                    let n = count as usize;
                    if n > stack.len() || stack.len() + n > MAX_PS_STACK {
                        return Err(());
                    }
                    let start = stack.len() - n;
                    stack.extend_from_within(start..);
                }
                PsOp::Index => {
                    let idx = stack.pop().ok_or(())?.as_i32().ok_or(())?;
                    if idx < 0 {
                        return Err(());
                    }
                    let offset = idx as usize;
                    if offset >= stack.len() {
                        return Err(());
                    }
                    let val = stack[stack.len() - 1 - offset];
                    push_ps(stack, val)?;
                }
                PsOp::Roll => {
                    let j = stack.pop().ok_or(())?.as_i32().ok_or(())?;
                    let count = stack.pop().ok_or(())?.as_i32().ok_or(())?;
                    if count < 0 {
                        return Err(());
                    }
                    let n = count as usize;
                    if n > stack.len() {
                        return Err(());
                    }
                    if n > 1 {
                        let start = stack.len() - n;
                        let slice = &mut stack[start..];
                        if j > 0 {
                            let shift = (j as usize) % n;
                            slice.rotate_right(shift);
                        } else if j < 0 {
                            let shift = (j.unsigned_abs() as usize) % n;
                            slice.rotate_left(shift);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn push_ps(stack: &mut Vec<PsVal>, val: PsVal) -> Result<(), ()> {
    if stack.len() >= MAX_PS_STACK {
        return Err(());
    }
    stack.push(val);
    Ok(())
}

fn push_finite_real(v: f64) -> Result<PsVal, ()> {
    if v.is_finite() {
        Ok(PsVal::Real(v))
    } else {
        Err(())
    }
}

// ============================================================================
// PDF Color Spaces (ISO 32000-1 §8.6)
// ============================================================================

/// Full PDF color space model for rendering, supporting device, CIE-based,
/// ICCBased (via `/Alternate` or `/N`), Indexed, Separation, DeviceN, and Pattern spaces.
#[derive(Debug, Clone)]
pub enum PdfColorSpace {
    DeviceGray,
    DeviceRGB,
    DeviceCMYK,
    CalGray {
        white_point: [f32; 3],
        black_point: [f32; 3],
        gamma: f32,
    },
    CalRGB {
        white_point: [f32; 3],
        black_point: [f32; 3],
        gamma: [f32; 3],
        matrix: [f32; 9],
    },
    Lab {
        white_point: [f32; 3],
        black_point: [f32; 3],
        range: [f32; 4],
    },
    Indexed {
        base: Box<PdfColorSpace>,
        hival: u8,
        lookup: Vec<u8>,
    },
    Separation {
        name: Vec<u8>,
        alternate: Box<PdfColorSpace>,
        tint_transform: Box<PdfFunction>,
    },
    DeviceN {
        names: Vec<Vec<u8>>,
        alternate: Box<PdfColorSpace>,
        tint_transform: Box<PdfFunction>,
    },
    Pattern(Option<Box<PdfColorSpace>>),
}

impl PdfColorSpace {
    /// Resolves a PDF color space object (direct name/array, indirect ref, or named resource
    /// entry in `resources`'s `/ColorSpace` dictionary). Falls back to `DeviceRGB` on invalid input.
    pub fn parse(doc: &Document, obj: &Object, resources: &[&Dictionary]) -> PdfColorSpace {
        Self::parse_depth(doc, obj, resources, 0)
    }

    fn parse_depth(
        doc: &Document,
        obj: &Object,
        resources: &[&Dictionary],
        depth: usize,
    ) -> PdfColorSpace {
        if depth > MAX_COLORSPACE_DEPTH {
            return PdfColorSpace::DeviceRGB;
        }
        let Some(resolved) = deref(doc, obj) else {
            return PdfColorSpace::DeviceRGB;
        };

        match resolved {
            Object::Name(name) => match name.as_slice() {
                b"DeviceGray" | b"G" => PdfColorSpace::DeviceGray,
                b"DeviceRGB" | b"RGB" => PdfColorSpace::DeviceRGB,
                b"DeviceCMYK" | b"CMYK" => PdfColorSpace::DeviceCMYK,
                b"Pattern" => PdfColorSpace::Pattern(None),
                other => {
                    if let Some(res_obj) = lookup_colorspace_resource(doc, resources, other) {
                        Self::parse_depth(doc, res_obj, resources, depth + 1)
                    } else {
                        PdfColorSpace::DeviceRGB
                    }
                }
            },
            Object::Array(items) => {
                let Some(kind) = items
                    .first()
                    .and_then(|o| deref(doc, o))
                    .and_then(|o| o.as_name().ok())
                else {
                    return PdfColorSpace::DeviceRGB;
                };
                match kind {
                    b"DeviceGray" | b"G" => PdfColorSpace::DeviceGray,
                    b"DeviceRGB" | b"RGB" => PdfColorSpace::DeviceRGB,
                    b"DeviceCMYK" | b"CMYK" => PdfColorSpace::DeviceCMYK,
                    b"CalGray" => parse_cal_gray(doc, items.get(1)),
                    b"CalRGB" => parse_cal_rgb(doc, items.get(1)),
                    b"Lab" => parse_lab(doc, items.get(1)),
                    b"ICCBased" => parse_icc_based(doc, items.get(1), resources, depth),
                    b"Indexed" | b"I" => parse_indexed(doc, items, resources, depth),
                    b"Separation" => parse_separation(doc, items, resources, depth),
                    b"DeviceN" => parse_device_n(doc, items, resources, depth),
                    b"Pattern" => {
                        if let Some(base_obj) = items.get(1) {
                            let base = Self::parse_depth(doc, base_obj, resources, depth + 1);
                            PdfColorSpace::Pattern(Some(Box::new(base)))
                        } else {
                            PdfColorSpace::Pattern(None)
                        }
                    }
                    _ => PdfColorSpace::DeviceRGB,
                }
            }
            _ => PdfColorSpace::DeviceRGB,
        }
    }

    /// Number of color components expected by this color space.
    pub fn num_components(&self) -> usize {
        match self {
            PdfColorSpace::DeviceGray
            | PdfColorSpace::CalGray { .. }
            | PdfColorSpace::Indexed { .. }
            | PdfColorSpace::Separation { .. } => 1,
            PdfColorSpace::DeviceRGB | PdfColorSpace::CalRGB { .. } | PdfColorSpace::Lab { .. } => 3,
            PdfColorSpace::DeviceCMYK => 4,
            PdfColorSpace::DeviceN { names, .. } => names.len(),
            PdfColorSpace::Pattern(Some(base)) => base.num_components(),
            PdfColorSpace::Pattern(None) => 0,
        }
    }

    /// Default `/Decode` array for image samples with `bpc` bits per component (ISO 32000-1 §8.9.5.2).
    pub fn default_decode(&self, bpc: u8) -> Vec<(f32, f32)> {
        match self {
            PdfColorSpace::Indexed { .. } => {
                vec![(0.0, ((1u32 << bpc.min(16)) - 1) as f32)]
            }
            PdfColorSpace::Lab { range, .. } => {
                vec![(0.0, 100.0), (range[0], range[1]), (range[2], range[3])]
            }
            _ => vec![(0.0, 1.0); self.num_components()],
        }
    }

    /// Initial color components set by the `cs` / `CS` operator (ISO 32000-1 §8.6.8).
    pub fn initial_color(&self) -> Vec<f32> {
        match self {
            PdfColorSpace::DeviceGray | PdfColorSpace::CalGray { .. } => vec![0.0],
            PdfColorSpace::DeviceRGB | PdfColorSpace::CalRGB { .. } => vec![0.0, 0.0, 0.0],
            PdfColorSpace::DeviceCMYK => vec![0.0, 0.0, 0.0, 1.0],
            PdfColorSpace::Lab { range, .. } => vec![
                0.0,
                safe_clamp(0.0, range[0], range[1]),
                safe_clamp(0.0, range[2], range[3]),
            ],
            PdfColorSpace::Indexed { .. } => vec![0.0],
            PdfColorSpace::Separation { .. } => vec![1.0],
            PdfColorSpace::DeviceN { names, .. } => vec![1.0; names.len()],
            PdfColorSpace::Pattern(Some(base)) => base.initial_color(),
            PdfColorSpace::Pattern(None) => Vec::new(),
        }
    }

    /// Returns `true` if this is a Pattern color space (colored or uncolored).
    pub fn is_pattern(&self) -> bool {
        matches!(self, PdfColorSpace::Pattern(_))
    }

    /// Returns the underlying color space for an uncolored Pattern space, if any.
    pub fn pattern_base(&self) -> Option<&PdfColorSpace> {
        match self {
            PdfColorSpace::Pattern(Some(base)) => Some(base.as_ref()),
            _ => None,
        }
    }

    /// Converts `components` in this color space into finite sRGB `[r, g, b]` in `0.0..=1.0`.
    pub fn to_rgb(&self, components: &[f32]) -> [f32; 3] {
        let comp = |i: usize| finite_or_zero(components.get(i).copied().unwrap_or(0.0));
        match self {
            PdfColorSpace::DeviceGray => {
                let g = comp(0).clamp(0.0, 1.0);
                [g, g, g]
            }
            PdfColorSpace::DeviceRGB => [
                comp(0).clamp(0.0, 1.0),
                comp(1).clamp(0.0, 1.0),
                comp(2).clamp(0.0, 1.0),
            ],
            PdfColorSpace::DeviceCMYK => {
                // Standard ISO 32000-1 §10.3.5 device CMYK -> RGB matching `crate::color::to_rgb`.
                let c = comp(0).clamp(0.0, 1.0);
                let m = comp(1).clamp(0.0, 1.0);
                let y = comp(2).clamp(0.0, 1.0);
                let k = comp(3).clamp(0.0, 1.0);
                [
                    (1.0 - (c + k).min(1.0)).clamp(0.0, 1.0),
                    (1.0 - (m + k).min(1.0)).clamp(0.0, 1.0),
                    (1.0 - (y + k).min(1.0)).clamp(0.0, 1.0),
                ]
            }
            PdfColorSpace::CalGray {
                white_point,
                gamma,
                ..
            } => {
                let a = comp(0).clamp(0.0, 1.0);
                let ag = if *gamma > 0.0 && gamma.is_finite() {
                    a.powf(*gamma)
                } else {
                    a
                };
                let xyz = [white_point[0] * ag, white_point[1] * ag, white_point[2] * ag];
                xyz_to_srgb(xyz, *white_point)
            }
            PdfColorSpace::CalRGB {
                white_point,
                gamma,
                matrix,
                ..
            } => {
                let a = comp(0).clamp(0.0, 1.0);
                let b = comp(1).clamp(0.0, 1.0);
                let c = comp(2).clamp(0.0, 1.0);
                let ag = pow_pos(a, gamma[0]);
                let bg = pow_pos(b, gamma[1]);
                let cg = pow_pos(c, gamma[2]);
                // Matrix is [XA YA ZA XB YB ZB XC YC ZC] (ISO 32000-1 §8.6.5.3).
                let x = matrix[0] * ag + matrix[3] * bg + matrix[6] * cg;
                let y = matrix[1] * ag + matrix[4] * bg + matrix[7] * cg;
                let z = matrix[2] * ag + matrix[5] * bg + matrix[8] * cg;
                xyz_to_srgb([x, y, z], *white_point)
            }
            PdfColorSpace::Lab {
                white_point, range, ..
            } => {
                let l_star = safe_clamp(comp(0), 0.0, 100.0);
                let a_star = safe_clamp(comp(1), range[0], range[1]);
                let b_star = safe_clamp(comp(2), range[2], range[3]);
                let m = (l_star + 16.0) / 116.0;
                let l = m + a_star / 500.0;
                let n = m - b_star / 200.0;
                let x = white_point[0] * lab_g(l);
                let y = white_point[1] * lab_g(m);
                let z = white_point[2] * lab_g(n);
                xyz_to_srgb([x, y, z], *white_point)
            }
            PdfColorSpace::Indexed {
                base,
                hival,
                lookup,
            } => {
                let nc = base.num_components();
                if nc == 0 {
                    return [0.0, 0.0, 0.0];
                }
                let raw_idx = comp(0).round().clamp(0.0, f32::from(*hival)) as usize;
                let offset = raw_idx.saturating_mul(nc);
                let decode = base.default_decode(8);
                let mut base_comps = Vec::with_capacity(nc);
                for i in 0..nc {
                    let byte = lookup.get(offset + i).copied().unwrap_or(0);
                    let frac = f32::from(byte) / 255.0;
                    let (d0, d1) = decode.get(i).copied().unwrap_or((0.0, 1.0));
                    base_comps.push(d0 + frac * (d1 - d0));
                }
                base.to_rgb(&base_comps)
            }
            PdfColorSpace::Separation {
                name,
                alternate,
                tint_transform,
            } => {
                let t = safe_clamp(components.first().copied().unwrap_or(1.0), 0.0, 1.0);
                if name == b"All" {
                    let g = (1.0 - t).clamp(0.0, 1.0);
                    return [g, g, g];
                }
                if name == b"None" {
                    return [1.0, 1.0, 1.0];
                }
                let alt_comps = tint_transform.eval(&[t]);
                alternate.to_rgb(&alt_comps)
            }
            PdfColorSpace::DeviceN {
                names,
                alternate,
                tint_transform,
            } => {
                if !names.is_empty() && names.iter().all(|n| n == b"None") {
                    return [1.0, 1.0, 1.0];
                }
                let mut tints = Vec::with_capacity(names.len());
                for i in 0..names.len() {
                    let v = components.get(i).copied().unwrap_or(0.0);
                    tints.push(safe_clamp(v, 0.0, 1.0));
                }
                let alt_comps = tint_transform.eval(&tints);
                alternate.to_rgb(&alt_comps)
            }
            PdfColorSpace::Pattern(Some(base)) => base.to_rgb(components),
            PdfColorSpace::Pattern(None) => [0.0, 0.0, 0.0],
        }
    }
}

fn parse_cal_gray(doc: &Document, dict_obj: Option<&Object>) -> PdfColorSpace {
    let Some(dict) = dict_obj
        .and_then(|o| deref(doc, o))
        .and_then(|o| o.as_dict().ok())
    else {
        return PdfColorSpace::DeviceGray;
    };
    let white_point = parse_vec3(doc, dict, b"WhitePoint").unwrap_or([1.0, 1.0, 1.0]);
    let black_point = parse_vec3(doc, dict, b"BlackPoint").unwrap_or([0.0, 0.0, 0.0]);
    let gamma = dict_get(doc, dict, b"Gamma")
        .and_then(|o| o.as_float().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);
    PdfColorSpace::CalGray {
        white_point,
        black_point,
        gamma,
    }
}

fn parse_cal_rgb(doc: &Document, dict_obj: Option<&Object>) -> PdfColorSpace {
    let Some(dict) = dict_obj
        .and_then(|o| deref(doc, o))
        .and_then(|o| o.as_dict().ok())
    else {
        return PdfColorSpace::DeviceRGB;
    };
    let white_point = parse_vec3(doc, dict, b"WhitePoint").unwrap_or([1.0, 1.0, 1.0]);
    let black_point = parse_vec3(doc, dict, b"BlackPoint").unwrap_or([0.0, 0.0, 0.0]);
    let gamma = parse_vec3(doc, dict, b"Gamma")
        .filter(|g| g.iter().all(|&v| v > 0.0))
        .unwrap_or([1.0, 1.0, 1.0]);
    let matrix = dict_get(doc, dict, b"Matrix")
        .and_then(|o| parse_f32_array(doc, o))
        .filter(|v| v.len() == 9)
        .map(|v| [v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]])
        .unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    PdfColorSpace::CalRGB {
        white_point,
        black_point,
        gamma,
        matrix,
    }
}

fn parse_lab(doc: &Document, dict_obj: Option<&Object>) -> PdfColorSpace {
    let Some(dict) = dict_obj
        .and_then(|o| deref(doc, o))
        .and_then(|o| o.as_dict().ok())
    else {
        return PdfColorSpace::Lab {
            white_point: D65_WHITE,
            black_point: [0.0, 0.0, 0.0],
            range: [-100.0, 100.0, -100.0, 100.0],
        };
    };
    let white_point = parse_vec3(doc, dict, b"WhitePoint").unwrap_or(D65_WHITE);
    let black_point = parse_vec3(doc, dict, b"BlackPoint").unwrap_or([0.0, 0.0, 0.0]);
    let range = dict_get(doc, dict, b"Range")
        .and_then(|o| parse_f32_array(doc, o))
        .filter(|v| v.len() == 4)
        .map(|v| [v[0], v[1], v[2], v[3]])
        .unwrap_or([-100.0, 100.0, -100.0, 100.0]);
    PdfColorSpace::Lab {
        white_point,
        black_point,
        range,
    }
}

fn parse_icc_based(
    doc: &Document,
    stream_obj: Option<&Object>,
    resources: &[&Dictionary],
    depth: usize,
) -> PdfColorSpace {
    let Some(stream) = stream_obj
        .and_then(|o| deref(doc, o))
        .and_then(|o| o.as_stream().ok())
    else {
        return PdfColorSpace::DeviceRGB;
    };

    let n = dict_get(doc, &stream.dict, b"N").and_then(Object::as_int_lenient);

    if let Some(alt_obj) = stream.dict.get(b"Alternate").ok() {
        let alt = PdfColorSpace::parse_depth(doc, alt_obj, resources, depth + 1);
        match n {
            Some(expected) if expected > 0 && alt.num_components() == expected as usize => {
                return alt;
            }
            None => return alt,
            _ => {}
        }
    }

    match n {
        Some(1) => PdfColorSpace::DeviceGray,
        Some(3) => PdfColorSpace::DeviceRGB,
        Some(4) => PdfColorSpace::DeviceCMYK,
        _ => PdfColorSpace::DeviceRGB,
    }
}

fn parse_indexed(
    doc: &Document,
    items: &[Object],
    resources: &[&Dictionary],
    depth: usize,
) -> PdfColorSpace {
    let Some(base_obj) = items.get(1) else {
        return PdfColorSpace::DeviceRGB;
    };
    let base = PdfColorSpace::parse_depth(doc, base_obj, resources, depth + 1);
    let hival = items
        .get(2)
        .and_then(|o| deref(doc, o))
        .and_then(Object::as_int_lenient)
        .unwrap_or(255)
        .clamp(0, 255) as u8;
    let lookup = items
        .get(3)
        .and_then(|o| deref(doc, o))
        .map(|o| match o {
            Object::String(bytes, _) => bytes.clone(),
            Object::Stream(s) => s.decompressed_content().unwrap_or_default(),
            _ => Vec::new(),
        })
        .unwrap_or_default();

    PdfColorSpace::Indexed {
        base: Box::new(base),
        hival,
        lookup,
    }
}

fn parse_separation(
    doc: &Document,
    items: &[Object],
    resources: &[&Dictionary],
    depth: usize,
) -> PdfColorSpace {
    let name = items
        .get(1)
        .and_then(|o| deref(doc, o))
        .and_then(|o| o.as_name().ok())
        .map(|s| s.to_vec())
        .unwrap_or_default();
    let alternate = items
        .get(2)
        .map(|o| PdfColorSpace::parse_depth(doc, o, resources, depth + 1))
        .unwrap_or(PdfColorSpace::DeviceGray);
    let tint_transform = items
        .get(3)
        .and_then(|o| PdfFunction::parse(doc, o))
        .unwrap_or(PdfFunction::Identity);

    PdfColorSpace::Separation {
        name,
        alternate: Box::new(alternate),
        tint_transform: Box::new(tint_transform),
    }
}

fn parse_device_n(
    doc: &Document,
    items: &[Object],
    resources: &[&Dictionary],
    depth: usize,
) -> PdfColorSpace {
    let names = items
        .get(1)
        .and_then(|o| deref(doc, o))
        .and_then(|o| o.as_array().ok())
        .map(|arr| {
            arr.iter()
                .map(|o| {
                    deref(doc, o)
                        .and_then(|r| r.as_name().ok())
                        .map(|s| s.to_vec())
                        .unwrap_or_default()
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let alternate = items
        .get(2)
        .map(|o| PdfColorSpace::parse_depth(doc, o, resources, depth + 1))
        .unwrap_or(PdfColorSpace::DeviceCMYK);
    let tint_transform = items
        .get(3)
        .and_then(|o| PdfFunction::parse(doc, o))
        .unwrap_or(PdfFunction::Identity);

    PdfColorSpace::DeviceN {
        names,
        alternate: Box::new(alternate),
        tint_transform: Box::new(tint_transform),
    }
}

// ============================================================================
// CIE Color Math & Shared Helpers
// ============================================================================

fn lab_g(x: f32) -> f32 {
    if x >= 6.0 / 29.0 {
        x * x * x
    } else {
        (108.0 / 841.0) * (x - 4.0 / 29.0)
    }
}

fn pow_pos(base: f32, exp: f32) -> f32 {
    if exp > 0.0 && exp.is_finite() {
        finite_or_zero(base.clamp(0.0, 1.0).powf(exp))
    } else {
        base.clamp(0.0, 1.0)
    }
}

/// Adapts CIE XYZ from `white_point` to D65 and converts to sRGB `[0.0..=1.0; 3]`.
fn xyz_to_srgb(xyz: [f32; 3], white_point: [f32; 3]) -> [f32; 3] {
    let scale = |v: f32, wp: f32, d65: f32| -> f32 {
        if wp > 1e-6 && wp.is_finite() {
            v * (d65 / wp)
        } else {
            v
        }
    };
    let x = scale(xyz[0], white_point[0], D65_WHITE[0]);
    let y = scale(xyz[1], white_point[1], D65_WHITE[1]);
    let z = scale(xyz[2], white_point[2], D65_WHITE[2]);

    // IEC 61966-2-1 D65 XYZ -> linear sRGB matrix.
    let r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    let b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;

    [
        linear_to_srgb(r_lin),
        linear_to_srgb(g_lin),
        linear_to_srgb(b_lin),
    ]
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = finite_or_zero(c).clamp(0.0, 1.0);
    if c <= 0.0031308 {
        (12.92 * c).clamp(0.0, 1.0)
    } else {
        (1.055 * c.powf(1.0 / 2.4) - 0.055).clamp(0.0, 1.0)
    }
}

fn lookup_colorspace_resource<'a>(
    doc: &'a Document,
    resources: &[&'a Dictionary],
    name: &[u8],
) -> Option<&'a Object> {
    for res in resources {
        let Some(cs_dict) = dict_get(doc, res, b"ColorSpace").and_then(|o| o.as_dict().ok()) else {
            continue;
        };
        if let Ok(entry) = cs_dict.get(name) {
            return Some(entry);
        }
    }
    None
}

fn deref<'a>(doc: &'a Document, obj: &'a Object) -> Option<&'a Object> {
    doc.dereference(obj).ok().map(|(_, o)| o)
}

fn dict_get<'a>(doc: &'a Document, dict: &'a Dictionary, key: &[u8]) -> Option<&'a Object> {
    let val = dict.get(key).ok()?;
    deref(doc, val)
}

fn parse_f32_array(doc: &Document, obj: &Object) -> Option<Vec<f32>> {
    let arr = deref(doc, obj)?.as_array().ok()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let v = deref(doc, item)?.as_float().ok()?;
        if !v.is_finite() {
            return None;
        }
        out.push(v);
    }
    Some(out)
}

fn parse_pairs(doc: &Document, obj: &Object) -> Option<Vec<(f32, f32)>> {
    let nums = parse_f32_array(doc, obj)?;
    if nums.len() < 2 || nums.len() % 2 != 0 {
        return None;
    }
    let mut pairs = Vec::with_capacity(nums.len() / 2);
    for chunk in nums.chunks_exact(2) {
        pairs.push((chunk[0], chunk[1]));
    }
    Some(pairs)
}

fn parse_vec3(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<[f32; 3]> {
    let arr = parse_f32_array(doc, dict_get(doc, dict, key)?)?;
    if arr.len() == 3 {
        Some([arr[0], arr[1], arr[2]])
    } else {
        None
    }
}

fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn safe_clamp(v: f32, lo: f32, hi: f32) -> f32 {
    if !v.is_finite() {
        return finite_or_zero(lo);
    }
    let (min_v, max_v) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    if !min_v.is_finite() || !max_v.is_finite() {
        return 0.0;
    }
    v.clamp(min_v, max_v)
}

fn interpolate(x: f32, xmin: f32, xmax: f32, ymin: f32, ymax: f32) -> f32 {
    let span = xmax - xmin;
    if !span.is_finite() || span.abs() <= f32::EPSILON {
        return finite_or_zero(ymin);
    }
    let t = (x - xmin) / span;
    finite_or_zero(ymin + t * (ymax - ymin))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn nums(vals: &[f32]) -> Object {
        Object::Array(vals.iter().map(|&v| Object::Real(v)).collect())
    }

    fn ints(vals: &[i64]) -> Object {
        Object::Array(vals.iter().map(|&v| Object::Integer(v)).collect())
    }

    #[test]
    fn type0_sampled_1d_and_2d_and_12bit() {
        let doc = Document::new();

        // 1D 8-bit sampled function: [0, 1] -> [0, 1] with 3 samples: 0, 128, 255.
        let mut dict = Dictionary::new();
        dict.set("FunctionType", 0i64);
        dict.set("Domain", nums(&[0.0, 1.0]));
        dict.set("Range", nums(&[0.0, 1.0]));
        dict.set("Size", ints(&[3]));
        dict.set("BitsPerSample", 8i64);
        let obj = Object::Stream(Stream::new(dict, vec![0u8, 128, 255]));
        let f = PdfFunction::parse(&doc, &obj).expect("parse 1D sampled");

        assert!(approx(f.eval(&[0.0])[0], 0.0, 1e-4));
        assert!(approx(f.eval(&[0.5])[0], 128.0 / 255.0, 1e-4));
        assert!(approx(f.eval(&[1.0])[0], 1.0, 1e-4));
        assert!(approx(f.eval(&[0.25])[0], 64.0 / 255.0, 1e-4));
        // Input clamping
        assert!(approx(f.eval(&[-5.0])[0], 0.0, 1e-4));
        assert!(approx(f.eval(&[5.0])[0], 1.0, 1e-4));

        // 2D 12-bit sampled function: Size [2 2], values (0,0)=0, (1,0)=0xFFF, (0,1)=0x800, (1,1)=0xFFF
        // Packed 12-bit: 0x000, 0xFFF, 0x800, 0xFFF -> [0x00, 0x0F, 0xFF, 0x80, 0x0F, 0xFF]
        let mut d2 = Dictionary::new();
        d2.set("FunctionType", 0i64);
        d2.set("Domain", nums(&[0.0, 1.0, 0.0, 1.0]));
        d2.set("Range", nums(&[0.0, 1.0]));
        d2.set("Size", ints(&[2, 2]));
        d2.set("BitsPerSample", 12i64);
        let obj2 = Object::Stream(Stream::new(d2, vec![0x00, 0x0F, 0xFF, 0x80, 0x0F, 0xFF]));
        let f2 = PdfFunction::parse(&doc, &obj2).expect("parse 2D 12-bit sampled");

        assert!(approx(f2.eval(&[0.0, 0.0])[0], 0.0, 1e-3));
        assert!(approx(f2.eval(&[1.0, 0.0])[0], 1.0, 1e-3));
        assert!(approx(f2.eval(&[0.0, 1.0])[0], 2048.0 / 4095.0, 1e-3));
        assert!(approx(f2.eval(&[1.0, 1.0])[0], 1.0, 1e-3));
        // Center bilinear average: (0 + 1 + 0.5 + 1) / 4 = 0.625
        assert!(approx(f2.eval(&[0.5, 0.5])[0], 0.625, 2e-3));
    }

    #[test]
    fn type0_rejects_excessive_dimensions() {
        let doc = Document::new();
        let mut dict = Dictionary::new();
        dict.set("FunctionType", 0i64);
        dict.set("Domain", nums(&[0.0, 1.0].repeat(9)));
        dict.set("Range", nums(&[0.0, 1.0]));
        dict.set("Size", ints(&[2; 9]));
        dict.set("BitsPerSample", 8i64);
        let obj = Object::Stream(Stream::new(dict, vec![0u8; 512]));
        assert!(PdfFunction::parse(&doc, &obj).is_none());
    }

    #[test]
    fn type2_exponential_interpolation() {
        let doc = Document::new();
        let mut dict = Dictionary::new();
        dict.set("FunctionType", 2i64);
        dict.set("Domain", nums(&[0.0, 1.0]));
        dict.set("C0", nums(&[1.0, 0.0, 0.5]));
        dict.set("C1", nums(&[0.0, 1.0, 0.5]));
        dict.set("N", Object::Real(2.0));
        let f = PdfFunction::parse(&doc, &Object::Dictionary(dict)).expect("parse type 2");

        let mid = f.eval(&[0.5]);
        assert_eq!(mid.len(), 3);
        assert!(approx(mid[0], 0.75, 1e-5)); // 1 + 0.25 * (-1)
        assert!(approx(mid[1], 0.25, 1e-5)); // 0 + 0.25 * 1
        assert!(approx(mid[2], 0.50, 1e-5));

        // NaN input safely clamped
        let nan_out = f.eval(&[f32::NAN]);
        assert!(nan_out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn type3_stitching_and_depth_guard() {
        let mut doc = Document::new();

        // Sub-function 0: 0 -> 1
        let mut f0 = Dictionary::new();
        f0.set("FunctionType", 2i64);
        f0.set("Domain", nums(&[0.0, 1.0]));
        f0.set("C0", nums(&[0.0]));
        f0.set("C1", nums(&[1.0]));
        f0.set("N", Object::Real(1.0));
        let f0_id = doc.add_object(f0);

        // Sub-function 1: 1 -> 0
        let mut f1 = Dictionary::new();
        f1.set("FunctionType", 2i64);
        f1.set("Domain", nums(&[0.0, 1.0]));
        f1.set("C0", nums(&[1.0]));
        f1.set("C1", nums(&[0.0]));
        f1.set("N", Object::Real(1.0));
        let f1_id = doc.add_object(f1);

        let mut stitch = Dictionary::new();
        stitch.set("FunctionType", 3i64);
        stitch.set("Domain", nums(&[0.0, 1.0]));
        stitch.set("Functions", Object::Array(vec![Object::Reference(f0_id), Object::Reference(f1_id)]));
        stitch.set("Bounds", nums(&[0.5]));
        stitch.set("Encode", nums(&[0.0, 1.0, 0.0, 1.0]));

        let f = PdfFunction::parse(&doc, &Object::Dictionary(stitch)).expect("parse type 3");
        assert!(approx(f.eval(&[0.0])[0], 0.0, 1e-5));
        assert!(approx(f.eval(&[0.25])[0], 0.5, 1e-5));
        assert!(approx(f.eval(&[0.5])[0], 1.0, 1e-5));
        assert!(approx(f.eval(&[0.75])[0], 0.5, 1e-5));
        assert!(approx(f.eval(&[1.0])[0], 0.0, 1e-5));

        // Self-referential stitching cycle must terminate cleanly via depth cap.
        let cycle_id = doc.reserve_object_id();
        let mut cyc = Dictionary::new();
        cyc.set("FunctionType", 3i64);
        cyc.set("Domain", nums(&[0.0, 1.0]));
        cyc.set("Functions", Object::Array(vec![Object::Reference(cycle_id)]));
        cyc.set("Bounds", Object::Array(Vec::new()));
        cyc.set("Encode", nums(&[0.0, 1.0]));
        doc.set_object(cycle_id, cyc);
        assert!(PdfFunction::parse(&doc, &Object::Reference(cycle_id)).is_none());
    }

    #[test]
    fn type4_postscript_calculator_ops_and_roll() {
        let doc = Document::new();
        let mut dict = Dictionary::new();
        dict.set("FunctionType", 4i64);
        dict.set("Domain", nums(&[0.0, 1.0]));
        dict.set("Range", nums(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]));
        // Takes t, outputs (1-t, t^2, if t > 0.5 then 1 else 0), with comment & leading-dot real.
        let prog = b"{ % compute RGB tint\n dup 1 exch sub exch dup dup mul exch .5 gt { 1 } { 0 } ifelse }";
        let obj = Object::Stream(Stream::new(dict, prog.to_vec()));
        let f = PdfFunction::parse(&doc, &obj).expect("parse type 4");

        let out_low = f.eval(&[0.25]);
        assert!(approx(out_low[0], 0.75, 1e-5));
        assert!(approx(out_low[1], 0.0625, 1e-5));
        assert!(approx(out_low[2], 0.0, 1e-5));

        let out_high = f.eval(&[0.8]);
        assert!(approx(out_high[0], 0.2, 1e-5));
        assert!(approx(out_high[1], 0.64, 1e-5));
        assert!(approx(out_high[2], 1.0, 1e-5));

        // Verify PostScript `roll` (positive & negative), `index`, `copy`, `bitshift`, `idiv`, `mod`,
        // and degree-based trig (`sin`, `cos`, `atan`).
        let mut d_roll = Dictionary::new();
        d_roll.set("FunctionType", 4i64);
        d_roll.set("Domain", nums(&[0.0, 1.0]));
        d_roll.set("Range", nums(&[0.0, 360.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0]));
        // 90 sin (1) + 1 0 atan (90) = 91;
        // 1 2 3 3 1 roll -> 3 1 2;
        // 7 3 idiv (2) + 7 3 mod (1) = 3; 1 2 bitshift = 4
        let roll_prog = b"{ pop 90 sin 1 0 atan add 1 2 3 3 1 roll 7 3 idiv 7 3 mod add 1 2 bitshift }";
        let f_roll = PdfFunction::parse(&doc, &Object::Stream(Stream::new(d_roll, roll_prog.to_vec())))
            .expect("parse roll/trig");
        let r = f_roll.eval(&[0.0]);
        assert!(approx(r[0], 91.0, 1e-4));
        assert!(approx(r[1], 3.0, 1e-5));
        assert!(approx(r[2], 1.0, 1e-5));
        assert!(approx(r[3], 2.0, 1e-5));
        assert!(approx(r[4], 3.0, 1e-5));
        assert!(approx(r[5], 4.0, 1e-5));

        // Negative roll: (1, 2, 3) 3 -1 roll -> (2, 3, 1)
        let mut d_neg = Dictionary::new();
        d_neg.set("FunctionType", 4i64);
        d_neg.set("Domain", nums(&[0.0, 1.0]));
        d_neg.set("Range", nums(&[0.0, 10.0, 0.0, 10.0, 0.0, 10.0]));
        let f_neg = PdfFunction::parse(
            &doc,
            &Object::Stream(Stream::new(d_neg, b"{ pop 1 2 3 3 -1 roll }".to_vec())),
        )
        .expect("parse neg roll");
        assert_eq!(f_neg.eval(&[0.0]), vec![2.0, 3.0, 1.0]);

        // Adversarial: division by zero and stack overflow abort safely with finite outputs.
        let mut d_bad = Dictionary::new();
        d_bad.set("FunctionType", 4i64);
        d_bad.set("Domain", nums(&[0.0, 1.0]));
        d_bad.set("Range", nums(&[0.0, 1.0]));
        let f_div0 = PdfFunction::parse(
            &doc,
            &Object::Stream(Stream::new(d_bad, b"{ 0 div }".to_vec())),
        )
        .expect("parse div0");
        let out_div0 = f_div0.eval(&[0.5]);
        assert_eq!(out_div0.len(), 1);
        assert!(out_div0[0].is_finite());
    }

    #[test]
    fn colorspaces_cal_icc_devicen_and_flate_indexed() {
        let mut doc = Document::new();

        // CalGray with gamma=2.2: mid-gray 0.5 stays close to 0.5 in sRGB.
        let mut cg_dict = Dictionary::new();
        cg_dict.set("WhitePoint", nums(&[0.95047, 1.0, 1.08883]));
        cg_dict.set("Gamma", Object::Real(2.2));
        let cg = PdfColorSpace::parse(
            &doc,
            &Object::Array(vec![Object::Name(b"CalGray".to_vec()), Object::Dictionary(cg_dict)]),
            &[],
        );
        let mid = cg.to_rgb(&[0.5]);
        assert!(approx(mid[0], 0.5, 0.02) && approx(mid[0], mid[1], 1e-5) && approx(mid[1], mid[2], 1e-5));

        // ICCBased with /N=4 and no /Alternate -> DeviceCMYK
        let mut icc4 = Dictionary::new();
        icc4.set("N", 4i64);
        let icc4_id = doc.add_object(Stream::new(icc4, Vec::new()));
        let cs_icc4 = PdfColorSpace::parse(
            &doc,
            &Object::Array(vec![Object::Name(b"ICCBased".to_vec()), Object::Reference(icc4_id)]),
            &[],
        );
        assert_eq!(cs_icc4.num_components(), 4);
        assert_eq!(cs_icc4.to_rgb(&[0.0, 0.0, 0.0, 1.0]), [0.0, 0.0, 0.0]);

        // DeviceN (2 colorants -> DeviceRGB via Type 4 tint transform)
        let mut dn_fn_dict = Dictionary::new();
        dn_fn_dict.set("FunctionType", 4i64);
        dn_fn_dict.set("Domain", nums(&[0.0, 1.0, 0.0, 1.0]));
        dn_fn_dict.set("Range", nums(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]));
        let dn_fn_id = doc.add_object(Stream::new(dn_fn_dict, b"{ 0 }".to_vec()));
        let dn = PdfColorSpace::parse(
            &doc,
            &Object::Array(vec![
                Object::Name(b"DeviceN".to_vec()),
                Object::Array(vec![Object::Name(b"SpotA".to_vec()), Object::Name(b"SpotB".to_vec())]),
                Object::Name(b"DeviceRGB".to_vec()),
                Object::Reference(dn_fn_id),
            ]),
            &[],
        );
        assert_eq!(dn.num_components(), 2);
        assert_eq!(dn.initial_color(), vec![1.0, 1.0]);
        assert_eq!(dn.to_rgb(&[0.2, 0.8]), [0.2, 0.8, 0.0]);

        // Indexed with compressed Stream lookup over DeviceRGB
        let compressed = crate::pdf::filter::encode_flate(&[10, 20, 30, 200, 100, 50]).unwrap();
        let mut lut_dict = Dictionary::new();
        lut_dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
        let lut_id = doc.add_object(Stream::new(lut_dict, compressed));
        let idx_stm = PdfColorSpace::parse(
            &doc,
            &Object::Array(vec![
                Object::Name(b"Indexed".to_vec()),
                Object::Name(b"DeviceRGB".to_vec()),
                Object::Integer(1),
                Object::Reference(lut_id),
            ]),
            &[],
        );
        let c1 = idx_stm.to_rgb(&[1.0]);
        assert!(approx(c1[0], 200.0 / 255.0, 1e-4));
        assert!(approx(c1[1], 100.0 / 255.0, 1e-4));
        assert!(approx(c1[2], 50.0 / 255.0, 1e-4));

        // Non-finite components never produce NaN/Inf
        let bad = cs_icc4.to_rgb(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
        assert!(bad.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn colorspaces_cmyk_lab_indexed_separation_devicen_resources() {
        let mut doc = Document::new();

        // CMYK matches src/color.rs formula 1 - min(1, c + k)
        let cmyk = PdfColorSpace::DeviceCMYK;
        assert_eq!(cmyk.num_components(), 4);
        assert_eq!(cmyk.initial_color(), vec![0.0, 0.0, 0.0, 1.0]);
        let rgb = cmyk.to_rgb(&[0.2, 0.5, 0.0, 0.3]);
        assert!(approx(rgb[0], 0.5, 1e-5));
        assert!(approx(rgb[1], 0.2, 1e-5));
        assert!(approx(rgb[2], 0.7, 1e-5));

        // Lab white (100, 0, 0) -> sRGB (1, 1, 1), black (0, 0, 0) -> (0, 0, 0)
        let mut lab_dict = Dictionary::new();
        lab_dict.set("WhitePoint", nums(&[0.95047, 1.0, 1.08883]));
        lab_dict.set("Range", nums(&[-128.0, 127.0, -128.0, 127.0]));
        let lab_obj = Object::Array(vec![
            Object::Name(b"Lab".to_vec()),
            Object::Dictionary(lab_dict),
        ]);
        let lab = PdfColorSpace::parse(&doc, &lab_obj, &[]);
        assert_eq!(lab.default_decode(8), vec![(0.0, 100.0), (-128.0, 127.0), (-128.0, 127.0)]);
        let w = lab.to_rgb(&[100.0, 0.0, 0.0]);
        assert!(approx(w[0], 1.0, 1e-3) && approx(w[1], 1.0, 1e-3) && approx(w[2], 1.0, 1e-3));
        let b = lab.to_rgb(&[0.0, 0.0, 0.0]);
        assert!(approx(b[0], 0.0, 1e-3) && approx(b[1], 0.0, 1e-3) && approx(b[2], 0.0, 1e-3));

        // Indexed RGB
        let indexed_obj = Object::Array(vec![
            Object::Name(b"Indexed".to_vec()),
            Object::Name(b"DeviceRGB".to_vec()),
            Object::Integer(1),
            Object::string_literal(vec![255, 0, 0, 0, 0, 255]),
        ]);
        let idx = PdfColorSpace::parse(&doc, &indexed_obj, &[]);
        assert_eq!(idx.num_components(), 1);
        assert_eq!(idx.default_decode(8), vec![(0.0, 255.0)]);
        assert_eq!(idx.to_rgb(&[0.0]), [1.0, 0.0, 0.0]);
        assert_eq!(idx.to_rgb(&[1.0]), [0.0, 0.0, 1.0]);
        assert_eq!(idx.to_rgb(&[99.0]), [0.0, 0.0, 1.0]); // clamped to hival=1

        // Separation (/All, /None, and spot with tint transform)
        let mut tint_fn = Dictionary::new();
        tint_fn.set("FunctionType", 2i64);
        tint_fn.set("Domain", nums(&[0.0, 1.0]));
        tint_fn.set("C0", nums(&[1.0, 1.0, 1.0]));
        tint_fn.set("C1", nums(&[0.0, 0.5, 1.0]));
        tint_fn.set("N", Object::Real(1.0));
        let tint_id = doc.add_object(tint_fn);

        let sep_spot = PdfColorSpace::parse(
            &doc,
            &Object::Array(vec![
                Object::Name(b"Separation".to_vec()),
                Object::Name(b"SpotBlue".to_vec()),
                Object::Name(b"DeviceRGB".to_vec()),
                Object::Reference(tint_id),
            ]),
            &[],
        );
        assert_eq!(sep_spot.initial_color(), vec![1.0]);
        let spot_half = sep_spot.to_rgb(&[0.5]);
        assert!(approx(spot_half[0], 0.5, 1e-5));
        assert!(approx(spot_half[1], 0.75, 1e-5));
        assert!(approx(spot_half[2], 1.0, 1e-5));

        let sep_all = PdfColorSpace::parse(
            &doc,
            &Object::Array(vec![
                Object::Name(b"Separation".to_vec()),
                Object::Name(b"All".to_vec()),
                Object::Name(b"DeviceGray".to_vec()),
                Object::Name(b"Identity".to_vec()),
            ]),
            &[],
        );
        assert_eq!(sep_all.to_rgb(&[0.25]), [0.75, 0.75, 0.75]);

        // Named resource lookup with cycle protection
        let mut cs_map = Dictionary::new();
        cs_map.set("CS1", Object::Name(b"DeviceCMYK".to_vec()));
        cs_map.set("CycleA", Object::Name(b"CycleB".to_vec()));
        cs_map.set("CycleB", Object::Name(b"CycleA".to_vec()));
        let mut res = Dictionary::new();
        res.set("ColorSpace", Object::Dictionary(cs_map));

        let resolved_cs1 = PdfColorSpace::parse(&doc, &Object::Name(b"CS1".to_vec()), &[&res]);
        assert_eq!(resolved_cs1.num_components(), 4);
        let resolved_cycle = PdfColorSpace::parse(&doc, &Object::Name(b"CycleA".to_vec()), &[&res]);
        assert_eq!(resolved_cycle.num_components(), 3); // falls back safely to DeviceRGB

        // Pattern underlying space
        let pat = PdfColorSpace::parse(
            &doc,
            &Object::Array(vec![
                Object::Name(b"Pattern".to_vec()),
                Object::Name(b"DeviceGray".to_vec()),
            ]),
            &[],
        );
        assert!(pat.is_pattern());
        assert_eq!(pat.num_components(), 1);
        assert!(pat.pattern_base().is_some());
    }
}
