//! [INPUT]: depends on `ImageView` and `ImageBuf` from `super` (`crate::vision`)
//! [OUTPUT]: provides pure-Rust image transforms (`resize_linear`, `copy_make_border_constant`,
//!           `rot90_ccw`, `rot180`, `warp_perspective_cubic`, `dilate_2x2`) and DBNet/RapidOCR
//!           2D geometry (`MinAreaRect`, `extract_min_area_rects`, `unclip_min_area_rect`,
//!           `box_score_fast`, `order_points_clockwise`)
//! [POS]: zero-dependency image processing and computational geometry kernel for `crate::vision`;
//!        used by `doclayout` (letterbox preprocessing) and `ocr` (DBNet postprocessing,
//!        perspective crop, and orientation rotation)
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use super::{ImageBuf, ImageView};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn empty_image() -> ImageBuf {
    ImageBuf {
        data: Vec::new(),
        width: 0,
        height: 0,
    }
}

#[inline]
fn valid_src_len(src: ImageView<'_>) -> Option<usize> {
    if src.width == 0 || src.height == 0 {
        return None;
    }
    let expected = src.width.checked_mul(src.height)?.checked_mul(3)?;
    if src.data.len() < expected {
        return None;
    }
    Some(expected)
}

// ============================================================================
// Spatial Image Operations (Resize, Border, Rotation, Perspective Warp)
// ============================================================================

/// Resizes a 3-channel HWC `u8` image with OpenCV's 11-bit fixed-point bilinear filter
/// (`cv2.resize(img, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)`).
pub fn resize_linear(src: ImageView<'_>, dst_w: usize, dst_h: usize) -> ImageBuf {
    let Some(src_bytes) = valid_src_len(src) else {
        return empty_image();
    };
    if dst_w == 0 || dst_h == 0 {
        return empty_image();
    }
    let Some(dst_bytes) = dst_w.checked_mul(dst_h).and_then(|px| px.checked_mul(3)) else {
        return empty_image();
    };

    if dst_w == src.width && dst_h == src.height {
        return ImageBuf {
            data: src.data[..src_bytes].to_vec(),
            width: dst_w,
            height: dst_h,
        };
    }

    const COEF_SCALE: f32 = 2048.0; // 1 << INTER_RESIZE_COEF_BITS (11)
    const COEF_MAX: i32 = 2048;

    let src_w = src.width;
    let src_h = src.height;
    let scale_x = 1.0 / (dst_w as f64 / src_w as f64);
    let scale_y = 1.0 / (dst_h as f64 / src_h as f64);

    // Precompute horizontal sampling indices and 11-bit fixed-point weights matching OpenCV.
    let mut x0_tbl = Vec::with_capacity(dst_w);
    let mut x1_tbl = Vec::with_capacity(dst_w);
    let mut cx0_tbl = Vec::with_capacity(dst_w);
    let mut cx1_tbl = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let fx = ((dx as f64 + 0.5) * scale_x - 0.5) as f32;
        let mut sx = fx.floor() as isize;
        let mut alpha = fx - sx as f32;
        if sx < 0 {
            sx = 0;
            alpha = 0.0;
        } else if sx >= (src_w - 1) as isize {
            sx = (src_w - 1) as isize;
            alpha = 0.0;
        }
        let x0 = sx as usize;
        let x1 = (x0 + 1).min(src_w - 1);
        let c1 = (alpha * COEF_SCALE).round_ties_even() as i32;
        let c0 = COEF_MAX - c1;
        x0_tbl.push(x0 * 3);
        x1_tbl.push(x1 * 3);
        cx0_tbl.push(c0);
        cx1_tbl.push(c1);
    }

    let mut out = vec![0u8; dst_bytes];
    let src_stride = src_w * 3;
    let dst_stride = dst_w * 3;

    // Separable 2-row horizontal cache: consecutive output rows often share `y0`/`y1` during upscaling.
    let mut cached_y0 = usize::MAX;
    let mut cached_y1 = usize::MAX;
    let mut hbuf0 = vec![0i32; dst_stride];
    let mut hbuf1 = vec![0i32; dst_stride];

    let fill_hrow = |src_row: &[u8], hbuf: &mut [i32]| {
        for dx in 0..dst_w {
            let x0 = x0_tbl[dx];
            let x1 = x1_tbl[dx];
            let cx0 = cx0_tbl[dx];
            let cx1 = cx1_tbl[dx];
            let dst_off = dx * 3;
            hbuf[dst_off] = (src_row[x0] as i32 * cx0 + src_row[x1] as i32 * cx1) >> 4;
            hbuf[dst_off + 1] = (src_row[x0 + 1] as i32 * cx0 + src_row[x1 + 1] as i32 * cx1) >> 4;
            hbuf[dst_off + 2] = (src_row[x0 + 2] as i32 * cx0 + src_row[x1 + 2] as i32 * cx1) >> 4;
        }
    };

    for dy in 0..dst_h {
        let fy = ((dy as f64 + 0.5) * scale_y - 0.5) as f32;
        let mut sy = fy.floor() as isize;
        let mut alpha = fy - sy as f32;
        if sy < 0 {
            sy = 0;
            alpha = 0.0;
        } else if sy >= (src_h - 1) as isize {
            sy = (src_h - 1) as isize;
            alpha = 0.0;
        }
        let y0 = sy as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let cy1 = (alpha * COEF_SCALE).round_ties_even() as i32;
        let cy0 = COEF_MAX - cy1;

        if y0 != cached_y0 {
            if y0 == cached_y1 {
                std::mem::swap(&mut hbuf0, &mut hbuf1);
                std::mem::swap(&mut cached_y0, &mut cached_y1);
            } else {
                let row0 = &src.data[y0 * src_stride..(y0 + 1) * src_stride];
                fill_hrow(row0, &mut hbuf0);
                cached_y0 = y0;
            }
        }
        if y1 != cached_y1 {
            if y1 == cached_y0 {
                // `y0 == y1`: reuse `hbuf0` directly below without duplicating work.
            } else {
                let row1 = &src.data[y1 * src_stride..(y1 + 1) * src_stride];
                fill_hrow(row1, &mut hbuf1);
                cached_y1 = y1;
            }
        }

        let r0 = hbuf0.as_slice();
        let r1 = if y1 == y0 {
            hbuf0.as_slice()
        } else {
            hbuf1.as_slice()
        };
        let dst_row = &mut out[dy * dst_stride..(dy + 1) * dst_stride];
        for ((dst_px, &h0), &h1) in dst_row.iter_mut().zip(r0.iter()).zip(r1.iter()) {
            let t0 = (h0 * cy0) >> 16;
            let t1 = (h1 * cy1) >> 16;
            *dst_px = ((t0 + t1 + 2) >> 2).clamp(0, 255) as u8;
        }
    }

    ImageBuf {
        data: out,
        width: dst_w,
        height: dst_h,
    }
}

/// Pads a 3-channel HWC `u8` image with a constant RGB/BGR border matching
/// OpenCV's `cv2.copyMakeBorder(..., cv2.BORDER_CONSTANT, value=value)`.
pub fn copy_make_border_constant(
    src: ImageView<'_>,
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
    value: [u8; 3],
) -> ImageBuf {
    let Some(dst_w) = src.width.checked_add(left).and_then(|v| v.checked_add(right)) else {
        return empty_image();
    };
    let Some(dst_h) = src.height.checked_add(top).and_then(|v| v.checked_add(bottom)) else {
        return empty_image();
    };
    if dst_w == 0 || dst_h == 0 {
        return empty_image();
    }
    let Some(total_bytes) = dst_w.checked_mul(dst_h).and_then(|px| px.checked_mul(3)) else {
        return empty_image();
    };

    let mut data = if value[0] == value[1] && value[1] == value[2] {
        vec![value[0]; total_bytes]
    } else {
        let mut buf = vec![0u8; total_bytes];
        for px in buf.chunks_exact_mut(3) {
            px.copy_from_slice(&value);
        }
        buf
    };

    if valid_src_len(src).is_some() {
        let src_row_bytes = src.width * 3;
        let dst_row_bytes = dst_w * 3;
        let left_bytes = left * 3;
        for r in 0..src.height {
            let src_off = r * src_row_bytes;
            let dst_off = (top + r) * dst_row_bytes + left_bytes;
            data[dst_off..dst_off + src_row_bytes]
                .copy_from_slice(&src.data[src_off..src_off + src_row_bytes]);
        }
    }

    ImageBuf {
        data,
        width: dst_w,
        height: dst_h,
    }
}

/// Rotates a 3-channel HWC `u8` image 90 degrees counter-clockwise, matching `np.rot90(img)`.
pub fn rot90_ccw(src: ImageView<'_>) -> ImageBuf {
    let Some(total_bytes) = valid_src_len(src) else {
        return empty_image();
    };

    let dst_w = src.height;
    let dst_h = src.width;
    let mut data = vec![0u8; total_bytes];

    for r in 0..dst_h {
        let src_c = src.width - 1 - r;
        for c in 0..dst_w {
            let src_off = (c * src.width + src_c) * 3;
            let dst_off = (r * dst_w + c) * 3;
            data[dst_off..dst_off + 3].copy_from_slice(&src.data[src_off..src_off + 3]);
        }
    }

    ImageBuf {
        data,
        width: dst_w,
        height: dst_h,
    }
}

/// Rotates a 3-channel HWC `u8` image 180 degrees, matching `cv2.rotate(img, cv2.ROTATE_180)`.
pub fn rot180(src: ImageView<'_>) -> ImageBuf {
    let Some(total_bytes) = valid_src_len(src) else {
        return empty_image();
    };

    let mut data = vec![0u8; total_bytes];
    for (dst_px, src_px) in data
        .chunks_exact_mut(3)
        .zip(src.data[..total_bytes].chunks_exact(3).rev())
    {
        dst_px.copy_from_slice(src_px);
    }

    ImageBuf {
        data,
        width: src.width,
        height: src.height,
    }
}

/// Evaluates OpenCV's bicubic interpolation kernel (`a = -0.75`).
#[inline]
fn cubic_weight(t: f64) -> f64 {
    const A: f64 = -0.75;
    let t = t.abs();
    if t <= 1.0 {
        ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0
    } else if t < 2.0 {
        ((A * t - 5.0 * A) * t + 8.0 * A) * t - 4.0 * A
    } else {
        0.0
    }
}

/// Solves an 8x8 linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_8x8(mut a: [[f64; 8]; 8], mut b: [f64; 8]) -> Option<[f64; 8]> {
    for col in 0..8 {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for row in (col + 1)..8 {
            let v = a[row][col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs < 1e-12 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }

        let pivot = a[col][col];
        for row in (col + 1)..8 {
            let factor = a[row][col] / pivot;
            a[row][col] = 0.0;
            for c in (col + 1)..8 {
                a[row][c] -= factor * a[col][c];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0f64; 8];
    for row in (0..8).rev() {
        let mut sum = b[row];
        for c in (row + 1)..8 {
            sum -= a[row][c] * x[c];
        }
        let val = sum / a[row][row];
        if !val.is_finite() {
            return None;
        }
        x[row] = val;
    }
    Some(x)
}

/// Computes the homography `H` (`dst -> src`, with `h22 = 1.0`) mapping
/// `[[0, 0], [dst_w, 0], [dst_w, dst_h], [0, dst_h]]` onto `quad`.
fn compute_dst_to_src_homography(
    quad: [[f32; 2]; 4],
    dst_w: usize,
    dst_h: usize,
) -> Option<[f64; 8]> {
    let dst_pts = [
        [0.0f64, 0.0f64],
        [dst_w as f64, 0.0f64],
        [dst_w as f64, dst_h as f64],
        [0.0f64, dst_h as f64],
    ];

    let mut a = [[0.0f64; 8]; 8];
    let mut b = [0.0f64; 8];

    for i in 0..4 {
        let u = dst_pts[i][0];
        let v = dst_pts[i][1];
        let x = quad[i][0] as f64;
        let y = quad[i][1] as f64;
        if !x.is_finite() || !y.is_finite() {
            return None;
        }

        let r0 = i * 2;
        a[r0] = [u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x];
        b[r0] = x;

        let r1 = r0 + 1;
        a[r1] = [0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y];
        b[r1] = y;
    }

    solve_8x8(a, b)
}

/// Warps quadrilateral `quad = [tl, tr, br, bl]` in `src` into a `dst_w x dst_h`
/// rectified crop using bicubic (`a = -0.75`) interpolation and `BORDER_REPLICATE`,
/// matching RapidOCR's `get_rotate_crop_image` (`cv2.warpPerspective`).
pub fn warp_perspective_cubic(
    src: ImageView<'_>,
    quad: [[f32; 2]; 4],
    dst_w: usize,
    dst_h: usize,
) -> ImageBuf {
    if dst_w == 0 || dst_h == 0 {
        return empty_image();
    }
    let Some(dst_bytes) = dst_w.checked_mul(dst_h).and_then(|px| px.checked_mul(3)) else {
        return empty_image();
    };
    let mut out = vec![0u8; dst_bytes];

    if valid_src_len(src).is_none() {
        return ImageBuf {
            data: out,
            width: dst_w,
            height: dst_h,
        };
    }

    // Fast path: exact axis-aligned integer sub-rectangle inside `src` (common for horizontal
    // DBNet text boxes). At exact integer coordinates `fx = fy = 0`, `cubic_weight(0) == 1` and
    // all other taps are 0, so row memcpy is bit-identical to bicubic perspective warp.
    let [tl, tr, br, bl] = quad;
    if tl[1] == tr[1]
        && bl[1] == br[1]
        && tl[0] == bl[0]
        && tr[0] == br[0]
        && tl[0].is_finite()
        && tl[1].is_finite()
        && tl[0] >= 0.0
        && tl[1] >= 0.0
        && tl[0].fract() == 0.0
        && tl[1].fract() == 0.0
        && (tr[0] - tl[0]) == dst_w as f32
        && (bl[1] - tl[1]) == dst_h as f32
    {
        let sx0 = tl[0] as usize;
        let sy0 = tl[1] as usize;
        if sx0.saturating_add(dst_w) <= src.width && sy0.saturating_add(dst_h) <= src.height {
            let src_stride = src.width * 3;
            let dst_stride = dst_w * 3;
            let sx_off = sx0 * 3;
            for dy in 0..dst_h {
                let s_off = (sy0 + dy) * src_stride + sx_off;
                let d_off = dy * dst_stride;
                out[d_off..d_off + dst_stride]
                    .copy_from_slice(&src.data[s_off..s_off + dst_stride]);
            }
            return ImageBuf {
                data: out,
                width: dst_w,
                height: dst_h,
            };
        }
    }

    let Some(h) = compute_dst_to_src_homography(quad, dst_w, dst_h) else {
        return ImageBuf {
            data: out,
            width: dst_w,
            height: dst_h,
        };
    };

    let src_w = src.width as isize;
    let src_h = src.height as isize;
    let src_stride = src.width * 3;
    let dst_stride = dst_w * 3;
    // Clamping outside [-2, src_dim + 1] is exact under BORDER_REPLICATE because all
    // 4 cubic taps collapse onto the same border pixel and weights sum to 1.
    let sx_hi = (src.width + 1) as f64;
    let sy_hi = (src.height + 1) as f64;
    let is_affine = h[6].abs() < 1e-12 && h[7].abs() < 1e-12;

    for dy in 0..dst_h {
        let dy_f = dy as f64;
        let row_x_base = h[1] * dy_f + h[2];
        let row_y_base = h[4] * dy_f + h[5];
        let row_w_base = h[7] * dy_f + 1.0;
        let dst_row = &mut out[dy * dst_stride..(dy + 1) * dst_stride];

        for dx in 0..dst_w {
            let dx_f = dx as f64;
            let (sx, sy) = if is_affine {
                (h[0] * dx_f + row_x_base, h[3] * dx_f + row_y_base)
            } else {
                let den = h[6] * dx_f + row_w_base;
                if !den.is_finite() || den.abs() < 1e-12 {
                    continue;
                }
                let inv_den = 1.0 / den;
                ((h[0] * dx_f + row_x_base) * inv_den, (h[3] * dx_f + row_y_base) * inv_den)
            };
            if !sx.is_finite() || !sy.is_finite() {
                continue;
            }

            let sx_c = sx.clamp(-2.0, sx_hi);
            let sy_c = sy.clamp(-2.0, sy_hi);
            let ix = sx_c.floor() as isize;
            let iy = sy_c.floor() as isize;
            let fx = sx_c - ix as f64;
            let fy = sy_c - iy as f64;

            let wx = [
                cubic_weight(fx + 1.0) as f32,
                cubic_weight(fx) as f32,
                cubic_weight(1.0 - fx) as f32,
                cubic_weight(2.0 - fx) as f32,
            ];
            let wy = [
                cubic_weight(fy + 1.0) as f32,
                cubic_weight(fy) as f32,
                cubic_weight(1.0 - fy) as f32,
                cubic_weight(2.0 - fy) as f32,
            ];

            let xs = [
                (ix - 1).clamp(0, src_w - 1) as usize * 3,
                ix.clamp(0, src_w - 1) as usize * 3,
                (ix + 1).clamp(0, src_w - 1) as usize * 3,
                (ix + 2).clamp(0, src_w - 1) as usize * 3,
            ];

            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            for ky in 0..4 {
                let yy = (iy + ky as isize - 1).clamp(0, src_h - 1) as usize;
                let row = &src.data[yy * src_stride..(yy + 1) * src_stride];
                let wy_k = wy[ky];
                let w0 = wy_k * wx[0];
                let w1 = wy_k * wx[1];
                let w2 = wy_k * wx[2];
                let w3 = wy_k * wx[3];
                let x0 = xs[0];
                let x1 = xs[1];
                let x2 = xs[2];
                let x3 = xs[3];
                acc0 += w0 * row[x0] as f32 + w1 * row[x1] as f32 + w2 * row[x2] as f32 + w3 * row[x3] as f32;
                acc1 += w0 * row[x0 + 1] as f32 + w1 * row[x1 + 1] as f32 + w2 * row[x2 + 1] as f32 + w3 * row[x3 + 1] as f32;
                acc2 += w0 * row[x0 + 2] as f32 + w1 * row[x1 + 2] as f32 + w2 * row[x2 + 2] as f32 + w3 * row[x3 + 2] as f32;
            }

            let dst_off = dx * 3;
            dst_row[dst_off] = acc0.clamp(0.0, 255.0).round() as u8;
            dst_row[dst_off + 1] = acc1.clamp(0.0, 255.0).round() as u8;
            dst_row[dst_off + 2] = acc2.clamp(0.0, 255.0).round() as u8;
        }
    }

    ImageBuf {
        data: out,
        width: dst_w,
        height: dst_h,
    }
}

// ============================================================================
// Morphological Operations
// ============================================================================

/// Applies 2x2 morphological dilation matching `cv2.dilate(mask, np.ones((2, 2), np.uint8))`.
///
/// OpenCV's default anchor for a 2x2 kernel is `(1, 1)` (0-indexed), so each output pixel
/// `(y, x)` takes the maximum over `{(y-1, x-1), (y-1, x), (y, x-1), (y, x)}` within bounds.
pub fn dilate_2x2(mask: &[u8], w: usize, h: usize) -> Vec<u8> {
    let Some(total) = w.checked_mul(h) else {
        return Vec::new();
    };
    if total == 0 || mask.len() < total {
        return Vec::new();
    }

    let mut out = vec![0u8; total];
    // Row 0: no previous row.
    out[0] = mask[0];
    for x in 1..w {
        out[x] = mask[x].max(mask[x - 1]);
    }
    // Interior rows: branchless inner loop over slices for LLVM auto-vectorization.
    for y in 1..h {
        let prev_row = &mask[(y - 1) * w..y * w];
        let cur_row = &mask[y * w..(y + 1) * w];
        let dst_row = &mut out[y * w..(y + 1) * w];
        dst_row[0] = cur_row[0].max(prev_row[0]);
        for x in 1..w {
            dst_row[x] = cur_row[x]
                .max(cur_row[x - 1])
                .max(prev_row[x])
                .max(prev_row[x - 1]);
        }
    }
    out
}

// ============================================================================
// DBNet / RapidOCR 2D Computational Geometry
// ============================================================================

/// Minimum-area enclosing rectangle of a foreground component, with corners ordered
/// according to RapidOCR's `DBPostProcess.get_mini_boxes` (`[tl, tr, br, bl]`).
#[derive(Debug, Clone)]
pub struct MinAreaRect {
    pub points: [[f32; 2]; 4],
    pub short_side: f32,
    pub width: f32,
    pub height: f32,
    pub center: [f32; 2],
    pub axes: [[f32; 2]; 2],
}

/// Orders 4 quadrilateral vertices clockwise as `[tl, tr, br, bl]`, matching
/// RapidOCR's `DBPostProcess.order_points_clockwise` and `get_mini_boxes`.
pub fn order_points_clockwise(mut pts: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));

    let (tl, bl) = if pts[1][1] >= pts[0][1] {
        (pts[0], pts[1])
    } else {
        (pts[1], pts[0])
    };
    let (tr, br) = if pts[3][1] >= pts[2][1] {
        (pts[2], pts[3])
    } else {
        (pts[3], pts[2])
    };

    [tl, tr, br, bl]
}

#[inline]
fn cross_i64(o: [i32; 2], a: [i32; 2], b: [i32; 2]) -> i64 {
    let ax = (a[0] - o[0]) as i64;
    let ay = (a[1] - o[1]) as i64;
    let bx = (b[0] - o[0]) as i64;
    let by = (b[1] - o[1]) as i64;
    ax * by - ay * bx
}

/// Computes the strictly convex hull of integer 2D points via Andrew's monotone chain.
/// Output vertices are ordered cyclically so every consecutive edge `e` has `(p - e0) · (-e.y, e.x) >= 0`.
fn convex_hull_monotone_chain(pts: &mut Vec<[i32; 2]>) -> Vec<[i32; 2]> {
    pts.sort_unstable_by(|a, b| a[0].cmp(&b[0]).then_with(|| a[1].cmp(&b[1])));
    pts.dedup();
    if pts.len() <= 2 {
        return pts.clone();
    }

    let mut lower: Vec<[i32; 2]> = Vec::with_capacity(pts.len());
    for &p in pts.iter() {
        while lower.len() >= 2 && cross_i64(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0
        {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper: Vec<[i32; 2]> = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross_i64(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0
        {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend_from_slice(&upper);
    lower
}

/// Computes the exact minimum-area enclosing rectangle of a strictly convex hull
/// using `O(H)` rotating calipers. Handles 1-point and 2-point degenerate hulls.
fn min_area_rect_from_hull(hull: &[[i32; 2]]) -> MinAreaRect {
    match hull.len() {
        0 => MinAreaRect {
            points: [[0.0, 0.0]; 4],
            short_side: 0.0,
            width: 0.0,
            height: 0.0,
            center: [0.0, 0.0],
            axes: [[1.0, 0.0], [0.0, 1.0]],
        },
        1 => {
            let p = [hull[0][0] as f32, hull[0][1] as f32];
            MinAreaRect {
                points: [p; 4],
                short_side: 0.0,
                width: 0.0,
                height: 0.0,
                center: p,
                axes: [[1.0, 0.0], [0.0, 1.0]],
            }
        }
        2 => {
            let p0 = [hull[0][0] as f64, hull[0][1] as f64];
            let p1 = [hull[1][0] as f64, hull[1][1] as f64];
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let len = dx.hypot(dy);
            let (ux, uy) = if len > 1e-12 {
                (dx / len, dy / len)
            } else {
                (1.0, 0.0)
            };
            let (vx, vy) = (-uy, ux);
            let center = [((p0[0] + p1[0]) * 0.5) as f32, ((p0[1] + p1[1]) * 0.5) as f32];
            let q0 = [p0[0] as f32, p0[1] as f32];
            let q1 = [p1[0] as f32, p1[1] as f32];
            MinAreaRect {
                points: order_points_clockwise([q0, q1, q1, q0]),
                short_side: 0.0,
                width: len as f32,
                height: 0.0,
                center,
                axes: [[ux as f32, uy as f32], [vx as f32, vy as f32]],
            }
        }
        m => {
            let mut best_area = f64::INFINITY;
            let mut best_u = [1.0f64, 0.0f64];
            let mut best_v = [0.0f64, 1.0f64];
            let mut best_bounds = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

            let mut p_max_u = 1usize;
            let mut p_max_v = 1usize;
            let mut p_min_u = 1usize;

            for i in 0..m {
                let a = hull[i];
                let b = hull[(i + 1) % m];
                let ex = (b[0] - a[0]) as f64;
                let ey = (b[1] - a[1]) as f64;
                let elen = ex.hypot(ey);
                if elen <= 1e-12 {
                    continue;
                }
                let ux = ex / elen;
                let uy = ey / elen;
                let vx = -uy;
                let vy = ux;

                let dot_u = |idx: usize| -> f64 { hull[idx][0] as f64 * ux + hull[idx][1] as f64 * uy };
                let dot_v = |idx: usize| -> f64 { hull[idx][0] as f64 * vx + hull[idx][1] as f64 * vy };

                let advance_max = |idx: &mut usize, score: &dyn Fn(usize) -> f64| {
                    for _ in 0..m {
                        let nxt = (*idx + 1) % m;
                        if score(nxt) > score(*idx) {
                            *idx = nxt;
                        } else {
                            break;
                        }
                    }
                };
                let advance_min = |idx: &mut usize, score: &dyn Fn(usize) -> f64| {
                    for _ in 0..m {
                        let nxt = (*idx + 1) % m;
                        if score(nxt) < score(*idx) {
                            *idx = nxt;
                        } else {
                            break;
                        }
                    }
                };

                if i == 0 {
                    p_max_u = 1;
                    advance_max(&mut p_max_u, &dot_u);
                    p_max_v = p_max_u;
                    advance_max(&mut p_max_v, &dot_v);
                    p_min_u = p_max_v;
                    advance_min(&mut p_min_u, &dot_u);
                } else {
                    advance_max(&mut p_max_u, &dot_u);
                    advance_max(&mut p_max_v, &dot_v);
                    advance_min(&mut p_min_u, &dot_u);
                }

                let min_u = dot_u(p_min_u);
                let max_u = dot_u(p_max_u);
                let min_v = dot_v(i);
                let max_v = dot_v(p_max_v);
                let width = (max_u - min_u).max(0.0);
                let height = (max_v - min_v).max(0.0);
                let area = width * height;

                if area < best_area {
                    best_area = area;
                    best_u = [ux, uy];
                    best_v = [vx, vy];
                    best_bounds = (min_u, max_u, min_v, max_v);
                }
            }

            let (min_u, max_u, min_v, max_v) = best_bounds;
            let width = (max_u - min_u).max(0.0);
            let height = (max_v - min_v).max(0.0);
            let cu = 0.5 * (min_u + max_u);
            let cv = 0.5 * (min_v + max_v);
            let cx = cu * best_u[0] + cv * best_v[0];
            let cy = cu * best_u[1] + cv * best_v[1];

            let corner = |u: f64, v: f64| -> [f32; 2] {
                [
                    (u * best_u[0] + v * best_v[0]) as f32,
                    (u * best_u[1] + v * best_v[1]) as f32,
                ]
            };
            let raw = [
                corner(min_u, min_v),
                corner(max_u, min_v),
                corner(max_u, max_v),
                corner(min_u, max_v),
            ];

            MinAreaRect {
                points: order_points_clockwise(raw),
                short_side: width.min(height) as f32,
                width: width as f32,
                height: height as f32,
                center: [cx as f32, cy as f32],
                axes: [
                    [best_u[0] as f32, best_u[1] as f32],
                    [best_v[0] as f32, best_v[1] as f32],
                ],
            }
        }
    }
}

/// Extracts minimum-area enclosing rectangles for up to `max_candidates` 8-connected
/// foreground components in a binary mask (`mask[y * w + x] != 0`).
pub fn extract_min_area_rects(
    mask: &[u8],
    w: usize,
    h: usize,
    max_candidates: usize,
) -> Vec<MinAreaRect> {
    let Some(total) = w.checked_mul(h) else {
        return Vec::new();
    };
    if total == 0 || max_candidates == 0 || mask.len() < total {
        return Vec::new();
    }

    let mut visited = vec![0u8; total];
    let mut stack: Vec<usize> = Vec::new();
    let mut boundary: Vec<[i32; 2]> = Vec::new();
    let mut rects: Vec<MinAreaRect> = Vec::new();

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let start = row + x;
            if mask[start] == 0 || visited[start] != 0 {
                continue;
            }

            visited[start] = 1;
            stack.clear();
            boundary.clear();
            stack.push(start);

            while let Some(idx) = stack.pop() {
                let px = idx % w;
                let py = idx / w;

                // Boundary pixel: on image edge or adjacent (4-connected) to background.
                let is_boundary = px == 0
                    || px + 1 == w
                    || py == 0
                    || py + 1 == h
                    || mask[idx - 1] == 0
                    || mask[idx + 1] == 0
                    || mask[idx - w] == 0
                    || mask[idx + w] == 0;
                if is_boundary {
                    boundary.push([px as i32, py as i32]);
                }

                // Expand 8-connected foreground neighbors iteratively.
                let y_lo = py.saturating_sub(1);
                let y_hi = (py + 1).min(h - 1);
                let x_lo = px.saturating_sub(1);
                let x_hi = (px + 1).min(w - 1);
                for ny in y_lo..=y_hi {
                    let nrow = ny * w;
                    for nx in x_lo..=x_hi {
                        let nidx = nrow + nx;
                        if mask[nidx] != 0 && visited[nidx] == 0 {
                            visited[nidx] = 1;
                            stack.push(nidx);
                        }
                    }
                }
            }

            let hull = convex_hull_monotone_chain(&mut boundary);
            rects.push(min_area_rect_from_hull(&hull));
            if rects.len() >= max_candidates {
                return rects;
            }
        }
    }

    rects
}

/// Expands a minimum-area rectangle outward by `distance = area * unclip_ratio / perimeter`,
/// matching RapidOCR's `DBPostProcess.unclip` (`pyclipper.PyclipperOffset` with `JT_ROUND`,
/// default `ArcTolerance = 0.25`) followed by `cv2.minAreaRect` (`get_mini_boxes`).
pub fn unclip_min_area_rect(rect: &MinAreaRect, unclip_ratio: f32) -> ([[f32; 2]; 4], f32) {
    let w = rect.width as f64;
    let h = rect.height as f64;
    let ratio = unclip_ratio as f64;
    let area = w * h;
    let perimeter = 2.0 * (w + h);

    if !area.is_finite() || !perimeter.is_finite() || !ratio.is_finite() || perimeter <= 1e-6 {
        return (rect.points, 0.0);
    }

    let distance = area * ratio / perimeter;
    if !distance.is_finite() || distance <= 0.0 {
        return (rect.points, rect.short_side);
    }

    // Match pyclipper.AddPath(box, JT_ROUND, ET_CLOSEDPOLYGON): truncate f32 corners to integer.
    let mut ipts = [[0.0f64; 2]; 4];
    for (dst, src) in ipts.iter_mut().zip(rect.points.iter()) {
        if !src[0].is_finite() || !src[1].is_finite() {
            return (rect.points, 0.0);
        }
        dst[0] = (src[0] as i64) as f64;
        dst[1] = (src[1] as i64) as f64;
    }

    // Match Clipper's `DoRound` step density (default ArcTolerance = 0.25) and
    // round-half-away-from-zero (`f64::round`).
    const CLIPPER_ARC_TOLERANCE: f64 = 0.25;
    let y_tol = CLIPPER_ARC_TOLERANCE.min(distance * 0.5);
    let steps_per_rad = if distance > y_tol {
        let full_circle = std::f64::consts::PI / (1.0 - y_tol / distance).acos();
        full_circle / std::f64::consts::TAU
    } else {
        2.0
    };

    let mut expanded: Vec<[i32; 2]> = Vec::with_capacity(64);
    for i in 0..4 {
        let p_prev = ipts[(i + 3) % 4];
        let p_curr = ipts[i];
        let p_next = ipts[(i + 1) % 4];

        let e1 = [p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]];
        let e2 = [p_next[0] - p_curr[0], p_next[1] - p_curr[1]];
        let l1 = e1[0].hypot(e1[1]);
        let l2 = e2[0].hypot(e2[1]);
        if l1 <= 1e-9 || l2 <= 1e-9 {
            continue;
        }

        // Outward unit normals for a clockwise quad in screen coordinates (y downward).
        let n1 = [e1[1] / l1, -e1[0] / l1];
        let n2 = [e2[1] / l2, -e2[0] / l2];
        let a1 = n1[1].atan2(n1[0]);
        let a2 = n2[1].atan2(n2[0]);
        let mut da = a2 - a1;
        while da <= 0.0 {
            da += std::f64::consts::TAU;
        }
        let steps = ((da * steps_per_rad).round() as usize).clamp(1, 64);
        for s in 0..=steps {
            let a = a1 + da * (s as f64) / (steps as f64);
            let ox = (p_curr[0] + distance * a.cos()).round();
            let oy = (p_curr[1] + distance * a.sin()).round();
            if ox.is_finite()
                && oy.is_finite()
                && ox >= i32::MIN as f64
                && ox <= i32::MAX as f64
                && oy >= i32::MIN as f64
                && oy <= i32::MAX as f64
            {
                expanded.push([ox as i32, oy as i32]);
            }
        }
    }

    if expanded.len() < 3 {
        return (rect.points, 0.0);
    }
    let hull = convex_hull_monotone_chain(&mut expanded);
    let fitted = min_area_rect_from_hull(&hull);
    (fitted.points, fitted.short_side)
}

/// Liang-Barsky clip of a line segment against `[0, max_x] x [0, max_y]`.
/// Used only when an integer segment extends outside the local rasterization grid
/// so Bresenham never iterates across huge adversarial coordinates.
fn clip_segment_to_rect(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    max_x: f64,
    max_y: f64,
) -> Option<(i32, i32, i32, i32)> {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;

    let clip = |p: f64, q: f64, t0: &mut f64, t1: &mut f64| -> bool {
        if p == 0.0 {
            return q >= 0.0;
        }
        let r = q / p;
        if p < 0.0 {
            if r > *t1 {
                return false;
            }
            if r > *t0 {
                *t0 = r;
            }
        } else {
            if r < *t0 {
                return false;
            }
            if r < *t1 {
                *t1 = r;
            }
        }
        true
    };

    if !clip(-dx, x0, &mut t0, &mut t1)
        || !clip(dx, max_x - x0, &mut t0, &mut t1)
        || !clip(-dy, y0, &mut t0, &mut t1)
        || !clip(dy, max_y - y0, &mut t0, &mut t1)
    {
        return None;
    }

    let cx0 = (x0 + t0 * dx).round() as i32;
    let cy0 = (y0 + t0 * dy).round() as i32;
    let cx1 = (x0 + t1 * dx).round() as i32;
    let cy1 = (y0 + t1 * dy).round() as i32;
    Some((cx0, cy0, cx1, cy1))
}

/// Rasterizes a line segment onto `mask` (`local_w x local_h`) using Bresenham's algorithm.
fn draw_line_bresenham(
    mask: &mut [u8],
    local_w: usize,
    local_h: usize,
    mut x0: i32,
    mut y0: i32,
    mut x1: i32,
    mut y1: i32,
) {
    let w_i = local_w as i32;
    let h_i = local_h as i32;

    if x0 < 0 || x0 >= w_i || y0 < 0 || y0 >= h_i || x1 < 0 || x1 >= w_i || y1 < 0 || y1 >= h_i {
        let Some((cx0, cy0, cx1, cy1)) = clip_segment_to_rect(
            x0 as f64,
            y0 as f64,
            x1 as f64,
            y1 as f64,
            (w_i - 1) as f64,
            (h_i - 1) as f64,
        ) else {
            return;
        };
        x0 = cx0;
        y0 = cy0;
        x1 = cx1;
        y1 = cy1;
    }

    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut x = x0;
    let mut y = y0;

    loop {
        if x >= 0 && x < w_i && y >= 0 && y < h_i {
            mask[y as usize * local_w + x as usize] = 1;
        }
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

/// Computes the mean probability inside `quad` on `pred` (`w x h`), matching
/// RapidOCR's `DBPostProcess.box_score_fast` (`cv2.fillPoly` + `cv2.mean`).
pub fn box_score_fast(pred: &[f32], w: usize, h: usize, quad: &[[f32; 2]; 4]) -> f32 {
    let Some(total) = w.checked_mul(h) else {
        return 0.0;
    };
    if total == 0 || pred.len() < total {
        return 0.0;
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[qx, qy] in quad.iter() {
        if !qx.is_finite() || !qy.is_finite() {
            return 0.0;
        }
        min_x = min_x.min(qx as f64);
        max_x = max_x.max(qx as f64);
        min_y = min_y.min(qy as f64);
        max_y = max_y.max(qy as f64);
    }

    let max_xi = (w - 1) as f64;
    let max_yi = (h - 1) as f64;
    let xmin = min_x.floor().clamp(0.0, max_xi) as usize;
    let xmax = max_x.ceil().clamp(0.0, max_xi) as usize;
    let ymin = min_y.floor().clamp(0.0, max_yi) as usize;
    let ymax = max_y.ceil().clamp(0.0, max_yi) as usize;
    if xmax < xmin || ymax < ymin {
        return 0.0;
    }

    let local_w = xmax - xmin + 1;
    let local_h = ymax - ymin + 1;
    let Some(local_total) = local_w.checked_mul(local_h) else {
        return 0.0;
    };

    // Match NumPy `astype(np.int32)` truncation toward zero on shifted vertices.
    const I32_SAFE: f64 = 1_000_000_000.0;
    let mut poly = [[0i32; 2]; 4];
    for i in 0..4 {
        let sx = (quad[i][0] as f64 - xmin as f64).clamp(-I32_SAFE, I32_SAFE);
        let sy = (quad[i][1] as f64 - ymin as f64).clamp(-I32_SAFE, I32_SAFE);
        poly[i] = [sx as i32, sy as i32];
    }

    let mut mask = vec![0u8; local_total];

    // 1. Rasterize all 4 polygon edges (matches cv2.fillPoly boundary inclusion and degenerate shapes).
    for i in 0..4 {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % 4];
        draw_line_bresenham(&mut mask, local_w, local_h, p0[0], p0[1], p1[0], p1[1]);
    }

    // 2. Scanline interior fill matching OpenCV `FillConvexPoly` rounding (inclusive endpoints).
    let mut xs = [0.0f64; 4];
    for y in 0..local_h {
        let yf = y as f64;
        let mut count = 0usize;
        for i in 0..4 {
            let x0 = poly[i][0] as f64;
            let y0 = poly[i][1] as f64;
            let x1 = poly[(i + 1) % 4][0] as f64;
            let y1 = poly[(i + 1) % 4][1] as f64;
            if (y0 <= yf && yf < y1) || (y1 <= yf && yf < y0) {
                let t = (yf - y0) / (y1 - y0);
                xs[count] = x0 + t * (x1 - x0);
                count += 1;
            }
        }
        let slice = &mut xs[..count];
        slice.sort_by(|a, b| a.total_cmp(b));

        let mut k = 0usize;
        while k + 1 < count {
            let x_start = slice[k].round().max(0.0) as isize;
            let x_end = slice[k + 1].round().min((local_w - 1) as f64) as isize;
            if x_start <= x_end {
                let row_off = y * local_w;
                for x in x_start as usize..=x_end as usize {
                    mask[row_off + x] = 1;
                }
            }
            k += 2;
        }
    }

    // 3. Mean of `pred` over filled pixels.
    let mut sum = 0.0f64;
    let mut filled = 0usize;
    for ly in 0..local_h {
        let m_row = ly * local_w;
        let p_row = (ymin + ly) * w + xmin;
        for lx in 0..local_w {
            if mask[m_row + lx] != 0 {
                sum += pred[p_row + lx] as f64;
                filled += 1;
            }
        }
    }

    if filled == 0 {
        0.0
    } else {
        (sum / filled as f64) as f32
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rgb_gradient(w: usize, h: usize) -> ImageBuf {
        let mut data = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                data.push(((x * 255) / w.max(1)) as u8);
                data.push(((y * 255) / h.max(1)) as u8);
                data.push((((x + y) * 127) / (w + h).max(1)) as u8);
            }
        }
        ImageBuf {
            data,
            width: w,
            height: h,
        }
    }

    #[test]
    fn test_resize_linear_identity_and_empty() {
        let img = make_rgb_gradient(17, 11);
        let same = resize_linear(img.as_view(), 17, 11);
        assert_eq!(same.width, 17);
        assert_eq!(same.height, 11);
        assert_eq!(same.data, img.data);

        let empty0 = resize_linear(img.as_view(), 0, 10);
        assert_eq!((empty0.width, empty0.height, empty0.data.len()), (0, 0, 0));
        let empty1 = resize_linear(img.as_view(), 10, 0);
        assert_eq!((empty1.width, empty1.height, empty1.data.len()), (0, 0, 0));
    }

    #[test]
    fn test_resize_linear_constant_and_bilinear_center() {
        // 2x2 image: [0, 100; 200, 100] in channel 0 -> 1x1 resize samples exact center (0.5, 0.5) -> 100.
        let src = ImageBuf {
            data: vec![0, 10, 20, 100, 30, 40, 200, 50, 60, 100, 70, 80],
            width: 2,
            height: 2,
        };
        let dst = resize_linear(src.as_view(), 1, 1);
        assert_eq!((dst.width, dst.height), (1, 1));
        assert_eq!(dst.data, vec![100, 40, 50]);

        // Upsampling a constant image preserves the exact constant color.
        let solid = ImageBuf {
            data: vec![114u8; 4 * 3 * 3],
            width: 4,
            height: 3,
        };
        let up = resize_linear(solid.as_view(), 29, 19);
        assert_eq!((up.width, up.height), (29, 19));
        assert!(up.data.iter().all(|&b| b == 114));
    }

    #[test]
    fn test_copy_make_border_constant() {
        let src = ImageBuf {
            data: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            width: 2,
            height: 2,
        };
        let padded = copy_make_border_constant(src.as_view(), 1, 2, 3, 1, [114, 114, 114]);
        assert_eq!((padded.width, padded.height), (6, 5));
        // Top-left border pixel
        assert_eq!(&padded.data[0..3], &[114, 114, 114]);
        // Inner (0, 0) at (row=1, col=3)
        let off00 = (1 * 6 + 3) * 3;
        assert_eq!(&padded.data[off00..off00 + 3], &[1, 2, 3]);
        // Inner (1, 1) at (row=2, col=4)
        let off11 = (2 * 6 + 4) * 3;
        assert_eq!(&padded.data[off11..off11 + 3], &[10, 11, 12]);
        // Bottom-right border pixel
        let last = (4 * 6 + 5) * 3;
        assert_eq!(&padded.data[last..last + 3], &[114, 114, 114]);
    }

    #[test]
    fn test_rot90_ccw_and_rot180() {
        // 3x2 image (w=3, h=2):
        // row 0: [10, 20, 30]
        // row 1: [40, 50, 60]
        let src = ImageBuf {
            data: vec![
                10, 1, 0, 20, 2, 0, 30, 3, 0, // row 0
                40, 4, 0, 50, 5, 0, 60, 6, 0, // row 1
            ],
            width: 3,
            height: 2,
        };

        // rot90_ccw -> w=2, h=3:
        // row 0: [30, 60]
        // row 1: [20, 50]
        // row 2: [10, 40]
        let r90 = rot90_ccw(src.as_view());
        assert_eq!((r90.width, r90.height), (2, 3));
        assert_eq!(
            r90.data,
            vec![
                30, 3, 0, 60, 6, 0, // row 0
                20, 2, 0, 50, 5, 0, // row 1
                10, 1, 0, 40, 4, 0, // row 2
            ]
        );

        // Two rot90_ccw == rot180, four rot90_ccw == identity.
        let r180_a = rot90_ccw(r90.as_view());
        let r180_b = rot180(src.as_view());
        assert_eq!(r180_a.width, r180_b.width);
        assert_eq!(r180_a.height, r180_b.height);
        assert_eq!(r180_a.data, r180_b.data);

        let r360 = rot180(r180_b.as_view());
        assert_eq!(r360.data, src.data);
    }

    #[test]
    fn test_warp_perspective_cubic_identity_and_tilted_rect() {
        // 1. Identity crop of an axis-aligned sub-rectangle matches exact pixels.
        let src = make_rgb_gradient(40, 30);
        let quad = [[5.0, 4.0], [25.0, 4.0], [25.0, 18.0], [5.0, 18.0]];
        let crop = warp_perspective_cubic(src.as_view(), quad, 20, 14);
        assert_eq!((crop.width, crop.height), (20, 14));
        for y in 0..14 {
            for x in 0..20 {
                let s_off = ((y + 4) * 40 + (x + 5)) * 3;
                let d_off = (y * 20 + x) * 3;
                for c in 0..3 {
                    let diff = (crop.data[d_off + c] as i32 - src.data[s_off + c] as i32).abs();
                    assert!(diff <= 1, "mismatch at ({x},{y}) c={c}: diff={diff}");
                }
            }
        }

        // 2. Tilted bright rectangle drawn on dark background: warped interior should be bright.
        let w = 80usize;
        let h = 80usize;
        let mut img = vec![0u8; w * h * 3];
        let angle = 30.0f32.to_radians();
        let (ca, sa) = (angle.cos(), angle.sin());
        let (cx, cy) = (40.0f32, 40.0f32);
        let (hw, hh) = (20.0f32, 8.0f32);
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let u = dx * ca + dy * sa;
                let v = -dx * sa + dy * ca;
                if u.abs() <= hw && v.abs() <= hh {
                    let off = (y * w + x) * 3;
                    img[off] = 240;
                    img[off + 1] = 200;
                    img[off + 2] = 160;
                }
            }
        }
        let view = ImageView {
            data: &img,
            width: w,
            height: h,
        };
        let corners = [
            [cx - hw * ca + hh * sa, cy - hw * sa - hh * ca],
            [cx + hw * ca + hh * sa, cy + hw * sa - hh * ca],
            [cx + hw * ca - hh * sa, cy + hw * sa + hh * ca],
            [cx - hw * ca - hh * sa, cy - hw * sa + hh * ca],
        ];
        let warped = warp_perspective_cubic(view, corners, 40, 16);
        assert_eq!((warped.width, warped.height), (40, 16));
        // Interior pixels (away from the 2px bicubic boundary ring) should preserve the fill color.
        let center_off = (8 * 40 + 20) * 3;
        assert!((warped.data[center_off] as i32 - 240).abs() <= 2);
        assert!((warped.data[center_off + 1] as i32 - 200).abs() <= 2);
        assert!((warped.data[center_off + 2] as i32 - 160).abs() <= 2);

        // 3. Degenerate / singular / NaN quad returns zeroed buffer without panicking.
        let singular = warp_perspective_cubic(view, [[10.0, 10.0]; 4], 12, 8);
        assert_eq!((singular.width, singular.height), (12, 8));
        assert!(singular.data.iter().all(|&b| b == 0));

        let nan_quad = warp_perspective_cubic(
            view,
            [[f32::NAN, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
            10,
            10,
        );
        assert!(nan_quad.data.iter().all(|&b| b == 0));

        let zero_dst = warp_perspective_cubic(view, corners, 0, 10);
        assert_eq!((zero_dst.width, zero_dst.height, zero_dst.data.len()), (0, 0, 0));
    }

    #[test]
    fn test_dilate_2x2_matches_opencv_anchor() {
        // Single foreground pixel at (row=2, col=2) on a 5x5 grid must expand to (2..=3, 2..=3),
        // matching cv2.dilate(mask, np.ones((2, 2), np.uint8)) with anchor (1, 1).
        let mut mask = vec![0u8; 25];
        mask[2 * 5 + 2] = 1;
        let dil = dilate_2x2(&mask, 5, 5);
        #[rustfmt::skip]
        let expected = vec![
            0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
            0, 0, 1, 1, 0,
            0, 0, 1, 1, 0,
            0, 0, 0, 0, 0,
        ];
        assert_eq!(dil, expected);

        // Bottom-right corner (4, 4) stays contained within image bounds.
        let mut corner = vec![0u8; 25];
        corner[4 * 5 + 4] = 1;
        let dil_corner = dilate_2x2(&corner, 5, 5);
        assert_eq!(dil_corner.iter().filter(|&&v| v == 1).count(), 1);
        assert_eq!(dil_corner[24], 1);

        // Top-left corner (0, 0) expands to (0..=1, 0..=1).
        let mut tl = vec![0u8; 25];
        tl[0] = 1;
        let dil_tl = dilate_2x2(&tl, 5, 5);
        assert_eq!(dil_tl.iter().filter(|&&v| v == 1).count(), 4);
        assert_eq!((dil_tl[0], dil_tl[1], dil_tl[5], dil_tl[6]), (1, 1, 1, 1));
    }

    #[test]
    fn test_extract_min_area_rects_axis_aligned_and_rotated_30deg() {
        // 1. Axis-aligned solid rectangle: x in [10..=49], y in [20..=34] -> dims 39 x 14.
        let (w, h) = (100usize, 80usize);
        let mut mask = vec![0u8; w * h];
        for y in 20..=34 {
            for x in 10..=49 {
                mask[y * w + x] = 1;
            }
        }
        let rects = extract_min_area_rects(&mask, w, h, 100);
        assert_eq!(rects.len(), 1);
        let r = &rects[0];
        let mut dims = [r.width, r.height];
        dims.sort_by(|a, b| a.total_cmp(b));
        assert!((dims[0] - 14.0).abs() < 1e-3, "got {:?}", dims);
        assert!((dims[1] - 39.0).abs() < 1e-3, "got {:?}", dims);
        assert!((r.short_side - 14.0).abs() < 1e-3);
        assert!((r.center[0] - 29.5).abs() < 1e-3);
        assert!((r.center[1] - 27.0).abs() < 1e-3);
        // Verify [tl, tr, br, bl] ordering.
        assert_eq!(r.points[0], [10.0, 20.0]);
        assert_eq!(r.points[1], [49.0, 20.0]);
        assert_eq!(r.points[2], [49.0, 34.0]);
        assert_eq!(r.points[3], [10.0, 34.0]);

        // 2. 30-degree rotated blob of size 60 x 16 centered at (80, 60).
        let (w2, h2) = (160usize, 120usize);
        let mut mask2 = vec![0u8; w2 * h2];
        let theta = 30.0f32.to_radians();
        let (ct, st) = (theta.cos(), theta.sin());
        for y in 0..h2 {
            for x in 0..w2 {
                let dx = x as f32 - 80.0;
                let dy = y as f32 - 60.0;
                let u = dx * ct + dy * st;
                let v = -dx * st + dy * ct;
                if u.abs() <= 30.0 && v.abs() <= 8.0 {
                    mask2[y * w2 + x] = 1;
                }
            }
        }
        let rects2 = extract_min_area_rects(&mask2, w2, h2, 100);
        assert_eq!(rects2.len(), 1);
        let r2 = &rects2[0];
        let mut dims2 = [r2.width, r2.height];
        dims2.sort_by(|a, b| a.total_cmp(b));
        assert!(
            (dims2[0] - 16.0).abs() < 1.5 && (dims2[1] - 60.0).abs() < 1.5,
            "rotated 30deg dims mismatch: {dims2:?}"
        );
        assert!((r2.center[0] - 80.0).abs() < 1.0);
        assert!((r2.center[1] - 60.0).abs() < 1.0);
    }

    #[test]
    fn test_extract_min_area_rects_degenerate_and_max_candidates() {
        // Single pixel, 2-pixel diagonal (8-connected), and horizontal line.
        let (w, h) = (30usize, 20usize);
        let mut mask = vec![0u8; w * h];
        mask[1 * w + 1] = 1; // 1-point component
        mask[5 * w + 5] = 1;
        mask[6 * w + 6] = 1; // 8-connected 2-point diagonal component
        for x in 10..=20 {
            mask[12 * w + x] = 1; // collinear horizontal line of length 10
        }

        let rects = extract_min_area_rects(&mask, w, h, 10);
        assert_eq!(rects.len(), 3);
        assert_eq!(rects[0].short_side, 0.0);
        assert_eq!(rects[0].center, [1.0, 1.0]);
        assert_eq!(rects[1].short_side, 0.0);
        assert!((rects[1].width - std::f32::consts::SQRT_2).abs() < 1e-4);
        assert_eq!(rects[2].short_side, 0.0);
        assert!((rects[2].width - 10.0).abs() < 1e-4);

        // Respect max_candidates limit.
        let limited = extract_min_area_rects(&mask, w, h, 2);
        assert_eq!(limited.len(), 2);
    }

    #[test]
    fn test_unclip_min_area_rect() {
        // 60 x 20 axis-aligned box with unclip_ratio = 1.6:
        // area = 1200, perimeter = 160, distance = 1200 * 1.6 / 160 = 12.0
        // expanded dimensions = (60 + 24) x (20 + 24) = 84 x 44, short_side = 44.
        let rect = MinAreaRect {
            points: [[70.0, 70.0], [130.0, 70.0], [130.0, 90.0], [70.0, 90.0]],
            short_side: 20.0,
            width: 60.0,
            height: 20.0,
            center: [100.0, 80.0],
            axes: [[1.0, 0.0], [0.0, 1.0]],
        };
        let (pts, sside) = unclip_min_area_rect(&rect, 1.6);
        assert!((sside - 44.0).abs() < 1e-4);
        assert_eq!(pts[0], [58.0, 58.0]);
        assert_eq!(pts[1], [142.0, 58.0]);
        assert_eq!(pts[2], [142.0, 102.0]);
        assert_eq!(pts[3], [58.0, 102.0]);

        // Zero-perimeter degenerate box must not divide by zero or produce NaN.
        let deg = MinAreaRect {
            points: [[5.0, 5.0]; 4],
            short_side: 0.0,
            width: 0.0,
            height: 0.0,
            center: [5.0, 5.0],
            axes: [[1.0, 0.0], [0.0, 1.0]],
        };
        let (d_pts, d_sside) = unclip_min_area_rect(&deg, 1.6);
        assert_eq!(d_sside, 0.0);
        assert_eq!(d_pts, deg.points);
    }

    #[test]
    fn test_box_score_fast_and_degenerate_inputs() {
        let (w, h) = (20usize, 20usize);
        let mut pred = vec![0.1f32; w * h];
        for y in 4..=8 {
            for x in 3..=10 {
                pred[y * w + x] = 0.9;
            }
        }
        let quad = [[3.0, 4.0], [10.0, 4.0], [10.0, 8.0], [3.0, 8.0]];
        let score = box_score_fast(&pred, w, h, &quad);
        assert!((score - 0.9).abs() < 1e-5, "expected 0.9, got {score}");

        // Out-of-bounds adversarial quad finishes quickly and does not panic.
        let huge = [
            [-1e9f32, 4.0],
            [1e9f32, 4.0],
            [1e9f32, 8.0],
            [-1e9f32, 8.0],
        ];
        let huge_score = box_score_fast(&pred, w, h, &huge);
        assert!(huge_score.is_finite() && huge_score > 0.0);

        // NaN quad returns 0.0 cleanly.
        let nan_q = [[f32::NAN, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]];
        assert_eq!(box_score_fast(&pred, w, h, &nan_q), 0.0);
    }

    #[test]
    fn test_order_points_clockwise() {
        // Shuffled rectangle corners
        let pts = [[40.0, 30.0], [10.0, 5.0], [10.0, 30.0], [40.0, 5.0]];
        assert_eq!(
            order_points_clockwise(pts),
            [[10.0, 5.0], [40.0, 5.0], [40.0, 30.0], [10.0, 30.0]]
        );

        // Rotated diamond
        let diamond = [[10.0, 20.0], [20.0, 10.0], [0.0, 10.0], [10.0, 0.0]];
        let ordered = order_points_clockwise(diamond);
        assert_eq!(
            ordered,
            [[10.0, 0.0], [20.0, 10.0], [10.0, 20.0], [0.0, 10.0]]
        );
    }
}
