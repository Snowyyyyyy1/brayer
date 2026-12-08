//! MuPDF's rectangles (source/fitz/geometry.c, 1.25.2): single precision, and an infinite one
//! that every intersection leaves alone.

pub type Rect = [f32; 4];
pub type Point = (f32, f32);

/// `fz_infinite_rect` and `fz_empty_rect`
pub const INFINITE: Rect = [-2147483648.0, -2147483648.0, 2147483520.0, 2147483520.0];
pub const EMPTY: Rect = [2147483520.0, 2147483520.0, -2147483648.0, -2147483648.0];

pub fn is_empty(r: Rect) -> bool {
    r[0] >= r[2] || r[1] >= r[3]
}

pub fn union(a: Rect, b: Rect) -> Rect {
    if is_empty(a) {
        return b;
    }
    if is_empty(b) {
        return a;
    }
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

/// `fz_intersect_rect`: no check for empty ones, so what comes out may be upside down
pub fn intersect(a: Rect, b: Rect) -> Rect {
    if b == INFINITE {
        return a;
    }
    if a == INFINITE {
        return b;
    }
    [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])]
}

/// `fz_transform_point`; the matrix is `[a, b, c, d, e, f]`
pub fn point(p: Point, m: &[f32; 6]) -> Point {
    (p.0 * m[0] + p.1 * m[2] + m[4], p.0 * m[1] + p.1 * m[3] + m[5])
}

/// `fz_transform_rect`
pub fn transform(mut r: Rect, m: &[f32; 6]) -> Rect {
    if r == INFINITE {
        return r;
    }
    let at = |x: f32, y: f32| point((x, y), m);
    if m[1].abs() < f32::EPSILON && m[2].abs() < f32::EPSILON {
        if m[0] < 0.0 {
            r.swap(0, 2);
        }
        if m[3] < 0.0 {
            r.swap(1, 3);
        }
        let (s, t) = (at(r[0], r[1]), at(r[2], r[3]));
        return [s.0, s.1, t.0, t.1];
    }
    if m[0].abs() < f32::EPSILON && m[3].abs() < f32::EPSILON {
        if m[1] < 0.0 {
            r.swap(0, 2);
        }
        if m[2] < 0.0 {
            r.swap(1, 3);
        }
        let (s, t) = (at(r[0], r[1]), at(r[2], r[3]));
        return [s.0, s.1, t.0, t.1];
    }
    let invalid = r[0] > r[2] || r[1] > r[3];
    let corners = [at(r[0], r[1]), at(r[0], r[3]), at(r[2], r[3]), at(r[2], r[1])];
    let xs = corners.map(|p| p.0);
    let ys = corners.map(|p| p.1);
    let mut out = [
        xs.into_iter().fold(f32::INFINITY, f32::min),
        ys.into_iter().fold(f32::INFINITY, f32::min),
        xs.into_iter().fold(f32::NEG_INFINITY, f32::max),
        ys.into_iter().fold(f32::NEG_INFINITY, f32::max),
    ];
    if invalid {
        out.swap(0, 2);
        out.swap(1, 3);
    }
    out
}
