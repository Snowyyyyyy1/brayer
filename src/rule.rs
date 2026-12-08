//! Vector path accumulator and thin-rectangle midline detector for PDF underline/strikeout rules.

use crate::device::PathCmd;
use crate::geom::{self, Point, Rect};
use crate::interp::Matrix;

/// A line a rectangle drew at some point of the page's text: the glyphs before number `at`
/// have been shown by then
pub struct Rule {
    pub at: usize,
    pub from: Point,
    pub to: Point,
}

/// Accumulated PDF vector path with redundant move/zero-length-line compaction.
/// Each command records whether a `closepath` operator closed the subpath at that segment.
#[derive(Default, Clone)]
pub struct Path {
    cmds: Vec<(PathCmd, bool)>,
    current: Point,
    begin: Point,
}

impl Path {
    pub fn is_empty(&self) -> bool {
        self.cmds.is_empty()
    }

    pub fn cmds(&self) -> &[(PathCmd, bool)] {
        &self.cmds
    }

    pub fn move_to(&mut self, x: f32, y: f32) {
        if let Some((PathCmd::Move(at), false)) = self.cmds.last_mut() {
            *at = (x, y);
        } else {
            self.cmds.push((PathCmd::Move((x, y)), false));
        }
        self.current = (x, y);
        self.begin = self.current;
    }

    pub fn line_to(&mut self, x: f32, y: f32) {
        let after_move = matches!(self.cmds.last(), Some((PathCmd::Move(_), false)));
        if self.cmds.is_empty() || (!after_move && self.current == (x, y)) {
            return;
        }
        self.cmds.push((PathCmd::Line((x, y)), false));
        self.current = (x, y);
    }

    pub fn curve_to(&mut self, first: Point, second: Point, end: Point) {
        self.cmds.push((PathCmd::Curve([first, second, end]), false));
        self.current = end;
    }

    /// The pen, for the curves that start where it is (`v`)
    pub fn pen(&self) -> Point {
        self.current
    }

    /// Computes the axis-aligned bounding box of all path vertices (including Bezier controls) after `ctm`.
    pub fn bound(&self, ctm: &Matrix) -> Rect {
        let at = |p: Point| geom::point(p, ctm);
        let mut rect = geom::EMPTY;
        let mut first = true;
        // a move counts only when something is drawn after it
        let mut trailing: Option<Point> = None;
        let add = |rect: &mut Rect, first: &mut bool, trailing: &mut Option<Point>, points: &[Point]| {
            for (i, p) in points.iter().enumerate() {
                if i == 0 && *first {
                    *rect = [p.0, p.1, p.0, p.1];
                    *first = false;
                } else {
                    *rect = [rect[0].min(p.0), rect[1].min(p.1), rect[2].max(p.0), rect[3].max(p.1)];
                }
            }
            if let Some(m) = trailing.take() {
                *rect = [rect[0].min(m.0), rect[1].min(m.1), rect[2].max(m.0), rect[3].max(m.1)];
            }
        };
        for (cmd, _) in &self.cmds {
            match *cmd {
                PathCmd::Move(p) => trailing = Some(at(p)),
                PathCmd::Line(p) => add(&mut rect, &mut first, &mut trailing, &[at(p)]),
                PathCmd::Curve(points) => add(&mut rect, &mut first, &mut trailing, &points.map(at)),
                PathCmd::Rect(a, b) => {
                    trailing = Some(at(a));
                    for p in [(b.0, a.1), b, (a.0, b.1)] {
                        add(&mut rect, &mut first, &mut trailing, &[at(p)]);
                    }
                }
            }
        }
        rect
    }

    pub fn close(&mut self) {
        match self.cmds.last_mut() {
            Some((PathCmd::Rect(..), _)) | Some((_, true)) | None => {}
            Some((_, closed)) => {
                *closed = true;
                self.current = self.begin;
            }
        }
    }

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32) {
        if let Some((PathCmd::Move(_), false)) = self.cmds.last() {
            self.cmds.pop();
        }
        self.cmds.push((PathCmd::Rect((x, y), (x + w, y + h)), false));
        self.current = self.begin;
    }

    /// When the path forms a single rectangle under `ctm`, returns the midline connecting the
    /// midpoints of its opposite short edges.
    pub fn rule(&self, ctm: &Matrix) -> Option<(Point, Point)> {
        let mut corners = [(0.0f32, 0.0f32); 4];
        let mut count = 0;
        let mut fail = false;
        let stash = |corners: &mut [Point; 4], count: &mut usize, fail: &mut bool, p: Point| {
            if *count > 3 {
                *fail = true;
            } else {
                corners[*count] = p;
                *count += 1;
            }
        };
        let close = |corners: &mut [Point; 4], count: &mut usize, fail: &mut bool| {
            if *fail {
                return;
            }
            if *count == 3 {
                let first = corners[0];
                stash(corners, count, fail, first);
            }
            if *count != 4 {
                *fail = true;
            }
        };
        macro_rules! move_to {
            ($p:expr) => {
                if !fail {
                    if count != 0 {
                        fail = true;
                    } else {
                        stash(&mut corners, &mut count, &mut fail, $p);
                    }
                }
            };
        }
        macro_rules! line_to {
            ($p:expr) => {
                if !fail && !(count == 4 && corners[0].0 == $p.0 && corners[1].1 == $p.1) {
                    stash(&mut corners, &mut count, &mut fail, $p);
                }
            };
        }
        for (cmd, closed) in &self.cmds {
            match *cmd {
                PathCmd::Move(p) => move_to!(p),
                PathCmd::Line(p) => line_to!(p),
                PathCmd::Curve(_) => fail = true,
                PathCmd::Rect(a, b) => {
                    move_to!(a);
                    line_to!((b.0, a.1));
                    line_to!(b);
                    line_to!((a.0, b.1));
                    close(&mut corners, &mut count, &mut fail);
                }
            }
            if *closed && !matches!(cmd, PathCmd::Rect(..)) {
                close(&mut corners, &mut count, &mut fail);
            }
        }
        if fail {
            return None;
        }
        if count == 2 {
            let (first, second) = (corners[0], corners[1]);
            stash(&mut corners, &mut count, &mut fail, second);
            stash(&mut corners, &mut count, &mut fail, first);
        }
        for corner in &mut corners {
            *corner = geom::point(*corner, ctm);
        }
        // the corners run around the rectangle; make 0-1 the long side
        let side = |corners: &[Point; 4], to: usize| (corners[to].0 - corners[0].0, corners[to].1 - corners[0].1);
        loop {
            let (d01x, d01y) = side(&corners, 1);
            let (d03x, d03y) = side(&corners, 3);
            if d01x * d01x + d01y * d01y < d03x * d03x + d03y * d03y {
                corners.swap(1, 3);
            } else {
                break;
            }
        }
        let (d01x, d01y) = side(&corners, 1);
        let (d32x, d32y) = (corners[2].0 - corners[3].0, corners[2].1 - corners[3].1);
        if !feq(d32x, d01x) || !feq(d32y, d01y) {
            return None;
        }
        let middle = |a: Point, b: Point| ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
        Some((middle(corners[0], corners[3]), middle(corners[1], corners[2])))
    }
}

/// MuPDF's `feq`: within 0.00001, compared in double precision
pub fn feq(a: f32, b: f32) -> bool {
    f64::from((a - b).abs()) < 0.00001
}
