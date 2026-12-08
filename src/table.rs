//! [INPUT]: depends on crate::draw::{DrawItem, Drawing} and crate::geom::{Point, Rect}
//! [OUTPUT]: provides find_table_cells() for ruling-line table cell detection
//! [POS]: ruling-line table cell detector replacing PyMuPDF page.find_tables() (lines strategy, no chars)
//! [PROTOCOL]: Update this header on change, then check ../README.md

use std::collections::HashMap;

use crate::draw::{DrawItem, Drawing};
use crate::geom::{Point, Rect};

// --- Constants (matching PyMuPDF table.py / pdfplumber defaults) ---

const SNAP_TOL: f32 = 3.0;
const JOIN_TOL: f32 = 3.0;
const EDGE_MIN_LENGTH: f32 = 3.0;
const INTERSECTION_TOL: f32 = 3.0;
const MIN_ROWS: usize = 2;

const CLUSTER_TOL: f32 = 3.0;
const LINE_AXIS_TOL: f32 = 3.0;
const THIN_RECT_TOL: f32 = 3.0;
const SUBPATH_EPS: f32 = 1e-2;
const CELL_MIN_SIZE: f32 = 1.0;
const ROW_Y_TOL: f32 = 1.0;
const MAX_CLUSTERS: usize = 4096;
const MAX_RAW_EDGES: usize = 16_384;
const MAX_INTERSECTIONS: usize = 65_536;

// --- Public API ---

/// Detects ruling-line tables on a page and returns all non-empty cell rectangles from tables
/// having at least 2 rows and 2 columns (matching `text_engine.py`'s usage of `page.find_tables()`
/// with `make_chars = _no_chars`).
pub fn find_table_cells(
    drawings: &[Drawing],
    page_rect: Rect,
    has_text: &dyn Fn(Rect) -> bool,
) -> Vec<Rect> {
    if drawings.is_empty() || !is_finite_rect(page_rect) {
        return Vec::new();
    }
    let page_rect = normalize_rect(page_rect);
    let page_area = (page_rect[2] - page_rect[0]) * (page_rect[3] - page_rect[1]);
    if page_area <= 0.0 {
        return Vec::new();
    }

    // Step 1: Extract edges from all non-clip drawings (clipped to page_rect), plus inject the
    // 4 outer border edges of each connected graphic cluster containing text (matching
    // PyMuPDF table.py make_edges + clean_graphics).
    let mut raw_h = Vec::new();
    let mut raw_v = Vec::new();
    for drawing in drawings {
        if raw_h.len() + raw_v.len() >= MAX_RAW_EDGES {
            break;
        }
        if drawing.kind == "clip" || drawing.items.is_empty() {
            continue;
        }
        extract_drawing_edges(drawing, page_rect, &mut raw_h, &mut raw_v);
    }
    for cluster in cluster_drawings(drawings, page_rect) {
        if raw_h.len() + raw_v.len() >= MAX_RAW_EDGES {
            break;
        }
        if has_text(cluster.bbox) {
            extract_rect_edges(cluster.bbox, page_rect, &mut raw_h, &mut raw_v);
        }
    }
    if raw_h.is_empty() || raw_v.is_empty() {
        return Vec::new();
    }

    // Steps 2 & 3: Snap parallel edges, join collinear segments, and drop short edges.
    let (num_y_groups, h_edges) = snap_and_join_edges(raw_h);
    let (num_x_groups, v_edges) = snap_and_join_edges(raw_v);
    if h_edges.is_empty() || v_edges.is_empty() {
        return Vec::new();
    }

    // Step 4: Locate all H/V intersections within INTERSECTION_TOL inside page_rect.
    let intersections = edges_to_intersections(&v_edges, &h_edges, page_rect);
    if intersections.len() < 4 {
        return Vec::new();
    }

    // Step 5: Form minimal atomic cells from intersections.
    let cells = intersections_to_cells(&intersections, num_x_groups, num_y_groups);
    if cells.len() < MIN_ROWS {
        return Vec::new();
    }

    // Step 6: Group corner-connected cells into tables and filter by >= 2 cols, >= 2 rows, and text.
    cells_to_tables(cells, has_text)
}

// --- Internal Types ---

struct GraphicCluster {
    bbox: Rect,
}

#[derive(Clone, Copy, Debug)]
struct RawEdge {
    coord: f32,
    start: f32,
    end: f32,
}

#[derive(Clone, Copy, Debug)]
struct SnappedEdge {
    group: usize,
    coord: f32,
    start: f32,
    end: f32,
}

struct Intersection {
    x_group: usize,
    y_group: usize,
    x: f32,
    y: f32,
    v_edges: Vec<usize>,
    h_edges: Vec<usize>,
}

struct SubpathTracker {
    close_path: bool,
    start: Option<Point>,
    end: Option<Point>,
    segs: usize,
}

impl SubpathTracker {
    fn new(close_path: bool) -> Self {
        Self { close_path, start: None, end: None, segs: 0 }
    }

    fn flush(&mut self, page_rect: Rect, raw_h: &mut Vec<RawEdge>, raw_v: &mut Vec<RawEdge>) {
        if self.close_path && self.segs >= 2 {
            if let (Some(s), Some(e)) = (self.start, self.end) {
                if !points_close(s, e, SUBPATH_EPS) {
                    extract_line_edge(e, s, page_rect, raw_h, raw_v);
                }
            }
        }
        self.start = None;
        self.end = None;
        self.segs = 0;
    }

    fn advance(&mut self, p0: Point, p1: Point, page_rect: Rect, raw_h: &mut Vec<RawEdge>, raw_v: &mut Vec<RawEdge>) {
        if let Some(prev) = self.end {
            if !points_close(prev, p0, SUBPATH_EPS) {
                self.flush(page_rect, raw_h, raw_v);
            }
        }
        if self.start.is_none() {
            self.start = Some(p0);
        }
        self.end = Some(p1);
        self.segs += 1;
    }
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(len: usize) -> Self {
        Self { parent: (0..len).collect(), rank: vec![0; len] }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] = self.rank[ra].saturating_add(1);
        }
    }
}

// --- Step 1: Graphic Box Clustering & Edge Extraction ---

fn cluster_drawings(drawings: &[Drawing], page_rect: Rect) -> Vec<GraphicCluster> {
    let mut clusters: Vec<GraphicCluster> = Vec::new();
    for drawing in drawings {
        if clusters.len() >= MAX_CLUSTERS {
            break;
        }
        if drawing.kind == "clip" || drawing.items.is_empty() {
            continue;
        }
        let Some(bbox) = drawing_bbox(drawing) else { continue };
        if !rects_close(bbox, page_rect, 0.0) {
            continue;
        }
        clusters.push(GraphicCluster { bbox });
    }

    // Iterative union of overlapping or nearby graphic bounding boxes within CLUSTER_TOL.
    loop {
        clusters.sort_by(|a, b| {
            a.bbox[0].total_cmp(&b.bbox[0]).then_with(|| a.bbox[1].total_cmp(&b.bbox[1]))
        });
        let n = clusters.len();
        let mut alive = vec![true; n];
        let mut changed = false;

        for i in 0..n {
            if !alive[i] {
                continue;
            }
            for j in (i + 1)..n {
                if !alive[j] {
                    continue;
                }
                if clusters[j].bbox[0] > clusters[i].bbox[2] + CLUSTER_TOL {
                    break;
                }
                if rects_close(clusters[i].bbox, clusters[j].bbox, CLUSTER_TOL) {
                    clusters[i].bbox = rect_union(clusters[i].bbox, clusters[j].bbox);
                    alive[j] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
        clusters = clusters.into_iter().zip(alive).filter_map(|(c, ok)| ok.then_some(c)).collect();
    }
    clusters
}

fn extract_drawing_edges(drawing: &Drawing, page_rect: Rect, raw_h: &mut Vec<RawEdge>, raw_v: &mut Vec<RawEdge>) {
    let mut subpath = SubpathTracker::new(drawing.close_path == Some(true));
    for item in &drawing.items {
        if raw_h.len() + raw_v.len() >= MAX_RAW_EDGES {
            return;
        }
        match *item {
            DrawItem::Line(p0, p1) if is_finite_point(p0) && is_finite_point(p1) => {
                subpath.advance(p0, p1, page_rect, raw_h, raw_v);
                extract_line_edge(p0, p1, page_rect, raw_h, raw_v);
            }
            DrawItem::Curve(p0, _, _, p3) if is_finite_point(p0) && is_finite_point(p3) => {
                subpath.advance(p0, p3, page_rect, raw_h, raw_v);
            }
            DrawItem::Rect(rect) => {
                subpath.flush(page_rect, raw_h, raw_v);
                extract_rect_edges(rect, page_rect, raw_h, raw_v);
            }
            DrawItem::Quad(quad) => {
                subpath.flush(page_rect, raw_h, raw_v);
                extract_quad_edges(quad, page_rect, raw_h, raw_v);
            }
            DrawItem::Line(_, _) | DrawItem::Curve(_, _, _, _) => subpath.flush(page_rect, raw_h, raw_v),
        }
    }
    subpath.flush(page_rect, raw_h, raw_v);
}

fn extract_line_edge(p0: Point, p1: Point, clip: Rect, raw_h: &mut Vec<RawEdge>, raw_v: &mut Vec<RawEdge>) {
    if !is_finite_point(p0) || !is_finite_point(p1) {
        return;
    }
    let (dx, dy) = ((p1.0 - p0.0).abs(), (p1.1 - p0.1).abs());
    if dx > LINE_AXIS_TOL && dy > LINE_AXIS_TOL {
        return;
    }
    let x0 = p0.0.min(p1.0);
    let x1 = p0.0.max(p1.0);
    let y0 = p0.1.min(p1.1);
    let y1 = p0.1.max(p1.1);
    if x0 > clip[2] || x1 < clip[0] || y0 > clip[3] || y1 < clip[1] {
        return;
    }
    let cx0 = x0.max(clip[0]);
    let cx1 = x1.min(clip[2]);
    let cy0 = y0.max(clip[1]);
    let cy1 = y1.min(clip[3]);
    let (cw, ch) = (cx1 - cx0, cy1 - cy0);
    if cw <= 1e-4 && ch <= 1e-4 {
        return;
    }
    if ch <= LINE_AXIS_TOL && cw >= ch {
        raw_h.push(RawEdge { coord: 0.5 * (cy0 + cy1), start: cx0, end: cx1 });
    } else if cw <= LINE_AXIS_TOL {
        raw_v.push(RawEdge { coord: 0.5 * (cx0 + cx1), start: cy0, end: cy1 });
    }
}

fn extract_rect_edges(rect: Rect, clip: Rect, raw_h: &mut Vec<RawEdge>, raw_v: &mut Vec<RawEdge>) {
    if !is_finite_rect(rect) {
        return;
    }
    let [x0, y0, x1, y1] = normalize_rect(rect);
    let (w, h) = (x1 - x0, y1 - y0);
    if h <= THIN_RECT_TOL && h < w {
        let ym = 0.5 * (y0 + y1);
        extract_line_edge((x0, ym), (x1, ym), clip, raw_h, raw_v);
    } else if w <= THIN_RECT_TOL && w < h {
        let xm = 0.5 * (x0 + x1);
        extract_line_edge((xm, y0), (xm, y1), clip, raw_h, raw_v);
    } else if w >= EDGE_MIN_LENGTH && h >= EDGE_MIN_LENGTH {
        extract_line_edge((x0, y0), (x1, y0), clip, raw_h, raw_v);
        extract_line_edge((x0, y1), (x1, y1), clip, raw_h, raw_v);
        extract_line_edge((x0, y0), (x0, y1), clip, raw_h, raw_v);
        extract_line_edge((x1, y0), (x1, y1), clip, raw_h, raw_v);
    }
}

fn extract_quad_edges(quad: [Point; 4], clip: Rect, raw_h: &mut Vec<RawEdge>, raw_v: &mut Vec<RawEdge>) {
    if !quad.iter().all(|&p| is_finite_point(p)) {
        return;
    }
    for i in 0..4 {
        extract_line_edge(quad[i], quad[(i + 1) % 4], clip, raw_h, raw_v);
    }
}

// --- Steps 2 & 3: Snap Parallel Edges & Join Collinear Segments ---

/// Clusters edges whose primary coordinate is within `SNAP_TOL`, snaps each cluster to its mean,
/// merges nearby intervals within `JOIN_TOL`, and filters out segments shorter than `EDGE_MIN_LENGTH`.
fn snap_and_join_edges(mut edges: Vec<RawEdge>) -> (usize, Vec<SnappedEdge>) {
    if edges.is_empty() {
        return (0, Vec::new());
    }
    edges.sort_by(|a, b| {
        a.coord
            .total_cmp(&b.coord)
            .then_with(|| a.start.total_cmp(&b.start))
            .then_with(|| a.end.total_cmp(&b.end))
    });

    let mut result = Vec::new();
    let mut group_id = 0usize;
    let mut cluster_start = 0usize;

    while cluster_start < edges.len() {
        let mut cluster_end = cluster_start + 1;
        // Anchor-bounded clustering prevents single-linkage drift where a cluster of nearby
        // icon strokes (e.g. a warning triangle) chains into a table border and shifts it by 6-10pt.
        while cluster_end < edges.len()
            && edges[cluster_end].coord - edges[cluster_start].coord <= SNAP_TOL
        {
            cluster_end += 1;
        }

        let slice = &edges[cluster_start..cluster_end];
        let coord = if slice[0].coord == slice[slice.len() - 1].coord {
            slice[0].coord
        } else {
            let sum: f64 = slice.iter().map(|e| e.coord as f64).sum();
            (sum / slice.len() as f64) as f32
        };

        let mut intervals: Vec<(f32, f32)> = slice.iter().map(|e| (e.start, e.end)).collect();
        intervals.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

        let mut emitted = false;
        let (mut cur_s, mut cur_e) = intervals[0];
        let mut push_edge = |s: f32, e: f32| {
            if e - s >= EDGE_MIN_LENGTH {
                result.push(SnappedEdge { group: group_id, coord, start: s, end: e });
                emitted = true;
            }
        };

        for &(s, e) in &intervals[1..] {
            if s <= cur_e + JOIN_TOL {
                cur_e = cur_e.max(e);
            } else {
                push_edge(cur_s, cur_e);
                cur_s = s;
                cur_e = e;
            }
        }
        push_edge(cur_s, cur_e);

        if emitted {
            group_id += 1;
        }
        cluster_start = cluster_end;
    }
    (group_id, result)
}

// --- Step 4: Find H/V Intersections ---

fn edges_to_intersections(v_edges: &[SnappedEdge], h_edges: &[SnappedEdge], page_rect: Rect) -> Vec<Intersection> {
    let mut by_grid: HashMap<(usize, usize), usize> = HashMap::new();
    let mut intersections: Vec<Intersection> = Vec::new();

    'outer: for (v_idx, v) in v_edges.iter().enumerate() {
        if v.coord < page_rect[0] - INTERSECTION_TOL || v.coord > page_rect[2] + INTERSECTION_TOL {
            continue;
        }
        let lo = h_edges.partition_point(|h| h.coord + INTERSECTION_TOL < v.start);
        for (offset, h) in h_edges[lo..].iter().enumerate() {
            if h.coord - INTERSECTION_TOL > v.end {
                break;
            }
            if h.coord < page_rect[1] - INTERSECTION_TOL || h.coord > page_rect[3] + INTERSECTION_TOL {
                continue;
            }
            if h.start <= v.coord + INTERSECTION_TOL && v.coord - INTERSECTION_TOL <= h.end {
                let h_idx = lo + offset;
                let key = (v.group, h.group);
                if let Some(&pt_idx) = by_grid.get(&key) {
                    let pt = &mut intersections[pt_idx];
                    if !pt.v_edges.contains(&v_idx) {
                        pt.v_edges.push(v_idx);
                    }
                    if !pt.h_edges.contains(&h_idx) {
                        pt.h_edges.push(h_idx);
                    }
                } else {
                    if intersections.len() >= MAX_INTERSECTIONS {
                        break 'outer;
                    }
                    by_grid.insert(key, intersections.len());
                    intersections.push(Intersection {
                        x_group: v.group,
                        y_group: h.group,
                        x: v.coord,
                        y: h.coord,
                        v_edges: vec![v_idx],
                        h_edges: vec![h_idx],
                    });
                }
            }
        }
    }

    intersections.sort_by_key(|pt| (pt.x_group, pt.y_group));
    intersections
}

// --- Step 5: Form Atomic Cells ---

fn intersections_to_cells(
    points: &[Intersection],
    num_x_groups: usize,
    num_y_groups: usize,
) -> Vec<Rect> {
    let mut grid: HashMap<(usize, usize), usize> = HashMap::with_capacity(points.len());
    let mut by_col: Vec<Vec<usize>> = vec![Vec::new(); num_x_groups];
    let mut by_row: Vec<Vec<usize>> = vec![Vec::new(); num_y_groups];

    // `points` is sorted by (x_group, y_group), keeping `by_col` sorted by y_group
    // and `by_row` sorted by x_group.
    for (idx, pt) in points.iter().enumerate() {
        grid.insert((pt.x_group, pt.y_group), idx);
        by_col[pt.x_group].push(idx);
        by_row[pt.y_group].push(idx);
    }

    let mut cells = Vec::new();
    for p0 in points {
        let col = &by_col[p0.x_group];
        let below = &col[col.partition_point(|&i| points[i].y_group <= p0.y_group)..];
        let row = &by_row[p0.y_group];
        let right = &row[row.partition_point(|&i| points[i].x_group <= p0.x_group)..];
        if below.is_empty() || right.is_empty() {
            continue;
        }

        'find_cell: for &b_idx in below {
            let p2 = &points[b_idx];
            if p2.y - p0.y < CELL_MIN_SIZE || !shares_edge(&p0.v_edges, &p2.v_edges) {
                continue;
            }
            for &r_idx in right {
                let p1 = &points[r_idx];
                if p1.x - p0.x < CELL_MIN_SIZE || !shares_edge(&p0.h_edges, &p1.h_edges) {
                    continue;
                }
                if let Some(&br_idx) = grid.get(&(p1.x_group, p2.y_group)) {
                    let p3 = &points[br_idx];
                    if shares_edge(&p1.v_edges, &p3.v_edges)
                        && shares_edge(&p2.h_edges, &p3.h_edges)
                    {
                        cells.push([p0.x, p0.y, p3.x, p3.y]);
                        break 'find_cell;
                    }
                }
            }
        }
    }
    cells
}

fn shares_edge(a: &[usize], b: &[usize]) -> bool {
    a.iter().any(|edge| b.contains(edge))
}

// --- Step 6: Corner-Connected Table Components & Col/Row/Text Filtering ---

fn cells_to_tables(cells: Vec<Rect>, has_text: &dyn Fn(Rect) -> bool) -> Vec<Rect> {
    let n = cells.len();
    let mut uf = UnionFind::new(n);
    // Group cells that share at least one exact corner (matches PyMuPDF table.py cells_to_tables).
    let mut by_corner: HashMap<(u32, u32), usize> = HashMap::with_capacity(n * 4);
    for (idx, c) in cells.iter().enumerate() {
        let corners = [
            (c[0].to_bits(), c[1].to_bits()),
            (c[0].to_bits(), c[3].to_bits()),
            (c[2].to_bits(), c[1].to_bits()),
            (c[2].to_bits(), c[3].to_bits()),
        ];
        for corner in corners {
            if let Some(&prev) = by_corner.get(&corner) {
                uf.union(prev, idx);
            } else {
                by_corner.insert(corner, idx);
            }
        }
    }

    let mut components: HashMap<usize, Vec<Rect>> = HashMap::new();
    for (idx, cell) in cells.into_iter().enumerate() {
        components.entry(uf.find(idx)).or_default().push(cell);
    }

    let mut out = Vec::new();
    for comp in components.into_values() {
        if comp.len() < MIN_ROWS {
            continue;
        }
        let mut x0s = std::collections::HashSet::new();
        let mut x1s = std::collections::HashSet::new();
        let mut bbox = comp[0];
        for &c in &comp {
            x0s.insert(c[0].to_bits());
            x1s.insert(c[2].to_bits());
            bbox = rect_union(bbox, c);
        }
        // PyMuPDF cells_to_tables rejects 1-column or text-less tables; text_engine rejects 1-row tables.
        if x0s.len() < 2 || x1s.len() < 2 || count_distinct_rows(&comp) < MIN_ROWS || !has_text(bbox) {
            continue;
        }
        out.extend(comp);
    }
    out.sort_by(|a, b| a[1].total_cmp(&b[1]).then_with(|| a[0].total_cmp(&b[0])));
    out
}

fn count_distinct_rows(cells: &[Rect]) -> usize {
    let mut ys: Vec<f32> = cells.iter().map(|c| c[1]).collect();
    ys.sort_by(|a, b| a.total_cmp(b));

    let mut rows = 0usize;
    let mut last_y: Option<f32> = None;
    for y in ys {
        if last_y.is_none_or(|prev| y - prev > ROW_Y_TOL) {
            rows += 1;
        }
        last_y = Some(y);
    }
    rows
}

// --- Geometry Helpers ---

fn is_finite_point(p: Point) -> bool { p.0.is_finite() && p.1.is_finite() }

fn is_finite_rect(r: Rect) -> bool {
    r[0].is_finite() && r[1].is_finite() && r[2].is_finite() && r[3].is_finite()
}

fn normalize_rect(r: Rect) -> Rect {
    [r[0].min(r[2]), r[1].min(r[3]), r[0].max(r[2]), r[1].max(r[3])]
}

fn points_close(a: Point, b: Point, tol: f32) -> bool {
    (a.0 - b.0).abs() <= tol && (a.1 - b.1).abs() <= tol
}

/// Inclusive bbox overlap check within `tol` (handles zero-width and zero-height line bboxes).
fn rects_close(a: Rect, b: Rect, tol: f32) -> bool {
    a[0] <= b[2] + tol && b[0] <= a[2] + tol && a[1] <= b[3] + tol && b[1] <= a[3] + tol
}

fn rect_union(a: Rect, b: Rect) -> Rect {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

fn drawing_bbox(drawing: &Drawing) -> Option<Rect> {
    if is_finite_rect(drawing.rect)
        && drawing.rect[0] <= drawing.rect[2]
        && drawing.rect[1] <= drawing.rect[3]
    {
        return Some(drawing.rect);
    }
    let mut bounds: Option<Rect> = None;
    let mut include = |p: Point| {
        if is_finite_point(p) {
            let pt_rect = [p.0, p.1, p.0, p.1];
            bounds = Some(bounds.map_or(pt_rect, |b| rect_union(b, pt_rect)));
        }
    };
    for item in &drawing.items {
        match *item {
            DrawItem::Line(p0, p1) => {
                include(p0);
                include(p1);
            }
            DrawItem::Rect(r) if is_finite_rect(r) => {
                let nr = normalize_rect(r);
                include((nr[0], nr[1]));
                include((nr[2], nr[3]));
            }
            DrawItem::Quad(q) => q.into_iter().for_each(&mut include),
            DrawItem::Curve(p0, p1, p2, p3) => [p0, p1, p2, p3].into_iter().for_each(&mut include),
            DrawItem::Rect(_) => {}
        }
    }
    bounds
}

// --- Tests ---

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: Rect = [0.0, 0.0, 612.0, 792.0];

    fn make_drawing(kind: &'static str, rect: Rect, items: Vec<DrawItem>) -> Drawing {
        Drawing {
            kind,
            rect,
            items,
            fill: kind.contains('f').then_some([0.0, 0.0, 0.0]),
            fill_opacity: Some(1.0),
            color: kind.contains('s').then_some([0.0, 0.0, 0.0]),
            stroke_opacity: Some(1.0),
            width: Some(1.0),
            even_odd: None,
            close_path: None,
            line_cap: None,
            line_join: None,
            dashes: None,
            seqno: 0,
        }
    }

    fn line_drawing(p0: Point, p1: Point) -> Drawing {
        make_drawing(
            "s",
            [p0.0.min(p1.0), p0.1.min(p1.1), p0.0.max(p1.0), p0.1.max(p1.1)],
            vec![DrawItem::Line(p0, p1)],
        )
    }

    fn filled_rect_drawing(r: Rect) -> Drawing {
        make_drawing("f", normalize_rect(r), vec![DrawItem::Rect(r)])
    }

    fn grid_lines(xs: &[f32], ys: &[f32]) -> Vec<Drawing> {
        let mut out = Vec::new();
        for &y in ys {
            out.push(line_drawing((xs[0], y), (*xs.last().unwrap(), y)));
        }
        for &x in xs {
            out.push(line_drawing((x, ys[0]), (x, *ys.last().unwrap())));
        }
        out
    }

    fn assert_cells(actual: &[Rect], expected: &[Rect]) {
        assert_eq!(actual.len(), expected.len(), "cell count mismatch: {actual:?}");
        for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            for k in 0..4 {
                assert!(
                    (a[k] - e[k]).abs() <= 0.5,
                    "cell[{idx}][{k}] mismatch: actual={a:?}, expected={e:?}"
                );
            }
        }
    }

    #[test]
    fn ruled_3x3_grid_produces_nine_exact_cells() {
        let (xs, ys) = ([50.0, 150.0, 250.0, 350.0], [100.0, 130.0, 160.0, 190.0]);
        let cells = find_table_cells(&grid_lines(&xs, &ys), PAGE, &|_| true);
        let mut expected = Vec::new();
        for row in 0..3 {
            for col in 0..3 {
                expected.push([xs[col], ys[row], xs[col + 1], ys[row + 1]]);
            }
        }
        assert_cells(&cells, &expected);
    }

    #[test]
    fn thin_filled_rects_word_ppt_table_produces_exact_cells() {
        let half = 0.75_f32 * 0.5;
        let (xs, ys) = ([100.0, 200.0, 300.0], [50.0, 80.0, 110.0]);
        let drawings: Vec<Drawing> = ys
            .iter()
            .map(|&y| filled_rect_drawing([xs[0], y - half, xs[2], y + half]))
            .chain(xs.iter().map(|&x| filled_rect_drawing([x - half, ys[0], x + half, ys[2]])))
            .collect();
        assert_cells(
            &find_table_cells(&drawings, PAGE, &|_| true),
            &[
                [100.0, 50.0, 200.0, 80.0], [200.0, 50.0, 300.0, 80.0],
                [100.0, 80.0, 200.0, 110.0], [200.0, 80.0, 300.0, 110.0],
            ],
        );
    }

    #[test]
    fn graphic_cluster_without_text_is_ignored() {
        let drawings = grid_lines(&[50.0, 150.0, 250.0], &[100.0, 120.0, 140.0]);
        assert!(find_table_cells(&drawings, PAGE, &|_| false).is_empty());
    }

    #[test]
    fn one_row_slide_sidebar_box_is_rejected() {
        let drawings = vec![
            filled_rect_drawing([20.0, 20.0, 160.0, 500.0]),
            filled_rect_drawing([160.0, 20.0, 580.0, 500.0]),
        ];
        assert!(find_table_cells(&drawings, PAGE, &|_| true).is_empty());
    }

    #[test]
    fn collinear_segments_with_2pt_gap_snap_and_join_cleanly() {
        let drawings = vec![
            line_drawing((50.0, 100.0), (148.0, 100.0)), line_drawing((150.0, 101.0), (250.0, 101.0)),
            line_drawing((50.0, 140.0), (148.0, 140.0)), line_drawing((150.0, 140.0), (250.0, 140.0)),
            line_drawing((50.0, 180.0), (148.0, 180.0)), line_drawing((150.0, 180.0), (250.0, 180.0)),
            line_drawing((50.0, 100.0), (50.0, 180.0)),  line_drawing((150.0, 100.0), (150.0, 138.0)),
            line_drawing((150.0, 140.0), (150.0, 180.0)), line_drawing((250.0, 100.0), (250.0, 180.0)),
        ];
        assert_cells(
            &find_table_cells(&drawings, PAGE, &|_| true),
            &[
                [50.0, 100.5, 150.0, 140.0], [150.0, 100.5, 250.0, 140.0],
                [50.0, 140.0, 150.0, 180.0], [150.0, 140.0, 250.0, 180.0],
            ],
        );
    }

    #[test]
    fn merged_cells_colspan_and_rowspan_not_split() {
        // Row 0: colspan=2; Rows 1-2 Col 0: rowspan=2; Rows 1-2 Col 1: two normal cells.
        let drawings = vec![
            line_drawing((50.0, 100.0), (250.0, 100.0)), line_drawing((50.0, 130.0), (250.0, 130.0)),
            line_drawing((150.0, 160.0), (250.0, 160.0)), line_drawing((50.0, 190.0), (250.0, 190.0)),
            line_drawing((50.0, 100.0), (50.0, 190.0)),  line_drawing((150.0, 130.0), (150.0, 190.0)),
            line_drawing((250.0, 100.0), (250.0, 190.0)),
        ];
        assert_cells(
            &find_table_cells(&drawings, PAGE, &|_| true),
            &[
                [50.0, 100.0, 250.0, 130.0], [50.0, 130.0, 150.0, 190.0],
                [150.0, 130.0, 250.0, 160.0], [150.0, 160.0, 250.0, 190.0],
            ],
        );

        // Bottom row merged across 2 upper columns (T-junction on top edge of merged cell).
        let bottom_span = vec![
            line_drawing((50.0, 100.0), (250.0, 100.0)), line_drawing((50.0, 130.0), (250.0, 130.0)),
            line_drawing((50.0, 160.0), (250.0, 160.0)), line_drawing((50.0, 100.0), (50.0, 160.0)),
            line_drawing((150.0, 100.0), (150.0, 130.0)), line_drawing((250.0, 100.0), (250.0, 160.0)),
        ];
        assert_cells(
            &find_table_cells(&bottom_span, PAGE, &|_| true),
            &[[50.0, 100.0, 150.0, 130.0], [150.0, 100.0, 250.0, 130.0], [50.0, 130.0, 250.0, 160.0]],
        );
    }

    #[test]
    fn close_path_and_full_page_background_handled() {
        let mut outer = make_drawing(
            "s",
            [50.0, 100.0, 250.0, 160.0],
            vec![
                DrawItem::Line((50.0, 100.0), (250.0, 100.0)),
                DrawItem::Line((250.0, 100.0), (250.0, 160.0)),
                DrawItem::Line((250.0, 160.0), (50.0, 160.0)),
            ],
        );
        outer.close_path = Some(true);

        let mut drawings = vec![
            filled_rect_drawing(PAGE), // full-page background ignored
            outer,
            line_drawing((50.0, 130.0), (250.0, 130.0)),
            line_drawing((150.0, 100.0), (150.0, 160.0)),
        ];
        // Textless plot below y=400 must remain a separate cluster and be discarded.
        drawings.extend(grid_lines(&[50.0, 150.0, 250.0], &[400.0, 450.0, 500.0]));

        assert_cells(
            &find_table_cells(&drawings, PAGE, &|r| r[1] < 200.0),
            &[
                [50.0, 100.0, 150.0, 130.0], [150.0, 100.0, 250.0, 130.0],
                [50.0, 130.0, 150.0, 160.0], [150.0, 130.0, 250.0, 160.0],
            ],
        );
    }

    #[test]
    fn anchor_bounded_snapping_prevents_icon_stroke_chain_drift() {
        // A table left border at x=56.7 must not be chain-dragged rightward to x=63.6 by a
        // dense cluster of tiny icon vertical strokes spaced 2pt apart below the table.
        let mut drawings = grid_lines(&[56.7, 186.0, 300.0], &[570.0, 590.0, 610.0]);
        for x in [58.5, 60.5, 62.5, 64.5, 66.5, 68.5, 70.5] {
            drawings.push(line_drawing((x, 745.0), (x, 760.0)));
        }
        let cells = find_table_cells(&drawings, PAGE, &|r| r[1] < 650.0);
        assert_eq!(cells.len(), 4);
        assert!(
            (cells[0][0] - 56.7).abs() <= 1.5,
            "left table border drifted via chain snapping: {}",
            cells[0][0]
        );
    }
}
