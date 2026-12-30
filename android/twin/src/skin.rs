//! The surface of a room built by the Scan Tool, as a mesh.
//!
//! `room.ply` has points only, but they are not anywhere: each is where the surface crosses an edge of a fine grid
//! (`scantool/skin.py`), so two of its coordinates are the grid's own. An edge that is crossed has a piece of surface
//! across it, between the four cells about the edge. No side of it is known to be the outer one, and none need be: a mesh is
//! seen from both. Cells are taken together to larger ones first, for the fine ones are finer than the room is known.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use faf_sight::{Shape, Thing};
use glam::Vec3;
use serde_json::Value;

/// The larger cells, m.
const CELL_M: f64 = 0.02;
/// A point's coordinate is on the grid when it is so near a line of it, a share of its step.
const ON: f64 = 0.02;
/// Whose the surface is that no thing claims, as `things.bin` has it.
pub const NOBODY: u32 = 65535;

/// The room's surface: of nobody, or, by `whose`, the number of each point, of the thing it is on; where that says `None` the point
/// is left out.
pub fn of(ply: &Path, whose: Option<&dyn Fn(usize) -> Option<u32>>) -> Result<Vec<Thing>, String> {
    let bytes = std::fs::read(ply).map_err(|e| format!("{}: {e}", ply.display()))?;
    let points = points(&bytes).map_err(|e| format!("{}: {e}", ply.display()))?;
    let told = ply.with_file_name("room.json");
    let text = std::fs::read_to_string(&told).map_err(|e| format!("{}: {e}; it has the grid of {}", told.display(), ply.display()))?;
    let (low, step) = grid(&text).map_err(|e| format!("{}: {e}", told.display()))?;
    let mut by: HashMap<u32, Vec<[f64; 3]>> = HashMap::new();
    for (i, p) in points.into_iter().enumerate() {
        if let Some(n) = whose.map_or(Some(NOBODY), |w| w(i)) {
            by.entry(n).or_default().push(p);
        }
    }
    let mut things: Vec<Thing> = by.into_iter().map(|(number, points)| Thing { number, shape: mesh(&points, low, step) }).collect();
    things.sort_by_key(|t| t.number);
    things.retain(|t| matches!(&t.shape, Shape::Mesh { triangles, .. } if !triangles.is_empty()));
    Ok(things)
}

/// The grid of the points in the frame of `room.ply`: its lowest corner, m, and its step.
fn grid(room: &str) -> Result<([f64; 3], f64), String> {
    let v: Value = serde_json::from_str(room).map_err(|e| e.to_string())?;
    let g = &v["grid"];
    let low: Option<Vec<f64>> = g["low"].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect());
    match (low.as_deref(), g["step"].as_f64()) {
        // the builder has y and z the other way; the points are on the middles of its cells
        (Some(&[x, y, z]), Some(step)) if step > 0.0 => Ok(([x + 0.5 * step, -y - 0.5 * step, -z - 0.5 * step], step)),
        _ => Err("no grid in it".into()),
    }
}

/// The places of a binary PLY's vertices.
pub fn points(b: &[u8]) -> Result<Vec<[f64; 3]>, String> {
    const END: &[u8] = b"end_header\n";
    let end = b.windows(END.len()).take(1 << 16).position(|w| w == END).ok_or("no PLY: its head has no end")?;
    let head = std::str::from_utf8(&b[..end]).map_err(|_| "no PLY: its head is no text")?;
    if !head.contains("format binary_little_endian") {
        return Err("not a binary, little-endian PLY".into());
    }
    let (mut n, mut size, mut at) = (None, 0, [None; 3]);
    for l in head.lines() {
        match l.split_whitespace().collect::<Vec<_>>()[..] {
            ["element", "vertex", k] => n = Some(k.parse::<usize>().map_err(|_| "how many vertices?")?),
            ["element", ..] if n.is_some() => break,
            ["property", kind, name] => {
                let k = ["x", "y", "z"].iter().position(|c| *c == name);
                if let Some(k) = k.filter(|_| kind == "float") {
                    at[k] = Some(size);
                }
                size += match kind {
                    "char" | "uchar" | "int8" | "uint8" => 1,
                    "short" | "ushort" | "int16" | "uint16" => 2,
                    "int" | "uint" | "float" | "int32" | "uint32" | "float32" => 4,
                    "double" | "float64" => 8,
                    _ => return Err(format!("a property {kind}")),
                };
            }
            _ => {}
        }
    }
    let (Some(n), [Some(x), Some(y), Some(z)]) = (n, at) else { return Err("no vertices with x, y and z as floats".into()) };
    let body = &b[end + END.len()..];
    if body.len() < n * size {
        return Err("it ends too early".into());
    }
    let float = |r: &[u8], at: usize| f32::from_le_bytes(r[at..at + 4].try_into().expect("four bytes")) as f64;
    Ok(body[..n * size].chunks_exact(size).map(|r| [float(r, x), float(r, y), float(r, z)]).collect())
}

/// The surface through `points`, each on an edge of the grid with a line at `low` and all `step` from it.
pub fn mesh(points: &[[f64; 3]], low: [f64; 3], step: f64) -> Shape {
    let many = (CELL_M / step).round().max(1.0) as i64;
    // each crossed edge: the axis it runs along, and the grid's place it begins at
    let mut edges: Vec<(usize, [i64; 3], [f64; 3])> = Vec::with_capacity(points.len());
    for p in points {
        let q: [f64; 3] = std::array::from_fn(|k| (p[k] - low[k]) / step);
        let off: [f64; 3] = q.map(|q| (q - q.round()).abs());
        let axis = (0..3).max_by(|&a, &b| off[a].total_cmp(&off[b])).expect("three axes");
        if q.iter().any(|q| !q.is_finite()) || (0..3).any(|k| k != axis && off[k] > ON) {
            continue;
        }
        edges.push((axis, std::array::from_fn(|k| if k == axis { q[k].floor() } else { q[k].round() } as i64), *p));
    }
    let larger = |c: [i64; 3]| c.map(|c| c.div_euclid(many));
    let about = |axis: usize, n: [i64; 3]| {
        let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
        [(-1, -1), (0, -1), (0, 0), (-1, 0)].map(|(i, j)| {
            let mut m = n;
            m[b] += i;
            m[c] += j;
            m
        })
    };
    // a larger cell's corner is the middle of what crosses it
    let mut cells: HashMap<[i64; 3], ([f64; 3], f64)> = HashMap::new();
    for (axis, n, p) in &edges {
        for c in about(*axis, *n) {
            let m = cells.entry(larger(c)).or_default();
            (0..3).for_each(|k| m.0[k] += p[k]);
            m.1 += 1.0;
        }
    }
    let mut number: HashMap<[i64; 3], u32> = HashMap::with_capacity(cells.len());
    let mut corners = Vec::with_capacity(cells.len());
    // in the grid's order, so that a room is the same every time it is read
    let mut sorted: Vec<_> = cells.into_iter().collect();
    sorted.sort_unstable_by_key(|c| c.0);
    for (c, (sum, n)) in sorted {
        number.insert(c, corners.len() as u32);
        corners.push(Vec3::from_array(sum.map(|s| (s / n) as f32)));
    }
    let mut there: HashSet<[u32; 3]> = HashSet::new();
    let mut triangles = Vec::new();
    for (axis, n, _) in &edges {
        let [a, b, c, d] = about(*axis, *n).map(|c| number[&larger(c)]);
        for t in [[a, b, c], [a, c, d]] {
            let mut k = t;
            k.sort_unstable();
            if k[0] != k[1] && k[1] != k[2] && there.insert(k) {
                triangles.push(t);
            }
        }
    }
    Shape::Mesh { corners, triangles }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faf_sight::{Ray, Scene};

    /// The crossings of a grid's edges with a ball's skin: read back as a mesh it is that ball, and closed.
    #[test]
    fn a_ball_told_by_its_crossings_is_a_ball() {
        let (step, low, r, middle) = (0.005, [-0.4 + 0.0025, 0.4 - 0.0025, 0.4 - 0.0025], 0.25, [0.013, -0.021, 0.007]);
        let mut points = Vec::new();
        for axis in 0..3 {
            let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
            for i in -200i64..200 {
                for j in -200i64..200 {
                    let mut p = [0.0; 3];
                    (p[b], p[c]) = (low[b] + step * i as f64, low[c] + step * j as f64);
                    let left = r * r - (p[b] - middle[b]) * (p[b] - middle[b]) - (p[c] - middle[c]) * (p[c] - middle[c]);
                    if left > 0.0 {
                        for s in [-1.0, 1.0] {
                            p[axis] = middle[axis] + s * f64::sqrt(left);
                            points.push(p.map(|v| v as f32 as f64));
                        }
                    }
                }
            }
        }
        let scene = Scene::new(&[Thing { number: 4, shape: mesh(&points, low, step) }]).unwrap();
        assert!(scene.size().0 > 3000, "{:?}", scene.size());
        let from = Vec3::new(middle[0] as f32, middle[1] as f32, middle[2] as f32);
        for i in 0..20_000 {
            let a = i as f32;
            let towards = Vec3::new((a * 0.7).sin(), (a * 1.3).cos(), (a * 0.31).sin() * 1.2);
            let seen = scene.see(&Ray { from, towards, reach_m: 5.0 }).expect("no hole");
            assert!((seen.distance_m - r as f32).abs() < 0.0015, "{towards}: {seen:?}");
        }
    }

    #[test]
    fn a_ply_that_is_none_is_refused() {
        assert!(points(b"ply\nformat ascii 1.0\nend_header\n").is_err());
        assert!(points(b"").is_err());
        assert!(points(b"ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n1234").is_err());
        let mut whole = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty uchar red\nproperty float x\nproperty float y\nproperty float z\nend_header\n\x07".to_vec();
        [1.0f32, 2.0, -3.5].iter().for_each(|v| whole.extend(v.to_le_bytes()));
        assert_eq!(points(&whole).unwrap(), [[1.0, 2.0, -3.5]]);
        assert!(grid("{}").is_err() && grid(r#"{"grid": {"low": [-4, -4, -2.4], "step": 0.005}}"#).is_ok());
    }
}
