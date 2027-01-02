//! A room whose size is known, as a scan would leave it: for the tests.

use std::collections::BTreeMap;

use bevy::math::{Mat3, Vec3};

use crate::feed::{Dot, Grid};

/// Length, width, height, m.
pub const SIZE: Vec3 = Vec3::new(4.0, 3.0, 2.5);

pub fn grid(step: f32) -> Grid {
    let (cube, side) = (3.0 * step, 48.0 * step);
    Grid { low: Vec3::splat(-4.0), pieces: [(8.0 / side).ceil() as i64; 3], side, cube, span: 18.0 * cube, step }
}

fn packed(n: Vec3) -> [u8; 2] {
    let n = n / (n.x.abs() + n.y.abs() + n.z.abs());
    let sign = |a: f32| if a < 0.0 { -1.0 } else { 1.0 };
    let (x, y) = if n.z < 0.0 { ((1.0 - n.y.abs()) * sign(n.x), (1.0 - n.x.abs()) * sign(n.y)) } else { (n.x, n.y) };
    [x, y].map(|a| ((a * 0.5 + 0.5) * 255.0).round() as u8)
}

/// Six sheets, seen from within, turned by `turn` radians about the upright axis, z down; one point in each column of `step` x `step` along the axis the sheet
/// faces most, as scantool/skin.py does it.
pub fn room(grid: &Grid, turn: f32) -> BTreeMap<i32, Vec<Dot>> {
    let mut out = BTreeMap::<i32, Vec<Dot>>::new();
    let m = Mat3::from_rotation_z(turn);
    let half = SIZE / 2.0;
    for axis in 0..3 {
        for side in [-1.0f32, 1.0] {
            let (mut middle, mut normal) = (Vec3::ZERO, Vec3::ZERO);
            middle[axis] = side * half[axis];
            normal[axis] = -side;
            let (middle, normal) = (m * middle, m * normal);
            let most = (0..3).max_by(|a, b| normal[*a].abs().total_cmp(&normal[*b].abs())).unwrap();
            let (u, v) = ((most + 1) % 3, (most + 2) % 3);
            let n = (2.0 * half.length() / grid.step).ceil() as i32;
            for i in -n / 2..n / 2 {
                for j in -n / 2..n / 2 {
                    let mut p = Vec3::ZERO;
                    p[u] = (i as f32 + 0.5) * grid.step;
                    p[v] = (j as f32 + 0.5) * grid.step;
                    p[most] = middle[most] - (normal[u] * (p[u] - middle[u]) + normal[v] * (p[v] - middle[v])) / normal[most];
                    let own = m.transpose() * p;
                    if (0..3).any(|a| own[a].abs() > half[a] + 1e-4) {
                        continue;
                    }
                    let at = ((p - grid.low) / grid.side).floor();
                    let number = ((at.x as i64 * grid.pieces[1] + at.y as i64) * grid.pieces[2] + at.z as i64) as i32;
                    let q = (p - grid.corner(number)) / grid.span * 65535.0;
                    out.entry(number).or_default().push(Dot { at: q.round().to_array().map(|x| x as u16), normal: packed(normal), colour: [200, 180, 160], who: 1 });
                }
            }
        }
    }
    out
}

/// What `/cloud` answers.
pub fn cloud(version: i64, pieces: &BTreeMap<i32, Vec<Dot>>) -> Vec<u8> {
    let mut b = version.to_le_bytes().to_vec();
    for (number, dots) in pieces {
        b.extend(number.to_le_bytes());
        b.extend((dots.len() as i32).to_le_bytes());
        b.extend_from_slice(bytemuck::cast_slice(dots));
    }
    b
}

/// What `/state` answers, with `more` in the place of what it has.
pub fn state(grid: &Grid, version: i64, more: serde_json::Value) -> Vec<u8> {
    let g = serde_json::json!({"low": grid.low.to_array(), "pieces": grid.pieces, "side": grid.side, "cube": grid.cube, "span": grid.span, "step": grid.step});
    let mut s = serde_json::json!({"out": "made-up", "version": version, "grid": g, "points": 5, "used": 10, "frames": 30, "walked_m": 12.5, "t": 70.0, "since": 10.0, "behind_ms": 420, "drawn_ms": 900, "over": false,
        "camera": [0.5, 0.2, 0.1], "ahead": [1.0, 0.0, 0.0], "path": [[0.0, 0.0, 0.1]], "workers": [{"name": "This PC", "card": "a card", "state": "ready", "pictures": 77, "a_second": 14.2, "ms": 60}], "card": {"name": "a card", "mb": 16000, "free_mb": 9000, "own_mb": 3300}});
    s.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    s.to_string().into_bytes()
}
