//! For the tests: two cameras with a line laser between them on one mount, over a board with a box, half a cylinder and a sphere's
//! cap on it. All of it is known: where each camera is, what it sees of the board's corners and of the laser's line, and the
//! surface. The board's frame is the engine's: what stands on it is at z < 0.

use super::*;
use scan_algo::geom::{dot, rodrigues};
use scan_algo::plane::Rng;

pub struct Rand(Rng);

impl Rand {
    pub fn new(seed: u64) -> Rand {
        Rand(Rng::new(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(seed + 1)))
    }

    /// 0 to 1.
    pub fn unit(&mut self) -> f64 {
        (self.0.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn within(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.unit()
    }

    pub fn gauss(&mut self) -> f64 {
        (-2.0 * self.unit().max(1e-300).ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }

    pub fn vec(&mut self, s: f64) -> V3 {
        [0; 3].map(|_| s * self.gauss())
    }
}

/// How the phones sit: upright beside each other, their pictures a quarter turn from that, or with the pictures' rows along the mount.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layout {
    Upright,
    Across,
}

pub const LAYOUTS: [Layout; 2] = [Layout::Upright, Layout::Across];
/// What stands on the board. `Plain`: nothing does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part {
    Mixed,
    Plain,
}

const BOX: (V3, V3) = ([60.0, 80.0, 0.0], [135.0, 160.0, 45.0]);
/// x, radius, y from, y to; its axis lies on the board.
const CYLINDER: [f64; 4] = [195.0, 35.0, 70.0, 210.0];
const SPHERE: (V3, f64) = ([110.0, 205.0, 5.0], 32.0);
/// The middle of it all.
pub const TARGET: V3 = [144.0, 144.0, -20.0];

impl Part {
    /// The first thing a ray meets: how far along it, and whether that is the part (else the board).
    pub fn cast(self, o: V3, d: V3) -> Option<(f64, bool)> {
        // up is up in here
        let (o, d) = ([o[0], o[1], -o[2]], [d[0], d[1], -d[2]]);
        let mut best: Option<(f64, bool)> = (d[2] < 0.0).then(|| (-o[2] / d[2], false));
        if self == Part::Plain {
            return best;
        }
        let mut take = |t: f64, ok: bool| {
            if ok && t > 1e-6 && best.is_none_or(|b| t < b.0) {
                best = Some((t, true));
            }
        };
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        for a in 0..3 {
            let (p, q) = ((BOX.0[a] - o[a]) / d[a], (BOX.1[a] - o[a]) / d[a]);
            (lo, hi) = (lo.max(p.min(q)), hi.min(p.max(q)));
        }
        take(lo, hi > lo);
        let [cx, r, y0, y1] = CYLINDER;
        let (a, b, c) = (d[0] * d[0] + d[2] * d[2], (o[0] - cx) * d[0] + o[2] * d[2], (o[0] - cx).powi(2) + o[2] * o[2] - r * r);
        let disc = b * b - a * c;
        let t = (-b - disc.max(0.0).sqrt()) / a;
        take(t, disc > 0.0 && (y0..=y1).contains(&(o[1] + t * d[1])) && o[2] + t * d[2] > 0.0);
        for y in [y0, y1] {
            // its flat ends
            let t = (y - o[1]) / d[1];
            let (x, z) = (o[0] + t * d[0] - cx, o[2] + t * d[2]);
            take(t, x * x + z * z < r * r && z > 0.0);
        }
        let q = sub(o, SPHERE.0);
        let (a, b, c) = (dot(d, d), dot(q, d), dot(q, q) - SPHERE.1 * SPHERE.1);
        let disc = b * b - a * c;
        let t = (-b - disc.max(0.0).sqrt()) / a;
        take(t, disc > 0.0 && o[2] + t * d[2] > 0.0);
        best
    }

    /// How far off the part's surface a point is, mm.
    pub fn off(self, p: V3) -> f64 {
        let p = [p[0], p[1], -p[2]];
        if self == Part::Plain {
            return p[2];
        }
        let boxed = |lo: V3, hi: V3| {
            let q = [0, 1, 2].map(|a| (p[a] - 0.5 * (lo[a] + hi[a])).abs() - 0.5 * (hi[a] - lo[a]));
            norm(q.map(|v| v.max(0.0))) + q[0].max(q[1]).max(q[2]).min(0.0)
        };
        let (round, along) = ((p[0] - CYLINDER[0]).hypot(p[2]) - CYLINDER[1], (p[1] - 0.5 * (CYLINDER[2] + CYLINDER[3])).abs() - 0.5 * (CYLINDER[3] - CYLINDER[2]));
        let cylinder = round.max(0.0).hypot(along.max(0.0)) + round.max(along).min(0.0);
        boxed(BOX.0, BOX.1).min(cylinder).min(norm(sub(p, SPHERE.0)) - SPHERE.1)
    }
}

/// The pair as it is, which may be another than its calibration says.
#[derive(Clone, Debug)]
pub struct Bench {
    pub part: Part,
    pub k: [Intrinsics; 2],
    pub b_in_a: Pose,
    /// The plane of light, in a's frame, and where the light comes from.
    pub plane: (V3, f64),
    pub light: V3,
    /// Where the two cameras' axes cross.
    pub cross: V3,
    /// The stripe's middle is found this well, px; and how far it is off where the surface shines, px.
    pub stripe_px: f64,
    pub gloss_px: f64,
}

/// What one camera sees of a flash.
#[derive(Clone, Debug, Default)]
pub struct Look {
    /// The laser's line, a point a column or a row as the detector gives it: where it is seen, and whether it is on the part.
    pub line: Vec<([f64; 2], bool)>,
    /// The board's corners: their places on it and in the picture.
    pub corners: Vec<(V3, [f64; 2])>,
}

impl Bench {
    /// As the mount is drawn (cad/two-phones): 180 mm between the lenses, each turned 12 deg to the other's side.
    pub fn new(layout: Layout, part: Part) -> Bench {
        Bench::with(layout, part, 180.0, 12.0)
    }

    pub fn with(layout: Layout, part: Part, base: f64, turned_deg: f64) -> Bench {
        let side = match layout {
            Layout::Upright => [0.0, -1.0, 0.0],
            Layout::Across => [1.0, 0.0, 0.0],
        };
        let (t, turn) = (scale(side, base), 2.0 * turned_deg.to_radians());
        let r = mat_mul(&rodrigues(scale(cross(side, [0.0, 0.0, 1.0]), turn)), &rodrigues([0.011, -0.017, 0.014]));
        let mid = scale(t, 0.5);
        // the mount as a whole looks half of that aside in a's frame
        let ahead = add(scale(side, (0.5 * turn).sin()), [0.0, 0.0, (0.5 * turn).cos()]);
        let cross_at = scale(ahead, 0.5 * base / (0.5 * turn).sin());
        let along = normalize(cross(sub(cross_at, mid), side)).unwrap();
        let n = normalize(add(cross(along, sub(cross_at, mid)), scale(along, 0.08 * norm(sub(cross_at, mid))))).unwrap();
        let k = |fx: f64, c: [f64; 2], dist: [f64; 5]| Intrinsics { fx, fy: fx * 0.998, cx: c[0], cy: c[1], dist, width: 1440.0, height: 1080.0 };
        Bench {
            part,
            k: [k(1094.0, [716.0, 545.0], [0.09, -0.19, 0.001, -0.0006, 0.05]), k(1101.0, [727.0, 533.0], [0.07, -0.15, -0.0008, 0.0004, 0.02])],
            b_in_a: Pose { r, t },
            plane: (n, dot(n, mid)),
            light: mid,
            cross: cross_at,
            stripe_px: 0.2,
            gloss_px: 0.0,
        }
    }

    /// The calibration a perfect day would give.
    pub fn rig(&self) -> Rig {
        self.rig_sure(0.01, 0.05)
    }

    pub fn rig_sure(&self, turn_deg: f64, shift_mm: f64) -> Rig {
        let k = |i: usize| serde_json::json!({"width": self.k[i].width, "height": self.k[i].height, "fx": self.k[i].fx, "phone_number": i + 1});
        let v = serde_json::json!({"schema": PAIR_SCHEMA, "b_in_a": {"r": self.b_in_a.r, "t_mm": self.b_in_a.t},
            "sure": {"turn_deg": turn_deg, "shift_mm": shift_mm}, "baseline_mm": norm(self.b_in_a.t),
            "laser": {"n": self.plane.0, "d": self.plane.1, "rms_mm": 0.1, "apart_deg": 0.02, "apart_mm": 0.05}, "a": k(A), "b": k(B)});
        serde_json::from_value(v).unwrap()
    }

    /// Phone b sits otherwise on the mount: turned (rad) about its own lens, in a's frame, and moved, mm.
    pub fn b_moved(mut self, turn: V3, by: V3) -> Bench {
        self.b_in_a = Pose { r: mat_mul(&rodrigues(turn), &self.b_in_a.r), t: add(self.b_in_a.t, by) };
        self
    }

    /// The laser sits otherwise: turned (rad) about where its light comes from, and moved, mm.
    pub fn laser_moved(mut self, turn: V3, by: V3) -> Bench {
        self.light = add(self.light, by);
        let n = mat_vec(&rodrigues(turn), self.plane.0);
        self.plane = (n, dot(n, self.light));
        self
    }

    /// The rig's pose that sees `target` where the cameras' axes cross, from the side `azimuth` and so high, deg, rolled about that.
    pub fn looking(&self, target: V3, azimuth: f64, height: f64, roll: f64) -> Pose {
        let (az, el) = (azimuth.to_radians(), height.to_radians());
        let out = [az.cos() * el.cos(), az.sin() * el.cos(), -el.sin()];
        let own = normalize(sub(self.light, self.cross)).unwrap();
        let frame = |z: V3, x: V3| {
            let y = normalize(cross(z, x)).unwrap();
            transpose(&[cross(y, z), y, z])
        };
        let from = frame(own, normalize(self.b_in_a.t).unwrap());
        let to = mat_mul(&frame(out, [-az.sin(), az.cos(), 0.0]), &rodrigues([0.0, 0.0, roll.to_radians()]));
        // a's vectors to the board's
        let r = mat_mul(&to, &transpose(&from));
        let c = sub(target, mat_vec(&r, self.cross));
        let r = transpose(&r);
        Pose { r, t: scale(mat_vec(&r, c), -1.0) }
    }

    pub fn eye_of(&self, eye: usize, rig: &Pose) -> Pose {
        if eye == A { *rig } else { seen_from(&self.b_in_a, rig) }
    }

    pub fn pixel(&self, eye: usize, cam: V3) -> Option<[f64; 2]> {
        let k = &self.k[eye];
        let q = k.project(cam)?;
        // past the lens's turning back a far point would fold into the picture
        let back = k.undistort(q[0], q[1]);
        let same = (back[0] - cam[0] / cam[2]).abs() + (back[1] - cam[1] / cam[2]).abs() < 1e-3;
        (same && q[0] >= 0.0 && q[1] >= 0.0 && q[0] <= k.width - 1.0 && q[1] <= k.height - 1.0).then_some(q)
    }

    /// Whether an eye at `c` sees the place `x`.
    pub fn sees(&self, c: V3, x: V3) -> bool {
        self.part.cast(c, sub(x, c)).is_none_or(|(s, _)| s > 1.0 - 1e-4)
    }

    /// What the shine does to the stripe, px: another thing for each eye, and another a centimetre on.
    fn gloss(&self, eye: usize, x: V3, c: V3) -> f64 {
        if self.gloss_px == 0.0 {
            return 0.0;
        }
        let (e, v) = (eye as f64, normalize(sub(c, x)).unwrap_or_default());
        self.gloss_px * ((0.31 * x[0] + 0.23 * x[1] + 0.37 * x[2] + 9.0 * v[0] - 7.0 * v[1] + 2.1 * e).sin() + (0.17 * x[1] - 0.29 * x[0] + 11.0 * v[1] + 4.0 * e).cos())
    }

    /// What both see with the rig at `rig`.
    pub fn flash(&self, rig: &Pose, r: &mut Rand) -> [Look; 2] {
        // the light's rays: a fan in the plane about the direction to where the axes cross
        let mid = normalize(sub(self.cross, self.light)).unwrap();
        let along = normalize(cross(self.plane.0, mid)).unwrap();
        let mid = cross(along, self.plane.0);
        let from = rig.to_board(self.light);
        let hits: Vec<Option<(V3, bool)>> = (0..=1600)
            .map(|i| {
                let a = (-40.0 + 80.0 * i as f64 / 1600.0f64).to_radians();
                let d = mat_t_vec(&rig.r, add(scale(mid, a.cos()), scale(along, a.sin())));
                self.part.cast(from, d).filter(|h| h.0 < 1500.0).map(|(s, part)| (add(from, scale(d, s)), part))
            })
            .collect();
        [A, B].map(|eye| {
            let (pose, k) = (self.eye_of(eye, rig), &self.k[eye]);
            let c = pose.camera_position();
            let seen: Vec<Option<([f64; 2], bool, f64)>> = hits
                .iter()
                .map(|h| h.filter(|h| self.sees(c, h.0)).and_then(|(x, part)| Some((self.pixel(eye, pose.to_cam(x))?, part, self.gloss(eye, x, c)))))
                .collect();
            let of = |a: usize| {
                let v = seen.iter().flatten().map(|s| s.0[a]);
                v.clone().fold(f64::MIN, f64::max) - v.fold(f64::MAX, f64::min)
            };
            // a point for each whole place along the picture's axis the line runs by
            let s = if of(0) >= of(1) { 0 } else { 1 };
            let mut line = Vec::new();
            let mut wave = 0.0;
            for w in seen.windows(2) {
                let [Some(p), Some(q)] = w else { continue };
                if (p.0[0] - q.0[0]).abs().max((p.0[1] - q.0[1]).abs()) > 3.0 {
                    continue;
                }
                let (lo, hi) = (p.0[s].min(q.0[s]), p.0[s].max(q.0[s]));
                let mut at = lo.ceil();
                while at < hi {
                    let f = (at - p.0[s]) / (q.0[s] - p.0[s]);
                    wave = 0.85 * wave + 0.527 * r.gauss();
                    let off = self.stripe_px * (0.83 * r.gauss() + 0.55 * wave) + p.2;
                    let mut px = [at; 2];
                    px[1 - s] = p.0[1 - s] + f * (q.0[1 - s] - p.0[1 - s]) + off;
                    line.push((px, p.1));
                    at += 1.0;
                }
            }
            line.sort_by(|a, b| a.0[s].total_cmp(&b.0[s]));
            line.dedup_by(|a, b| a.0[s] == b.0[s]);
            // no more than 400, as the detector
            let step = if line.len() > 400 { line.len() / 400 + 1 } else { 1 };
            let line = line.into_iter().step_by(step).collect();
            let corners = (0..49)
                .filter_map(|i| {
                    let x = [36.0 * (1 + i % 7) as f64, 36.0 * (1 + i / 7) as f64, 0.0];
                    let q = self.pixel(eye, pose.to_cam(x)).filter(|_| self.sees(c, x))?;
                    (q[0] > 12.0 && q[1] > 12.0 && q[0] < k.width - 13.0 && q[1] < k.height - 13.0).then_some((x, q))
                })
                .collect();
            Look { line, corners }
        })
    }
}

/// A hand's way over the board: straight sweeps from several sides, with its tremor.
pub struct Sweep {
    from: Pose,
    along: V3,
    tremor: Vec<(f64, f64, V3, V3)>,
}

impl Sweep {
    pub fn new(bench: &Bench, r: &mut Rand, azimuth: f64, speed: f64) -> Sweep {
        let from = bench.looking(add(TARGET, r.vec(4.0)), azimuth + 3.0 * r.gauss(), 58.0 + 3.0 * r.gauss(), 5.0 * r.gauss());
        // across the line of light
        let n = mat_t_vec(&from.r, bench.plane.0);
        let along = normalize([n[0], n[1], 0.0]).unwrap();
        let tremor = (0..4).map(|_| (0.3 + 3.0 * r.unit(), std::f64::consts::TAU * r.unit(), r.vec(0.75), r.vec(0.005))).collect();
        Sweep { from, along: scale(along, speed), tremor }
    }

    /// The rig's pose `t` s after the middle of the sweep.
    pub fn pose(&self, t: f64) -> Pose {
        let (mut c, mut w) = (add(self.from.camera_position(), scale(self.along, t)), [0.0; 3]);
        for &(f, phase, dc, dw) in &self.tremor {
            let s = (std::f64::consts::TAU * f * t + phase).sin();
            (c, w) = (add(c, scale(dc, s)), add(w, scale(dw, s)));
        }
        let r = mat_mul(&transpose(&rodrigues(w)), &self.from.r);
        Pose { r, t: scale(mat_vec(&r, c), -1.0) }
    }
}

/// `p` with what is about `at` turned by `w`, rad, and moved by `v`, mm.
pub fn off_by(p: &Pose, w: V3, v: V3, at: V3) -> Pose {
    moved(p, w, v, at)
}

#[test]
fn both_cameras_of_the_scene_see_the_part_and_the_line() {
    for layout in LAYOUTS {
        let b = Bench::new(layout, Part::Mixed);
        let mut r = Rand::new(1);
        let pose = b.looking(TARGET, 30.0, 58.0, 0.0);
        let looks = b.flash(&pose, &mut r);
        assert!(norm(sub(pose.to_board(b.cross), TARGET)) < 1e-9);
        for (eye, l) in looks.iter().enumerate() {
            let (n, d) = b.rig().plane_of(eye).unwrap();
            assert!(l.line.len() > 200 && l.corners.len() > 15, "{layout:?} {eye}: {} {}", l.line.len(), l.corners.len());
            // back through the lens, the plane and the pose they are on the surface
            for (px, part) in &l.line {
                let x = scan_algo::geom::ray_plane(b.k[eye].ray(px[0], px[1]), n, d).unwrap();
                let on = b.eye_of(eye, &pose).to_board(x);
                if on.iter().any(|c| !(-50.0..340.0).contains(c)) {
                    continue; // so far off a fifth of a pixel is more
                }
                assert!(if *part { b.part.off(on).abs() < 2.5 } else { on[2].abs() < 2.5 }, "{layout:?} {eye} {px:?} {on:?}");
            }
        }
        let axis = if layout == Layout::Upright { 0 } else { 1 };
        assert!(looks[A].line.iter().all(|p| p.0[axis].fract() == 0.0));
        assert_eq!(b.part.cast([0.0, 0.0, -10.0], [0.0, 0.0, 1.0]), Some((10.0, false)));
    }
}
