//! The scan goes on where the board is out of sight: the camera's pose from
//! the scene's own texture, beside the engine, on a PC only.
//!
//! The engine is the phone's, and nothing in it changes. [`Boardless`] is given
//! every frame with the engine's result. While the board is seen it finds the
//! print's real shape ([`easyscanner_track::board`]), the poses by that shape
//! and a map of what stands about ([`easyscanner_track::tracker`]); from then
//! on it has a pose for frames without the board too. Where it has one, the
//! result is written anew by it: the pose, the gate's word, which laser points
//! lie in the working volume and what is drawn. What reads the result after
//! (the phone's screen, a screen on this PC, [`crate::refine`], whose cloud
//! these points go into) takes a pose without the board for one of the
//! markers, which it is most like.
//!
//! What it must be told of the phone (the lens, how the sensors sit) is in
//! `boardless.json`, which `research/boardless/phone.py` makes from the film
//! the camera is calibrated on. `boardless.jsonl` in the engine's folder has a
//! line for every frame it was asked about.
//!
//! After a loss the tracker goes on in a part of the way with a map of its
//! own. Where that part is on the board is known once the two maps are laid on
//! each other: until then its poses are nobody's, and the result says there is
//! none. Its frames are kept aside by the fit ([`Parts`]), and go into the
//! scan when the part is laid, or never.
//!
//! In a room there need be no board at all ([`Options::no_board`]): the walk
//! begins where the camera is, and the laser's line tells how large all is.
//! What is told then is in the first map, or in a part of it with a number,
//! and [`Boardless::part`] says where the parts laid so far are on the first.
//!
//! In a room that is known already its twin may be asked in every frame what the camera should see ([`Options::twin`]).
//! What it says is in the log beside what was seen. Who has one is not in this repository's workspace: `android/twin`.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;

use easyscanner_engine::{FrameMeta, KIND_ACCEL, KIND_GYRO, PhotosStartArg, YuvFrame, cmd, ev, h, layer};
use easyscanner_track::board::{self, HAND_MM_S, Seen, Shape, View};
use easyscanner_track::geom::{Camera, Motion, STILL, V2, log};
use easyscanner_track::gyro::Gyro;
use easyscanner_track::image::{Grey, Mask};
use easyscanner_track::inertia::{Accelerometer, Inertia};
use easyscanner_track::mat::{median, percentile};
use easyscanner_track::tracker::{Frame, How, Joined, Lit, Options as TrackOptions, Tracker};
use easyscanner_track::twin::{Sight, Twin};
use scan_algo::config::{self, BoardSpec, Config};
use scan_algo::gate::{self, PointCounts, PointFate, Reject, Verdict};
use scan_algo::geom::{Intrinsics, M3, Pose, V3, add, euler_xyz_deg, mat_mul, mat_t_vec, mat_vec, norm, scale, sub, transpose};
use scan_algo::laser::{LaserColor, LaserDetector, LaserParams, Roi};
use scan_algo::overlay;
use scan_algo::stripe;
use scan_algo::volume::Volume;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::refine::{layer_points, pose_of, volume};

pub const PHONE_JSON: &str = "boardless.json";
pub const PHONE_SCHEMA: &str = "easyscanner.boardless.v1";
pub const LOG_JSONL: &str = "boardless.jsonl";

/// The print's shape is found from so many views of it, …
const VIEWS: usize = 25;
/// … each with so many of its corners, and turned or moved this far from the one before.
const VIEW_CORNERS: usize = 15;
const VIEW_DEG: f64 = 1.5;
const VIEW_MM: f64 = 8.0;
/// Threads of the tracker's own: a frame's work is then done well before the next.
const THREADS: usize = 4;
/// The map begins with the board's poses for so long, s, those whose turn is known to this, deg. From then on the board is asked
/// only where the way was lost: on the second film of 2026-12-27 the poses it went on giving were 0.4 mm off and up to 3, for it
/// is seen in part and from far, and those by the map alone 0.2.
const LEARN_S: f64 = 10.0;
const LOOSE_DEG: f64 = 0.15;
/// The same through a rolling shutter: the speed is found with the pose, and leaves it looser.
const LOOSE_ROLLING_DEG: f64 = 0.4;
/// Or where poses of the board as sure as this, deg, say so often in a row that the map is so far off, mm …
const FIRM_DEG: f64 = 0.04;
const FIRM_ROLLING_DEG: f64 = 0.12;
const DRIFT_FRAMES: usize = 15;
const DRIFT_MM: f64 = 1.0;
/// … and so far off it is no drift: the board was moved while nobody saw it. The print lies otherwise since, and by its old shape
/// no pose is that sure any more, so every one is asked, and has to be further off by so much for each deg its turn is not known to.
/// On the films, the board where it was, so many in a row came to 0.63 of that at most.
const ELSEWHERE_MM: f64 = 4.0;
const ELSEWHERE_MM_DEG: f64 = 20.0;
/// Where the print fits its old shape no more, the engine's pose, for which it is flat, tells a move so large, mm and deg.
const ELSEWHERE_FLAT: (f64, f64) = (15.0, 3.0);
/// A flash not told of for so long, ns, flashes no more.
const DARK_NS: i64 = 3_000_000_000;
/// The map serves once it has so many points whose places are known.
const ENOUGH: usize = 150;
/// How well the way so far tells the speed for the board's pose through a rolling shutter, mm/s.
const SPEED_MM_S: f64 = 60.0;
/// A new shape is taken up, and the map begun anew by it, only while the board is in sight: seen in so many frames in a row.
const IN_SIGHT: usize = 30;
/// A camera's clock so far back, s, began anew; less is a frame out of its turn.
const CLOCK_S: f64 = 2.0;
/// The error of a pose without the board that its own reckoning does not see (mm, 1 sigma): the map's. Its median on the strobed
/// films of 2026-12-27.
const MAP_MM: f64 = 0.6;
/// The board seen for so many frames and nothing to go by: that is said.
const IDLE: usize = 90;
/// The speed is taken over this long, s, and not from less than a third of it.
const SPEED_S: f64 = 0.2;
/// How fast the camera may go and turn, mm/s and deg/s, where a flash takes the whole picture in one moment: what the settings allow is for
/// one read row after row. So far the points lay as near the finished surface as those of slow frames (../../../research/boardless/README.md).
const FLASHED: (f64, f64) = (200.0, 40.0);
/// A hand turned the board when over this long, s, …
const MOVED_S: f64 = 0.25;
/// … it turned by so much, deg, more than the camera did by its gyroscope and than its poses may be off, in so many frames in a row.
const MOVED_DEG: f64 = 1.0;
const MOVED_FRAMES: usize = 3;
/// So long after it was last seen to, s, the board is still told to be turning: the hand may cover it for a moment.
const TURNING_S: f64 = 0.5;
/// How far the gyroscope may stray, deg in a second, while there is no pose.
const GYRO_DEG_S: f64 = 0.1;
/// After so many frames without a pose the way goes on in a part of its own, where the laser can give it its size.
const ANEW: usize = 10;
/// In a room: who has gone so long by the map alone, s, has left the board, however little of it was learnt.
const AWAY_S: f64 = 3.0;
/// In a room, once the walk has left it, the board seen again within so much of where the map has it, mm, lies in its place …
const HOME_MM: f64 = 30.0;
/// … and farther, up to this much, mm and deg, the map has drifted: 70 mm and 3.3 deg in the first two minutes of the film of
/// 2026-12-27. What lies farther still was carried there …
const FAR_MM: f64 = 400.0;
const FAR_DEG: f64 = 10.0;
/// … when it is seen in so many frames in a row, however slowly they come: one or two are wrong now and then, and a map that is still followed, or a board
/// that is not believed again in this walk, is not given up for a few …
const HOME_FRAMES: usize = 10;
/// … or, where the way is lost and there is no map to give up, in so many over so long, s, which is ten at the camera's pace: a frame may take half a
/// second then, and who walks by does not wait for ten of those …
const LOST_FRAMES: usize = 3;
const LOST_S: f64 = 0.28;
/// … and it does not move in them against the map, by more than this, mm, or by the gyroscope where there is none: that is a board in a hand.
const HOME_STILL_MM: f64 = 15.0;
/// While the way is lost the first frame that shows the board is searched for the way, for the map is worth keeping, and those after it are not: the board
/// says where the camera is, and the search is what the next frames are lost by. If it has said nothing after so long, s, the search goes on.
const BOARD_SAYS_S: f64 = 1.0;
/// What was not seen for so long, s, is seen anew. No frame takes that long, however far it is searched.
const BREAK_S: f64 = 2.0;
/// In a room the board gives poses for so long once the map is begun, s.
const ROOM_BOARD_S: f64 = 12.0;
/// With no board what a walk lacks to begin is looked for again each so many frames …
const AGAIN: usize = 30;
/// … and a motion sensor that has told nothing for so long, s, is one of these things.
const QUIET_S: f64 = 2.0;

/// What is seen in one frame after the other: in how many, since when, and when last, s.
#[derive(Clone, Copy, Debug, Default)]
struct Run {
    frames: usize,
    since: f64,
    last: f64,
}

impl Run {
    /// Seen at `t` as well; after a break it begins anew.
    fn and(self, t: f64) -> Run {
        if self.frames == 0 || t - self.last > BREAK_S { Run { frames: 1, since: t, last: t } } else { Run { frames: self.frames + 1, last: t, ..self } }
    }

    /// How long, s.
    fn lasts(&self) -> f64 {
        self.last - self.since
    }
}

/// `boardless.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct Phone {
    schema: String,
    camera: Lens,
    gyroscope: GyroPlace,
    accelerometer: Option<AccPlace>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct Lens {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    dist: [f64; 5],
    width: f64,
    height: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct GyroPlace {
    axes: M3,
    late_s: f64,
    bias: V3,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct AccPlace {
    axes: M3,
    lever_mm: V3,
    late_s: f64,
}

impl Phone {
    pub fn read(path: &Path) -> Result<Phone, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let p: Phone = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if p.schema != PHONE_SCHEMA {
            return Err(format!("{}: schema {:?}, not {PHONE_SCHEMA}", path.display(), p.schema));
        }
        Ok(p)
    }

    fn lens(&self) -> Intrinsics {
        let c = self.camera;
        Intrinsics { fx: c.fx, fy: c.fy, cx: c.cx, cy: c.cy, dist: c.dist, width: c.width, height: c.height }
    }
}

/// Reads a room's twin from a file. A program that has something to ask, `android/twin`, puts it here before it runs this one.
pub static OPEN_TWIN: OnceLock<fn(&Path) -> Result<Arc<dyn Sight>, String>> = OnceLock::new();

/// The room's twin, in the board's frame.
#[derive(Clone, Debug)]
pub struct Room {
    pub sight: Arc<dyn Sight>,
    /// What it has hidden is not looked for. Else it is only asked and written down, and the poses are to the last bit what they are without it.
    pub helps: bool,
}

#[derive(Clone, Debug)]
pub struct Options {
    /// `boardless.json`.
    pub phone: PathBuf,
    /// To try it out: the board gives poses for so many seconds of a scan and then no more, though the engine sees it. How far
    /// the poses without it are from those it would give is then told.
    pub board_s: Option<f64>,
    /// A walk through a room that begins at the board: once the map stands the board gives no poses any more, for from across a
    /// room it tells less than the map. Seen again near its place it takes the map's drift out, or finds the way that was lost; one
    /// that was carried away is not believed. The laser's line is looked for in the whole picture and told as it was found
    /// ([`layer::LASER_RAW`]), wherever it falls.
    pub room: bool,
    /// Such a walk with no board anywhere; one that lies there all the same is not looked at. It begins with the first picture that shows
    /// the laser's line, its zero where the camera is then and its z down, and tells poses once the map is grown. The laser's plane is the
    /// one beside `boardless.json`: that of the room's own calibrations.
    pub no_board: bool,
    /// Only so many of the known points are looked for in a picture, those that tell the most; 0: all. Else as many as suit the scan: 250 in a
    /// room, all at a table.
    pub best: Option<usize>,
    pub twin: Option<Room>,
    /// Wait for the print's shape where a live run looks for it on the side: a replay is then the same every time.
    pub wait: bool,
}

/// A frame of a part of the way that is not laid on the board's map: its laser points may join the scan once it is.
#[derive(Clone, Debug)]
pub struct Held {
    pub part: usize,
    /// In the part's own frame.
    pub pose: Pose,
    pub sigma_mm: f64,
    /// The points that would be kept were it known where they are: where each is seen, and where it is in the frame's camera, mm.
    pub points: Vec<([f32; 2], V3)>,
}

/// What the fit is to do about such parts, in this order.
#[derive(Clone, Debug, Default)]
pub struct Parts {
    /// The frames kept of these go into the scan, …
    pub joined: Vec<Joined>,
    /// … those of all others are given up: they can be laid nowhere any more, …
    pub given_up: bool,
    /// … and this frame is kept.
    pub held: Option<Held>,
}

/// The scan without the board, beside an engine. It is an extra: if it fails, what the engine says stands, and what was scanned
/// is kept.
pub struct Boardless {
    follower: Option<Follower>,
    /// The points a reader of the results has been given since the engine's cloud was last emptied, and what that held after the
    /// last frame.
    raw: usize,
    engine_raw: usize,
    no_board: bool,
    pub notes: Vec<String>,
}

impl Boardless {
    /// For an engine whose folder is `dir`, configured with `config`.
    pub fn new(o: &Options, dir: &Path, config: &Value) -> Result<Boardless, String> {
        Ok(Boardless { follower: Some(Follower::new(o, dir, config)?), raw: 0, engine_raw: 0, no_board: o.no_board, notes: Vec::new() })
    }

    fn guarded<T>(&mut self, f: impl FnOnce(&mut Follower) -> T) -> Option<T> {
        let b = self.follower.as_mut()?;
        match panic::catch_unwind(AssertUnwindSafe(|| f(b))) {
            Ok(v) => {
                self.notes.append(&mut b.notes);
                Some(v)
            }
            Err(p) => {
                let why = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(ToString::to_string)).unwrap_or_default();
                self.notes.push(format!("boardless: failed, off from here on{}: {why}", if self.no_board { "" } else { ", the scan needs the board" }));
                self.follower = None;
                None
            }
        }
    }

    /// The configuration the engine was given.
    pub fn configure(&mut self, config: &Value) {
        self.guarded(|f| f.configure(config));
    }

    pub fn imu(&mut self, kind: i32, ts: &[i64], xyz: &[f32]) {
        self.guarded(|f| f.imu(kind, ts, xyz));
    }

    /// A command the engine ran, and its answer, once the fit has had it; `empty`: that holds no frame now.
    pub fn after(&mut self, code: i32, arg: &str, answer: &str, empty: bool) {
        let session = |arg: &str| serde_json::from_str::<PhotosStartArg>(arg).is_ok_and(|a| a.fresh);
        if code == cmd::CLOUD_CLEAR {
            self.engine_raw = 0;
        }
        if empty {
            self.raw = 0;
        }
        if code == cmd::CLOUD_CLEAR || code == cmd::PHOTOS_START && answer.starts_with("photos on") && session(arg) {
            // what stands on the board may be another thing. A pause ends no scan
            self.guarded(|f| f.fresh = true);
        }
    }

    /// A frame the engine processed; `out`, its whole result, is written anew where this has a better pose. `cloud`: the dots
    /// to draw; `confirmed`: how many points of the fitted cloud are, where there is one.
    pub fn frame(&mut self, f: &YuvFrame, ts_ns: i64, given: &FrameMeta, cloud: &[Vec<[f32; 3]>], confirmed: Option<usize>, out: &mut Vec<f32>) {
        let Some(engine) = out.get(h::CLOUD_RAW).map(|v| v.max(0.0) as usize) else { return };
        // it holds less than before: it was emptied. The count comes as an f32: whole up to 2^24, then in steps of 2, 4, …
        if engine + (engine >> 23) < self.engine_raw {
            (self.raw, self.engine_raw) = (0, 0);
        }
        let mut anew = out.clone();
        if let Some(own) = self.guarded(|b| b.frame(f, ts_ns, given, cloud, &mut anew)).flatten() {
            *out = anew;
            self.raw += own;
        } else if self.no_board && out[h::CALIB_ACTIVE] != 1.0 && out[h::PLANE_ACTIVE] != 1.0 {
            // a dark frame, or nothing can be followed: the engine's pose, of a board that is not to be there, is none. But for a
            // calibration, which is done on one
            without(out, self.follower.as_ref().map_or(0.0, Follower::accepted), false);
        } else {
            // the engine's own points of this frame are what a reader gets
            self.raw += engine.saturating_sub(self.engine_raw);
        }
        self.engine_raw = engine;
        out[h::CLOUD_RAW] = self.raw as f32;
        if let Some(n) = confirmed {
            out[h::CLOUD_POINTS] = n as f32;
        }
    }

    /// How far off what the last frame showed is, by the points found in it, mm.
    pub fn far_mm(&self) -> Option<f64> {
        self.follower.as_ref()?.far_mm
    }

    /// The print's real shape, once found: where each corner is, by its number.
    pub fn shape(&self) -> Option<&Arc<Shape>> {
        self.follower.as_ref()?.shape.as_ref()
    }

    /// The board was seen moved, and may have been ever since the frame of this time, ns: the ones after it are no part of the scan.
    /// Told once.
    pub fn doubt(&mut self) -> Option<i64> {
        self.follower.as_mut()?.doubt.take()
    }

    /// What the fit is to do about the parts of the way not laid on the map, as of the last frame. Told once.
    pub fn parts(&mut self) -> Parts {
        self.follower.as_mut().map_or_else(|| Parts { given_up: true, ..Parts::default() }, |f| std::mem::take(&mut f.for_fit))
    }

    /// With no board: the number of the part of the walk the last pose is in, 0 for the first map; which way is down in its frame; and
    /// where on the first map every part laid so far is, `x_map = r x_part + t`. They are all told each time, so who misses a frame misses
    /// none. In a room with a board it is which way is down alone, for the board may hang on a wall: in the board's frame, but for a part that is not laid on its map
    /// yet, where it is in that part's.
    pub fn part(&self) -> Option<Value> {
        let f = self.follower.as_ref().filter(|f| f.no_board || f.room)?;
        if !f.no_board {
            return f.down().map(|d| json!({"down": d}));
        }
        Some(json!({"part": f.part, "down": f.down(), "laid": f.laid.iter().map(|j| json!({"part": j.part, "r": j.by.r, "t": j.by.t})).collect::<Vec<_>>()}))
    }

    /// Whether the way was lost with the last frame: then somebody else's word on where the camera was is of use ([`Boardless::guess`]).
    pub fn is_lost(&self) -> bool {
        self.follower.as_ref().is_some_and(|f| f.lost && !f.no_board)
    }

    /// Where the camera was at the last frame, board to camera and good to `mm`, by the other phone on the same mount: the next frame is
    /// looked at from there. Nothing is told by it, and nothing is changed while the way is not lost.
    pub fn guess(&mut self, pose: &Pose, mm: f64) {
        self.guarded(|f| f.tracker.iter_mut().for_each(|t| t.guess(pose, mm)));
    }

    /// How it goes, for a program that watches.
    pub fn status(&self) -> Value {
        self.follower.as_ref().map_or_else(|| json!({"pose": Value::Null, "ready": false, "needs_board": !self.no_board, "why": "it failed"}), Follower::status)
    }

    /// The end: what to say of it.
    pub fn close(mut self) -> Vec<String> {
        let said = self.guarded(Follower::close).flatten();
        self.notes.into_iter().chain(said).collect()
    }
}

/// A part of the way that is not laid on the board's map: the scan's frames in it, and the times of the first and the last, s.
#[derive(Clone, Copy, Debug)]
struct Unlaid {
    frames: usize,
    from: f64,
    to: f64,
}

/// A point of the laser's line, as it is found in the picture: where it is in its own row's camera, mm, and how much light it has.
struct LinePoint {
    px: [f32; 2],
    x: V3,
    mass: f32,
}

struct Follower {
    phone: Phone,
    board_s: Option<f64>,
    room: bool,
    no_board: bool,
    best: Option<usize>,
    wait: bool,
    dir: PathBuf,
    /// Where `boardless.json` is.
    folder: PathBuf,
    cfg: Config,
    plane: Option<(V3, f64)>,
    twin: Option<Room>,
    /// The laser's plane its line is held against the twin by: the room's own, where there is one. And where it was seen in this frame.
    sheet: Option<(V3, f64)>,
    on_sheet: Vec<[f32; 2]>,
    /// Whether the engine's lens is the one the tracker was told of.
    lens_ok: bool,
    /// The camera clock's time that is 0 to the tracker, and how far the sensors' clock is ahead of it.
    base: Option<i64>,
    ahead: i64,
    pool: rayon::ThreadPool,
    size: (usize, usize),
    tracker: Option<Tracker>,
    laser: LaserDetector,
    meta: FrameMeta,
    /// The last frame's time that was followed, s.
    last_t: Option<f64>,
    /// When in its exposure a frame was last lit by a flash, and how long. Forgotten when the strobe stops.
    flash: Option<(i64, i64)>,
    /// The time of the last frame a flash was told of, ns.
    flash_ts: Option<i64>,
    far_mm: Option<f64>,
    /// The room lit the last frame, though a flash came in it.
    by_room: bool,
    views: VecDeque<View>,
    new_views: usize,
    finding: Option<JoinHandle<Option<Shape>>>,
    shape: Option<Arc<Shape>>,
    /// The print was moved since: it lies otherwise now, and its shape is to be found again …
    stale: bool,
    /// … and is, but for the board to be in sight; for how many frames it has been.
    next_shape: Option<Shape>,
    in_sight: usize,
    /// Frames in a row that showed the board while there was nothing to follow it by.
    idle: usize,
    scanning: bool,
    /// The next scan is another one: what stands on the board may be, too.
    fresh: bool,
    /// When the board gave the first pose of the map, s; and whether the last frame had no pose.
    began: Option<f64>,
    /// In a room: the walk has left the board, which is only looked at to see whether it is where it was.
    walks: bool,
    /// It was not, or there is none, and it is not looked at any more.
    alone: bool,
    /// Frames in a row in which the board was seen beside where the map has it, or while the way was lost; the least and the most
    /// that was, mm; those in which it lay too far from there; and those in which it was seen since the way was lost, in a row or not.
    beside: (Run, f64, f64),
    carried: usize,
    says: Run,
    /// Since when the map alone gives the pose, the board out of sight.
    away: Option<f64>,
    lost: bool,
    /// The map's points, and how many of them serve for a pose.
    map: (usize, usize),
    /// It has served: a few points fewer do not call the board back.
    served: bool,
    /// How long the board has given poses since, s.
    learnt: f64,
    /// How far the last surest poses of the board were from the map's, mm; and for how many frames the board is asked for it.
    drift: VecDeque<f64>,
    anchor: usize,
    /// How far all of them were, 1 being too far for a board that was not moved; the time of the last frame, ns, where it was in
    /// its place; and since when it may not have been, once it is seen elsewhere.
    aside: VecDeque<f64>,
    agreed: Option<i64>,
    doubt: Option<i64>,
    /// The last pose told, its time, s, and whether it was the board's; for how many frames the board has not been where that
    /// puts it, though it is asked; how often it was moved, when last, s, and how much of the scan was in doubt then, s.
    told: Option<(f64, Pose, bool)>,
    apart: usize,
    moves: usize,
    moved_t: f64,
    left_out_s: f64,
    /// The board's last rotations with their times and how far they may be off, and for how many frames they have not been the
    /// camera's.
    turns: VecDeque<(f64, M3, f64)>,
    moved: usize,
    /// When a hand was last seen to turn it.
    turning: Option<f64>,
    /// The poses told of the last moments, all of one part of the way, and how many of them in a row passed the gate.
    way: VecDeque<(f64, Pose)>,
    way_part: usize,
    good: u32,
    /// Whether the way goes on in a part that is not laid on the map; those there are since the map began; and of those given up
    /// since the scan did: how many, their frames and seconds.
    unlaid: bool,
    parts: BTreeMap<usize, Unlaid>,
    given_up: (usize, usize, f64),
    for_fit: Parts,
    /// The number the tracker gave the first map; that of the part the last pose is in, counted from there, and with no board the parts
    /// laid so far, by the same count.
    /// `gone`: how many numbers were given out before all was begun anew.
    first: usize,
    part: usize,
    gone: usize,
    laid: Vec<Joined>,
    /// How many points of the laser's line the last lit frame had, by the tracker's word; the frames so far; and the last times the
    /// gyroscope and the accelerometer told of, s.
    on_line: usize,
    frames: usize,
    heard: [f64; 2],
    /// Which of the last 30 frames passed it.
    passed: VecDeque<bool>,
    log: Option<BufWriter<File>>,
    /// Frames by the board, by the map, in a part not laid on it then and without a pose since the map began ([`How`]'s order); how
    /// far those by the map were from the board's pose where that is known; what the tracker took, ms.
    counts: [usize; 4],
    off: Vec<f64>,
    ms: Vec<f64>,
    last: Value,
    /// Why nothing is followed, where something is wrong.
    why: Option<String>,
    /// With no board: all that this ever was.
    said: Vec<String>,
    notes: Vec<String>,
    /// What the tracker says is changed by this before it is used.
    #[cfg(test)]
    forge: Option<Box<dyn FnMut(f64, easyscanner_track::tracker::Out) -> easyscanner_track::tracker::Out + Send>>,
}

impl Follower {
    fn new(o: &Options, dir: &Path, config: &Value) -> Result<Follower, String> {
        let phone = Phone::read(&o.phone)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(THREADS).thread_name(|i| format!("boardless-{i}")).build().map_err(|e| format!("boardless: {e}"))?;
        let path = dir.join(LOG_JSONL);
        let log = File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut f = Follower {
            phone,
            board_s: o.board_s.or(o.room.then_some(ROOM_BOARD_S)),
            room: o.room,
            no_board: o.no_board,
            best: o.best,
            wait: o.wait,
            dir: dir.to_path_buf(),
            folder: o.phone.parent().map(Path::to_path_buf).unwrap_or_default(),
            cfg: Config::default(),
            plane: None,
            twin: o.twin.clone(),
            sheet: None,
            on_sheet: Vec::new(),
            lens_ok: false,
            base: None,
            ahead: 0,
            pool,
            size: (0, 0),
            tracker: None,
            laser: LaserDetector::default(),
            meta: FrameMeta::default(),
            last_t: None,
            flash: None,
            flash_ts: None,
            far_mm: None,
            by_room: false,
            views: VecDeque::new(),
            new_views: 0,
            finding: None,
            shape: None,
            stale: false,
            next_shape: None,
            in_sight: 0,
            idle: 0,
            scanning: false,
            fresh: true,
            began: None,
            walks: o.no_board,
            alone: o.no_board,
            beside: (Run::default(), 0.0, 0.0),
            carried: 0,
            says: Run::default(),
            away: None,
            lost: false,
            map: (0, 0),
            served: false,
            learnt: 0.0,
            drift: VecDeque::new(),
            aside: VecDeque::new(),
            agreed: None,
            doubt: None,
            told: None,
            apart: 0,
            moves: 0,
            moved_t: f64::NEG_INFINITY,
            left_out_s: 0.0,
            anchor: 0,
            turns: VecDeque::new(),
            moved: 0,
            turning: None,
            way: VecDeque::new(),
            way_part: 0,
            good: 0,
            unlaid: false,
            parts: BTreeMap::new(),
            given_up: (0, 0, 0.0),
            for_fit: Parts::default(),
            first: 0,
            part: 0,
            laid: Vec::new(),
            gone: 0,
            on_line: 0,
            heard: [f64::NEG_INFINITY; 2],
            frames: 0,
            passed: VecDeque::new(),
            log: Some(BufWriter::new(log)),
            counts: [0; 4],
            off: Vec::new(),
            ms: Vec::new(),
            last: Value::Null,
            why: None,
            said: Vec::new(),
            notes: Vec::new(),
            #[cfg(test)]
            forge: None,
        };
        if config.as_object().is_some_and(|c| !c.is_empty()) {
            f.configure(config);
        }
        Ok(f)
    }

    fn configure(&mut self, config: &Value) {
        match serde_json::from_value::<Config>(config.clone()) {
            Ok(c) => {
                // the sensors stamp the boot clock; a camera that does not lags it by the time the phone has slept
                self.ahead = if c.camera.timestamp_source == "realtime" { 0 } else { c.imu.boot_minus_mono_ns.unwrap_or(0) };
                let of = |b: &BoardSpec| (b.squares_x, b.squares_y, b.square_mm.to_bits(), b.marker_mm.to_bits(), b.dict);
                if of(&c.board) != of(&self.cfg.board) && !self.no_board {
                    // another print, or the same one in other millimetres
                    (self.shape, self.next_shape, self.finding, self.stale) = (None, None, None, false);
                    self.views.clear();
                    self.new_views = 0;
                    self.restart();
                }
                self.cfg = c;
                self.reload();
            }
            Err(e) => self.note(format!("the configuration: {e}")),
        }
    }

    /// Said once, however often it comes up.
    fn note(&mut self, s: String) {
        let s = format!("boardless: {s}");
        if self.notes.len() < 32 && !self.notes.contains(&s) {
            self.notes.push(s);
        }
    }

    /// Said, and in the status while it is so.
    fn amiss(&mut self, s: String) {
        self.why = Some(s.clone());
        if self.no_board {
            // looked for again each second
            if self.said.contains(&s) {
                return;
            }
            self.said.push(s.clone());
        }
        self.note(s);
    }

    /// The engine's calibrations, as it loads them itself.
    fn reload(&mut self) {
        let id = &self.cfg.camera.id;
        let k = config::load_intrinsics(&self.dir, id).map(|f| f.intrinsics());
        let (before, lens) = (self.plane, self.phone.lens());
        let own = self.twin.as_ref().and_then(|_| config::load_plane(&self.folder, id)).filter(|p| p.k.is_none_or(|k| k.same_model(&lens))).map(|p| (p.n, p.d));
        self.plane = if self.no_board {
            // what calibrates it for a room writes no lens with it; the engine's own, taken near the board, is worse. One that cannot be
            // read is being written, or was spoiled: that is no other plane
            let of = |d: &Path| config::load_plane(d, id);
            let fits = |p: &config::SavedPlane| p.k.is_none_or(|k| k.same_model(&lens));
            match of(&self.folder) {
                None if before.is_some() && self.folder.join(config::PLANE_FILE).exists() => before,
                room => {
                    let own = room.filter(fits);
                    let engines = if own.is_none() { of(&self.dir).filter(fits) } else { None };
                    if engines.is_some() {
                        self.note(format!("no {} of this lens beside {PHONE_JSON}: the engine's own is taken, which was found near the board and is worse for a room", config::PLANE_FILE));
                    }
                    own.or(engines).map(|p| (p.n, p.d)).or(before)
                }
            }
        } else {
            config::load_plane(&self.dir, id).filter(|p| k.is_some_and(|k| p.fits(&k))).map(|p| (p.n, p.d))
        };
        self.lens_ok = k.is_some_and(|k| k.same_model(&lens));
        self.sheet = own.or(self.plane);
        self.why = None;
        if k.is_some() && !self.lens_ok {
            self.amiss(format!("the camera's calibration is another than the one of {PHONE_JSON}: run phone.py on the film of this one"));
        }
        if self.no_board {
            if self.plane != before {
                // a map begun by another plane is of another size
                self.restart();
            }
            if let Some(why) = self.lacks(k.is_some()) {
                self.amiss(why);
            }
        }
    }

    /// What a walk with no board lacks to begin; of a lens that is another than the phone's is told elsewhere.
    fn lacks(&self, calibrated: bool) -> Option<String> {
        if !calibrated {
            Some("the engine has no calibration of the camera, so nothing begins".into())
        } else if self.plane.is_none() {
            Some(format!("the laser's plane is not known: no {} of this lens beside {PHONE_JSON} or in the engine's folder. With no board only the laser tells how large things are, so nothing begins", config::PLANE_FILE))
        } else if self.phone.accelerometer.is_none() {
            Some(format!("{PHONE_JSON} does not tell how the accelerometer sits. With no board only that tells which way is down, so nothing begins"))
        } else if self.frames < IDLE {
            None
        } else if self.tracker.is_none() {
            Some("no motion sensors come with the pictures".into())
        } else {
            let quiet = |k: usize| self.last_t.is_some_and(|t| t - self.heard[k] > QUIET_S);
            let of = [(0, "gyroscope", "is not begun again after a loss"), (1, "accelerometer", "does not begin")];
            of.into_iter().find(|s| quiet(s.0)).map(|(_, name, so)| format!("the {name} tells nothing any more, and without it a walk with no board {so}"))
        }
    }

    fn imu(&mut self, kind: i32, ts: &[i64], xyz: &[f32]) {
        if self.tracker.is_none() {
            let g = self.phone.gyroscope;
            let acc = self.phone.accelerometer.map(|a| Inertia::new(Accelerometer::new(a.axes, a.lever_mm, a.late_s)));
            // a camera of the right size comes with the first frame
            let cam = Camera::new(&self.phone.lens(), self.phone.camera.width as usize, self.phone.camera.height as usize);
            let mut opt = match (self.no_board, self.room) {
                (true, _) => TrackOptions::alone(),
                (_, true) => TrackOptions::room(),
                _ => TrackOptions::default(),
            };
            opt.best = self.best.unwrap_or(opt.best);
            let mut tracker = self.pool.install(|| Tracker::new(cam, Some(Gyro::new(g.axes, g.late_s, g.bias)), acc, opt));
            tracker.twin = self.twin.as_ref().map(|t| Twin::new(t.sight.clone(), t.helps));
            self.tracker = Some(tracker);
        }
        let Some(first) = ts.first() else { return };
        let base = *self.base.get_or_insert(first - self.ahead);
        let Some(t) = &mut self.tracker else { return };
        for (t_ns, v) in ts.iter().zip(xyz.chunks_exact(3)) {
            let (at, v) = ((t_ns - self.ahead - base) as f64 * 1e-9, [v[0] as f64, v[1] as f64, v[2] as f64]);
            if let Some(h) = [KIND_GYRO, KIND_ACCEL].iter().position(|k| *k == kind) {
                self.heard[h] = at;
            }
            match kind {
                KIND_GYRO => t.gyro.iter_mut().for_each(|g| g.push(at, v)),
                // m/s2 as Android has it
                KIND_ACCEL => t.inertia.iter_mut().for_each(|i| i.acc.push(at, scale(v, 1000.0))),
                _ => {}
            }
        }
    }

    /// How many points went into the scan by the pose found here, `out` written anew; `None` where it is left as it was.
    fn frame(&mut self, f: &YuvFrame, ts_ns: i64, given: &FrameMeta, cloud: &[Vec<[f32; 3]>], out: &mut Vec<f32>) -> Option<usize> {
        let head = out.get(..h::LEN)?;
        if self.size != (f.width, f.height) {
            (self.size, self.meta) = ((f.width, f.height), FrameMeta::default());
        }
        if !given.is_empty() {
            self.meta = *given;
        }
        self.frames += 1;
        // of a frame that is not followed nothing is known
        self.far_mm = None;
        // a guide may write the room's plane in the middle of a run
        if head[h::EVENTS] as u32 & (ev::INTRINSICS_SAVED | ev::PLANE_SAVED) != 0 || self.no_board && self.frames.is_multiple_of(AGAIN) {
            self.reload();
        }
        // a strobe whose clock is in doubt does not say which flash lit this frame, but one did
        let flash = given.flash_at_ns.zip(given.flash_ns);
        if flash.is_some() && self.flash_ts.is_none() {
            // the first flash: what was seen of the print before, by the room's light and with the hand's blur in it, is worse
            self.views.clear();
            (self.new_views, self.next_shape, self.finding, self.stale) = (0, None, None, true);
        }
        if flash.is_some() {
            (self.flash, self.flash_ts) = (flash, Some(ts_ns));
        } else if self.flash.is_some() && self.flash_ts.is_some_and(|q| (ts_ns - q).abs() > DARK_NS) {
            self.flash = None;
            self.note("the strobe lights no frame any more: they are taken as the room's light shows them".into());
        }
        // of a frame it knows, it also says whether the laser was lit; one it knows and did not light is dark, but where the room did
        self.by_room = given.flash_ns == Some(0);
        let unsure = self.flash.is_some() && flash.is_none() && given.laser.is_none() && !self.by_room;
        if self.flash.is_some() && flash.is_none() && !unsure && !self.by_room {
            return None;
        }
        let meta = match self.flash.filter(|_| unsure) {
            Some((at, long)) => FrameMeta { flash_at_ns: Some(at), flash_ns: Some(long), ..self.meta },
            None => self.meta,
        };
        let head = &out[..h::LEN];
        let (scanning, calibrating) = (head[h::SCAN_ON] == 1.0, head[h::CALIB_ACTIVE] == 1.0);
        if !self.lens_ok || calibrating {
            return None;
        }
        let lens = self.phone.camera;
        if (f.width, f.height) != (lens.width as usize, lens.height as usize) {
            self.amiss(format!("the pictures are {} x {}, and {PHONE_JSON} is for {} x {}: only those are followed", f.width, f.height, lens.width, lens.height));
            return None;
        }
        if scanning && !self.no_board && std::mem::take(&mut self.fresh) {
            // what was put on the board since is not in the old map
            self.restart();
            (self.counts, self.off, self.ms, self.given_up) = ([0; 4], Vec::new(), Vec::new(), (0, 0, 0.0));
        }
        self.scanning = scanning;
        let base = *self.base.get_or_insert(ts_ns);
        let mid = meta.row_time_ns(ts_ns, 0.5 * (f.height as f64 - 1.0), f.height).unwrap_or(ts_ns);
        let t = (mid - base) as f64 * 1e-9;
        if let Some(last) = self.last_t.filter(|l| t <= *l) {
            if last - t > CLOCK_S {
                // the camera's clock began anew, and the sensors' with it
                self.note("the camera's clock went back: everything is found again".into());
                (self.tracker, self.base, self.last_t, self.agreed) = (None, None, None, None);
                self.restart();
            }
            return None;
        }
        self.last_t = Some(t);
        let readout = meta.skew().unwrap_or(0) as f64 * 1e-9;
        self.walks |= self.room && self.blind(t);
        let by_board = if self.alone { None } else { self.by_board(out, t, readout) };
        // where the board is seen, how far off, mm and deg, tells that it was moved, and in how many frames in a row once it is asked
        let seen = by_board.filter(|_| !self.walks).map(|q| (q.pose, ELSEWHERE_MM.max(ELSEWHERE_MM_DEG * q.turn_deg), MOVED_DEG + 3.0 * q.turn_deg, MOVED_FRAMES)).or_else(|| {
            let whole = !self.walks && !unsure && out[h::DETECTED] == 1.0 && out[h::POSE_FROM_MARKERS] != 1.0 && layer_points(out, layer::CORNERS).len() >= VIEW_CORNERS;
            whole.then(|| (pose_of(out), ELSEWHERE_FLAT.0, ELSEWHERE_FLAT.1, DRIFT_FRAMES))
        });
        if self.shape.is_none() && !self.no_board || out[h::PLANE_ACTIVE] == 1.0 {
            return None;
        }
        let (loose, firm) = if readout == 0.0 { (LOOSE_DEG, FIRM_DEG) } else { (LOOSE_ROLLING_DEG, FIRM_ROLLING_DEG) };
        let sure = by_board.filter(|b| b.turn_deg < loose);
        if self.began.is_none() {
            if !self.no_board {
                sure.as_ref()?;
            }
            self.began = Some(t);
        }
        let blind = self.walks || self.blind(t);
        let ask = self.stale || self.learnt < LEARN_S || self.lost || self.unlaid || self.anchor > 0 || self.map.1 < ENOUGH;
        // it gives none while it seems moved: by the first the map would be laid on its new place, and nothing be noticed
        let astray = ask && !blind && seen.is_some_and(|(q, mm, deg, _)| self.astray(&q, mm, deg, t));
        self.apart = if astray { self.apart + 1 } else { 0 };
        let board = sure.filter(|_| ask && !blind && !astray).map(|b| (b.pose, b.motion));
        if board.is_some() {
            // a gap is no learning, nor is what the board says by the shape it had before it was moved
            if !self.stale {
                self.learnt += (t - self.way.back().map_or(t, |w| w.0)).clamp(0.0, 0.1);
            }
            self.anchor = self.anchor.saturating_sub(1);
        }
        let lit = self.cfg.laser.enabled && given.laser != Some(false);
        let stripe = lit.then(|| stripe_mask(f, self.cfg.laser.laser_color()));
        let line = if lit && (self.no_board || !unsure && !self.room) { self.line(f) } else { Vec::new() };
        let laser = line.iter().filter(|_| !unsure).map(|p| Lit { px: p.px.map(f64::from), x: p.x }).collect();
        let tracker = self.tracker.as_mut()?;
        if !self.no_board {
            // in a room its own way of going on, `bridge`, does that
            tracker.opt.anew = if self.plane.is_some() && !self.room { ANEW } else { 0 };
        }
        // `home` hears what the board says in this frame
        let asked = self.walks && !self.alone && self.lost;
        self.says = match (asked, &sure) {
            (false, _) => Run::default(),
            (true, None) => self.says,
            (true, Some(_)) => self.says.and(t),
        };
        tracker.opt.search = !asked || sure.is_none() || self.says.frames == 1 || self.says.lasts() >= BOARD_SAYS_S;
        let grey = Grey { w: f.width, h: f.height, px: f.y.chunks(f.y_stride).take(f.height).flat_map(|r| &r[..f.width]).copied().collect() };
        let o = self.pool.install(|| tracker.step(Frame { t, readout, grey, stripe, laser }, board, None));
        #[cfg(test)]
        let o = match &mut self.forge {
            Some(f) => f(t, o),
            None => o,
        };
        if lit {
            self.on_line = tracker.line();
        }
        let motion = match (&o.pose, &board) {
            (Some(_), Some((_, m))) => *m,
            (Some(p), None) if readout != 0.0 => tracker.moving(p, t, readout),
            _ => STILL,
        };
        self.far_mm = Some(o.far_mm).filter(|v| *v > 0.0);
        let (points, known, _) = tracker.size();
        self.map = (points, known);
        self.lost = o.how == How::Lost;
        self.away = if o.how == How::Map && sure.is_none() { self.away.or(Some(t)) } else { None };
        self.unlaid = o.how == How::Apart || tracker.apart();
        if self.no_board && o.how != How::Apart && !tracker.apart() {
            self.first = o.part;
        }
        self.told = o.pose.filter(|_| o.how != How::Apart).map(|p| (t, p, o.how == How::Board)).or(self.told);
        self.join(&o.joined, o.part, t);
        self.served |= !self.needs_board();
        self.counts[o.how as usize] += 1;
        self.ms.push(o.ms);
        let b = self.cfg.board;
        let apart = |q: &Pose| o.pose.as_ref().filter(|_| o.how == How::Map).map(|p| board::off(p, q, b.width_mm(), b.height_mm()));
        let off = by_board.and_then(|q| apart(&q.pose));
        self.off.extend(off);
        let mut elsewhere = seen.is_some_and(|s| self.apart >= s.3);
        if let Some((d, mm)) = seen.filter(|_| !blind).and_then(|(q, mm, ..)| Some((apart(&q)?, mm))) {
            let middle = |of: &VecDeque<f64>| median(&mut of.iter().copied().collect::<Vec<_>>());
            if by_board.is_some_and(|q| q.turn_deg < firm) {
                self.drift.push_back(d);
                if self.drift.len() >= DRIFT_FRAMES {
                    if middle(&self.drift) > DRIFT_MM {
                        self.anchor = DRIFT_FRAMES;
                        self.drift.clear();
                    } else {
                        self.drift.pop_front();
                    }
                }
            }
            self.aside.push_back(d / mm);
            if self.aside.len() >= DRIFT_FRAMES {
                elsewhere |= middle(&self.aside) > 1.0;
                self.aside.pop_front();
            }
        }
        if o.how == How::Board || !blind && sure.is_some() && off.is_some_and(|d| d < 0.5 * ELSEWHERE_MM) {
            self.agreed = Some(ts_ns);
        }
        let rms = if o.how == How::Board { by_board.map_or(f64::NAN, |b| b.px) } else { o.rms };
        let mut own = Some(0);
        // the engine may have a pose where none is told here. It is not taken where the board is to give none, nor where the engine
        // was not told of the flash and took the picture for one read row after row
        let engines = !(blind || unsure);
        let verdict = match &o.pose {
            Some(p) if o.how == How::Apart && !self.no_board => {
                let v = self.judge(p, t, unsure);
                self.pass(false);
                if engines && out[h::DETECTED] == 1.0 {
                    own = None;
                } else {
                    without(out, self.accepted(), true);
                    self.hold(o.part, p, &motion, o.sure_mm, v, &line, t, f.height);
                }
                v
            }
            Some(p) => {
                let v = self.gate(p, t, unsure);
                own = Some(self.place(f, given, p, &motion, o.how, rms, o.sure_mm, v, &line, cloud, out));
                v
            }
            None => {
                self.good = 0;
                self.way.clear();
                self.pass(false);
                if engines {
                    own = None;
                } else {
                    without(out, self.accepted(), !self.no_board);
                    if self.no_board {
                        // while the map grows it is seen where the line falls
                        let mut o = Rewrite { out: std::mem::take(out) };
                        o.line(&mut line.iter().map(|p| p.px).collect(), lit);
                        *out = o.out;
                    }
                }
                Verdict::Reject(Reject::NoPose)
            }
        };
        let against = if self.twin.is_some() && lit && !unsure { self.line_against_twin(f, readout, o.pose.is_some()) } else { Value::Null };
        let round = |v: f64, k: f64| if v.is_finite() { json!((v * k).round() / k) } else { Value::Null };
        // a first map begun again is another world than the one before
        let how = if self.no_board && o.how == How::Map && self.part > 0 { How::Apart } else { o.how };
        self.last = json!({
            "pose": how, "points": o.points, "looked": o.looked, "left": o.left, "ms": round(o.ms, 10.0), "sure_mm": round(o.sure_mm, 100.0),
            "off_mm": off.map(|v| round(v, 100.0)),
        });
        let mut line = json!({"ts_ns": ts_ns, "t_s": round(t, 1e6), "gate": verdict.name(), "wide": o.wide, "kept": o.kept, "px": round(rms, 1000.0),
            "board_deg": by_board.map(|b| round(b.turn_deg, 1000.0))});
        if let (Some(l), Some(m)) = (line.as_object_mut(), self.last.as_object()) {
            l.extend(m.clone());
            if let Some(p) = o.pose {
                l.extend([("r".into(), json!(p.r)), ("t".into(), json!(p.t))]);
            }
            if o.how == How::Apart || self.no_board {
                l.insert("part".into(), json!(self.part));
            }
            if self.no_board || self.room {
                l.insert("down".into(), json!(self.down()));
            }
            if self.twin.is_some() {
                l.extend([("twin".into(), short(json!(o.twin))), ("twin_line".into(), against)]);
            }
        }
        self.say(&line);
        if elsewhere {
            self.moved_board(t, self.agreed);
        }
        if self.walks && !self.alone {
            self.home(t, sure, o.pose.filter(|_| o.how == How::Map));
        }
        own
    }

    /// Whether the seconds are over in which the board gives poses. In a room, which is not shown it again, they are not before
    /// the map can do without it: it has learnt long enough, or it does without it already.
    fn blind(&self, t: f64) -> bool {
        let stands = || self.map.1 >= ENOUGH && (self.learnt >= LEARN_S || self.away.is_some_and(|a| t - a > AWAY_S));
        self.board_s.zip(self.began).is_some_and(|(s, began)| t - began > s) && (!self.room || stands())
    }

    /// Whether the board must be shown for the scan to go on without it later.
    fn needs_board(&self) -> bool {
        // to try it out it may be taken away sooner, and gives nothing more then
        let over = self.last_t.is_some_and(|t| self.blind(t));
        !self.no_board && (self.fresh || self.stale || !self.served && (self.shape.is_none() || self.began.is_none() || self.learnt < LEARN_S && !over || self.map.1 < ENOUGH))
    }

    /// Whether the board, seen at `t` again after frames it gave no pose of, is not where the last pose told and the sensors since
    /// put it, by more than `mm` or `deg`. Once the way is lost only its turn says so: how far the camera went is not known then,
    /// and how it turned is.
    fn astray(&self, q: &Pose, mm: f64, deg: f64, t: f64) -> bool {
        let (Some((t0, last, by_board)), Some(k)) = (self.told, &self.tracker) else { return false };
        // nor is it in a part of the way that is not laid on the map
        let adrift = self.lost || self.unlaid;
        let Some(g) = k.gyro.as_ref().filter(|g| (adrift || !by_board) && g.covers(t0, t)) else { return false };
        let r = mat_mul(&g.turn(t0, t), &last.r);
        if adrift {
            return norm(log(&mat_mul(&q.r, &transpose(&r)))).to_degrees() > deg + GYRO_DEG_S * (t - t0);
        }
        let speed = mat_t_vec(&last.r, k.moving(&last, t, 0.0).v);
        let here = Pose { r, t: scale(mat_vec(&r, add(last.camera_position(), scale(speed, t - t0))), -1.0) };
        let b = self.cfg.board;
        board::off(&here, q, b.width_mm(), b.height_mm()) > mm
    }

    /// On a walk through a room: the board, seen in this frame or not, and the pose by the map. Where it lies near where the map has
    /// it, the map has drifted, and where the way is lost nothing says better where the camera is: all goes on from the board, the
    /// map begun anew. Where it lies far from there it was carried away, and it is not believed any more.
    fn home(&mut self, t: f64, seen: Option<Seen>, map: Option<Pose>) {
        let Some(b) = seen else {
            (self.beside, self.carried) = Default::default();
            return;
        };
        let size = self.cfg.board;
        let mm = map.as_ref().map(|p| board::off(p, &b.pose, size.width_mm(), size.height_mm()));
        let far = match (&map, mm) {
            (Some(p), Some(mm)) => mm > FAR_MM || norm(log(&mat_mul(&b.pose.r, &transpose(&p.r)))).to_degrees() > FAR_DEG,
            _ => self.astray(&b.pose, FAR_MM, FAR_DEG, t),
        };
        if far {
            (self.beside, self.carried) = (Default::default(), self.carried + 1);
            if self.carried >= HOME_FRAMES {
                self.alone = true;
                self.say(&json!({"t_s": t, "event": "the board was carried away"}));
                self.note("the board is not where it was: in this walk it is not looked at any more".into());
            }
            return;
        }
        let d = mm.unwrap_or(0.0);
        let (run, lo, hi) = (self.beside.0.and(t), self.beside.1, self.beside.2);
        let (lo, hi) = if run.frames == 1 { (d, d) } else { (lo.min(d), hi.max(d)) };
        // `turned_by_hand` had an earlier frame to go by in this one, and saw a turn that the gyroscope did not feel; one that has stopped feels nothing,
        // and what was seen before that says nothing of now
        let felt = self.tracker.as_ref().and_then(|k| k.gyro.as_ref()).is_some_and(|g| g.covers(t - MOVED_S, t));
        let turns = felt && self.moved > 0 && self.turns.front().is_some_and(|q| t - q.0 >= MOVED_S);
        // near enough, or in a hand: begun to be counted again
        self.beside = if map.is_some() && d < HOME_MM || hi - lo > HOME_STILL_MM || map.is_none() && turns { Default::default() } else { (run, lo, hi) };
        self.carried = 0;
        let run = self.beside.0;
        if run.frames >= HOME_FRAMES || map.is_none() && run.frames >= LOST_FRAMES && run.lasts() >= LOST_S {
            self.say(&json!({"t_s": t, "event": "on from the board", "off_mm": mm}));
            self.note(match mm {
                Some(mm) => format!("the board was seen again {mm:.0} mm from where the map had it: the walk goes on from it"),
                None => "the way was lost, and is found again by the board".into(),
            });
            self.restart();
        }
    }

    /// A hand moved the board: it lies otherwise, and what stands about it is elsewhere. `since`: the last frame's time, ns, it was
    /// in its place for sure.
    fn moved_board(&mut self, t: f64, since: Option<i64>) {
        self.say(&json!({"t_s": t, "event": "the board was turned by hand", "since_ns": since}));
        self.doubt = since;
        let left_out_s = since.zip(self.base).map_or(0.0, |(s, b)| (t - (s - b) as f64 * 1e-9).max(0.0));
        if self.stale && (0.0..1.0).contains(&(t - self.moved_t)) {
            // the same hand, still at it
            self.left_out_s = left_out_s.max(self.left_out_s + t - self.moved_t);
        } else {
            self.note("the board was moved by hand: what stands about it is mapped anew, and the scan goes on for what moved with it".into());
            (self.moves, self.left_out_s) = (self.moves + 1, left_out_s);
        }
        self.moved_t = t;
        self.restart();
        self.views.clear();
        (self.new_views, self.stale, self.next_shape, self.finding) = (0, true, None, None);
    }

    /// A line of the log.
    fn say(&mut self, line: &Value) {
        if self.log.as_mut().is_some_and(|l| writeln!(l, "{line}").is_err()) {
            self.log = None;
            self.note(format!("{LOG_JSONL} cannot be written"));
        }
    }

    /// The line of the laser in the whole picture: where the volume it is looked for in is seen is not known before the pose is.
    fn line(&mut self, f: &YuvFrame) -> Vec<LinePoint> {
        let (Some((n, d)), p) = (self.plane, self.laser_params()) else { return Vec::new() };
        let (mut px, mut line) = (Vec::new(), Vec::new());
        if self.laser.detect(f, &Roi::full(f.width, f.height), &p, &mut px) {
            let mass = self.laser.masses();
            stripe::to_laser_plane(&px, &self.phone.lens(), n, d, |i, x| line.push(LinePoint { px: px[i], x, mass: mass.get(i).copied().unwrap_or(0.0) }));
        }
        line
    }

    /// The laser's line of this frame against the room's twin, by the pose the camera is believed to have. `placed`: it was looked for.
    fn line_against_twin(&mut self, f: &YuvFrame, readout: f64, placed: bool) -> Value {
        let Some((n, d)) = self.sheet else { return Value::Null };
        let mut px = std::mem::take(&mut self.on_sheet);
        if !placed && !self.laser.detect(f, &Roi::full(f.width, f.height), &self.laser_params(), &mut px) {
            return Value::Null;
        }
        let mut line = Vec::with_capacity(px.len());
        stripe::to_laser_plane(&px, &self.phone.lens(), n, d, |i, x| line.push(Lit { px: px[i].map(f64::from), x }));
        self.tracker.as_ref().and_then(|t| t.line_against_twin(&line, readout)).map_or(Value::Null, |l| short(json!(l)))
    }

    fn laser_params(&self) -> LaserParams {
        LaserParams { color: self.cfg.laser.laser_color(), thresh: self.cfg.laser.thresh, min_sat: self.cfg.laser.min_sat, ..LaserParams::default() }
    }

    /// Parts of the way were laid on the map, and the pose of this frame, at `t`, is in the part `now`.
    fn join(&mut self, joined: &[Joined], now: usize, t: f64) {
        for j in joined {
            let part = self.count(j.part);
            self.say(&json!({"t_s": t, "event": "joined", "part": part, "r": j.by.r, "t": j.by.t}));
            self.parts.remove(&j.part);
            if self.no_board {
                self.laid.push(Joined { part, by: j.by });
            }
        }
        self.part = self.count(now);
        // how fast the camera goes is told from poses of one frame
        if let Some(j) = joined.iter().find(|j| j.part == self.way_part) {
            self.way.iter_mut().for_each(|w| w.1 = j.pose(&w.1));
        } else if now != self.way_part {
            self.way.clear();
            self.good = 0;
        }
        self.way_part = now;
        self.for_fit.joined.extend(joined);
    }

    /// Which way is down in the frame of the map in hand, a unit vector.
    fn down(&self) -> Option<V3> {
        self.tracker.as_ref().and_then(Tracker::down)
    }

    /// A part's number, that of the first map being 0: where all was begun anew the tracker counts on. With a board, its own number.
    fn count(&self, part: usize) -> usize {
        self.gone + part.saturating_sub(self.first)
    }

    /// A frame of a part that is not laid on the map, at `pose` in it, for the fit to keep.
    #[allow(clippy::too_many_arguments)]
    fn hold(&mut self, part: usize, pose: &Pose, motion: &Motion, sure_mm: f64, verdict: Verdict, line: &[LinePoint], t: f64, height: usize) {
        let e = self.parts.entry(part).or_insert(Unlaid { frames: 0, from: t, to: t });
        if !self.scanning {
            return;
        }
        if e.frames == 0 {
            e.from = t;
        }
        (e.frames, e.to) = (e.frames + 1, t);
        let Some((n, _)) = self.plane else { return };
        let kept = line.iter().filter(|p| gate::point_fate(&self.cfg.gate, verdict, p.x, n, p.mass) == PointFate::Kept);
        let points: Vec<_> = kept.map(|p| (p.px, motion.of_row(p.x, p.px[1] as f64, height))).collect();
        if !points.is_empty() {
            self.for_fit.held = Some(Held { part, pose: *pose, sigma_mm: MAP_MM.hypot(if sure_mm.is_finite() { sure_mm } else { MAP_MM }), points });
        }
    }

    /// The map a part could have been laid on is no more.
    fn give_up(&mut self) {
        (self.for_fit.given_up, self.for_fit.held, self.unlaid) = (true, None, false);
        if self.parts.is_empty() {
            return;
        }
        self.say(&json!({"t_s": self.last_t, "event": "the parts not joined are given up", "parts": self.parts.keys().collect::<Vec<_>>()}));
        for p in std::mem::take(&mut self.parts).into_values().filter(|p| p.frames > 0) {
            let g = &mut self.given_up;
            *g = (g.0 + 1, g.1 + p.frames, g.2 + p.to - p.from);
        }
    }

    /// The map anew, from the board's next pose on; with no board, from the next picture that shows the line.
    fn restart(&mut self) {
        self.give_up();
        if let Some(t) = &mut self.tracker {
            t.forget();
        }
        (self.beside, self.carried, self.says) = Default::default();
        (self.began, self.walks, self.alone, self.away, self.learnt, self.lost, self.anchor, self.good, self.map) = (None, self.no_board, self.no_board, None, 0.0, false, 0, 0, (0, 0));
        // the numbers go on, for who reads them knows only by them that it is another map
        self.gone = if self.counts[How::Map as usize] + self.counts[How::Apart as usize] > 0 { self.part + 1 } else { 0 };
        (self.first, self.part, self.laid) = (0, self.gone, Vec::new());
        self.served = false;
        self.way.clear();
        self.way_part = 0;
        self.drift.clear();
        self.aside.clear();
        (self.told, self.apart) = (None, 0);
        self.last = Value::Null;
    }

    /// Whether a hand turns the board seen at `t`: the gyroscope did not feel that turn.
    fn turned_by_hand(&mut self, seen: &Seen, t: f64) -> bool {
        // in a walk that is lost a frame may take longer than all that is looked back over at the camera's pace
        let back = if self.walks { BREAK_S } else { 2.0 * MOVED_S };
        while self.turns.front().is_some_and(|q| t - q.0 > back || q.0 >= t) {
            self.turns.pop_front();
        }
        self.turns.push_back((t, seen.pose.r, seen.turn_deg));
        let before = self.turns.iter().rev().find(|q| t - q.0 >= MOVED_S);
        if let (Some((t0, r0, deg)), Some(g)) = (before, self.tracker.as_ref().and_then(|k| k.gyro.as_ref()))
            && g.covers(*t0, t)
        {
            let apart = norm(log(&mat_mul(&mat_mul(&seen.pose.r, &transpose(r0)), &transpose(&g.turn(*t0, t))))).to_degrees();
            self.moved = if apart > MOVED_DEG + 3.0 * deg.hypot(seen.turn_deg) { self.moved + 1 } else { 0 };
            if self.moved > 1 {
                self.turning = Some(t);
            }
        }
        self.moved >= MOVED_FRAMES
    }

    /// The board's pose in this frame by the print's shape; the frame joins the views the shape is found from.
    fn by_board(&mut self, out: &[f32], t: f64, readout: f64) -> Option<Seen> {
        if self.finding.as_ref().is_some_and(|j| self.wait || j.is_finished()) {
            self.next_shape = self.finding.take().and_then(|j| j.join().ok()).flatten();
            if self.next_shape.is_none() {
                self.note("the print's shape was not found from its views: more are taken".into());
            }
            self.new_views = 0;
        }
        self.in_sight = if out[h::DETECTED] == 1.0 { self.in_sight + 1 } else { 0 };
        if self.in_sight >= IN_SIGHT || self.shape.is_none() {
            self.take_shape(t);
        }
        if out[h::DETECTED] != 1.0 || out[h::POSE_FROM_MARKERS] == 1.0 {
            return None;
        }
        let drawn = !layer_points(out, layer::CORNERS).is_empty();
        if drawn && self.tracker.is_some() {
            (self.idle, self.why) = (0, None);
        } else {
            self.idle += 1;
        }
        if self.idle >= IDLE {
            self.amiss(if drawn { "no motion sensors come with the pictures" } else { "the engine does not draw the board's corners (draw.corners)" }.into());
        }
        let tracker = self.tracker.as_ref()?;
        let b = self.cfg.board;
        let squares = [b.squares_x, b.squares_y].map(|n| n.max(0) as usize);
        let cam = tracker.camera();
        let start = pose_of(out);
        // the way so far tells the speed a little, while there is one
        let m = if readout == 0.0 { STILL } else { tracker.moving(&start, t, readout) };
        let slow = norm(m.v) < HAND_MM_S;
        let (m, speed) = if self.began.is_some() && !self.lost && slow { (m, SPEED_MM_S) } else { (Motion { v: [0.0; 3], ..m }, HAND_MM_S) };
        let px: Vec<V2> = layer_points(out, layer::CORNERS).iter().map(|p| p.map(f64::from)).collect();
        let corners = board::numbered(cam, &start, &m, squares, b.square_mm as f64, &px);
        let by = self.shape.as_ref().and_then(|s| s.pose(cam, &corners, &start, &m, speed));
        if by.is_some_and(|b| self.turned_by_hand(&b, t)) && !self.walks {
            if self.moved == MOVED_FRAMES {
                // it was seen to begin
                let began = self.base.map(|b| b + ((t - 2.0 * MOVED_S) * 1e9) as i64);
                self.moved_board(t, began.max(self.agreed));
            } else {
                self.restart();
                self.views.clear();
                self.new_views = 0;
            }
            return None;
        }
        if corners.len() >= VIEW_CORNERS {
            let far = self.views.back().is_none_or(|v| {
                norm(log(&mat_mul(&start.r, &transpose(&v.pose.r)))).to_degrees() > VIEW_DEG || norm(sub(start.camera_position(), v.pose.camera_position())) > VIEW_MM
            });
            if far {
                self.views.push_back(View { pose: start, corners, motion: Motion { v: [0.0; 3], ..m } });
                self.new_views += 1;
                if self.views.len() > VIEWS {
                    self.views.pop_front();
                }
            }
        }
        if (self.shape.is_none() || self.stale) && self.finding.is_none() && self.next_shape.is_none() && self.new_views >= VIEWS {
            self.find_shape();
        }
        by
    }

    /// The shape found last is the print's from here on. The poses by it are other ones, by up to a few tenths of a millimetre,
    /// so the map begins anew.
    fn take_shape(&mut self, t: f64) {
        let Some(s) = self.next_shape.take() else { return };
        let up = s.x.iter().zip(&s.found).filter(|(_, f)| **f).map(|(x, _)| -x[2]);
        let (lo, hi) = up.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), z| (a.min(z), b.max(z)));
        self.notes.push(format!("boardless: the print lies {lo:+.1} to {hi:+.1} mm off flat; its corners agree to {:.2} px, {:.2} if it were flat", s.px, s.flat_px));
        self.say(&json!({"t_s": t, "event": "the print's shape", "px": s.px, "flat_px": s.flat_px, "x": s.x, "found": s.found}));
        self.shape = Some(Arc::new(s));
        self.stale = false;
        // the same board has another turn by it
        self.turns.clear();
        self.moved = 0;
        self.restart();
    }

    fn find_shape(&mut self) {
        let Some(cam) = self.tracker.as_ref().map(|t| t.camera().clone()) else { return };
        let b = self.cfg.board;
        let drawn = board::drawn([b.squares_x, b.squares_y].map(|n| n.max(0) as usize), b.square_mm as f64);
        let views: Vec<View> = self.views.iter().cloned().collect();
        self.finding = std::thread::Builder::new().name("print-shape".into()).spawn(move || board::shape(&cam, &drawn, &views)).ok();
    }

    fn pass(&mut self, it: bool) {
        self.passed.push_back(it);
        if self.passed.len() > 30 {
            self.passed.pop_front();
        }
    }

    /// The share of the last frames whose points entered the cloud, %.
    fn accepted(&self) -> f64 {
        100.0 * self.passed.iter().filter(|p| **p).count() as f64 / self.passed.len().max(1) as f64
    }

    /// May the laser points of a frame at `pose` enter the cloud? The engine's rules on motion, over the poses told here.
    /// `unsure`: it is not known whether the laser was lit in it.
    fn gate(&mut self, pose: &Pose, t: f64, unsure: bool) -> Verdict {
        let v = self.judge(pose, t, unsure);
        self.pass(v.is_accept());
        v
    }

    fn judge(&mut self, pose: &Pose, t: f64, unsure: bool) -> Verdict {
        let g = self.cfg.gate;
        while self.way.front().is_some_and(|w| t - w.0 > SPEED_S || w.0 >= t) {
            self.way.pop_front();
        }
        self.way.push_back((t, *pose));
        if unsure {
            return Verdict::Reject(Reject::Unpredictable);
        }
        if !g.enabled {
            return Verdict::Accept;
        }
        let why = match self.rates() {
            None => Some(Reject::Settling),
            Some((mm, _)) if mm > self.limits().0 => Some(Reject::Moving),
            Some((_, deg)) if deg > self.limits().1 => Some(Reject::Turning),
            _ => None,
        };
        self.good = if why.is_some() { 0 } else { self.good + 1 };
        match why {
            Some(r) => Verdict::Reject(r),
            None if self.good <= g.recover_frames => Verdict::Reject(Reject::Recovering),
            None => Verdict::Accept,
        }
    }

    /// How fast it may, mm/s and deg/s.
    fn limits(&self) -> (f64, f64) {
        let g = &self.cfg.gate;
        let most = if self.flash.is_some() && !self.by_room { FLASHED } else { (0.0, 0.0) };
        (g.max_speed_mm_s.max(most.0), g.max_turn_deg_s.max(most.1))
    }

    /// How fast the camera goes and turns, mm/s and deg/s.
    fn rates(&self) -> Option<(f64, f64)> {
        let ((t0, a), (t1, b)) = (self.way.front()?, self.way.back()?);
        let dt = t1 - t0;
        (dt > SPEED_S / 3.0).then(|| (norm(sub(b.camera_position(), a.camera_position())) / dt, norm(log(&mat_mul(&b.r, &transpose(&a.r)))).to_degrees() / dt))
    }

    /// Writes `out` anew by the pose found; how many points went into the scan.
    #[allow(clippy::too_many_arguments)]
    fn place(&mut self, f: &YuvFrame, given: &FrameMeta, pose: &Pose, motion: &Motion, how: How, rms: f64, sure_mm: f64, verdict: Verdict, line: &[LinePoint], cloud: &[Vec<[f32; 3]>], out: &mut Vec<f32>) -> usize {
        let b = self.cfg.board;
        let k = self.phone.lens();
        let vol = volume(&self.cfg);
        let mut o = Rewrite::of(out, !self.no_board);
        let by_map = how != How::Board;
        let (c, e) = (pose.camera_position(), euler_xyz_deg(&transpose(&pose.r)));
        for a in 0..3 {
            o.set(h::CAM_X + a, c[a]);
            o.set(h::ROLL + a, e[a]);
        }
        o.set(h::DETECTED, 1.0);
        // with no board: to what the laser lights
        o.set(h::DISTANCE, if self.no_board { depth(line) } else { norm(pose.to_cam([0.5 * b.width_mm(), 0.5 * b.height_mm(), 0.0])) });
        o.set(h::REPROJ_RMS, rms);
        o.set(h::POSE_FROM_MARKERS, by_map as u8 as f64);
        if by_map {
            o.set(h::POSE_SIGMA_MM, MAP_MM.hypot(sure_mm));
            o.set(h::POSE_MARGIN, f64::NAN);
        }
        if let Some((mm, deg)) = self.rates() {
            o.set(h::CAM_SPEED, mm);
            o.set(h::CAM_TURN, deg);
        }
        o.set(h::GATE_REASON, verdict.code());
        o.set(h::GATE_GOOD_RUN, self.good as f64);
        o.set(h::GATE_ACCEPT_PCT, self.accepted());

        if !self.no_board {
            self.draw(&mut o, pose, &vol, cloud);
        }

        // the stripe, where the working volume is by this pose; as the engine does it
        let mut px = Vec::new();
        let lit = self.cfg.laser.enabled && given.laser != Some(false);
        let p = self.laser_params();
        let roi = if self.room { Some(Roi::full(f.width, f.height)) } else { vol.roi(pose, &k, f.width, f.height) };
        let found = if self.no_board {
            // it was looked for in the whole picture already
            px.extend(line.iter().map(|p| p.px));
            !px.is_empty()
        } else {
            lit && roi.is_some_and(|roi| self.laser.detect(f, &roi, &p, &mut px))
        };
        if !found {
            px.clear();
        }
        if self.twin.is_some() {
            self.on_sheet.clone_from(&px);
        }
        let mut layers: [Vec<[f32; 2]>; 4] = Default::default();
        let mut counts = PointCounts::default();
        if let Some((n, d)) = self.plane.filter(|_| !self.room) {
            let mass = self.laser.masses();
            let mut inside: Vec<Option<PointFate>> = vec![None; px.len()];
            stripe::to_laser_plane(&px, &k, n, d, |i, x| {
                if vol.contains(pose, pose.to_board(motion.of_row(x, px[i][1] as f64, f.height))) {
                    let fate = gate::point_fate(&self.cfg.gate, verdict, x, n, mass.get(i).copied().unwrap_or(0.0));
                    inside[i] = Some(fate);
                    counts.add(fate);
                }
            });
            for (q, fate) in px.iter().zip(inside) {
                layers[match fate {
                    None => 0,
                    Some(PointFate::FrameGated) => 1,
                    Some(PointFate::PointGated(_)) => 2,
                    Some(PointFate::Kept) => 3,
                }]
                .push(*q);
            }
            for (kind, l) in [layer::LASER_OUT, layer::LASER_FRAME_GATED, layer::LASER_POINT_GATED, layer::LASER_IN].into_iter().zip(&mut layers) {
                o.points(kind, l);
            }
            o.set(h::LASER_POINTS, px.len() as f64);
            o.set(h::LASER_STATE, if found { 2.0 } else if lit { 1.0 } else { 0.0 });
        } else {
            o.line(&mut px, lit);
        }
        o.set(h::IN_VOLUME, (counts.kept + counts.gated()) as f64);
        o.set(h::GATE_GATED, counts.gated() as f64);
        *out = o.out;
        if self.scanning { counts.kept } else { 0 }
    }

    /// The board and what was scanned on it, seen from `pose`.
    fn draw(&self, o: &mut Rewrite, pose: &Pose, vol: &Volume, cloud: &[Vec<[f32; 3]>]) {
        let (b, k) = (self.cfg.board, self.phone.lens());
        let draw = self.cfg.draw;
        let (nx, ny, sq) = (b.squares_x.max(0) as usize, b.squares_y.max(0) as usize, b.square_mm as f64);
        let mut segs = Vec::new();
        if draw.grid {
            overlay::board_grid(&k, pose, nx, ny, sq, &mut segs);
            o.segments(layer::GRID, &mut segs);
        }
        overlay::board_outline(&k, pose, nx, ny, sq, &mut segs);
        o.segments(layer::OUTLINE, &mut segs);
        if draw.axes {
            for (kind, seg) in [layer::AXIS_X, layer::AXIS_Y, layer::AXIS_Z].into_iter().zip(overlay::axes(&k, pose, 0.5 * b.width_mm().min(b.height_mm()))) {
                segs.extend(seg);
                o.segments(kind, &mut segs);
            }
        }
        if draw.volume {
            overlay::volume_edges(&k, pose, vol, 4, &mut segs);
            o.segments(layer::VOLUME, &mut segs);
        }
        if draw.cloud {
            let mut pts = Vec::new();
            for (kind, dots) in layer::CLOUD_BY_LEVEL.into_iter().zip(cloud) {
                overlay::project_points(&k, pose, dots, &mut pts);
                o.points(kind, &mut pts);
            }
        }
    }

    fn status(&self) -> Value {
        let mut s = self.last.clone();
        if s.is_null() {
            s = json!({"pose": Value::Null});
        }
        s["ready"] = json!(if self.no_board { self.lens_ok && self.tracker.is_some() && self.lacks(true).is_none() } else { self.shape.is_some() });
        s["needs_board"] = json!(self.needs_board());
        s["limits"] = json!(self.limits());
        s["learnt_s"] = json!(self.learnt.min(LEARN_S).round());
        s["why"] = json!(self.why);
        s["views"] = json!(if self.shape.is_some() && !self.stale { VIEWS } else { self.new_views.min(VIEWS) });
        s["views_needed"] = json!(VIEWS);
        (s["moved"], s["left_out_s"]) = (json!(self.moves), json!((self.left_out_s * 10.0).round() / 10.0));
        s["turning"] = json!(self.last_t.zip(self.turning).is_some_and(|(t, q)| (0.0..TURNING_S).contains(&(t - q))));
        let [board, map, apart, lost] = self.counts;
        s["frames"] = json!({"board": board, "map": map, "apart": apart, "lost": lost});
        // the way goes on, and where the part it is in is on the board is not known: how many frames of the scan wait for that, and
        // how many did in vain
        s["unlaid"] = json!({"now": self.unlaid, "frames": self.parts.values().map(|p| p.frames).sum::<usize>(), "left_out": self.given_up.1});
        (s["map_points"], s["map_known"]) = (json!(self.map.0), json!(self.map.1));
        if self.no_board {
            (s["no_board"], s["part"], s["line"]) = (json!(true), json!(self.part), json!(self.on_line));
            s["growing"] = json!(self.tracker.as_ref().and_then(Tracker::growing));
        }
        s
    }

    fn close(&mut self) -> Option<String> {
        self.give_up();
        if self.log.take().is_some_and(|mut l| l.flush().is_err()) {
            self.note(format!("{LOG_JSONL} could not be finished"));
        }
        let [board, map, apart, lost] = self.counts;
        if board + map + apart + lost == 0 {
            return None;
        }
        let q = |v: &mut Vec<f64>, p: f64| percentile(v, p);
        let (ms, ms_most) = (q(&mut self.ms, 50.0), q(&mut self.ms, 100.0));
        let mut s = format!("boardless: {board} frames by the board, {map} without it, {lost} without a pose; {ms:.1} ms a frame, {ms_most:.0} the longest");
        if apart > 0 {
            s += &format!("; {apart} more in a part of the way begun anew after a loss");
            let (parts, frames, sec) = self.given_up;
            if parts > 0 {
                s += &format!(", of which {parts} could not be laid on the map: their {frames} frames, {sec:.1} s of the scan, are left out");
            }
        }
        if !self.off.is_empty() {
            s += &format!("; without it {:.2} mm from the board's pose at the median, {:.2} in 95 of 100, {:.1} the worst", q(&mut self.off, 50.0), q(&mut self.off, 95.0), q(&mut self.off, 100.0));
        }
        Some(s)
    }
}

/// How far off the middle of the laser's line is, mm; nan where there is none.
fn depth(line: &[LinePoint]) -> f64 {
    if line.is_empty() { f64::NAN } else { median(&mut line.iter().map(|p| p.x[2]).collect::<Vec<_>>()) }
}

/// Numbers for the log: a ten thousandth is less than any of them is good for.
fn short(v: Value) -> Value {
    match v {
        Value::Number(n) if n.is_f64() => json!((n.as_f64().unwrap_or(0.0) * 1e4).round() / 1e4),
        Value::Array(a) => a.into_iter().map(short).collect(),
        Value::Object(o) => o.into_iter().map(|(k, v)| (k, short(v))).collect(),
        v => v,
    }
}

/// Takes the engine's pose out of its result, and what was made by it. `accepted`: the share of the last frames, %; `corners`: those
/// of the board stay.
fn without(out: &mut Vec<f32>, accepted: f64, corners: bool) {
    let mut o = Rewrite::of(out, corners);
    for i in [h::CAM_X, h::CAM_Y, h::CAM_Z, h::ROLL, h::PITCH, h::YAW, h::DISTANCE, h::REPROJ_RMS, h::POSE_MARGIN, h::POSE_SIGMA_MM] {
        o.set(i, f64::NAN);
    }
    o.set(h::DETECTED, 0.0);
    if !corners {
        o.set(h::POSE_FROM_MARKERS, 0.0);
    }
    o.set(h::GATE_REASON, Verdict::Reject(Reject::NoPose).code());
    o.set(h::GATE_ACCEPT_PCT, accepted);
    o.set(h::IN_VOLUME, 0.0);
    *out = o.out;
}

/// A result being written anew: the header, and the layers that a pose does not change.
struct Rewrite {
    out: Vec<f32>,
}

impl Rewrite {
    /// `corners`: those of the board stay.
    fn of(from: &[f32], corners: bool) -> Rewrite {
        let mut out = from[..h::LEN].to_vec();
        let mut at = h::LEN;
        while let Some(&[kind, stride, count]) = from.get(at..at + 3).and_then(|s| s.first_chunk::<3>()) {
            let end = at + 3 + stride as usize * count as usize;
            let Some(all) = from.get(at..end) else { break };
            if kind == layer::CORNERS && corners {
                out.extend(all);
            }
            at = end;
        }
        Rewrite { out }
    }

    fn set(&mut self, i: usize, v: f64) {
        self.out[i] = v as f32;
    }

    /// Takes `pts` in, and empties it.
    fn points(&mut self, kind: f32, pts: &mut Vec<[f32; 2]>) {
        if !pts.is_empty() {
            self.out.extend([kind, 2.0, pts.len() as f32]);
            self.out.extend(pts.drain(..).flatten());
        }
    }

    /// The laser's line as it was found, wherever it falls; `lit`: it was looked for.
    fn line(&mut self, px: &mut Vec<[f32; 2]>, lit: bool) {
        self.set(h::LASER_POINTS, px.len() as f64);
        self.set(h::LASER_STATE, if !px.is_empty() { 2.0 } else if lit { 1.0 } else { 0.0 });
        self.points(layer::LASER_RAW, px);
    }

    fn segments(&mut self, kind: f32, segs: &mut Vec<[f32; 4]>) {
        if !segs.is_empty() {
            self.out.extend([kind, 4.0, segs.len() as f32]);
            self.out.extend(segs.drain(..).flatten());
        }
    }
}

/// Where the laser's stripe is: greener than red (or the other way), and than what is about it. It is seen in the chroma, a
/// pixel of which is two by two of the picture.
fn stripe_mask(f: &YuvFrame, color: LaserColor) -> Mask {
    let mut m = Mask::new(f.width, f.height, false);
    let (w, hgt) = (f.width / 2, f.height / 2);
    // green less red, of the camera's full-range BT.601
    let mut x = vec![0f32; w * hgt];
    for (y, row) in x.chunks_exact_mut(w).enumerate() {
        for (i, o) in row.iter_mut().enumerate() {
            let c = y * f.uv_stride + i * f.uv_pixel_stride;
            let (u, v) = (f.u[c] as f32 - 128.0, f.v[c] as f32 - 128.0);
            let green = -0.344 * u - 2.116 * v;
            *o = match color {
                LaserColor::Green => green,
                LaserColor::Red => -green,
                LaserColor::Auto => green.abs(),
            };
        }
    }
    // the mean of 21 x 21 about each, by sums over all before it
    const R: usize = 10;
    let mut sum = vec![0f64; (w + 1) * (hgt + 1)];
    for y in 0..hgt {
        let mut run = 0.0;
        for i in 0..w {
            run += x[y * w + i] as f64;
            sum[(y + 1) * (w + 1) + i + 1] = sum[y * (w + 1) + i + 1] + run;
        }
    }
    const WIDER: usize = 3;
    for y in 0..hgt {
        let (a, b) = (y.saturating_sub(R), (y + R + 1).min(hgt));
        for i in 0..w {
            let v = x[y * w + i];
            if v <= 20.0 {
                continue;
            }
            let (l, r) = (i.saturating_sub(R), (i + R + 1).min(w));
            let mean = (sum[b * (w + 1) + r] - sum[a * (w + 1) + r] - sum[b * (w + 1) + l] + sum[a * (w + 1) + l]) / ((b - a) * (r - l)) as f64;
            if v as f64 - mean > 14.0 {
                for q in y.saturating_sub(WIDER)..(y + WIDER + 1).min(hgt) {
                    m.on[q * m.w + i.saturating_sub(WIDER)..q * m.w + (i + WIDER + 1).min(w)].fill(true);
                }
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::refine::{ADJUSTED_PLY, Refiner, When};
    use easyscanner_engine::Engine;
    use easyscanner_engine::synth::{self, Block, Renderer, truth_k, truth_plane};
    use scan_algo::config::{IntrinsicsFile, SavedPlane};
    use scan_algo::geom::{mat_t_vec, rodrigues};
    use std::cell::Cell;
    use std::fs;

    /// The sensors' axes as they sit in most phones.
    const AXES: M3 = [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
    const LEVER: V3 = [-5.0, 21.0, -6.0];
    const BLOCK: Block = Block { x: [117.0, 171.0], y: [117.0, 171.0], height_mm: 40.0 };
    const T0: i64 = 218_388_400_000_000;
    const DT: f64 = 1.0 / 30.0;

    /// A hand's way about the board, at its own pace: up to 90 mm/s and 12 deg/s.
    fn way(t: f64) -> Pose {
        let s = |a: f64, f: f64, p: f64| a * (f * t + p).sin();
        synth::pose(420.0 + s(15.0, 0.8, 0.0), 0.3 + s(0.16, 0.9, 0.0), s(0.2, 0.7, 1.0), 0.1 + s(0.08, 0.5, 2.0), [s(14.0, 0.6, 0.5), s(10.0, 0.8, 2.0)])
    }

    /// What the gyroscope (rad/s) and the accelerometer (m/s2) of a phone on the way `at` tell at `t`; `falls`: what things fall by in the board's frame, mm/s2.
    fn felt(at: &dyn Fn(f64) -> Pose, t: f64, falls: V3) -> [V3; 2] {
        let h = 2e-3;
        let place = |t: f64| add(at(t).camera_position(), mat_t_vec(&at(t).r, LEVER));
        let w = scale(log(&mat_mul(&at(t + h).r, &transpose(&at(t - h).r))), -0.5 / h);
        let a = scale(sub(add(place(t + h), place(t - h)), scale(place(t), 2.0)), 1.0 / (h * h));
        let f = mat_vec(&at(t).r, sub(a, falls));
        [mat_t_vec(&AXES, w), scale(mat_t_vec(&AXES, f), 1e-3)]
    }

    /// An engine, what follows it and the fit, as a live run has them.
    struct Rig {
        dir: PathBuf,
        engine: Engine,
        b: Boardless,
        fit: Refiner,
        plain: Renderer,
        blocked: Renderer,
        cfg: Value,
        /// The sensors have told up to here, s; `None`: there are none.
        sent: Option<f64>,
        /// What things fall by in the board's frame, mm/s2.
        falls: V3,
        /// How long a frame is read, ns, and what is told of it.
        skew: i64,
        meta: FrameMeta,
        /// The engine sees the board; the block stands on it.
        sees: bool,
        block: bool,
        /// How far the board has been turned under the camera, rad, at a time.
        turned: Box<dyn Fn(f64) -> f64>,
        /// The floor about the board, which does not turn with it, 256 x 256 of 6 mm; and whether something covers the board.
        room: Option<Vec<u8>>,
        covered: bool,
        /// There is no board: the floor goes on where it would lie.
        gone: bool,
        /// Nothing is seen at all; and what was said of frames left out.
        dark: bool,
        said: Vec<String>,
        t: f64,
        /// The points of the results, counted one by one.
        kept: usize,
    }

    impl Rig {
        fn new(name: &str, board_s: Option<f64>) -> Rig {
            let dir = std::env::temp_dir().join(format!("easyscanner-boardless-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            let (k, (n, d)) = (truth_k(), truth_plane());
            let file = IntrinsicsFile {
                fx: k.fx, fy: k.fy, cx: k.cx, cy: k.cy, dist: k.dist.to_vec(), calibrated: true, width: k.width as u32, height: k.height as u32,
                camera_id: Some("0".into()), focus_diopters: None, rms_px: Some(0.1),
            };
            config::save_intrinsics(&dir, &file).unwrap();
            config::save_plane(&dir, "0", &SavedPlane { n, d, k: Some(k) }, 0.05, 1000).unwrap();
            let phone = json!({
                "schema": PHONE_SCHEMA, "film": "x", "board": {},
                "camera": {"fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "dist": k.dist, "width": k.width, "height": k.height},
                "gyroscope": {"axes": AXES, "late_s": 0.0, "bias": [0.0, 0.0, 0.0]},
                "accelerometer": {"axes": AXES, "lever_mm": LEVER, "late_s": 0.0},
            });
            fs::write(dir.join(PHONE_JSON), phone.to_string()).unwrap();
            let b = synth::spec();
            let mut cfg = json!({
                "board": {"squares_x": b.squares_x, "squares_y": b.squares_y, "square_mm": b.square_mm, "marker_mm": b.marker_mm, "dict": b.dict},
                "camera": {"id": "0", "timestamp_source": "realtime"}, "gate": {"max_speed_mm_s": 200, "max_turn_deg_s": 40},
                "volume": {"height_mm": 90},
            });
            Refiner::needs(&mut cfg);
            Rig {
                engine: Engine::with_config(dir.clone(), &cfg.to_string()).unwrap(),
                b: Boardless::new(&Options { phone: dir.join(PHONE_JSON), board_s, room: false, no_board: false, best: None, twin: None, wait: true }, &dir, &cfg).unwrap(),
                fit: Refiner::new(When::End, &dir, &cfg).unwrap().unwrap(),
                plain: Renderer::new(),
                blocked: Renderer::with_block(BLOCK),
                cfg,
                dir,
                sent: Some(-0.5),
                falls: [0.0, 0.0, 9810.0],
                skew: 0,
                meta: FrameMeta::default(),
                sees: true,
                block: false,
                turned: Box::new(|_| 0.0),
                room: None,
                covered: false,
                gone: false,
                dark: false,
                said: Vec::new(),
                t: 0.0,
                kept: 0,
            }
        }

        fn f(&mut self) -> &mut Follower {
            self.b.follower.as_mut().expect("it has not failed")
        }

        fn say(&mut self, code: i32, arg: &str) -> String {
            let said = self.engine.command(code, arg);
            let fitted = self.fit.after(code, arg, &said);
            self.b.after(code, arg, &said, self.fit.is_empty());
            if self.fit.is_empty() {
                self.kept = 0;
            }
            format!("{said}; {}", fitted.unwrap_or_default())
        }

        fn start(&mut self, name: &str) -> PathBuf {
            let dir = self.dir.join(name);
            let arg = json!({"dir": dir, "session_id": name, "started_utc": "", "photos": false, "fresh": true});
            assert!(self.say(cmd::PHOTOS_START, &arg.to_string()).starts_with("photos on"));
            assert!(self.say(cmd::SCAN_START, "").starts_with("scanning"));
            dir
        }

        /// Where the camera is over the board as it lies now.
        fn truth(&self, t: f64) -> Pose {
            let (p, c) = (way(t), [144.0, 144.0, 0.0]);
            let q = rodrigues([0.0, 0.0, (self.turned)(t)]);
            Pose { r: mat_mul(&p.r, &q), t: add(p.t, mat_vec(&p.r, sub(c, mat_vec(&q, c)))) }
        }

        /// The room drawn about the board, and over it where that is covered.
        fn floor(&self, y: &mut [u8], stride: usize, t: f64) {
            let Some(room) = &self.room else { return };
            let k = truth_k();
            for (j, row) in y.chunks_mut(stride).enumerate() {
                let at = t + if self.skew == 0 { 0.0 } else { 1e-9 * (self.skew as f64 * j as f64 / k.height + 5e5) };
                let (p, q) = (way(at), self.truth(at));
                let (c, d) = (p.camera_position(), q.camera_position());
                for (i, o) in row.iter_mut().enumerate() {
                    let ray = [(i as f64 - k.cx) / k.fx, (j as f64 - k.cy) / k.fy, 1.0];
                    // on the board as it lies now?
                    let r = mat_t_vec(&q.r, ray);
                    let s = -d[2] / r[2];
                    if !self.gone && (-8.0..296.0).contains(&(d[0] + s * r[0])) && (-8.0..296.0).contains(&(d[1] + s * r[1])) {
                        if self.covered {
                            *o = 120;
                        }
                        continue;
                    }
                    let r = mat_t_vec(&p.r, ray);
                    let s = -c[2] / r[2];
                    let (u, v) = ((c[0] + s * r[0]) / 6.0 + 512.0, (c[1] + s * r[1]) / 6.0 + 512.0);
                    let (a, b) = (u.fract(), v.fract());
                    let g = |i: usize, j: usize| room[(v as usize + j) % 256 * 256 + (u as usize + i) % 256] as f64;
                    *o = ((g(0, 0) * (1.0 - a) + g(1, 0) * a) * (1.0 - b) + (g(0, 1) * (1.0 - a) + g(1, 1) * a) * b) as u8;
                }
            }
        }

        /// The next frame, and what a reader is given of it.
        fn next(&mut self) -> Vec<f32> {
            let t = self.t;
            self.t += DT;
            if let Some(from) = self.sent {
                let n = ((t + 0.12 - from) / 0.005).max(0.0) as usize;
                for (i, kind) in [KIND_GYRO, KIND_ACCEL].into_iter().enumerate() {
                    for k in 0..n {
                        let s = from + 0.005 * k as f64;
                        self.b.imu(kind, &[T0 + (s * 1e9) as i64], &felt(&way, s, self.falls)[i].map(|v| v as f32));
                    }
                }
                self.sent = Some(from + 0.005 * n as f64);
            }
            // the board turned by a hand: the camera's own way is what the sensors feel
            let truth = |s: f64| self.truth(s);
            let who = if self.block { &self.blocked } else { &self.plain };
            let yuv = if self.skew == 0 {
                who.render(&truth_k(), &truth(t), Some(truth_plane()))
            } else {
                // the renderer asks from many threads
                let table: Vec<Pose> = (0..=64).map(|i| truth(t + i as f64 / 64.0 * 0.04)).collect();
                let sh = synth::Shutter { exposure_ns: 1_000_000, skew_ns: self.skew, reversed: false };
                who.render_moving(&truth_k(), &|s| Pose::lerp(&table[((s * 1600.0) as usize).min(63)], &table[((s * 1600.0) as usize).min(63) + 1], (s * 1600.0).fract()), Some(truth_plane()), sh)
            };
            let mut luma = yuv.frame().y.to_vec();
            self.floor(&mut luma, yuv.frame().y_stride, t);
            if self.dark {
                luma.fill(20);
            }
            let f = YuvFrame { y: &luma, ..yuv.frame() };
            let ts = T0 + (t * 1e9) as i64;
            let grey = [vec![128u8; f.y.len()], vec![128u8; f.u.len()], vec![128u8; f.v.len()]];
            let blind = YuvFrame { y: &grey[0], u: &grey[1], v: &grey[2], ..yuv.frame() };
            let mut out = self.engine.process_with(if self.sees { &f } else { &blind }, ts, &self.meta, "film").unwrap().to_vec();
            self.engine.clear_events();
            self.b.frame(&f, ts, &self.meta, self.engine.cloud_preview().1, None, &mut out);
            self.fit.print(self.b.shape());
            self.fit.parts(self.b.parts());
            self.fit.frame(&f, ts, &self.meta, &out);
            if let Some(since) = self.b.doubt() {
                self.said.extend(self.fit.doubt(since));
            }
            if out[h::SCAN_ON] == 1.0 && out[h::GATE_REASON] == 0.0 {
                self.kept += layer_points(&out, layer::LASER_IN).len();
            }
            assert_eq!(out[h::CLOUD_RAW] as usize, self.kept, "the count told is of the points told");
            out
        }

        /// How far the pose told is from the true one, mm; `None` where none is told. The true one is of the frame's middle.
        fn off(&self, out: &[f32]) -> Option<f64> {
            let mid = self.t - DT + if self.skew == 0 { 0.0 } else { 0.5e-9 * (self.skew + 1_000_000) as f64 };
            (out[h::DETECTED] == 1.0).then(|| board::off(&pose_of(out), &self.truth(mid), 288.0, 288.0))
        }

        fn until(&mut self, limit: f64, what: impl Fn(&Follower) -> bool) {
            let end = self.t + limit;
            while !what(self.b.follower.as_ref().expect("it has not failed")) {
                self.next();
                assert!(self.t < end, "{:?} {}", self.b.notes, self.b.status());
            }
        }
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn a_scan_goes_on_where_the_board_gives_no_pose() {
        let mut r = Rig::new("scan", Some(4.0));
        // the bare board first: its shape is found from views of it
        r.until(12.0, |f| f.shape.is_some());
        assert_eq!((&r.b.status()["ready"], &r.b.status()["needs_board"]), (&json!(true), &json!(true)));
        r.block = true;
        r.start("s");
        let (from, mut by_map, mut accepted, mut on_block, mut held) = (r.t, 0, 0, 0, 0);
        while r.t < from + 7.0 {
            let out = r.next();
            if r.t < from + 4.3 {
                continue;
            }
            assert_eq!((out[h::DETECTED], out[h::POSE_FROM_MARKERS]), (1.0, 1.0), "at {}: {}", r.t, r.b.status());
            let off = r.off(&out).unwrap();
            assert!(off < 0.8, "{off:.2} mm off at {}", r.t);
            by_map += 1;
            if out[h::GATE_REASON] == 0.0 {
                accepted += 1;
                // where they are is on the block or its sides
                let (k, (n, d), p) = (truth_k(), truth_plane(), pose_of(&out));
                stripe::to_laser_plane(&layer_points(&out, layer::LASER_IN), &k, n, d, |_, x| {
                    let q = p.to_board(x);
                    let inside = |v: f64, a: [f64; 2]| v > a[0] - 1.5 && v < a[1] + 1.5;
                    held += 1;
                    on_block += (inside(q[0], BLOCK.x) && inside(q[1], BLOCK.y) && -q[2] < BLOCK.height_mm + 1.5) as usize;
                });
            }
        }
        assert!(by_map > 75 && accepted > 70 && held > 500, "{by_map} {accepted} {held}");
        assert!(on_block as f64 > 0.97 * held as f64, "{on_block} of {held}");
        let log = r.dir.join(LOG_JSONL);
        let said = std::mem::replace(&mut r.b, Boardless { follower: None, raw: 0, engine_raw: 0, no_board: false, notes: Vec::new() }).close();
        assert!(said.iter().any(|s| s.contains("without it") && s.contains("from the board's pose at the median")), "{said:?}");
        let log = fs::read_to_string(log).unwrap();
        assert!(log.lines().all(|l| serde_json::from_str::<Value>(l).is_ok()) && log.contains("the print's shape") && log.contains("\"pose\":\"map\""));
    }

    /// The board is really gone before the engine has confirmed a point of its own: it writes no cloud, and removes the session.
    #[test]
    fn a_scan_the_engine_has_nothing_of_is_written() {
        let mut r = Rig::new("gone", None);
        r.until(12.0, |f| f.shape.is_some());
        r.block = true;
        let dir = r.start("s");
        for _ in 0..60 {
            r.next();
        }
        r.sees = false;
        let mut accepted = 0.0;
        for i in 0..210 {
            let out = r.next();
            assert_eq!(out[h::DETECTED], 1.0, "{i}: {}", r.b.status());
            assert!(r.off(&out).unwrap() < 0.8);
            accepted = out[h::GATE_ACCEPT_PCT];
        }
        // what a person is told of it: these frames are accepted, though the engine has none
        assert!(accepted > 90.0, "{accepted}");
        let own = r.engine.command(cmd::SCAN_STOP, "");
        assert!(own.contains(" 0 of "), "for this test the engine must have confirmed nothing: {own}");
        r.fit.after(cmd::SCAN_STOP, "", &own);
        let ply = r.dir.join("export.ply");
        let said = r.say(cmd::EXPORT_PLY, ply.to_str().unwrap());
        assert!(r.dir.join("export_adjusted.ply").is_file(), "{said}");
        let said = r.say(cmd::PHOTOS_STOP, "");
        assert!(said.contains("adjusted ") && dir.join(ADJUSTED_PLY).is_file(), "{said}");
        assert!(!dir.join("scan.ply").exists(), "the engine's own is none");
        // the next session, with nothing in it, leaves nothing
        let dir = r.dir.join("t");
        r.say(cmd::PHOTOS_START, &json!({"dir": dir, "session_id": "t", "started_utc": "", "photos": false, "fresh": true}).to_string());
        r.say(cmd::PHOTOS_STOP, "");
        assert!(!dir.join(ADJUSTED_PLY).exists());
    }

    /// Lost, the tracker goes on in a part of its own, and lays it on the map later, or never. It is made to say so here: its poses
    /// are told in another frame for a while.
    #[test]
    fn a_part_begun_anew_is_in_the_scan_once_it_is_laid_and_not_before() {
        let rig = |name: &str| {
            let mut r = Rig::new(name, None);
            r.until(12.0, |f| f.shape.is_some());
            r.block = true;
            r.start("s");
            for i in 0..90 {
                r.sees = i < 60;
                let out = r.next();
                assert!(r.off(&out).is_some(), "{}", r.b.status());
            }
            r
        };
        // had it never been lost
        let mut whole = rig("whole");
        for _ in 0..75 {
            whole.next();
        }
        let whole = whole.fit.poses();
        for laid in [true, false] {
            let mut r = rig(&format!("part{laid}"));
            let (before, told) = (r.fit.times(), r.f().told.unwrap().0);
            let by = Pose { r: rodrigues([0.02, -0.01, 0.05]), t: [25.0, -10.0, 6.0] };
            let mut n = 0;
            r.f().forge = Some(Box::new(move |_, mut o| {
                n += 1;
                let p = o.pose.expect("it is followed");
                if n <= 45 || !laid {
                    (o.how, o.part, o.pose) = (How::Apart, 1, Some(Pose { r: mat_mul(&p.r, &by.r), t: add(p.t, mat_vec(&p.r, by.t)) }));
                } else if n == 46 {
                    o.joined = vec![Joined { part: 1, by }];
                }
                o
            }));
            let from = r.t;
            for _ in 0..45 {
                let kept = r.kept;
                let out = r.next();
                assert!(out[h::DETECTED] == 0.0 && out[h::GATE_REASON] != 0.0 && out[h::IN_VOLUME] == 0.0 && r.kept == kept);
            }
            let s = r.b.status();
            assert_eq!((&s["pose"], &s["unlaid"]), (&json!("apart"), &json!({"now": true, "frames": 45, "left_out": 0})));
            assert_eq!((r.f().told.unwrap().0, r.fit.times()), (told, before.clone()));
            for _ in 0..30 {
                let out = r.next();
                assert_eq!(out[h::GATE_REASON] == 0.0, laid, "the camera never stopped being followed");
            }
            let shots = r.fit.poses();
            assert!(shots.windows(2).all(|w| w[0].0 < w[1].0));
            // but for the first few of the part, whose speed is not known yet
            let at = |k: f64| T0 + ((from + k * DT) * 1e9) as i64;
            let of_it: Vec<_> = shots.iter().filter(|s| (at(-0.5)..at(44.5)).contains(&s.0)).collect();
            let rest = |s: &[(i64, Pose, Vec<V3>)]| s.iter().filter(|s| !(at(-0.5)..at(9.5)).contains(&s.0) && (laid || s.0 < at(0.0))).map(|s| (s.0, s.2.len())).collect::<Vec<_>>();
            assert_eq!(rest(&shots).iter().map(|s| s.0).collect::<Vec<_>>(), rest(&whole).iter().map(|s| s.0).collect::<Vec<_>>());
            assert!(rest(&shots).iter().zip(rest(&whole)).all(|(a, b)| a.1.abs_diff(b.1) < 4), "{:?} {:?}", rest(&shots), rest(&whole));
            let said = r.say(cmd::PHOTOS_STOP, "");
            let log = r.dir.join(LOG_JSONL);
            let end = std::mem::replace(&mut r.b, Boardless { follower: None, raw: 0, engine_raw: 0, no_board: false, notes: Vec::new() }).close().join("\n");
            let log = fs::read_to_string(log).unwrap();
            assert!(log.lines().filter(|l| l.contains("\"pose\":\"apart\"") && l.contains("\"part\":1") && l.contains("\"r\":[[")).count() >= 45);
            assert_eq!(log.lines().filter(|l| l.contains("\"event\":\"joined\"") && l.contains("\"part\":1")).count(), laid as usize);
            if laid {
                assert!(of_it.len() > 25, "{}", of_it.len());
                let (mut held, mut on_block) = (0, 0);
                for (ts, pose, points) in of_it {
                    let off = board::off(pose, &r.truth((ts - T0) as f64 * 1e-9), 288.0, 288.0);
                    assert!(off < 0.8 && !points.is_empty(), "{off:.2}");
                    let inside = |v: f64, a: [f64; 2]| v > a[0] - 1.5 && v < a[1] + 1.5;
                    held += points.len();
                    on_block += points.iter().filter(|q| inside(q[0], BLOCK.x) && inside(q[1], BLOCK.y) && -q[2] < BLOCK.height_mm + 1.5).count();
                }
                assert!(on_block as f64 > 0.97 * held as f64, "{on_block} of {held}");
                assert!(!said.contains("left out") && end.contains("45 more in a part") && !end.contains("could not be laid"), "{said} {end}");
            } else {
                assert!(of_it.is_empty() && shots.len() == before.len());
                assert!(said.contains("frames are left out") && end.contains("of which 1 could not be laid on the map: their 75 frames, 2.5 s"), "{said} {end}");
                assert!(log.contains("given up"));
            }
        }
    }

    /// Whatever makes the tracker forget its map ends the parts too, whose numbers it may give again.
    #[test]
    fn a_part_ends_with_the_map_it_could_have_been_laid_on() {
        let mut r = Rig::new("ends", None);
        r.until(12.0, |f| f.began.is_some());
        let f = r.f();
        (f.scanning, f.unlaid) = (true, true);
        f.for_fit = Parts::default();
        f.hold(1, &way(0.0), &STILL, 0.1, Verdict::Accept, &[], 3.0, 100);
        f.hold(1, &way(0.0), &STILL, 0.1, Verdict::Accept, &[], 4.0, 100);
        f.moved_board(5.0, None);
        assert!(f.parts.is_empty() && !f.unlaid && f.given_up == (1, 2, 1.0) && f.tracker.as_ref().unwrap().believed().is_none());
        let told = r.b.parts();
        assert!(told.given_up && told.held.is_none() && !r.b.parts().given_up);
        r.b.follower = None;
        assert!(r.b.parts().given_up, "what it kept is nobody's when it fails");
    }

    /// The tracker is given the laser's line before there is a pose: where it lies in the camera's frame is where it falls.
    #[test]
    fn the_line_is_found_in_the_whole_picture_before_the_pose() {
        let mut r = Rig::new("line", None);
        for i in 0..12 {
            let p = way(0.7 * i as f64);
            let yuv = r.blocked.render(&truth_k(), &p, Some(truth_plane()));
            let line = r.f().line(&yuv.frame());
            assert!(line.len() > 100, "{}", line.len());
            let near = |v: f64, a: [f64; 2]| v > a[0] - 1.5 && v < a[1] + 1.5;
            let falls = line.iter().map(|q| p.to_board(q.x)).filter(|q| q[2].abs() < 1.0 || near(q[0], BLOCK.x) && near(q[1], BLOCK.y) && -q[2] < BLOCK.height_mm + 1.5).count();
            assert!(falls as f64 > 0.97 * line.len() as f64, "{falls} of {}", line.len());
        }
        r.f().plane = None;
        let yuv = r.plain.render(&truth_k(), &way(0.0), Some(truth_plane()));
        assert!(r.f().line(&yuv.frame()).is_empty());
    }

    #[test]
    fn what_was_scanned_is_kept_when_it_fails() {
        let mut r = Rig::new("fails", None);
        r.until(12.0, |f| f.shape.is_some());
        r.block = true;
        r.start("s");
        for i in 0..240 {
            r.sees = i < 60;
            r.next();
        }
        let shots = r.fit.status()["frames"].as_u64().unwrap();
        assert!(shots > 100 && r.b.guarded(|_| -> () { panic!("on purpose") }).is_none());
        r.sees = true;
        for _ in 0..10 {
            let out = r.next();
            assert_eq!(out[h::POSE_FROM_MARKERS], 0.0);
        }
        assert!(r.fit.status()["frames"].as_u64().unwrap() >= shots);
        r.say(cmd::SCAN_STOP, "");
        let said = r.say(cmd::PHOTOS_STOP, "");
        assert!(r.dir.join("s").join(ADJUSTED_PLY).is_file(), "{said}");
        r.start("t");
        r.next();
        assert!(r.fit.status()["frames"].as_u64().unwrap() < 3, "the next scan has nothing of it");
        assert!(r.b.notes.iter().any(|n| n.contains("failed, off from here on") && n.contains("on purpose")) && r.b.status()["why"] == json!("it failed"));
    }

    #[test]
    fn what_was_scanned_is_kept_when_other_settings_come() {
        let mut r = Rig::new("config", None);
        r.until(12.0, |f| f.shape.is_some());
        r.block = true;
        let dir = r.start("s");
        for i in 0..200 {
            r.sees = i < 60;
            r.next();
        }
        // another board: the engine closes its session by itself, and says so in its next result
        let mut c = r.cfg.clone();
        c["board"]["square_mm"] = json!(36.5);
        r.engine.configure(&c.to_string()).unwrap();
        r.b.configure(&c);
        r.fit.configure(&c);
        for _ in 0..3 {
            r.next();
        }
        assert!(dir.join(ADJUSTED_PLY).is_file(), "{:?}", r.fit.notes);
    }

    /// Two scans of one stream, both beyond the board, each exported to the name the phone gives.
    #[test]
    fn scans_and_exports_of_one_name_keep_their_own_files() {
        let mut r = Rig::new("two", None);
        r.until(12.0, |f| f.shape.is_some());
        let mut names = Vec::new();
        for name in ["a", "b"] {
            (r.block, r.sees) = (true, true);
            let dir = r.start(name);
            for i in 0..230 {
                r.sees = i < 60;
                r.next();
            }
            r.say(cmd::SCAN_STOP, "");
            let to = crate::replay::unused_export(r.dir.join("scan.ply"));
            let said = r.say(cmd::EXPORT_PLY, to.to_str().unwrap());
            let of = to.with_file_name(crate::refine::exported(&to)[0].clone());
            assert!(of.is_file() && !names.contains(&of), "{said} {of:?}");
            names.push(of);
            r.say(cmd::PHOTOS_STOP, "");
            assert!(dir.join(ADJUSTED_PLY).is_file());
        }
    }

    #[test]
    fn a_pause_does_not_need_the_board_again_and_another_scan_does() {
        let mut r = Rig::new("pause", None);
        r.until(12.0, |f| f.shape.is_some());
        r.block = true;
        r.start("s");
        for i in 0..150 {
            r.sees = i < 90;
            r.next();
        }
        r.say(cmd::SCAN_STOP, "");
        for _ in 0..10 {
            r.next();
        }
        r.say(cmd::SCAN_START, "");
        for _ in 0..30 {
            let out = r.next();
            assert!(r.off(&out).is_some_and(|d| d < 0.8), "{}", r.b.status());
        }
        r.say(cmd::PHOTOS_STOP, "");
        assert_eq!(r.b.status()["needs_board"], json!(true), "it was given for ten seconds or more: not here");
        r.start("t");
        assert_eq!(r.b.status()["needs_board"], json!(true), "at once, before a frame has come");
        let out = r.next();
        assert_eq!((out[h::DETECTED], &r.b.status()["pose"], &r.b.status()["needs_board"], &r.b.status()["map_points"]), (0.0, &Value::Null, &json!(true), &json!(0)));
    }

    #[test]
    fn another_print_or_other_millimetres_are_found_anew() {
        let mut r = Rig::new("board", None);
        r.until(12.0, |f| f.began.is_some());
        for (key, v) in [("square_mm", json!(40.0)), ("squares_x", json!(10))] {
            let mut c = r.cfg.clone();
            c["board"][key] = v;
            r.b.configure(&c);
            assert!(r.b.shape().is_none() && r.b.status()["ready"] == json!(false) && r.f().views.is_empty() && r.f().began.is_none());
            for _ in 0..40 {
                r.next();
            }
            let c = r.cfg.clone();
            r.b.configure(&c);
            r.until(12.0, |f| f.began.is_some());
        }
        // the same settings again change nothing
        let c = r.cfg.clone();
        r.b.configure(&c);
        assert!(r.b.shape().is_some() && r.b.notes.iter().all(|n| !n.contains("failed")));
    }

    #[test]
    fn why_nothing_is_followed_is_said() {
        // no sensors
        let mut r = Rig::new("why", None);
        r.sent = None;
        for _ in 0..IDLE + 5 {
            r.next();
        }
        assert!(r.b.notes.iter().any(|n| n.contains("no motion sensors")) && r.b.status()["why"].as_str().unwrap().contains("no motion sensors"), "{:?}", r.b.notes);
        // they come after all
        r.sent = Some(r.t);
        r.until(12.0, |f| f.began.is_some());
        assert_eq!(r.b.status()["why"], Value::Null);
        // the corners are not drawn
        let mut r = Rig::new("why2", None);
        let mut c = r.cfg.clone();
        c["draw"]["corners"] = json!(false);
        r.engine.configure(&c.to_string()).unwrap();
        for _ in 0..IDLE + 5 {
            r.next();
        }
        assert!(r.b.status()["why"].as_str().unwrap().contains("draw.corners"), "{:?}", r.b.notes);
        // another lens, another size
        let mut r = Rig::new("why3", None);
        r.f().phone.camera.fx *= 1.01;
        r.f().reload();
        let out = r.next();
        assert!(r.b.notes.iter().any(|n| n.contains("another than the one of boardless.json")) && r.b.status()["why"].is_string(), "{:?}", r.b.notes);
        assert_eq!((out[h::DETECTED], out[h::POSE_FROM_MARKERS]), (1.0, 0.0));
        r.f().phone.camera = serde_json::from_value(json!({"fx": 1.0, "fy": 1.0, "cx": 1.0, "cy": 1.0, "dist": [0, 0, 0, 0, 0], "width": 640, "height": 480})).unwrap();
        r.f().lens_ok = true;
        r.next();
        assert!(r.b.notes.iter().any(|n| n.contains("only those are followed")), "{:?}", r.b.notes);
        // a file of another kind
        let p = r.dir.join("other.json");
        fs::write(&p, json!({"schema": "x"}).to_string()).unwrap();
        assert!(Phone::read(&p).is_err() && Phone::read(&r.dir.join("none.json")).unwrap_err().contains("none.json"));
    }

    /// Without a flash, each frame read from its first row to its last in 30 ms: all of it at a hand's own pace.
    #[test]
    fn through_a_rolling_shutter_it_is_found_and_kept_as_well() {
        for (skew, at) in [(29_650_000, 0.0), (29_650_000, 3.1), (20_000_000, 5.1), (29_650_000, 7.7)] {
            let mut r = Rig::new(&format!("rolling{skew}{at}"), Some(5.0));
            (r.skew, r.t, r.sent) = (skew, at, Some(at - 0.5));
            r.meta = FrameMeta { exposure_ns: Some(1_000_000), skew_ns: Some(skew), duration_ns: Some(33_333_333), ..FrameMeta::default() };
            r.until(14.0, |f| f.shape.is_some());
            r.block = true;
            r.start("s");
            let (mut off, mut none) = (Vec::new(), 0);
            for i in 0..330 {
                let out = r.next();
                if i > 155 {
                    match r.off(&out) {
                        Some(d) => off.push(d),
                        None => none += 1,
                    }
                }
            }
            let (mid, most) = (percentile(&mut off, 50.0), percentile(&mut off, 100.0));
            assert!(none == 0 && mid < 0.6 && most < 1.5, "{skew} from {at}: {none} without a pose, {mid:.2} mm off, {most:.2} the most");
        }
    }

    /// The settings' limits are for a picture read row after row: a flash takes it in one moment.
    #[test]
    fn a_flashed_frame_may_be_taken_faster_than_one_read_row_after_row() {
        let mut r = Rig::new("limits", None);
        let f = r.f();
        (f.cfg.gate.max_speed_mm_s, f.cfg.gate.max_turn_deg_s) = (80.0, 15.0);
        let mut last = |(flash, by_room): (bool, bool), mm_s: f64, deg_s: f64| {
            (f.flash, f.by_room) = (flash.then_some((1, 300_000)), by_room);
            f.way.clear();
            f.good = 0;
            let said: Vec<_> = (0..30)
                .map(|i| {
                    let t = i as f64 / 30.0;
                    f.judge(&Pose { r: rodrigues([0.0, 0.0, (deg_s * t).to_radians()]), t: [mm_s * t, 0.0, 400.0] }, t, false)
                })
                .collect();
            said[29]
        };
        let (none, flash, by_room) = ((false, false), (true, false), (true, true));
        for (lit, mm_s, deg_s, want) in [
            (none, 60.0, 0.0, Verdict::Accept),
            (none, 150.0, 0.0, Verdict::Reject(Reject::Moving)),
            (by_room, 60.0, 0.0, Verdict::Accept),
            (by_room, 150.0, 0.0, Verdict::Reject(Reject::Moving)),
            (flash, 150.0, 0.0, Verdict::Accept),
            (flash, 250.0, 0.0, Verdict::Reject(Reject::Moving)),
            (none, 0.0, 30.0, Verdict::Reject(Reject::Turning)),
            (flash, 0.0, 30.0, Verdict::Accept),
            (flash, 0.0, 50.0, Verdict::Reject(Reject::Turning)),
        ] {
            assert_eq!(last(lit, mm_s, deg_s), want, "flash, by the room {lit:?}, {mm_s} mm/s, {deg_s} deg/s");
        }
        assert_eq!(r.b.status()["limits"], json!([200.0, 40.0]));
    }

    /// A strobe that does not say which flash lit a frame: it is followed as lit, and the engine's pose, which takes it for one read
    /// row after row, goes no further.
    #[test]
    fn a_frame_whose_flash_is_in_doubt_is_followed_and_gives_no_points() {
        let mut r = Rig::new("doubt", None);
        let lit = FrameMeta { exposure_ns: Some(33_000_000), skew_ns: Some(29_650_000), duration_ns: Some(33_333_333), flash_at_ns: Some(1), flash_ns: Some(1_500_000), laser: Some(true) };
        r.meta = lit;
        r.until(12.0, |f| f.shape.is_some());
        r.block = true;
        r.start("s");
        for i in 0..120 {
            let doubt = i > 60 && i % 7 == 0;
            r.meta = if doubt { FrameMeta { flash_at_ns: None, flash_ns: None, laser: None, ..lit } } else { lit };
            let kept = r.kept;
            let out = r.next();
            if doubt {
                assert!(r.off(&out).unwrap() < 0.8 && out[h::GATE_REASON] != 0.0 && r.kept == kept);
            } else if i > 60 {
                assert_eq!(out[h::GATE_REASON], 0.0, "{i}");
            }
        }
        // the strobe knows of a frame, and lights it not: it is dark, and nothing is lost by it
        for i in 0..60 {
            let dark = i % 2 == 0;
            r.meta = if dark { FrameMeta { flash_at_ns: None, flash_ns: None, laser: Some(false), ..lit } } else { lit };
            let counts = r.f().counts;
            let out = r.next();
            assert!(if dark { r.f().counts == counts } else { out[h::GATE_REASON] == 0.0 }, "{i}");
        }
        // it stops, and the room's light goes on
        r.meta = FrameMeta { exposure_ns: Some(1_000_000), skew_ns: Some(1_000), duration_ns: Some(33_333_333), ..FrameMeta::default() };
        for _ in 0..100 {
            r.next();
        }
        let out = r.next();
        assert!(out[h::GATE_REASON] == 0.0 && r.off(&out).unwrap() < 0.8 && r.b.notes.iter().any(|n| n.contains("lights no frame any more")), "{:?}", r.b.notes);
        // and it flashes again: the print's shape is known as well as before
        r.meta = lit;
        for _ in 0..5 {
            r.next();
        }
        assert!(!r.f().stale && r.f().flash.is_some());
    }

    /// The room outshines the short one of two flashes, then both: such a frame is one the room exposed, read row after row, and it is
    /// followed as that. What nothing lit is left out, and says nothing of how far off it is.
    #[test]
    fn a_frame_the_room_lit_is_followed_and_only_a_dark_one_is_left_out() {
        let mut r = Rig::new("by-room", None);
        let lit = FrameMeta { exposure_ns: Some(1_000_000), skew_ns: Some(29_650_000), duration_ns: Some(33_333_333), flash_at_ns: Some(1), flash_ns: Some(1_500_000), laser: Some(true) };
        let by_room = FrameMeta { flash_at_ns: None, flash_ns: Some(0), ..lit };
        r.meta = lit;
        r.until(12.0, |f| f.shape.is_some());
        r.block = true;
        r.start("s");
        r.next();
        let (mut off, mut far, mut took) = (Vec::new(), 0, 0);
        for i in 0..240 {
            // more than three seconds without a flash at the end
            let room = i >= 120 || i % 2 == 0;
            (r.meta, r.skew) = if room { (by_room, 29_650_000) } else { (lit, 0) };
            let before = r.f().counts;
            let out = r.next();
            assert_ne!(r.f().counts, before, "frame {i} is left out");
            if i > 60 {
                off.push(r.off(&out).unwrap_or(f64::INFINITY));
                far += usize::from(r.b.far_mm().is_some_and(|mm| (150.0..900.0).contains(&mm)));
                took += usize::from(room && out[h::GATE_REASON] == 0.0);
            }
        }
        assert!(percentile(&mut off, 50.0) < 0.6 && percentile(&mut off, 100.0) < 1.5, "{:.2} mm off, {:.2} the most", percentile(&mut off, 50.0), percentile(&mut off, 100.0));
        assert!(far > 170 && took > 100, "{far} {took}");
        assert!(r.b.notes.iter().any(|n| n.contains("lights no frame any more")), "{:?}", r.b.notes);
        for i in 0..20 {
            // the first flash again
            let dark = i % 2 == 1;
            (r.meta, r.skew) = (if dark { FrameMeta { flash_at_ns: None, flash_ns: None, laser: Some(false), ..lit } } else { lit }, 0);
            let before = r.f().counts;
            r.next();
            assert_eq!((r.f().counts == before, r.b.far_mm().is_none()), (dark, dark), "{i}");
        }
    }

    fn carpet() -> Vec<u8> {
        let mut x = easyscanner_track::rng::Rng(3);
        (0..256 * 256).map(|_| x.within(20.0, 235.0) as u8).collect()
    }

    /// A rig in a room, its frames read in `skew` ns, once the print's shape is known.
    fn in_a_room(name: &str, skew: i64, told: i64) -> Rig {
        let mut r = Rig::new(name, None);
        r.room = Some(carpet());
        r.skew = skew;
        if skew > 0 {
            r.meta = FrameMeta { exposure_ns: Some(1_000_000), skew_ns: Some(told), duration_ns: Some(33_333_333), ..FrameMeta::default() };
        }
        r.until(14.0, |f| f.shape.is_some());
        r
    }

    /// Something covers the board while a hand turns it; or it is only nudged, less than is taken for a turn. By a flash and
    /// through a rolling shutter. `bent`: the print lies otherwise after it, by so many of what it did on the film of 2026-12-27,
    /// 0.66 mm in height and 0.5 along the table (rms).
    fn moved_unseen(skew: i64, deg: f64, covered: bool, bent: f64) {
        let mut r = in_a_room(&format!("unseen{skew}{deg}{bent}"), skew, skew);
        r.block = true;
        r.start("s");
        let from = r.t;
        r.turned = Box::new(move |t| deg.to_radians() * ((t - from - 11.5) / 0.8).clamp(0.0, 1.0));
        let (mut wrong, mut late, mut bad) = (0, 0, Vec::new());
        while r.t < from + 18.0 {
            let s = r.t - from;
            let over = covered && s > 11.0 && s < 12.6;
            (r.covered, r.sees) = (over, !over);
            if bent > 0.0 && s > 11.5 && s < 11.5 + DT {
                let mut x = (**r.f().shape.as_ref().unwrap()).clone();
                for x in &mut x.x {
                    let (u, v) = (x[0] / 45.0, x[1] / 45.0);
                    *x = add(*x, scale([0.7 * (1.3 * v + 1.0).sin(), 0.7 * (1.2 * u).cos(), 1.3 * (1.1 * u + 0.4).sin() * (0.9 * v + 0.6).cos()], bent));
                }
                r.f().shape = Some(Arc::new(x));
            }
            let out = r.next();
            if out[h::GATE_REASON] == 0.0 && r.off(&out).is_some_and(|d| d > 4.0) {
                bad.push(T0 + ((r.t - DT) * 1e9) as i64);
            }
            if s < 11.0 {
                assert!(s < 1.0 || r.off(&out).is_some_and(|d| d < 1.5), "{skew} {deg} at {s:.1}: {:?} {}", r.off(&out), r.b.status());
            } else if s > 12.6 && r.off(&out).is_some_and(|d| d > 2.0 + bent) {
                // by the old shape the board's own poses are off, too, until the new one is there
                (wrong, late) = (wrong + 1, if s > 15.0 { late + 1 } else { late });
            }
        }
        assert!(wrong < 70 && late == 0, "{skew} {deg}: {wrong} frames wrong, {late} of them late; {:?}", r.b.notes);
        // what was taken at the wrong place until then is no part of the scan, and what came before is
        let kept = r.fit.times();
        assert!(!bad.iter().any(|t| kept.contains(t)), "{skew} {deg}: of {} frames at a wrong place some are kept", bad.len());
        let before = kept.iter().filter(|t| ((**t - T0) as f64 * 1e-9) < from + 11.0).count();
        assert!(before > 250 && kept.len() > before, "{before} of {}", kept.len());
    }

    #[test]
    fn a_walk_through_a_room_begins_at_the_board_and_asks_it_no_more() {
        let mut r = in_a_room("walk", 0, 0);
        r.b = Boardless::new(&Options { phone: r.dir.join(PHONE_JSON), board_s: None, room: true, no_board: false, best: None, twin: None, wait: true }, &r.dir, &r.cfg).unwrap();
        r.until(12.0, |f| f.began.is_some());
        let (from, mut by_board, mut line) = (r.t, 0, 0);
        while r.t < from + ROOM_BOARD_S + 3.0 {
            let out = r.next();
            assert_eq!(out[h::DETECTED], 1.0, "at {}: {}", r.t, r.b.status());
            if r.t < from + ROOM_BOARD_S - 0.1 {
                by_board += (out[h::POSE_FROM_MARKERS] == 0.0) as usize;
            } else if r.t > from + ROOM_BOARD_S + 0.1 {
                // the board is in sight all the time
                assert_eq!(out[h::POSE_FROM_MARKERS], 1.0, "at {}", r.t);
                let off = r.off(&out).unwrap();
                assert!(off < 3.0, "{off:.2} mm off at {}", r.t);
                // no scan goes on, and no volume cuts the line
                assert!(layer_points(&out, layer::LASER_IN).is_empty() && layer_points(&out, layer::LASER_OUT).is_empty());
                let n = layer_points(&out, layer::LASER_RAW).len();
                assert_eq!(out[h::LASER_POINTS] as usize, n);
                line += n;
            }
        }
        assert!(by_board > 100 && line > 1000, "{by_board} {line}");
        // somebody turns the board, all in sight: the room stands where it stood
        let (at, was) = (r.t, r.t + 0.5);
        r.turned = Box::new(move |t| if t > was { 0.5 } else { 0.0 });
        while r.t < at + 4.0 {
            let out = r.next();
            assert_eq!(out[h::POSE_FROM_MARKERS], 1.0, "at {}: {}", r.t, r.b.status());
            let off = board::off(&pose_of(&out), &way(r.t - DT), 288.0, 288.0);
            assert!(off < 5.0, "{off:.2} mm off at {}", r.t);
        }
        assert!(r.b.status()["moved"] == json!(0) && !r.b.notes.iter().any(|n| n.contains("moved by hand")), "{:?}", r.b.notes);
    }

    /// The floor the board lies on, and nothing else.
    #[derive(Debug)]
    struct Floor;

    impl Sight for Floor {
        fn look(&self, eye: V3, rays: &[V3], seen: &mut Vec<Option<easyscanner_track::twin::Surface>>) {
            seen.clear();
            seen.extend(rays.iter().map(|r| Some(-eye[2] / r[2]).filter(|far| *far > 0.0).map(|far| easyscanner_track::twin::Surface { far, normal: [0.0, 0.0, -1.0], of: 7 })));
        }
    }

    /// Who builds the room has to know whether the board lies or hangs on a wall. A table's scan does not ask.
    #[test]
    fn in_a_room_with_a_board_it_is_told_which_way_is_down_in_its_frame() {
        for (name, falls) in [("lies", [0.0, 0.0, 9810.0]), ("hangs", [0.0, 9810.0, 0.0])] {
            let mut r = Rig::new(name, None);
            (r.room, r.falls) = (Some(carpet()), falls);
            r.b = Boardless::new(&Options { phone: r.dir.join(PHONE_JSON), board_s: None, room: true, no_board: false, best: None, twin: None, wait: true }, &r.dir, &r.cfg).unwrap();
            r.until(14.0, |f| f.began.is_some());
            let to = r.t + ROOM_BOARD_S + 1.0;
            while r.t < to {
                r.next();
            }
            let told = r.b.part().unwrap();
            let down: V3 = serde_json::from_value(told["down"].clone()).unwrap();
            assert!(norm(sub(down, scale(falls, 1.0 / 9810.0))) < 2f64.to_radians() && told.as_object().unwrap().len() == 1, "{name}: {told}");
            r.b.follower = None;
            let log = fs::read_to_string(r.dir.join(LOG_JSONL)).unwrap();
            assert!(log.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).filter(|l| l["pose"] == json!("map")).all(|l| l["down"].is_array() && l.get("part").is_none()), "{name}");
        }
        assert!(Rig::new("lies-table", None).b.part().is_none());
    }

    #[test]
    fn a_twin_is_asked_in_every_frame_of_a_walk_and_changes_nothing() {
        let mut rigs = ["alone", "twin"].map(|name| {
            let mut r = in_a_room(name, 0, 0);
            let twin = (name == "twin").then(|| Room { sight: Arc::new(Floor), helps: false });
            r.b = Boardless::new(&Options { phone: r.dir.join(PHONE_JSON), board_s: None, room: true, no_board: false, best: None, twin, wait: true }, &r.dir, &r.cfg).unwrap();
            r.until(12.0, |f| f.began.is_some());
            r
        });
        let end = rigs[0].t + ROOM_BOARD_S + 2.0;
        while rigs[0].t < end {
            // but for how long the engine took
            let of = |r: &mut Rig| r.next().iter().enumerate().filter(|(i, _)| !(h::T_TOTAL_MS..=h::T_LASER_MS).contains(i)).map(|(_, v)| v.to_bits()).collect::<Vec<_>>();
            let [a, b] = rigs.each_mut().map(of);
            assert!(a == b, "at {}: from {:?} on", rigs[0].t, a.iter().zip(&b).position(|(a, b)| a != b));
        }
        let log = |r: &mut Rig| -> Vec<Value> {
            let path = r.dir.join(LOG_JSONL);
            r.b.follower = None;
            fs::read_to_string(path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).filter(|l: &Value| l["pose"] == json!("map")).collect()
        };
        let [alone, twin] = rigs.each_mut().map(log);
        assert!(alone.len() > 40 && alone.len() == twin.len(), "{} {}", alone.len(), twin.len());
        for (a, b) in alone.iter().zip(&twin) {
            assert!(a.get("twin").is_none() && (&a["r"], &a["t"], &a["looked"]) == (&b["r"], &b["t"], &b["looked"]), "{a} {b}");
            assert!(b["twin"]["looked"] == b["looked"] && b["twin"]["hidden"] == json!(0), "{b}");
            // the laser's line lies on the floor
            let wall = &b["twin_line"]["walls"][0];
            assert!(wall["of"] == json!(7) && wall["mm"].as_f64().unwrap().abs() < 3.0, "{b}");
        }
    }

    /// A walk that left the board, which is covered, after a few seconds: too few to have learnt by, as on the film of 2026-12-27.
    fn walked_off(name: &str) -> Rig {
        let mut r = in_a_room(name, 0, 0);
        r.b = Boardless::new(&Options { phone: r.dir.join(PHONE_JSON), board_s: None, room: true, no_board: false, best: None, twin: None, wait: true }, &r.dir, &r.cfg).unwrap();
        r.until(12.0, |f| f.began.is_some());
        let from = r.t;
        while r.t < from + ROOM_BOARD_S + AWAY_S + 1.0 {
            r.covered = r.t > from + 4.0;
            r.next();
        }
        let (walks, learnt) = (r.f().walks, r.f().learnt);
        assert!(walks && learnt < LEARN_S - 1.0, "{walks} {learnt}");
        r
    }

    #[test]
    fn a_walk_goes_on_from_the_board_where_the_map_has_drifted_and_where_it_is_lost() {
        for (name, shift) in [("drifted", Some([0.0, 70.0, 0.0])), ("lost", None)] {
            let mut r = walked_off(name);
            r.f().forge = Some(Box::new(move |_, mut o| {
                if o.how == How::Map {
                    match (&mut o.pose, shift) {
                        (Some(p), Some(d)) => p.t = add(p.t, d),
                        _ => (o.how, o.pose) = (How::Lost, None),
                    }
                }
                o
            }));
            for _ in 0..30 {
                let out = r.next();
                assert!(r.off(&out).is_none_or(|d| d > 60.0), "{name}: the map must be wrong for this test");
            }
            r.covered = false;
            let at = r.t;
            let mut out = r.next();
            while r.off(&out).is_none_or(|d| d > 1.0) {
                assert!(r.t < at + 1.0, "{name}: {}", r.b.status());
                out = r.next();
            }
            assert!(r.b.notes.iter().any(|n| n.contains("board")) && r.b.status()["moved"] == json!(0) && !r.f().alone, "{:?}", r.b.notes);
        }
    }

    /// A walk that has left the board, which is out of sight; from here on the tracker tells what `map` makes of its pose, `None`: the way is lost.
    fn walks_by(name: &str, map: impl Fn(f64, Pose) -> Option<Pose> + Send + 'static) -> Rig {
        let mut r = walked_off(name);
        r.f().forge = Some(Box::new(move |t, mut o| {
            if o.how == How::Map {
                o.pose = o.pose.and_then(|p| map(t, p));
                o.how = if o.pose.is_some() { How::Map } else { How::Lost };
            }
            o
        }));
        (0..5).for_each(|_| drop(r.next()));
        r
    }

    /// The next frame, so long, s, after the one before it.
    fn after(r: &mut Rig, gap: f64) -> Vec<f32> {
        r.t += gap - DT;
        r.next()
    }

    fn on_from_the_board(r: &Rig) -> bool {
        r.b.notes.iter().any(|n| n.contains("found again by the board") || n.contains("the board was seen again"))
    }

    /// Lost in a large map a frame takes long, and who walks by the board shows it for a moment: that is enough, however few frames it is.
    #[test]
    fn a_lost_way_goes_on_from_a_board_that_is_seen_for_a_moment() {
        for gaps in [&[0.17][..], &[0.1, 0.17, 0.13]] {
            let mut r = walks_by("moment", |_, _| None);
            for i in 0..8 {
                after(&mut r, gaps[i % gaps.len()]);
            }
            r.covered = false;
            let (from, mut i) = (r.t, 0);
            while r.t + gaps[i % gaps.len()] - DT < from + 0.6 {
                after(&mut r, gaps[i % gaps.len()]);
                i += 1;
            }
            assert!(on_from_the_board(&r) && !r.f().alone, "{gaps:?}: {i} frames: {:?}", r.b.notes);
            let out = r.next();
            assert!(r.off(&out).is_some_and(|d| d < 1.0), "{gaps:?}: {:?}", r.off(&out));
        }
    }

    /// At the camera's pace it takes ten frames, and as many at any pace where there is a map to give up; a way that is lost goes on after fewer slow ones.
    #[test]
    fn at_the_camera_s_pace_the_board_is_believed_in_the_tenth_frame() {
        let drifted = Some([0.0, 70.0, 0.0]);
        for (gap, map, frames) in [(DT, None, 10), (DT, drifted, 10), (0.1, None, 4), (0.143, drifted, 10), (0.33, None, 3), (0.5, None, 3), (0.5, drifted, 10)] {
            let mut r = walks_by("tenth", move |_, p| map.map(|d| Pose { t: add(p.t, d), ..p }));
            r.covered = false;
            let n = (1..30).find(|_| { after(&mut r, gap); on_from_the_board(&r) });
            assert_eq!(n, Some(frames), "each {gap:.2} s, {map:?}: {:?}", r.b.notes);
        }
    }

    /// One or two that are wrong decide nothing, at whatever pace they come, nor do some more within a moment.
    #[test]
    fn a_few_poses_of_the_board_decide_nothing() {
        let mut r = walks_by("few", |_, _| None);
        for (gap, most) in [(DT, 8), (0.1, 3), (0.17, 2), (0.27, 2), (0.5, 2)] {
            for few in [1, 2, most, 1, 2, most] {
                r.covered = false;
                (0..few).for_each(|_| drop(after(&mut r, gap)));
                r.covered = true;
                after(&mut r, gap);
                assert!(!on_from_the_board(&r) && !r.f().alone && r.f().lost, "{few} frames each {gap:.2} s: {:?}", r.b.notes);
            }
        }
        // nor do those that lie so far apart that nobody knows what was between them
        r.covered = false;
        (0..6).for_each(|_| drop(after(&mut r, BREAK_S + 0.1)));
        assert!(!on_from_the_board(&r) && !r.f().alone && r.f().lost, "{:?}", r.b.notes);
    }

    /// A board that somebody carries by moves against the map: it says nothing of where the camera is.
    #[test]
    fn a_board_in_a_hand_is_not_taken_at_any_pace() {
        let mut r = walks_by("hand", |t, p| Some(Pose { t: add(p.t, [0.0, 40.0 + 120.0 * (t % 2.0), 0.0]), ..p }));
        r.covered = false;
        for gap in [DT, 0.1, 0.143] {
            let end = r.t + 1.9;
            while r.t < end {
                after(&mut r, gap);
            }
            assert!(!on_from_the_board(&r) && !r.f().alone, "each {gap:.2} s: {:?}", r.b.notes);
        }
        // with no map to see it against the gyroscope tells
        for gap in [DT, 1.0 / 15.0, 0.143, 0.25, 0.7] {
            let mut r = in_a_hand("hand-lost");
            let n = (1..=((20.0 / gap) as usize).min(40)).find(|_| { after(&mut r, gap); on_from_the_board(&r) });
            assert!(n.is_none() && !r.f().alone, "each {gap:.2} s: in frame {n:?}");
            r.turned = Box::new(|_| 0.0);
            assert!((0..20).any(|_| { after(&mut r, gap); on_from_the_board(&r) }), "each {gap:.2} s: it lies still again");
        }
        // nor where only the frames that are searched take long
        let mut r = in_a_hand("hand-searched");
        let (from, mut gap) = (r.t, DT);
        while r.t < from + 10.0 {
            after(&mut r, gap);
            assert!(!on_from_the_board(&r) && !r.f().alone, "after {:.2} s", r.t - from);
            gap = if searches(&mut r) { 0.6 } else { DT };
        }
    }

    /// The way is lost, and a hand turns the board to and fro in sight.
    fn in_a_hand(name: &str) -> Rig {
        let mut r = walks_by(name, |_, _| None);
        (r.covered, r.turned) = (false, Box::new(|t: f64| 0.15 * (5.0 * t).sin()));
        r
    }

    /// What was seen of a hand says nothing of a board that nobody can tell it of any more, or that was out of sight since: it is believed as soon as any other.
    #[test]
    fn a_board_that_a_hand_has_let_go_is_believed_as_any_other() {
        for (deaf, gap, frames) in [(true, DT, 20), (true, 0.143, 5), (false, DT, 10)] {
            let mut r = in_a_hand("let-go");
            while r.f().moved < 2 {
                assert!(!on_from_the_board(&r) && !r.f().alone);
                r.next();
            }
            r.turned = Box::new(|_| 0.0);
            if deaf {
                // the sensors stop for good
                r.sent = None;
            } else {
                r.covered = true;
                after(&mut r, BREAK_S + 0.1);
                r.covered = false;
            }
            assert!(r.f().moved > 0);
            let n = (1..=frames).find(|_| { after(&mut r, gap); on_from_the_board(&r) });
            assert!(if deaf { n.is_some() } else { n == Some(frames) }, "sensors stopped {deaf}, each {gap:.2} s: in frame {n:?}");
        }
    }

    /// It is given up for the whole walk, so it takes as many frames as ever, however slowly they come.
    #[test]
    fn a_board_that_was_carried_away_is_given_up_after_ten_frames_and_not_before() {
        for (gap, lost) in [(DT, false), (0.143, false), (0.143, true), (0.5, true)] {
            let mut r = walks_by("far", move |_, p| (!lost).then_some(p));
            (r.covered, r.turned) = (false, Box::new(|_| 0.5));
            let n = (1..40).find(|_| { after(&mut r, gap); r.f().alone });
            assert_eq!(n, Some(10), "each {gap:.2} s, lost {lost}: {:?}", r.b.notes);
            assert!(!on_from_the_board(&r));
        }
    }

    fn searches(r: &mut Rig) -> bool {
        r.f().tracker.as_ref().unwrap().opt.search
    }

    /// The search is what makes a frame take long while the way is lost: it is left out where the board is about to say where the camera is, there alone, and
    /// not for ever.
    #[test]
    fn a_lost_way_is_not_searched_for_in_a_frame_that_shows_the_board() {
        let lost = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let is = lost.clone();
        let mut r = walks_by("search", move |_, p| (!is.load(std::sync::atomic::Ordering::Relaxed)).then_some(p));
        r.covered = false;
        for _ in 0..20 {
            r.next();
            assert!(!r.f().lost && searches(&mut r), "a way that is not lost is looked for as ever");
        }
        r.covered = true;
        lost.store(true, std::sync::atomic::Ordering::Relaxed);
        (0..3).for_each(|_| drop(r.next()));
        assert!(r.f().lost && searches(&mut r), "the board is out of sight");
        r.covered = false;
        for i in 0..9 {
            r.next();
            assert!(r.f().lost && searches(&mut r) == (i == 0), "frame {i}");
        }
        r.next();
        assert!(on_from_the_board(&r));
        r.next();
        assert!(searches(&mut r), "it is not lost any more");
        // one that was carried away says nothing, and then it is searched again
        let mut r = walks_by("search-far", |_, _| None);
        (r.covered, r.turned) = (false, Box::new(|_| 0.5));
        let mut n = 0;
        while !r.f().alone {
            r.next();
            assert!(searches(&mut r) == (n == 0), "frame {n}");
            n += 1;
        }
        r.next();
        assert!(r.f().lost && searches(&mut r));
        // and one that is seen now and then, too seldom in a row to be believed, keeps nobody from searching for long
        for (gap, seen) in [(DT, 8), (1.0 / 15.0, 4), (0.143, 2)] {
            let mut r = walks_by("search-now-and-then", |_, _| None);
            let from = r.t;
            for n in 0.. {
                if r.t > from + 5.0 {
                    break;
                }
                r.covered = n % (seen + 1) == seen;
                after(&mut r, gap);
                assert!(searches(&mut r) || r.t < from + BOARD_SAYS_S + 2.0 * gap, "{seen} in a row, each {gap:.2} s: at {:.2} s", r.t - from);
            }
            assert!(r.f().lost && !on_from_the_board(&r) && !r.f().alone);
        }
    }

    /// A board that says now the one and now the other is soon searched beside, and each frame takes long again: once it lies still it is believed all the same.
    #[test]
    fn a_board_that_lies_still_at_last_is_believed_however_long_a_frame_is_searched() {
        for slow in [0.2, 0.3, 0.4, 0.5, 1.0] {
            let mut r = walks_by("still", |_, _| None);
            let from = r.t;
            (r.covered, r.turned) = (false, Box::new(move |t: f64| if t < from + 1.2 && ((t - from) * 30.0).round() as i64 % 8 < 4 { 0.5 } else { 0.0 }));
            let (mut gap, mut searched) = (DT, 0);
            while !on_from_the_board(&r) {
                assert!(r.t < from + 1.2 + 5.0 * slow && !r.f().alone, "{slow} s: {searched} frames searched: {:?}", r.b.notes);
                after(&mut r, gap);
                gap = if searches(&mut r) { slow } else { DT };
                searched += usize::from(gap == slow);
            }
            assert!(r.t > from + 1.2 && searched > 1, "{slow} s: {searched} frames searched");
        }
    }

    /// Lost for longer than the sensors know where it is, and then all is in sight again, the board too: what was mapped so far is kept where the picture
    /// tells the place.
    #[test]
    fn a_map_that_still_tells_the_place_is_not_given_up_for_the_board() {
        for dark in [0.5, 3.5] {
            let mut r = walked_off("dark");
            let known = r.f().map.0;
            r.dark = true;
            let to = r.t + dark;
            while r.t < to {
                r.next();
            }
            assert!(r.f().lost);
            (r.dark, r.covered) = (false, false);
            let off = (0..20).map(|_| { let out = r.next(); r.off(&out) }).collect::<Vec<_>>();
            assert!(off[4..].iter().all(|d| d.is_some_and(|d| d < 1.0)), "{dark} s: {off:?}");
            let now = r.f().map.0;
            // one begun anew has about half as many
            assert!(!on_from_the_board(&r) && now > known * 3 / 4, "{dark} s: {known} points, then {now}: {:?}", r.b.notes);
        }
    }

    #[test]
    fn a_board_that_was_carried_away_is_not_believed_any_more() {
        let mut r = walked_off("carried");
        (r.covered, r.turned) = (false, Box::new(|_| 0.5));
        let at = r.t;
        while r.t < at + 3.0 {
            let out = r.next();
            assert_eq!(out[h::POSE_FROM_MARKERS], 1.0, "at {}: {}", r.t, r.b.status());
            let off = board::off(&pose_of(&out), &way(r.t - DT), 288.0, 288.0);
            assert!(off < 5.0, "{off:.2} mm off at {}", r.t);
        }
        assert!(r.f().alone && r.b.status()["moved"] == json!(0) && !r.b.notes.iter().any(|n| n.contains("moved by hand")), "{:?}", r.b.notes);
    }

    /// A rig on a walk with no board, though one lies there where not `gone`. The laser's plane is the room's own, which names no lens,
    /// and is not in the engine's folder.
    fn nowhere(name: &str, gone: bool) -> Rig {
        let mut r = Rig::new(name, None);
        (r.room, r.gone) = (Some(carpet()), gone);
        let folder = r.dir.join("room");
        fs::create_dir(&folder).unwrap();
        fs::rename(r.dir.join(PHONE_JSON), folder.join(PHONE_JSON)).unwrap();
        fs::remove_file(r.dir.join(config::PLANE_FILE)).unwrap();
        put_plane(&r, 1.0, json!(null));
        r.b = Boardless::new(&Options { phone: folder.join(PHONE_JSON), board_s: None, room: true, no_board: true, best: None, twin: None, wait: true }, &r.dir, &r.cfg).unwrap();
        r
    }

    /// The room's plane, `far` times as far from the camera as it is, of the lens `k`.
    fn put_plane(r: &Rig, far: f64, k: Value) {
        let (n, d) = truth_plane();
        fs::write(r.dir.join("room").join(config::PLANE_FILE), json!({"n": n, "d": d * far, "frame": "opencv_camera_mm", "camera_id": "0", "k": k}).to_string()).unwrap();
    }

    fn by_map(f: &Follower) -> bool {
        f.last["pose"] == "map"
    }

    /// The layers of a result.
    fn kinds(out: &[f32]) -> Vec<f32> {
        let (mut at, mut kinds) = (h::LEN, Vec::new());
        while at < out.len() {
            kinds.push(out[at]);
            at += 3 + (out[at + 1] * out[at + 2]) as usize;
        }
        kinds
    }

    /// The pose told, in the true world, where the frame it is told in lies as `from`, a pose told and the true one, says.
    fn in_the_world(told: &Pose, from: &(Pose, Pose)) -> Pose {
        let by = Pose { r: mat_mul(&transpose(&from.1.r), &from.0.r), t: mat_t_vec(&from.1.r, sub(from.0.t, from.1.t)) };
        Joined { part: 0, by }.pose(told)
    }

    #[test]
    fn a_walk_with_no_board_begins_where_the_camera_is_and_tells_its_size() {
        let mut r = nowhere("nowhere", true);
        let out = r.next();
        let s = r.b.status();
        assert_eq!((&s["no_board"], &s["ready"], &s["needs_board"], &s["why"], &s["part"]), (&json!(true), &json!(true), &json!(false), &Value::Null, &json!(0)), "{s}");
        assert!(s["growing"]["points_needed"].as_u64().unwrap() > 0 && s["line"].as_u64().unwrap() > 100, "{s}");
        // where the line falls is told before there is a pose
        assert!(out[h::DETECTED] == 0.0 && out[h::CAM_X].is_nan() && kinds(&out) == [layer::LASER_RAW] && out[h::LASER_POINTS] as usize == layer_points(&out, layer::LASER_RAW).len());
        r.until(10.0, by_map);
        let out = r.next();
        let from = (pose_of(&out), way(r.t - DT));
        // its z is down, as the board's is here
        let down = mat_t_vec(&from.0.r, mat_vec(&from.1.r, [0.0, 0.0, 1.0]));
        assert!(down[2] > 2f64.to_radians().cos(), "{down:?}");
        let (mut told, mut truth, mut most) = (0.0, 0.0, 0.0f64);
        for _ in 0..240 {
            let out = r.next();
            assert_eq!((out[h::DETECTED], out[h::POSE_FROM_MARKERS]), (1.0, 1.0), "at {}: {}", r.t, r.b.status());
            // of the board nothing is drawn
            assert_eq!(kinds(&out), [layer::LASER_RAW]);
            assert_eq!((out[h::LASER_STATE], out[h::LASER_POINTS] as usize), (2.0, layer_points(&out, layer::LASER_RAW).len()));
            let (p, q) = (pose_of(&out), way(r.t - DT));
            assert!((out[h::DISTANCE] as f64 / q.to_cam([144.0, 144.0, 0.0])[2] - 1.0).abs() < 0.15, "{}", out[h::DISTANCE]);
            most = most.max(board::off(&in_the_world(&p, &from), &q, 288.0, 288.0));
            told += norm(sub(p.camera_position(), from.0.camera_position()));
            truth += norm(sub(q.camera_position(), from.1.camera_position()));
        }
        assert!((told / truth - 1.0).abs() < 0.005 && most < 1.5, "{:.4} of its size, {most:.1} mm off at most", told / truth);
        let s = r.b.status();
        assert_eq!((&s["growing"], &s["pose"], &s["frames"]["board"], &s["why"]), (&Value::Null, &json!("map"), &json!(0), &Value::Null));
        let part = r.b.part().unwrap();
        assert_eq!((&part["part"], &part["laid"]), (&json!(0), &json!([])));
        // … and it is told which way that is
        assert!(part["down"][2].as_f64().unwrap() > 2f64.to_radians().cos(), "{part}");
        r.f().log.as_mut().unwrap().flush().unwrap();
        let log = fs::read_to_string(r.dir.join(LOG_JSONL)).unwrap();
        assert!(log.lines().count() > 240 && log.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()).all(|l| l["part"] == json!(0) && l.get("down").is_some()));
        // a scan begun in the engine is none of a room's: the map stays
        r.start("s");
        let out = r.next();
        assert_eq!((out[h::DETECTED], out[h::IN_VOLUME], out[h::CLOUD_RAW]), (1.0, 0.0, 0.0));
    }

    #[test]
    fn on_a_walk_with_no_board_one_that_lies_there_has_no_say() {
        let mut r = nowhere("ignored", false);
        let mut told = 0;
        let at = 9.0;
        r.turned = Box::new(move |t| 0.5 * ((t - at) / 0.8).clamp(0.0, 1.0));
        let mut from = None;
        while r.t < at + 3.0 {
            let out = r.next();
            assert_eq!(out[h::DETECTED], out[h::POSE_FROM_MARKERS], "at {}: the engine's pose is not told", r.t);
            assert!(kinds(&out).iter().all(|k| *k == layer::LASER_RAW) && out[h::N_CORNERS] > 30.0, "the engine must see it for this test");
            if out[h::DETECTED] == 1.0 {
                let from = from.get_or_insert((pose_of(&out), way(r.t - DT)));
                let off = board::off(&in_the_world(&pose_of(&out), from), &way(r.t - DT), 288.0, 288.0);
                assert!(off < 8.0, "{off:.1} mm off at {}", r.t);
                told += 1;
            }
        }
        let f = r.f();
        assert!(told > 150 && f.shape.is_none() && f.views.is_empty() && f.finding.is_none() && f.moves == 0, "{told}");
        // what is calibrated on the board needs its pose
        r.say(cmd::PLANE_START, "");
        let out = r.next();
        assert_eq!((out[h::PLANE_ACTIVE], out[h::DETECTED], out[h::POSE_FROM_MARKERS]), (1.0, 1.0, 0.0));
        r.say(cmd::PLANE_STOP, "");
        assert!(r.next()[h::POSE_FROM_MARKERS] == 1.0);
        // nor does it have one when this fails
        assert!(r.b.guarded(|_| -> () { panic!("on purpose") }).is_none());
        let out = r.next();
        assert!(out[h::DETECTED] == 0.0 && kinds(&out).is_empty() && r.b.part().is_none());
        assert_eq!((&r.b.status()["why"], &r.b.status()["needs_board"]), (&json!("it failed"), &json!(false)));
    }

    /// In a room the time is short: there only the best of the known points are looked for, where nothing else is asked for.
    #[test]
    fn in_a_room_only_the_best_points_are_looked_for_and_at_a_table_all() {
        for (i, (room, no_board, best, want)) in [(false, false, None, 0), (true, false, None, 250), (true, true, None, 250), (true, false, Some(0), 0), (false, false, Some(120), 120)].into_iter().enumerate() {
            let mut r = Rig::new(&format!("best{i}"), None);
            r.b = Boardless::new(&Options { phone: r.dir.join(PHONE_JSON), board_s: None, room, no_board, best, twin: None, wait: true }, &r.dir, &r.cfg).unwrap();
            r.next();
            assert_eq!(r.f().tracker.as_ref().expect("the sensors begin it").opt.best, want, "{room} {no_board} {best:?}");
        }
    }

    #[test]
    fn with_no_board_and_no_laser_plane_nothing_begins_and_that_is_said() {
        let mut r = nowhere("planeless", true);
        let lacks = |r: &Rig| r.b.status()["why"].as_str().is_some_and(|w| w.contains("laser's plane is not known"));
        fs::remove_file(r.dir.join("room").join(config::PLANE_FILE)).unwrap();
        r.b = Boardless::new(&Options { phone: r.dir.join("room").join(PHONE_JSON), board_s: None, room: true, no_board: true, best: None, twin: None, wait: true }, &r.dir, &r.cfg).unwrap();
        assert!(lacks(&r) && r.b.status()["ready"] == json!(false) && r.b.status()["needs_board"] == json!(false), "{}", r.b.status());
        let k = truth_k();
        let lens = |fx: f64| json!({"fx": fx, "fy": k.fy, "cx": k.cx, "cy": k.cy, "dist": k.dist, "width": k.width, "height": k.height});
        // of another lens it is none
        put_plane(&r, 1.0, lens(1.02 * k.fx));
        for _ in 0..2 * AGAIN {
            assert_eq!(r.next()[h::DETECTED], 0.0);
        }
        assert!(lacks(&r) && r.f().tracker.as_ref().unwrap().believed().is_none());
        assert_eq!(r.b.notes.iter().filter(|n| n.contains("laser's plane is not known")).count(), 1, "said once");
        // the engine's own will do, …
        let (n, d) = truth_plane();
        let far = |r: &mut Rig| r.f().plane.map_or(0.0, |p| p.1 / d);
        config::save_plane(&r.dir, "0", &SavedPlane { n, d, k: Some(k) }, 0.05, 1000).unwrap();
        r.f().reload();
        assert!(!lacks(&r) && (far(&mut r) - 1.0).abs() < 1e-9);
        // … and the room's, calibrated in the middle of the run, is better: what was begun by the other is begun anew
        r.until(10.0, by_map);
        put_plane(&r, 1.1, lens(k.fx));
        for _ in 0..AGAIN {
            r.next();
        }
        assert!((far(&mut r) - 1.1).abs() < 1e-9 && r.b.status()["growing"].is_object() && r.b.status()["why"] == Value::Null, "{}", r.b.status());
        // no sensors
        let mut r = nowhere("senseless", true);
        r.sent = None;
        for _ in 0..IDLE + AGAIN {
            r.next();
        }
        assert!(r.b.status()["why"].as_str().is_some_and(|w| w.contains("no motion sensors")) && r.b.status()["ready"] == json!(false), "{}", r.b.status());
        r.sent = Some(r.t);
        r.until(10.0, by_map);
        assert_eq!(r.b.status()["why"], Value::Null);
    }

    /// The plane's file is half written when it is read again, a sensor stops, the camera's clock begins anew: the walk is not thrown away
    /// for the first, the second is said, and after the third nobody takes the new map for the old one.
    #[test]
    fn with_no_board_what_goes_wrong_on_the_way_is_no_other_walk() {
        let mut r = nowhere("trouble", true);
        r.until(10.0, by_map);
        let plane = r.f().plane;
        fs::write(r.dir.join("room").join(config::PLANE_FILE), "{\"n\": [0.1, ").unwrap();
        for _ in 0..2 * AGAIN {
            assert_eq!(r.next()[h::DETECTED], 1.0, "at {}", r.t);
        }
        assert!(r.f().plane == plane && by_map(r.f()) && r.b.part().unwrap()["part"] == json!(0));
        r.sent = None;
        let at = r.t;
        while r.t < at + QUIET_S + 1.5 {
            r.next();
        }
        let s = r.b.status();
        assert!(s["why"].as_str().is_some_and(|w| w.contains("the gyroscope tells nothing")) && s["ready"] == json!(false), "{s}");
        // they tell again, and the clock is back by some seconds
        r.t -= CLOCK_S + 1.0;
        r.sent = Some(r.t - 0.5);
        r.until(10.0, |f| f.last["pose"] == "apart");
        assert!(r.b.part().unwrap()["part"].as_u64().unwrap() > 0 && r.b.status()["why"] == Value::Null, "{}", r.b.status());
        r.f().log.as_mut().unwrap().flush().unwrap();
        let log = fs::read_to_string(r.dir.join(LOG_JSONL)).unwrap();
        let of: Vec<Value> = log.lines().map(|l| serde_json::from_str(l).unwrap()).filter(|l: &Value| l.get("r").is_some()).collect();
        assert!(of.iter().all(|l| (l["pose"] == "map") == (l["part"] == json!(0))), "{log}");
    }

    /// The line of a program that watches.
    fn seen_by_a_reader(r: &Rig, out: &[f32]) -> Value {
        let v = crate::view::View::default();
        v.frame(1, (2, 2), vec![0; 6], crate::yuv::Colour::CAMERA, out, r.b.part());
        let b = v.newest(0, true).unwrap();
        serde_json::from_slice(&b[..b.iter().position(|c| *c == b'\n').unwrap()]).unwrap()
    }

    #[test]
    fn with_no_board_a_part_is_told_in_its_own_frame_and_where_it_was_laid_ever_after() {
        let mut r = nowhere("parts", true);
        // the tracker's own number of the first map is another
        r.f().restart();
        r.until(10.0, by_map);
        let first = r.f().first;
        let by = Pose { r: rodrigues([0.02, -0.01, 0.05]), t: [250.0, -10.0, 6.0] };
        let mut n = 0;
        r.f().forge = Some(Box::new(move |_, mut o| {
            n += 1;
            let p = o.pose.expect("it is followed");
            if n <= 20 {
                (o.how, o.part, o.pose) = (How::Apart, first + 3, Some(Pose { r: mat_mul(&p.r, &by.r), t: add(p.t, mat_vec(&p.r, by.t)) }));
            } else if n == 21 {
                o.joined = vec![Joined { part: first + 3, by }, Joined { part: first + 2, by }];
            }
            o
        }));
        let mut on_the_map = Vec::new();
        for i in 0..30 {
            let out = r.next();
            assert_eq!((out[h::DETECTED], out[h::POSE_FROM_MARKERS], kinds(&out)), (1.0, 1.0, vec![layer::LASER_RAW]), "{i}");
            let j = seen_by_a_reader(&r, &out);
            assert_eq!((&j["part"], j["laid"].as_array().unwrap().len()), (&json!(if i < 20 { 3 } else { 0 }), if i < 20 { 0 } else { 2 }), "{i}: {j}");
            let p = pose_of(&out);
            on_the_map.push(if i < 20 { Joined { part: 3, by }.pose(&p) } else { p });
            assert_eq!(r.b.status()["pose"], json!(if i < 20 { "apart" } else { "map" }));
            if i == 29 {
                assert_eq!(r.b.part().unwrap()["laid"], json!([{"part": 3, "r": by.r, "t": by.t}, {"part": 2, "r": by.r, "t": by.t}]));
                assert_eq!((&j["laid"][0]["part"], &j["laid"][1]["t"][0], j["laid"][0]["r"][2].as_array().map(Vec::len)), (&json!(3), &json!(250.0), Some(3)));
            }
        }
        // by what is told of the part it is one way
        assert!(on_the_map.windows(2).all(|w| norm(sub(w[0].camera_position(), w[1].camera_position())) < 6.0));
        r.f().log.as_mut().unwrap().flush().unwrap();
        let log = fs::read_to_string(r.dir.join(LOG_JSONL)).unwrap();
        assert_eq!((log.matches("\"part\":3").count(), log.matches("\"event\":\"joined\"").count()), (21, 2));
        // a table's scan has nothing of it
        let told = Rig::new("table", None).b.part();
        assert!(told.is_none());
    }

    #[test]
    fn with_no_board_the_walk_goes_on_in_a_new_part_after_a_loss() {
        let mut r = nowhere("after", true);
        r.until(10.0, by_map);
        r.dark = true;
        for _ in 0..25 {
            r.next();
        }
        assert!(r.b.status()["pose"] == json!("lost"), "{}", r.b.status());
        r.dark = false;
        r.until(12.0, |f| f.last["pose"] == "apart");
        let out = r.next();
        let from = (pose_of(&out), way(r.t - DT));
        let part = r.b.part().unwrap();
        assert!(part["part"].as_u64().unwrap() > 0 && part["laid"] == json!([]) && r.b.status()["part"] == part["part"], "{part}");
        for _ in 0..60 {
            let out = r.next();
            assert_eq!((out[h::DETECTED], out[h::POSE_FROM_MARKERS]), (1.0, 1.0), "{}", r.b.status());
            let off = board::off(&in_the_world(&pose_of(&out), &from), &way(r.t - DT), 288.0, 288.0);
            assert!(off < 6.0, "{off:.1} mm off at {}", r.t);
        }
    }

    #[test]
    fn a_board_turned_under_a_cover_is_noticed_by_a_flash() {
        moved_unseen(0, 25.0, true, 0.0);
    }

    #[test]
    fn a_board_turned_under_a_cover_is_noticed_through_a_rolling_shutter() {
        moved_unseen(29_650_000, 25.0, true, 0.0);
    }

    #[test]
    fn a_nudged_board_is_noticed_through_a_rolling_shutter() {
        moved_unseen(29_650_000, 3.0, false, 0.0);
    }

    /// The board covered from `cover.0` to `cover.1`, s after the scan began, and turned meanwhile by `deg`; nothing seen at all in
    /// the last tenth of a second of that, where `lost`. The frames told over 4 mm wrong that stay in the scan, and the rig.
    fn turned_and_lost(skew: i64, cover: (f64, f64), deg: f64, lost: bool) -> (usize, Rig) {
        let mut r = in_a_room(&format!("lost{skew}{}{deg}", cover.0), skew, skew);
        r.block = true;
        r.start("s");
        let from = r.t;
        r.turned = Box::new(move |t| deg.to_radians() * ((t - from - cover.0 - 0.5) / 0.8).clamp(0.0, 1.0));
        let mut bad = Vec::new();
        while r.t < from + cover.1 + 4.0 {
            let s = r.t - from;
            r.dark = lost && s > cover.1 - 0.1 && s < cover.1;
            r.covered = s > cover.0 && s < cover.1;
            r.sees = !r.covered;
            let out = r.next();
            if out[h::GATE_REASON] == 0.0 && r.off(&out).is_some_and(|d| d > 4.0) {
                bad.push(T0 + ((r.t - DT) * 1e9) as i64);
            }
        }
        let kept = r.fit.times();
        let before = kept.iter().filter(|t| ((**t - T0) as f64 * 1e-9) < from + cover.0).count();
        assert!(before as f64 > (cover.0 - 1.0) * 25.0, "{before}");
        (bad.iter().filter(|t| kept.contains(t)).count(), r)
    }

    /// The way is lost, or the ten seconds are not over: the board is asked for its pose the moment it is back, and lies otherwise.
    #[test]
    fn a_board_turned_unseen_is_noticed_though_its_pose_is_asked_for_at_once() {
        for (skew, cover, lost) in [(0, (11.0, 15.5), true), (29_650_000, (11.0, 15.5), true), (0, (7.0, 9.5), false), (0, (7.0, 9.5), true)] {
            let (wrong, r) = turned_and_lost(skew, cover, 25.0, lost);
            let s = r.b.status();
            assert!(wrong == 0 && s["moved"] == json!(1) && s["needs_board"] == json!(true), "{skew} {cover:?} {lost}: {wrong} {s} {:?}", r.b.notes);
            assert!((s["left_out_s"].as_f64().unwrap() - (cover.1 - cover.0)).abs() < 0.4 && r.said.len() == 1, "{s} {:?}", r.said);
        }
    }

    #[test]
    fn a_board_that_was_only_covered_is_where_it_was() {
        for (skew, cover) in [(0, (11.0, 15.5)), (29_650_000, (11.0, 15.5)), (0, (2.0, 4.5)), (0, (0.7, 6.0)), (29_650_000, (2.0, 4.5))] {
            let (wrong, r) = turned_and_lost(skew, cover, 0.0, true);
            assert!(wrong == 0 && r.b.status()["moved"] == json!(0) && r.said.is_empty(), "{skew} {cover:?}: {wrong} {} {:?}", r.b.status(), r.b.notes);
        }
    }

    /// By the shape it had, none of the board's poses is as sure as before.
    #[test]
    fn a_turned_board_whose_print_lies_otherwise_is_noticed_by_a_flash() {
        moved_unseen(0, 25.0, true, 1.0);
        // so much otherwise that its corners fit the old shape no more
        moved_unseen(0, 25.0, true, 1.6);
    }

    #[test]
    fn a_turned_board_whose_print_lies_otherwise_is_noticed_through_a_rolling_shutter() {
        moved_unseen(29_650_000, 25.0, true, 1.0);
        moved_unseen(29_650_000, 25.0, true, 1.6);
    }

    /// The A23 tells 20.09 ms of a readout that is 29.65.
    #[test]
    fn a_board_that_lies_still_is_not_taken_for_moved_though_the_readout_is_told_wrong() {
        let mut r = in_a_room("still", 29_650_000, 20_090_000);
        r.block = true;
        r.start("s");
        let mut far = 0;
        for _ in 0..25 * 30 {
            let out = r.next();
            far += r.off(&out).is_none_or(|d| d > 4.0) as usize;
        }
        assert!(far < 10 && !r.b.notes.iter().any(|n| n.contains("moved by hand")), "{far} {:?}", r.b.notes);
        assert_eq!(r.b.status()["needs_board"], json!(false));
    }

    /// `--board-s`: an arm over the board for a moment within those seconds, which are not made up for.
    #[test]
    fn a_trials_seconds_are_over_though_the_board_was_hidden_for_a_few_of_them() {
        for hidden in [0.0, 0.7] {
            let mut r = Rig::new(&format!("trial{hidden}"), Some(4.0));
            r.until(12.0, |f| f.shape.is_some());
            r.start("s");
            let from = r.t;
            while r.t < from + 6.0 {
                let s = r.t - from;
                r.sees = !(s > 2.0 && s < 2.0 + hidden);
                r.next();
                assert!(s > 3.9 || r.b.status()["needs_board"] == json!(true), "{s:.2} {}", r.b.status());
            }
            assert_eq!(r.b.status()["needs_board"], json!(false), "{}", r.b.status());
        }
    }

    /// Turned, and then held still over: its new shape is not known, whatever the old one's poses teach.
    #[test]
    fn a_turned_board_is_needed_until_its_new_shape_is_known() {
        let mut r = Rig::new("stale", None);
        r.until(12.0, |f| f.began.is_some());
        for _ in 0..330 {
            r.next();
        }
        r.f().fresh = false;
        assert_eq!(r.b.status()["needs_board"], json!(false), "{}", r.b.status());
        let t = r.t;
        r.f().moved_board(t, None);
        let still = r.f().views.len();
        for _ in 0..20 {
            r.next();
        }
        // no view comes any more, as of a camera held still
        r.f().learnt = LEARN_S;
        r.f().views.clear();
        r.f().new_views = 0;
        assert_eq!((still, &r.b.status()["needs_board"], &r.b.status()["views"]), (0, &json!(true), &json!(0)));
    }

    #[test]
    fn a_time_that_goes_back_is_let_go_and_a_clock_begun_anew_is_followed() {
        let mut r = Rig::new("back", None);
        r.until(12.0, |f| f.began.is_some());
        for _ in 0..30 {
            r.next();
        }
        for back in [0.0, 0.01, 0.03, 0.5] {
            let t = r.t;
            r.t = t - DT - back;
            r.next();
            r.t = t;
            let out = r.next();
            assert!(r.off(&out).unwrap() < 0.8);
        }
        assert!(r.b.notes.iter().all(|n| !n.contains("failed")), "{:?}", r.b.notes);
        // the phone's clock from the start again
        while r.t < 5.0 {
            r.next();
        }
        (r.t, r.sent) = (0.0, Some(-0.5));
        r.until(3.0, |f| f.began.is_some());
        let out = r.next();
        assert!(r.off(&out).unwrap() < 0.8 && r.b.notes.iter().any(|n| n.contains("clock went back")));
    }

    #[test]
    fn a_board_turned_by_hand_is_noticed_and_all_is_mapped_anew() {
        let mut r = Rig::new("turned", None);
        r.until(12.0, |f| f.began.is_some());
        r.start("s");
        for _ in 0..60 {
            r.next();
        }
        assert!(!r.f().stale);
        // by 25 degrees in 0.8 s
        let from = r.t;
        r.turned = Box::new(move |t| 0.436 * ((t - from) / 0.8).clamp(0.0, 1.0));
        let (mut wrong, mut turning) = (0, Vec::new());
        assert!(r.b.status()["turning"] == json!(false));
        for _ in 0..240 {
            let out = r.next();
            wrong += r.off(&out).is_some_and(|d| d > 1.2) as usize;
            if r.b.status()["turning"] == json!(true) {
                turning.push(r.t - from);
            }
        }
        assert!(turning.len() > 10 && turning[0] < 0.6 && turning.last().unwrap() < &2.0, "{turning:.2?}");
        let log = { r.f().log.as_mut().unwrap().flush().unwrap(); fs::read_to_string(r.dir.join(LOG_JSONL)).unwrap() };
        let event: Value = log.lines().filter_map(|l| serde_json::from_str(l).ok()).find(|l: &Value| l["event"] == "the board was turned by hand").unwrap();
        // since when it is in doubt: within a second of the turn, by the frames' own clock
        assert!(event["since_ns"].as_i64().is_some_and(|s| ((s - r.f().base.unwrap()) as f64 * 1e-9 - from).abs() < 1.0) && wrong < 12, "{wrong} {event}");
        assert_eq!((&r.b.status()["moved"], r.b.notes.iter().filter(|n| n.contains("moved by hand")).count()), (&json!(1), 1), "{log}");
        r.until(20.0, |f| !f.needs_board());
        r.sees = false;
        for _ in 0..30 {
            let out = r.next();
            assert!(r.off(&out).is_some_and(|d| d < 0.8), "{}", r.b.status());
        }
    }

    /// Anything at any time: nothing fails, and the count told is that of the points told ([`Rig::next`]).
    #[test]
    fn whatever_comes_it_does_not_fail() {
        for seed in 1..=3u64 {
            let mut x = easyscanner_track::rng::Rng(seed);
            let mut r = Rig::new(&format!("any{seed}"), (seed == 2).then_some(2.0));
            r.until(12.0, |f| f.shape.is_some());
            r.block = true;
            r.start("s");
            let n = Cell::new(0);
            for _ in 0..260 {
                r.meta = FrameMeta::default();
                match x.below(12) {
                    0 => r.meta.exposure_ns = Some(30_000_000),
                    1 => (r.meta.exposure_ns, r.meta.skew_ns) = (Some(8_000_000), Some(29_000_000)),
                    2 if seed == 3 => (r.meta.flash_at_ns, r.meta.flash_ns) = (Some(x.below(40_000_000) as i64), Some(1)),
                    3 => r.meta.laser = Some(x.below(2) == 0),
                    _ => {}
                }
                match x.below(60) {
                    0..3 => r.sees = !r.sees,
                    3 => {
                        for v in [f32::NAN, f32::INFINITY, 1e30, -1e30] {
                            let t = T0 + (r.t * 1e9) as i64;
                            r.b.imu(KIND_GYRO, &[t], &[v; 3]);
                            r.b.imu(KIND_ACCEL, &[t], &[v; 3]);
                        }
                    }
                    4 => r.sent = r.sent.map(|s| s + 0.4),
                    5 => {
                        r.say(cmd::SCAN_STOP, "");
                        r.say(cmd::SCAN_START, "");
                    }
                    6 => {
                        r.say(cmd::CLOUD_CLEAR, "");
                        r.say(cmd::SCAN_START, "");
                    }
                    7 => {
                        n.set(n.get() + 1);
                        r.start(&format!("s{}", n.get()));
                    }
                    8 => r.t += 1.0,
                    _ => {}
                }
                r.next();
            }
            assert!(r.b.follower.is_some(), "{:?}", r.b.notes);
        }
    }

    #[test]
    fn the_stripe_is_masked_and_a_green_thing_is_not() {
        let (w, hgt) = (320usize, 240usize);
        let y = vec![100u8; w * hgt];
        let (mut u, mut v) = (vec![128u8; w * hgt / 4], vec![128u8; w * hgt / 4]);
        for j in 0..hgt / 2 {
            // a line at x = 100, and a wide green field from x = 200 on
            for i in [50].into_iter().chain(100..160) {
                (u[j * w / 2 + i], v[j * w / 2 + i]) = (110, 100);
            }
        }
        let f = YuvFrame { width: w, height: hgt, y: &y, y_stride: w, u: &u, v: &v, uv_stride: w / 2, uv_pixel_stride: 1 };
        let m = stripe_mask(&f, LaserColor::Green);
        assert!(m.near([100.0, 120.0]) && m.near([95.0, 60.0]) && !m.near([85.0, 120.0]) && !m.near([115.0, 120.0]) && !m.near([260.0, 120.0]));
        assert!(stripe_mask(&f, LaserColor::Red).on.iter().filter(|x| **x).count() < 200);
    }
}
