//! What both phones saw of one flash, joined (docs/TWO_PHONES.md): one pose of
//! the rig, one cloud from both lasers' lines, and what the two pictures say
//! together.
//!
//! [`Joint`] is given every frame of both phones after its own engine and
//! tracker have had it, in each phone's order, whichever comes first. It works
//! on a thread of its own, so that no engine waits for it.
//!
//! The two frames of a flash have the flash's number. The one that comes first
//! waits for the other, but not for a phone that is gone, nor for one that has
//! shown a later flash already, nor when two more flashes have been seen: then
//! it goes alone. Of each flash the rig has one pose ([`crate::rig`]). Where
//! the two contradict each other the one is taken that the rig's way so far and
//! the gyroscopes bear out, else the one that lays the laser's lines on the
//! surface scanned before; where neither tells, or they do not agree, nothing
//! is taken from that flash. The phone that was wrong is not believed alone
//! after that before the two agree again or the board gives it its place: one
//! frame of the other lost would else hand the rig to it.
//!
//! What the gates and each phone's own working out left in its result is taken
//! as it is. The scan made of it is kept as one phone's is
//! ([`crate::refine::Scan`]). A frame of a part of the way that is not laid on
//! the board's map goes in at once where the other phone knows where it is;
//! where neither does it is kept aside until one of the two parts is laid.
//!
//! ```text
//! joint/joint.jsonl       a line for each flash of the scan
//! joint/sessions/<id>/    the fitted clouds, as one phone's scan has them
//! joint/exports/          those of an export
//! ```

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;

use easyscanner_engine::{FrameMeta, PhotosStartArg, YuvFrame, cmd, h, layer};
use easyscanner_track::board::Shape;
use easyscanner_track::geom::log;
use easyscanner_track::image::Grey;
use easyscanner_track::mat::median;
use easyscanner_track::tracker::How;
use scan_algo::geom::{IDENTITY, Intrinsics, M3, Pose, V3, add, dot, mat_mul, mat_vec, norm, rodrigues, scale, sub, sym3_eigen, transpose};
use scan_algo::voxel::LEVELS;
use serde_json::{Value, json};

use crate::adjust::{Both, Look, Moment, Shot, StripePoint};
use crate::boardless::Parts;
use crate::refine::{self, Aside, Refiner, Scan, When, layer_points, near_enough, volume, waits};
use crate::rig::{A, B, By, EYES, Fused, LEAPS, One, Rig, Told, WAY_NS, Way, nearer, seen_from};
use crate::stereo::{AHEAD_MM, Line, Search, Stereo};
use crate::watch::Watch;

pub const JOINT_JSONL: &str = "joint.jsonl";

/// The first of two frames waits until so many later flashes were seen.
const LATE: i64 = 2;
/// Poses told lately are remembered for so many flashes.
const LATELY: usize = 16;
/// So many frames behind, the texture is left alone; and so many, frames are left out.
const BEHIND: usize = 6;
const DROWNED: usize = 60;
/// Corners are looked for in both pictures of every so many flashes: the mount turns slowly.
const TEXTURE_EVERY: u64 = 5;
/// … so many of them, so far beside their lines, px, and between these shares of the nearest and the farthest the laser lit; mm where
/// it lit nothing.
const CORNERS: usize = 160;
const ACROSS_PX: f64 = 6.0;
const DEPTHS: (f64, f64) = (0.7, 1.6);
const ANYWHERE: (f64, f64) = (180.0, 900.0);
/// How things went is told of the last so many flashes.
const RECENT: usize = 60;
/// The engines closed their sessions by themselves when so many frames in a row say so.
const CLOSED: usize = 15;
/// How far off, mm (1 sigma), a part of the way may lie as it is laid on the map; so many moments wait for that at most.
const LAID_MM: f64 = 1.0;
const HELD_MOST: usize = 4500;
/// The surface so far, in cells this large, mm; one tells once it has so many points that lie this flat, mm.
const CELL_MM: f64 = 5.0;
const CELL_POINTS: f64 = 12.0;
const CELL_FLAT_MM: f64 = 0.6;
/// Of two poses the one is right that lays so many points of the line, and this share of them, so near to it, mm, and the other less
/// than half as many.
const LIES_MM: f64 = 1.0;
const LIES: usize = 25;
const LIES_SHARE: f64 = 0.4;
/// Nothing was told by both together for so many flashes in a row: that is said.
const AT_ODDS: usize = 45;
/// The board has given a phone its place so often in a row: what its map was wrong by is gone.
const BOARD_SAYS: usize = 10;
/// a's clock so far back, ns, began anew; less is a frame out of its turn.
const CLOCK_NS: i64 = 2_000_000_000;

#[derive(Clone, Debug)]
pub struct Options {
    pub rig: Rig,
    /// When the frames are fitted to each other ([`crate::refine`]). A session's files are fitted whatever this says: no engine has a
    /// cloud of both.
    pub adjust: When,
    /// Every call is worked off before it returns: a replay is then the same every time.
    pub wait: bool,
}

/// What one phone's engine and tracker made of a frame.
pub struct Seen<'a> {
    /// [`crate::rig::A`] or [`crate::rig::B`].
    pub eye: usize,
    /// The number of the flash that lit it: the other phone's frame of this moment has the same. `None`: not known, or none did.
    pub n: Option<i64>,
    /// On a's camera clock: the flash's moment, or that of a frame without one. `None` until the clocks are known.
    pub t_ns: Option<i64>,
    /// The frame's own time on its own camera's clock.
    pub ts_ns: i64,
    pub meta: FrameMeta,
    /// The whole result, as [`crate::boardless`] left it.
    pub out: &'a [f32],
    pub frame: &'a YuvFrame<'a>,
    /// What [`crate::boardless::Boardless`] says of its parts, of the board moved and of the print, after this frame.
    pub parts: Parts,
    pub doubt: Option<i64>,
    pub shape: Option<Arc<Shape>>,
}

/// A frame's pixels, its own.
struct Planes {
    w: usize,
    h: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

impl Planes {
    fn of(f: &YuvFrame) -> Planes {
        let (cw, ch) = (f.width.div_ceil(2), f.height.div_ceil(2));
        let mut y = Vec::with_capacity(f.width * f.height);
        f.y.chunks(f.y_stride).take(f.height).for_each(|r| y.extend_from_slice(&r[..f.width]));
        let of = |p: &[u8]| {
            let mut out = Vec::with_capacity(cw * ch);
            for row in p.chunks(f.uv_stride).take(ch) {
                if f.uv_pixel_stride == 1 {
                    out.extend_from_slice(&row[..cw]);
                } else {
                    out.extend(row.iter().step_by(f.uv_pixel_stride).take(cw));
                }
            }
            out
        };
        Planes { w: f.width, h: f.height, y, u: of(f.u), v: of(f.v) }
    }

    fn frame(&self) -> YuvFrame<'_> {
        YuvFrame { width: self.w, height: self.h, y: &self.y, y_stride: self.w, u: &self.u, v: &self.v, uv_stride: self.w.div_ceil(2), uv_pixel_stride: 1 }
    }
}

/// A frame on its way to the thread.
struct Given {
    eye: usize,
    n: Option<i64>,
    t_ns: Option<i64>,
    ts_ns: i64,
    meta: FrameMeta,
    out: Vec<f32>,
    /// None where the thread is too far behind to look at it: what goes with the frame is told once and has to be heard.
    planes: Option<Planes>,
    parts: Parts,
    doubt: Option<i64>,
    shape: Option<Arc<Shape>>,
}

impl Given {
    /// It says something of frames before it.
    fn speaks(&self) -> bool {
        self.doubt.is_some() || self.parts.given_up || !self.parts.joined.is_empty()
    }
}

enum Message {
    Imu(usize, i32, Vec<i64>, Vec<f32>),
    Frame(Box<Given>),
    There(usize, bool),
    After(i32, String, [String; 2], SyncSender<Option<String>>),
    /// All before it is worked off.
    Done(SyncSender<()>),
}

/// Dots of the cloud with their level, and how many times it changed.
type Dots = (u64, Vec<[f32; 4]>);

/// What the thread and its callers both see.
#[derive(Default)]
struct Shared {
    /// Each phone's last poses by the flash's number, and how far off each may be, mm.
    lately: Mutex<[BTreeMap<i64, (Pose, f64)>; 2]>,
    /// Its poses are not to be passed on: the other's were the right ones.
    wrong: [AtomicBool; 2],
    behind: AtomicUsize,
    dropped: AtomicUsize,
    status: Mutex<Value>,
    cloud: Mutex<Dots>,
    said: Mutex<Vec<String>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct Joint {
    rig: Rig,
    wait: bool,
    to: Mutex<Sender<Message>>,
    shared: Arc<Shared>,
    work: JoinHandle<Vec<String>>,
}

impl Joint {
    /// `dir`: where its files go (`<pair>/joint`). `engines`: the two engines' folders, with their calibrations. `configs`: what
    /// each was configured with.
    pub fn new(o: Options, dir: &Path, engines: [PathBuf; 2], configs: [&Value; 2]) -> Result<Joint, String> {
        let shared = Arc::new(Shared::default());
        let worker = Worker::new(&o, dir, engines, configs, shared.clone())?;
        *lock(&shared.status) = worker.status();
        let (to, from) = channel();
        let work = std::thread::Builder::new().name("joint".into()).spawn(move || worker.run(from)).map_err(|e| format!("joint: {e}"))?;
        Ok(Joint { rig: o.rig, wait: o.wait, to: Mutex::new(to), shared, work })
    }

    fn send(&self, m: Message) {
        // a thread that failed has said so
        let _ = lock(&self.to).send(m);
        if self.wait {
            let (done, back) = sync_channel(1);
            let _ = lock(&self.to).send(Message::Done(done));
            let _ = back.recv();
        }
    }

    /// The samples an engine was given.
    pub fn imu(&self, eye: usize, kind: i32, ts: &[i64], xyz: &[f32]) {
        self.send(Message::Imu(eye, kind, ts.to_vec(), xyz.to_vec()));
    }

    pub fn frame(&self, s: Seen) {
        if let (Some(n), Some(t)) = (s.n, Told::of(s.out)) {
            let mut lately = lock(&self.shared.lately);
            lately[s.eye].insert(n, (t.pose, t.off_mm()));
            while lately[s.eye].len() > LATELY {
                lately[s.eye].pop_first();
            }
        }
        let drowned = !self.wait && self.shared.behind.load(Ordering::Relaxed) > DROWNED;
        if drowned {
            self.shared.dropped.fetch_add(1, Ordering::Relaxed);
        }
        self.shared.behind.fetch_add(1, Ordering::Relaxed);
        let (out, planes) = if drowned { (Vec::new(), None) } else { (s.out.to_vec(), Some(Planes::of(s.frame))) };
        let g = Given { eye: s.eye, n: s.n, t_ns: s.t_ns, ts_ns: s.ts_ns, meta: s.meta, out, planes, parts: s.parts, doubt: s.doubt, shape: s.shape };
        self.send(Message::Frame(Box::new(g)));
    }

    /// The phone gives no frames any more: nothing waits for it.
    pub fn gone(&self, eye: usize) {
        self.send(Message::There(eye, false));
    }

    pub fn back(&self, eye: usize) {
        self.send(Message::There(eye, true));
    }

    /// A command both engines ran, and their answers; what there is to say of it here.
    pub fn after(&self, code: i32, arg: &str, answers: [&str; 2]) -> Option<String> {
        let (say, said) = sync_channel(1);
        let _ = lock(&self.to).send(Message::After(code, arg.into(), answers.map(String::from), say));
        said.recv().ok().flatten()
    }

    /// The other phone's pose of flash `n`, carried over to `eye`'s camera, and how far off it may be, mm: for a tracker that has
    /// lost its way. `None` where it has none.
    pub fn from_the_other(&self, eye: usize, n: i64) -> Option<(Pose, f64)> {
        let other = 1 - eye;
        if self.shared.wrong[other].load(Ordering::Relaxed) {
            return None;
        }
        let (pose, off) = *lock(&self.shared.lately)[other].get(&n)?;
        Some((self.rig.eye_of(eye, &self.rig.rig_of(other, &pose)), off.hypot(self.rig.off_mm(AHEAD_MM))))
    }

    /// The cloud so far, x, y, z (mm, the board's) and level of each dot, when it is another than number `have`.
    pub fn cloud(&self, have: u64) -> Option<(u64, Vec<[f32; 4]>)> {
        let c = lock(&self.shared.cloud);
        (c.0 != have).then(|| c.clone())
    }

    /// How it goes, for a program that watches. `watch`: what is wrong with the mount, in words, while something is; `mount`: the
    /// numbers behind that; `adjust`: the fit, as [`Refiner::status`] has it.
    pub fn status(&self) -> Value {
        lock(&self.shared.status).clone()
    }

    /// What there is to tell a person since the last time.
    pub fn said(&self) -> Vec<String> {
        std::mem::take(&mut *lock(&self.shared.said))
    }

    /// The end: what to say of it.
    pub fn close(self) -> Vec<String> {
        drop(self.to);
        let last = self.work.join().unwrap_or_default();
        let mut said = std::mem::take(&mut *lock(&self.shared.said));
        said.extend(last);
        said
    }
}

/// What a phone's frame says of a flash, worked out as far as one phone can.
struct Half {
    ts_ns: i64,
    /// The flash's moment on a's clock, or the frame's own.
    t_ns: i64,
    /// Its moment on the clock its gyroscope is asked by.
    t: i64,
    told: Option<Told>,
    /// The part of the way its pose is in, that pose and how far off it may be, where it is laid nowhere yet.
    part: Option<(usize, Pose, f64)>,
    /// Its corners and points; of a part, where these are in its camera.
    look: Option<(Shot, Option<Aside>)>,
    /// All of the laser's line, and the picture.
    line: Vec<[f32; 2]>,
    grey: Option<Grey>,
    size: (usize, usize),
    parts: Parts,
    doubt: Option<i64>,
    scanning: bool,
}

/// A moment that waits for the gyroscopes, or for its place.
struct Waiting {
    both: Both,
    /// Each phone's time of it, and of the moment before.
    t: [Option<i64>; 2],
    before: [Option<i64>; 2],
    /// Not laid on the board's map: by each phone, the part it is of, its camera's pose in that and how far off it may be.
    parts: [Option<(usize, Pose, f64)>; 2],
    /// … and where each point is in the camera that saw it.
    at: [Vec<V3>; 2],
}

impl Waiting {
    fn laid(&self) -> bool {
        self.parts.iter().all(Option::is_none)
    }
}

/// How the flashes went.
#[derive(Default)]
struct Counts {
    flashes: u64,
    /// Whose poses they had: both's, a's, b's, nobody's.
    by: [u64; 4],
    late: u64,
    points: [u64; 2],
    /// The same of the last ones, and how far the two were apart, mm and deg.
    recent: VecDeque<usize>,
    apart: VecDeque<(f64, f64)>,
}

struct Worker {
    rig: Rig,
    at: Arc<Pose>,
    dir: PathBuf,
    eyes: [Refiner; 2],
    scan: Scan<Both>,
    /// Each phone's lens as it was calibrated; and the two of them for pictures of the sizes that come.
    lens: [Intrinsics; 2],
    stereo: Option<Stereo>,
    sizes: [(usize, usize); 2],
    watch: Watch,
    way: Way,
    ground: Ground,
    pending: BTreeMap<i64, [Option<Half>; 2]>,
    /// The last flash each phone has shown, and whether it is there; the last one joined.
    last: [Option<i64>; 2],
    there: [bool; 2],
    joined: Option<i64>,
    /// How far each phone's clock is ahead of a's, once a frame told: b's frames before that have no moment.
    ahead: [Option<i64>; 2],
    /// What the other has seen of the board moved, this one has not yet: its map is of before.
    stale: [bool; 2],
    /// Where they last contradicted each other the other one was right. Alone it is not believed then, but for what the board says.
    wrong: [bool; 2],
    /// For how many flashes in a row the board has given its place; and who was alone at this one and not believed.
    by_board: [usize; 2],
    refused: Option<usize>,
    waiting: VecDeque<Waiting>,
    held: VecDeque<Waiting>,
    /// The last moment's times, and the parts it was of.
    before: ([Option<i64>; 2], [Option<usize>; 2]),
    counts: Counts,
    /// Flashes in a row that had no pose for the two contradict each other, and frames in a row of engines without a session.
    at_odds: usize,
    /// Why nothing is scanned, for as long as that is so.
    problem: Option<String>,
    over: [usize; 2],
    shown: u64,
    log: Option<BufWriter<File>>,
    shared: Arc<Shared>,
}

impl Worker {
    fn new(o: &Options, dir: &Path, engines: [PathBuf; 2], configs: [&Value; 2], shared: Arc<Shared>) -> Result<Worker, String> {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let pool = refine::pool()?;
        let [a, b] = [A, B].map(|i| Refiner::with(pool.clone(), When::End, &engines[i], configs[i]));
        let mut eyes = [a?, b?];
        let mut lens = Vec::new();
        for (i, e) in eyes.iter_mut().enumerate() {
            let (k, plane) = e.calibrated();
            let k = k.ok_or_else(|| format!("phone {}: no camera calibration in {}", EYES[i], engines[i].display()))?;
            if !o.rig.fits(i, &k) {
                return Err(format!("phone {}: its camera calibration is not the one the pair was calibrated with: calibrate the pair again", EYES[i]));
            }
            // one plane for both, to the last digit
            if let Some(p) = o.rig.plane_of(i) {
                // one plane is written with its normal to either side
                let far = |q: (V3, f64)| {
                    let (side, along) = (dot(q.0, p.0).signum(), dot(q.0, p.0).abs());
                    (along.min(1.0).acos().to_degrees(), (side * q.1 - p.1).abs())
                };
                if plane.map(far).is_some_and(|f| f.0 > 0.05 || f.1 > 0.2) {
                    e.notes.push("the laser plane in its folder is not the pair's: the pair's is used".into());
                }
                e.set_plane(p);
            } else if plane.is_none() {
                return Err(format!("phone {}: no laser plane, and none in the pair's calibration", EYES[i]));
            }
            lens.push(k);
        }
        let mut scan = Scan::new(pool, o.adjust);
        (scan.cfg, scan.own, scan.shown) = (eyes[A].cfg.clone(), true, true);
        let path = dir.join(JOINT_JSONL);
        let log = File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Worker {
            at: Arc::new(*o.rig.b_in_a()),
            stereo: Some(Stereo::new(&o.rig, [&lens[A], &lens[B]])?),
            sizes: [A, B].map(|i| (lens[i].width as usize, lens[i].height as usize)),
            lens: [lens[A], lens[B]],
            watch: Watch::new(&o.rig),
            rig: o.rig.clone(),
            dir: dir.to_path_buf(),
            eyes,
            scan,
            way: Way::default(),
            ground: Ground::default(),
            pending: BTreeMap::new(),
            last: [None; 2],
            there: [false; 2],
            joined: None,
            ahead: [Some(0), None],
            stale: [false; 2],
            wrong: [false; 2],
            by_board: [0; 2],
            refused: None,
            waiting: VecDeque::new(),
            held: VecDeque::new(),
            before: ([None; 2], [None; 2]),
            counts: Counts::default(),
            at_odds: 0,
            problem: None,
            over: [0; 2],
            shown: 0,
            log: Some(BufWriter::new(log)),
            shared,
        })
    }

    /// Works until nobody sends any more; the last words.
    fn run(mut self, from: Receiver<Message>) -> Vec<String> {
        let shared = self.shared.clone();
        let worked = panic::catch_unwind(AssertUnwindSafe(|| {
            while let Ok(m) = from.recv() {
                let news = !matches!(m, Message::Imu(..) | Message::Done(_));
                self.take(m);
                if news {
                    self.tell();
                }
            }
            self.close()
        }));
        worked.unwrap_or_else(|p| {
            let why = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(ToString::to_string)).unwrap_or_default();
            *lock(&shared.status) = json!({"failed": why});
            vec![format!("joint: failed, nothing is joined from here on; each phone's own capture goes on: {why}")]
        })
    }

    fn take(&mut self, m: Message) {
        match m {
            Message::Imu(eye, kind, ts, xyz) => self.eyes[eye].imu(kind, &ts, &xyz),
            Message::Frame(g) => {
                self.frame(*g);
                self.shared.behind.fetch_sub(1, Ordering::Relaxed);
            }
            Message::There(eye, it) => {
                self.there[eye] = it;
                self.join(false);
            }
            Message::After(code, arg, answers, say) => {
                self.join(true);
                let said = self.after(code, &arg, &answers);
                self.tell();
                let _ = say.send(said);
            }
            Message::Done(done) => drop(done.send(())),
        }
    }

    /// Brings what the callers see up to now.
    fn tell(&mut self) {
        let mut said: Vec<String> = self.watch.said();
        said.append(&mut self.scan.notes);
        for (e, name) in self.eyes.iter_mut().zip(EYES) {
            said.extend(e.notes.drain(..).map(|n| format!("phone {name}: {n}")));
        }
        if !said.is_empty() {
            lock(&self.shared.said).append(&mut said);
        }
        // a scan begun anew has no picture yet
        match self.scan.preview() {
            Some((n, levels)) if n != self.shown => {
                let dots = levels.iter().enumerate().take(LEVELS).flat_map(|(l, v)| v.iter().map(move |p| [p[0], p[1], p[2], l as f32])).collect();
                self.shown = n;
                let mut c = lock(&self.shared.cloud);
                *c = (c.0 + 1, dots);
            }
            None if self.shown != 0 => {
                self.shown = 0;
                let mut c = lock(&self.shared.cloud);
                *c = (c.0 + 1, Vec::new());
            }
            _ => {}
        }
        *lock(&self.shared.status) = self.status();
    }

    // ── the flashes ──────────────────────────────────────────────────────────

    /// A frame: alone it is worked out as far as it goes, and joined once the other's is there or will not be.
    fn frame(&mut self, g: Given) {
        let (eye, speaks) = (g.eye, g.speaks());
        self.there[eye] = true;
        if g.n.is_none() && speaks {
            // it has no place among the flashes that wait, and what it says is of them too
            self.join(true);
        }
        let e = &mut self.eyes[eye];
        e.print(g.shape.as_ref());
        let Some(planes) = g.planes else {
            if speaks {
                self.join(true);
            }
            self.heed(eye, &g.parts, g.doubt);
            // the other's frame of this flash does not wait for it
            self.last[eye] = self.last[eye].max(g.n);
            return self.join(false);
        };
        let f = planes.frame();
        let Some(over) = e.heard(&f, &g.meta, &g.out) else { return };
        if let Some(p) = self.rig.plane_of(eye) {
            e.set_plane(p);
        }
        self.over[eye] = if over { self.over[eye] + 1 } else { 0 };
        let part = g.parts.held.as_ref().map(|h| (h.part, h.pose, h.sigma_mm));
        let taken = e.read(&f, g.ts_ns, &g.out, g.parts.held.clone(), true);
        let row = |kind| layer_points(&g.out, kind);
        if let Some(t) = g.t_ns {
            self.ahead[eye] = Some(taken.t - t);
        }
        // both moments are the middle of the exposure
        let Some(t_ns) = g.t_ns.or(self.ahead[eye].map(|a| taken.t - a)) else {
            // before the clocks are known b's frame is of no moment on a's: by its own time the way would seem to have been far ahead,
            // or long ago, and nothing after it would follow
            return self.heed(eye, &g.parts, g.doubt);
        };
        let half = Half {
            ts_ns: g.ts_ns,
            t_ns,
            t: taken.t,
            told: Told::of(&g.out),
            part,
            look: taken.shot,
            line: [layer::LASER_RAW, layer::LASER_IN, layer::LASER_OUT, layer::LASER_FRAME_GATED, layer::LASER_POINT_GATED].into_iter().flat_map(row).collect(),
            size: (planes.w, planes.h),
            grey: Some(Grey { w: planes.w, h: planes.h, px: planes.y }),
            parts: g.parts,
            doubt: g.doubt,
            scanning: g.out[h::SCAN_ON] == 1.0,
        };
        let one = |half: Half| if eye == A { [Some(half), None] } else { [None, Some(half)] };
        match g.n {
            None => self.moment(None, one(half)),
            Some(n) if self.joined.is_some_and(|j| n <= j) => {
                self.counts.late += 1;
                self.moment(None, one(half));
            }
            Some(n) => {
                self.last[eye] = self.last[eye].max(Some(n));
                self.pending.entry(n).or_default()[eye] = Some(half);
                self.join(false);
            }
        }
        if self.over.iter().zip(self.there).all(|(o, there)| *o >= CLOSED || !there)
            && self.scan.session.is_some()
            && let Some(said) = self.end()
        {
            self.scan.notes.push(said);
        }
    }

    /// What a phone says of its parts and of the board, of a frame that itself is not taken.
    fn heed(&mut self, eye: usize, parts: &Parts, doubt: Option<i64>) {
        self.parts(eye, parts);
        if let Some(since) = doubt {
            self.doubt(eye, since);
        }
    }

    /// Joins the flashes nothing more is to come of, in their order; `all`: whatever is still to come.
    fn join(&mut self, all: bool) {
        let newest = self.last.iter().flatten().max().copied();
        while let Some((&n, halves)) = self.pending.first_key_value() {
            let waits = |i: usize| halves[i].is_none() && self.there[i] && self.last[i].is_none_or(|l| l < n);
            if !all && (waits(A) || waits(B)) && newest.is_some_and(|q| q < n + LATE) {
                return;
            }
            let halves = self.pending.pop_first().expect("just seen").1;
            self.joined = Some(n);
            self.moment(Some(n), halves);
        }
    }

    /// What was seen of one moment, by one phone or both.
    fn moment(&mut self, n: Option<i64>, mut halves: [Option<Half>; 2]) {
        for i in [A, B] {
            if let Some(p) = halves[i].as_mut().map(|h| std::mem::take(&mut h.parts)) {
                self.parts(i, &p);
            }
        }
        let Some(t_ns) = halves.iter().flatten().map(|h| h.t_ns).next() else { return };
        let times = [A, B].map(|i| halves[i].as_ref().map(|h| h.t));
        let fused = self.pose(t_ns, times, &halves);
        let one = fused.one;
        if self.way.since().is_some_and(|t| t - t_ns > CLOCK_NS) {
            self.way.clear();
        }
        if let Some(o) = one.filter(|_| self.way.since().is_none_or(|t| t < t_ns)) {
            self.way.push(t_ns, o.pose);
        }
        self.trusted();
        let scanning = halves.iter().flatten().any(|h| h.scanning);
        let (points, taken) = self.put(t_ns, times, &mut halves, one.as_ref());
        let line = self.line(t_ns, &halves);
        let depths = if n.is_some() { self.texture(t_ns, &mut halves, line.as_ref()) } else { None };
        self.watch.look(t_ns);
        self.settle(Some(t_ns));
        if n.is_some() {
            self.count(&fused, points);
            if scanning {
                self.say(n, t_ns, &halves, &fused, points, line.as_ref(), depths);
            }
        }
        // as a phone's own scan: after what was seen with it
        for i in [A, B] {
            if let Some(since) = halves[i].as_ref().and_then(|h| h.doubt) {
                self.doubt(i, since);
            }
        }
        if taken {
            self.scan.follow();
        }
    }

    /// Whose poses may be passed on to the other phone's tracker.
    fn trusted(&self) {
        for i in [A, B] {
            self.shared.wrong[i].store(self.wrong[i] || self.stale[i], Ordering::Relaxed);
        }
    }

    /// The rig's pose at a moment.
    fn pose(&mut self, t_ns: i64, times: [Option<i64>; 2], halves: &[Option<Half>; 2]) -> Fused {
        let mut told = [A, B].map(|i| halves[i].as_ref().and_then(|h| h.told));
        self.refused = None;
        for i in [A, B] {
            if halves[i].is_some() {
                self.by_board[i] = if told[i].is_some_and(|t| t.how == How::Board) { self.by_board[i] + 1 } else { 0 };
            }
            if self.by_board[i] >= BOARD_SAYS {
                (self.stale[i], self.wrong[i]) = (false, false);
            }
        }
        // where the laser is, else ahead
        let at = [A, B].into_iter().find_map(|i| {
            let (t, h) = (told[i]?, halves[i].as_ref()?);
            let p = h.look.as_ref().and_then(|l| l.0.points.get(l.0.points.len() / 2)).map_or([0.0, 0.0, AHEAD_MM], |p| p.x.map(f64::from));
            Some(t.pose.to_board(p))
        });
        let Some(at) = at else { return Fused::default() };
        for i in [A, B] {
            if told[i].is_none_or(|t| t.how != How::Map) {
                continue;
            }
            let alone = told[1 - i].is_none();
            // a map of before the board was moved: until it agrees with the one who saw that
            if self.stale[i] && !alone && self.rig.fuse(told, at, |_| None).one.is_some() {
                self.stale[i] = false;
            }
            if self.stale[i] || self.wrong[i] && alone {
                told[i] = None;
                self.refused = alone.then_some(i);
            }
        }
        // a flash or two may be missing since
        let turn = self.way.since().filter(|t0| (1..WAY_NS).contains(&(t_ns - t0))).and_then(|t0| self.turned(times, times.map(|t| t.map(|t| t - (t_ns - t0)))).1);
        if let [Some(t), None] | [None, Some(t)] = told {
            // nobody else says anything: what leaps from the way is not believed before the way is too old to say
            let p = self.rig.rig_of(usize::from(told[A].is_none()), &t.pose);
            if self.way.off(t_ns, turn.as_ref(), at, [&p, &p]).is_some_and(|o| o[A] > LEAPS) {
                return Fused::default();
            }
        }
        let fused = self.rig.fuse(told, at, |p| {
            let by_way = self.way.off(t_ns, turn.as_ref(), at, p).and_then(nearer);
            let mut lines: Vec<V3> = Vec::new();
            for i in [A, B] {
                let points = halves[i].iter().filter_map(|h| h.look.as_ref()).flat_map(|l| &l.0.points).map(|p| p.x.map(f64::from));
                lines.extend(points.map(|x| if i == A { x } else { self.at.to_cam(x) }));
            }
            match (by_way, self.ground.right(&lines, p)) {
                (Some(w), Some(g)) if w != g => None,
                (w, g) => w.or(g),
            }
        });
        match (fused.one.map(|o| o.by), fused.apart) {
            (Some(By::Both), _) => self.wrong = [false; 2],
            (Some(By::One(i)), Some(_)) => (self.wrong[i], self.wrong[1 - i]) = (false, true),
            _ => {}
        }
        fused
    }

    /// How the rig turned, a's axes, by both gyroscopes: how fast at a moment, and since the one before it.
    fn turned(&self, t: [Option<i64>; 2], before: [Option<i64>; 2]) -> (Option<V3>, Option<M3>) {
        let r = &self.at.r;
        let [a, b] = [A, B].map(|i| t[i].map_or((None, None), |t| self.eyes[i].turns(t, before[i])));
        let b = (b.0.map(|w| mat_vec(r, w)), b.1.map(|m| mat_mul(&mat_mul(r, &m), &transpose(r))));
        let mid = |a: V3, b: V3| scale(add(a, b), 0.5);
        let rate = match (a.0, b.0) {
            (Some(a), Some(b)) => Some(mid(a, b)),
            (a, b) => a.or(b),
        };
        let turn = match (a.1, b.1) {
            (Some(a), Some(b)) => Some(rodrigues(mid(log(&a), log(&b)))),
            (a, b) => a.or(b),
        };
        (rate, turn)
    }

    /// Puts what was seen into the scan, or aside; how many points of each, and whether there is a new moment.
    fn put(&mut self, t_ns: i64, times: [Option<i64>; 2], halves: &mut [Option<Half>; 2], one: Option<&One>) -> ([usize; 2], bool) {
        let parts = [A, B].map(|i| halves[i].as_ref().and_then(|h| h.part).filter(|_| one.is_none()));
        if one.is_none() && parts.iter().all(Option::is_none) {
            return ([0; 2], false);
        }
        let vol = volume(&self.scan.cfg);
        let ts = [A, B].map(|i| halves[i].as_ref().map(|h| h.ts_ns));
        // who told the pose, and by what
        let used = |i: usize, how: How| one.is_some_and(|o| o.by == By::Both || o.by == By::One(i)) && halves[i].as_ref().and_then(|h| h.told).is_some_and(|t| t.how == how);
        let (corners, by_map) = ([A, B].map(|i| used(i, How::Board)), used(A, How::Map) || used(B, How::Map));
        let mut at: [Vec<V3>; 2] = Default::default();
        let looks = [A, B].map(|i| {
            let (mut s, aside) = halves[i].as_mut()?.look.take()?;
            if !corners[i] {
                s.corners.clear();
            }
            match (one, aside) {
                (Some(o), Some(a)) => {
                    // the other phone tells where it is
                    let (p, mut x) = (self.rig.eye_of(i, &o.pose), a.at.into_iter());
                    s.points.retain(|_| x.next().is_some_and(|x| vol.contains(&p, p.to_board(x))));
                }
                (None, Some(a)) => at[i] = a.at,
                (None, None) => s.points.clear(),
                _ => {}
            }
            Some(Look { f: s.f, corners: s.corners, plane: s.plane, points: s.points })
        });
        let points = [A, B].map(|i| looks[i].as_ref().map_or(0, |l| l.points.len()));
        if points == [0; 2] {
            return (points, false);
        }
        let [a, b] = looks;
        let plane = a.as_ref().map(|l| l.plane).or(self.rig.plane_of(A)).or(self.eyes[A].calibrated().1).expect("asked for at the start");
        let a = a.unwrap_or(Look { f: 1.0, corners: Vec::new(), plane, points: Vec::new() });
        let (pose, off) = one.map_or((Pose { r: IDENTITY, t: [0.0; 3] }, LAID_MM), |o| (o.pose, o.off_mm));
        let shot = Shot { ts_ns: t_ns, t_ns, pose, f: a.f, corners: a.corners, sigma_mm: Some(off), omega: None, turn: None, plane: a.plane, points: a.points };
        let both = Both { shot: Arc::new(shot), second: b.map(Arc::new), at: self.at.clone(), ts, by_map };
        if one.is_some() {
            self.ground.add(&both);
        }
        // between two parts no turn is told: what is of the one may never be a neighbour of the other
        let of = parts.map(|p| p.map(|p| p.0));
        let (before, was) = std::mem::replace(&mut self.before, (times, of));
        let before = if was == of { before } else { [None; 2] };
        self.waiting.push_back(Waiting { both, t: times, before, parts, at });
        (if one.is_some() { points } else { [0; 2] }, true)
    }

    /// The moments whose turns the gyroscopes can tell by now go into the scan, or aside; without `now`, all do.
    fn settle(&mut self, now: Option<i64>) {
        while let Some(w) = self.waiting.front() {
            let before = [A, B].map(|i| w.before[i].filter(|b| w.t[i].is_some_and(|t| near_enough(t - b))));
            let known = [A, B].iter().all(|&i| {
                w.t[i].is_none_or(|t| {
                    let (rate, turn) = self.eyes[i].turns(t, before[i]);
                    rate.is_some() && (before[i].is_none() || turn.is_some())
                })
            });
            if !known && now.is_some_and(|n| waits(n - w.both.shot.t_ns)) {
                return;
            }
            let (omega, turn) = self.turned(w.t, before);
            let mut w = self.waiting.pop_front().expect("just seen");
            let shot = Arc::make_mut(&mut w.both.shot);
            (shot.omega, shot.turn) = (omega, turn);
            if w.laid() { self.scan.shots.push(w.both) } else { self.held.push_back(w) }
        }
        if self.held.len() > HELD_MOST {
            self.held.pop_front();
            self.scan.note("the way has gone on for minutes without a place on the board: the first frames of that are left out".into());
        }
    }

    // ── parts of the way, and the board moved ────────────────────────────────

    /// What a phone's tracker says of its parts.
    fn parts(&mut self, eye: usize, p: &Parts) {
        for j in &p.joined {
            let vol = volume(&self.scan.cfg);
            let (rig, at) = (&self.rig, &self.at);
            // where the moments of it are; one without points there is none
            let lay = |w: &mut Waiting| -> bool {
                let (_, pose, off) = w.parts[eye].expect("asked for");
                let pose = rig.rig_of(eye, &j.pose(&pose));
                let shot = Arc::make_mut(&mut w.both.shot);
                (shot.pose, shot.sigma_mm) = (pose, Some(off.hypot(LAID_MM)));
                let of_b = seen_from(at, &pose);
                let [a, b] = std::mem::take(&mut w.at);
                let keep = |p: &mut Vec<StripePoint>, x: Vec<V3>, pose: &Pose| {
                    let mut x = x.into_iter();
                    p.retain(|_| x.next().is_some_and(|x| vol.contains(pose, pose.to_board(x))));
                    !p.is_empty()
                };
                let some = keep(&mut shot.points, a, &pose);
                let some_b = w.both.second.as_mut().is_some_and(|l| keep(&mut Arc::make_mut(l).points, b, &of_b));
                (w.parts, w.both.by_map) = ([None; 2], true);
                some || some_b
            };
            let of = |w: &Waiting| w.parts[eye].is_some_and(|q| q.0 == j.part);
            let (mut laid, mut skipped) = (Vec::new(), false);
            for mut w in std::mem::take(&mut self.held) {
                if !of(&w) {
                    self.held.push_back(w);
                } else if lay(&mut w) {
                    if std::mem::take(&mut skipped) {
                        w.both.forget_turn();
                    }
                    laid.push(w.both);
                } else {
                    skipped = true;
                }
            }
            for mut w in std::mem::take(&mut self.waiting) {
                if of(&w) && !lay(&mut w) {
                    skipped = true;
                    continue;
                }
                if std::mem::take(&mut skipped) {
                    w.before = [None; 2];
                }
                self.waiting.push_back(w);
            }
            if self.before.1[eye] == Some(j.part) {
                // the next one is its neighbour, unless the last one is gone
                self.before = (if skipped { [None; 2] } else { self.before.0 }, [None; 2]);
            }
            laid.iter().for_each(|m| self.ground.add(m));
            self.scan.insert(laid);
        }
        if p.given_up {
            self.give_up(eye);
        }
    }

    /// The parts of a phone's way not laid never will be: what the other cannot lay either is gone.
    fn give_up(&mut self, eye: usize) {
        for v in [&mut self.held, &mut self.waiting] {
            v.retain_mut(|w| {
                let gone = w.parts[eye].take().is_some() && w.laid();
                !gone
            });
        }
        self.before.1[eye] = None;
    }

    /// The board was moved some time after a phone's frame at `since`: what was scanned after it is left out.
    fn doubt(&mut self, eye: usize, since: i64) {
        // the second to say it says it of the same move
        self.stale[1 - eye] = !std::mem::take(&mut self.stale[eye]);
        // what they contradicted each other by was the board
        self.wrong = [false; 2];
        self.trusted();
        self.way.clear();
        self.ground = Ground::default();
        self.held.clear();
        self.waiting.retain(Waiting::laid);
        let before = self.scan.shots.len() + self.waiting.len();
        // by their order: a camera's clock may have begun anew since the first of them
        let was = |m: &Both| m.ts[eye].is_some_and(|t| t <= since);
        if let Some(i) = self.waiting.iter().rposition(|w| was(&w.both)) {
            self.waiting.truncate(i + 1);
        } else {
            self.waiting.clear();
            let left = self.scan.shots.iter().rposition(was).map_or(0, |i| i + 1);
            self.scan.shots.truncate(left);
        }
        let left = self.scan.shots.len() + self.waiting.len();
        self.before = ([None; 2], [None; 2]);
        if left < before {
            let said = self.scan.doubted(before, left);
            self.scan.notes.push(said);
        }
        // the surface of what stays
        self.scan.shots.iter().for_each(|m| self.ground.add(m));
    }

    // ── what both pictures say ───────────────────────────────────────────────

    fn line(&mut self, t_ns: i64, halves: &[Option<Half>; 2]) -> Option<Line> {
        let [Some(a), Some(b)] = halves else { return None };
        if self.sizes != [a.size, b.size] {
            // the pictures come smaller than those the lenses were calibrated on
            self.sizes = [a.size, b.size];
            let k = [A, B].map(|i| (self.lens[i], self.sizes[i])).map(|(k, (w, h))| k.same_aspect(w as u32, h as u32).then(|| k.for_frame(w as u32, h as u32)));
            self.stereo = if let [Some(a), Some(b)] = &k { Stereo::new(&self.rig, [a, b]).map_err(|e| self.scan.notes.push(e)).ok() } else { None };
        }
        let (s, plane) = (self.stereo.as_ref()?, self.rig.plane_of(A)?);
        if a.line.is_empty() || b.line.is_empty() {
            return None;
        }
        let l = s.line(&a.line, &b.line, plane);
        self.watch.line(t_ns, &l);
        Some(l)
    }

    /// How many corners were found in both pictures, where they were looked for.
    fn texture(&mut self, t_ns: i64, halves: &mut [Option<Half>; 2], line: Option<&Line>) -> Option<usize> {
        let [Some(a), Some(b)] = halves else { return None };
        let s = self.stereo.as_ref()?;
        if !self.counts.flashes.is_multiple_of(TEXTURE_EVERY) || self.shared.behind.load(Ordering::Relaxed) > BEHIND {
            return None;
        }
        let (near, far) = line.and_then(|l| l.depths).map_or(ANYWHERE, |d| (DEPTHS.0 * d.0, DEPTHS.1 * d.1));
        let [a, b] = s.ready((a.grey.take()?, &a.line), (b.grey.take()?, &b.line));
        let d = s.depths(&a, &b, &Search { near, far, across_px: ACROSS_PX, most: CORNERS });
        self.watch.corners(t_ns, &d);
        Some(d.len())
    }

    // ── what is told of it ───────────────────────────────────────────────────

    fn count(&mut self, f: &Fused, points: [usize; 2]) {
        let c = &mut self.counts;
        let by = match f.one.map(|o| o.by) {
            Some(By::Both) => 0,
            Some(By::One(i)) => 1 + i,
            None => 3,
        };
        c.flashes += 1;
        c.by[by] += 1;
        c.points.iter_mut().zip(points).for_each(|(c, n)| *c += n as u64);
        c.recent.push_back(by);
        if let Some(a) = f.apart {
            c.apart.push_back((a.mm, a.deg));
        }
        if c.recent.len() > RECENT {
            c.recent.pop_front();
        }
        if c.apart.len() > RECENT {
            c.apart.pop_front();
        }
        let why = match (f.one, f.apart, self.refused) {
            (None, Some(a), _) => Some(format!("The two phones do not agree where they are, by {:.0} mm, and nothing tells who is right: nothing is scanned. Show both of them the board.", a.mm)),
            (None, None, Some(i)) => Some(format!("Phone {} was wrong about where it is, and phone {} does not know where it is itself: nothing is scanned. Show phone {0} the board.", EYES[i], EYES[1 - i])),
            _ => None,
        };
        self.at_odds = if why.is_some() { self.at_odds + 1 } else { 0 };
        if let Some(why) = why.filter(|_| self.at_odds == AT_ODDS) {
            lock(&self.shared.said).push(why.clone());
            self.problem = Some(why);
        } else if self.at_odds == 0 {
            self.problem = None;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn say(&mut self, n: Option<i64>, t_ns: i64, halves: &[Option<Half>; 2], f: &Fused, points: [usize; 2], line: Option<&Line>, depths: Option<usize>) {
        let round = |v: f64| (v * 1000.0).round() / 1000.0;
        let how = [A, B].map(|i| halves[i].as_ref().map(|h| h.told.map_or(if h.part.is_some() { How::Apart } else { How::Lost }, |t| t.how)));
        let line = line.map(|l| if l.points > 0 { json!({"points": l.points, "off_mm": round(l.off_mm)}) } else { json!({"points": 0, "off_mm": null}) });
        let l = json!({
            "n": n, "t_ns": t_ns, "by": f.one.map(|o| o.by.name()), "how": how, "r": f.one.map(|o| o.pose.r), "t": f.one.map(|o| o.pose.t),
            "apart_mm": f.apart.map(|a| round(a.mm)), "apart_deg": f.apart.map(|a| round(a.deg)), "points": points, "line": line, "depths": depths,
        });
        if self.log.as_mut().is_some_and(|f| writeln!(f, "{l}").is_err()) {
            self.log = None;
            self.scan.notes.push(format!("joint: {JOINT_JSONL} cannot be written"));
        }
    }

    fn status(&self) -> Value {
        let c = &self.counts;
        let by = |n: [u64; 4]| json!({"ab": n[0], "a": n[1], "b": n[2], "none": n[3]});
        let mut last = [0.0f64; 4];
        c.recent.iter().for_each(|i| last[*i] += 1.0 / c.recent.len() as f64);
        let last = last.map(|v| (v * 100.0).round() / 100.0);
        let mid = |f: &dyn Fn(&(f64, f64)) -> f64| (!c.apart.is_empty()).then(|| (median(&mut c.apart.iter().map(f).collect::<Vec<_>>()) * 1000.0).round() / 1000.0);
        let aside = self.waiting.iter().filter(|w| !w.laid()).count();
        json!({
            "flashes": c.flashes, "by": by(c.by), "last": {"flashes": c.recent.len(), "ab": last[0], "a": last[1], "b": last[2], "none": last[3]},
            "apart_mm": mid(&|a| a.0), "apart_deg": mid(&|a| a.1), "points": c.points, "late": c.late,
            "left_out": self.shared.dropped.load(Ordering::Relaxed),
            "problem": self.problem, "watch": self.watch.why(), "mount": self.watch.status(),
            "adjust": self.scan.status((self.scan.shots.len() + self.waiting.len() - aside, self.held.len() + aside)),
        })
    }

    // ── commands and files ───────────────────────────────────────────────────

    /// A command both engines ran. As [`Refiner::after`] does it for one phone.
    fn after(&mut self, code: i32, arg: &str, answers: &[String; 2]) -> Option<String> {
        let any = |s: &str| answers.iter().any(|a| a.starts_with(s));
        match code {
            cmd::PHOTOS_START if any("photos on") => {
                let said = self.end();
                let a = serde_json::from_str::<PhotosStartArg>(arg).ok();
                if self.scan.written() && a.as_ref().is_some_and(|a| a.fresh) {
                    self.clear();
                }
                self.over = [0; 2];
                self.scan.session = a.map(|a| {
                    let id = a.dir.file_name().map_or(a.session_id.clone(), |n| n.to_string_lossy().into_owned());
                    self.dir.join("sessions").join(id)
                });
                said
            }
            cmd::CLOUD_CLEAR => {
                self.clear();
                None
            }
            cmd::SCAN_STOP | cmd::CHECKPOINT => {
                self.scan.session.as_ref()?;
                self.settle(None);
                self.scan.pause()
            }
            cmd::PHOTOS_STOP => self.end(),
            cmd::EXPORT_PLY => {
                self.settle(None);
                self.scan.export(&self.dir.join("exports").join(Path::new(arg).file_name()?))
            }
            _ => None,
        }
    }

    fn clear(&mut self) {
        self.scan.clear();
        self.waiting.clear();
        self.held.clear();
        self.before = ([None; 2], [None; 2]);
        self.ground = Ground::default();
    }

    /// The open session is over: its files are written.
    fn end(&mut self) -> Option<String> {
        let dir = self.scan.session.take()?;
        self.settle(None);
        let held = self.held.len();
        self.held.clear();
        self.scan.close(dir, held)
    }

    fn close(mut self) -> Vec<String> {
        self.join(true);
        let said = self.end();
        self.tell();
        if self.log.take().is_some_and(|mut l| l.flush().is_err()) {
            self.scan.notes.push(format!("joint: {JOINT_JSONL} could not be finished"));
        }
        let c = &self.counts;
        let mut last = std::mem::take(&mut self.scan.notes);
        last.extend(said);
        if c.flashes > 0 {
            let [ab, a, b, none] = c.by;
            last.push(format!("joint: {} flashes: {ab} by both phones, {a} by a alone, {b} by b alone, {none} without a pose; {} points from a, {} from b", c.flashes, c.points[A], c.points[B]));
        }
        let left = self.shared.dropped.load(Ordering::Relaxed);
        if left > 0 {
            last.push(format!("joint: {left} frames were left out: it could not keep up"));
        }
        last
    }
}

// ── the surface so far ──────────────────────────────────────────────────────

/// What was scanned so far, in cells: enough to say which of two poses lays a line on it.
#[derive(Default)]
struct Ground {
    cells: HashMap<[i32; 3], Cell>,
}

/// How many points, their mean, and their products' sums about it (xx xy xz yy yz zz).
#[derive(Clone, Copy, Default)]
struct Cell {
    n: f64,
    mean: V3,
    sq: [f64; 6],
}

impl Ground {
    fn key(p: V3) -> [i32; 3] {
        p.map(|c| (c / CELL_MM).floor() as i32)
    }

    fn add(&mut self, m: &Both) {
        let s = m.shot();
        let b = m.second().into_iter().flat_map(|(l, at)| l.points.iter().map(|p| at.to_cam(p.x.map(f64::from))));
        for x in s.points.iter().map(|p| p.x.map(f64::from)).chain(b) {
            let p = s.pose.to_board(x);
            let c = self.cells.entry(Ground::key(p)).or_default();
            c.n += 1.0;
            let d = sub(p, c.mean);
            c.mean = add(c.mean, scale(d, 1.0 / c.n));
            let e = sub(p, c.mean);
            for (o, (i, k)) in c.sq.iter_mut().zip([(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]) {
                *o += d[i] * e[k];
            }
        }
    }

    /// How far a place is from the surface about it, mm.
    fn far(&self, p: V3) -> Option<f64> {
        let k = Ground::key(p);
        let near = (0..27).filter_map(|i| self.cells.get(&[k[0] + i % 3 - 1, k[1] + i / 3 % 3 - 1, k[2] + i / 9 - 1])).filter(|c| c.n >= CELL_POINTS);
        let c = near.min_by(|a, b| norm(sub(a.mean, p)).total_cmp(&norm(sub(b.mean, p))))?;
        let [xx, xy, xz, yy, yz, zz] = c.sq.map(|v| v / c.n);
        let (var, axes) = sym3_eigen(&[[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]);
        (var[2].max(0.0).sqrt() < CELL_FLAT_MM && var[1] > 4.0 * var[2]).then(|| dot(axes[2], sub(p, c.mean)).abs())
    }

    /// Which of two poses lays a line (a's camera frame) on it, where only one does.
    fn right(&self, line: &[V3], p: [&Pose; 2]) -> Option<usize> {
        let on = p.map(|p| line.iter().filter(|x| self.far(p.to_board(**x)).is_some_and(|d| d < LIES_MM)).count());
        let i = usize::from(on[B] > on[A]);
        (on[i] >= LIES && on[i] as f64 >= LIES_SHARE * line.len() as f64 && 2 * on[1 - i] < on[i]).then_some(i)
    }
}

#[cfg(test)]
#[path = "joint_tests.rs"]
mod tests;
