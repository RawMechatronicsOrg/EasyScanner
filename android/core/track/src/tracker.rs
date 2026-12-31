//! The map and the pose of each picture.
//!
//! While the board gives poses, pieces of the picture are followed and their
//! places in space found: a map in the board's frame, so its scale is the
//! board's. Without the board the next pose is expected from the gyroscope
//! (the turn) and the accelerometer (the shift), each mapped point is looked
//! for only where that puts it, and the pose is fitted to where they are
//! found, each through the row it was seen by. Where nothing sound is found,
//! a coarse search asks a few pieces which shift of the camera they agree on.
//! Whenever the camera has moved on a little the picture is kept, and the
//! last kept pictures and the points they saw are adjusted together. The
//! pictures the board gave the pose of do not move: they hold the map's place
//! and size, and coming back to what they saw takes off the drift.

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use scan_algo::geom::{IDENTITY, M3, Pose, V3, add, dot, mat_mul, mat_t_vec, mat_vec, norm, rodrigues, scale, sub, transpose};
use serde::{Deserialize, Serialize};

use crate::adjust::{self, Deep, Sighting, Turn};
use crate::board::HAND_MM_S;
use crate::geom::{Camera, M2, Motion, STILL, V2, distance, fused, log, ortho, project, skew, slopes, solve_pose, square};
use crate::gyro::Gyro;
use crate::image::{Crop, Grey, Mask, Pyramid, corners};
use crate::inertia::Inertia;
use crate::mat::{self, M, median, percentile};
use crate::meet::{self, Sketch, meet};
use crate::patches::{self, Piece, align, information, slide};
use crate::rng::Rng;
use crate::twin::{self, Twin};

/// Pixels about what must not be seen where no piece of picture is taken: a piece at the coarsest level reaches so far …
const RIM: usize = 26;
/// … and about the laser's stripe, which is thin: at the finest level.
const STRIPE_RIM: usize = 7;
/// How far from the place a coarse search gives the camera may be, mm.
const COARSE_MM: f64 = 30.0;
/// A pose so many sigmas from where the sensors put it is not the camera's: a picture shown twice, say. The true ones of
/// the strobed films are within 2.3 of them.
const ASTRAY: f64 = 4.0;
/// How far off the gyroscope's turn may be since the last pose, deg and deg a second, 1 sigma. On the films of 2026-12-27 it was,
/// over 3, 10 and 30 s, 0.1, 0.3 to 0.5 and 0.7 deg off at the median, and 0.9, 0.9 and 1.9 at most.
const STRAYS: (f64, f64) = (0.08, 0.03);
/// A pose found after a loss that is turned by more of these than the gyroscope says, or by more than so many deg, is not taken before
/// another was looked for: the one that more of the points agree with. On the films the wrong one had nine tenths of the right one's.
const TURNED: (f64, f64) = (2.0, 0.3);
/// How far off, deg, another camera's word on this one's turn may be, 1 sigma.
const GUESS_DEG: f64 = 0.2;
/// Looks a point keeps.
const REFS: usize = 6;
/// The coarse search's level of the pyramid, how many pieces it asks, and how far, in that level's pixels, for a frame's
/// surprise and at most.
const LEVEL: usize = 2;
const VOTES: usize = 80;
const REACH: usize = 10;
const REACH_MOST: usize = 48;
/// A part begun anew: the laser's line tells the depth of the points so near it, px, to this share of it; a known point whose
/// depth is another by more than `OTHER` is not what the laser lights.
const LINE_PX: f64 = 10.0;
const LINE_SHARE: f64 = 0.005;
const OTHER: f64 = 0.03;
/// It is grown, and tells poses, with so many points known and so many depths; not followed for so many frames before that it
/// is begun again.
const GROWN: usize = 80;
const DEPTHS: usize = 30;
const YOUNG_LOST: usize = 8;
/// With no board also not before the camera has gone some way aside: of one that only turned a map was once made 57 % too small, every known
/// point was believed, and none was. This share of how far off the scene is, is about what it takes; the map's size being told is what counts.
const ASIDE: f64 = 0.05;
/// How large a map with no board is, is told by the points that the laser lit: how deep they are by the camera's shift alone, where that is
/// known to this share with pixels as good as this, over how deep the line was there. By so many of them, whose quarters are no farther apart
/// than this: in a map that is right they are within 1.08, in one 45 % too large they were 1.4 apart, and that is no word at all.
const SHIFT_PX: f64 = 1.5;
const SHIFT_SURE: f64 = 0.04;
const SAYS: (usize, f64) = (20, 1.1);
/// A young map tells poses once its size was right to this share in so many kept pictures in a row; where it is off by more it is put right.
const RIGHT: f64 = 0.03;
const FITS: usize = 3;
/// Of a grown one the last so many kept pictures are asked. Said to be off by more than this in so many and never right between, it is in doubt
/// and tells no pose. If nothing says that it is right until all the pictures asked are others, the way goes on in a new part: the map is not as
/// large as what it shows, and grows on like that. By the edge of a shelf a map that is right was said to be 19 % off in 12 pictures in a
/// row, and 47 % in 13.
const ASKED: usize = 30;
const WRONG: f64 = 0.06;
const DOUBTED: usize = 15;
const DENIED: usize = 30;
/// With no board the laser's line is what is seen between these, mm, in pieces with no gap of so many px, and so many long.
const NEAREST_MM: f64 = 60.0;
const FARTHEST_MM: f64 = 1500.0;
const PIECE_PX: (f64, f64) = (14.0, 50.0);
/// With no board a pose that less than this share of the points looked for agree with, and those no better than to so many px, is not told:
/// at a blank wall the map falls apart by half a metre within seconds, and each picture agrees with it a little. After so many such pictures
/// more than good ones the way goes on in a new part. On the films the good poses have half of the points, to a pixel or two.
const POOR: (f64, f64) = (0.22, 3.0);
const POOR_LONG: usize = 30;
/// It is laid on another when two places found apart agree so well, mm and deg.
const AGREE_MM: f64 = 4.0;
const AGREE_DEG: f64 = 1.0;
/// … and were not found from one place, whose error they would share, mm and deg; by a pose that at least so many points agree with.
const ELSEWHERE: (f64, f64) = (6.0, 1.0);
const LAID_BY: usize = 40;
/// After so many more kept pictures all of it is adjusted to what it was laid on, at most so many pictures of it.
const SETTLED: usize = 12;
/// So many kept pictures of a part not laid yet move when it is adjusted: its size comes in slowly.
const LOOSE: usize = 40;
/// A place told by what the points look like is that good, deg and mm: from there the pieces are looked for in the picture. Where
/// that cannot be for so long, s, a second such place that agrees will do.
const HINT: (f64, f64) = (0.7, 4.0);
const HINT_S: f64 = 3.0;
/// The parts before are searched in each so many frames: while a new one grows, and after.
const ASK: [usize; 2] = [2, 6];
/// Without a pose for longer than this, s, and by the sensors farther than this from the last one, mm, the camera is nowhere: a new
/// part begins from about where the picture taken the most as this one was.
const NOWHERE: (f64, f64) = (1.0, 150.0);
/// Followed for so many frames by a pose that is not told a part is as good as lost: what is seen is not what it knows.
const MUTE: usize = 10;
/// Lost for so few frames the sensors tell where a part's camera is well enough to lay the part by it.
const FRESH: usize = 3;
/// … once the map it went on in has held for so many frames since.
const HELD: usize = 15;
/// Not grown with so many kept pictures it never will: no laser, or nothing but far things. It is begun again.
const YOUNG_KEPT: usize = 60;
/// Only the points the last so many kept pictures saw are compared with another part's: the rest was, when it was seen.
const RECENT: usize = 24;
const RELAID: usize = 80;
/// Its points are compared with another part's each so many kept pictures.
const COMPARED: usize = 6;
/// Parts set aside at most, beside the board's.
const PARTS: usize = 6;

/// A pose's covariance, as [`solve_pose`] counts it.
fn doubt(turn_deg: f64, shift_mm: f64) -> M<6, 6> {
    let (a, b) = (turn_deg.to_radians().powi(2), shift_mm * shift_mm);
    mat::diag([a, a, a, b, b, b])
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    /// So many points are followed in a picture.
    pub points: usize,
    /// At most so many known ones, spread over the picture, are looked for to fit the pose.
    pub most: usize,
    /// Only so many of the known points in the picture are looked for in it, those that tell the most of where they are; 0: all of them.
    /// In a picture that is kept as many of the others are looked for too, in turns, so that the map goes on learning of all of them; and where
    /// one should be that was not, but was found the last time, nothing is taken for new. In a room it ends the frames that take too long; at a
    /// table no time is short, and the map gets too thin for a quick turn.
    pub best: usize,
    /// Pieces less alike than this are not the point (occluded, blurred, glare).
    pub alike: f64,
    /// How far from the expected place a point may be found, px: three sigma of what is not known of it, between these.
    pub near_px: f64,
    pub search_px: f64,
    /// A point is used for poses once its place is known this well, mm: across an edge it lies on, and along it.
    pub known_mm: f64,
    pub along_mm: f64,
    pub min_points: usize,
    /// So many of the last kept pictures move when the map is adjusted; those before them stay …
    pub window: usize,
    /// … and so many sightings a point keeps from those that stay.
    pub sightings: usize,
    /// A pose that may be further off than this is no pose.
    pub lost_mm: f64,
    /// A pose is one only when so many points agree with it, this share of the pieces found and this share of all looked
    /// for. Near where it is expected a wrong pose has not half of that.
    pub least: usize,
    pub agree: f64,
    pub seen: f64,
    /// With fewer points than this, and less than this share of those looked for, a pose is followed but not told: half of
    /// those more than 5 mm off are such, and one in two hundred of the good ones.
    pub tell: usize,
    pub tell_seen: f64,
    /// And where it may be anywhere: two squares along a chequered print a fifth of the pieces agree as well.
    pub back_agree: f64,
    pub back_seen: f64,
    pub back_mm: f64,
    /// And no other place about it may have more than this of its share: a print's next square has two thirds.
    pub rival: f64,
    /// How far off the turn may be once the way was lost, deg.
    pub back_deg: f64,
    /// The map learns only from a pose that this share of the pieces found agree with.
    pub learn: f64,
    /// So many frames without a pose, and what the sensors tell of the place is no better than any guess.
    pub adrift: usize,
    /// Without an accelerometer: the error over a frame of the gyroscope's turn, and of the last speed's shift.
    pub turn_deg: f64,
    pub shift_mm: f64,
    /// A picture is kept once the camera has turned or moved so far from the last one.
    pub keep_deg: f64,
    pub keep_mm: f64,
    /// All lengths here and below are of a table a forearm away. A room is so many times further off, and they so many times as
    /// large; new points are then as deep as the known ones about, not on the board's face.
    pub far: f64,
    /// For so many frames without a pose the map is carried on by where the sensors put the camera: past a quick turn to a wall
    /// never seen there is nothing else to go by. The map is bent there by as much as they are wrong.
    pub bridge: usize,
    /// After so many frames without a pose a new part of the way is begun with a map of its own, its size by the laser, and laid on
    /// the map once both see the same; 0: never.
    pub anew: usize,
    /// Whether the picture is searched where the points are not found near where they should be. In a large map that takes ten times a frame's time: it is
    /// left out of a frame in which somebody else is about to say where the camera is.
    pub search: bool,
    /// There is no board: the first map is begun with the first picture that shows the laser's line. Its zero is where the camera is
    /// then, its z points down by gravity, and the laser holds the size of every map all along.
    pub alone: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            points: 350,
            most: 10_000,
            best: 0,
            alike: 0.75,
            near_px: 3.0,
            search_px: 14.0,
            known_mm: 1.0,
            along_mm: 10.0,
            min_points: 12,
            window: 12,
            sightings: 16,
            lost_mm: 2.0,
            least: 20,
            agree: 0.25,
            seen: 0.08,
            tell: 80,
            tell_seen: 0.35,
            back_agree: 0.4,
            back_seen: 0.3,
            back_mm: 1.5,
            rival: 0.85,
            back_deg: 1.5,
            learn: 0.4,
            adrift: 20,
            turn_deg: 0.05,
            shift_mm: 6.0,
            keep_deg: 2.0,
            keep_mm: 12.0,
            far: 1.0,
            bridge: 0,
            anew: 0,
            search: true,
            alone: false,
        }
    }
}

impl Options {
    /// For a walk through a room, from half a metre to three from its walls. New places come fast there: pictures are kept more
    /// often, a pose is told by fewer points, and the many the map has elsewhere and behind things count for little.
    pub fn room() -> Options {
        Options { far: 4.0, best: 250, bridge: 90, keep_deg: 1.0, keep_mm: 4.0, points: 500, tell: 30, tell_seen: 0.1, seen: 0.02, adrift: 90, ..Options::default() }
    }

    /// The same with no board anywhere. After a loss the way goes on at once in a new part: carried on by the sensors the map bends, and no
    /// board comes to put it right. How the parts lie to each other is not looked for here. A pose that the sensors contradict is taken before
    /// that: they are not always right, and what led them astray went on into the next part, up to thirty times in a row.
    pub fn alone() -> Options {
        Options { alone: true, bridge: 0, anew: 10, adrift: 5, ..Options::room() }
    }
}

/// Where a pose came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum How {
    Board,
    Map,
    /// By a map begun anew after a loss, not laid on the one before yet: the pose is in that part's own frame.
    Apart,
    #[default]
    Lost,
}

/// A part of the way laid on the map: `x_map = by.to_cam(x_part)`.
#[derive(Clone, Copy, Debug)]
pub struct Joined {
    pub part: usize,
    pub by: Pose,
}

impl Joined {
    /// A pose told in the part's own frame, in the map's.
    pub fn pose(&self, p: &Pose) -> Pose {
        let r = mat_mul(&p.r, &transpose(&self.by.r));
        Pose { r, t: sub(p.t, mat_vec(&r, self.by.t)) }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Out {
    /// `None` where none is told.
    pub pose: Option<Pose>,
    pub how: How,
    /// How many points agree with the pose, and how well, px.
    pub points: usize,
    pub rms: f64,
    pub ms: f64,
    /// How far off the pose may be by its own reckoning, mm; a lost frame's is why it is lost.
    pub sure_mm: f64,
    /// How far the expected pose put the points from where they were found, px (median).
    pub expected_px: f64,
    /// How far off the points found are, mm (median); 0 where too few are.
    pub far_mm: f64,
    /// How many known points were looked for and found alike, and how far a coarse search went, in its pixels.
    pub looked: usize,
    pub found: usize,
    pub wide: usize,
    /// How many more known points should be in the picture: `best` left them out.
    pub left: usize,
    /// The picture was kept.
    pub kept: bool,
    /// The share that agrees of those looked for, of the points of one part: of the best.
    pub share: f64,
    /// With no board, of a kept picture: how large the map is by the laser's word, 1 being right, where that is told.
    pub size: Option<f64>,
    /// The number of the part of the way the pose is in: a new one begins after a loss.
    pub part: usize,
    /// The parts laid on the board's map with this picture: what was told in them so far is to be moved by it. A part that
    /// joined another one not laid yet is told when both are.
    pub joined: Vec<Joined>,
    /// What the room's twin has to say to the points looked for, where there is one and the pose is by the map.
    pub twin: Option<twin::Points>,
}

/// A map that is too young to tell poses: its known points, its depths by the laser and how far the camera went, and what is needed of each; of
/// the way aside about what is needed, for with no board it is the size that must be known.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Growing {
    pub points: usize,
    pub points_needed: usize,
    pub depths: usize,
    pub depths_needed: usize,
    pub aside_mm: f64,
    pub aside_needed_mm: f64,
    /// In how many kept pictures in a row its size was right by the laser.
    pub fits: usize,
    pub fits_needed: usize,
}

/// A picture to find the pose of.
pub struct Frame {
    /// The middle of the exposure of its middle row, s of the camera's clock.
    pub t: f64,
    /// From its first row to its last, s; 0 where a flash lit all of it at once.
    pub readout: f64,
    pub grey: Grey,
    /// Where the laser's stripe is: it moves with the camera, not with the scene.
    pub stripe: Option<Mask>,
    /// The points of its line; none where it is not lit or was not looked for.
    pub laser: Vec<Lit>,
}

/// A point of the laser's line: where it is seen, and where it is in the camera's frame, mm, as its row saw it.
#[derive(Clone, Copy, Debug)]
pub struct Lit {
    pub px: V2,
    pub x: V3,
}

/// A look of a point: in which kept picture and what of it, where, from which side and how far.
#[derive(Clone)]
struct Look {
    kf: usize,
    of: Arc<Crop>,
    uv: V2,
    dir: V3,
    far: f64,
}

/// A point in the board's frame, with the information its sightings gave (1/mm2) and the pictures it is found by.
struct Point {
    /// Its own number, for good, and that of the part it was first seen in.
    id: usize,
    part: usize,
    x: V3,
    h: M3,
    b: V3,
    /// From how many sides it was seen between two adjustments, and how many kept pictures saw it.
    seen: usize,
    pics: usize,
    missed: usize,
    /// By how much its information is cut, for it is found worse than its piece promises: a shadow's edge or a round thing's
    /// outline moves as the camera does.
    rough: f64,
    /// What its piece told of its place when it was last found, 1/px2, and in what share of the pictures of late it was found where looked for.
    told: M2,
    hit: f64,
    /// How many pictures were kept when it was last looked for.
    asked: usize,
    last_view: V3,
    looks: Vec<Look>,
}

impl Point {
    fn views(&self) -> usize {
        self.seen.max(self.pics)
    }

    fn sigma(&self) -> f64 {
        (1.0 / mat::eigen3(&self.h)[0].max(1e-12)).sqrt()
    }

    /// A point on an edge is well known across it, and serves by that.
    fn known(&self, o: &Options) -> bool {
        if self.views() < 5 {
            return false;
        }
        let w = mat::eigen3(&self.h);
        w[1] > 1.0 / (o.known_mm * o.known_mm) && w[0] > 1.0 / (o.along_mm * o.along_mm)
    }
}

/// How unlike the view along `view`, `far` off, is to a look: 1 at 28 degrees aside or 1.6 times as near.
fn unlike(l: &Look, view: V3, far: f64) -> f64 {
    (1.0 - dot(l.dir, view)) / 0.117 + ((far / l.far).ln() / 0.45).powi(2)
}

/// Faster than a hand is no speed of the phone, but an error of the accelerometer: of a long loss, or a knock.
fn hands(v: V3) -> V3 {
    if norm(v) < HAND_MM_S { v } else { [0.0; 3] }
}

struct Keyframe {
    pose: Pose,
    t: f64,
    board: bool,
    /// What it saw: the points' numbers, along which rays, and how well each is known.
    saw: Vec<(usize, V2, M2)>,
    /// How deep the laser showed some of its points, mm, and how well that is known.
    deep: Vec<(usize, f64, f64)>,
    /// With no board: how deep the line was at each of its points that it passed, mm, also where the map has the point elsewhere.
    lit: Vec<(usize, f64)>,
    /// The middle of the known points it saw.
    middle: Option<V3>,
}

/// A map with the pictures it was made by. Its frame is the board's when `laid`, else its own, by the sensors near the board's.
#[derive(Default)]
struct Part {
    number: usize,
    laid: bool,
    points: Vec<Point>,
    keyframes: Vec<Keyframe>,
    /// How many places a long search in it has been to, and how often it was searched while the way went on in another.
    asked: usize,
    recalls: usize,
    /// The parts that joined it before it was laid itself.
    under: Vec<Joined>,
    /// What its points look like, once asked for.
    looks: Option<Sketch>,
}

/// Where a part was found to lie in another: about what place of it, and from where that was seen.
struct Meeting {
    of: usize,
    by: Pose,
    at: V3,
    from: Pose,
}

/// A point looked for in a picture.
#[derive(Clone, Copy, Debug)]
struct Found {
    i: usize,
    px: V2,
    /// Where it was expected.
    at: V2,
    w: M2,
    ok: bool,
}

/// A pose, with the motion it was found by, its covariance by the picture alone and what was looked for.
#[derive(Clone)]
struct Settled {
    pose: Pose,
    motion: Motion,
    cov: M<6, 6>,
    found: Vec<Found>,
    /// The known points that should be in the picture too and were not looked for, and where.
    left: Vec<(usize, V2)>,
}

/// What is searched: the picture and where of it pieces may be taken and looked for.
struct Scene<'a> {
    pyr: &'a Pyramid,
    clear: &'a Mask,
    readout: f64,
    t: f64,
}

pub struct Tracker {
    cam: Camera,
    pub opt: Options,
    pub gyro: Option<Gyro>,
    pub inertia: Option<Inertia>,
    /// Whether the sensors brought it from the last picture to this one, both of them and all the way.
    carried: bool,
    /// Frames since the last pose, a doubtful one too.
    lost: usize,
    points: Vec<Point>,
    born: usize,
    keyframes: Vec<Keyframe>,
    pose: Option<Pose>,
    t: f64,
    /// The lens's, mm/s in the board's frame.
    speed: V3,
    /// How the camera last turned, a rotation vector a second.
    last_turn: Option<V3>,
    /// Where the lens's model holds and a piece has its margin.
    valid: Mask,
    /// The part the map above is, but for its points and pictures; those before it; how many were begun.
    now: Part,
    aside: Vec<Part>,
    begun: usize,
    /// Begun anew and not grown yet: all its points serve, each as well as it is known, and no pose is told.
    young: bool,
    /// Kept pictures of the last part laid that are to be adjusted to what it was laid on: the first of them. None where the board or
    /// the sensors laid it: nothing saw both yet, and there is nothing to adjust by.
    relay: Option<usize>,
    met: Vec<Meeting>,
    /// The part this one seems to lie in, where, and since when.
    hint: Option<(usize, Pose, f64)>,
    /// The part the way has just left for the map in hand, where the sensors say it lies, and for how many frames that map has held.
    left: Option<(usize, Pose, usize)>,
    tries: usize,
    /// How often the parts before were searched.
    asked: usize,
    /// For how many frames the way was followed and not told.
    mute: usize,
    /// In how many kept pictures the laser said that the map in hand is not as large as it should be.
    denied: usize,
    /// How many more poor poses there were of late than good ones.
    worn: usize,
    /// In how many kept pictures in a row a young map was as large as the laser says; `None` until the camera's shift has told its size once.
    fits: Option<usize>,
    /// Kept pictures it had when its points were last compared with those of another part.
    compared: usize,
    /// How much deeper the laser shows known points of the board's map, shares; and the scene than the board's face, about.
    deeper: std::collections::VecDeque<f64>,
    scene: f64,
    /// How far off what the laser lights is, mm, and was at most since the map began: new points of a map with no board are as deep as the
    /// one, and by the other it is told how far aside is far enough.
    before: Option<f64>,
    farthest: f64,
    /// Where known points should be that were not looked for in this picture, which is kept.
    passed: Vec<V2>,
    /// What the laser lights in this picture: where, and how deep, mm; every fourth of `line` points.
    shown: Vec<(V2, f64)>,
    line: usize,
    /// When the laser's line was last told.
    lit: f64,
    /// When a pose was last found on a grown map, and where.
    sighted: Option<(f64, V3)>,
    /// The part that was left for the one in hand by a loss.
    from: usize,
    /// What knows the surfaces in the first map's frame, where there is something that does.
    pub twin: Option<Twin>,
}

impl Tracker {
    /// `inertia` needs a gyroscope.
    pub fn new(cam: Camera, gyro: Option<Gyro>, inertia: Option<Inertia>, mut opt: Options) -> Tracker {
        for mm in [&mut opt.known_mm, &mut opt.along_mm, &mut opt.lost_mm, &mut opt.back_mm, &mut opt.shift_mm, &mut opt.keep_mm] {
            *mm *= opt.far;
        }
        // the lens's model may turn back before the corners
        let mut bad = Mask::new(cam.w, cam.h, false);
        let w = bad.w;
        bad.on.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
            for (i, b) in row.iter_mut().enumerate() {
                let px = [2.0 * i as f64 + 0.5, 2.0 * j as f64 + 0.5];
                let z = cam.ray(px);
                *b = distance(cam.pixel([300.0 * z[0], 300.0 * z[1], 300.0]), px) >= 0.05;
            }
        });
        let mut valid = Mask::new(cam.w, cam.h, true);
        valid.clear(&bad, 10);
        let (vw, vh) = (valid.w, valid.h);
        for (k, v) in valid.on.iter_mut().enumerate() {
            let (x, y) = (k % vw, k / vw);
            *v &= x >= 5 && y >= 5 && x + 5 < vw && y + 5 < vh;
        }
        Tracker {
            cam,
            opt,
            inertia: inertia.filter(|_| gyro.is_some()),
            gyro,
            carried: false,
            lost: 0,
            points: Vec::new(),
            born: 0,
            keyframes: Vec::new(),
            pose: None,
            t: 0.0,
            speed: [0.0; 3],
            last_turn: None,
            valid,
            now: Part { laid: true, ..Part::default() },
            aside: Vec::new(),
            begun: 0,
            young: false,
            relay: None,
            met: Vec::new(),
            hint: None,
            left: None,
            tries: 0,
            asked: 0,
            mute: 0,
            denied: 0,
            worn: 0,
            fits: None,
            compared: 0,
            deeper: Default::default(),
            scene: 1.0,
            before: None,
            farthest: 0.0,
            passed: Vec::new(),
            shown: Vec::new(),
            line: 0,
            lit: f64::NEG_INFINITY,
            sighted: None,
            from: usize::MAX,
            twin: None,
        }
    }

    pub fn camera(&self) -> &Camera {
        &self.cam
    }

    /// Where it believes the camera to be, told or not.
    pub fn believed(&self) -> Option<Pose> {
        self.pose
    }

    /// The room's twin, while the map in hand is in its frame.
    fn twin(&self) -> Option<&Twin> {
        self.twin.as_ref().filter(|_| self.now.laid)
    }

    /// What the laser's line of the last picture says to the room's twin, seen from where the camera is believed to be, told or not.
    pub fn line_against_twin(&self, laser: &[Lit], readout: f64) -> Option<twin::Line> {
        let (twin, pose) = (self.twin()?, self.pose.as_ref()?);
        let motion = if readout == 0.0 { STILL } else { self.moving(pose, self.t, readout) };
        Some(twin.line(laser, pose, &motion, &self.cam))
    }

    /// Which way things fall, in the frame of the map in hand, as the sensors have it by now: a unit vector.
    pub fn down(&self) -> Option<V3> {
        self.inertia.as_ref()?.down()
    }

    /// With no board: how many points of the laser's line it found in the last picture, once what is none of it is left out.
    pub fn line(&self) -> usize {
        self.line
    }

    /// Whether the way goes on in a part that is not laid on the board's map: the board's pose, where it is seen, would lay it.
    pub fn apart(&self) -> bool {
        !self.now.laid
    }

    /// How many points it has, those known well enough for a pose, and how many pictures it keeps.
    pub fn size(&self) -> (usize, usize, usize) {
        (self.points.len(), self.points.iter().filter(|p| p.known(&self.opt)).count(), self.keyframes.len())
    }

    /// Forgets the map and the way, not the sensors: to begin anew from the board's next pose.
    pub fn forget(&mut self) {
        (self.points, self.keyframes) = (Vec::new(), Vec::new());
        (self.pose, self.last_turn, self.speed) = (None, None, [0.0; 3]);
        (self.lost, self.now.asked, self.carried) = (0, 0, false);
        self.begun += 1;
        self.now = Part { number: self.begun, laid: true, ..Part::default() };
        (self.aside, self.met, self.relay, self.hint, self.left, self.young) = (Vec::new(), Vec::new(), None, None, None, false);
        (self.compared, self.scene, self.mute, self.denied, self.worn) = (0, 1.0, 0, 0, 0);
        if let Some(i) = &mut self.inertia {
            i.forget();
        }
    }

    /// Where the camera was at the last picture by somebody who still knows, good to `mm`: another camera on the same mount. It is for a
    /// way that is lost, and no pose of this map: the next picture is looked at from there, and only what is found in it counts.
    pub fn guess(&mut self, pose: &Pose, mm: f64) {
        let Some(here) = self.pose.filter(|_| self.lost > 0) else { return };
        if !self.now.laid {
            // a part begun since has no place on the board's map yet: that one goes on, with this place in it
            let Some(i) = self.aside.iter().position(|p| p.laid) else { return };
            self.back(i, &within(&here, pose));
        }
        let rate = self.rate(self.t);
        if let Some(i) = &mut self.inertia {
            i.again(pose, self.t, &doubt(GUESS_DEG, mm.max(1.0)), Some((hands(self.speed), rate)));
        }
        // as after the first picture without a pose: what the sensors say from here is worth something again
        (self.pose, self.lost) = (Some(*pose), 1);
    }

    // ── motion ──

    /// The camera's motion at `t`, while it is at `pose`, as far as it is known.
    pub fn moving(&self, pose: &Pose, t: f64, readout: f64) -> Motion {
        Motion { w: self.rate(t), v: mat_vec(&pose.r, self.speed), readout }
    }

    /// How fast the camera turns, rad/s about its axes: by the gyroscope, or as it last did.
    fn rate(&self, t: f64) -> V3 {
        self.gyro.as_ref().and_then(|g| g.rate(t)).unwrap_or_else(|| self.last_turn.map_or([0.0; 3], |w| scale(w, -1.0)))
    }

    fn motion(&self, pose: &Pose, s: &Scene) -> Motion {
        if s.readout == 0.0 { STILL } else { self.moving(pose, s.t, s.readout) }
    }

    /// The pose at `t` before its picture is looked at, and its covariance. There is a pose to go on from.
    fn expect(&mut self, t: f64) -> (Pose, M<6, 6>) {
        let here = self.pose.expect("a pose to go on from");
        let rate = self.rate(t);
        self.carried = false;
        if let (Some(g), Some(i)) = (&self.gyro, &mut self.inertia)
            && i.tells(g, t)
        {
            i.advance(g, t);
            self.carried = true;
            self.speed = i.speed(rate);
            if self.lost > self.opt.adrift {
                // summed up over so long it may be metres a second, and bends every picture read row after row
                self.speed = hands(self.speed);
            }
            return (i.pose().expect("it tells"), i.doubt());
        }
        let dt = t - self.t;
        let (mut r, mut turn) = (here.r, self.opt.turn_deg);
        if let Some(g) = self.gyro.as_ref().filter(|g| g.covers(self.t, t)) {
            r = ortho(&mat_mul(&g.turn(self.t, t), &r));
        } else if let Some(w) = self.last_turn {
            (r, turn) = (ortho(&mat_mul(&rodrigues(scale(w, dt)), &r)), 0.5);
        }
        let c = add(here.camera_position(), scale(self.speed, dt));
        let pose = Pose { r, t: scale(mat_vec(&r, c), -1.0) };
        (pose, mat::scaled(&doubt(turn, self.opt.shift_mm), 1.0 + self.lost as f64))
    }

    /// The pose found at `t`, known by its picture to `cov`.
    fn moved(&mut self, pose: &Pose, t: f64, cov: &M<6, 6>) {
        let here = self.pose.expect("a pose to go on from");
        let dt = t - self.t;
        if dt > 0.0 && self.lost == 0 {
            // half of the old: a pose's error turns the next one the other way through the shutter, and would grow from frame to frame
            let new = scale(log(&mat_mul(&pose.r, &transpose(&here.r))), 1.0 / dt);
            self.last_turn = Some(self.last_turn.map_or(new, |w| add(scale(w, 0.5), scale(new, 0.5))));
        }
        let rate = self.rate(t);
        if self.carried {
            if let Some(i) = &mut self.inertia {
                if self.lost > self.opt.adrift {
                    i.again(pose, t, cov, Some((self.speed, rate)));
                } else if i.surprise(pose, cov) > ASTRAY {
                    // the board's pose, for one by the map is not taken then: the phone was knocked, or the board. Corrected by it
                    // the filter would believe in another gravity, and refuse every true pose once the board is gone
                    i.again(pose, t, cov, Some((hands(self.speed), rate)));
                } else {
                    let both = fused(&i.doubt(), cov);
                    i.correct(pose, &both);
                }
                self.speed = i.speed(rate);
            }
        } else {
            if self.lost > 0 {
                // how it moved meanwhile is not known
                self.speed = [0.0; 3];
            } else if dt > 0.0 {
                let v = scale(sub(pose.camera_position(), here.camera_position()), 1.0 / dt);
                // a hand's speed changes little in a frame; the pose's own noise over one frame is as large
                self.speed = add(scale(self.speed, 0.5), scale(v, 0.5));
            }
            if let Some(i) = &mut self.inertia {
                i.again(pose, t, cov, Some((self.speed, rate)));
            }
        }
        (self.pose, self.t, self.lost) = (Some(*pose), t, 0);
        if !self.young {
            self.sighted = Some((t, pose.camera_position()));
        }
    }

    // ── finding the map's points in a picture ──

    /// What a pose's doubt `cov` and the point's own place leave open of where it is seen, px2.
    fn unsure(&self, pose: &Pose, cov: Option<&M<6, 6>>, p: &Point) -> M2 {
        let (jc, j) = slopes(self.cam.f(), pose.to_cam(p.x));
        let own = mat::around(&mat::mul(&j, &pose.r), &mat::inv(&p.h));
        cov.map_or(own, |c| mat::add(&own, &mat::around(&jc, c)))
    }

    /// Of the points `idx` those that should be seen from `pose`, `most` of them, each with its place and its piece. The pose
    /// may be `off` pixels off: a point it puts outside, or where nothing may be seen, is then as good as any.
    fn pieces(&self, s: &Scene, pose: &Pose, motion: &Motion, idx: &[usize], off: f64, most: usize) -> Vec<(usize, V2, Piece)> {
        let rim = 8.0 - off;
        let (w, h) = (self.cam.w as f64 - 1.0 - rim, self.cam.h as f64 - 1.0 - rim);
        let mut seen: Vec<(usize, V2)> = idx
            .iter()
            .filter_map(|&i| {
                let x = self.points[i].x;
                (pose.to_cam(x)[2] > 30.0).then_some(())?;
                let px = project(&self.cam, pose, x, motion);
                let inside = px[0] > rim && px[1] > rim && px[0] < w && px[1] < h && (off > 0.0 || s.clear.near(px));
                inside.then_some((i, px))
            })
            .collect();
        if seen.len() > most {
            let n = seen.len() - 1;
            seen = (0..most).map(|k| seen[k * n / (most - 1).max(1)]).collect();
        }
        let c = pose.camera_position();
        let least = 28f64.to_radians().cos();
        seen.into_iter()
            .filter_map(|(i, px)| {
                // the kept picture seen from nearest to this side
                let p = &self.points[i];
                let view = sub(p.x, c);
                let far = norm(view);
                let view = scale(view, 1.0 / far);
                let l = p.looks.iter().min_by(|a, b| unlike(a, view, far).total_cmp(&unlike(b, view, far)))?;
                (dot(l.dir, view) > least).then_some(())?;
                Some((i, px, Piece { of: l.of.clone(), uv: l.uv, warp: self.warp(&self.keyframes[l.kf].pose, pose, p.x, l.uv) }))
            })
            .collect()
    }

    /// How the surface about `x`, taken to face the camera of its kept picture, moves a pixel of that at `uv`.
    fn warp(&self, kept: &Pose, pose: &Pose, x: V3, uv: V2) -> M2 {
        let r = mat_mul(&pose.r, &transpose(&kept.r));
        let t = sub(pose.t, mat_vec(&r, kept.t));
        let z = kept.to_cam(x)[2];
        let at = |d: V2| {
            let q = self.cam.ray([uv[0] + d[0], uv[1] + d[1]]);
            self.cam.pixel(add(mat_vec(&r, [q[0] * z, q[1] * z, z]), t))
        };
        let (o, a, b) = (at([0.0, 0.0]), at([4.0, 0.0]), at([0.0, 4.0]));
        let m = [[(a[0] - o[0]) / 4.0, (b[0] - o[0]) / 4.0], [(a[1] - o[1]) / 4.0, (b[1] - o[1]) / 4.0]];
        let size = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        if size > 0.3 && size < 3.3 { m } else { mat::eye() }
    }

    /// The points `idx` that should be seen from `pose`, known to `cov`, looked for near where it puts them.
    fn find(&self, s: &Scene, pose: &Pose, motion: &Motion, idx: &[usize], cov: &M<6, 6>, most: usize) -> Vec<Found> {
        let o = &self.opt;
        let pieces = self.pieces(s, pose, motion, idx, 0.0, most);
        patches::each(&pieces, |(i, px, piece)| {
            let got = align(piece, s.pyr, *px);
            let open = mat::eigen2(&self.unsure(pose, Some(cov), &self.points[*i])).0[1];
            let reach = (3.0 * open.sqrt()).clamp(o.near_px, o.search_px);
            let ok = got.alike > o.alike && distance(got.uv, *px) < reach;
            s.clear.near(clamped(got.uv, &self.cam)).then(|| Found { i: *i, px: got.uv, at: *px, w: information(&got.steep), ok })
        })
        .into_iter()
        .flatten()
        .collect()
    }

    /// The poses about `start` that the most pieces agree on, coarsely: the turn is the gyroscope's, which is good to a
    /// fraction of a degree, so only the camera's shift is asked for. Each piece says how alike it is at every place within
    /// `reach`; a shift of the camera picks one place of each piece, and the sum decides. An edge that looks the same all along
    /// it, or a zip's teeth, are no trouble: they agree with many shifts, and all together with one.
    fn shifts(&self, s: &Scene, start: &Pose, motion: &Motion, reach: usize, known: &[usize], best: usize) -> Vec<Pose> {
        let one = (1usize << LEVEL) as f64;
        let pieces = self.pieces(s, start, motion, known, (reach - 1) as f64 * one, VOTES);
        if pieces.len() < self.opt.min_points {
            return Vec::new();
        }
        let side = 2 * reach + 1;
        struct Voter {
            map: Vec<f32>,
            wide: Vec<f32>,
            j: M<2, 3>,
            z: f64,
            off: V2,
        }
        // far: every third pixel first, each map's best of three by three
        let k = if reach > 12 { 3 } else { 1 };
        let voters: Vec<Voter> = pieces
            .par_iter()
            .map(|(i, px, piece)| {
                let m = slide(piece, s.pyr, *px, LEVEL, reach, s.clear);
                let map: Vec<f32> = m.alike.iter().map(|v| (v - 0.5).max(0.0)).collect();
                let x = start.to_cam(self.points[*i].x);
                let wide = if k > 1 { widest(&map, side) } else { Vec::new() };
                Voter { map, wide, j: mat::scaled(&slopes(self.cam.f(), x).1, 1.0 / one), z: x[2], off: m.off }
            })
            .collect();
        let mut deep: Vec<f64> = voters.iter().map(|v| v.z).collect();
        let nearest = deep.iter().copied().fold(f64::INFINITY, f64::min);
        let mm = median(&mut deep) * one / self.cam.f();
        // the sum over the pieces for the camera's shift `d`, mm, in its own frame
        let vote = |d: V3, wide: bool| -> f32 {
            let mut got = 0.0;
            for v in &voters {
                let k = v.z / (v.z - d[2]);
                let at = |r: usize| (v.off[r] - k * dot(v.j[r], d)).round() + reach as f64;
                let (x, y) = (at(0), at(1));
                if x >= 0.0 && y >= 0.0 && x < side as f64 && y < side as f64 {
                    got += if wide { &v.wide } else { &v.map }[y as usize * side + x as usize];
                }
            }
            got
        };
        let grid = |n: isize, step: f64, deep: f64| {
            let line = move |n: isize| -n..=n;
            line(n).flat_map(move |x| line(n).flat_map(move |y| line(n / 3).map(move |z| [x as f64 * step * mm, y as f64 * step * mm, z as f64 * deep * step * mm])))
        };
        let far: Vec<V3> = grid((reach / k) as isize, k as f64, 3.0).filter(|d| d[2] < 0.5 * nearest).collect();
        let mut got: Vec<f32> = far.par_iter().with_min_len(256).map(|d| vote(*d, k > 1)).collect();
        let mut peaks: Vec<(f32, V3)> = Vec::new();
        for _ in 0..if k == 1 { best } else { 4 * best } {
            let Some(i) = (0..got.len()).max_by(|&a, &b| got[a].total_cmp(&got[b])).filter(|&i| got[i] > 0.0) else { break };
            let (mut v, mut d) = (got[i], far[i]);
            if k > 1 {
                v = 0.0;
                for q in grid(3, 1.0, 1.0) {
                    let q = add(far[i], q);
                    let a = if q[2] < 0.5 * nearest { vote(q, false) } else { 0.0 };
                    if a > v {
                        (v, d) = (a, q);
                    }
                }
            }
            peaks.push((v, d));
            for (g, q) in got.iter_mut().zip(&far) {
                if norm(sub(*q, far[i])) < 4.0 * k as f64 * mm {
                    *g = 0.0;
                }
            }
        }
        peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
        peaks.into_iter().take(best).map(|(_, d)| Pose { r: start.r, t: sub(start.t, d) }).collect()
    }

    // ── the pose by the map ──

    /// From where it is expected; if nothing sound is there, from where a coarse search puts it.
    fn track(&mut self, s: &Scene, known: &[usize], out: &mut Out) -> Option<Settled> {
        let (expected, cov) = self.expect(s.t);
        let mut start = expected;
        // the sensors know for a while where it is; the last speed does not
        let adrift = self.lost > if self.carried { self.opt.adrift } else { 0 };
        let mut got = None;
        if !adrift {
            if let Some((best, left)) = self.choose(s, known, &start) {
                got = self.settle(s, &best, &start, &cov, out, false).map(|g| Settled { left, ..g });
                out.left = got.as_ref().map_or(0, |g| g.left.len());
            }
            got = got.or_else(|| self.settle(s, known, &start, &cov, out, false));
        }
        let mut rough = [[0.0; 6]; 6];
        for i in 0..3 {
            rough[i][..3].copy_from_slice(&cov[i][..3]);
            rough[3 + i][3 + i] = (COARSE_MM * self.opt.far).powi(2);
            if self.lost > 6 {
                // what led it astray may have turned it too
                rough[i][i] += self.opt.back_deg.to_radians().powi(2);
            }
        }
        let turn = self.sighted.and_then(|(t, _)| self.strays(t, s.t));
        // near first: the farther a search goes, the more places look like the right one
        for reach in [REACH, (REACH * (1 + self.lost)).min(REACH_MOST)] {
            if got.is_some() || out.wide >= reach || !self.opt.search {
                continue;
            }
            out.wide = reach;
            let far = reach > REACH;
            if far && self.lost > 6 && !self.lost.is_multiple_of(4) {
                start = self.elsewhere(&start);
            }
            got = self.seek(s, known, &start, &rough, reach, far || adrift || self.lost > 3, turn, out);
        }
        if let (Some(g), Some(i), true, false) = (&got, &self.inertia, self.carried, adrift)
            && i.surprise(&g.pose, &g.cov) > ASTRAY
        {
            got = None;
        }
        match &got {
            None => (self.pose, self.t) = (Some(expected), s.t),
            Some(_) => self.now.asked = 0,
        }
        got
    }

    /// Of the points `idx` that should be seen from `pose` the `best`, and the others; `None` where there are no more than that. The best tell
    /// the most of where they are in the picture: their places are well known and their pieces steep, they were found of late, and are seen
    /// from near to a look they have.
    #[allow(clippy::type_complexity)]
    fn choose(&self, s: &Scene, idx: &[usize], pose: &Pose) -> Option<(Vec<usize>, Vec<(usize, V2)>)> {
        let n = self.opt.best;
        if n == 0 || self.young || idx.len() <= n {
            return None;
        }
        let (motion, c) = (self.motion(pose, s), pose.camera_position());
        let (w, h) = (self.cam.w as f64 - 9.0, self.cam.h as f64 - 9.0);
        let mut all: Vec<(f64, (usize, V2))> = idx
            .iter()
            .filter_map(|&i| {
                let p = &self.points[i];
                let px = project(&self.cam, pose, p.x, &motion);
                (pose.to_cam(p.x)[2] > 30.0 && px[0] > 8.0 && px[1] > 8.0 && px[0] < w && px[1] < h && s.clear.near(px)).then_some(())?;
                let view = sub(p.x, c);
                let far = norm(view);
                let other = p.looks.iter().map(|l| unlike(l, scale(view, 1.0 / far), far)).fold(f64::INFINITY, f64::min);
                let tells = mat::inv(&mat::add(&mat::scaled(&mat::inv(&p.told), p.rough), &self.unsure(pose, None, p)));
                Some(((tells[0][0] + tells[1][1]) * p.hit.max(0.05) / (1.0 + other), (i, px)))
            })
            .collect();
        if all.len() <= n {
            return None;
        }
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        let left = all.split_off(n).into_iter().map(|a| a.1).collect();
        // in the order of the map, as they are without a choice
        let mut best: Vec<usize> = all.into_iter().map(|a| a.1.0).collect();
        best.sort_unstable();
        Some((best, left))
    }

    /// How far the gyroscope's turn may be off after the time from `t0` to `t1`, rad, 1 sigma; `None` where it did not tell of all that.
    fn strays(&self, t0: f64, t1: f64) -> Option<f64> {
        self.gyro.as_ref().filter(|g| g.covers(t0, t1)).map(|_| STRAYS.0.hypot(STRAYS.1 * (t1 - t0)).to_radians())
    }

    /// The pose found (`got`, `out`), or a better one where it is turned otherwise than the gyroscope says, `start`, known to `turn`
    /// (rad, 1 sigma). Pieces that look alike a little aside agree with a pose that is turned to suit them, a hundred of them too. So
    /// it is looked for from the gyroscope's turn as well, with the same place in the middle of the picture, and the one that more
    /// of the points looked for agree with is taken: now and then the gyroscope is off, and the picture is right.
    #[allow(clippy::too_many_arguments)]
    fn upright(&self, s: &Scene, known: &[usize], start: &Pose, mut got: Settled, rough: &M<6, 6>, anywhere: bool, turn: Option<f64>, out: &mut Out) -> Settled {
        let Some(sigma) = turn else { return got };
        if norm(log(&mat_mul(&got.pose.r, &transpose(&start.r)))) < (TURNED.0 * sigma).min(TURNED.1.to_radians()) {
            return got;
        }
        let seen: Vec<V3> = got.found.iter().filter(|f| f.ok).map(|f| self.points[f.i].x).collect();
        let middle = scale(seen.iter().fold([0.0; 3], |s, x| add(s, *x)), 1.0 / seen.len().max(1) as f64);
        let again = Pose { r: start.r, t: sub(got.pose.to_cam(middle), mat_vec(&start.r, middle)) };
        let mut held = *rough;
        (0..3).for_each(|i| held[i][..3].copy_from_slice(&std::array::from_fn::<f64, 3, _>(|j| if i == j { sigma * sigma } else { 0.0 })));
        let mut near = self.shifts(s, &again, &self.motion(&again, s), REACH, known, 2);
        near.push(again);
        let share = |o: &Out| o.points as f64 / o.looked as f64;
        let first = share(out);
        let mut least = first;
        for p in &near {
            let mut o = Out { wide: out.wide, ..Out::default() };
            let Some(g) = self.settle(s, known, p, &held, &mut o, anywhere).filter(|_| share(&o) > least) else { continue };
            least = share(&o);
            (got, *out) = (g, o);
            // from there by the picture: the gyroscope was held to for the search only
            let mut o = Out { wide: out.wide, ..Out::default() };
            if let Some(g) = self.settle(s, known, &got.pose, rough, &mut o, anywhere).filter(|_| share(&o) > first.max(0.9 * least)) {
                (got, *out) = (g, o);
            }
        }
        got
    }

    /// The pose within `reach` of `start`, by a coarse search first. `turn`: how well the turn of `start` is known, if it is.
    #[allow(clippy::too_many_arguments)]
    fn seek(&self, s: &Scene, known: &[usize], start: &Pose, rough: &M<6, 6>, reach: usize, anywhere: bool, turn: Option<f64>, out: &mut Out) -> Option<Settled> {
        let motion = self.motion(start, s);
        let far = reach > REACH;
        let mut peaks = self.shifts(s, start, &motion, reach, known, if far { 3 } else { 1 });
        if far {
            // each again from close by: the pieces are then warped as they are seen, and no place counts for its neighbours
            peaks = peaks.iter().flat_map(|p| self.shifts(s, p, &motion, REACH, known, 1)).collect();
        }
        peaks.iter().find_map(|near| {
            let got = self.settle(s, known, near, rough, out, anywhere)?;
            let got = self.upright(s, known, start, got, rough, anywhere, turn, out);
            if !anywhere {
                return Some(got);
            }
            let first = got.pose;
            let got = self.alone(s, known, got, rough, out)?;
            // another place was better, and may be turned to suit its points as well
            Some(if got.pose.t == first.t { got } else { self.upright(s, known, start, got, rough, anywhere, turn, out) })
        })
    }

    /// The best of the places about the one found (`got`, `out`), or `None` where two are about as good: a print looks nearly
    /// the same a square or two aside.
    fn alone(&self, s: &Scene, known: &[usize], mut got: Settled, rough: &M<6, 6>, out: &mut Out) -> Option<Settled> {
        let (pose, motion) = (got.pose, got.motion);
        let share = |o: &Out| o.points as f64 / o.looked as f64;
        let (mut best, mut second) = (share(out), 0.0);
        let mut deep: Vec<f64> = got.found.iter().map(|f| pose.to_cam(self.points[f.i].x)[2]).collect();
        // a search reaches so far, mm; three by three of them, side by side
        let side = ((2 * REACH_MOST) << LEVEL) as f64 * median(&mut deep) / self.cam.f();
        const ABOUT: [(f64, f64); 9] = [(0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)];
        let near: Vec<Pose> = ABOUT
            .par_iter()
            .flat_map_iter(|(x, y)| {
                let at = Pose { r: pose.r, t: add(pose.t, [side * x, side * y, 0.0]) };
                self.shifts(s, &at, &motion, REACH_MOST, known, 2).into_iter().flat_map(|far| self.shifts(s, &far, &motion, REACH, known, 1)).collect::<Vec<_>>()
            })
            .collect();
        for start in &near {
            if norm(sub(start.t, got.pose.t)) < 15.0 * self.opt.far {
                continue;
            }
            let mut o = Out::default();
            let Some(other) = self.settle(s, known, start, rough, &mut o, true) else { continue };
            if norm(sub(other.pose.t, got.pose.t)) < 15.0 * self.opt.far {
                continue;
            }
            if share(&o) > best {
                (got, second, best) = (other, best, share(&o));
                *out = Out { wide: out.wide, ..o };
            } else {
                second = second.max(share(&o));
            }
        }
        (second < self.opt.rival * best).then_some(got)
    }

    /// Long lost: another place to search about at each call, with the gyroscope's turn.
    fn elsewhere(&mut self, start: &Pose) -> Pose {
        let places = self.places(&start.r);
        self.now.asked += 1;
        if places.is_empty() { *start } else { Pose { r: start.r, t: places[(self.now.asked - 1) % places.len()] } }
    }

    /// Shifts for a camera turned by `r`, each putting what a kept picture showed in the same spot of the picture again, as far
    /// away as it was, or a third farther or nearer; first those of the pictures taken the most as it looks now.
    fn places(&self, r: &M3) -> Vec<V3> {
        let alike = |k: &Keyframe| (0..3).map(|i| dot(r[i], k.pose.r[i])).sum::<f64>();
        let mut kept: Vec<(&Keyframe, V3)> = self.keyframes.iter().filter_map(|k| Some((k, k.middle?))).collect();
        kept.sort_by(|a, b| alike(b.0).total_cmp(&alike(a.0)));
        let mut places: Vec<V3> = Vec::new();
        for far in [1.0, 1.35, 0.74] {
            for (k, m) in &kept {
                let t = sub(scale(k.pose.to_cam(*m), far), mat_vec(r, *m));
                if places.iter().all(|q| norm(sub(t, *q)) > 40.0 * self.opt.far) {
                    places.push(t);
                }
            }
        }
        places
    }

    /// The pose found from `start`, known to `cov`, on; `None` where too little agrees with it. `out.sure_mm` says how far off
    /// it may be.
    fn settle(&self, s: &Scene, known: &[usize], start: &Pose, cov: &M<6, 6>, out: &mut Out, anywhere: bool) -> Option<Settled> {
        let o = &self.opt;
        let motion = self.motion(start, s);
        let open = self.twin().and_then(|t| {
            let open = t.open(&self.cam, start, (3..6).map(|i| cov[i][i]).fold(0.0, f64::max).sqrt(), known, |i| self.points[i].x);
            t.helps.then_some(open)
        });
        let found = self.find(s, start, &motion, open.as_deref().unwrap_or(known), cov, o.most);
        let ok: Vec<&Found> = found.iter().filter(|f| f.ok).collect();
        (out.looked, out.found, out.points, out.sure_mm) = (found.len(), ok.len(), 0, f64::NAN);
        let fit = self.fit(start, cov, &motion, &ok)?;
        out.sure_mm = fit.sure_mm;
        out.points = fit.good.iter().filter(|g| **g).count();
        let (agree, seen) = if anywhere { (o.back_agree, o.back_seen) } else { (o.agree, o.seen) };
        let need = (o.least as f64).max(agree * out.found as f64).max(seen * out.looked as f64);
        if (out.points as f64) < need || anywhere && fit.sure_mm.is_nan() | (fit.sure_mm > o.back_mm) {
            return None;
        }
        // where a part was laid on another some of the one may be out of sight for good: that is no doubt about the other
        let mut of: Vec<(usize, f64, f64)> = Vec::new();
        let mut good = fit.good.iter();
        for f in &found {
            let part = self.points[f.i].part;
            let agrees = f.ok && *good.next().expect("one for each found") ;
            let k = of.iter().position(|o| o.0 == part).unwrap_or_else(|| {
                of.push((part, 0.0, 0.0));
                of.len() - 1
            });
            of[k].1 += agrees as usize as f64;
            of[k].2 += 1.0;
        }
        out.share = of.iter().filter(|o| of.len() == 1 || o.1 >= LAID_BY as f64).map(|o| o.1 / o.2).fold(0.0, f64::max);
        let motion = self.motion(&fit.pose, s);
        out.expected_px = median(&mut ok.iter().map(|f| distance(f.px, f.at)).collect::<Vec<_>>());
        let e2 = ok.iter().zip(&fit.good).filter(|(_, g)| **g).map(|(f, _)| distance(project(&self.cam, &fit.pose, self.points[f.i].x, &motion), f.px).powi(2)).sum::<f64>();
        out.rms = (e2 / out.points as f64).sqrt();
        Some(Settled { pose: fit.pose, motion, cov: fit.by_picture, found, left: Vec::new() })
    }

    fn fit(&self, start: &Pose, cov: &M<6, 6>, motion: &Motion, seen: &[&Found]) -> Option<Fit> {
        if seen.len() < self.opt.min_points {
            return None;
        }
        // a sighting's error: of its piece, as often worse as the point has proved, and of the point's place as seen from here
        let s: Vec<M2> = seen
            .iter()
            .map(|f| {
                let p = &self.points[f.i];
                mat::add(&mat::scaled(&mat::inv(&f.w), p.rough), &self.unsure(start, None, p))
            })
            .collect();
        let w: Vec<M2> = s.iter().map(mat::inv).collect();
        let x: Vec<V3> = seen.iter().map(|f| self.points[f.i].x).collect();
        let px: Vec<V2> = seen.iter().map(|f| f.px).collect();
        let prior = mat::inv(cov);
        let first = solve_pose(&self.cam, &x, &px, start, motion, &w, Some((start, &prior)), 2.0);
        let good: Vec<bool> = first.error.iter().zip(&s).map(|(e, s)| *e < (3.0 * mat::eigen2(s).0[1].sqrt()).max(1.2)).collect();
        if good.iter().filter(|g| **g).count() < self.opt.min_points {
            return None;
        }
        fn of<T: Copy>(v: &[T], good: &[bool]) -> Vec<T> {
            v.iter().zip(good).filter(|(_, g)| **g).map(|(v, _)| *v).collect()
        }
        let last = solve_pose(&self.cam, &of(&x, &good), &of(&px, &good), &first.pose, motion, &of(&w, &good), Some((start, &prior)), 2.5);
        let (sure_mm, by_picture) = self.sure(&last.pose, &mat::sub(&last.info, &prior), cov, motion, &x, &px, &w, &good);
        Some(Fit { pose: last.pose, good, sure_mm, by_picture })
    }

    /// How far off the pose puts what it was fitted to, mm, and its covariance by the picture alone: from the fit's
    /// information `h`, made honest by how well the points agree, and for the first what was expected with it. Three times what
    /// that gives: the errors of near points and of near frames are alike, and against the board's poses the error is three
    /// times as large at the median.
    #[allow(clippy::too_many_arguments)]
    fn sure(&self, pose: &Pose, h: &M<6, 6>, cov: &M<6, 6>, motion: &Motion, x: &[V3], px: &[V2], w: &[M2], good: &[bool]) -> (f64, M<6, 6>) {
        let f = self.cam.f();
        let y: Vec<V3> = x.iter().map(|x| pose.to_cam(*x)).collect();
        let mut e: Vec<f64> = (0..x.len())
            .map(|i| {
                let (z, iz) = (self.ray(motion, y[i], px[i]), 1.0 / y[i][2].max(1.0));
                square([f * (y[i][0] * iz - z[0]), f * (y[i][1] * iz - z[1])], &w[i])
            })
            .collect();
        let worse = (median(&mut e) / 1.386).max(1.0);
        let by_picture = mat::scaled(&mat::inv(&mat::add(h, &mat::diag([1e-6; 6]))), worse);
        let both = fused(cov, &by_picture);
        let mut off: Vec<f64> = y
            .iter()
            .zip(good)
            .filter(|(_, g)| **g)
            .map(|(y, _)| {
                let mut j = [[0.0; 6]; 3];
                mat::put(&mut j, 0, 0, &mat::scaled(&skew(*y), -1.0));
                mat::put(&mut j, 0, 3, &IDENTITY);
                mat::eigen3(&mat::around(&j, &both))[2].max(0.0).sqrt()
            })
            .collect();
        // what no number of points takes off a picture's pose: their places share an error
        (3.0 * percentile(&mut off, 90.0), mat::add(&by_picture, &doubt(0.06, 0.3 * self.opt.far)))
    }

    // ── mapping ──

    /// The ray (x/z, y/z) a point at `y` in the camera's frame was seen along at `px`, taken from its row's moment to the frame's.
    fn ray(&self, motion: &Motion, y: V3, px: V2) -> V2 {
        let z = self.cam.ray(px);
        if motion.readout == 0.0 {
            return z;
        }
        let tau = motion.tau(px[1], self.cam.h);
        let at = scale([z[0], z[1], 1.0], y[2]);
        let r = mat_vec(&rodrigues(scale(motion.w, tau)), add(at, scale(motion.v, tau)));
        [r[0] / r[2], r[1] / r[2]]
    }

    /// New points seen from `pose`: their places are the better known, until the map's next adjustment.
    fn sight(&mut self, pose: &Pose, motion: &Motion, seen: &[Found]) {
        let (c, f) = (pose.camera_position(), self.cam.f());
        for s in seen {
            let p = &self.points[s.i];
            let view = sub(p.x, c);
            let far = norm(view);
            let view = scale(view, 1.0 / far);
            // the same view again tells nothing new: its error is the pose's, and that is the same too
            if dot(p.last_view, view) >= 0.6f64.to_radians().cos() {
                continue;
            }
            // a point's place moves with its first sightings; a sighting far from a known place is not of it
            let e = distance(project(&self.cam, pose, p.x, motion), s.px);
            if e >= (3.0 * f * p.sigma() / far).max(3.0) {
                continue;
            }
            let y = pose.to_cam(p.x);
            let z = self.ray(motion, y, s.px);
            let iz = 1.0 / y[2].max(1.0);
            let r = [f * (y[0] * iz - z[0]), f * (y[1] * iz - z[1])];
            let j = mat::mul(&slopes(f, y).1, &pose.r);
            let jw = mat::mul(&mat::tr(&j), &mat::scaled(&s.w, 1.0 / p.rough));
            let h = mat::mul(&jw, &j);
            let (hx, jr) = (mat_vec(&h, p.x), mat::vec_mul(&jw, &r));
            let p = &mut self.points[s.i];
            p.b = sub(add(p.b, hx), jr);
            p.h = mat::add(&p.h, &h);
            if let Some(x) = mat::solve_vec(&p.h, &p.b) {
                p.x = x;
            }
            p.last_view = view;
            p.seen += 1;
        }
    }

    /// The last kept pictures and the points they saw, found again from all the sightings these points have. The board's
    /// pictures stay: they hold the map's place and size. So does a part's first. `window`: how many move. The last picture's pose
    /// is given back.
    fn adjust(&mut self, window: usize, iters: usize) -> Pose {
        let last = self.keyframes.len() - 1;
        let mut free: Vec<usize> = (0..=last).rev().filter(|&k| !self.keyframes[k].board).take(window).collect();
        free.reverse();
        // the points they saw that are still in the map, by their numbers
        let mut slot = vec![usize::MAX; self.born];
        let by = if free.is_empty() { vec![last] } else { free.clone() };
        for k in &by {
            self.keyframes[*k].saw.iter().for_each(|s| slot[s.0] = usize::MAX - 1);
        }
        let mut at: Vec<usize> = Vec::new();
        for (i, p) in self.points.iter().enumerate() {
            if slot[p.id] == usize::MAX - 1 {
                slot[p.id] = at.len();
                at.push(i);
            }
        }
        if at.is_empty() {
            return self.keyframes[last].pose;
        }
        let mut is_free = vec![false; last + 1];
        free.iter().for_each(|k| is_free[*k] = true);
        // every sighting by a picture that moves, and a few of each point's others, spread over them, so that the work does
        // not grow with the film
        let (mut moving, mut still): (Vec<Vec<Sighting>>, Vec<Vec<Sighting>>) = (vec![Vec::new(); at.len()], vec![Vec::new(); at.len()]);
        for (k, q) in self.keyframes.iter().enumerate() {
            let to = if is_free[k] { &mut moving } else { &mut still };
            for (id, z, w) in &q.saw {
                if let Some(v) = to.get_mut(slot[*id]) {
                    v.push(Sighting { k, z: *z, w: *w });
                }
            }
        }
        let mut deep: Vec<Vec<Deep>> = vec![Vec::new(); at.len()];
        for (k, q) in self.keyframes.iter().enumerate() {
            for &(id, z, w) in &q.deep {
                if let Some(v) = deep.get_mut(slot[id]) {
                    v.push(Deep { k, z, w });
                }
            }
        }
        let few = self.opt.sightings as f64;
        let mut points: Vec<adjust::Point> = at
            .par_iter()
            .with_min_len(64)
            .zip(moving)
            .zip(still)
            .zip(deep)
            .map(|(((&i, moving), still), deep)| {
                let p = &self.points[i];
                let step = (still.len() as f64 / few).max(1.0);
                let mut seen: Vec<Sighting> = still.into_iter().enumerate().filter(|(n, _)| ((n + 1) as f64 / step).floor() > (*n as f64 / step).floor()).map(|(_, s)| s).collect();
                seen.extend(moving);
                seen.iter_mut().for_each(|s| s.w = mat::scaled(&s.w, 1.0 / p.rough));
                adjust::Point { x: p.x, seen, deep, h: [[0.0; 3]; 3], error: Vec::new() }
            })
            .collect();
        let mut poses: Vec<Pose> = self.keyframes.iter().map(|k| k.pose).collect();
        let turns: Vec<Turn> = free
            .iter()
            .filter(|&&b| b > 0)
            .filter_map(|&b| {
                let (t0, t1) = (self.keyframes[b - 1].t, self.keyframes[b].t);
                let g = self.gyro.as_ref().filter(|g| g.covers(t0, t1))?;
                // it drifts
                Some(Turn { a: b - 1, b, by: g.turn(t0, t1), w: (0.04 + 0.04 * (t1 - t0)).to_radians().powi(-2) })
            })
            .collect();
        // hardly held where they are: a point seen from one side only has no depth of its own
        adjust::adjust(self.cam.f(), &mut poses, &free, &mut points, (120.0 * self.opt.far).powi(-2), &turns, iters);
        for k in free {
            self.keyframes[k].pose = poses[k];
        }
        for (i, mut q) in at.into_iter().zip(points) {
            let p = &mut self.points[i];
            let n = q.error.len();
            (p.x, p.h, p.b, p.pics) = (q.x, q.h, mat_vec(&q.h, q.x), n);
            // how well each point is found, from the middle one of its errors; the first few say little. Squared once more: a
            // rough point's errors are alike from picture to picture, so many of them do not make up for it
            if n > 0 {
                q.error.sort_unstable_by(f64::total_cmp);
                let mid = (q.error[(n - 1) / 2] / 1.18).powi(2) * p.rough;
                p.rough = ((n as f64 * mid + 4.0 * 2.0) / (n as f64 + 4.0)).max(1.0).powi(2);
            }
        }
        self.keyframes[last].pose
    }

    /// Whether the camera at `pose` has gone so far from the last kept picture that this one is kept.
    fn moved_on(&self, pose: &Pose) -> bool {
        self.keyframes.last().is_none_or(|l| {
            let turned = norm(log(&mat_mul(&pose.r, &transpose(&l.pose.r)))).to_degrees();
            !(turned < self.opt.keep_deg && norm(sub(pose.camera_position(), l.pose.camera_position())) < self.opt.keep_mm)
        })
    }

    /// Keeps this picture when the camera has moved on: what it saw goes into the map's adjustment, new points are taken in its
    /// bare places, and a new look of the known ones. The pose, adjusted.
    fn keyframe(&mut self, s: &Scene, pose: &Pose, motion: &Motion, seen: &[Found], board: bool, out: &mut Out) -> Pose {
        if !self.moved_on(pose) {
            return *pose;
        }
        out.kept = true;
        let k = self.keyframes.len();
        let saw = seen.iter().map(|f| (self.points[f.i].id, self.ray(motion, pose.to_cam(self.points[f.i].x), f.px), f.w)).collect();
        let sure: Vec<V3> = seen.iter().map(|f| &self.points[f.i]).filter(|p| p.known(&self.opt)).map(|p| p.x).collect();
        let middle = (sure.len() >= self.opt.min_points).then(|| scale(sure.iter().fold([0.0; 3], |s, x| add(s, *x)), 1.0 / sure.len() as f64));
        // what a new part's first picture is taken from is its place
        let held = board || k == 0 && (!self.now.laid || self.opt.alone);
        self.keyframes.push(Keyframe { pose: *pose, t: s.t, board: held, saw, deep: Vec::new(), lit: Vec::new(), middle });
        let pose = match self.relay {
            _ if self.young => self.adjust(LOOSE, 3),
            Some(first) if k >= first + SETTLED => {
                self.relay = None;
                self.adjust(RELAID, 5)
            }
            _ => self.adjust(if self.now.laid || self.opt.alone { self.opt.window } else { LOOSE }, 3),
        };
        let c = pose.camera_position();
        for f in seen {
            let p = &mut self.points[f.i];
            let view = sub(p.x, c);
            let far = norm(view);
            let view = scale(view, 1.0 / far);
            // 9 degrees aside, or a sixth nearer or farther, than any look it has
            if p.views() >= 5 && p.looks.len() < REFS && p.looks.iter().all(|l| unlike(l, view, far) > 0.105) {
                p.looks.push(Look { kf: k, of: Arc::new(Crop::of(s.pyr, f.px)), uv: f.px, dir: view, far });
            }
        }
        let want = self.opt.points as isize - (seen.len() + self.passed.len()) as isize;
        if want < 20 {
            return pose;
        }
        let want = want as usize;
        let mut clear = s.clear.clone();
        seen.iter().map(|f| f.px).chain(self.passed.iter().copied()).for_each(|px| clear.clear_about(px, 14.0));
        // spread over the picture: the best few of each of 8 x 6 tiles
        let (tw, th) = (self.cam.w / 8, self.cam.h / 6);
        let mut uv: Vec<V2> = (0..48usize)
            .into_par_iter()
            .flat_map_iter(|i| corners(&s.pyr.0[0], &clear, [i % 8 * tw, i / 8 * th, tw, th], (want / 40).max(2), 12.0))
            .collect();
        // any of them, when there are more than are wanted
        let mut rng = Rng(k as u64);
        for i in 0..want.min(uv.len()) {
            let j = i + rng.below(uv.len() - i);
            uv.swap(i, j);
        }
        uv.truncate(want);
        let f = self.cam.f();
        let mut about: Vec<f64> = sure.iter().map(|x| pose.to_cam(*x)[2]).collect();
        let about = (self.opt.far != 1.0 && about.len() >= self.opt.min_points).then(|| median(&mut about));
        // with no board: as deep as the nearest known points and the nearest of the line are
        let by: Vec<(V2, f64)> = if self.opt.alone {
            let known = seen.iter().filter(|f| self.points[f.i].known(&self.opt)).map(|f| (f.px, pose.to_cam(self.points[f.i].x)[2]));
            known.chain(self.shown.iter().copied()).collect()
        } else {
            Vec::new()
        };
        let beside = |px: V2| -> Option<f64> {
            let mut near: Vec<(f64, f64)> = by.iter().map(|(q, z)| (distance(*q, px), *z)).collect();
            (near.len() >= 5).then_some(())?;
            near.select_nth_unstable_by(4, |a, b| a.0.total_cmp(&b.0));
            Some(median(&mut near[..5].iter().map(|n| n.1).collect::<Vec<_>>()))
        };
        for px in uv {
            // nothing is known of the depth but that the scene is about the board's face and what stands on it
            let z = self.cam.ray(px);
            let ray = mat_t_vec(&pose.r, [z[0], z[1], 1.0]);
            let depth = beside(px).or(about).or(self.before).unwrap_or_else(|| self.scene * self.face(c, ray)).clamp(120.0, 1200.0 * self.opt.far);
            // where its row had it, and not where the ray of the frame's own moment goes: a part's points count from the next frame on
            let x = pose.to_board(motion.of_row([z[0] * depth, z[1] * depth, depth], px[1], self.cam.h));
            let d = scale(sub(x, c), 1.0 / norm(sub(x, c)));
            let (across, along) = ((f / (0.25 * depth)).powi(2), (120.0 * self.opt.far).powi(-2));
            let h: M3 = std::array::from_fn(|i| std::array::from_fn(|j| across * (if i == j { 1.0 } else { 0.0 } - d[i] * d[j]) + along * d[i] * d[j]));
            let id = self.born;
            self.born += 1;
            let look = Look { kf: k, of: Arc::new(Crop::of(s.pyr, px)), uv: px, dir: d, far: norm(sub(x, c)) };
            self.points.push(Point { id, part: self.now.number, x, h, b: mat_vec(&h, x), seen: 1, pics: 1, missed: 0, rough: 4.0, told: mat::diag([4.0; 2]), hit: 1.0, asked: k, last_view: d, looks: vec![look] });
            // the picture a piece is taken from has it at its place, as well as a corner is found
            let ray = self.ray(motion, pose.to_cam(x), px);
            self.keyframes[k].saw.push((id, ray, mat::diag([16.0; 2])));
        }
        pose
    }

    /// Whether what was found is a pose to tell and to map from. A young part's points are all in doubt yet, and so is its pose.
    fn told(&self, o: &Out) -> bool {
        // also where nothing tells how sure it is
        !(!self.young && o.sure_mm > self.opt.lost_mm || o.points < self.opt.tell && o.share < self.opt.tell_seen)
    }

    fn poor(&self, o: &Out) -> bool {
        self.opt.alone && !self.young && o.share < POOR.0 && o.rms > POOR.1
    }

    /// How deep the board's face is along `ray`, as long as its depth is, from `c`.
    fn face(&self, c: V3, ray: V3) -> f64 {
        if ray[2] > 0.15 { (-25.0 - c[2]) / ray[2] } else { 450.0 * self.opt.far }
    }

    fn tidy(&mut self) {
        let o = &self.opt;
        self.points.retain(|p| !(p.rough > 625.0 && p.pics > 5 || p.missed > 25 && !p.known(o) || o.far == 1.0 && p.x[2] > 400.0));
    }

    // ── a frame ──

    /// No pose, but the sensors know about where: the points not known yet are placed from there, and new ones taken in.
    fn bridge(&mut self, s: &Scene, new: &[usize], out: &mut Out) {
        let (Some(pose), Some(i)) = (self.pose, &self.inertia) else { return };
        let (motion, cov) = (self.motion(&pose, s), i.doubt());
        let seen: Vec<Found> = self.find(s, &pose, &motion, new, &cov, usize::MAX).into_iter().filter(|f| f.ok).collect();
        self.sight(&pose, &motion, &seen);
        let pose = self.keyframe(s, &pose, &motion, &seen, false, out);
        self.pose = Some(pose);
        if let Some(i) = self.inertia.as_mut().filter(|i| i.t() == Some(s.t)) {
            i.put(&pose);
        }
        self.tidy();
    }

    // ── the parts of the way ──

    /// What the laser's line tells of the points it passes near: how deep they are, in the last kept picture's frame. In the
    /// board's map only how far off the laser itself is.
    fn light(&mut self, laser: &[Lit], pose: &Pose, motion: &Motion) {
        const CELL: f64 = 8.0;
        if laser.is_empty() || self.keyframes.is_empty() || self.opt.anew == 0 && !self.opt.alone {
            return;
        }
        let (across, down) = (self.cam.w / CELL as usize + 1, self.cam.h / CELL as usize + 1);
        let cell = |px: V2| (px[0] >= 0.0 && px[1] >= 0.0).then(|| ((px[0] / CELL) as usize, (px[1] / CELL) as usize)).filter(|c| c.0 < across && c.1 < down);
        let mut line: Vec<Vec<usize>> = vec![Vec::new(); across * down];
        for (i, l) in laser.iter().enumerate() {
            if let Some((x, y)) = cell(l.px) {
                line[y * across + x].push(i);
            }
        }
        if self.opt.alone && self.young && self.fits.is_none() {
            // once the camera's shift has told the size it is that which counts: the points lit are drawn to the line in a map of any size
            self.resize(laser, pose, motion);
        }
        let off = 1.0 + if self.deeper.len() >= 100 { median(&mut self.deeper.iter().copied().collect::<Vec<_>>()) } else { 0.0 };
        let k = self.keyframes.len() - 1;
        let kept = self.keyframes[k].pose;
        let pose = &if self.opt.alone && self.young { self.pose.unwrap_or(*pose) } else { *pose };
        for i in 0..self.points.len() {
            let p = &self.points[i];
            let y = pose.to_cam(p.x);
            if y[2] < 30.0 {
                continue;
            }
            let px = project(&self.cam, pose, p.x, motion);
            let Some((cx, cy)) = cell(px) else { continue };
            let near = (cy.saturating_sub(1)..(cy + 2).min(down))
                .flat_map(|y| (cx.saturating_sub(1)..(cx + 2).min(across)).map(move |x| y * across + x))
                .flat_map(|c| &line[c])
                .map(|&l| (distance(laser[l].px, px), l))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((_, l)) = near.filter(|n| n.0 < LINE_PX) else { continue };
            let share = motion.of_row(laser[l].x, laser[l].px[1], self.cam.h)[2] / y[2];
            let known = p.known(&self.opt);
            if self.opt.alone && self.keyframes[k].lit.iter().all(|l| l.0 != p.id) {
                let there = kept.to_cam(pose.to_board(scale(y, share)))[2];
                self.keyframes[k].lit.push((p.id, there));
            }
            if known && (share / off - 1.0).abs() > OTHER {
                continue;
            }
            if self.now.laid && !self.opt.alone {
                if known && p.sigma() < 1.0 {
                    self.deeper.push_back(share - 1.0);
                    if self.deeper.len() > 600 {
                        self.deeper.pop_front();
                    }
                }
                continue;
            }
            if self.keyframes[k].deep.iter().any(|d| d.0 == p.id) {
                continue;
            }
            let z = y[2] * share / off;
            let at = pose.to_board(scale(y, share / off));
            let w = (LINE_SHARE * z).powi(-2);
            let id = p.id;
            self.keyframes[k].deep.push((id, kept.to_cam(at)[2], w));
            // until the next adjustment
            let g = mat_t_vec(&kept.r, [0.0, 0.0, 1.0]);
            let p = &mut self.points[i];
            let told = w * dot(g, at);
            for a in 0..3 {
                for b in 0..3 {
                    p.h[a][b] += w * g[a] * g[b];
                }
                p.b[a] += told * g[a];
            }
            if let Some(x) = mat::solve_vec(&p.h, &p.b) {
                p.x = x;
            }
        }
    }

    /// How large the map in hand is against what the laser says, by its last `window` kept pictures: how deep the points that were lit are by the
    /// pictures alone, from the camera's shift between them, over how deep the line was there. The laser's word on these points themselves has no
    /// part in that, else every map would be right. `None` where too few points tell, or not of one mind.
    fn size_told(&self, window: usize) -> Option<f64> {
        let from = self.keyframes.len().saturating_sub(window);
        let kept = &self.keyframes[from..];
        let mut lit: std::collections::HashMap<usize, Vec<(usize, f64)>> = Default::default();
        for (k, q) in kept.iter().enumerate() {
            q.lit.iter().for_each(|d| lit.entry(d.0).or_default().push((k, d.1)));
        }
        let mut seen: std::collections::HashMap<usize, Vec<(usize, V2)>> = Default::default();
        for (k, q) in kept.iter().enumerate() {
            for s in q.saw.iter().filter(|s| lit.contains_key(&s.0)) {
                seen.entry(s.0).or_default().push((k, s.1));
            }
        }
        let f = self.cam.f();
        let mut of: Vec<f64> = lit
            .iter()
            .filter_map(|(id, deep)| {
                let rays = seen.get(id).filter(|s| s.len() >= 4)?;
                let (k0, z0) = deep[0];
                // from the middle of its rays, each as sure as the pixels are at that depth
                let (mut h, mut b): (M3, V3) = ([[0.0; 3]; 3], [0.0; 3]);
                for (k, z) in rays {
                    let p = &kept[*k].pose;
                    let (c, d) = (p.camera_position(), mat_t_vec(&p.r, [z[0], z[1], 1.0]));
                    let d = scale(d, 1.0 / norm(d));
                    let w = (f / (SHIFT_PX * z0)).powi(2);
                    for i in 0..3 {
                        for j in 0..3 {
                            let a = w * (if i == j { 1.0 } else { 0.0 } - d[i] * d[j]);
                            h[i][j] += a;
                            b[i] += a * c[j];
                        }
                    }
                }
                let x = mat::solve_vec(&h, &b)?;
                let p = &kept[k0].pose;
                let y = p.to_cam(x);
                let ahead = mat_t_vec(&p.r, [0.0, 0.0, 1.0]);
                let sigma = dot(ahead, mat_vec(&mat::inv(&h), ahead)).max(0.0).sqrt();
                (y[2] > 30.0 && sigma < SHIFT_SURE * y[2]).then(|| y[2] / median(&mut deep.iter().map(|(k, z)| z * p.to_cam(x)[2] / kept[*k].pose.to_cam(x)[2]).collect::<Vec<_>>()))
            })
            .collect();
        (of.len() >= SAYS.0 && percentile(&mut of, 75.0) < SAYS.1 * percentile(&mut of, 25.0)).then(|| median(&mut of))
    }

    /// A young map's size is as good as the guess of how far off its first points are, and once they are known no line of the laser that
    /// says otherwise is believed to be on them. So all of it is made as large as the laser says, where most of the points near the line
    /// agree on that.
    fn resize(&mut self, laser: &[Lit], pose: &Pose, motion: &Motion) {
        let mut k: Vec<f64> = self
            .points
            .iter()
            .filter_map(|p| {
                let y = pose.to_cam(p.x);
                (y[2] > 30.0).then_some(())?;
                let px = project(&self.cam, pose, p.x, motion);
                let (d, l) = laser.iter().map(|l| (distance(l.px, px), l)).min_by(|a, b| a.0.total_cmp(&b.0))?;
                (d < LINE_PX).then(|| motion.of_row(l.x, l.px[1], self.cam.h)[2] / y[2])
            })
            .collect();
        if k.len() < 8 {
            return;
        }
        let (lo, k, hi) = (percentile(&mut k, 25.0), median(&mut k), percentile(&mut k, 75.0));
        if (k - 1.0).abs() > 0.01 && hi / lo < 1.3 {
            self.enlarge(k);
        }
    }

    /// The map in hand, its pictures and the camera's way, `k` times as large about its first place.
    fn enlarge(&mut self, k: f64) {
        let c = self.keyframes[0].pose.camera_position();
        let at = |x: V3| add(c, scale(sub(x, c), k));
        let of = |p: &Pose| Pose { r: p.r, t: scale(mat_vec(&p.r, at(p.camera_position())), -1.0) };
        for p in &mut self.points {
            p.x = at(p.x);
            p.h = mat::scaled(&p.h, 1.0 / (k * k));
            p.b = mat_vec(&p.h, p.x);
            p.looks.iter_mut().for_each(|l| l.far *= k);
        }
        for q in &mut self.keyframes {
            q.pose = of(&q.pose);
            // the depths it has are the laser's own: they stay
            q.middle = q.middle.map(at);
        }
        self.pose = self.pose.map(|p| of(&p));
        self.speed = scale(self.speed, k);
        let rate = self.rate(self.t);
        if let (Some(i), Some(p)) = (&mut self.inertia, &self.pose) {
            i.again(p, self.t, &doubt(0.05, 0.5), Some((self.speed, rate)));
        }
    }

    /// How far the camera has gone from a map's first place, mm, and about how far it must for the map's size to be told: a turn tells none.
    fn aside_mm(&self) -> (f64, f64) {
        let c = self.keyframes.first().map_or([0.0; 3], |k| k.pose.camera_position());
        let far = self.keyframes.iter().map(|k| norm(sub(k.pose.camera_position(), c))).fold(0.0, f64::max);
        (far, if self.farthest > 0.0 { ASIDE * self.farthest } else { f64::INFINITY })
    }

    /// While the map in hand tells no poses yet: what it has and what it lacks.
    pub fn growing(&self) -> Option<Growing> {
        let (aside_mm, aside_needed_mm) = self.aside_mm();
        (self.young || self.opt.alone && self.pose.is_none()).then(|| Growing { points: self.size().1, points_needed: GROWN, depths: self.keyframes.iter().map(|k| k.deep.len()).sum(), depths_needed: DEPTHS, aside_mm, aside_needed_mm, fits: self.fits.unwrap_or(0), fits_needed: if self.opt.alone { FITS } else { 0 } })
    }

    /// How deep the scene is against the board's face, for a new part's first points.
    fn sound(&mut self, laser: &[Lit], pose: &Pose, motion: &Motion) {
        if self.opt.alone {
            let mut z: Vec<f64> = laser.iter().map(|l| l.x[2]).collect();
            if z.len() >= 10 {
                let z = median(&mut z);
                (self.before, self.farthest) = (Some(z), self.farthest.max(z));
            }
            return;
        }
        let c = pose.camera_position();
        let mut k: Vec<f64> = laser
            .iter()
            .step_by(8)
            .map(|l| motion.of_row(l.x, l.px[1], self.cam.h))
            .map(|x| x[2] / self.face(c, mat_t_vec(&pose.r, scale(x, 1.0 / x[2]))).clamp(120.0, 1200.0 * self.opt.far))
            .collect();
        if k.len() >= 10 {
            self.scene = median(&mut k).clamp(0.3, 3.0);
        }
    }

    /// The map in hand and the `i`-th set aside change places.
    fn swap(&mut self, i: usize) {
        std::mem::swap(&mut self.now.points, &mut self.points);
        std::mem::swap(&mut self.now.keyframes, &mut self.keyframes);
        std::mem::swap(&mut self.now, &mut self.aside[i]);
        std::mem::swap(&mut self.now.points, &mut self.points);
        std::mem::swap(&mut self.now.keyframes, &mut self.keyframes);
    }

    /// The way goes on from where the sensors put the camera, with an empty map.
    fn begin(&mut self) {
        let Some(mut pose) = self.pose else { return };
        let rate = self.rate(self.t);
        self.begun += 1;
        if self.sighted.is_none_or(|(t, c)| self.t - t > NOWHERE.0 && norm(sub(c, pose.camera_position())) > NOWHERE.1 * self.opt.far) {
            let old = self.aside.iter().rposition(|_| self.young);
            old.into_iter().for_each(|i| self.swap(i));
            if let Some(t) = self.places(&pose.r).first() {
                pose.t = *t;
            }
            old.into_iter().for_each(|i| self.swap(i));
            (self.pose, self.speed) = (Some(pose), [0.0; 3]);
        }
        let mut old = std::mem::replace(&mut self.now, Part { number: self.begun, ..Part::default() });
        (old.points, old.keyframes) = (std::mem::take(&mut self.points), std::mem::take(&mut self.keyframes));
        old.looks = None;
        // with no board nobody asks the old one any more
        if !self.young && !self.opt.alone {
            self.from = old.number;
            self.aside.push(old);
            if self.aside.iter().filter(|p| !p.laid).count() > PARTS
                && let Some(i) = (0..self.aside.len()).filter(|i| !self.aside[*i].laid).min_by_key(|i| self.aside[*i].number)
            {
                self.aside.remove(i);
            }
        }
        (self.young, self.lost, self.relay, self.scene) = (true, 0, None, 1.0);
        self.met.clear();
        (self.hint, self.left) = (None, None);
        (self.compared, self.mute, self.denied, self.worn) = (0, 0, 0, 0);
        (self.farthest, self.fits) = (0.0, None);
        self.speed = hands(self.speed);
        if let Some(i) = &mut self.inertia {
            // its frame is told by where the camera is believed to be: that is no guess in it
            i.again(&pose, self.t, &doubt(0.01, 0.01), Some((self.speed, rate)));
        }
    }

    /// The first map where there is no board, with this picture for its first: once the line is in it and the sensors tell the way down. Until
    /// then there is none: what was begun before came to nothing.
    fn first(&mut self, s: &Scene, laser: &[Lit], out: &mut Out) {
        if self.pose.is_some() {
            self.forget();
            // it is the same one, begun again
            self.begun -= 1;
            self.now.number = self.begun;
        }
        let Some(r) = self.inertia.as_ref().and_then(|i| i.level(s.t)).filter(|_| !laser.is_empty()) else { return };
        let pose = Pose { r, t: [0.0; 3] };
        (self.pose, self.t, self.young, self.before, self.farthest, self.fits) = (Some(pose), s.t, true, None, 0.0, None);
        if let Some(i) = &mut self.inertia {
            i.again(&pose, s.t, &doubt(0.01, 0.01), None);
        }
        let motion = self.motion(&pose, s);
        self.sound(laser, &pose, &motion);
        self.keyframe(s, &pose, &motion, &[], false, out);
        self.light(laser, &pose, &motion);
    }

    /// A new part, with this picture for its first.
    fn anew(&mut self, s: &Scene, laser: &[Lit], out: &mut Out) {
        if self.opt.alone && self.young && self.now.laid {
            // nothing was told of it yet
            return self.first(s, laser, out);
        }
        self.begin();
        let Some(pose) = self.pose else { return };
        let motion = self.motion(&pose, s);
        self.sound(laser, &pose, &motion);
        self.keyframe(s, &pose, &motion, &[], false, out);
        self.light(laser, &pose, &motion);
    }

    /// Where the camera at `pose` is by the `i`-th part set aside, if that one knows what is seen.
    /// `far`: also far from there, or about one of the places it was at.
    fn recall(&mut self, s: &Scene, i: usize, pose: &Pose, far: bool) -> Option<(Settled, Out)> {
        self.swap(i);
        let known: Vec<usize> = (0..self.points.len()).filter(|i| self.points[*i].known(&self.opt)).collect();
        let mut rough = doubt(self.opt.back_deg, COARSE_MM * self.opt.far);
        let mut out = Out::default();
        // the part in hand began where the gyroscope had come to since the last picture of the one it left; of the others it knows less
        let turn = self.keyframes.last().filter(|_| self.now.number == self.from).and_then(|k| self.strays(k.t, s.t));
        let mut got = None;
        for &reach in if far { &[REACH, REACH_MOST][..] } else { &[REACH] } {
            // the turn is the gyroscope's
            let mut start = *pose;
            if reach > REACH {
                self.now.recalls += 1;
                if self.now.recalls.is_multiple_of(2) {
                    start = self.elsewhere(pose);
                }
            }
            got = self.seek(s, &known, &start, &rough, reach, true, turn, &mut out);
            if got.is_some() {
                break;
            }
            rough = doubt(2.0 * self.opt.back_deg, COARSE_MM * self.opt.far);
        }
        self.swap(i);
        got.map(|g| (g, out))
    }

    /// The camera at `pose`, about, by the pieces of the `i`-th part set aside.
    fn check(&mut self, s: &Scene, i: usize, pose: &Pose) -> Option<Settled> {
        self.swap(i);
        let known: Vec<usize> = (0..self.points.len()).filter(|i| self.points[*i].known(&self.opt)).collect();
        let got = self.settle(s, &known, pose, &doubt(HINT.0, HINT.1 * self.opt.far), &mut Out::default(), true);
        self.swap(i);
        got
    }

    /// Where the map in hand lies in the `i`-th set aside, by what the points of both look like.
    fn compare(&mut self, i: usize) -> Option<Pose> {
        if self.aside[i].looks.is_none() {
            let p = &self.aside[i];
            self.aside[i].looks = Some(self.sketch(p.points.iter(), &p.keyframes));
        }
        let mut seen = vec![false; self.born];
        self.keyframes.iter().rev().take(RECENT).flat_map(|k| &k.saw).for_each(|s| seen[s.0] = true);
        meet(&self.sketch(self.points.iter().filter(|p| seen[p.id]), &self.keyframes), self.aside[i].looks.as_ref()?).map(|m| m.by)
    }

    fn sketch<'a>(&self, points: impl Iterator<Item = &'a Point>, keyframes: &[Keyframe]) -> Sketch {
        let mut o = Sketch::default();
        for p in points.filter(|p| p.known(&self.opt)) {
            p.looks.iter().for_each(|l| o.add(&self.cam, &meet::Look { point: p.id, x: p.x, of: &l.of, uv: l.uv, pose: &keyframes[l.kf].pose }));
        }
        o
    }

    /// A part and the part `of` were found to lie at `by` to each other, by what is about `at`: the middle of all findings that
    /// agree with it, once they are `need`, and not all of one view, whose error they would share.
    fn agreed(&mut self, of: usize, by: Pose, at: V3, from: &Pose, need: usize) -> Option<Pose> {
        self.met.push(Meeting { of, by, at, from: *from });
        let aside = |m: &Meeting| {
            norm(sub(m.from.camera_position(), from.camera_position())) > ELSEWHERE.0 * self.opt.far || norm(log(&mat_mul(&m.from.r, &transpose(&from.r)))).to_degrees() > ELSEWHERE.1
        };
        let same = |m: &&Meeting| {
            let turned = norm(log(&mat_mul(&by.r, &transpose(&m.by.r)))).to_degrees();
            m.of == of && turned < AGREE_DEG && [at, m.at].iter().all(|x| norm(sub(by.to_cam(*x), m.by.to_cam(*x))) < AGREE_MM * self.opt.far)
        };
        let all: Vec<&Meeting> = self.met.iter().filter(same).collect();
        let n = all.len() as f64;
        let mean = |of: &dyn Fn(&Meeting) -> V3| scale(all.iter().fold([0.0; 3], |s, m| add(s, of(m))), 1.0 / n);
        let r = mat_mul(&by.r, &rodrigues(mean(&|m| log(&mat_mul(&transpose(&by.r), &m.by.r)))));
        let whole = (all.len() >= need && all.iter().any(|m| aside(m))).then(|| Pose { r, t: sub(mean(&|m| m.by.to_cam(at)), mat_vec(&r, at)) });
        if self.met.len() > 40 {
            self.met.remove(0);
        }
        whole
    }

    /// The middle of what was seen last.
    fn about(&self) -> V3 {
        self.keyframes.iter().rev().find_map(|k| k.middle).unwrap_or([0.0; 3])
    }

    /// The map in hand is laid on the `i`-th set aside, `x_there = by.to_cam(x_here)`, and is one with it; so are the camera's
    /// pose and way when they are the ones in hand.
    fn join(&mut self, i: usize, by: Pose, way: bool, out: &mut Out) {
        let there = self.aside.remove(i);
        let turned = |v: V3| mat_vec(&by.r, v);
        let j = Joined { part: self.now.number, by };
        for p in &mut self.points {
            p.x = by.to_cam(p.x);
            p.h = mat_mul(&mat_mul(&by.r, &p.h), &transpose(&by.r));
            p.b = mat_vec(&p.h, p.x);
            p.last_view = turned(p.last_view);
            for l in &mut p.looks {
                l.kf += there.keyframes.len();
                l.dir = turned(l.dir);
            }
        }
        for k in &mut self.keyframes {
            (k.pose, k.board) = (j.pose(&k.pose), false);
            k.middle = k.middle.map(|m| by.to_cam(m));
        }
        self.relay = Some(there.keyframes.len() + self.keyframes.len());
        let own = std::mem::take(&mut self.now.under);
        self.now = Part { number: there.number, laid: there.laid, asked: 0, under: there.under, ..Part::default() };
        self.now.under.push(j);
        self.now.under.extend(own.iter().map(|u| Joined { part: u.part, by: Pose { r: mat_mul(&by.r, &u.by.r), t: by.to_cam(u.by.t) } }));
        let (mut points, mut keyframes) = (there.points, there.keyframes);
        points.append(&mut self.points);
        keyframes.append(&mut self.keyframes);
        (self.points, self.keyframes) = (points, keyframes);
        if way {
            self.from = usize::MAX;
            self.pose = self.pose.map(|p| j.pose(&p));
            self.speed = turned(self.speed);
            if let Some(i) = &mut self.inertia {
                i.moved(&by);
            }
        }
        self.met.clear();
        (self.hint, self.left) = (None, None);
        if self.now.laid {
            self.scene = 1.0;
            out.joined.append(&mut self.now.under);
        }
    }

    /// The way goes on in the `i`-th part set aside, in which the one in hand lies at `by`; that one is kept if it is grown.
    fn back(&mut self, i: usize, by: &Pose) {
        self.swap(i);
        if self.young {
            self.aside.remove(i);
        } else {
            self.aside[i].looks = None;
        }
        self.now.looks = None;
        let j = Joined { part: 0, by: *by };
        (self.pose, self.speed) = (self.pose.map(|p| j.pose(&p)), mat_vec(&by.r, self.speed));
        if let Some(i) = &mut self.inertia {
            i.moved(by);
        }
        (self.young, self.lost, self.relay, self.hint, self.left) = (false, self.opt.adrift + 1, None, None, None);
        self.from = usize::MAX;
        (self.compared, self.scene, self.mute, self.denied, self.worn) = (0, 1.0, 0, 0, 0);
        self.met.clear();
    }

    /// A part not laid yet looks for its place in those before it. `got`: the camera's pose by the part itself, `sound`: whether it
    /// may be laid by that; `board`: by the board. The pose to go on from, and what was found with it.
    fn lay(&mut self, s: &Scene, got: Option<Settled>, sound: bool, board: Option<Pose>, out: &mut Out) -> Option<Settled> {
        self.hint = self.hint.filter(|h| s.t - h.2 < 3.0 * HINT_S * self.opt.far);
        let grown = !self.young;
        let well = grown && got.is_some() && self.mute < MUTE;
        let at = self.about();
        let mut place: Option<(usize, Pose)> = None;
        let mut there: Option<Settled> = None;
        if let (true, Some(b), Some(g), Some(i)) = (sound, &board, &got, self.aside.iter().position(|p| p.laid)) {
            place = self.agreed(self.aside[i].number, within(&g.pose, b), at, &g.pose, 5).map(|by| (i, by));
        }
        let by_board = place.is_some();
        if place.is_none()
            && let (true, Some((of, by, _)), Some(g)) = (sound, self.hint, &got)
            && let Some(i) = self.aside.iter().position(|p| p.number == of)
        {
            let here = g.pose;
            there = self.check(s, i, &Joined { part: 0, by }.pose(&here));
            place = there.as_ref().and_then(|t| self.agreed(of, within(&here, &t.pose), at, &here, 3)).map(|by| (i, by));
        }
        self.tries += 1;
        if place.is_none() && there.is_none() && !self.aside.is_empty() && self.tries.is_multiple_of(ASK[well as usize]) {
            // the board's every second time
            let n = self.tries / ASK[well as usize];
            let far = !well || n % 6 < 2;
            self.asked += 1;
            let i = self.aside.iter().position(|p| p.laid).filter(|_| n.is_multiple_of(2)).unwrap_or(self.asked / 2 % self.aside.len());
            let here = got.as_ref().map(|g| g.pose).or(self.pose)?;
            // far is dear: seldom while the way goes on well
            if let Some((g, told)) = self.recall(s, i, &here, far) {
                let by = within(&here, &g.pose);
                if !well {
                    // by a pose that would do to lay it, though few of its points are left; or by the sensors since the last one
                    let since = if got.is_none() { self.lost } else if sound { 0 } else { self.mute };
                    let left = (grown && self.carried).then_some((self.now.number, by, since));
                    self.back(i, &by);
                    if let Some((of, by, lost)) = left {
                        // the part it leaves may be in the picture yet; and the sensors tell where it lies, if this is the place
                        // a part not laid yet looks from itself to the others, the board's map the other way
                        let seen_from = if self.now.laid { by } else { within(&g.pose, &here) };
                        self.hint = (lost < self.opt.adrift).then_some((of, seen_from, s.t));
                        self.left = (lost < FRESH).then_some((of, by, 0));
                    }
                    self.moved(&g.pose, s.t, &g.cov);
                    (out.points, out.looked, out.found, out.sure_mm, out.rms, out.expected_px) = (told.points, told.looked, told.found, told.sure_mm, told.rms, told.expected_px);
                    out.share = told.share;
                    return Some(g);
                }
                // from now on it is asked in every picture whether that is so
                self.hint = Some((self.aside[i].number, by, s.t));
            }
        }
        if place.is_none() && grown && sound && got.is_some() && self.keyframes.len() >= self.compared + COMPARED && !self.aside.is_empty() {
            self.compared = self.keyframes.len();
            let i = self.compared / COMPARED % self.aside.len();
            if let Some(by) = self.compare(i) {
                place = self.supposed(self.aside[i].number, by, at, &got.as_ref()?.pose, s.t).map(|by| (i, by));
            }
        }
        let Some((i, by)) = place else { return got };
        let mut got = got?;
        let before = self.aside[i].points.len();
        got.pose = Joined { part: 0, by }.pose(&got.pose);
        got.found.iter_mut().for_each(|f| f.i += before);
        got.left.iter_mut().for_each(|l| l.0 += before);
        got.found.extend(there.into_iter().flat_map(|g| g.found));
        self.join(i, by, true, out);
        if by_board {
            self.relay = None;
        }
        Some(got)
    }

    /// By what the points look like a part and the part `of` lie at `by`: a hint to look in the picture. Where that led to nothing
    /// for long, a second such finding is taken for true.
    fn supposed(&mut self, of: usize, by: Pose, at: V3, from: &Pose, t: f64) -> Option<Pose> {
        let since = self.hint.filter(|h| h.0 == of).map_or(t, |h| h.2);
        self.hint = Some((of, by, since));
        if t - since > HINT_S * self.opt.far { self.agreed(of, by, at, from, 2) } else { None }
    }

    /// The way goes on in the board's map: a part set aside before is laid on it once it is seen what they share. `here`: the
    /// camera's pose.
    fn gather(&mut self, s: &Scene, here: &Pose, out: &mut Out) {
        self.hint = self.hint.filter(|h| s.t - h.2 < 3.0 * HINT_S * self.opt.far);
        let about = self.about();
        // the same place in a part that lies at `by`
        let of_part = |by: &Pose| mat_t_vec(&by.r, sub(about, by.t));
        if let Some((of, by, held)) = self.left {
            self.left = Some((of, by, held + 1));
            if held + 1 >= HELD {
                self.left = None;
                if let Some(i) = self.aside.iter().position(|p| p.number == of) {
                    self.take(i, by, out);
                    self.relay = None;
                    return;
                }
            }
        }
        if let Some((of, by, _)) = self.hint
            && let Some(i) = self.aside.iter().position(|p| p.number == of)
        {
            // the pose in the part's own frame
            let own = Pose { r: mat_mul(&here.r, &by.r), t: here.to_cam(by.t) };
            if let Some(g) = self.check(s, i, &own)
                && let Some(by) = self.agreed(of, within(&g.pose, here), of_part(&by), here, 3)
            {
                return self.take(i, by, out);
            }
        }
        if self.keyframes.len() < self.compared + COMPARED {
            return;
        }
        self.compared = self.keyframes.len();
        let i = self.compared / COMPARED % self.aside.len();
        // the map in hand in the part, so that of the two the one that grows is drawn anew: the other way round
        if let Some(met) = self.compare(i) {
            let by = Pose { r: transpose(&met.r), t: scale(mat_t_vec(&met.r, met.t), -1.0) };
            if let Some(by) = self.supposed(self.aside[i].number, by, of_part(&by), here, s.t) {
                self.take(i, by, out);
            }
        }
    }

    /// The `i`-th part set aside is laid on the map in hand at `by`.
    fn take(&mut self, i: usize, by: Pose, out: &mut Out) {
        self.swap(i);
        self.join(i, by, false, out);
    }

    /// `board`: the pose and the motion where the board's pose is given to it; `blocked`: what it must not see.
    pub fn step(&mut self, f: Frame, board: Option<(Pose, Motion)>, blocked: Option<&Mask>) -> Out {
        let t0 = Instant::now();
        let mut out = Out { rms: f64::NAN, sure_mm: f64::NAN, expected_px: f64::NAN, ..Out::default() };
        self.twin.iter().for_each(Twin::begin);
        self.pose_of(f, board, blocked, &mut out);
        out.part = self.now.number;
        out.ms = t0.elapsed().as_secs_f64() * 1000.0;
        out
    }

    fn pose_of(&mut self, f: Frame, board: Option<(Pose, Motion)>, blocked: Option<&Mask>, out: &mut Out) {
        if board.is_none() && self.pose.is_none() && !self.opt.alone || (f.grey.w, f.grey.h) != (self.cam.w, self.cam.h) {
            return;
        }
        self.passed.clear();
        // a picture out of its turn tells nothing of the way
        if !f.t.is_finite() || self.pose.is_some() && f.t <= self.t {
            return;
        }
        let mut clear = self.valid.clone();
        if let Some(m) = blocked {
            clear.clear(m, RIM);
        }
        if let Some(m) = &f.stripe {
            clear.clear(m, STRIPE_RIM);
        }
        let pyr = Pyramid::of(f.grey);
        let s = Scene { pyr: &pyr, clear: &clear, readout: f.readout, t: f.t };
        let mut laser = f.laser;
        laser.retain(|l| l.px.iter().chain(&l.x).all(|v| v.is_finite()) && l.x[2] > 30.0);
        if self.opt.alone {
            laser = lines(laser, NEAREST_MM * self.opt.far, FARTHEST_MM * self.opt.far);
        }
        if !laser.is_empty() {
            self.lit = f.t;
        }
        if self.opt.alone {
            self.line = laser.len();
            self.shown = laser.iter().step_by(4).map(|l| (l.px, l.x[2])).collect();
        }
        if board.is_none() && self.pose.is_none() {
            return self.first(&s, &laser, out);
        }
        // in a part of its own the board's pose is none of its map: it tells where the part lies. Where that one does not know the
        // camera, the board's map goes on
        let (mut board, mut by_board) = if self.now.laid { (board, None) } else { (None, board) };
        if let Some((b, _)) = &by_board
            && (self.young || self.lost > 0)
            && let (Some(i), Some(p)) = (self.aside.iter().position(|p| p.laid), &self.pose)
        {
            let turn = self.gyro.as_ref().filter(|g| g.covers(self.t, f.t)).map_or(IDENTITY, |g| g.turn(self.t, f.t));
            self.back(i, &within(&Pose { r: ortho(&mat_mul(&turn, &p.r)), t: mat_vec(&turn, p.t) }, b));
            (board, by_board) = (by_board, None);
        }
        let (pose, motion, found) = if let Some((pose, motion)) = board {
            if self.pose.is_none() {
                (self.pose, self.t) = (Some(pose), f.t);
            } else {
                self.expect(f.t);
            }
            self.moved(&pose, f.t, &doubt(0.03, 0.15));
            let all: Vec<usize> = (0..self.points.len()).collect();
            let found = self.find(&s, &pose, &motion, &all, &doubt(0.25, 6.0), usize::MAX);
            (out.pose, out.how, out.points) = (Some(pose), How::Board, found.iter().filter(|f| f.ok).count());
            (pose, motion, found)
        } else {
            let known: Vec<usize> = (0..self.points.len()).filter(|&i| self.young || self.points[i].known(&self.opt)).collect();
            let mut got = self.track(&s, &known, out);
            if let Some(g) = &got {
                self.moved(&g.pose, f.t, &g.cov);
            }
            if !self.now.laid && !self.opt.alone {
                // few of those looked for may be there where the old and the new overlap: that is no harm, a pose in doubt is
                let sound = got.is_some() && out.sure_mm <= self.opt.lost_mm && out.points >= LAID_BY;
                got = self.lay(&s, got, sound, by_board.map(|b| b.0), out);
            }
            let new: Vec<usize> = (0..self.points.len()).filter(|&i| !self.young && !self.points[i].known(&self.opt)).collect();
            let Some(mut got) = got else {
                // the sensors carry it on, or the hand slows down
                if !self.carried {
                    self.speed = scale(self.speed, 0.8);
                }
                self.lost += 1;
                // the map it went back to did not hold
                self.left = None;
                if self.carried && self.lost <= self.opt.bridge {
                    self.bridge(&s, &new, out);
                }
                let over = if self.young { YOUNG_LOST } else { self.opt.anew };
                if (self.opt.anew > 0 || self.opt.alone && self.young) && self.lost >= over && f.t - self.lit < 0.5 && self.gyro.as_ref().is_some_and(|g| g.rate(f.t).is_some()) {
                    self.anew(&s, &laser, out);
                }
                return;
            };
            out.twin = self.twin().map(|t| t.points(got.pose.camera_position(), &got.found.iter().map(|f| (self.points[f.i].x, f.ok)).collect::<Vec<_>>()));
            self.mute = if self.told(out) { 0 } else { self.mute + 1 };
            let poor = self.poor(out);
            let doubted = poor || self.denied >= DOUBTED;
            self.worn = if poor { self.worn + 1 } else { self.worn.saturating_sub(1) };
            if self.opt.anew > 0 && self.worn >= POOR_LONG {
                return self.anew(&s, &laser, out);
            }
            if self.mute > 0 {
                self.left = None;
                // not a pose to give or to map from, but a better guess of where to look next than none
                return;
            }
            // the map learns by one in doubt all the same: it may be got over, and the map would starve
            if !self.young && !doubted {
                (out.pose, out.how) = (Some(got.pose), if self.now.laid { How::Map } else { How::Apart });
            }
            if (out.points as f64) < self.opt.learn * out.found as f64 {
                return;
            }
            // the points not known yet, from the pose found; in a picture that is kept also as many of the known ones again, those not
            // looked for the longest first. Of the rest one not found the last time may be behind something, and what is before it is new
            let mut more = new;
            if self.moved_on(&got.pose) {
                got.left.sort_by_key(|l| self.points[l.0].asked);
                more.extend(got.left.drain(..got.left.len().min(self.opt.best)).map(|l| l.0));
                self.passed = got.left.iter().filter(|l| self.points[l.0].missed == 0).map(|l| l.1).collect();
            }
            got.found.extend(self.find(&s, &got.pose, &got.motion, &more, &got.cov, usize::MAX));
            (got.pose, got.motion, got.found)
        };
        for f in &found {
            let p = &mut self.points[f.i];
            p.missed = if f.ok { 0 } else { p.missed + 1 };
            p.hit += 0.1 * (f.ok as usize as f64 - p.hit);
            if f.ok {
                p.told = f.w;
            }
            p.asked = self.keyframes.len();
        }
        let seen: Vec<Found> = found.into_iter().filter(|f| f.ok).collect();
        let mut deep: Vec<f64> = seen.iter().map(|f| pose.to_cam(self.points[f.i].x)[2]).collect();
        if deep.len() >= 8 {
            out.far_mm = *deep.select_nth_unstable_by(seen.len() / 2, f64::total_cmp).1;
        }
        // between two adjustments only the points still little seen are placed by the poses found
        let new: Vec<Found> = seen.iter().filter(|f| self.points[f.i].pics < 6).copied().collect();
        self.sight(&pose, &motion, &new);
        if !self.now.laid || self.opt.alone {
            self.sound(&laser, &pose, &motion);
        }
        let pose = self.keyframe(&s, &pose, &motion, &seen, board.is_some(), out);
        self.pose = Some(pose);
        if out.pose.is_some() {
            out.pose = self.pose;
        }
        if let Some(i) = self.inertia.as_mut().filter(|i| i.t() == Some(f.t)) {
            i.put(&pose);
        }
        self.tidy();
        self.light(&laser, &pose, &motion);
        if self.now.laid && board.is_none() && !self.aside.is_empty() {
            self.gather(&s, &pose, out);
        }
        if self.opt.alone && out.kept {
            out.size = self.size_told(if self.young { YOUNG_KEPT } else { ASKED });
            let lit = s.t - self.lit < 0.5;
            if self.young {
                self.fits = match out.size {
                    Some(k) if (k - 1.0).abs() > RIGHT => {
                        self.enlarge(1.0 / k);
                        Some(0)
                    }
                    Some(_) => Some(self.fits.unwrap_or(0) + 1),
                    None => self.fits.map(|_| 0),
                };
            } else {
                self.denied = match out.size {
                    Some(k) if (k - 1.0).abs() > WRONG => self.denied + 1,
                    Some(_) => 0,
                    // a doubt ends one way or the other
                    None if lit && self.denied >= DOUBTED => self.denied + 1,
                    None => self.denied.saturating_sub(1),
                };
            }
            // with no line a new one would not grow
            if self.opt.anew > 0 && self.denied >= DENIED && lit {
                (out.pose, out.how, out.size) = (None, How::Lost, None);
                return self.anew(&s, &laser, out);
            }
        }
        if self.young {
            let few = self.size().1 < GROWN || self.keyframes.iter().map(|k| k.deep.len()).sum::<usize>() < DEPTHS;
            self.young = few || self.opt.alone && self.fits < Some(FITS);
        }
        if self.young && self.keyframes.len() > YOUNG_KEPT {
            self.anew(&s, &laser, out);
        }
    }
}

struct Fit {
    pose: Pose,
    good: Vec<bool>,
    sure_mm: f64,
    by_picture: M<6, 6>,
}

/// Where the frame the camera is at `here` in lies in that it is at `there` in: `x_there = within.to_cam(x_here)`.
fn within(here: &Pose, there: &Pose) -> Pose {
    Pose { r: mat_mul(&transpose(&there.r), &here.r), t: mat_t_vec(&there.r, sub(here.t, there.t)) }
}

/// Of the points taken for the laser's line those that are: near enough and far enough, and in pieces of some length. A screen with green
/// on it has specks as green, which lie where the line would be seen a hand before the lens.
fn lines(mut laser: Vec<Lit>, nearest: f64, farthest: f64) -> Vec<Lit> {
    laser.retain(|l| l.x[2] > nearest && l.x[2] < farthest);
    let next = |a: &Lit, b: &Lit| (0..2).all(|k| (b.px[k] - a.px[k]).abs() < PIECE_PX.0);
    // it may run across the picture or down it, as the laser sits on the phone
    let mut along = |k: usize| -> Vec<Lit> {
        laser.sort_by(|a, b| a.px[k].total_cmp(&b.px[k]));
        laser.chunk_by(next).filter(|p| p[p.len() - 1].px[k] - p[0].px[k] > PIECE_PX.1).flatten().copied().collect()
    };
    let (across, down) = (along(0), along(1));
    if down.len() > across.len() { down } else { across }
}

fn clamped(px: V2, cam: &Camera) -> V2 {
    let c = |v: f64, n: usize| if v.is_nan() { 0.0 } else { v.clamp(0.0, n as f64 - 1.0) };
    [c(px[0], cam.w), c(px[1], cam.h)]
}

/// Each place's greatest of three by three.
fn widest(m: &[f32], side: usize) -> Vec<f32> {
    let row = |o: &mut [f32], a: &[f32]| o.iter_mut().zip(a).for_each(|(o, a)| *o = o.max(*a));
    let mut across = m.to_vec();
    for (o, a) in across.chunks_exact_mut(side).zip(m.chunks_exact(side)) {
        row(&mut o[1..], a);
        row(o, &a[1..]);
    }
    let mut out = across.clone();
    row(&mut out[side..], &across);
    row(&mut out, &across[side..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::tests::looking;
    use crate::inertia::Accelerometer;
    use scan_algo::geom::Intrinsics;

    const W: usize = 960;
    const H: usize = 720;
    const F: f64 = 729.0;

    fn camera() -> Camera {
        Camera::new(&Intrinsics { fx: F, fy: F, cx: 480.0, cy: 360.0, dist: [0.0; 5], width: W as f64, height: H as f64 }, W, H)
    }

    /// A flat scene of 1600 x 1600 mm, a pixel a mm, the board's zero at (600, 600).
    fn blots() -> Grey {
        let mut r = Rng(5);
        let coarse: Vec<f32> = (0..230 * 230).map(|_| r.within(0.0, 255.0) as f32).collect();
        let g = Grey { w: 230, h: 230, px: coarse.iter().map(|v| *v as u8).collect() };
        Grey { w: 1600, h: 1600, px: (0..1600 * 1600).map(|k| ((g.view().inside((k % 1600) as f32 / 7.1, (k / 1600) as f32 / 7.1) - 128.0) * 1.3 + 128.0).clamp(0.0, 255.0) as u8).collect() }
    }

    fn chequers() -> Grey {
        Grey { w: 1600, h: 1600, px: (0..1600 * 1600).map(|k| if (k % 1600 / 45 + k / 1600 / 45) % 2 == 0 { 190 } else { 60 }).collect() }
    }

    /// The picture at `t`, its rows read one after another in `readout` s.
    fn filmed(scene: &Grey, pose: &(dyn Fn(f64) -> Pose + Sync), t: f64, readout: f64) -> Frame {
        let mut px = vec![0u8; W * H];
        px.par_chunks_mut(W).enumerate().for_each(|(y, row)| {
            let p = pose(t + readout * ((y as f64 + 0.5) / H as f64 - 0.5));
            let c = p.camera_position();
            for (x, o) in row.iter_mut().enumerate() {
                let d = mat_t_vec(&p.r, [(x as f64 - 480.0) / F, (y as f64 - 360.0) / F, 1.0]);
                let k = -c[2] / d[2];
                *o = scene.view().at((c[0] + k * d[0] + 600.0) as f32, (c[1] + k * d[1] + 600.0) as f32).round() as u8;
            }
        });
        Frame { t, readout, grey: Grey { w: W, h: H, px }, stripe: None, laser: Vec::new() }
    }

    /// A hand's path.
    fn hand(t: f64) -> Pose {
        let s = |a: f64, f: f64, p: f64| a * (f * t + p).sin();
        let turn = [s(0.3, 1.3, 0.4) + s(0.04, 5.0, 1.0), s(0.3, 1.1, 2.2) + s(0.04, 4.3, 0.2), s(0.3, 0.9, 4.0)];
        let c = [150.0 + s(60.0, 1.7, 1.1) + s(7.0, 8.0, 0.3), 200.0 + s(60.0, 1.4, 3.0) + s(7.0, 7.0, 2.0), -320.0 + s(40.0, 1.2, 5.0)];
        looking(mat_mul(&rodrigues(turn), &rodrigues([0.35, 0.1, -0.2])), c)
    }

    const AXES: M3 = [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
    const LEVER: V3 = [-5.0, 22.0, -3.0];

    /// The camera's turning (rad/s, its axes) and its lens's speed (mm/s, the board's).
    fn moving(t: f64) -> (V3, V3) {
        let h = 1e-3;
        let (a, b) = (hand(t - h), hand(t + h));
        (scale(log(&mat_mul(&b.r, &transpose(&a.r))), -0.5 / h), scale(sub(b.camera_position(), a.camera_position()), 0.5 / h))
    }

    /// What a sensor says at a time where it is broken: the same as before, or nothing.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Broken {
        Not,
        Hangs(f64, f64),
        Silent(f64, f64),
    }

    fn tracker(acc: Broken, gyr: Broken, until: f64) -> Tracker {
        knocked(acc, gyr, until, None, 0.0)
    }

    /// `knock`: when a few samples of the accelerometer are wrong, and by how much, mm/s2; `bias`: what the gyroscope tells while
    /// nothing turns, deg/s.
    fn knocked(acc: Broken, gyr: Broken, until: f64, knock: Option<(f64, f64)>, bias: f64) -> Tracker {
        let (mut g, mut a) = (Gyro::new(AXES, 0.0, [0.0; 3]), Accelerometer::new(AXES, LEVER, 0.004));
        let place = |t: f64| add(hand(t).camera_position(), mat_t_vec(&hand(t).r, LEVER));
        let h = 1e-3;
        let mut last = [[0.0; 3]; 2];
        for i in 0..(until * 208.0) as usize {
            let t = i as f64 / 208.0;
            let w = add(mat_t_vec(&AXES, moving(t).0), [bias.to_radians() / 3f64.sqrt(); 3]);
            let push = scale(sub(add(place(t + h), place(t - h)), scale(place(t), 2.0)), 1.0 / (h * h));
            let mut f = mat_t_vec(&AXES, add(mat_vec(&hand(t).r, sub(push, [0.0, 0.0, 9810.0])), [120.0, -80.0, 60.0]));
            if let Some((_, by)) = knock.filter(|(at, _)| t > *at && t < at + 0.015) {
                f[0] += by;
            }
            for (k, (how, v)) in [(gyr, w), (acc, f)].into_iter().enumerate() {
                match how {
                    Broken::Silent(from, to) if t > from && t < to => continue,
                    Broken::Hangs(from, to) if t > from && t < to => {}
                    _ => last[k] = v,
                }
                if k == 0 { g.push(t, last[0]) } else { a.push(t + 0.004, last[1]) }
            }
        }
        Tracker::new(camera(), Some(g), Some(Inertia::new(a)), Options::default())
    }

    /// The board's poses from 1 to 4 s, then none: (t, how far off what is told is, how far what is believed), mm.
    fn follow(mut k: Tracker, until: f64, readout: f64, spoil: impl Fn(&mut Frame, f64)) -> Vec<(f64, Option<f64>, f64)> {
        let scene = blots();
        let mut o = Vec::new();
        for i in 0..((until - 1.0) * 30.0) as usize {
            let t = 1.0 + i as f64 / 30.0;
            let mut f = filmed(&scene, &hand, t, readout);
            spoil(&mut f, t);
            let (truth, (w, v)) = (hand(t), moving(t));
            let motion = Motion { w, v: mat_vec(&truth.r, v), readout };
            let got = k.step(f, (t < 4.0).then_some((truth, motion)), None);
            let off = |p: &Pose| crate::board::off(p, &truth, 360.0, 450.0);
            if t >= 4.0 {
                o.push((t, got.pose.as_ref().map(off), off(&k.believed().unwrap())));
            }
        }
        o
    }

    fn worst(o: &[(f64, Option<f64>, f64)]) -> f64 {
        o.iter().filter_map(|r| r.1).fold(0.0, f64::max)
    }

    #[test]
    fn the_pose_is_kept_without_the_board_and_when_a_sensor_stops_or_hangs() {
        use Broken::*;
        for (acc, gyr, readout) in [(Not, Not, 0.0), (Not, Not, 0.03), (Hangs(5.0, 99.0), Not, 0.0), (Silent(5.0, 99.0), Not, 0.0), (Not, Hangs(5.0, 5.5), 0.0), (Hangs(5.0, 5.5), Hangs(5.0, 5.5), 0.0)] {
            let o = follow(tracker(acc, gyr, 7.5), 6.5, readout, |_, _| {});
            let none: Vec<f64> = o.iter().filter(|r| r.1.is_none()).map(|r| r.0).collect();
            assert!(none.is_empty() && worst(&o) < 0.8, "{:.2} mm; none at {none:.2?}; {acc:?} {gyr:?} {readout}", worst(&o));
        }
    }

    #[test]
    fn a_gyroscope_silent_through_a_rolling_shutter_costs_millimetres_and_only_then() {
        let o = follow(tracker(Broken::Not, Broken::Silent(5.0, 5.5), 8.0), 7.0, 0.03, |_, _| {});
        // as the sensors come back a frame may be refused: what they expect is still by the last bent pose
        assert!(o.iter().filter(|r| r.1.is_none()).count() <= 1 && worst(&o) < 8.0, "{:.2}", worst(&o));
        let after: Vec<_> = o.into_iter().filter(|r| r.0 > 5.7).collect();
        assert!(after.iter().all(|r| r.1.is_some()) && worst(&after) < 1.0, "{:.2?}", after);
    }

    #[test]
    fn no_pose_is_told_in_the_dark_and_it_is_back_at_once() {
        for readout in [0.0, 0.03] {
            let o = follow(tracker(Broken::Not, Broken::Not, 8.0), 7.2, readout, |f, t| {
                if (5.0..6.0).contains(&t) {
                    f.grey.px.fill(90);
                }
            });
            assert!(o.iter().filter(|r| (5.0..6.0).contains(&r.0)).all(|r| r.1.is_none()), "{o:?}");
            assert!(o.iter().filter(|r| r.0 < 5.0 || r.0 > 6.1).all(|r| r.1.is_some()), "{o:?}");
            assert!(worst(&o) < 0.9, "{:.2}", worst(&o));
        }
    }

    /// While somebody else is about to say where the camera is: a way that is lost is not searched for, one that is not is followed as ever, and with the
    /// next frame that is searched it is back.
    #[test]
    fn a_picture_is_not_searched_where_that_is_not_wanted() {
        let scene = blots();
        let mut k = tracker(Broken::Not, Broken::Not, 8.0);
        let look = |k: &mut Tracker, i: usize, dark: bool| {
            let t = 1.0 + i as f64 / 30.0;
            let mut f = filmed(&scene, &hand, t, 0.0);
            if dark {
                f.grey.px.fill(90);
            }
            k.step(f, (t < 4.0).then_some((hand(t), STILL)), None)
        };
        (0..100).for_each(|i| drop(look(&mut k, i, false)));
        k.opt.search = false;
        assert!((100..110).all(|i| look(&mut k, i, false).pose.is_some()), "it is not lost, and needs no search");
        (110..140).for_each(|i| drop(look(&mut k, i, true)));
        // the sensors do not know any more where it is
        assert!(k.lost > k.opt.adrift);
        let o: Vec<Out> = (140..145).map(|i| look(&mut k, i, false)).collect();
        assert!(o.iter().all(|o| o.pose.is_none() && (o.wide, o.looked) == (0, 0)), "{:?}", o.iter().map(|o| (o.how, o.wide, o.looked)).collect::<Vec<_>>());
        k.opt.search = true;
        let o: Vec<Out> = (145..150).map(|i| look(&mut k, i, false)).collect();
        assert!(o[0].wide > 0 && o[4].pose.is_some(), "{:?}", o.iter().map(|o| (o.how, o.wide)).collect::<Vec<_>>());
    }

    /// A pause: the phone is laid aside for half a minute and sees nothing. What the accelerometer sums up over it is metres a second.
    #[test]
    fn it_is_back_after_half_a_minute_in_the_dark() {
        for (bias, readout) in [(0.05, 0.0), (0.05, 0.03), (0.09, 0.0)] {
            let o = follow(knocked(Broken::Not, Broken::Not, 38.0, None, bias), 37.0, readout, |f, t| {
                if (5.0..35.0).contains(&t) {
                    f.grey.px.fill(90);
                }
            });
            let after: Vec<_> = o.into_iter().filter(|r| r.0 > 36.0).collect();
            assert!(after.iter().all(|r| r.1.is_some()) && worst(&after) < 0.9, "{bias} {readout}: {after:.1?}");
        }
    }

    /// As a quick turn to a wall it never saw: from one picture to the next nothing it knows is left.
    /// Three seconds of dark with a gyroscope that strays, then another camera's word on where this one is, `aside` mm wrong: how many
    /// frames until a pose is told, and how far off the worst of them is.
    fn helped(aside: Option<f64>) -> (Option<usize>, f64) {
        let mut k = knocked(Broken::Not, Broken::Not, 9.0, None, 0.9);
        let (scene, mut dark, mut back, mut worst) = (blots(), 0, None, 0f64);
        for i in 0..240 {
            let t = 1.0 + i as f64 / 30.0;
            let mut f = filmed(&scene, &hand, t, 0.0);
            if (5.0..8.0).contains(&t) {
                f.grey.px.fill(90);
            }
            if let Some(mm) = aside.filter(|_| t >= 8.0 && k.lost > 0) {
                let p = hand(t - 1.0 / 30.0);
                k.guess(&Pose { r: mat_mul(&rodrigues([0.0, 0.002, 0.0]), &p.r), t: add(p.t, [mm, 0.0, 0.0]) }, 1.0);
            }
            let truth = hand(t);
            let got = k.step(f, (t < 4.0).then_some((truth, STILL)), None);
            if t < 8.0 {
                dark = i;
            } else if let Some(p) = &got.pose {
                back.get_or_insert(i - dark - 1);
                worst = worst.max(crate::board::off(p, &truth, 360.0, 450.0));
            }
        }
        (back, worst)
    }

    #[test]
    fn another_cameras_word_brings_a_lost_way_back_at_once_and_a_wrong_one_does_no_harm() {
        let (alone, _) = helped(None);
        let (told, worst) = helped(Some(1.5));
        assert!(told.is_some_and(|n| n <= 1) && worst < 1.2, "{told:?} {worst:.2}");
        assert!(alone.is_none_or(|n| n > 3), "it finds back as soon by itself: {alone:?}");
        // where it is not, nothing is found, or the true place is
        let (_, worst) = helped(Some(60.0));
        assert!(worst < 1.2, "{worst:.2}");
    }

    #[test]
    fn a_way_that_is_not_lost_takes_nobodys_word() {
        let (mut k, p) = learnt(&blots());
        let believed = k.believed();
        k.guess(&Pose { r: p.r, t: add(p.t, [50.0, 0.0, 0.0]) }, 1.0);
        assert_eq!(k.believed().map(|p| p.t), believed.map(|p| p.t));
    }

    #[test]
    fn a_place_never_seen_is_mapped_from_where_the_sensors_put_it() {
        let (seen, turned) = (blots(), Grey { px: blots().px.into_iter().rev().collect(), ..blots() });
        assert!(seen.px != turned.px);
        for bridge in [0, 60] {
            let mut k = tracker(Broken::Not, Broken::Not, 9.0);
            (k.opt.bridge, k.opt.adrift) = (bridge, 60);
            // what it knew is still looked for behind the new
            (k.opt.seen, k.opt.tell, k.opt.tell_seen) = (0.02, 30, 0.1);
            let o = follow(k, 8.0, 0.0, |f, t| {
                if t > 5.0 {
                    f.grey = filmed(&turned, &hand, t, 0.0).grey;
                }
            });
            let after: Vec<_> = o.into_iter().filter(|r| r.0 > 6.5).collect();
            let none = after.iter().filter(|r| r.1.is_none()).count();
            assert!(if bridge == 0 { none == after.len() } else { none == 0 && worst(&after) < 12.0 }, "{bridge}: {after:.1?}");
        }
    }

    #[test]
    fn a_knock_just_before_the_board_goes_is_got_over() {
        // to the end of what the sensor can say, eight times gravity. By a flash: through a rolling shutter it may be lost for seconds
        for by in [2e4, 5e4, 7.8e4] {
            let o = follow(knocked(Broken::Not, Broken::Not, 8.0, Some((3.8, by)), 0.0), 7.0, 0.0, |_, _| {});
            assert!(o.iter().filter(|r| r.1.is_none()).count() < 3 && worst(&o) < 0.9, "{by:e}: {:.2} {:?}", worst(&o), o.iter().filter(|r| r.1.is_none()).map(|r| r.0).collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_picture_out_of_its_turn_changes_nothing() {
        let run = |odd: Option<f64>| {
            let (mut k, scene) = (tracker(Broken::Not, Broken::Not, 4.0), blots());
            for i in 0..45 {
                let t = 1.0 + i as f64 / 30.0;
                let o = k.step(filmed(&scene, &hand, t, 0.0), (i < 40).then_some((hand(t), STILL)), None);
                assert!(o.pose.is_some());
                if let Some(back) = odd {
                    let f = Frame { t: t - back, ..filmed(&scene, &hand, t, 0.0) };
                    assert!(k.step(f, (i < 40).then_some((hand(t), STILL)), None).pose.is_none());
                }
            }
            k.believed().unwrap()
        };
        let plain = run(None);
        for back in [0.0, 0.01, 0.5, f64::NAN] {
            let p = run(Some(back));
            assert_eq!((p.r, p.t), (plain.r, plain.t), "{back}");
        }
    }

    #[test]
    fn a_picture_shown_again_is_not_believed() {
        let kept = std::cell::RefCell::new(Vec::new());
        let o = follow(tracker(Broken::Not, Broken::Not, 8.0), 6.6, 0.0, |f, t| {
            if (5.0..5.5).contains(&t) {
                let mut k = kept.borrow_mut();
                if k.is_empty() {
                    *k = f.grey.px.clone();
                }
                f.grey.px.clone_from(&k);
            }
        });
        assert!(o.iter().filter(|r| r.0 >= 5.2 && r.0 < 5.5).all(|r| r.1.is_none()) && worst(&o) < 3.0, "{o:?}");
        assert!(o.iter().filter(|r| r.0 > 5.6).all(|r| r.1.is_some() && r.2 < 0.7), "{o:?}");
    }

    /// The flat scene, and a screen that stands before the left of it.
    #[derive(Debug)]
    struct Screened;

    const SCREEN: (f64, f64) = (100.0, -170.0);

    impl Screened {
        /// How far along `ray` the screen is, and the scene.
        fn far(eye: V3, ray: V3) -> (Option<f64>, f64) {
            let at = |z: f64| (z - eye[2]) / ray[2];
            let k = at(SCREEN.1);
            (Some(k).filter(|k| *k > 0.0 && eye[0] + k * ray[0] < SCREEN.0), at(0.0))
        }
    }

    impl twin::Sight for Screened {
        fn look(&self, eye: V3, rays: &[V3], seen: &mut Vec<Option<twin::Surface>>) {
            seen.clear();
            seen.extend(rays.iter().map(|r| {
                let (screen, scene) = Screened::far(eye, *r);
                Some(twin::Surface { far: screen.unwrap_or(scene), normal: [0.0, 0.0, -1.0], of: screen.is_some() as u32 })
            }));
        }
    }

    /// Once the board gives no poses a screen stands before a part of the scene. Its twin knows it: asked only, it changes no bit of any
    /// pose; helping, it spares the tracker what is behind the screen.
    #[test]
    fn a_twin_says_what_is_hidden_and_changes_nothing_unless_it_is_to_help() {
        let went = |helps: Option<bool>| {
            let mut k = tracker(Broken::Not, Broken::Not, 6.0);
            k.twin = helps.map(|h| Twin::new(Arc::new(Screened), h));
            let scene = blots();
            (0..150)
                .map(|i| {
                    let t = 1.0 + i as f64 / 30.0;
                    let mut f = filmed(&scene, &hand, t, 0.0);
                    if t >= 4.0 {
                        let (p, c) = (hand(t), hand(t).camera_position());
                        for (i, o) in f.grey.px.iter_mut().enumerate() {
                            let d = mat_t_vec(&p.r, [((i % W) as f64 - 480.0) / F, ((i / W) as f64 - 360.0) / F, 1.0]);
                            if Screened::far(c, d).0.is_some() {
                                *o = 90;
                            }
                        }
                    }
                    let (w, v) = moving(t);
                    let o = k.step(f, (t < 4.0).then_some((hand(t), Motion { w, v: mat_vec(&hand(t).r, v), readout: 0.0 })), None);
                    (t, o)
                })
                .filter(|(t, _)| *t >= 4.0)
                .collect::<Vec<_>>()
        };
        let (none, asked, helped) = (went(None), went(Some(false)), went(Some(true)));
        let bits = |o: &Out| (o.pose.map(|p| p.r.as_flattened().iter().chain(&p.t).map(|v| v.to_bits()).collect::<Vec<_>>()), o.points, o.looked, o.found, o.rms.to_bits());
        let (mut hidden, mut told) = (0, 0);
        for ((t, a), ((_, b), (_, c))) in none.iter().zip(asked.iter().zip(&helped)) {
            assert_eq!(bits(a), bits(b), "{t}");
            assert!(a.twin.is_none());
            let (Some(b), Some(h)) = (b.twin, c.twin) else { continue };
            assert!(b.left_out + 20 >= b.hidden && b.looked == a.looked && b.not_found == a.looked - a.found && b.hidden_found * 20 <= b.hidden && b.before * 20 <= b.looked, "{t} {b:?}");
            // what it did not look for is what is hidden by the pose expected
            assert!(h.hidden * 10 <= h.left_out.max(20), "{t} {h:?}");
            for p in [a, c].iter().filter_map(|o| o.pose.as_ref()) {
                assert!(crate::board::off(p, &hand(*t), 360.0, 450.0) < 1.0, "{t} {a:?} {c:?}");
                told += 1;
            }
            hidden += b.hidden;
        }
        let looked = |o: &[(f64, Out)]| o.iter().map(|o| o.1.looked).sum::<usize>();
        assert!(told > 100, "{told} of 120");
        assert!(hidden > 1000 && looked(&helped) + hidden / 2 < looked(&none), "{hidden} {} {}", looked(&helped), looked(&none));
    }

    /// A tracker that has learnt a scene, and where its camera is in the end.
    fn learnt(scene: &Grey) -> (Tracker, Pose) {
        let mut k = Tracker::new(camera(), None, None, Options::default());
        let at = |i: usize| looking(rodrigues([0.3, 0.0, 0.0]), [100.0 + 3.0 * i as f64, 200.0, -420.0]);
        for i in 0..60 {
            let p = at(i);
            k.step(filmed(scene, &|_| p, i as f64 / 30.0, 0.0), Some((p, STILL)), None);
        }
        (k, at(59))
    }

    /// Learnt a scene, given the place `off` mm aside of the true one: what `alone` makes of it, and how far that is from the truth.
    fn aside(scene: &Grey, off: f64) -> Option<f64> {
        let (k, truth) = learnt(scene);
        let pyr = Pyramid::of(filmed(scene, &|_| truth, 0.0, 0.0).grey);
        let clear = k.valid.clone();
        let s = Scene { pyr: &pyr, clear: &clear, readout: 0.0, t: 2.0 };
        let known: Vec<usize> = (0..k.points.len()).filter(|i| k.points[*i].known(&k.opt)).collect();
        assert!(known.len() > 100, "{}", known.len());
        let cov = mat::diag([1e-6, 1e-6, 1e-6, 900.0, 900.0, 900.0]);
        let start = Pose { r: truth.r, t: sub(truth.t, mat_vec(&truth.r, [off, 0.0, 0.0])) };
        let mut out = Out::default();
        let got = k.settle(&s, &known, &start, &cov, &mut out, true).expect("a place found");
        assert!((norm(sub(got.pose.t, truth.t)) - off).abs() < 2.0);
        k.alone(&s, &known, got, &cov, &mut out).map(|g| norm(sub(g.pose.t, truth.t)))
    }

    /// A pose found that is turned otherwise than the gyroscope says: the one that more points agree with is taken, be it that one or
    /// the gyroscope's.
    #[test]
    fn a_pose_turned_to_suit_a_few_points_gives_way_to_the_gyroscopes_and_a_good_one_does_not() {
        let (k, truth) = learnt(&blots());
        let pyr = Pyramid::of(filmed(&blots(), &|_| truth, 0.0, 0.0).grey);
        let s = Scene { pyr: &pyr, clear: &k.valid, readout: 0.0, t: 2.0 };
        let known: Vec<usize> = (0..k.points.len()).filter(|i| k.points[*i].known(&k.opt)).collect();
        let (rough, turn) = (doubt(1.5, COARSE_MM), Some(0.12f64.to_radians()));
        let mut all = Out::default();
        let right = k.settle(&s, &known, &truth, &rough, &mut all, true).expect("the place itself");
        let middle = k.about();
        // about what is seen by so much, and 5 mm along
        let wrong = |deg: f64| {
            let r = mat_mul(&rodrigues([0.0, deg.to_radians(), 0.0]), &truth.r);
            Pose { r, t: add(sub(truth.to_cam(middle), mat_vec(&r, middle)), [5.0, 0.0, 0.0]) }
        };
        let off = |g: &Settled| crate::board::off(&g.pose, &truth, 360.0, 450.0);
        // a third of the points agree with a pose 0.9 degrees off
        let mut out = Out { points: all.looked / 3, ..all.clone() };
        let bad = Settled { pose: wrong(0.9), ..right.clone() };
        assert!(off(&bad) > 4.0);
        let got = k.upright(&s, &known, &truth, bad.clone(), &rough, true, turn, &mut out);
        assert!(off(&got) < 0.5 && out.points > all.looked / 2, "{:.2} mm, {} of {}", off(&got), out.points, out.looked);
        // the gyroscope is as far off, and the picture right
        let mut out = all.clone();
        let got = k.upright(&s, &known, &wrong(0.9), right.clone(), &rough, true, turn, &mut out);
        assert!((got.pose.r, got.pose.t) == (right.pose.r, right.pose.t) && out.points == all.points, "{:.2} mm", off(&got));
        // it did not tell of all the time: what was found stands
        let mut out = Out { points: all.looked / 3, ..all.clone() };
        assert!(off(&k.upright(&s, &known, &truth, bad, &rough, true, None, &mut out)) > 4.0);
    }

    #[test]
    fn a_place_is_taken_only_when_no_other_looks_the_same() {
        // a print's next square looks the same; a scene that does not repeat is itself in one place only
        assert_eq!(aside(&chequers(), 0.0), None);
        let plain = blots();
        assert!(aside(&plain, 0.0).is_some_and(|d| d < 1.0));
        // things that do not repeat stand on the print: of two places the right one is taken, though the other was found first
        let (mut scene, mut r) = (chequers(), Rng(1));
        for _ in 0..100 {
            let (x, y) = (45 * r.below(34), 45 * r.below(34));
            for j in y..y + 45 {
                scene.px[j * 1600 + x..][..45].copy_from_slice(&plain.px[j * 1600 + x..][..45]);
            }
        }
        assert!(aside(&scene, 90.0).is_some_and(|d| d < 1.0));
    }

    /// The laser's line across the picture, on the plane the scene is, through a shutter that rolls for `readout`.
    fn line(t: f64, readout: f64) -> Vec<Lit> {
        let p = hand(t + readout * (420.5 / H as f64 - 0.5));
        let c = p.camera_position();
        (0..W / 2)
            .map(|i| {
                let px = [2.0 * i as f64, 420.0];
                let d = [(px[0] - 480.0) / F, (px[1] - 360.0) / F, 1.0];
                Lit { px, x: scale(d, -c[2] / mat_t_vec(&p.r, d)[2]) }
            })
            .collect()
    }

    /// A scene, and what is left of it with one half blank or the other.
    fn halves() -> [Grey; 3] {
        let all = blots();
        let only = |keep: &dyn Fn(usize) -> bool| Grey { px: all.px.iter().enumerate().map(|(k, v)| if keep(k % 1600) { *v } else { 90 }).collect(), w: all.w, h: all.h };
        let (left, right) = (only(&|x| x < 740), only(&|x| x >= 740));
        [all, left, right]
    }

    /// The way comes back to the board's map before the part it left was laid: that is laid later, by what both know, and its poses
    /// are told then.
    #[test]
    fn a_part_left_behind_is_laid_once_the_map_knows_what_it_saw() {
        let [all, left, right] = halves();
        let mut k = tracker(Broken::Not, Broken::Not, 16.0);
        k.opt.anew = 10;
        let (mut told, mut joined): (Vec<(f64, usize, Pose)>, Vec<Joined>) = Default::default();
        for i in 0..420 {
            let t = 1.0 + i as f64 / 30.0;
            let mut f = filmed(if t < 4.5 || t > 8.0 && t < 9.5 { &left } else if t < 8.0 { &right } else { &all }, &hand, t, 0.0);
            if i % 2 == 0 {
                f.laser = line(t, 0.0);
            }
            if t < 9.5 {
                // what the sensors told of its place as it was left is long forgotten
                (k.hint, k.left) = (None, None);
            } else {
                // the half it knows would be enough for it, and nothing new be taken in
                k.opt.points = 700;
            }
            let o = k.step(f, (t < 4.0).then_some((hand(t), STILL)), None);
            if let (How::Apart, Some(p)) = (o.how, o.pose) {
                told.push((t, o.part, p));
            }
            assert!(o.joined.is_empty() || t > 9.5, "{t}");
            joined.extend(o.joined);
            if !joined.is_empty() {
                break;
            }
        }
        assert!(joined.len() == 1 && !k.apart(), "{joined:?}");
        let off: Vec<f64> = told.iter().filter(|p| p.1 == joined[0].part).map(|p| crate::board::off(&joined[0].pose(&p.2), &hand(p.0), 360.0, 450.0)).collect();
        assert!(off.len() > 30 && off.iter().all(|o| *o < 3.0), "{off:.2?}");
    }

    /// The laser goes out as a part begins: it has no size and tells no pose, and does not grow for ever.
    #[test]
    fn a_part_without_the_laser_is_begun_again() {
        let [_, left, right] = halves();
        let mut k = tracker(Broken::Not, Broken::Not, 17.0);
        k.opt.anew = 10;
        let mut begun = Vec::new();
        for i in 0..450 {
            let t = 1.0 + i as f64 / 30.0;
            let mut f = filmed(if t < 4.5 { &left } else { &right }, &hand, t, 0.0);
            if t < 4.9 {
                f.laser = line(t, 0.0);
            }
            let o = k.step(f, (t < 4.0).then_some((hand(t), STILL)), None);
            assert!(t < 5.0 || o.pose.is_none() && k.keyframes.len() <= YOUNG_KEPT, "{t}: {:?}, {} kept", o.how, k.keyframes.len());
            begun.push(o.part);
        }
        begun.dedup();
        assert!(begun.len() > 2, "{begun:?}");
    }

    /// The part of the scene the map knows goes out of sight for good, or comes back, or the board is seen: each in turn.
    #[test]
    fn a_new_part_is_begun_where_nothing_is_known_and_laid_where_both_are_seen() {
        let [all, left, right] = halves();
        for (back, board, readout) in [(false, false, 0.0), (true, false, 0.0), (false, true, 0.0), (true, false, 0.03), (false, true, 0.03)] {
            let mut k = tracker(Broken::Not, Broken::Not, 11.0);
            k.opt.anew = 10;
            let (mut told, mut joined, mut own): (Vec<(f64, usize, Pose)>, Vec<Joined>, usize) = Default::default();
            let mut late = Vec::new();
            for i in 0..270 {
                let t = 1.0 + i as f64 / 30.0;
                let scene = if t < 4.5 { &left } else if t > 7.5 && back { &all } else { &right };
                let mut f = filmed(scene, &hand, t, readout);
                if i % 2 == 0 {
                    f.laser = line(t, readout);
                }
                let seen = t < 4.0 || board && t > 7.5 && k.apart();
                let (truth, (w, v)) = (hand(t), moving(t));
                let o = k.step(f, seen.then_some((truth, Motion { w, v: mat_vec(&truth.r, v), readout })), None);
                match (o.how, o.pose) {
                    (How::Apart, Some(p)) => {
                        own += 1;
                        told.push((t, o.part, p));
                    }
                    (How::Map, Some(p)) if t > 7.5 => late.push(crate::board::off(&p, &hand(t), 360.0, 450.0)),
                    _ => {}
                }
                joined.extend(o.joined);
            }
            assert!(own > 65, "{own} told in a part of its own; {back} {board} {readout}");
            if !back && !board {
                assert!(joined.is_empty() && k.apart());
                continue;
            }
            assert!(joined.len() == 1 && !k.apart(), "{joined:?}");
            let off: Vec<f64> = told.iter().filter(|p| p.1 == joined[0].part).map(|p| crate::board::off(&joined[0].pose(&p.2), &hand(p.0), 360.0, 450.0)).collect();
            let worst = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
            assert!(off.len() > 40 && worst(&off) < 1.2, "{:.2} of {}", worst(&off), off.len());
            assert!(late.len() > 30 && worst(&late) < 0.5, "{:.2} of {}", worst(&late), late.len());
        }
    }

    /// A tracker with no board, of a table's lengths.
    fn alone(until: f64) -> Tracker {
        let mut k = tracker(Broken::Not, Broken::Not, until);
        (k.opt.alone, k.opt.anew) = (true, 10);
        k
    }

    /// How many times as far apart the camera's places are as they were, and how far off it is once laid on where it was by its first pose.
    fn against_truth(told: &[(f64, Pose)]) -> (f64, f64) {
        let by = within(&told[0].1, &hand(told[0].0));
        let (mut size, mut off) = (Vec::new(), 0f64);
        let place = |p: &Pose| p.camera_position();
        for (t, p) in told {
            let (a, b) = (norm(sub(place(p), place(&told[0].1))), norm(sub(place(&hand(*t)), place(&hand(told[0].0)))));
            if b > 40.0 {
                size.push(a / b);
            }
            off = off.max(norm(sub(by.to_cam(place(p)), place(&hand(*t)))));
        }
        (median(&mut size), off)
    }

    #[test]
    fn with_no_board_the_map_begins_by_itself_and_is_as_large_as_the_laser_says() {
        let scene = blots();
        for by in [1.0, 1.25] {
            let mut k = alone(6.5);
            let mut told = Vec::new();
            for i in 0..150 {
                let t = 1.0 + i as f64 / 30.0;
                let mut f = filmed(&scene, &hand, t, 0.0);
                f.laser = line(t, 0.0).into_iter().map(|l| Lit { x: scale(l.x, by), ..l }).collect();
                let o = k.step(f, None, None);
                assert!(o.pose.is_some() == (o.how == How::Map) && o.how != How::Apart, "{:?}", o.how);
                told.extend(o.pose.map(|p| (t, p)));
                assert!(i > 1 || k.growing().is_some());
            }
            assert!(told[0].0 < 2.5 && told.len() > 100, "from {:.2} s on, {} told", told[0].0, told.len());
            assert!(k.growing().is_none());
            let (size, off) = against_truth(&told);
            assert!((size / by - 1.0).abs() < 0.01, "{size:.3} for {by}");
            assert!(by != 1.0 || off < 4.0, "{off:.1} mm");
            // it begins as level as a moving hand can be told to be, and knows better after some seconds
            let (t, last) = told[told.len() - 1];
            let turned = |v: V3| dot(mat_vec(&last.r, v), mat_vec(&hand(t).r, [0.0, 0.0, 1.0])).clamp(-1.0, 1.0).acos().to_degrees();
            let (begun, now) = (turned([0.0, 0.0, 1.0]), turned(k.down().unwrap()));
            assert!(begun < 7.0 && now < 1.5, "{begun:.1}, {now:.1} deg");
        }
    }

    /// Of a camera that turns where it stands nothing tells how deep the things beside the line are.
    #[test]
    fn a_map_is_not_begun_by_turning() {
        let scene = blots();
        let still = |t: f64| looking(mat_mul(&rodrigues([0.1 * (1.3 * t).sin(), 0.1 * (1.1 * t).sin(), 0.0]), &hand(1.0).r), hand(1.0).camera_position());
        let (mut g, mut a) = (Gyro::new(AXES, 0.0, [0.0; 3]), Accelerometer::new(AXES, LEVER, 0.0));
        for i in 0..700 {
            let (t, h) = (i as f64 / 208.0, 1e-3);
            g.push(t, mat_t_vec(&AXES, scale(log(&mat_mul(&still(t + h).r, &transpose(&still(t - h).r))), -0.5 / h)));
            a.push(t, mat_t_vec(&AXES, mat_vec(&still(t).r, [0.0, 0.0, -9810.0])));
        }
        let mut k = Tracker::new(camera(), Some(g), Some(Inertia::new(a)), Options { alone: true, anew: 10, ..Options::default() });
        assert!(k.step(filmed(&scene, &still, 0.9, 0.0), None, None).pose.is_none() && k.believed().is_none(), "with no line nothing begins");
        for i in 0..60 {
            let t = 1.0 + i as f64 / 30.0;
            let mut f = filmed(&scene, &still, t, 0.0);
            let (p, c) = (still(t), still(t).camera_position());
            f.laser = (0..W / 2).map(|i| [2.0 * i as f64, 420.0]).map(|px| ([(px[0] - 480.0) / F, (px[1] - 360.0) / F, 1.0], px)).map(|(d, px)| Lit { px, x: scale(d, -c[2] / mat_t_vec(&p.r, d)[2]) }).collect();
            assert!(k.step(f, None, None).pose.is_none(), "{t}");
        }
        let g = k.growing().unwrap();
        assert!(g.points >= g.points_needed && g.depths >= g.depths_needed && g.aside_mm < g.aside_needed_mm, "{g:?}");
    }

    /// The line of the laser at `t`, as deep as `by` times what is there, and only the piece of it from `from` to `to`, px.
    fn lit(t: f64, by: f64, (from, to): (f64, f64)) -> Vec<Lit> {
        line(t, 0.0).into_iter().filter(|l| l.px[0] >= from && l.px[0] <= to).map(|l| Lit { x: scale(l.x, by), ..l }).collect()
    }

    /// A short piece of the line that lies on something before what the few points about it are on is no word about the map.
    #[test]
    fn a_shelf_before_the_wall_denies_no_map() {
        let scene = blots();
        let mut k = alone(7.0);
        for i in 0..165 {
            let t = 1.0 + i as f64 / 30.0;
            let mut f = filmed(&scene, &hand, t, 0.0);
            f.laser = if t < 3.5 { lit(t, 1.0, (0.0, W as f64)) } else { lit(t, 0.8, (440.0, 510.0)) };
            let o = k.step(f, None, None);
            assert!(o.part == 0 && (t < 3.0 || o.pose.is_some()), "{t}: {:?}", o.size);
        }
    }

    /// The points that were lit are as deep as the line was there in every map, right or not, for the laser has put them there. Whether the map is
    /// as large as that is told by the camera's shift.
    #[test]
    fn the_shift_of_the_camera_tells_a_map_of_another_size() {
        let scene = blots();
        let mut k = alone(5.0);
        for i in 0..105 {
            let t = 1.0 + i as f64 / 30.0;
            let mut f = filmed(&scene, &hand, t, 0.0);
            f.laser = line(t, 0.0);
            k.step(f, None, None);
        }
        assert!(k.growing().is_none());
        let right = k.size_told(ASKED).unwrap();
        assert!((right - 1.0).abs() < 0.01, "{right:.3}");
        // the camera went 1.3 times as far by the map as it did, and the points are where the line was
        let c = k.keyframes[0].pose.camera_position();
        for q in &mut k.keyframes {
            let at = add(c, scale(sub(q.pose.camera_position(), c), 1.3));
            q.pose.t = scale(mat_vec(&q.pose.r, at), -1.0);
        }
        let wrong = k.size_told(ASKED).unwrap();
        assert!((wrong / 1.3 - 1.0).abs() < 0.03, "{wrong:.3}");
        // put right by that word the camera's way is as it was
        k.enlarge(1.0 / wrong);
        let mended = k.size_told(ASKED).unwrap();
        assert!((mended - 1.0).abs() < 0.01, "{mended:.3}");
        // and stays so: the points are now nearer than the line, and what took a young map's size from them has no more say
        let far = |k: &Tracker| norm(sub(k.keyframes[k.keyframes.len() - 1].pose.camera_position(), k.keyframes[0].pose.camera_position()));
        let (went, last) = (far(&k), &k.keyframes[k.keyframes.len() - 1]);
        let (pose, t) = (last.pose, last.t);
        for (fits, by) in [(Some(0), 1.0), (None, 1.3)] {
            (k.young, k.fits) = (true, fits);
            k.light(&line(t, 0.0), &pose, &STILL);
            assert!((far(&k) / went / by - 1.0).abs() < 0.05, "{fits:?}: {:.3}", far(&k) / went);
        }
        // and a few points are no word
        k.keyframes.iter_mut().for_each(|q| q.lit.truncate(1));
        assert!(k.size_told(6).is_none());
    }

    /// The laser goes out before the first map is grown: it is given up, and one begins when the line is back.
    #[test]
    fn a_first_map_without_the_laser_waits_for_it() {
        let scene = blots();
        let mut k = alone(16.0);
        let mut told = Vec::new();
        for i in 0..435 {
            let t = 1.0 + i as f64 / 30.0;
            let mut f = filmed(&scene, &hand, t, 0.0);
            if t < 1.2 || t > 13.0 {
                f.laser = line(t, 0.0);
            }
            let o = k.step(f, None, None);
            assert!(k.keyframes.len() <= YOUNG_KEPT + 1 || !k.young, "{t}: {} kept", k.keyframes.len());
            assert!(o.pose.is_none() || t > 13.0, "{t}");
            told.extend(o.pose.map(|p| (t, p)));
        }
        assert!(told.len() > 10 && (against_truth(&told).0 - 1.0).abs() < 0.02, "{}", told.len());
    }

    /// What a map that falls apart gives: a few of its points agree, and badly. With a board such a pose is told, for the board mends it.
    #[test]
    fn with_no_board_a_poor_pose_is_known_for_one() {
        let mut k = alone(0.1);
        let of = |share: f64, rms: f64| Out { share, rms, ..Out::default() };
        let poor = |k: &Tracker| [k.poor(&of(0.5, 4.0)), k.poor(&of(0.2, 1.5)), k.poor(&of(0.2, 4.0))];
        assert_eq!(poor(&k), [false, false, true]);
        k.opt.alone = false;
        assert_eq!(poor(&k), [false; 3]);
    }

    /// Specks as green as the line, on a screen beside it, are none of it.
    #[test]
    fn a_line_is_long_and_before_the_camera() {
        let lit = |px: V2, z: f64| Lit { px, x: [0.0, 0.0, z] };
        let line = (0..200).map(|i| lit([5.0 * i as f64, 300.0 + i as f64], 1200.0));
        let speck = (0..8).map(|i| lit([1100.0 + 4.0 * i as f64, 900.0], 900.0));
        let near = (0..60).map(|i| lit([1200.0 + 2.0 * i as f64, 1000.0], 150.0));
        let got = lines(near.chain(speck).chain(line).collect(), 240.0, 6000.0);
        assert!(got.len() == 200 && got.iter().all(|l| l.x[2] == 1200.0), "{}", got.len());
        // the same on its side
        let got = lines(got.into_iter().map(|l| lit([l.px[1] / 5.0, l.px[0]], l.x[2])).chain([lit([900.0, 100.0], 900.0)]).collect(), 240.0, 6000.0);
        assert_eq!(got.len(), 200);
    }

    /// The laser says that the map is not as large as what it shows: the way goes on in one that is.
    #[test]
    fn a_map_that_the_laser_denies_is_left() {
        let scene = blots();
        let mut k = alone(14.0);
        let mut told: Vec<(f64, Pose)> = Vec::new();
        let mut parts = Vec::new();
        for i in 0..375 {
            let t = 1.0 + i as f64 / 30.0;
            let mut f = filmed(&scene, &hand, t, 0.0);
            let by = if t < 4.0 { 0.8 } else { 1.0 };
            f.laser = line(t, 0.0).into_iter().map(|l| Lit { x: scale(l.x, by), ..l }).collect();
            let o = k.step(f, None, None);
            parts.push(o.part);
            // for some seconds it is only doubted: nothing is told by it then, and before the new one is grown
            assert!(o.pose.is_none() || t < 8.5 || o.part > 0, "{t}");
            if let (How::Apart, Some(p)) = (o.how, o.pose) {
                told.push((t, p));
            }
        }
        parts.dedup();
        assert!(parts.len() >= 2 && told.len() > 40, "{parts:?}, {} told", told.len());
        let (size, _) = against_truth(&told);
        assert!((size - 1.0).abs() < 0.015, "{size:.3}");
    }

    /// The sensors have it that the camera is elsewhere, and are sure: the map is right, and is not given up for that.
    #[test]
    fn with_no_board_the_map_is_believed_before_it_is_given_up() {
        let scene = blots();
        for mm in [10.0, 20.0] {
            let mut k = alone(6.0);
            k.opt.adrift = Options::alone().adrift;
            let mut told = Vec::new();
            for i in 0..125 {
                let t = 1.0 + i as f64 / 30.0;
                if i == 90 {
                    let (p, v, w) = (k.pose.unwrap(), k.speed, k.rate(k.t));
                    let i = k.inertia.as_mut().unwrap();
                    i.again(&Pose { r: p.r, t: add(p.t, [mm, 0.0, 0.0]) }, i.t().unwrap(), &doubt(0.01, 0.1), Some((v, w)));
                }
                let mut f = filmed(&scene, &hand, t, 0.0);
                f.laser = line(t, 0.0);
                let o = k.step(f, None, None);
                assert_eq!(o.part, 0, "{mm} mm: given up at {t:.2} s");
                told.push(o.pose.is_some());
            }
            assert!(told[90..100].iter().any(|t| !t) && told[105..].iter().all(|t| *t), "{mm} mm: {:?}", &told[88..]);
        }
    }

    /// Lost, it goes on at once in a new part whose size is the laser's too; that is laid nowhere, and says so.
    #[test]
    fn with_no_board_a_loss_begins_a_part() {
        let [_, left, right] = halves();
        let mut k = alone(9.5);
        let mut told = Vec::new();
        for i in 0..240 {
            let t = 1.0 + i as f64 / 30.0;
            let mut f = filmed(if t < 4.5 { &left } else { &right }, &hand, t, 0.0);
            f.laser = line(t, 0.0);
            let o = k.step(f, None, None);
            assert!(o.joined.is_empty());
            if o.pose.is_some() {
                assert_eq!(o.how, if o.part == 0 { How::Map } else { How::Apart }, "{t}");
            }
            if let (How::Apart, Some(p)) = (o.how, o.pose) {
                told.push((t, p));
            }
        }
        assert!(told.len() > 60 && told[0].0 < 7.0, "{} from {:?}", told.len(), told.first().map(|t| t.0));
        let (size, off) = against_truth(&told);
        assert!((size - 1.0).abs() < 0.015 && off < 4.0, "{size:.3}, {off:.1} mm");
    }

    /// The laser's line goes with the camera: where it crosses an edge is a corner that no thing has, and it slides along the edge.
    #[test]
    fn where_the_line_crosses_an_edge_is_no_point_of_the_scene() {
        let scene = blots();
        for masked in [true, false] {
            let mut k = tracker(Broken::Not, Broken::Not, 4.0);
            let mut on_it = 0;
            for i in 0..75 {
                let t = 1.0 + i as f64 / 30.0;
                let mut f = filmed(&scene, &hand, t, 0.0);
                f.grey.px[418 * W..422 * W].fill(250);
                f.stripe = masked.then(|| {
                    let mut m = Mask::new(W, H, false);
                    m.on[206 * m.w..214 * m.w].fill(true);
                    m
                });
                let before = k.born;
                assert!(k.step(f, Some((hand(t), STILL)), None).pose.is_some());
                on_it += k.points.iter().filter(|p| p.id >= before && (p.looks[0].uv[1] - 420.0).abs() < 12.0).count();
            }
            let known: Vec<&Point> = k.points.iter().filter(|p| p.known(&k.opt)).collect();
            // the scene is flat: what slid along is not in it
            let off = known.iter().filter(|p| p.x[2].abs() > 3.0).count();
            assert!(known.len() > 150 && if masked { on_it == 0 && off == 0 } else { on_it > 20 }, "{masked}: {on_it} on the line, {off} of {} known ones beside the scene", known.len());
        }
    }

    /// With `best` fewer points are looked for, and the map is hardly poorer, and no fuller, for it.
    #[test]
    fn the_best_points_are_enough_and_the_others_are_not_found_as_new_ones() {
        let scene = blots();
        let run = |best: usize| {
            let mut k = tracker(Broken::Not, Broken::Not, 7.0);
            k.opt.best = best;
            let (mut worst, mut looked) = (0f64, 0);
            for i in 0..165 {
                let t = 1.0 + i as f64 / 30.0;
                let o = k.step(filmed(&scene, &hand, t, 0.0), (t < 4.0).then_some((hand(t), STILL)), None);
                if t >= 4.0 {
                    worst = worst.max(crate::board::off(&o.pose.expect("a pose in every picture"), &hand(t), 360.0, 450.0));
                    looked = looked.max(o.looked);
                }
            }
            (worst, looked, k.size().0)
        };
        let (all, few) = (run(0), run(80));
        assert!(all.1 > 200 && few.1 <= 80 && few.0 < 0.9, "{all:?} {few:?}");
        assert!((0.8..1.05).contains(&(few.2 as f64 / all.2 as f64)), "{all:?} {few:?}");
    }

    /// Half of the scene is covered, the one or the other: what lies there is soon not asked for any more, and what is left is.
    #[test]
    fn a_point_not_found_of_late_gives_way_to_one_that_is() {
        let [all, left, right] = halves();
        let share = |rest: &Grey| {
            let mut k = tracker(Broken::Not, Broken::Not, 7.0);
            k.opt.best = 80;
            let found: Vec<f64> = (0..150)
                .map(|i| {
                    let t = 1.0 + i as f64 / 30.0;
                    let o = k.step(filmed(if t < 4.5 { &all } else { rest }, &hand, t, 0.0), (t < 4.0).then_some((hand(t), STILL)), None);
                    o.found as f64 / o.looked as f64
                })
                .collect();
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            (mean(&found[106..109]), mean(&found[130..150]))
        };
        let of = [share(&left), share(&right)];
        // the best may all have been in the half that is left
        assert!(of.iter().any(|s| s.0 < 0.7) && of.iter().all(|s| s.1 > 0.85), "{of:.2?}");
    }

    #[test]
    fn it_forgets_and_begins_anew() {
        let mut k = tracker(Broken::Not, Broken::Not, 3.0);
        let scene = blots();
        for i in 0..20 {
            let t = 1.0 + i as f64 / 30.0;
            k.step(filmed(&scene, &hand, t, 0.0), Some((hand(t), STILL)), None);
        }
        assert!(k.size().0 > 200);
        k.forget();
        assert_eq!((k.size(), k.believed().is_none()), ((0, 0, 0), true));
        let f = filmed(&scene, &hand, 1.8, 0.0);
        assert!(k.step(f, None, None).pose.is_none());
        assert!(k.step(filmed(&scene, &hand, 1.9, 0.0), Some((hand(1.9), STILL)), None).pose.is_some());
        // a picture of another size is no picture of this camera
        assert!(k.step(Frame { t: 2.0, readout: 0.0, grey: Grey { w: 64, h: 64, px: vec![0; 4096] }, stripe: None, laser: Vec::new() }, None, None).pose.is_none());
    }
}
