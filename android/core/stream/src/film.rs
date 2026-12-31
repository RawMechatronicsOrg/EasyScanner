//! The film of the room as an engine on the PC draws it from where the phone is (docs/STREAM.md, "`PICTURE`"), on the host's side: who draws it asks where the
//! phone is ([`Film::eye`]) and gives picture after picture ([`Film::give`]), which go to the phone at once, or not at all.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::message::{Message, Picture, Pose, ty};

/// So long somebody who asks where the phone is waits for news of it.
pub const EYE_WAITS: Duration = Duration::from_millis(250);

type To = Box<dyn Fn(Picture) -> bool + Send + Sync>;

#[derive(Default)]
pub struct Film {
    state: Mutex<State>,
    /// Another pose, or the phone wants the film, or no longer.
    news: Condvar,
}

#[derive(Default)]
struct State {
    /// To the phone that is there; false where it does not go.
    to: Option<To>,
    /// The phone shows it: it says so in its `STATUS`.
    wanted: bool,
    /// One before is missing there: the next has to be a key picture.
    key: bool,
    /// The number of the last picture that was given, went or not.
    last: Option<u32>,
    /// So much later than the frame its pose is of a picture is shown over, ms, as the phone tells it.
    ahead_ms: Option<f64>,
    /// What its screen shows, as parts of its camera's picture: left, top, right, bottom; more than 0 to 1 where it is of another shape.
    view: Option<[f64; 4]>,
    /// The newest pose that went to the phone.
    seen: Option<Pose>,
}

impl Film {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Another connection, whose pictures go over `to`: whoever is there has none.
    pub fn begin(&self, to: impl Fn(Picture) -> bool + Send + Sync + 'static) {
        let mut s = self.lock();
        *s = State { to: Some(Box::new(to)), ahead_ms: s.ahead_ms, view: s.view, ..State::default() };
    }

    /// What the phone says, its `STATUS`'s `layer`: it shows the film while its `film` is an object.
    pub fn told(&self, layer: &Value) {
        let mut s = self.lock();
        let film = layer["film"].as_object();
        let began = film.is_some() && !s.wanted;
        s.wanted = film.is_some();
        s.key |= began || film.is_some_and(|f| f.get("key").is_some_and(|k| *k == json!(true)));
        s.ahead_ms = film.and_then(|f| f.get("ahead_ms")?.as_f64()).or(s.ahead_ms);
        s.view = film.and_then(|f| f.get("view")?.as_array()?.iter().filter_map(Value::as_f64).collect::<Vec<_>>().try_into().ok()).or(s.view);
        drop(s);
        self.news.notify_all();
    }

    /// The pose that goes to the phone now.
    pub fn pose(&self, p: Pose) {
        self.lock().seen = Some(p);
        self.news.notify_all();
    }

    /// Where the phone is: `{"film": whether it shows the film, "key": whether the next picture has to be a key picture, "ahead_ms": so much later than its pose's
    /// frame a picture is shown, "view": what its screen shows, as parts of its camera's picture, left, top, right, bottom, each null while nobody knows, "pose": the
    /// newest that went to the phone, null before there is one}`. Not before there is a pose of
    /// another frame than that of `after`, or [`EYE_WAITS`] is over.
    pub fn eye(&self, after: i64) -> Value {
        let until = Instant::now() + EYE_WAITS;
        let mut s = self.lock();
        while !(s.wanted && s.seen.is_some_and(|p| p.ts_ns != after)) {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            s = self.news.wait_timeout(s, left).unwrap_or_else(PoisonError::into_inner).0;
        }
        let pose = s.seen.filter(|_| s.wanted).map(|p| {
            json!({"ts_ns": p.ts_ns, "known": p.flags & Pose::KNOWN != 0, "room": p.room, "mended": p.mended, "turn": p.turn, "place": p.place, "going": p.going, "turning": p.turning,
                "lens": {"width": p.size[0], "height": p.size[1], "fx": p.lens[0], "fy": p.lens[1], "cx": p.lens[2], "cy": p.lens[3], "dist": p.bend}})
        });
        json!({"film": s.wanted, "key": s.key, "ahead_ms": s.ahead_ms, "view": s.view, "pose": pose})
    }

    /// One picture, the payload of a `PICTURE`, to the phone at once: -> `{"film", "sent", "key"}`: whether the phone shows it, whether this one went, and
    /// whether the next has to be a key picture, for one is missing.
    pub fn give(&self, body: &[u8]) -> Result<Value, String> {
        let p = match Message::decode(ty::PICTURE, body) {
            Ok(Some(Message::Picture(p))) => p,
            Ok(_) => return Err("not a PICTURE".into()),
            Err(e) => return Err(e.to_string()),
        };
        let mut s = self.lock();
        let key = p.is_key();
        // one that was lost on its way here is missing to all after it as well
        s.key |= s.last.replace(p.number).is_some_and(|l| p.number != l.wrapping_add(1));
        let sent = s.wanted && (key || !s.key) && s.to.as_ref().is_some_and(|to| to(p));
        s.key = !sent;
        Ok(json!({"film": s.wanted, "sent": sent, "key": s.key}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn it_goes_to_a_phone_that_shows_it_and_begins_with_a_key_picture() {
        let f = Film::default();
        let (went, full) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicBool::new(false)));
        let (w, no) = (went.clone(), full.clone());
        f.begin(move |p| {
            let goes = !no.load(Ordering::SeqCst);
            if goes {
                w.lock().unwrap().push(p.number);
            }
            goes
        });
        let give = |number: u32, key: bool| {
            let mut b = Vec::new();
            Message::Picture(Picture { flags: u32::from(key), number, data: vec![1], ..Picture::default() }).write_payload(&mut b);
            let j = f.give(&b).unwrap();
            ["film", "sent", "key"].map(|k| j[k].as_bool().unwrap())
        };
        assert_eq!(give(1, true), [false, false, true], "the phone does not show it");
        f.told(&json!({"look": "tint", "film": null}));
        assert_eq!(give(2, true), [false, false, true]);
        f.told(&json!({"look": "model", "film": {"key": false, "ahead_ms": 71.5}}));
        assert_eq!(give(3, false), [true, false, true], "nobody can begin with that");
        assert_eq!((give(4, true), give(5, false)), ([true, true, false], [true, true, false]));
        // one that finds no room is missing to all after it
        full.store(true, Ordering::SeqCst);
        assert_eq!(give(6, false), [true, false, true]);
        full.store(false, Ordering::SeqCst);
        assert_eq!((give(7, false), give(8, true), give(9, false)), ([true, false, true], [true, true, false], [true, true, false]));
        // the phone cannot go on by itself
        f.told(&json!({"look": "model", "film": {"key": true}}));
        assert_eq!((give(10, false), give(11, true)), ([true, false, true], [true, true, false]));
        // one that never came here
        assert_eq!((give(12, false), give(14, false), give(15, true), give(16, false)), ([true, true, false], [true, false, true], [true, true, false], [true, true, false]));
        assert_eq!(*went.lock().unwrap(), [4, 5, 8, 9, 11, 12, 15, 16]);
        assert!(f.give(&[0; 79]).is_err());
        // another connection begins anew
        f.begin(|_| true);
        f.told(&json!({"film": {}}));
        assert_eq!((give(17, false), give(18, true)), ([true, false, true], [true, true, false]));
    }

    #[test]
    fn who_asks_where_the_phone_is_hears_of_it_at_once_when_there_is_news() {
        let f = Arc::new(Film::default());
        f.pose(Pose { ts_ns: 5, ..Pose::default() });
        assert_eq!(f.eye(0), json!({"film": false, "key": false, "ahead_ms": null, "view": null, "pose": null}), "nobody shows a film: there is nothing to draw");
        f.told(&json!({"film": {"ahead_ms": 71.5, "view": [-0.25, 0.0, 1.25, 1.0]}}));
        let (g, t) = (f.clone(), Instant::now());
        let asks = std::thread::spawn(move || g.eye(5));
        std::thread::sleep(Duration::from_millis(20));
        f.pose(Pose { ts_ns: 7, flags: Pose::KNOWN, ..Pose::default() });
        let e = asks.join().unwrap();
        assert!(t.elapsed() < EYE_WAITS && e["pose"]["ts_ns"] == 7 && e["pose"]["known"] == json!(true) && e["ahead_ms"] == 71.5 && e["key"] == json!(true), "{e}");
        assert!(f.eye(7)["pose"]["ts_ns"] == 7 && t.elapsed() > EYE_WAITS, "no news, and it says what there is");
        // what it told of the delay is as good for the next connection
        f.begin(|_| true);
        assert_eq!((&f.eye(0)["ahead_ms"], &f.eye(0)["view"]), (&json!(71.5), &json!([-0.25, 0.0, 1.25, 1.0])));
    }
}
