//! The times of a stream's life (docs/STREAM.md, "The connection", "Clock",
//! "Keeping the delay down"), and the two judgements made with them: when a
//! connection is lost or may be taken over, and when a lost stream is given
//! up. Times come in as arguments, so the rules are tested without waiting.

use std::time::{Duration, Instant};

/// The opener's `HELLO` must come within this of the connection, and the answer at once.
pub const HELLO_WAIT: Duration = Duration::from_secs(2);
/// A connection that brings nothing for this long is lost. Neither side is
/// ever silent that long while it works: the phone pings ten times a second
/// and the host answers every ping.
pub const SILENCE: Duration = Duration::from_secs(5);
/// A second connection for a stream takes the first one's place when the
/// first has been silent this long; before, it is refused.
pub const TAKEOVER: Duration = Duration::from_secs(2);
/// Both sides give a lost connection this long, then end the stream.
pub const GIVE_UP: Duration = Duration::from_secs(60);
/// Phone-led: the phone connects again once a second.
pub const RECONNECT: Duration = Duration::from_secs(1);
/// After its `END`, a side waits this long for the other to close its side.
pub const CLOSE_WAIT: Duration = Duration::from_secs(2);
/// The host asks for a key frame at most this often.
pub const KEY_FRAME_EVERY: Duration = Duration::from_secs(1);
/// The host asks for a key frame when none came within this of the `HELLO`s.
pub const FIRST_KEY_FRAME_WAIT: Duration = Duration::from_secs(2);
/// After both `HELLO`s, this many pings this far apart, then one every [`PING_EVERY`].
pub const PING_BURST: u32 = 20;
pub const PING_BURST_EVERY: Duration = Duration::from_millis(25);
pub const PING_EVERY: Duration = Duration::from_millis(100);
/// A ping without its pong within this is forgotten.
pub const PONG_WAIT: Duration = Duration::from_secs(1);
/// `STATUS` and `HOST_STATUS`: about once a second.
pub const STATUS_EVERY: Duration = Duration::from_secs(1);
/// More video than this waiting in the phone's queue, by its frames' times, and frames are dropped.
pub const MAX_QUEUED_VIDEO: Duration = Duration::from_millis(150);
/// The phone's socket send buffer: small, so its queue holds what waits.
pub const SEND_BUFFER_BYTES: usize = 256 * 1024;
/// At most this many `STILL_REQUEST`s wait on the phone; one more is answered `busy`.
pub const MAX_STILL_REQUESTS: usize = 4;
/// The phone-led host's port, unless the host says another.
pub const HOST_PORT: u16 = 8090;
/// The hosted phone's stream port (`node_stream_port`), unless set otherwise.
pub const STREAM_PORT: u16 = 8081;

/// One stream's connection, as either side sees it: when it last heard
/// anything, and since when the stream has had no connection.
#[derive(Clone, Copy, Debug)]
pub struct Liveness {
    heard: Option<Instant>,
    down_since: Instant,
}

impl Liveness {
    /// A stream that opens at `now` with no connection yet: its 60 s run from now.
    pub fn new(now: Instant) -> Liveness {
        Liveness { heard: None, down_since: now }
    }

    /// A connection began, both `HELLO`s done.
    pub fn connected(&mut self, now: Instant) {
        self.heard = Some(now);
    }

    /// Anything came on the connection.
    pub fn heard(&mut self, now: Instant) {
        if self.heard.is_some() {
            self.heard = Some(now);
        }
    }

    /// The connection ended, or was found lost: the stream's 60 s begin.
    pub fn lost(&mut self, now: Instant) {
        if self.heard.take().is_some() {
            self.down_since = now;
        }
    }

    pub fn is_connected(&self) -> bool {
        self.heard.is_some()
    }

    /// How long the connection has brought nothing; `None` without one.
    pub fn silent_for(&self, now: Instant) -> Option<Duration> {
        self.heard.map(|h| now.saturating_duration_since(h))
    }

    /// The connection has been silent for [`SILENCE`]: it is lost.
    pub fn is_silent(&self, now: Instant) -> bool {
        self.silent_for(now).is_some_and(|s| s >= SILENCE)
    }

    /// A new connection for the stream may take this one's place: there is
    /// none, or it has been silent for [`TAKEOVER`].
    pub fn may_take_over(&self, now: Instant) -> bool {
        self.silent_for(now).is_none_or(|s| s >= TAKEOVER)
    }

    /// No connection for [`GIVE_UP`]: the stream ends.
    pub fn gave_up(&self, now: Instant) -> bool {
        self.gave_up_after(now, GIVE_UP)
    }

    /// No connection for `after`: [`Liveness::gave_up`] with another time
    /// (a host's tests wait less than a minute).
    pub fn gave_up_after(&self, now: Instant, after: Duration) -> bool {
        self.heard.is_none() && now.saturating_duration_since(self.down_since) >= after
    }
}

/// The host's rule for `KEY_FRAME`: at most one a second.
#[derive(Clone, Copy, Debug, Default)]
pub struct KeyFrameGate {
    last: Option<Instant>,
}

impl KeyFrameGate {
    /// True, and counted as asked, when a `KEY_FRAME` may go now.
    pub fn ask(&mut self, now: Instant) -> bool {
        if self.last.is_some_and(|l| now.saturating_duration_since(l) < KEY_FRAME_EVERY) {
            return false;
        }
        self.last = Some(now);
        true
    }
}

/// When the phone's pings go: [`PING_BURST`] at [`PING_BURST_EVERY`] after the
/// `HELLO`s, then one every [`PING_EVERY`]. `n` is the ping's number from 0;
/// the wait before ping `n + 1`.
pub fn ping_gap(n: u32) -> Duration {
    if n + 1 < PING_BURST { PING_BURST_EVERY } else { PING_EVERY }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_connection_is_lost_after_five_silent_seconds_and_taken_over_after_two() {
        let t0 = Instant::now();
        let mut l = Liveness::new(t0);
        assert!(l.may_take_over(t0), "nothing to take over");
        l.connected(t0);
        l.heard(t0 + Duration::from_millis(500));
        assert!(!l.may_take_over(t0 + Duration::from_millis(2400)));
        assert!(l.may_take_over(t0 + Duration::from_millis(2500)));
        assert!(!l.is_silent(t0 + Duration::from_millis(5400)));
        assert!(l.is_silent(t0 + Duration::from_millis(5500)));
    }

    #[test]
    fn a_stream_without_a_connection_is_given_up_after_sixty_seconds() {
        let t0 = Instant::now();
        let mut l = Liveness::new(t0);
        assert!(!l.gave_up(t0 + Duration::from_secs(59)));
        assert!(l.gave_up(t0 + Duration::from_secs(60)), "60 s with no connection from the open");
        l.connected(t0 + Duration::from_secs(30));
        assert!(!l.gave_up(t0 + Duration::from_secs(200)), "connected: never given up");
        l.lost(t0 + Duration::from_secs(100));
        assert!(!l.is_connected());
        assert!(!l.gave_up(t0 + Duration::from_secs(159)));
        assert!(l.gave_up(t0 + Duration::from_secs(160)));
        // lost twice is lost once: the time does not start again
        l.lost(t0 + Duration::from_secs(150));
        assert!(l.gave_up(t0 + Duration::from_secs(160)));
    }

    #[test]
    fn key_frames_are_asked_once_a_second_at_most() {
        let t0 = Instant::now();
        let mut g = KeyFrameGate::default();
        assert!(g.ask(t0));
        assert!(!g.ask(t0 + Duration::from_millis(999)));
        assert!(g.ask(t0 + Duration::from_millis(1000)));
    }

    #[test]
    fn twenty_pings_25_ms_apart_then_ten_a_second() {
        let gaps: Vec<u64> = (0..22).map(|n| ping_gap(n).as_millis() as u64).collect();
        assert_eq!(&gaps[..19], &[25; 19]);
        assert_eq!(&gaps[19..], &[100, 100, 100]);
    }
}
