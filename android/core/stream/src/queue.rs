//! What waits to go from the host to the phone (docs/STREAM.md, "Keeping
//! the delay down"): a `CLOCK_PONG` goes ahead of everything waiting; at most
//! one `RESULT` and one `CLOUD` wait, a newer one replacing the one waiting;
//! everything else is never dropped and goes in order. What waits is
//! bounded: [`MAX_PONGS`] pongs, the oldest giving way to a newer one; and
//! [`MAX_WAITING`] messages or [`MAX_WAITING_BYTES`] of the rest, past which
//! the phone is not reading what it is sent and its connection is to end.

use std::collections::VecDeque;

use crate::message::Message;

/// At most this many pongs wait: a newer one takes the oldest's place (a
/// pong that waited that long is of no use to the clock fit).
pub const MAX_PONGS: usize = 64;
/// At most this many messages, and this many bytes, wait besides the pongs.
pub const MAX_WAITING: usize = 4096;
pub const MAX_WAITING_BYTES: usize = 64 << 20;

/// The host's send queue of one connection. Not thread-safe by itself:
/// [`crate::link::HostLink`] keeps it under a lock.
#[derive(Debug, Default)]
pub struct HostQueue {
    pongs: VecDeque<Message>,
    items: VecDeque<Message>,
    /// The weight of `items`.
    bytes: usize,
    results_replaced: u64,
    clouds_replaced: u64,
    pongs_dropped: u64,
}

impl HostQueue {
    pub fn new() -> HostQueue {
        HostQueue::default()
    }

    /// Queues `m`. A `RESULT` or a `CLOUD` takes the place of the one of its
    /// kind waiting, at the end of the queue, behind what was queued after
    /// that one: what the engine said about a frame never overtakes what it
    /// said before. A pong past [`MAX_PONGS`] takes the oldest's place.
    /// False, and `m` not queued, when it would pass [`MAX_WAITING`] or
    /// [`MAX_WAITING_BYTES`]: the connection is to end.
    #[must_use]
    pub fn push(&mut self, m: Message) -> bool {
        match m {
            Message::ClockPong(_) => {
                if self.pongs.len() >= MAX_PONGS {
                    self.pongs.pop_front();
                    self.pongs_dropped += 1;
                }
                self.pongs.push_back(m);
                return true;
            }
            Message::Result(_) => {
                if self.remove(|x| matches!(x, Message::Result(_))) {
                    self.results_replaced += 1;
                }
            }
            Message::Cloud(_) => {
                if self.remove(|x| matches!(x, Message::Cloud(_))) {
                    self.clouds_replaced += 1;
                }
            }
            _ => {}
        }
        let w = m.weight();
        if self.items.len() >= MAX_WAITING || self.bytes + w > MAX_WAITING_BYTES {
            return false;
        }
        self.bytes += w;
        self.items.push_back(m);
        true
    }

    /// The next message to write: the pongs first, in the order of their pings.
    pub fn pop(&mut self) -> Option<Message> {
        self.pongs.pop_front().or_else(|| {
            let m = self.items.pop_front()?;
            self.bytes -= m.weight();
            Some(m)
        })
    }

    pub fn len(&self) -> usize {
        self.pongs.len() + self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `RESULT`s and `CLOUD`s replaced by a newer one before they went.
    pub fn replaced(&self) -> (u64, u64) {
        (self.results_replaced, self.clouds_replaced)
    }

    /// Pongs that gave their place to a newer one.
    pub fn pongs_dropped(&self) -> u64 {
        self.pongs_dropped
    }

    /// Everything waiting is dropped (the connection ended).
    pub fn clear(&mut self) {
        self.pongs.clear();
        self.items.clear();
        self.bytes = 0;
    }

    fn remove(&mut self, which: impl Fn(&Message) -> bool) -> bool {
        match self.items.iter().position(which).and_then(|i| self.items.remove(i)) {
            Some(m) => {
                self.bytes -= m.weight();
                true
            }
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{ClockPong, Cloud, FrameOut, Json};

    fn result(ts: i64) -> Message {
        Message::Result(FrameOut { ts_ns: ts, header_len: 0, floats: vec![] })
    }

    fn cloud(ts: i64) -> Message {
        Message::Cloud(Cloud { ts_ns: ts, dots: vec![] })
    }

    fn pong(seq: u32) -> Message {
        Message::ClockPong(ClockPong { seq, t1_ns: 0, t2_us: 0, t3_us: 0, boot: 0 })
    }

    fn messages(s: &str) -> Message {
        Message::Messages(Json::parse(s.as_bytes()).unwrap())
    }

    #[test]
    fn pongs_jump_the_queue_in_order() {
        let mut q = HostQueue::new();
        assert!(q.push(result(1)));
        assert!(q.push(messages("{\"a\":1}")));
        assert!(q.push(pong(1)));
        assert!(q.push(pong(2)));
        assert_eq!(q.len(), 4);
        assert_eq!(q.pop(), Some(pong(1)));
        assert_eq!(q.pop(), Some(pong(2)));
        assert_eq!(q.pop(), Some(result(1)));
        assert_eq!(q.pop(), Some(messages("{\"a\":1}")));
        assert_eq!(q.pop(), None);
    }

    #[test]
    fn one_result_and_one_cloud_wait_at_most() {
        let mut q = HostQueue::new();
        assert!(q.push(result(1)));
        assert!(q.push(cloud(1)));
        assert!(q.push(messages("{\"after\":1}")));
        assert!(q.push(result(2)));
        assert!(q.push(result(3)));
        assert!(q.push(cloud(3)));
        assert!(q.push(Message::KeyFrame));
        assert_eq!(q.replaced(), (2, 1));
        let order: Vec<Message> = std::iter::from_fn(|| q.pop()).collect();
        assert_eq!(order, vec![messages("{\"after\":1}"), result(3), cloud(3), Message::KeyFrame]);
    }

    #[test]
    fn pongs_waiting_are_few_the_oldest_giving_way() {
        let mut q = HostQueue::new();
        for seq in 0..100 {
            assert!(q.push(pong(seq)));
        }
        assert_eq!((q.len(), q.pongs_dropped()), (MAX_PONGS, 100 - MAX_PONGS as u64));
        assert_eq!(q.pop(), Some(pong(100 - MAX_PONGS as u32)), "the newest stay");
    }

    #[test]
    fn what_never_drops_is_bounded_and_says_so() {
        let mut q = HostQueue::new();
        for i in 0..MAX_WAITING {
            assert!(q.push(messages(&format!("{{\"i\":{i}}}"))));
        }
        assert!(!q.push(Message::KeyFrame), "one message more than may wait");
        assert!(q.push(pong(1)), "a pong still goes");
        q.clear();
        let big = Message::Messages(Json::from_value(serde_json::json!({"t": "x".repeat(MAX_WAITING_BYTES / 2)})).unwrap());
        assert!(q.push(big.clone()));
        assert!(!q.push(big.clone()), "more bytes than may wait");
        assert!(q.pop().is_some());
        assert!(q.push(big), "the bytes that went are counted out");
    }

    #[test]
    fn everything_else_is_never_dropped() {
        let mut q = HostQueue::new();
        for i in 0..100 {
            assert!(q.push(messages(&format!("{{\"i\":{i}}}"))));
        }
        assert_eq!(q.len(), 100);
        q.clear();
        assert!(q.is_empty());
    }
}
