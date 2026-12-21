//! What waits to go from the host to the phone (docs/STREAM.md, "Keeping
//! the delay down"): a `CLOCK_PONG` goes ahead of everything waiting; at most
//! one `RESULT` and one `CLOUD` wait, a newer one replacing the one waiting;
//! everything else is never dropped and goes in order.

use std::collections::VecDeque;

use crate::message::Message;

/// The host's send queue of one connection. Not thread-safe by itself:
/// [`crate::link::HostLink`] keeps it under a lock.
#[derive(Debug, Default)]
pub struct HostQueue {
    pongs: VecDeque<Message>,
    items: VecDeque<Message>,
    results_replaced: u64,
    clouds_replaced: u64,
}

impl HostQueue {
    pub fn new() -> HostQueue {
        HostQueue::default()
    }

    /// Queues `m`. A `RESULT` or a `CLOUD` takes the place of the one of its
    /// kind waiting, at the end of the queue, behind what was queued after
    /// that one: what the engine said about a frame never overtakes what it
    /// said before.
    pub fn push(&mut self, m: Message) {
        match m {
            Message::ClockPong(_) => self.pongs.push_back(m),
            Message::Result(_) => {
                if self.remove(|x| matches!(x, Message::Result(_))) {
                    self.results_replaced += 1;
                }
                self.items.push_back(m);
            }
            Message::Cloud(_) => {
                if self.remove(|x| matches!(x, Message::Cloud(_))) {
                    self.clouds_replaced += 1;
                }
                self.items.push_back(m);
            }
            _ => self.items.push_back(m),
        }
    }

    /// The next message to write: the pongs first, in the order of their pings.
    pub fn pop(&mut self) -> Option<Message> {
        self.pongs.pop_front().or_else(|| self.items.pop_front())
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

    /// Everything waiting is dropped (the connection ended).
    pub fn clear(&mut self) {
        self.pongs.clear();
        self.items.clear();
    }

    fn remove(&mut self, which: impl Fn(&Message) -> bool) -> bool {
        match self.items.iter().position(which) {
            Some(i) => {
                self.items.remove(i);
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
        q.push(result(1));
        q.push(messages("{\"a\":1}"));
        q.push(pong(1));
        q.push(pong(2));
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
        q.push(result(1));
        q.push(cloud(1));
        q.push(messages("{\"after\":1}"));
        q.push(result(2));
        q.push(result(3));
        q.push(cloud(3));
        q.push(Message::KeyFrame);
        assert_eq!(q.replaced(), (2, 1));
        let order: Vec<Message> = std::iter::from_fn(|| q.pop()).collect();
        assert_eq!(order, vec![messages("{\"after\":1}"), result(3), cloud(3), Message::KeyFrame]);
    }

    #[test]
    fn everything_else_is_never_dropped() {
        let mut q = HostQueue::new();
        for i in 0..100 {
            q.push(messages(&format!("{{\"i\":{i}}}")));
        }
        assert_eq!(q.len(), 100);
        q.clear();
        assert!(q.is_empty());
    }
}
