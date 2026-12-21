//! The host's end of one connection once both `HELLO`s are done
//! (docs/STREAM.md, "Implementation notes", host): a reading thread that
//! answers every ping at once and hands every other message on, and a
//! writing thread that writes the [`HostQueue`], stamping each pong's
//! `t3_us` just before it is written. Over `std::net`, blocking threads.

use std::io::{self, BufWriter, Read};
use std::net::{Shutdown, TcpStream};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::json;

use crate::clock::{RefClock, pong};
use crate::framing::{Reader, Writer};
use crate::hello::Accepts;
use crate::life;
use crate::message::{Json, Message, Side};
use crate::queue::HostQueue;

/// What the reading thread hands on.
#[derive(Debug)]
pub enum Event {
    /// A message from the phone (never a `CLOCK_PING`: those are answered
    /// here), with the reference time at which it had been read whole, µs.
    Message(Message, i64),
    /// The connection is over: `None` when it ended on purpose (an `END`
    /// came, or this side sent its own), else why it was lost. The last event.
    Closed(Option<String>),
}

struct State {
    queue: HostQueue,
    /// The host's `END` is queued: nothing more goes in.
    sealed: bool,
    /// The connection is over: the threads stop.
    over: bool,
    /// An `END` went either way: the end of the connection is not a loss.
    ended: bool,
    pings: u64,
}

struct Shared {
    state: Mutex<State>,
    cv: Condvar,
    clock: RefClock,
    peer: Accepts,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Queues messages for the phone; cheap to clone, usable from any thread.
#[derive(Clone)]
pub struct Sender(Arc<Shared>);

impl Sender {
    /// Queues `m`; false when it does not go: not a host's type, an optional
    /// type the phone's `HELLO` does not accept, or the connection is
    /// ending or over.
    pub fn send(&self, m: Message) -> bool {
        if m.side() != Side::Host || !self.0.peer.may_send(m.ty()) {
            return false;
        }
        let mut s = self.0.lock();
        if s.sealed || s.over {
            return false;
        }
        s.queue.push(m);
        self.0.cv.notify_all();
        true
    }

    /// The phone's `HELLO` accepts type `t`, or it is required.
    pub fn accepts(&self, t: u8) -> bool {
        self.0.peer.may_send(t)
    }

    /// The reference clock the pongs are stamped on.
    pub fn clock(&self) -> &RefClock {
        &self.0.clock
    }
}

/// One connection's threads. Dropping it shuts the connection down.
pub struct HostLink {
    shared: Arc<Shared>,
    stream: TcpStream,
    threads: Vec<JoinHandle<()>>,
}

impl HostLink {
    /// Starts the threads on a connection whose `HELLO`s are done: `reader`
    /// is the one the handshake read with (it reads the phone's messages,
    /// and may hold what came after the `HELLO`), `stream` the connection,
    /// `peer` what the phone's `HELLO` accepts. Its read timeout is set to
    /// [`life::SILENCE`]: a connection that brings nothing that long is lost.
    /// `on` is called on the reading thread for every event and must not
    /// wait; it gets a [`Sender`] to answer with.
    pub fn start<R, F>(reader: Reader<R>, stream: &TcpStream, peer: Accepts, clock: RefClock, mut on: F) -> io::Result<HostLink>
    where
        R: Read + Send + 'static,
        F: FnMut(Event, &Sender) + Send + 'static,
    {
        assert_eq!(reader.from(), Side::Phone, "a host reads the phone's messages");
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(life::SILENCE))?;
        let shared = Arc::new(Shared {
            state: Mutex::new(State { queue: HostQueue::new(), sealed: false, over: false, ended: false, pings: 0 }),
            cv: Condvar::new(),
            clock,
            peer,
        });
        let out = stream.try_clone()?;
        let mut threads = Vec::new();

        let sh = shared.clone();
        let tx = Sender(shared.clone());
        let read_stream = stream.try_clone()?;
        threads.push(std::thread::Builder::new().name("stream-read".into()).spawn(move || {
            let mut reader = reader;
            let why = loop {
                match reader.read() {
                    Ok(Some(Message::ClockPing(p))) => {
                        let t2 = sh.clock.now_us();
                        let mut s = sh.lock();
                        s.pings += 1;
                        // nothing goes after the host's END
                        if !s.over && !s.sealed {
                            s.queue.push(Message::ClockPong(pong(&p, t2, sh.clock.boot)));
                            sh.cv.notify_all();
                        }
                    }
                    Ok(Some(m)) => {
                        let t = sh.clock.now_us();
                        if matches!(m, Message::End(_)) {
                            sh.lock().ended = true;
                        }
                        on(Event::Message(m, t), &tx);
                    }
                    Ok(None) => {
                        break if sh.lock().ended { None } else { Some("the phone closed the connection without END".to_owned()) };
                    }
                    Err(e) => {
                        let s = sh.lock();
                        break if s.over && s.ended {
                            None
                        } else if e.is_timeout() {
                            Some(format!("nothing came for {} s", life::SILENCE.as_secs()))
                        } else {
                            Some(e.to_string())
                        };
                    }
                }
            };
            {
                let mut s = sh.lock();
                s.over = true;
                s.queue.clear();
                sh.cv.notify_all();
            }
            let _ = read_stream.shutdown(Shutdown::Both);
            on(Event::Closed(why), &tx);
        })?);

        let sh = shared.clone();
        threads.push(std::thread::Builder::new().name("stream-write".into()).spawn(move || {
            let mut w = Writer::new(BufWriter::with_capacity(64 * 1024, out));
            loop {
                let (m, last) = {
                    let mut s = sh.lock();
                    while s.queue.is_empty() && !s.sealed && !s.over {
                        s = sh.cv.wait(s).unwrap_or_else(|e| e.into_inner());
                    }
                    if s.over {
                        break;
                    }
                    match s.queue.pop() {
                        Some(m) => (m, s.queue.is_empty()),
                        None => {
                            // sealed and drained: the host's side of the connection is done
                            drop(s);
                            let _ = w.flush();
                            let _ = w.get_ref().get_ref().shutdown(Shutdown::Write);
                            break;
                        }
                    }
                };
                let m = match m {
                    Message::ClockPong(mut p) => {
                        p.t3_us = sh.clock.now_us();
                        Message::ClockPong(p)
                    }
                    m => m,
                };
                let pong = matches!(m, Message::ClockPong(_));
                if w.send(&m).is_err() || ((pong || last) && w.flush().is_err()) {
                    let mut s = sh.lock();
                    s.over = true;
                    sh.cv.notify_all();
                    drop(s);
                    let _ = w.get_ref().get_ref().shutdown(Shutdown::Both);
                    break;
                }
            }
        })?);

        Ok(HostLink { shared, stream: stream.try_clone()?, threads })
    }

    pub fn sender(&self) -> Sender {
        Sender(self.shared.clone())
    }

    /// Pings answered.
    pub fn pings(&self) -> u64 {
        self.shared.lock().pings
    }

    /// `RESULT`s and `CLOUD`s a newer one replaced before they went.
    pub fn replaced(&self) -> (u64, u64) {
        self.shared.lock().queue.replaced()
    }

    pub fn is_over(&self) -> bool {
        self.shared.lock().over
    }

    /// Waits up to `timeout` for the connection to be over; true when it is.
    pub fn wait_over(&self, timeout: Duration) -> bool {
        let until = Instant::now() + timeout;
        let mut s = self.shared.lock();
        while !s.over {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            s = self.shared.cv.wait_timeout(s, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        true
    }

    /// The host ends the stream on purpose: its `END` with `reason` goes
    /// last, after what waits; its side of the connection is shut down; the
    /// phone reads to the end and closes its own, or after
    /// [`life::CLOSE_WAIT`] the host closes the connection.
    pub fn end(mut self, reason: &str) {
        {
            let mut s = self.shared.lock();
            if !s.over && !s.sealed {
                s.queue.push(Message::HostEnd(Json::from_value(json!({"reason": reason})).expect("an object")));
                s.sealed = true;
                s.ended = true;
                self.shared.cv.notify_all();
            }
        }
        self.wait_over(life::CLOSE_WAIT);
        self.stop();
    }

    /// Drops the connection now, as a lost one: nothing waiting is sent.
    pub fn abort(mut self) {
        self.stop();
    }

    fn stop(&mut self) {
        {
            let mut s = self.shared.lock();
            s.over = true;
            s.queue.clear();
            self.shared.cv.notify_all();
        }
        let _ = self.stream.shutdown(Shutdown::Both);
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl Drop for HostLink {
    fn drop(&mut self) {
        if !self.threads.is_empty() {
            self.stop();
        }
    }
}
