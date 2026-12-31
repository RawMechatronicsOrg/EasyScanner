//! The host's end of one connection once both `HELLO`s are done
//! (docs/STREAM.md, "Implementation notes", host): a reading thread that
//! answers every ping at once and hands every other message on, and a
//! writing thread that writes the [`HostQueue`], stamping each pong's
//! `t3_us` just before it is written. Over `std::net`, blocking threads.
//!
//! A phone that does not read what it is sent loses its connection: when
//! nothing could be written to it for [`life::SILENCE`], or when more waits
//! for it than the queue holds ([`crate::queue::MAX_WAITING`]).

use std::collections::VecDeque;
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
use crate::message::{Json, Message, Picture, Side};
use crate::queue::HostQueue;

/// So much of the room (`ROOM`) is on its way to the phone at once, and no more: what a `POSE` may have to wait behind.
pub const ROOM_ON_ITS_WAY: usize = 32 << 10;
/// So much of the film of `PICTURE`s, some half a second of it: past that the Wi-Fi does not carry it, and what comes later would be too late.
pub const PICTURES_ON_THEIR_WAY: usize = 256 << 10;
/// Pongs that are remembered until the phone says that it has them.
const PONGS_OUT: usize = 128;

/// What the reading thread hands on.
#[derive(Debug)]
pub enum Event {
    /// A message from the phone, with the reference time at which it had
    /// been read whole, µs. A `CLOCK_PING` comes once its pong is queued:
    /// it is answered here, and says only that the connection is alive.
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
    /// Why this side ended the connection as lost, when it did.
    lost: Option<String>,
    pings: u64,
    /// The room's bytes that were given to the connection so far, and those the phone has read for certain: when a pong is written it
    /// is noted how many went before it, and the phone's `CLOCK_DONE` for that pong says that it has read all of them.
    room_out: u64,
    room_there: u64,
    /// The same of the pictures; `out` counts them as they are queued.
    pictures_out: u64,
    pictures_there: u64,
    pictures_written: u64,
    /// The ping's number, and the room's and the pictures' bytes that had gone by then.
    pongs_out: VecDeque<(u32, u64, u64)>,
}

struct Shared {
    state: Mutex<State>,
    cv: Condvar,
    clock: RefClock,
    peer: Accepts,
    /// The connection, to cut it.
    stream: TcpStream,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The connection is lost, for this reason: nothing more goes, and the
    /// reading thread ends with [`Event::Closed`] saying why.
    fn cut(&self, s: &mut State, why: String) {
        s.over = true;
        s.lost.get_or_insert(why);
        s.queue.clear();
        self.cv.notify_all();
        let _ = self.stream.shutdown(Shutdown::Both);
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
        if !s.queue.push(m) {
            let why = format!("the phone does not read what it is sent: more than {} messages or {} MiB wait", crate::queue::MAX_WAITING, crate::queue::MAX_WAITING_BYTES >> 20);
            self.0.cut(&mut s, why);
            return false;
        }
        self.0.cv.notify_all();
        true
    }

    /// How many more bytes of the room (`ROOM`) may be sent now ([`ROOM_ON_ITS_WAY`]): what waits in the queue and what the phone is not
    /// known to have read yet counts. The kernel's own buffers would take far more, and a pose would wait behind all of it.
    pub fn room_left(&self) -> usize {
        let s = self.0.lock();
        let away = s.queue.room_bytes() + (s.room_out - s.room_there) as usize;
        if s.sealed || s.over { 0 } else { ROOM_ON_ITS_WAY.saturating_sub(away) }
    }

    /// Queues a picture of the film; false when it does not go: as [`Sender::send`], or because too much of it is on its way
    /// ([`PICTURES_ON_THEIR_WAY`]). Those after it need it, so the next that goes has to be a key picture.
    pub fn picture(&self, p: Picture) -> bool {
        let m = Message::Picture(p);
        let bytes = m.weight();
        if !self.0.peer.may_send(m.ty()) {
            return false;
        }
        {
            let mut s = self.0.lock();
            if s.sealed || s.over || (s.pictures_out - s.pictures_there) as usize + bytes > PICTURES_ON_THEIR_WAY {
                return false;
            }
            s.pictures_out += bytes as u64;
        }
        self.send(m)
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
    /// `peer` what the phone's `HELLO` accepts. Its read and write timeouts
    /// are set to [`life::SILENCE`]: a connection that brings nothing that
    /// long is lost, and so is one that takes nothing that long.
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
        stream.set_write_timeout(Some(life::SILENCE))?;
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                queue: HostQueue::new(),
                sealed: false,
                over: false,
                ended: false,
                lost: None,
                pings: 0,
                room_out: 0,
                room_there: 0,
                pictures_out: 0,
                pictures_there: 0,
                pictures_written: 0,
                pongs_out: VecDeque::new(),
            }),
            cv: Condvar::new(),
            clock,
            peer,
            stream: stream.try_clone()?,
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
                        {
                            let mut s = sh.lock();
                            s.pings += 1;
                            // nothing goes after the host's END; a pong always finds room
                            if !s.over && !s.sealed {
                                let _ = s.queue.push(Message::ClockPong(pong(&p, t2, sh.clock.boot)));
                                sh.cv.notify_all();
                            }
                        }
                        on(Event::Message(Message::ClockPing(p), t2), &tx);
                    }
                    Ok(Some(m)) => {
                        let t = sh.clock.now_us();
                        match &m {
                            Message::End(_) => sh.lock().ended = true,
                            Message::ClockDone(d) => {
                                let mut s = sh.lock();
                                if let Some(i) = s.pongs_out.iter().position(|p| p.0 == d.seq) {
                                    (_, s.room_there, s.pictures_there) = s.pongs_out[i];
                                    s.pongs_out.drain(..=i);
                                }
                            }
                            _ => {}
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
            let why = {
                let mut s = sh.lock();
                s.over = true;
                s.queue.clear();
                sh.cv.notify_all();
                // this side's own reason, when it cut the connection
                match s.lost.clone() {
                    Some(l) => Some(l),
                    None => why,
                }
            };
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
                        Some(m) => {
                            match &m {
                                Message::Room(_) => s.room_out += m.weight() as u64,
                                Message::Picture(_) => s.pictures_written += m.weight() as u64,
                                Message::ClockPong(p) => {
                                    let out = (p.seq, s.room_out, s.pictures_written);
                                    s.pongs_out.push_back(out);
                                    if s.pongs_out.len() > PONGS_OUT {
                                        s.pongs_out.pop_front();
                                    }
                                }
                                _ => {}
                            }
                            (m, s.queue.is_empty())
                        }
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
                let sent = w.send(&m).map_err(|e| e.is_timeout()).and_then(|_| if pong || last { w.flush().map_err(|e| matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut)) } else { Ok(()) });
                if let Err(timeout) = sent {
                    let mut s = sh.lock();
                    if timeout && !s.ended {
                        sh.cut(&mut s, format!("nothing could be written to the phone for {} s", life::SILENCE.as_secs()));
                    }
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
                // a phone that read nothing until now gets no END either: the connection ends now
                if s.queue.push(Message::HostEnd(Json::from_value(json!({"reason": reason})).expect("an object"))) {
                    s.sealed = true;
                    s.ended = true;
                    self.shared.cv.notify_all();
                }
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
