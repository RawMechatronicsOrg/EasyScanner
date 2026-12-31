//! The probe's two ways of meeting a phone (docs/STREAM.md, "Two ways to
//! connect"): [`hosted`], the PC connects to a phone in hosted mode after
//! `POST /stream/open`, and [`serve`], the phone connects to the PC
//! (phone-led, as with `adb reverse tcp:8090 tcp:8090`). Either way the
//! probe plays a host without an engine: its `HELLO`, the pongs (answered
//! by `easyscanner_stream::link`'s reading thread, `t3_us` stamped by its
//! writer), `COMMAND`s answered `refused`, and, when asked, a `RESULT` of
//! the frame's size alone for each frame, so the phone times its draw.
//!
//! Each message's arrival is the PC clock when its last byte was read; the
//! connection's socket is read without a buffer in between, through
//! [`Timed`], which also notes when a message's first byte was read.

use std::io::{self, Read};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use easyscanner_stream::clock::RefClock;
use easyscanner_stream::framing::{Reader, Writer};
use easyscanner_stream::hello::{self, Expect, Hello};
use easyscanner_stream::life;
use easyscanner_stream::link::{Event, HostLink};
use easyscanner_stream::message::{Json, Message, Side, valid_stream_id};
use serde_json::{Map, Value, json};

use crate::http;
use crate::record::{self, Recorder};
use crate::stats;
use crate::trial::{Script, Told, Trial};

/// The types the probe reads: all of the phone's.
const ACCEPTS: [u8; 11] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
/// No first byte noted since the last message.
const NONE: i64 = i64::MIN;
/// The first connection is tried, or waited for, this long.
const FIRST_CONNECTION: Duration = Duration::from_secs(15);

/// What both ways share.
#[derive(Clone, Debug)]
pub struct Options {
    /// How long to stream, from the first connection.
    pub seconds: f64,
    /// Where the files go.
    pub out: PathBuf,
    /// Send each frame a `RESULT` of its size alone, so the phone's
    /// `STATUS` says how old a result is when drawn (`result_latency_ms`).
    pub echo_results: bool,
    /// Write the film's elementary stream (`video.hevc` or `video.h264`).
    pub save_video: bool,
    /// No line each second.
    pub quiet: bool,
    /// A room and a way through it, for a phone that draws them over its picture ([`crate::trial`]).
    pub trial: Option<PathBuf>,
    /// The port of 127.0.0.1 on which a program that draws the room for the phone hears where it is ([`crate::eye`]).
    pub view: Option<u16>,
}

/// Hosted: the phone and what to ask of it.
#[derive(Clone, Debug)]
pub struct Hosted {
    /// `http://<phone>:<port>`.
    pub url: String,
    /// `POST /lock` first (once more on a `503`) with this body: `{}`,
    /// `{"iso": n}` or `{"exposure_ns": n}`.
    pub lock: Option<Value>,
    /// `POST /stream/close` first: a stream an earlier run left open.
    pub close_first: bool,
    /// The `/stream/open` body.
    pub open: Map<String, Value>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The connection's socket, read as it is: each read that brings bytes
/// notes the PC clock in `first` unless a time is there already; the
/// message handler takes it, so it holds when the next message's first
/// byte came.
pub struct Timed {
    stream: TcpStream,
    clock: RefClock,
    first: Arc<AtomicI64>,
}

impl Read for Timed {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.stream.read(buf)?;
        if n > 0 {
            let _ = self.first.compare_exchange(NONE, self.clock.now_us(), Ordering::SeqCst, Ordering::SeqCst);
        }
        Ok(n)
    }
}

/// A connection whose `HELLO`s are done.
struct Conn {
    stream: TcpStream,
    reader: Reader<Timed>,
    hello: Hello,
    first: Arc<AtomicI64>,
}

fn timed(s: &TcpStream, clock: &RefClock) -> io::Result<(Reader<Timed>, Writer<TcpStream>, Arc<AtomicI64>)> {
    let first = Arc::new(AtomicI64::new(NONE));
    let r = Reader::new(Timed { stream: s.try_clone()?, clock: clock.clone(), first: first.clone() }, Side::Phone);
    Ok((r, Writer::new(s.try_clone()?), first))
}

/// The probe's `HELLO`: a host without an engine.
fn probe_hello(stream_id: &str, clock: &RefClock) -> Json {
    let mut extra = Map::new();
    extra.insert("app".into(), json!("easyscanner-probe"));
    hello::host_hello(stream_id, env!("CARGO_PKG_VERSION"), &ACCEPTS, Value::Null, clock.boot, &format!("probe-{stream_id}"), extra)
}

/// Hosted: one attempt at the phone's stream port, the probe's `HELLO` first.
fn connect(addr: SocketAddr, stream_id: &str, clock: &RefClock) -> Result<Conn, String> {
    let s = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).map_err(|e| format!("{addr}: {e}"))?;
    let io = |e: io::Error| format!("{addr}: {e}");
    s.set_nodelay(true).map_err(io)?;
    s.set_read_timeout(Some(life::HELLO_WAIT)).map_err(io)?;
    let (mut r, mut w, first) = timed(&s, clock).map_err(io)?;
    let hello = hello::open(&mut r, &mut w, &probe_hello(stream_id, clock), &Expect { from: Side::Phone, stream_id: Some(stream_id) })
        .map_err(|e| format!("{addr}: {e}"))?;
    first.store(NONE, Ordering::SeqCst);
    Ok(Conn { stream: s, reader: r, hello, first })
}

/// Phone-led: a connection the phone opened; its `HELLO` first. A second
/// phone (another `stream_id`) is refused.
fn answer(s: TcpStream, clock: &RefClock, known: Option<&str>) -> Result<Conn, String> {
    let peer = s.peer_addr().map_or_else(|_| "?".to_owned(), |a| a.to_string());
    let io = |e: io::Error| format!("{peer}: {e}");
    s.set_nonblocking(false).map_err(io)?;
    s.set_nodelay(true).map_err(io)?;
    s.set_read_timeout(Some(life::HELLO_WAIT)).map_err(io)?;
    let (mut r, mut w, first) = timed(&s, clock).map_err(io)?;
    let hello = hello::answer(&mut r, &mut w, &Expect { from: Side::Phone, stream_id: None }, |p| match known {
        Some(id) if id != p.stream_id => Err(format!("this probe takes one phone, the one of stream {id}")),
        _ => Ok(probe_hello(&p.stream_id, clock)),
    })
    .map_err(|e| format!("{peer}: {e}"))?;
    first.store(NONE, Ordering::SeqCst);
    Ok(Conn { stream: s, reader: r, hello, first })
}

/// Starts the connection's threads, every message going into `rec`.
fn start(c: Conn, rec: &Arc<Mutex<Recorder>>, clock: &RefClock, echo_results: bool, trial: Option<Arc<Trial>>) -> Result<HostLink, String> {
    if let Some(t) = &trial {
        t.connected(&c.hello.json);
    }
    let n = lock(rec).connected(&c.hello.stream_id, &c.hello.json);
    let (rec, first) = (rec.clone(), c.first);
    let film = trial.as_ref().map(|t| t.film.clone());
    let link = HostLink::start(c.reader, &c.stream, c.hello.accepts, clock.clone(), move |ev, tx| match ev {
        Event::Message(m, t_us) => {
            let t_first = match first.swap(NONE, Ordering::SeqCst) {
                NONE => t_us,
                t => t.min(t_us),
            };
            let told = trial.as_ref().and_then(|_| Told::of(&m));
            let reply = lock(&rec).message(m, n, t_first, t_us, echo_results);
            if let (Some(t), Some(told)) = (&trial, told) {
                t.message(&told, tx);
            }
            if let Some(reply) = reply {
                let result = matches!(reply, Message::Result(_));
                if tx.send(reply) && result {
                    lock(&rec).results_sent += 1;
                }
            }
        }
        Event::Closed(why) => lock(&rec).closed(n, why),
    })
    .map_err(|e| format!("the connection's threads: {e}"))?;
    if let Some(f) = film {
        let to = link.sender();
        f.begin(move |p| to.picture(p));
    }
    Ok(link)
}

/// Streams until `o.seconds` past the first connection, or the phone's
/// `END`: `next` is asked for a connection while there is none (hosted) or
/// all along (phone-led; a new one replaces the one there is). `finish`
/// ends what is left. The final numbers are written into `o.out`.
fn drive(
    o: &Options,
    mode: &str,
    clock: &RefClock,
    rec: &Arc<Mutex<Recorder>>,
    mut next: impl FnMut(bool) -> Option<Conn>,
    finish: impl FnOnce(Option<HostLink>),
) -> Result<Value, String> {
    let trial = o.trial.as_deref().map(Script::read).transpose()?.map(Trial::start);
    if let (Some(t), Some(port)) = (&trial, o.view) {
        crate::eye::serve(port, t.film.clone())?;
    }
    let t0 = Instant::now();
    let mut started: Option<Instant> = None;
    let mut link: Option<HostLink> = None;
    let mut ticks = 0u64;
    let failed = loop {
        if link.as_ref().is_some_and(HostLink::is_over) {
            link = None;
        }
        let elapsed = started.map(|s| s.elapsed().as_secs_f64());
        if elapsed.is_some_and(|e| e >= o.seconds) || lock(rec).phone_end.is_some() {
            break None;
        }
        if started.is_none() && t0.elapsed() >= FIRST_CONNECTION {
            break Some(format!("no connection with the phone within {} s", FIRST_CONNECTION.as_secs()));
        }
        if let Some(c) = next(link.is_some()) {
            if let Some(old) = link.take() {
                old.abort();
            }
            match start(c, rec, clock, o.echo_results, trial.clone()) {
                Ok(l) => {
                    link = Some(l);
                    if started.is_none() {
                        started = Some(Instant::now());
                        eprintln!("connected; streaming for {} s", o.seconds);
                    }
                }
                Err(e) => eprintln!("{e}"),
            }
        }
        if let Some(e) = elapsed
            && e >= (ticks + 1) as f64
        {
            ticks += 1;
            if !o.quiet {
                let r = lock(rec);
                let fit = stats::clock_fit(&r.exchanges);
                eprintln!("{}", r.line(fit.as_ref(), clock.now_us(), e));
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    finish(link);
    if let Some(t) = trial {
        let (poses, pieces) = t.end();
        eprintln!("trial: {poses} poses and {pieces} pieces sent");
    }
    if let Some(e) = failed {
        return Err(e);
    }
    let r = lock(rec);
    let fit = stats::clock_fit(&r.exchanges);
    let summary = r.summary(fit.as_ref(), mode, started.map_or(0.0, |s| s.elapsed().as_secs_f64()));
    r.write(&o.out, fit.as_ref(), &summary).map_err(|e| format!("{}: {e}", o.out.display()))?;
    println!("{}", record::text(&summary));
    println!("files: {}", o.out.display());
    Ok(summary)
}

fn recorder(o: &Options, codec: Option<&str>) -> Result<Arc<Mutex<Recorder>>, String> {
    let mut r = Recorder::default();
    if o.save_video {
        std::fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
        let ext = if codec == Some("video/avc") { "h264" } else { "hevc" };
        let p = o.out.join(format!("video.{ext}"));
        r.save_video(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(Arc::new(Mutex::new(r)))
}

/// `POST path` with `body`, a `200` expected.
fn post(addr: SocketAddr, path: &str, body: &Value, timeout: Duration) -> Result<Value, String> {
    let (status, v) = http::request(addr, "POST", path, Some(body), timeout)?;
    if status != 200 {
        return Err(format!("POST {path}: {status} {}", http::error_text(&v)));
    }
    Ok(v)
}

/// Hosted: lock if asked, open the stream, connect to it, stream for
/// `o.seconds`, close it with `POST /stream/close`. The summary.
pub fn hosted(o: &Options, h: &Hosted) -> Result<Value, String> {
    let addr = http::parse_url(&h.url)?;
    if h.close_first {
        let v = post(addr, "/stream/close", &json!({}), Duration::from_secs(10))?;
        eprintln!("/stream/close first: {v}");
    }
    if let Some(hint) = &h.lock {
        let lock_once = || http::request(addr, "POST", "/lock", Some(hint), Duration::from_secs(20));
        let (mut status, mut v) = lock_once()?;
        if status == 503 {
            eprintln!("/lock: 503 {}: once more", http::error_text(&v));
            (status, v) = lock_once()?;
        }
        if status != 200 {
            return Err(format!("POST /lock: {status} {}", http::error_text(&v)));
        }
        eprintln!("locked: {}", v.get("profile").unwrap_or(&Value::Null));
    }
    let open = post(addr, "/stream/open", &Value::Object(h.open.clone()), Duration::from_secs(20))?;
    let stream_id = open.get("stream_id").and_then(Value::as_str).unwrap_or("").to_owned();
    let close = |why: &str| match post(addr, "/stream/close", &json!({"stream_id": stream_id}), Duration::from_secs(10)) {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("{why}: {e}");
            None
        }
    };
    if !valid_stream_id(&stream_id) {
        close("/stream/close");
        return Err(format!("/stream/open answered stream_id {:?}, not 12 lower-case hex digits", open.get("stream_id")));
    }
    let port = open.get("port").and_then(Value::as_u64).map_or(life::STREAM_PORT, |p| p as u16);
    let stream_addr = SocketAddr::new(addr.ip(), port);
    eprintln!("stream {stream_id} open; connecting to {stream_addr}");
    let codec = open.get("camera").and_then(|c| c.get("codec")).and_then(Value::as_str);
    let rec = match recorder(o, codec) {
        Ok(r) => r,
        Err(e) => {
            close("/stream/close");
            return Err(e);
        }
    };
    lock(&rec).open = Some(open.clone());
    let clock = RefClock::new();
    let mut last_try: Option<Instant> = None;
    let next = |alive: bool| {
        if alive || last_try.is_some_and(|t| t.elapsed() < life::RECONNECT) {
            return None;
        }
        last_try = Some(Instant::now());
        connect(stream_addr, &stream_id, &clock).map_err(|e| eprintln!("connecting: {e}")).ok()
    };
    let rec2 = rec.clone();
    let finish = |link: Option<HostLink>| {
        // the phone sends what waits, its last STATUS and END; the link reads them while the close waits
        let closed = close("/stream/close");
        if let Some(l) = link {
            l.wait_over(life::SILENCE);
        }
        lock(&rec2).close = closed;
    };
    drive(o, "hosted", &clock, &rec, next, finish)
}

/// Phone-led: listens on `bind` for one phone.
pub fn serve(o: &Options, bind: SocketAddr) -> Result<Value, String> {
    let l = TcpListener::bind(bind).map_err(|e| format!("{bind}: {e}"))?;
    serve_on(o, l)
}

/// Phone-led, on a listener of the caller's: streams `o.seconds` from the
/// phone's first connection, then ends with the probe's `END`.
pub fn serve_on(o: &Options, listener: TcpListener) -> Result<Value, String> {
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let at = listener.local_addr().map_err(|e| e.to_string())?;
    eprintln!("listening on {at} for a phone (adb reverse tcp:{0} tcp:{0}, then the phone's engine address 127.0.0.1:{0})", at.port());
    let clock = RefClock::new();
    let rec = recorder(o, None)?;
    let rec2 = rec.clone();
    let next = |_alive: bool| match listener.accept() {
        Ok((s, _)) => {
            let known = lock(&rec2).stream_id.clone();
            answer(s, &clock, known.as_deref()).map_err(|e| eprintln!("a connection: {e}")).ok()
        }
        Err(e) if e.kind() == io::ErrorKind::WouldBlock => None,
        Err(e) => {
            eprintln!("accept: {e}");
            None
        }
    };
    let finish = |link: Option<HostLink>| {
        if let Some(l) = link {
            l.end("done");
        }
    };
    drive(o, "phone-led", &clock, &rec, next, finish)
}

/// A folder for a run's files: `probe-<seconds since 1970>` here.
pub fn default_out() -> PathBuf {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    Path::new(&format!("probe-{s}")).to_path_buf()
}
