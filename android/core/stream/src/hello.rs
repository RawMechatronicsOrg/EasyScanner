//! `HELLO` (docs/STREAM.md, "The connection" and "`HELLO` (1 and 64)"): the
//! side that opened the connection sends its `HELLO` first, the other
//! answers with its own at once, and nothing else goes before both. A
//! `HELLO` of an unknown `schema`, of another `stream_id` or of the wrong
//! `role` is refused: the refusing side says why in its own `HELLO`
//! (`refused`) and closes. Each `HELLO` lists the types its side reads
//! (`accepts`); a side sends an optional type only to a side that lists it.

use std::io::{self, Read, Write};

use serde_json::{Map, Value, json};

use crate::framing::{Error, Reader, Writer};
use crate::message::{Json, Message, ProtocolError, Side, is_required, valid_stream_id};

/// The version this crate speaks.
pub const SCHEMA: &str = "easyscanner.stream.v1";

/// The types a side reads, from its `HELLO`'s `accepts`.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct Accepts([u64; 4]);

impl Accepts {
    pub fn of(types: &[u8]) -> Accepts {
        let mut a = Accepts::default();
        for &t in types {
            a.0[(t >> 6) as usize] |= 1 << (t & 63);
        }
        a
    }

    pub fn contains(&self, t: u8) -> bool {
        self.0[(t >> 6) as usize] & (1 << (t & 63)) != 0
    }

    pub fn types(&self) -> Vec<u8> {
        (0..=255u8).filter(|t| self.contains(*t)).collect()
    }

    /// A message of type `t` may go to the side that sent these: it is
    /// required of every side, or listed.
    pub fn may_send(&self, t: u8) -> bool {
        is_required(t) || self.contains(t)
    }
}

impl std::fmt::Debug for Accepts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.types()).finish()
    }
}

/// A `HELLO` that was read and passed [`Hello::check`].
#[derive(Clone, Debug, PartialEq)]
pub struct Hello {
    pub json: Json,
    pub side: Side,
    pub stream_id: String,
    pub accepts: Accepts,
}

/// Why a handshake did not end in two `HELLO`s.
#[derive(Debug)]
pub enum HandshakeError {
    /// The transport failed: a time limit (2 s for the `HELLO`), the other
    /// side gone.
    Io(io::Error),
    /// The other side broke the framing, or sent something other than its
    /// `HELLO` first.
    Protocol(ProtocolError),
    /// This side refused the other's `HELLO`, for this reason; where it was
    /// the answering side, its refusal has been sent.
    Refusing(String),
    /// The other side refused, for this reason.
    Refused(String),
}

impl std::fmt::Display for HandshakeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HandshakeError::Io(e) => write!(f, "{e}"),
            HandshakeError::Protocol(e) => write!(f, "{e}"),
            HandshakeError::Refusing(why) => write!(f, "refused the other side: {why}"),
            HandshakeError::Refused(why) => write!(f, "refused by the other side: {why}"),
        }
    }
}

impl std::error::Error for HandshakeError {}

impl From<Error> for HandshakeError {
    fn from(e: Error) -> Self {
        match e {
            Error::Io(e) => HandshakeError::Io(e),
            Error::Protocol(e) => HandshakeError::Protocol(e),
        }
    }
}

/// What a `HELLO` must say to be taken: its side, and the stream when this
/// side knows it already (hosted: both sides know it; phone-led: the phone
/// makes it).
#[derive(Clone, Debug)]
pub struct Expect<'a> {
    pub from: Side,
    pub stream_id: Option<&'a str>,
}

impl Hello {
    /// The other side's `HELLO`. `Err(HandshakeError::Refused)` when it is a
    /// refusal; `Err(HandshakeError::Refusing)` when this side refuses it:
    /// another `schema`, the wrong `role`, a `stream_id` that is not 12
    /// lower-case hex digits or not the one expected, an `accepts` that is
    /// not a list of types. `accepts` left out is taken as the required
    /// types alone.
    pub fn check(json: &Json, expect: &Expect<'_>) -> Result<Hello, HandshakeError> {
        let refusing = |why: String| Err(HandshakeError::Refusing(why));
        if let Some(why) = json.get("refused").filter(|v| !v.is_null()) {
            return Err(HandshakeError::Refused(why.as_str().map(str::to_owned).unwrap_or_else(|| why.to_string())));
        }
        match json.str("schema") {
            Some(SCHEMA) => {}
            Some(other) => return refusing(format!("schema {other} is unknown; this side speaks {SCHEMA}")),
            None => return refusing(format!("a HELLO without a schema; this side speaks {SCHEMA}")),
        }
        let role = expect.from.role();
        if json.str("role") != Some(role) {
            return refusing(format!("the HELLO's role is {}, not {role}", json.get("role").unwrap_or(&Value::Null)));
        }
        let Some(stream_id) = json.str("stream_id").filter(|s| valid_stream_id(s)) else {
            return refusing(format!("stream_id {} is not 12 lower-case hex digits", json.get("stream_id").unwrap_or(&Value::Null)));
        };
        if let Some(want) = expect.stream_id
            && want != stream_id
        {
            return refusing(format!("stream_id {stream_id} is another stream's; this one is {want}"));
        }
        let accepts = match json.get("accepts") {
            None => Accepts::default(),
            Some(Value::Array(a)) => {
                let mut types = Vec::with_capacity(a.len());
                for v in a {
                    match v.as_u64() {
                        Some(t) if t <= 255 => types.push(t as u8),
                        _ => return refusing(format!("accepts holds {v}, not a message type")),
                    }
                }
                Accepts::of(&types)
            }
            Some(other) => return refusing(format!("accepts is {other}, not a list of message types")),
        };
        Ok(Hello { json: json.clone(), side: expect.from, stream_id: stream_id.to_owned(), accepts })
    }

    /// The message that carries a `HELLO` of `side`: type 1 for the phone, 64 for the host.
    pub fn message(side: Side, json: Json) -> Message {
        match side {
            Side::Phone => Message::Hello(json),
            Side::Host => Message::HostHello(json),
        }
    }
}

/// A refusal: `schema`, `role` and `refused`, which is all a refusing side
/// says before it closes.
pub fn refusal(side: Side, why: &str) -> Json {
    Json::new(obj(json!({"schema": SCHEMA, "role": side.role(), "refused": why})))
}

/// A host's `HELLO` (docs/STREAM.md): `engine` `null` for a host that runs
/// none, `boot` its reference clock's name. `extra` keys are added.
pub fn host_hello(stream_id: &str, app_version: &str, accepts: &[u8], engine: Value, boot: u32, capture_id: &str, extra: Map<String, Value>) -> Json {
    let mut o = obj(json!({
        "schema": SCHEMA, "role": "host", "stream_id": stream_id,
        "app": "easyscanner-host", "app_version": app_version,
        "accepts": accepts, "engine": engine, "clock": {"boot": boot}, "capture_id": capture_id,
    }));
    o.extend(extra);
    Json::new(o)
}

/// A phone's `HELLO`, with what a phone adds (`device`, `video`, `clocks`,
/// `camera`, `imu`, `engine_camera`, `calibration`) in `extra`.
pub fn phone_hello(stream_id: &str, app_version: &str, accepts: &[u8], extra: Map<String, Value>) -> Json {
    let mut o = obj(json!({
        "schema": SCHEMA, "role": "phone", "stream_id": stream_id,
        "app": "easyscanner", "app_version": app_version, "accepts": accepts,
    }));
    o.extend(extra);
    Json::new(o)
}

fn obj(v: Value) -> Map<String, Value> {
    match v {
        Value::Object(o) => o,
        _ => unreachable!(),
    }
}

/// The other side's first message, which must be its `HELLO`.
fn read_hello<R: Read>(r: &mut Reader<R>) -> Result<Json, HandshakeError> {
    match r.read()? {
        Some(Message::Hello(j)) if r.from() == Side::Phone => Ok(j),
        Some(Message::HostHello(j)) if r.from() == Side::Host => Ok(j),
        Some(m) => Err(HandshakeError::Protocol(ProtocolError(format!(
            "the first message is of type {}, not HELLO",
            m.ty()
        )))),
        None => Err(HandshakeError::Io(io::Error::new(io::ErrorKind::UnexpectedEof, "the connection ended before a HELLO"))),
    }
}

/// The side that opened the connection: sends `mine` (as `r.from()`'s
/// other side) and reads the other's. A refusal of the other's `HELLO` is
/// not answered: this side has spoken already, and closes. The 2 s for the
/// answer are the transport's read timeout.
pub fn open<R: Read, W: Write>(r: &mut Reader<R>, w: &mut Writer<W>, mine: &Json, expect: &Expect<'_>) -> Result<Hello, HandshakeError> {
    w.send(&Hello::message(r.from().other(), mine.clone()))?;
    w.flush().map_err(HandshakeError::Io)?;
    let theirs = read_hello(r)?;
    Hello::check(&theirs, expect)
}

/// The side that accepted the connection: reads the opener's `HELLO` and
/// answers at once with `mine(&theirs)`, or, when it refuses (by
/// [`Hello::check`], or `mine` gives a reason), with a refusal, and returns
/// [`HandshakeError::Refusing`]: the caller then closes.
pub fn answer<R: Read, W: Write>(
    r: &mut Reader<R>,
    w: &mut Writer<W>,
    expect: &Expect<'_>,
    mine: impl FnOnce(&Hello) -> Result<Json, String>,
) -> Result<Hello, HandshakeError> {
    let me = r.from().other();
    let theirs = read_hello(r)?;
    let refuse = |w: &mut Writer<W>, why: String| -> HandshakeError {
        // the refusal is said if it can be; the connection ends either way
        let _ = w.send(&Hello::message(me, refusal(me, &why))).and_then(|_| w.flush().map_err(Error::Io));
        HandshakeError::Refusing(why)
    };
    let hello = match Hello::check(&theirs, expect) {
        Ok(h) => h,
        Err(HandshakeError::Refusing(why)) => return Err(refuse(w, why)),
        Err(e) => return Err(e),
    };
    match mine(&hello) {
        Ok(json) => {
            w.send(&Hello::message(me, json))?;
            w.flush().map_err(HandshakeError::Io)?;
            Ok(hello)
        }
        Err(why) => Err(refuse(w, why)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const ID: &str = "5f1c2a9e0b7d";

    fn phone() -> Json {
        phone_hello(ID, "0.7.0", &[64, 65, 66, 67, 68], Map::new())
    }

    fn host() -> Json {
        host_hello(ID, "0.1.0", &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], Value::Null, 7, "c1", Map::new())
    }

    fn with(j: &Json, key: &str, v: Value) -> Json {
        let mut o = j.object().clone();
        o.insert(key.into(), v);
        Json::new(o)
    }

    #[test]
    fn a_good_hello_is_taken_with_what_it_accepts() {
        let h = Hello::check(&phone(), &Expect { from: Side::Phone, stream_id: Some(ID) }).unwrap();
        assert_eq!(h.stream_id, ID);
        assert_eq!(h.accepts.types(), vec![64, 65, 66, 67, 68]);
        assert!(h.accepts.may_send(67) && h.accepts.may_send(74), "74 is required");
        assert!(!h.accepts.may_send(69), "69 is optional and not listed");
        let h = Hello::check(&host(), &Expect { from: Side::Host, stream_id: None }).unwrap();
        assert!(h.accepts.may_send(8) && h.accepts.may_send(10));
        // without accepts: the required types alone
        let mut o = phone().object().clone();
        o.remove("accepts");
        let h = Hello::check(&Json::new(o), &Expect { from: Side::Phone, stream_id: None }).unwrap();
        assert!(h.accepts.may_send(65) && !h.accepts.may_send(67));
    }

    #[test]
    fn a_wrong_hello_is_refused() {
        let e = Expect { from: Side::Phone, stream_id: Some(ID) };
        for (key, v) in [
            ("schema", json!("easyscanner.stream.v2")),
            ("schema", Value::Null),
            ("role", json!("host")),
            ("stream_id", json!("aaaaaaaaaaaa")),
            ("stream_id", json!("5F1C2A9E0B7D")),
            ("stream_id", json!(5)),
            ("accepts", json!([64, 256])),
            ("accepts", json!([64, -1])),
            ("accepts", json!("64")),
        ] {
            assert!(matches!(Hello::check(&with(&phone(), key, v.clone()), &e), Err(HandshakeError::Refusing(_))), "{key} {v}");
        }
        let r = refusal(Side::Host, "busy");
        assert!(matches!(Hello::check(&r, &e), Err(HandshakeError::Refused(w)) if w == "busy"));
        assert_eq!(r.text(), r#"{"refused":"busy","role":"host","schema":"easyscanner.stream.v1"}"#);
    }

    #[test]
    fn the_opener_speaks_first_and_the_other_answers() {
        // the phone opens (phone-led): its HELLO goes out first
        let mut out = Writer::new(Vec::new());
        let reply = crate::framing::encode(&Message::HostHello(host())).unwrap();
        let mut r = Reader::new(Cursor::new(reply), Side::Host);
        let h = open(&mut r, &mut out, &phone(), &Expect { from: Side::Host, stream_id: Some(ID) }).unwrap();
        assert_eq!(h.side, Side::Host);
        let mut sent = Reader::new(Cursor::new(out.get_ref().clone()), Side::Phone);
        assert_eq!(sent.read().unwrap(), Some(Message::Hello(phone())));

        // the host answers, echoing the phone's stream_id
        let mut out = Writer::new(Vec::new());
        let mut r = Reader::new(Cursor::new(crate::framing::encode(&Message::Hello(phone())).unwrap()), Side::Phone);
        let h = answer(&mut r, &mut out, &Expect { from: Side::Phone, stream_id: None }, |p| {
            Ok(host_hello(&p.stream_id, "0.1.0", &[1, 2], Value::Null, 1, "c", Map::new()))
        })
        .unwrap();
        assert_eq!(h.stream_id, ID);
        let mut sent = Reader::new(Cursor::new(out.get_ref().clone()), Side::Host);
        let Some(Message::HostHello(j)) = sent.read().unwrap() else { panic!() };
        assert_eq!(j.str("stream_id"), Some(ID));
    }

    #[test]
    fn the_answering_side_says_why_it_refuses() {
        let mut out = Writer::new(Vec::new());
        let mut r = Reader::new(Cursor::new(crate::framing::encode(&Message::HostHello(host())).unwrap()), Side::Host);
        let e = answer(&mut r, &mut out, &Expect { from: Side::Host, stream_id: Some("000000000000") }, |_| unreachable!());
        assert!(matches!(e, Err(HandshakeError::Refusing(_))));
        let mut sent = Reader::new(Cursor::new(out.get_ref().clone()), Side::Phone);
        let Some(Message::Hello(j)) = sent.read().unwrap() else { panic!() };
        assert!(j.str("refused").unwrap().contains("another stream"));
        assert_eq!(j.str("role"), Some("phone"));

        // a refusal of its own making: another connection holds the stream
        let mut out = Writer::new(Vec::new());
        let mut r = Reader::new(Cursor::new(crate::framing::encode(&Message::HostHello(host())).unwrap()), Side::Host);
        let e = answer(&mut r, &mut out, &Expect { from: Side::Host, stream_id: Some(ID) }, |_| Err("a host is connected".into()));
        assert!(matches!(e, Err(HandshakeError::Refusing(w)) if w == "a host is connected"));
    }

    #[test]
    fn anything_before_the_hello_ends_the_connection() {
        let mut out = Writer::new(Vec::new());
        let mut r = Reader::new(Cursor::new(crate::framing::encode(&Message::KeyFrame).unwrap()), Side::Host);
        assert!(matches!(open(&mut r, &mut out, &phone(), &Expect { from: Side::Host, stream_id: None }), Err(HandshakeError::Protocol(_))));
        let mut r = Reader::new(Cursor::new(Vec::new()), Side::Phone);
        assert!(matches!(answer(&mut r, &mut out, &Expect { from: Side::Phone, stream_id: None }, |_| unreachable!()), Err(HandshakeError::Io(_))));
    }
}
