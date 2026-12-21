//! The framing (docs/STREAM.md, "Framing"): every message, both ways, is a
//! `u32` little-endian `length` (the bytes after these four: the type and the
//! payload), a `u8` type, and `length − 1` bytes of payload. Over any
//! [`Read`] and [`Write`], blocking: a time limit is the transport's
//! (`TcpStream::set_read_timeout`), and any error of the transport ends the
//! connection, since a message read in part cannot be resumed.

use std::fmt;
use std::io::{self, Read, Write};

use crate::message::{Message, ProtocolError, Side, ty};

/// The longest `length` of every message but a `STILL`: 16 MiB.
pub const MAX_LENGTH: u32 = 16 << 20;
/// The longest `length` of a `STILL`, whose JPEG of a 50 to 200 megapixel
/// sensor can pass 16 MiB: 256 MiB.
pub const MAX_STILL_LENGTH: u32 = 256 << 20;
/// `length` and `type`.
pub const HEAD_BYTES: usize = 5;

/// The longest `length` a message of type `t` may have.
pub fn max_length(t: u8) -> u32 {
    if t == ty::STILL { MAX_STILL_LENGTH } else { MAX_LENGTH }
}

/// Why a connection ends: its transport failed (a time limit, the other
/// side gone, the end of the stream inside a message), or the other side
/// broke the protocol.
#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Protocol(ProtocolError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Protocol(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<ProtocolError> for Error {
    fn from(e: ProtocolError) -> Self {
        Error::Protocol(e)
    }
}

impl Error {
    /// The transport's read timed out: on a connection whose read timeout
    /// is the silence of docs/STREAM.md, the connection is lost.
    pub fn is_timeout(&self) -> bool {
        matches!(self, Error::Io(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut))
    }
}

/// A whole message as it goes on the wire: head and payload. Refused when a
/// reader would refuse it ([`Message::check`]).
pub fn encode(m: &Message) -> Result<Vec<u8>, ProtocolError> {
    m.check()?;
    let mut out = Vec::with_capacity(HEAD_BYTES + m.payload_len());
    out.extend_from_slice(&((m.payload_len() + 1) as u32).to_le_bytes());
    out.push(m.ty());
    m.write_payload(&mut out);
    Ok(out)
}

/// The messages one side sends, read from `inner`, one at a time.
pub struct Reader<R> {
    inner: R,
    from: Side,
    skipped: u64,
    bytes: u64,
}

impl<R: Read> Reader<R> {
    /// A reader of what `from` sends.
    pub fn new(inner: R, from: Side) -> Self {
        Reader { inner, from, skipped: 0, bytes: 0 }
    }

    /// The side whose messages it reads.
    pub fn from(&self) -> Side {
        self.from
    }

    /// Messages skipped by their length: of a type this version does not
    /// know, or not one `from` sends.
    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    /// Bytes read so far.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn get_ref(&self) -> &R {
        &self.inner
    }

    pub fn get_mut(&mut self) -> &mut R {
        &mut self.inner
    }

    /// The next message `from` sends that this version knows; `Ok(None)`
    /// when the connection ended between two messages. A `length` of 0, or
    /// over [`max_length`] of its type (checked before the payload is
    /// waited for), and a payload [`Message::decode`] refuses are
    /// [`Error::Protocol`]; the end of the connection inside a message is an
    /// [`io::ErrorKind::UnexpectedEof`].
    pub fn read(&mut self) -> Result<Option<Message>, Error> {
        loop {
            let mut len = [0u8; 4];
            let got = read_full(&mut self.inner, &mut len)?;
            if got == 0 {
                return Ok(None);
            }
            if got < len.len() {
                return Err(eof());
            }
            let length = u32::from_le_bytes(len);
            if length == 0 {
                return Err(ProtocolError("a message of length 0".into()).into());
            }
            if length > MAX_STILL_LENGTH {
                return Err(ProtocolError(format!("a message of length {length}, over {MAX_STILL_LENGTH}")).into());
            }
            let mut t = [0u8; 1];
            if read_full(&mut self.inner, &mut t)? < 1 {
                return Err(eof());
            }
            let t = t[0];
            let ours = self.from.sends(t);
            let limit = if ours { max_length(t) } else { MAX_LENGTH };
            if length > limit {
                return Err(ProtocolError(format!("a message of type {t} and length {length}, over {limit}")).into());
            }
            self.bytes += 4 + length as u64;
            let n = (length - 1) as usize;
            if !ours || crate::message::name(t).is_none() {
                let skipped = io::copy(&mut (&mut self.inner).take(n as u64), &mut io::sink())?;
                if skipped < n as u64 {
                    return Err(eof());
                }
                self.skipped += 1;
                continue;
            }
            let mut payload = vec![0u8; n];
            if read_full(&mut self.inner, &mut payload)? < n {
                return Err(eof());
            }
            match Message::decode(t, &payload)? {
                Some(m) => return Ok(Some(m)),
                None => self.skipped += 1,
            }
        }
    }
}

fn eof() -> Error {
    Error::Io(io::Error::new(io::ErrorKind::UnexpectedEof, "the connection ended inside a message"))
}

/// Reads until `buf` is full or the stream ends; how much it got.
fn read_full<R: Read>(r: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut got = 0;
    while got < buf.len() {
        match r.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(got)
}

/// Messages written to `inner`, each in one `write_all`. Nothing is flushed
/// until [`Writer::flush`].
pub struct Writer<W> {
    inner: W,
    bytes: u64,
    messages: u64,
}

impl<W: Write> Writer<W> {
    pub fn new(inner: W) -> Self {
        Writer { inner, bytes: 0, messages: 0 }
    }

    /// Writes `m`; a message a reader would refuse is not written
    /// ([`Error::Protocol`]).
    pub fn send(&mut self, m: &Message) -> Result<(), Error> {
        let bytes = encode(m)?;
        self.inner.write_all(&bytes)?;
        self.bytes += bytes.len() as u64;
        self.messages += 1;
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }

    /// Bytes written so far.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn messages(&self) -> u64 {
        self.messages
    }

    pub fn get_ref(&self) -> &W {
        &self.inner
    }

    pub fn get_mut(&mut self) -> &mut W {
        &mut self.inner
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{ClockPing, Json};
    use std::io::Cursor;

    fn end(reason: &str) -> Message {
        Message::End(Json::from_value(serde_json::json!({"reason": reason})).unwrap())
    }

    #[test]
    fn messages_follow_each_other_and_the_end_between_them_is_clean() {
        let mut w = Writer::new(Vec::new());
        w.send(&Message::ClockPing(ClockPing { seq: 1, t1_ns: 2 })).unwrap();
        w.send(&end("x")).unwrap();
        assert_eq!(w.messages(), 2);
        let bytes = w.get_ref().clone();
        assert_eq!(&bytes[..5], &[13, 0, 0, 0, 5]);
        let mut r = Reader::new(Cursor::new(bytes), Side::Phone);
        assert_eq!(r.read().unwrap(), Some(Message::ClockPing(ClockPing { seq: 1, t1_ns: 2 })));
        assert_eq!(r.read().unwrap(), Some(end("x")));
        assert_eq!(r.read().unwrap(), None);
        assert_eq!(r.bytes(), 4 + 13 + 4 + 1 + 14);
    }

    #[test]
    fn the_end_inside_a_message_is_an_error() {
        for cut in [1, 3, 4, 5, 10] {
            let bytes = encode(&end("x")).unwrap();
            let mut r = Reader::new(Cursor::new(bytes[..cut].to_vec()), Side::Phone);
            match r.read() {
                Err(Error::Io(e)) => assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "cut at {cut}"),
                other => panic!("cut at {cut}: {other:?}"),
            }
        }
    }

    #[test]
    fn lengths_past_the_limits_are_refused_before_the_payload() {
        let head = |length: u32, t: u8| {
            let mut b = length.to_le_bytes().to_vec();
            b.push(t);
            b
        };
        let refused = |b: Vec<u8>, from| matches!(Reader::new(Cursor::new(b), from).read(), Err(Error::Protocol(_)));
        assert!(refused(vec![0, 0, 0, 0], Side::Phone));
        assert!(refused(head(MAX_LENGTH + 1, ty::FRAME), Side::Phone));
        assert!(refused(head(MAX_LENGTH + 1, 12), Side::Phone), "a type it skips is limited too");
        assert!(refused(head(MAX_STILL_LENGTH + 1, ty::STILL), Side::Phone));
        // a STILL may be longer than 16 MiB: the reader waits for its payload
        assert!(!refused(head(MAX_LENGTH + 1, ty::STILL), Side::Phone));
        assert!(!refused(head(MAX_STILL_LENGTH, ty::STILL), Side::Phone));
        // but type 8 is not the host's, so from a host it is limited as any other
        assert!(refused(head(MAX_LENGTH + 1, ty::STILL), Side::Host));
        assert!(!refused(head(MAX_LENGTH, ty::FRAME), Side::Phone));
    }

    #[test]
    fn a_message_too_long_to_read_is_not_written() {
        let big = Message::CodecConfig(vec![0; MAX_LENGTH as usize]);
        assert!(encode(&big).is_err());
        let fits = Message::CodecConfig(vec![0; MAX_LENGTH as usize - 1]);
        assert_eq!(encode(&fits).unwrap().len(), MAX_LENGTH as usize + 4);
        let still = Message::Still(crate::message::Still {
            meta: Json::parse(b"{}").unwrap(),
            jpeg: vec![0; MAX_LENGTH as usize + 10],
        });
        assert!(encode(&still).is_ok());
    }

    #[test]
    fn types_it_does_not_read_are_skipped_by_their_length() {
        let mut b = Vec::new();
        for (t, payload) in [(12u8, &[1u8, 2, 3][..]), (200, &[][..]), (ty::KEY_FRAME, &[][..]), (ty::RESULT, &[0; 12][..])] {
            b.extend_from_slice(&(payload.len() as u32 + 1).to_le_bytes());
            b.push(t);
            b.extend_from_slice(payload);
        }
        b.extend_from_slice(&encode(&end("")).unwrap());
        let mut r = Reader::new(Cursor::new(b.clone()), Side::Phone);
        assert_eq!(r.read().unwrap(), Some(end("")));
        assert_eq!(r.skipped(), 4);
        // a host's reader reads the host's types
        let mut r = Reader::new(Cursor::new(b), Side::Host);
        assert_eq!(r.read().unwrap(), Some(Message::KeyFrame));
        assert!(matches!(r.read().unwrap(), Some(Message::Result(_))));
        assert_eq!(r.read().unwrap(), None);
        assert_eq!(r.skipped(), 3);
    }
}
