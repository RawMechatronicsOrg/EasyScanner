//! The messages of `easyscanner.stream.v1` (docs/STREAM.md, "Messages"):
//! every type of both directions, its payload as a struct, and the codec
//! from one to the other. Little-endian, packed, no padding. The framing
//! around a payload (its length and type) is [`crate::framing`].

use std::fmt;

use serde_json::{Map, Value};

/// The message types. 1–63 go from the phone to the host, 64–127 from the
/// host to the phone; 128–255 are for experiments and never in a release.
pub mod ty {
    pub const HELLO: u8 = 1;
    pub const FRAME: u8 = 2;
    pub const CODEC_CONFIG: u8 = 3;
    pub const IMU: u8 = 4;
    pub const CLOCK_PING: u8 = 5;
    pub const CLOCK_DONE: u8 = 6;
    pub const STATUS: u8 = 7;
    pub const STILL: u8 = 8;
    pub const CONFIG: u8 = 9;
    pub const COMMAND: u8 = 10;
    pub const END: u8 = 11;
    /// Reserved, not specified: a depth frame.
    pub const DEPTH: u8 = 12;
    /// Reserved, not specified: an unencoded frame.
    pub const RAW_FRAME: u8 = 13;

    pub const HOST_HELLO: u8 = 64;
    pub const CLOCK_PONG: u8 = 65;
    pub const KEY_FRAME: u8 = 66;
    pub const RESULT: u8 = 67;
    pub const CLOUD: u8 = 68;
    pub const STILL_REQUEST: u8 = 69;
    pub const COMMAND_ANSWER: u8 = 70;
    pub const MESSAGES: u8 = 71;
    pub const CALIBRATION: u8 = 72;
    pub const HOST_STATUS: u8 = 73;
    pub const HOST_END: u8 = 74;
    pub const POSE: u8 = 75;
    pub const ROOM: u8 = 76;
    pub const PICTURE: u8 = 77;
}

/// The two ends of a stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    Phone,
    Host,
}

impl Side {
    /// `ty` is a type this side sends: 1–63 the phone's, 64–127 the host's.
    pub fn sends(self, ty: u8) -> bool {
        match self {
            Side::Phone => (1..=63).contains(&ty),
            Side::Host => (64..=127).contains(&ty),
        }
    }

    pub fn other(self) -> Side {
        match self {
            Side::Phone => Side::Host,
            Side::Host => Side::Phone,
        }
    }

    /// The `role` of its `HELLO`.
    pub fn role(self) -> &'static str {
        match self {
            Side::Phone => "phone",
            Side::Host => "host",
        }
    }
}

/// The name of a type this version knows, `None` for any other.
pub fn name(t: u8) -> Option<&'static str> {
    Some(match t {
        ty::HELLO | ty::HOST_HELLO => "HELLO",
        ty::FRAME => "FRAME",
        ty::CODEC_CONFIG => "CODEC_CONFIG",
        ty::IMU => "IMU",
        ty::CLOCK_PING => "CLOCK_PING",
        ty::CLOCK_DONE => "CLOCK_DONE",
        ty::STATUS => "STATUS",
        ty::STILL => "STILL",
        ty::CONFIG => "CONFIG",
        ty::COMMAND => "COMMAND",
        ty::END | ty::HOST_END => "END",
        ty::CLOCK_PONG => "CLOCK_PONG",
        ty::KEY_FRAME => "KEY_FRAME",
        ty::RESULT => "RESULT",
        ty::CLOUD => "CLOUD",
        ty::STILL_REQUEST => "STILL_REQUEST",
        ty::COMMAND_ANSWER => "COMMAND_ANSWER",
        ty::MESSAGES => "MESSAGES",
        ty::CALIBRATION => "CALIBRATION",
        ty::HOST_STATUS => "HOST_STATUS",
        ty::POSE => "POSE",
        ty::ROOM => "ROOM",
        ty::PICTURE => "PICTURE",
        _ => return None,
    })
}

/// Required of every phone and every host, each for its direction: 1–7, 11,
/// 64–66 and 74. A side sends any other type only to a side whose `HELLO`
/// lists it in `accepts`.
pub fn is_required(t: u8) -> bool {
    matches!(t, 1..=7 | 11 | 64..=66 | 74)
}

/// What the other side sent breaks the protocol: the connection ends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtocolError(pub String);

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ProtocolError {}

fn refuse<T>(why: impl Into<String>) -> Result<T, ProtocolError> {
    Err(ProtocolError(why.into()))
}

/// A JSON payload: one object, UTF-8, no byte-order mark. Kept as the text
/// that came, so that it goes out again byte for byte, with the object parsed
/// beside it. Two are equal when their texts are.
#[derive(Clone, Debug)]
pub struct Json {
    text: String,
    object: Map<String, Value>,
}

impl PartialEq for Json {
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

impl Json {
    /// The payload as it came: refused unless it is UTF-8 without a
    /// byte-order mark and holds one JSON object.
    pub fn parse(bytes: &[u8]) -> Result<Json, ProtocolError> {
        if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
            return refuse("JSON with a byte-order mark");
        }
        let text = match std::str::from_utf8(bytes) {
            Ok(t) => t,
            Err(e) => return refuse(format!("JSON that is not UTF-8: {e}")),
        };
        match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(object)) => Ok(Json { text: text.to_owned(), object }),
            Ok(_) => refuse("JSON that is not an object"),
            Err(e) => refuse(format!("JSON that does not parse: {e}")),
        }
    }

    /// An object of one's own, written compactly.
    pub fn new(object: Map<String, Value>) -> Json {
        let text = serde_json::to_string(&object).expect("a map of JSON values writes");
        Json { text, object }
    }

    /// `value` when it is an object; `None` for anything else.
    pub fn from_value(value: Value) -> Option<Json> {
        match value {
            Value::Object(o) => Some(Json::new(o)),
            _ => None,
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn object(&self) -> &Map<String, Value> {
        &self.object
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.object.get(key)
    }

    /// The string at `key`, `None` when there is none or it is not a string.
    pub fn str(&self, key: &str) -> Option<&str> {
        self.object.get(key).and_then(Value::as_str)
    }

    /// The integer at `key` (a JSON number without a fraction that fits an `i64`).
    pub fn i64(&self, key: &str) -> Option<i64> {
        self.object.get(key).and_then(Value::as_i64)
    }
}

/// `FRAME` (2): one encoded frame and its capture result.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    /// The encoder's presentation time, as it gave it, on `video_timebase`.
    pub pts_us: i64,
    /// Bit 0: a key frame. A reader ignores bits it does not know.
    pub flags: u32,
    /// The frame's record: the keys of a sidecar record, `ts_ns` first.
    pub record: Json,
    /// The access unit as the encoder gave it: Annex B, start codes included.
    pub access_unit: Vec<u8>,
}

impl Frame {
    pub const FLAG_KEY: u32 = 1;
    /// `pts_us`, `flags` and `r` before the record.
    pub const HEAD: usize = 16;

    pub fn is_key(&self) -> bool {
        self.flags & Self::FLAG_KEY != 0
    }

    /// The frame's time, camera clock: its record's `ts_ns`, which a frame
    /// that is read always has.
    pub fn ts_ns(&self) -> Option<i64> {
        self.record.i64("ts_ns")
    }
}

/// One record of `IMU` (4), of `easyscanner.imu.v1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuSample {
    /// `CLOCK_BOOTTIME`, ns.
    pub t_ns: i64,
    /// 1 gyroscope, 2 accelerometer, 3 and 4 their uncalibrated readings.
    pub kind: u32,
    pub v: [f32; 3],
}

impl ImuSample {
    pub const BYTES: usize = 24;
}

/// `CLOCK_PING` (5): its `t1_ns` is stamped, on the camera clock, just
/// before it is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockPing {
    pub seq: u32,
    pub t1_ns: i64,
}

impl ClockPing {
    pub const BYTES: usize = 12;
}

/// `CLOCK_PONG` (65): the ping's `seq` and `t1_ns` echoed, the reference
/// clock once the ping was read (`t2_us`) and just before the pong is
/// written (`t3_us`), and the reference's `boot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockPong {
    pub seq: u32,
    pub t1_ns: i64,
    pub t2_us: i64,
    pub t3_us: i64,
    pub boot: u32,
}

impl ClockPong {
    pub const BYTES: usize = 32;
}

/// `CLOCK_DONE` (6): a finished exchange, `t4_ns` the camera clock once the
/// whole pong was read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockDone {
    pub seq: u32,
    pub t1_ns: i64,
    pub t2_us: i64,
    pub t3_us: i64,
    pub t4_ns: i64,
    pub boot: u32,
}

impl ClockDone {
    pub const BYTES: usize = 40;
}

/// `STILL` (8): a full-resolution still the host asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct Still {
    /// A `stills.jsonl` line without `n` and `file`, plus `error`.
    pub meta: Json,
    /// The camera's JPEG; empty for a still that failed.
    pub jpeg: Vec<u8>,
}

impl Still {
    /// Why the still failed, `None` when it did not.
    pub fn error(&self) -> Option<&str> {
        self.meta.str("error")
    }
}

/// `RESULT` (67): one processed frame's `float[]`, as the engine made it.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameOut {
    /// The frame's `ts_ns`, camera clock.
    pub ts_ns: i64,
    /// How many of `floats` are the header (the host engine's `frame_out::h::LEN`).
    pub header_len: u32,
    /// The header, then the layers. Compared bit for bit: a slot not given is NaN.
    pub floats: Vec<f32>,
}

impl FrameOut {
    pub const HEAD: usize = 12;

    fn same(&self, other: &Self) -> bool {
        self.ts_ns == other.ts_ns
            && self.header_len == other.header_len
            && self.floats.len() == other.floats.len()
            && self.floats.iter().zip(&other.floats).all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

/// One dot of a `CLOUD`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dot {
    /// Board frame, mm.
    pub p: [f32; 3],
    /// 0 pending, 1 confirmed, 2 one viewpoint more, 3 two or more more.
    pub level: u8,
}

/// `CLOUD` (68): the engine's live preview of the cloud; it replaces the one before it whole.
#[derive(Clone, Debug, PartialEq)]
pub struct Cloud {
    /// The frame at which the engine sampled it.
    pub ts_ns: i64,
    pub dots: Vec<Dot>,
}

impl Cloud {
    /// The phone draws none of more dots.
    pub const MOST: usize = 4000;
    pub const HEAD: usize = 12;
    pub const DOT_BYTES: usize = 16;
}

/// `POSE` (75): where a frame was taken from, in the room that `ROOM` brings.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pose {
    /// The frame's `ts_ns`, camera clock.
    pub ts_ns: i64,
    /// [`Pose::KNOWN`], [`Pose::APART`], [`Pose::GYRO`]; a reader ignores bits it does not know.
    pub flags: u32,
    /// The room's number: only pieces of the same go with it.
    pub room: u32,
    /// Rises each time the way was mended, and the pose moved with it.
    pub mended: u32,
    /// Camera to room, w, x, y, z; the camera's x right in the picture as it is filmed, y down, z ahead.
    pub turn: [f32; 4],
    /// The camera's place, m, z up.
    pub place: [f32; 3],
    /// How fast it goes, m/s, in the room.
    pub going: [f32; 3],
    /// How fast it turns, rad/s, about the camera's own axes.
    pub turning: [f32; 3],
    /// How far off it may be, mm, 1 sigma.
    pub unsure_mm: f32,
    /// The picture that `lens` is of, px.
    pub size: [u32; 2],
    /// fx, fy, cx, cy, px; the middle of the first pixel is 0, 0.
    pub lens: [f32; 4],
    /// k1, k2, p1, p2, k3, as OpenCV has them.
    pub bend: [f32; 5],
    /// With [`Pose::GYRO`]: what takes a reading of the gyroscope to the camera's axes, w, x, y, z,
    pub gyro: [f32; 4],
    /// and how much later than a frame's `ts_ns` the sensor's clock has its moment, ms.
    pub gyro_ms: f32,
}

impl Pose {
    /// `turn`, `place`, `going`, `turning` and `unsure_mm` hold. Without it the tracker has lost its way, or has not begun.
    pub const KNOWN: u32 = 1;
    /// The way goes on, but nobody knows yet where in the room this part of it lies.
    pub const APART: u32 = 2;
    /// `gyro` and `gyro_ms` hold.
    pub const GYRO: u32 = 4;
    pub const BYTES: usize = 140;

    fn floats(&self) -> ([f32; 14], [f32; 14]) {
        let mut a = [0.0; 14];
        a[..4].copy_from_slice(&self.turn);
        a[4..7].copy_from_slice(&self.place);
        a[7..10].copy_from_slice(&self.going);
        a[10..13].copy_from_slice(&self.turning);
        a[13] = self.unsure_mm;
        let mut b = [0.0; 14];
        b[..4].copy_from_slice(&self.lens);
        b[4..9].copy_from_slice(&self.bend);
        b[9..13].copy_from_slice(&self.gyro);
        b[13] = self.gyro_ms;
        (a, b)
    }

    fn same(&self, o: &Self) -> bool {
        let bits = |p: &Self| {
            let (a, b) = p.floats();
            (p.ts_ns, p.flags, p.room, p.mended, p.size, a.map(f32::to_bits), b.map(f32::to_bits))
        };
        bits(self) == bits(o)
    }
}

/// `ROOM` (76): pieces of the room, thinned. Each takes the place of the one with its number.
#[derive(Clone, Debug, PartialEq)]
pub struct Room {
    /// The room's number. When it changes everything before is forgotten.
    pub room: u32,
    /// What the bytes of a dot's place go over, m.
    pub side: f32,
    /// How far apart the dots are, m.
    pub apart: f32,
    pub pieces: Vec<Piece>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub number: i32,
    /// Its low corner, m, z up.
    pub low: [f32; 3],
    /// x, y, z of its place in the piece; how well it was seen; the two bytes of its direction; its colour, red in the high bits
    /// (5, 6, 5), little-endian. None: the piece is empty.
    pub dots: Vec<[u8; 8]>,
}

impl Room {
    pub const HEAD: usize = 16;
    pub const PIECE_HEAD: usize = 20;
    pub const DOT_BYTES: usize = 8;
}

impl Piece {
    /// Its bytes in a `ROOM`.
    pub fn bytes(&self) -> usize {
        Room::PIECE_HEAD + Room::DOT_BYTES * self.dots.len()
    }
}

/// `PICTURE` (77): the room as an engine draws it on the PC, seen from where the phone is, one picture of an H.264 film. Below the picture lie, each a third as
/// wide and as high, how much of it is covered, left, and how far it is, beside it, as light: 1 / m, white [`Picture::nearest`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Picture {
    /// [`Picture::KEY`]; a reader ignores bits it does not know.
    pub flags: u32,
    /// Counts up; between two that come one after the other none is missing.
    pub number: u32,
    /// The frame whose pose it goes back to, camera clock.
    pub ts_ns: i64,
    pub room: u32,
    /// From where it is drawn: camera to room, w, x, y, z, and the place, m, z up; as in a [`Pose`].
    pub turn: [f32; 4],
    pub place: [f32; 3],
    /// The picture's own size, px, and its lens, fx, fy, cx, cy, which does not bend. It sees more than the phone's.
    pub size: [u32; 2],
    pub lens: [f32; 4],
    /// So near, m, is what is white in the part that says how far it is.
    pub nearest: f32,
    /// Annex B; a key picture brings its parameter sets with it.
    pub data: Vec<u8>,
}

impl Picture {
    /// It can be shown without those before it.
    pub const KEY: u32 = 1;
    /// The bytes before `data`, of which the first four say how many they are.
    pub const HEAD: usize = 80;

    pub fn is_key(&self) -> bool {
        self.flags & Self::KEY != 0
    }
}

/// Every message of version 1, by its type. The JSON ones keep their text.
#[derive(Clone, Debug)]
pub enum Message {
    /// 1, the phone's.
    Hello(Json),
    Frame(Frame),
    /// 3: the encoder's codec-specific data, Annex B.
    CodecConfig(Vec<u8>),
    Imu(Vec<ImuSample>),
    ClockPing(ClockPing),
    ClockDone(ClockDone),
    Status(Json),
    Still(Still),
    Config(Json),
    Command(Json),
    /// 11, the phone's.
    End(Json),
    /// 64, the host's.
    HostHello(Json),
    ClockPong(ClockPong),
    KeyFrame,
    Result(FrameOut),
    Cloud(Cloud),
    StillRequest(Json),
    CommandAnswer(Json),
    Messages(Json),
    Calibration(Json),
    HostStatus(Json),
    /// 74, the host's.
    HostEnd(Json),
    Pose(Pose),
    Room(Room),
    Picture(Picture),
}

impl PartialEq for Message {
    fn eq(&self, other: &Self) -> bool {
        use Message::*;
        match (self, other) {
            (Result(a), Result(b)) => a.same(b),
            (Hello(a), Hello(b))
            | (Status(a), Status(b))
            | (Config(a), Config(b))
            | (Command(a), Command(b))
            | (End(a), End(b))
            | (HostHello(a), HostHello(b))
            | (StillRequest(a), StillRequest(b))
            | (CommandAnswer(a), CommandAnswer(b))
            | (Messages(a), Messages(b))
            | (Calibration(a), Calibration(b))
            | (HostStatus(a), HostStatus(b))
            | (HostEnd(a), HostEnd(b)) => a == b,
            (Frame(a), Frame(b)) => a == b,
            (CodecConfig(a), CodecConfig(b)) => a == b,
            (Imu(a), Imu(b)) => {
                a.len() == b.len()
                    && a.iter().zip(b).all(|(x, y)| {
                        x.t_ns == y.t_ns && x.kind == y.kind && x.v.iter().zip(&y.v).all(|(p, q)| p.to_bits() == q.to_bits())
                    })
            }
            (ClockPing(a), ClockPing(b)) => a == b,
            (ClockDone(a), ClockDone(b)) => a == b,
            (Still(a), Still(b)) => a == b,
            (ClockPong(a), ClockPong(b)) => a == b,
            (KeyFrame, KeyFrame) => true,
            (Pose(a), Pose(b)) => a.same(b),
            (Room(a), Room(b)) => a == b,
            (Picture(a), Picture(b)) => a == b,
            (Cloud(a), Cloud(b)) => {
                a.ts_ns == b.ts_ns
                    && a.dots.len() == b.dots.len()
                    && a.dots.iter().zip(&b.dots).all(|(x, y)| {
                        x.level == y.level && x.p.iter().zip(&y.p).all(|(p, q)| p.to_bits() == q.to_bits())
                    })
            }
            _ => false,
        }
    }
}

/// Reads a payload's fixed fields in order.
struct Cur<'a> {
    b: &'a [u8],
    at: usize,
    what: &'static str,
}

impl<'a> Cur<'a> {
    fn new(b: &'a [u8], what: &'static str, at_least: usize) -> Result<Self, ProtocolError> {
        if b.len() < at_least {
            return refuse(format!("{what}: {} bytes, shorter than its {at_least} bytes of fields", b.len()));
        }
        Ok(Cur { b, at: 0, what })
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], ProtocolError> {
        if self.b.len() - self.at < n {
            return refuse(format!("{}: {} bytes, shorter than its fields", self.what, self.b.len()));
        }
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, ProtocolError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn i64(&mut self) -> Result<i64, ProtocolError> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32, ProtocolError> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn floats<const N: usize>(&mut self) -> Result<[f32; N], ProtocolError> {
        let mut a = [0.0; N];
        for v in &mut a {
            *v = self.f32()?;
        }
        Ok(a)
    }

    fn rest(&mut self) -> &'a [u8] {
        let s = &self.b[self.at..];
        self.at = self.b.len();
        s
    }
}

fn json(payload: &[u8], what: &str) -> Result<Json, ProtocolError> {
    Json::parse(payload).map_err(|e| ProtocolError(format!("{what}: {e}")))
}

impl Message {
    /// About the bytes it takes, in memory and on the wire: for the limits
    /// of what may wait.
    pub fn weight(&self) -> usize {
        use Message::*;
        16 + match self {
            Hello(j) | Status(j) | Config(j) | Command(j) | End(j) | HostHello(j) | StillRequest(j) | CommandAnswer(j) | Messages(j)
            | Calibration(j) | HostStatus(j) | HostEnd(j) => j.text().len(),
            Frame(f) => f.record.text().len() + f.access_unit.len(),
            CodecConfig(b) => b.len(),
            Imu(v) => v.len() * 24,
            Still(s) => s.meta.text().len() + s.jpeg.len(),
            Result(r) => r.floats.len() * 4,
            Cloud(c) => c.dots.len() * 16,
            Pose(_) => self::Pose::BYTES,
            Room(r) => r.pieces.iter().map(Piece::bytes).sum(),
            Picture(p) => self::Picture::HEAD + p.data.len(),
            ClockPing(_) | ClockDone(_) | ClockPong(_) | KeyFrame => 40,
        }
    }

    /// Its type on the wire.
    pub fn ty(&self) -> u8 {
        use Message::*;
        match self {
            Hello(_) => ty::HELLO,
            Frame(_) => ty::FRAME,
            CodecConfig(_) => ty::CODEC_CONFIG,
            Imu(_) => ty::IMU,
            ClockPing(_) => ty::CLOCK_PING,
            ClockDone(_) => ty::CLOCK_DONE,
            Status(_) => ty::STATUS,
            Still(_) => ty::STILL,
            Config(_) => ty::CONFIG,
            Command(_) => ty::COMMAND,
            End(_) => ty::END,
            HostHello(_) => ty::HOST_HELLO,
            ClockPong(_) => ty::CLOCK_PONG,
            KeyFrame => ty::KEY_FRAME,
            Result(_) => ty::RESULT,
            Cloud(_) => ty::CLOUD,
            StillRequest(_) => ty::STILL_REQUEST,
            CommandAnswer(_) => ty::COMMAND_ANSWER,
            Messages(_) => ty::MESSAGES,
            Calibration(_) => ty::CALIBRATION,
            HostStatus(_) => ty::HOST_STATUS,
            HostEnd(_) => ty::HOST_END,
            Pose(_) => ty::POSE,
            Room(_) => ty::ROOM,
            Picture(_) => ty::PICTURE,
        }
    }

    /// The side that sends it.
    pub fn side(&self) -> Side {
        if self.ty() < 64 { Side::Phone } else { Side::Host }
    }

    /// The payload's length in bytes, without writing it.
    pub fn payload_len(&self) -> usize {
        use Message::*;
        match self {
            Hello(j) | Status(j) | Config(j) | Command(j) | End(j) | HostHello(j) | StillRequest(j)
            | CommandAnswer(j) | Messages(j) | Calibration(j) | HostStatus(j) | HostEnd(j) => j.text.len(),
            Frame(f) => self::Frame::HEAD + f.record.text.len() + f.access_unit.len(),
            CodecConfig(b) => b.len(),
            Imu(s) => s.len() * ImuSample::BYTES,
            ClockPing(_) => self::ClockPing::BYTES,
            ClockDone(_) => self::ClockDone::BYTES,
            Still(s) => 4 + s.meta.text.len() + s.jpeg.len(),
            ClockPong(_) => self::ClockPong::BYTES,
            KeyFrame => 0,
            Result(r) => FrameOut::HEAD + 4 * r.floats.len(),
            Cloud(c) => self::Cloud::HEAD + self::Cloud::DOT_BYTES * c.dots.len(),
            Pose(_) => self::Pose::BYTES,
            Room(r) => self::Room::HEAD + r.pieces.iter().map(Piece::bytes).sum::<usize>(),
            Picture(p) => self::Picture::HEAD + p.data.len(),
        }
    }

    /// Appends the payload to `out`. [`Message::check`] says whether a
    /// reader would take it.
    pub fn write_payload(&self, out: &mut Vec<u8>) {
        use Message::*;
        out.reserve(self.payload_len());
        match self {
            Hello(j) | Status(j) | Config(j) | Command(j) | End(j) | HostHello(j) | StillRequest(j)
            | CommandAnswer(j) | Messages(j) | Calibration(j) | HostStatus(j) | HostEnd(j) => {
                out.extend_from_slice(j.text.as_bytes())
            }
            Frame(f) => {
                out.extend_from_slice(&f.pts_us.to_le_bytes());
                out.extend_from_slice(&f.flags.to_le_bytes());
                out.extend_from_slice(&(f.record.text.len() as u32).to_le_bytes());
                out.extend_from_slice(f.record.text.as_bytes());
                out.extend_from_slice(&f.access_unit);
            }
            CodecConfig(b) => out.extend_from_slice(b),
            Imu(samples) => {
                for s in samples {
                    out.extend_from_slice(&s.t_ns.to_le_bytes());
                    out.extend_from_slice(&s.kind.to_le_bytes());
                    for c in s.v {
                        out.extend_from_slice(&c.to_le_bytes());
                    }
                }
            }
            ClockPing(p) => {
                out.extend_from_slice(&p.seq.to_le_bytes());
                out.extend_from_slice(&p.t1_ns.to_le_bytes());
            }
            ClockDone(d) => {
                out.extend_from_slice(&d.seq.to_le_bytes());
                for t in [d.t1_ns, d.t2_us, d.t3_us, d.t4_ns] {
                    out.extend_from_slice(&t.to_le_bytes());
                }
                out.extend_from_slice(&d.boot.to_le_bytes());
            }
            Still(s) => {
                out.extend_from_slice(&(s.meta.text.len() as u32).to_le_bytes());
                out.extend_from_slice(s.meta.text.as_bytes());
                out.extend_from_slice(&s.jpeg);
            }
            ClockPong(p) => {
                out.extend_from_slice(&p.seq.to_le_bytes());
                for t in [p.t1_ns, p.t2_us, p.t3_us] {
                    out.extend_from_slice(&t.to_le_bytes());
                }
                out.extend_from_slice(&p.boot.to_le_bytes());
            }
            KeyFrame => {}
            Result(r) => {
                out.extend_from_slice(&r.ts_ns.to_le_bytes());
                out.extend_from_slice(&r.header_len.to_le_bytes());
                for f in &r.floats {
                    out.extend_from_slice(&f.to_le_bytes());
                }
            }
            Cloud(c) => {
                out.extend_from_slice(&c.ts_ns.to_le_bytes());
                out.extend_from_slice(&(c.dots.len() as u32).to_le_bytes());
                for d in &c.dots {
                    for v in d.p {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    out.extend_from_slice(&[d.level, 0, 0, 0]);
                }
            }
            Pose(p) => {
                out.extend_from_slice(&p.ts_ns.to_le_bytes());
                for v in [p.flags, p.room, p.mended] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                let (a, b) = p.floats();
                a.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
                p.size.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
                b.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
            }
            Room(r) => {
                out.extend_from_slice(&r.room.to_le_bytes());
                out.extend_from_slice(&r.side.to_le_bytes());
                out.extend_from_slice(&r.apart.to_le_bytes());
                out.extend_from_slice(&(r.pieces.len() as u32).to_le_bytes());
                for p in &r.pieces {
                    out.extend_from_slice(&p.number.to_le_bytes());
                    p.low.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
                    out.extend_from_slice(&(p.dots.len() as u32).to_le_bytes());
                    out.extend_from_slice(p.dots.as_flattened());
                }
            }
            Picture(p) => {
                for v in [self::Picture::HEAD as u32, p.flags, p.number] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out.extend_from_slice(&p.ts_ns.to_le_bytes());
                out.extend_from_slice(&p.room.to_le_bytes());
                p.turn.iter().chain(&p.place).for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
                p.size.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
                p.lens.iter().chain(&[p.nearest]).for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
                out.extend_from_slice(&p.data);
            }
        }
    }

    /// What a reader would refuse in a message of one's own, before it is
    /// sent: the limits of the framing, a `FRAME` without `ts_ns`, a
    /// `RESULT` shorter than its header, a count that does not fit a `u32`.
    pub fn check(&self) -> Result<(), ProtocolError> {
        let len = self.payload_len() as u64 + 1;
        let limit = crate::framing::max_length(self.ty()) as u64;
        if len > limit {
            return refuse(format!("{}: {len} bytes, over the {limit} a message may have", name(self.ty()).unwrap_or("?")));
        }
        match self {
            Message::Frame(f) if f.ts_ns().is_none() => refuse("FRAME: a record without an integer ts_ns"),
            Message::Result(r) if (r.floats.len() as u64) < r.header_len as u64 => {
                refuse(format!("RESULT: {} floats, fewer than its header of {}", r.floats.len(), r.header_len))
            }
            _ => Ok(()),
        }
    }

    /// The payload of a message of type `t`. `Ok(None)` for a type this
    /// version does not know: the reader skips it by its length. A payload
    /// shorter than its fields, a JSON payload that is not one object, an
    /// `IMU` that is not whole records, and the counts of `FRAME`, `STILL`,
    /// `RESULT`, `CLOUD` and `ROOM` that the payload does not hold are refused.
    /// `PICTURE` says how long its head is, which may have grown too.
    /// The fixed-size messages (the clock's, `POSE`) may have grown at their
    /// end: what follows their fields is ignored.
    pub fn decode(t: u8, payload: &[u8]) -> Result<Option<Message>, ProtocolError> {
        Ok(Some(match t {
            ty::HELLO => Message::Hello(json(payload, "HELLO")?),
            ty::FRAME => {
                let mut c = Cur::new(payload, "FRAME", Frame::HEAD)?;
                let pts_us = c.i64()?;
                let flags = c.u32()?;
                let r = c.u32()? as usize;
                let record = c.take(r).map_err(|_| {
                    ProtocolError(format!("FRAME: a record of {r} bytes in {} bytes after the head", payload.len() - Frame::HEAD))
                })?;
                let record = json(record, "FRAME's record")?;
                if record.i64("ts_ns").is_none() {
                    return refuse("FRAME: a record without an integer ts_ns");
                }
                Message::Frame(Frame { pts_us, flags, record, access_unit: c.rest().to_vec() })
            }
            ty::CODEC_CONFIG => Message::CodecConfig(payload.to_vec()),
            ty::IMU => {
                if !payload.len().is_multiple_of(ImuSample::BYTES) {
                    return refuse(format!("IMU: {} bytes, not a whole number of 24-byte records", payload.len()));
                }
                let mut c = Cur::new(payload, "IMU", 0)?;
                let mut out = Vec::with_capacity(payload.len() / ImuSample::BYTES);
                for _ in 0..payload.len() / ImuSample::BYTES {
                    out.push(ImuSample { t_ns: c.i64()?, kind: c.u32()?, v: [c.f32()?, c.f32()?, c.f32()?] });
                }
                Message::Imu(out)
            }
            ty::CLOCK_PING => {
                let mut c = Cur::new(payload, "CLOCK_PING", ClockPing::BYTES)?;
                Message::ClockPing(ClockPing { seq: c.u32()?, t1_ns: c.i64()? })
            }
            ty::CLOCK_DONE => {
                let mut c = Cur::new(payload, "CLOCK_DONE", ClockDone::BYTES)?;
                Message::ClockDone(ClockDone {
                    seq: c.u32()?,
                    t1_ns: c.i64()?,
                    t2_us: c.i64()?,
                    t3_us: c.i64()?,
                    t4_ns: c.i64()?,
                    boot: c.u32()?,
                })
            }
            ty::STATUS => Message::Status(json(payload, "STATUS")?),
            ty::STILL => {
                let mut c = Cur::new(payload, "STILL", 4)?;
                let j = c.u32()? as usize;
                let meta = c.take(j).map_err(|_| {
                    ProtocolError(format!("STILL: an object of {j} bytes in {} bytes after its length", payload.len() - 4))
                })?;
                Message::Still(Still { meta: json(meta, "STILL")?, jpeg: c.rest().to_vec() })
            }
            ty::CONFIG => Message::Config(json(payload, "CONFIG")?),
            ty::COMMAND => Message::Command(json(payload, "COMMAND")?),
            ty::END => Message::End(json(payload, "END")?),
            ty::HOST_HELLO => Message::HostHello(json(payload, "HELLO")?),
            ty::CLOCK_PONG => {
                let mut c = Cur::new(payload, "CLOCK_PONG", ClockPong::BYTES)?;
                Message::ClockPong(ClockPong { seq: c.u32()?, t1_ns: c.i64()?, t2_us: c.i64()?, t3_us: c.i64()?, boot: c.u32()? })
            }
            // empty; anything in it is not read
            ty::KEY_FRAME => Message::KeyFrame,
            ty::RESULT => {
                let mut c = Cur::new(payload, "RESULT", FrameOut::HEAD)?;
                let ts_ns = c.i64()?;
                let header_len = c.u32()?;
                let rest = c.rest();
                if !rest.len().is_multiple_of(4) {
                    return refuse(format!("RESULT: {} bytes after the head, not a whole number of floats", rest.len()));
                }
                let floats: Vec<f32> = rest.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                if (floats.len() as u64) < header_len as u64 {
                    return refuse(format!("RESULT: {} floats, fewer than its header of {header_len}", floats.len()));
                }
                Message::Result(FrameOut { ts_ns, header_len, floats })
            }
            ty::CLOUD => {
                let mut c = Cur::new(payload, "CLOUD", Cloud::HEAD)?;
                let ts_ns = c.i64()?;
                let n = c.u32()? as u64;
                let rest = c.rest();
                if rest.len() as u64 != n * Cloud::DOT_BYTES as u64 {
                    return refuse(format!("CLOUD: {n} dots, but {} bytes after the head", rest.len()));
                }
                let dots = rest
                    .as_chunks::<{ Cloud::DOT_BYTES }>()
                    .0
                    .iter()
                    .map(|d| Dot {
                        p: [0, 4, 8].map(|i| f32::from_le_bytes(d[i..i + 4].try_into().unwrap())),
                        level: d[12],
                    })
                    .collect();
                Message::Cloud(Cloud { ts_ns, dots })
            }
            ty::STILL_REQUEST => Message::StillRequest(json(payload, "STILL_REQUEST")?),
            ty::COMMAND_ANSWER => Message::CommandAnswer(json(payload, "COMMAND_ANSWER")?),
            ty::MESSAGES => Message::Messages(json(payload, "MESSAGES")?),
            ty::CALIBRATION => Message::Calibration(json(payload, "CALIBRATION")?),
            ty::HOST_STATUS => Message::HostStatus(json(payload, "HOST_STATUS")?),
            ty::HOST_END => Message::HostEnd(json(payload, "END")?),
            ty::POSE => {
                let mut c = Cur::new(payload, "POSE", Pose::BYTES)?;
                let (ts_ns, flags, room, mended) = (c.i64()?, c.u32()?, c.u32()?, c.u32()?);
                let turn = c.floats()?;
                let (place, going, turning, [unsure_mm]) = (c.floats()?, c.floats()?, c.floats()?, c.floats()?);
                let size = [c.u32()?, c.u32()?];
                let (lens, bend, gyro, [gyro_ms]) = (c.floats()?, c.floats()?, c.floats()?, c.floats()?);
                Message::Pose(Pose { ts_ns, flags, room, mended, turn, place, going, turning, unsure_mm, size, lens, bend, gyro, gyro_ms })
            }
            ty::ROOM => {
                let mut c = Cur::new(payload, "ROOM", Room::HEAD)?;
                let (room, [side, apart], k) = (c.u32()?, c.floats()?, c.u32()?);
                let mut pieces = Vec::new();
                for _ in 0..k {
                    let (number, low, n) = (c.u32()? as i32, c.floats()?, c.u32()? as usize);
                    let bytes = n.checked_mul(Room::DOT_BYTES).ok_or_else(|| ProtocolError(format!("ROOM: a piece of {n} dots")))?;
                    pieces.push(Piece { number, low, dots: c.take(bytes)?.as_chunks().0.to_vec() });
                }
                if !c.rest().is_empty() {
                    return refuse(format!("ROOM: {k} pieces, and more bytes after them"));
                }
                Message::Room(Room { room, side, apart, pieces })
            }
            ty::PICTURE => {
                let mut c = Cur::new(payload, "PICTURE", Picture::HEAD)?;
                let (head, flags, number) = (c.u32()? as usize, c.u32()?, c.u32()?);
                if head < Picture::HEAD || head > payload.len() {
                    return refuse(format!("PICTURE: a head of {head} bytes in {}", payload.len()));
                }
                let (ts_ns, room, turn, place) = (c.i64()?, c.u32()?, c.floats()?, c.floats()?);
                let size = [c.u32()?, c.u32()?];
                let (lens, [nearest]) = (c.floats()?, c.floats()?);
                Message::Picture(Picture { flags, number, ts_ns, room, turn, place, size, lens, nearest, data: payload[head..].to_vec() })
            }
            _ => return Ok(None),
        }))
    }
}

/// A name the host chooses for a still (`STILL_REQUEST`'s `id`), or a
/// capture's: a letter or digit, then up to 79 of `A-Z a-z 0-9 _ -`.
pub fn valid_id(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 80
        && b[0].is_ascii_alphanumeric()
        && b[1..].iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_' || *c == b'-')
}

/// A `stream_id`: 12 lower-case hex digits.
pub fn valid_stream_id(s: &str) -> bool {
    s.len() == 12 && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

/// The files a `CALIBRATION` may name; the phone ignores any other.
pub const CALIBRATION_FILES: [&str; 3] = ["live_intrinsics.json", "laser_plane.json", "imu_calib.json"];

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(v: Value) -> Json {
        Json::from_value(v).unwrap()
    }

    fn round_trip(m: Message) {
        m.check().unwrap();
        let mut payload = Vec::new();
        m.write_payload(&mut payload);
        assert_eq!(payload.len(), m.payload_len(), "{m:?}");
        let back = Message::decode(m.ty(), &payload).unwrap().unwrap();
        assert_eq!(back, m);
        let mut again = Vec::new();
        back.write_payload(&mut again);
        assert_eq!(again, payload);
    }

    #[test]
    fn every_message_goes_out_and_comes_back() {
        let t = 218_388_412_345_678;
        round_trip(Message::Hello(obj(json!({"schema": "easyscanner.stream.v1", "role": "phone"}))));
        round_trip(Message::Frame(Frame {
            pts_us: t / 1000,
            flags: 1,
            record: obj(json!({"ts_ns": t, "frame_number": 1})),
            access_unit: vec![0, 0, 0, 1, 0x26, 1],
        }));
        round_trip(Message::CodecConfig(vec![0, 0, 0, 1, 0x40]));
        round_trip(Message::CodecConfig(vec![]));
        round_trip(Message::Imu(vec![
            ImuSample { t_ns: -2, kind: 4, v: [0.5, -0.25, f32::NAN] },
            ImuSample { t_ns: i64::MAX, kind: u32::MAX, v: [1.0, 2.0, 3.0] },
        ]));
        round_trip(Message::Imu(vec![]));
        round_trip(Message::ClockPing(ClockPing { seq: u32::MAX, t1_ns: t }));
        round_trip(Message::ClockDone(ClockDone { seq: 3, t1_ns: 1, t2_us: 2, t3_us: 3, t4_ns: 4, boot: 0xDEAD_BEEF }));
        round_trip(Message::Status(obj(json!({"queue_ms": 1.5}))));
        round_trip(Message::Still(Still { meta: obj(json!({"id": "p1", "error": null})), jpeg: vec![0xFF, 0xD8, 0xFF, 0xD9] }));
        round_trip(Message::Still(Still { meta: obj(json!({"id": "p1", "error": "busy"})), jpeg: vec![] }));
        round_trip(Message::Config(obj(json!({}))));
        round_trip(Message::Command(obj(json!({"seq": 0, "code": 8, "arg": null}))));
        round_trip(Message::End(obj(json!({"reason": ""}))));
        round_trip(Message::HostHello(obj(json!({"role": "host"}))));
        round_trip(Message::ClockPong(ClockPong { seq: 1, t1_ns: -1, t2_us: 5, t3_us: 6, boot: 7 }));
        round_trip(Message::KeyFrame);
        round_trip(Message::Result(FrameOut { ts_ns: t, header_len: 2, floats: vec![1.0, f32::NAN, -0.0] }));
        round_trip(Message::Result(FrameOut { ts_ns: t, header_len: 0, floats: vec![] }));
        round_trip(Message::Cloud(Cloud { ts_ns: t, dots: vec![Dot { p: [1.0, 2.0, 3.0], level: 3 }] }));
        round_trip(Message::Cloud(Cloud { ts_ns: t, dots: vec![] }));
        round_trip(Message::StillRequest(obj(json!({"id": "p0007", "meta": {}}))));
        round_trip(Message::CommandAnswer(obj(json!({"seq": 12, "code": 8, "answer": "scanning"}))));
        round_trip(Message::Messages(obj(json!({"scan": "µ"}))));
        round_trip(Message::Calibration(obj(json!({"name": "laser_plane.json", "content": null}))));
        round_trip(Message::HostStatus(obj(json!({"writing": true}))));
        round_trip(Message::HostEnd(obj(json!({"reason": "done"}))));
        round_trip(Message::Pose(Pose { ts_ns: t, flags: Pose::KNOWN | 1 << 31, room: u32::MAX, mended: 3, turn: [1.0, 0.0, -0.0, f32::NAN], size: [1440, 1080], gyro_ms: 21.5, ..Pose::default() }));
        round_trip(Message::Room(Room { room: 7, side: 0.27, apart: 0.02, pieces: vec![] }));
        round_trip(Message::Picture(Picture { flags: Picture::KEY, number: 9, ts_ns: t, room: 7, turn: [1.0, 0.0, 0.0, 0.0], place: [1.0, 2.0, 3.0], size: [1152, 864], lens: [900.0, 901.0, 575.5, 431.5], nearest: 0.25, data: vec![0, 0, 0, 1, 0x67] }));
        round_trip(Message::Picture(Picture::default()));
        round_trip(Message::Room(Room {
            room: 7,
            side: 0.27,
            apart: 0.02,
            pieces: vec![Piece { number: -1, low: [1.0, -2.0, 0.5], dots: vec![[1, 2, 3, 4, 5, 6, 7, 8], [255; 8]] }, Piece { number: 9, low: [0.0; 3], dots: vec![] }],
        }));
    }

    #[test]
    fn a_type_it_does_not_know_is_none() {
        for t in [0u8, 12, 13, 63, 78, 127, 128, 255] {
            assert_eq!(Message::decode(t, b"anything").unwrap(), None, "type {t}");
        }
        for t in (1..=11).chain(64..=77) {
            assert!(name(t).is_some(), "type {t}");
        }
    }

    #[test]
    fn the_required_types_are_the_specs() {
        let required: Vec<u8> = (0..=255).filter(|t| is_required(*t)).collect();
        assert_eq!(required, vec![1, 2, 3, 4, 5, 6, 7, 11, 64, 65, 66, 74]);
        assert!(Side::Phone.sends(1) && Side::Phone.sends(63) && !Side::Phone.sends(64) && !Side::Phone.sends(0));
        assert!(Side::Host.sends(64) && Side::Host.sends(127) && !Side::Host.sends(128) && !Side::Host.sends(11));
    }

    #[test]
    fn a_payload_shorter_than_its_fields_is_refused() {
        for (t, n) in [(ty::FRAME, 16), (ty::CLOCK_PING, 12), (ty::CLOCK_DONE, 40), (ty::STILL, 4), (ty::CLOCK_PONG, 32), (ty::RESULT, 12), (ty::CLOUD, 12), (ty::POSE, 140), (ty::ROOM, 16)] {
            let short = vec![0u8; n - 1];
            assert!(Message::decode(t, &short).is_err(), "type {t}");
        }
    }

    #[test]
    fn the_clock_messages_may_grow_at_their_end() {
        let mut p = Vec::new();
        Message::ClockDone(ClockDone { seq: 1, t1_ns: 2, t2_us: 3, t3_us: 4, t4_ns: 5, boot: 6 }).write_payload(&mut p);
        p.extend_from_slice(&[9; 8]);
        let Some(Message::ClockDone(d)) = Message::decode(ty::CLOCK_DONE, &p).unwrap() else { panic!() };
        assert_eq!((d.seq, d.t4_ns, d.boot), (1, 5, 6));
        let Some(Message::ClockPing(c)) = Message::decode(ty::CLOCK_PING, &[1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 7]).unwrap() else {
            panic!()
        };
        assert_eq!((c.seq, c.t1_ns), (1, 2));
        let mut p = Vec::new();
        let pose = Pose { ts_ns: 5, gyro_ms: 2.0, ..Pose::default() };
        Message::Pose(pose).write_payload(&mut p);
        assert_eq!(p.len(), Pose::BYTES);
        p.push(1);
        assert_eq!(Message::decode(ty::POSE, &p).unwrap(), Some(Message::Pose(pose)));
        // a key frame with bytes in it is still one
        assert_eq!(Message::decode(ty::KEY_FRAME, &[1, 2]).unwrap(), Some(Message::KeyFrame));
    }

    #[test]
    fn json_payloads_are_one_object_in_utf8() {
        assert!(Json::parse(b"{}").is_ok());
        assert!(Json::parse(b" {\"a\": 1} ").is_ok());
        for bad in [&b"[]"[..], b"1", b"\"x\"", b"null", b"", b"{", b"\xEF\xBB\xBF{}", b"{\"a\":\"\xFF\"}", b"{} {}"] {
            assert!(Json::parse(bad).is_err(), "{bad:?}");
            assert!(Message::decode(ty::STATUS, bad).is_err(), "{bad:?}");
        }
        // the text is kept as it came, spaces and key order included
        let j = Json::parse(b"{\"b\": 1,  \"a\": 2}").unwrap();
        assert_eq!(j.text(), "{\"b\": 1,  \"a\": 2}");
        assert_eq!(j.i64("a"), Some(2));
    }

    #[test]
    fn a_frame_needs_its_record_and_its_time() {
        let mut p = Vec::new();
        p.extend_from_slice(&1i64.to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes());
        p.extend_from_slice(&20u32.to_le_bytes());
        p.extend_from_slice(b"{\"ts_ns\":1}");
        assert!(Message::decode(ty::FRAME, &p).is_err(), "the record runs past the payload");
        for record in [&b"{\"ts_ns\":1.5}"[..], b"{\"ts_ns\":\"1\"}", b"{}", b"[1]"] {
            let mut p = Vec::new();
            p.extend_from_slice(&1i64.to_le_bytes());
            p.extend_from_slice(&0u32.to_le_bytes());
            p.extend_from_slice(&(record.len() as u32).to_le_bytes());
            p.extend_from_slice(record);
            assert!(Message::decode(ty::FRAME, &p).is_err(), "{record:?}");
        }
        let f = Message::Frame(Frame { pts_us: 0, flags: 0, record: Json::parse(b"{}").unwrap(), access_unit: vec![] });
        assert!(f.check().is_err(), "a frame of one's own without ts_ns is not sent");
    }

    #[test]
    fn counts_the_payload_does_not_hold_are_refused() {
        let mut p = Vec::new();
        p.extend_from_slice(&1i64.to_le_bytes());
        p.extend_from_slice(&3u32.to_le_bytes());
        p.extend_from_slice(&[0; 8]);
        assert!(Message::decode(ty::RESULT, &p).is_err(), "2 floats, a header of 3");
        p.extend_from_slice(&[0; 2]);
        assert!(Message::decode(ty::RESULT, &p).is_err(), "not whole floats");
        let mut c = Vec::new();
        c.extend_from_slice(&1i64.to_le_bytes());
        c.extend_from_slice(&1u32.to_le_bytes());
        c.extend_from_slice(&[0; 15]);
        assert!(Message::decode(ty::CLOUD, &c).is_err(), "one dot is 16 bytes");
        c.extend_from_slice(&[0; 17]);
        assert!(Message::decode(ty::CLOUD, &c).is_err(), "and no more than n of them");
        // a count past u32 on a 64-bit machine is not taken modulo anything
        let mut c = Vec::new();
        c.extend_from_slice(&1i64.to_le_bytes());
        c.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(Message::decode(ty::CLOUD, &c).is_err());
        // a ROOM: its pieces, whole, and nothing after them
        let mut r = Vec::new();
        Message::Room(Room { room: 1, side: 0.2, apart: 0.02, pieces: vec![Piece { number: 1, low: [0.0; 3], dots: vec![[0; 8]; 2] }] }).write_payload(&mut r);
        assert!(Message::decode(ty::ROOM, &r).is_ok());
        assert!(Message::decode(ty::ROOM, &r[..r.len() - 1]).is_err());
        assert!(Message::decode(ty::ROOM, &[&r[..], &[0]].concat()).is_err());
        r[12] = 2;
        assert!(Message::decode(ty::ROOM, &r).is_err(), "a second piece that is not there");
        r[12] = 1;
        r[Room::HEAD + 16..Room::HEAD + 20].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Message::decode(ty::ROOM, &r).is_err(), "more dots than bytes");
        let mut s = Vec::new();
        s.extend_from_slice(&50u32.to_le_bytes());
        s.extend_from_slice(b"{}");
        assert!(Message::decode(ty::STILL, &s).is_err());
        let r = Message::Result(FrameOut { ts_ns: 0, header_len: 3, floats: vec![0.0] });
        assert!(r.check().is_err(), "a result of one's own shorter than its header is not sent");
        assert!(Message::decode(ty::IMU, &[0; 25]).is_err());
        assert!(Message::decode(ty::IMU, &[0; 23]).is_err());
    }

    #[test]
    fn ids() {
        assert!(valid_id("p0007") && valid_id("0") && valid_id(&format!("a{}", "_".repeat(79))));
        assert!(!valid_id("") && !valid_id("_a") && !valid_id("-a") && !valid_id("a b") && !valid_id(&"a".repeat(81)));
        assert!(!valid_id("é"));
        assert!(valid_stream_id("5f1c2a9e0b7d"));
        assert!(!valid_stream_id("5F1C2A9E0B7D") && !valid_stream_id("5f1c2a9e0b7") && !valid_stream_id("5f1c2a9e0b7g"));
    }
}
