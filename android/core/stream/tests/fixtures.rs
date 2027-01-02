//! The golden messages of `app/src/test/resources/stream/`, written with
//! Python's `struct` from docs/STREAM.md alone (`android/tools/stream_fixtures.py`).
//! The app's JVM tests read the same files (`StreamFixturesTest.kt`): one
//! format on both sides. Each valid message is read with its fields checked
//! and written again byte for byte; each refusal is refused.

use std::collections::BTreeSet;
use std::io::{Cursor, ErrorKind};
use std::path::{Path, PathBuf};

use easyscanner_stream::framing::{Error, Reader, encode};
use easyscanner_stream::hello::{Expect, Hello};
use easyscanner_stream::message::{ClockDone, ClockPing, ClockPong, Message, Picture, Piece, Pose, Room, Side, ty};

const T_FRAME_NS: i64 = 218_388_412_345_678;
const T1_NS: i64 = 218_388_400_000_000;
const T2_US: i64 = 123_456_789_012;
const T3_US: i64 = 123_456_789_410;
const T4_NS: i64 = 218_388_408_120_000;
const BOOT: u32 = 3_735_928_559;
const ID: &str = "5f1c2a9e0b7d";

const VALID: [(&str, u8); 25] = [
    ("01_hello.bin", 1),
    ("02_frame.bin", 2),
    ("03_codec_config.bin", 3),
    ("04_imu.bin", 4),
    ("05_clock_ping.bin", 5),
    ("06_clock_done.bin", 6),
    ("07_status.bin", 7),
    ("08_still.bin", 8),
    ("09_config.bin", 9),
    ("10_command.bin", 10),
    ("11_end.bin", 11),
    ("64_hello.bin", 64),
    ("65_clock_pong.bin", 65),
    ("66_key_frame.bin", 66),
    ("67_result.bin", 67),
    ("68_cloud.bin", 68),
    ("69_still_request.bin", 69),
    ("70_command_answer.bin", 70),
    ("71_messages.bin", 71),
    ("72_calibration.bin", 72),
    ("73_host_status.bin", 73),
    ("74_end.bin", 74),
    ("75_pose.bin", 75),
    ("76_room.bin", 76),
    ("77_picture.bin", 77),
];

const SEQUENCES: [&str; 4] = ["seq_skip_unknown.bin", "seq_grown_clock_pong.bin", "seq_grown_pose.bin", "seq_grown_picture.bin"];

/// Refused as a broken protocol, except the one that ends inside a message.
const BAD: [&str; 29] = [
    "bad_length_zero.bin",
    "bad_length_over.bin",
    "bad_still_over.bin",
    "bad_imu_partial.bin",
    "bad_clock_ping_short.bin",
    "bad_clock_done_short.bin",
    "bad_clock_pong_short.bin",
    "bad_frame_short.bin",
    "bad_frame_record_overrun.bin",
    "bad_frame_no_ts.bin",
    "bad_json_array.bin",
    "bad_json_bom.bin",
    "bad_json_utf8.bin",
    "bad_json_broken.bin",
    "bad_still_short.bin",
    "bad_still_json_overrun.bin",
    "bad_result_short.bin",
    "bad_result_header.bin",
    "bad_result_ragged.bin",
    "bad_cloud_count.bin",
    "bad_cloud_short.bin",
    "bad_truncated.bin",
    "bad_pose_short.bin",
    "bad_room_short.bin",
    "bad_room_dots.bin",
    "bad_room_after.bin",
    "bad_picture_short.bin",
    "bad_picture_head.bin",
    "bad_picture_head_long.bin",
];

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../app/src/test/resources/stream")
}

fn bytes(name: &str) -> Vec<u8> {
    std::fs::read(dir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// The side that sends a file's first message, by its type.
fn sender(b: &[u8]) -> Side {
    if b.len() > 4 && b[4] >= 64 { Side::Host } else { Side::Phone }
}

/// The one message in `name`, read and checked to be written back byte for byte.
fn golden(name: &str) -> Message {
    let b = bytes(name);
    let mut r = Reader::new(Cursor::new(b.clone()), sender(&b));
    let m = r.read().unwrap_or_else(|e| panic!("{name}: {e}")).unwrap_or_else(|| panic!("{name}: empty"));
    assert!(r.read().unwrap().is_none(), "{name}: one message");
    assert_eq!(encode(&m).unwrap(), b, "{name}: written again byte for byte");
    m
}

#[test]
fn every_file_is_known() {
    let on_disk: BTreeSet<String> = std::fs::read_dir(dir())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".bin"))
        .collect();
    let known: BTreeSet<String> =
        VALID.iter().map(|v| v.0).chain(SEQUENCES).chain(BAD).map(str::to_owned).collect();
    assert_eq!(on_disk, known);
}

#[test]
fn every_type_has_a_golden_message_that_goes_back_byte_for_byte() {
    for (name, t) in VALID {
        assert_eq!(golden(name).ty(), t, "{name}");
    }
}

#[test]
fn the_phones_messages_hold_the_contracts_values() {
    let Message::Hello(h) = golden("01_hello.bin") else { panic!() };
    let h = Hello::check(&h, &Expect { from: Side::Phone, stream_id: Some(ID) }).unwrap();
    assert_eq!(h.accepts.types(), (64..=77).collect::<Vec<u8>>());
    assert_eq!(h.json.str("app_version"), Some("0.7.0"));

    let Message::Frame(f) = golden("02_frame.bin") else { panic!() };
    assert_eq!(f.pts_us, 218_388_412_345);
    assert!(f.is_key());
    assert_eq!(f.ts_ns(), Some(T_FRAME_NS));
    assert_eq!(f.record.text(), r#"{"ts_ns":218388412345678,"frame_number":4411,"exposure_ns":4000000,"iso":200}"#);
    assert_eq!(f.access_unit, [0x00, 0x00, 0x00, 0x01, 0x26, 0x01, 0xAF, 0x09, 0x40, 0x8A]);

    let Message::CodecConfig(c) = golden("03_codec_config.bin") else { panic!() };
    assert_eq!(c.len(), 24);
    assert_eq!(&c[..6], &[0, 0, 0, 1, 0x40, 0x01]);

    let Message::Imu(s) = golden("04_imu.bin") else { panic!() };
    assert_eq!(s.len(), 2);
    assert_eq!((s[0].t_ns, s[0].kind, s[0].v), (1_000_000_000, 1, [0.5, -0.25, 1.0]));
    assert_eq!((s[1].t_ns, s[1].kind, s[1].v), (1_002_500_000, 2, [0.0, 9.75, -0.125]));

    assert_eq!(golden("05_clock_ping.bin"), Message::ClockPing(ClockPing { seq: 7, t1_ns: T1_NS }));
    assert_eq!(
        golden("06_clock_done.bin"),
        Message::ClockDone(ClockDone { seq: 7, t1_ns: T1_NS, t2_us: T2_US, t3_us: T3_US, t4_ns: T4_NS, boot: BOOT })
    );

    let Message::Status(s) = golden("07_status.bin") else { panic!() };
    assert_eq!(s.i64("frames_sent"), Some(298));
    assert_eq!(s.get("queue_ms").and_then(|v| v.as_f64()), Some(33.5));
    assert!(s.get("result_latency_ms").unwrap().is_null());

    let Message::Still(s) = golden("08_still.bin") else { panic!() };
    assert_eq!(s.meta.str("id"), Some("p0007"));
    assert_eq!(s.meta.i64("ts_ns"), Some(T_FRAME_NS));
    assert_eq!(s.error(), None);
    assert_eq!(s.jpeg, [0xFF, 0xD8, 0xFF, 0xD9]);

    let Message::Config(c) = golden("09_config.bin") else { panic!() };
    assert_eq!(c.text(), r#"{"camera":{"id":"0"}}"#);
    let Message::Command(c) = golden("10_command.bin") else { panic!() };
    assert_eq!((c.i64("seq"), c.i64("code")), (Some(12), Some(8)));
    assert!(c.get("arg").unwrap().is_null());
    let Message::End(e) = golden("11_end.bin") else { panic!() };
    assert_eq!(e.str("reason"), Some("user"));
}

#[test]
fn the_hosts_messages_hold_the_contracts_values() {
    let Message::HostHello(h) = golden("64_hello.bin") else { panic!() };
    let h = Hello::check(&h, &Expect { from: Side::Host, stream_id: Some(ID) }).unwrap();
    assert_eq!(h.accepts.types(), (1..=11).collect::<Vec<u8>>());
    assert_eq!(h.json.get("clock").unwrap()["boot"], BOOT as u64);
    assert_eq!(h.json.get("engine").unwrap()["frame_out_header"], 78);

    assert_eq!(
        golden("65_clock_pong.bin"),
        Message::ClockPong(ClockPong { seq: 7, t1_ns: T1_NS, t2_us: T2_US, t3_us: T3_US, boot: BOOT })
    );
    assert_eq!(golden("66_key_frame.bin"), Message::KeyFrame);

    let Message::Result(r) = golden("67_result.bin") else { panic!() };
    assert_eq!((r.ts_ns, r.header_len), (T_FRAME_NS, 3));
    assert_eq!(r.floats.iter().map(|f| f.to_bits()).collect::<Vec<_>>(), [640.0f32.to_bits(), 480.0f32.to_bits(), 0x7FC0_0000, 1.0f32.to_bits(), 2.5f32.to_bits()]);

    let Message::Cloud(c) = golden("68_cloud.bin") else { panic!() };
    assert_eq!(c.ts_ns, T_FRAME_NS);
    assert_eq!(c.dots.len(), 2);
    assert_eq!((c.dots[0].p, c.dots[0].level), ([1.0, -2.0, 300.5], 1));
    assert_eq!((c.dots[1].p, c.dots[1].level), ([0.0, 0.0, -0.125], 3));

    let Message::StillRequest(s) = golden("69_still_request.bin") else { panic!() };
    assert!(easyscanner_stream::message::valid_id(s.str("id").unwrap()));
    assert_eq!(s.get("meta").unwrap()["pose"], 3);
    let Message::CommandAnswer(a) = golden("70_command_answer.bin") else { panic!() };
    assert_eq!(a.str("answer"), Some("scanning"));
    let Message::Messages(m) = golden("71_messages.bin") else { panic!() };
    assert_eq!(m.str("imu"), Some("±2 µs"));
    let Message::Calibration(c) = golden("72_calibration.bin") else { panic!() };
    assert_eq!(c.str("name"), Some("live_intrinsics.json"));
    assert!(c.get("content").unwrap().is_null());
    let Message::HostStatus(s) = golden("73_host_status.bin") else { panic!() };
    assert_eq!(s.get("writing"), Some(&serde_json::Value::Bool(true)));
    let Message::HostEnd(e) = golden("74_end.bin") else { panic!() };
    assert_eq!(e.str("reason"), Some("done"));

    let pose = Pose {
        ts_ns: T_FRAME_NS,
        flags: Pose::KNOWN | Pose::GYRO,
        room: 3_000_000_000,
        mended: 2,
        turn: [0.5, 0.5, -0.5, 0.5],
        place: [1.25, -2.5, 1.5],
        going: [0.25, 0.0, -0.125],
        turning: [0.0, 0.5, 0.0],
        unsure_mm: 4.5,
        size: [1440, 1080],
        lens: [1100.0, 1100.5, 719.5, 539.5],
        bend: [0.0625, -0.125, 0.0, 0.0, 0.03125],
        gyro: [0.0, 0.75, -0.75, 0.0],
        gyro_ms: 21.5,
    };
    assert_eq!(golden("75_pose.bin"), Message::Pose(pose));
    let pieces = vec![
        Piece { number: 1234, low: [0.5, -1.5, 2.25], dots: vec![[0, 128, 255, 255, 127, 127, 0x1F, 0xF8], [10, 20, 30, 0, 1, 2, 3, 4]] },
        Piece { number: -1, low: [0.0; 3], dots: vec![] },
    ];
    assert_eq!(golden("76_room.bin"), Message::Room(Room { room: 3_000_000_000, side: 0.25, apart: 0.0625, pieces }));
    let picture = Picture {
        flags: Picture::KEY,
        number: 41,
        ts_ns: T_FRAME_NS,
        room: 3_000_000_000,
        turn: [0.5, 0.5, -0.5, 0.5],
        place: [1.25, -2.5, 1.5],
        size: [1152, 864],
        lens: [900.0, 900.5, 575.5, 431.5],
        nearest: 0.25,
        data: vec![0, 0, 0, 1, 0x67, 0x42, 0xC0],
    };
    assert_eq!(golden("77_picture.bin"), Message::Picture(picture));
}

#[test]
fn unknown_types_are_skipped_and_grown_clock_messages_read() {
    let mut r = Reader::new(Cursor::new(bytes("seq_skip_unknown.bin")), Side::Phone);
    let Some(Message::End(e)) = r.read().unwrap() else { panic!() };
    assert_eq!(e.str("reason"), Some(""));
    assert!(r.read().unwrap().is_none());
    assert_eq!(r.skipped(), 3, "DEPTH, an experiment, a host's RESULT");

    let b = bytes("seq_grown_clock_pong.bin");
    let mut r = Reader::new(Cursor::new(b.clone()), Side::Host);
    let m = r.read().unwrap().unwrap();
    assert_eq!(m, Message::ClockPong(ClockPong { seq: 7, t1_ns: T1_NS, t2_us: T2_US, t3_us: T3_US, boot: BOOT }));
    // written as this version writes it: the fields it knows
    assert_eq!(encode(&m).unwrap(), bytes("65_clock_pong.bin"));
    assert_eq!(b.len(), bytes("65_clock_pong.bin").len() + 4);

    let mut r = Reader::new(Cursor::new(bytes("seq_grown_pose.bin")), Side::Host);
    assert_eq!(r.read().unwrap(), Some(Message::Pose(Pose { ts_ns: 7, room: 1, ..Pose::default() })));
    let mut r = Reader::new(Cursor::new(bytes("seq_grown_picture.bin")), Side::Host);
    assert_eq!(r.read().unwrap(), Some(Message::Picture(Picture { flags: Picture::KEY, number: 8, ts_ns: 7, room: 1, data: vec![0, 0, 1, 0x67], ..Picture::default() })));
}

#[test]
fn every_refusal_is_refused() {
    for name in BAD {
        let b = bytes(name);
        let mut r = Reader::new(Cursor::new(b.clone()), sender(&b));
        match r.read() {
            Err(Error::Io(e)) if name == "bad_truncated.bin" => assert_eq!(e.kind(), ErrorKind::UnexpectedEof),
            Err(Error::Protocol(_)) if name != "bad_truncated.bin" => {}
            other => panic!("{name}: {other:?}"),
        }
    }
    // the limits are read before the payload: these files are the head alone
    assert_eq!(bytes("bad_length_over.bin").len(), 5);
    assert_eq!(bytes("bad_still_over.bin")[4], ty::STILL);
}
