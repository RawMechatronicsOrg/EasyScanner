"""Writes the golden messages of `easyscanner.stream.v1` (docs/STREAM.md).

One file per message type, two sequences and the messages a reader must
refuse, into android/app/src/test/resources/stream/. They are made here with
`struct`, from the contract alone, so that neither implementation is checked
against itself: the app's JVM tests (StreamFixturesTest.kt) and the Rust
crate's (core/stream/tests/fixtures.rs) both read every file, check the
fields below, and write each valid message again byte for byte.

    python -I android/tools/stream_fixtures.py

Run it again only to change the fixtures; both test suites hold the values.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import sys

OUT = pathlib.Path(__file__).resolve().parent.parent / 'app' / 'src' / 'test' / 'resources' / 'stream'

MiB = 1 << 20

T_FRAME_NS = 218_388_412_345_678
T1_NS = 218_388_400_000_000
T2_US = 123_456_789_012
T3_US = 123_456_789_410
T4_NS = 218_388_408_120_000
BOOT = 3_735_928_559  # 0xDEADBEEF: past i32, so a u32 read as signed shows
STREAM_ID = '5f1c2a9e0b7d'


def msg(kind: int, payload: bytes = b'') -> bytes:
    return struct.pack('<IB', len(payload) + 1, kind) + payload


def text(obj) -> bytes:
    return json.dumps(obj, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


AU = bytes.fromhex('00000001 2601af0940 8a')
CODEC = bytes.fromhex('00000001 40010c01ffff 00000001 420101 00000001 4401c0')
JPEG = bytes.fromhex('ffd8ffd9')

FRAME_RECORD = text({'ts_ns': T_FRAME_NS, 'frame_number': 4411, 'exposure_ns': 4_000_000, 'iso': 200})
STILL_JSON = text({'id': 'p0007', 'ts_ns': T_FRAME_NS, 'w': 4, 'h': 3, 'bytes': len(JPEG),
                   'sha256': hashlib.sha256(JPEG).hexdigest(), 'error': None})

VALID = {
    '01_hello.bin': msg(1, text({'schema': 'easyscanner.stream.v1', 'role': 'phone', 'stream_id': STREAM_ID,
                                 'app': 'easyscanner', 'app_version': '0.7.0',
                                 'accepts': [64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77]})),
    '02_frame.bin': msg(2, struct.pack('<qII', 218_388_412_345, 1, len(FRAME_RECORD)) + FRAME_RECORD + AU),
    '03_codec_config.bin': msg(3, CODEC),
    '04_imu.bin': msg(4, struct.pack('<qIfff', 1_000_000_000, 1, 0.5, -0.25, 1.0)
                      + struct.pack('<qIfff', 1_002_500_000, 2, 0.0, 9.75, -0.125)),
    '05_clock_ping.bin': msg(5, struct.pack('<Iq', 7, T1_NS)),
    '06_clock_done.bin': msg(6, struct.pack('<IqqqqI', 7, T1_NS, T2_US, T3_US, T4_NS, BOOT)),
    '07_status.bin': msg(7, text({'frames_encoded': 300, 'frames_sent': 298, 'frames_dropped': 2,
                                  'queue_ms': 33.5, 'result_latency_ms': None})),
    '08_still.bin': msg(8, struct.pack('<I', len(STILL_JSON)) + STILL_JSON + JPEG),
    '09_config.bin': msg(9, text({'camera': {'id': '0'}})),
    '10_command.bin': msg(10, text({'seq': 12, 'code': 8, 'arg': None})),
    '11_end.bin': msg(11, text({'reason': 'user'})),
    '64_hello.bin': msg(64, text({'schema': 'easyscanner.stream.v1', 'role': 'host', 'stream_id': STREAM_ID,
                                  'app': 'easyscanner-host', 'app_version': '0.1.0',
                                  'accepts': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                                  'engine': {'name': 'easyscanner-core', 'version': '0.1.0', 'frame_out_header': 78},
                                  'clock': {'boot': BOOT}, 'capture_id': '20261221-130500-5f1c2a'})),
    '65_clock_pong.bin': msg(65, struct.pack('<IqqqI', 7, T1_NS, T2_US, T3_US, BOOT)),
    '66_key_frame.bin': msg(66),
    # three header floats, then two more; the third is NaN (0x7FC00000), a slot not given
    '67_result.bin': msg(67, struct.pack('<qI', T_FRAME_NS, 3) + struct.pack('<ff', 640.0, 480.0)
                         + bytes.fromhex('0000c07f') + struct.pack('<ff', 1.0, 2.5)),
    '68_cloud.bin': msg(68, struct.pack('<qI', T_FRAME_NS, 2) + struct.pack('<fffB3x', 1.0, -2.0, 300.5, 1)
                        + struct.pack('<fffB3x', 0.0, 0.0, -0.125, 3)),
    '69_still_request.bin': msg(69, text({'id': 'p0007', 'meta': {'pose': 3}})),
    '70_command_answer.bin': msg(70, text({'seq': 12, 'code': 8, 'answer': 'scanning'})),
    # a key with a character of two bytes in UTF-8
    '71_messages.bin': msg(71, text({'calib': '', 'scan': 'scanning', 'imu': '±2 µs'})),
    '72_calibration.bin': msg(72, text({'name': 'live_intrinsics.json', 'content': None})),
    '73_host_status.bin': msg(73, text({'frames_received': 300, 'latency_ms': None,
                                        'capture_id': '20261221-130500-5f1c2a', 'writing': True})),
    '74_end.bin': msg(74, text({'reason': 'done'})),
    # known, and the gyroscope's axes given; a quarter turn about z
    '75_pose.bin': msg(75, struct.pack('<qIII', T_FRAME_NS, 5, 3_000_000_000, 2)
                       + struct.pack('<4f3f3f3ff', 0.5, 0.5, -0.5, 0.5, 1.25, -2.5, 1.5, 0.25, 0.0, -0.125, 0.0, 0.5, 0.0, 4.5)
                       + struct.pack('<II4f5f', 1440, 1080, 1100.0, 1100.5, 719.5, 539.5, 0.0625, -0.125, 0.0, 0.0, 0.03125)
                       + struct.pack('<4ff', 0.0, 0.75, -0.75, 0.0, 21.5)),
    # a piece of two dots, and one that is empty now
    '76_room.bin': msg(76, struct.pack('<IffI', 3_000_000_000, 0.25, 0.0625, 2)
                       + struct.pack('<ifffI', 1234, 0.5, -1.5, 2.25, 2) + bytes([0, 128, 255, 255, 127, 127, 0x1F, 0xF8]) + bytes([10, 20, 30, 0, 1, 2, 3, 4])
                       + struct.pack('<ifffI', -1, 0.0, 0.0, 0.0, 0)),
    # a key picture of 1152 x 864, its head and the first bytes of its parameter set
    '77_picture.bin': msg(77, struct.pack('<IIIqI', 80, 1, 41, T_FRAME_NS, 3_000_000_000)
                          + struct.pack('<4f3f', 0.5, 0.5, -0.5, 0.5, 1.25, -2.5, 1.5)
                          + struct.pack('<II4ff', 1152, 864, 900.0, 900.5, 575.5, 431.5, 0.25) + bytes.fromhex('00000001 6742c0')),
}

SEQUENCES = {
    # from a phone: a reserved DEPTH, an experiment, a host's RESULT (not a phone's type) — all
    # skipped by their length — then an END
    'seq_skip_unknown.bin': msg(12, b'\x01\x02\x03') + msg(200) + msg(67, struct.pack('<qI', 1, 0))
                            + msg(11, text({'reason': ''})),
    # grown at their end, a PICTURE at that of its head: the fields it knows are read, the rest ignored
    'seq_grown_picture.bin': msg(77, struct.pack('<IIIqI', 84, 1, 8, 7, 1) + bytes(56) + b'\xaa\xbb\xcc\xdd' + b'\x00\x00\x01\x67'),
    'seq_grown_pose.bin': msg(75, struct.pack('<qIII', 7, 0, 1, 0) + bytes(120) + b'\xaa'),
    'seq_grown_clock_pong.bin': msg(65, struct.pack('<IqqqI', 7, T1_NS, T2_US, T3_US, BOOT) + b'\xaa\xbb\xcc\xdd'),
}

# what a reader refuses: the connection ends
BAD = {
    'bad_length_zero.bin': struct.pack('<I', 0),
    # the head alone: refused on the length, before the payload is waited for
    'bad_length_over.bin': struct.pack('<IB', 16 * MiB + 1, 2),
    'bad_still_over.bin': struct.pack('<IB', 256 * MiB + 1, 8),
    'bad_imu_partial.bin': msg(4, struct.pack('<qIfff', 1, 1, 0, 0, 0) + b'\x00'),
    'bad_clock_ping_short.bin': msg(5, struct.pack('<Iq', 7, T1_NS)[:11]),
    'bad_clock_done_short.bin': msg(6, struct.pack('<IqqqqI', 7, T1_NS, T2_US, T3_US, T4_NS, BOOT)[:39]),
    'bad_clock_pong_short.bin': msg(65, struct.pack('<IqqqI', 7, T1_NS, T2_US, T3_US, BOOT)[:31]),
    'bad_frame_short.bin': msg(2, struct.pack('<qI', 1, 1) + b'\x00\x00\x00'),
    'bad_frame_record_overrun.bin': msg(2, struct.pack('<qII', 1, 1, 100) + b'{"ts_ns":1}'),
    'bad_frame_no_ts.bin': msg(2, struct.pack('<qII', 1, 1, 18) + b'{"frame_number":1}' + AU),
    'bad_json_array.bin': msg(7, b'[1,2]'),
    'bad_json_bom.bin': msg(7, b'\xef\xbb\xbf{}'),
    'bad_json_utf8.bin': msg(7, b'{"a":"\xff"}'),
    'bad_json_broken.bin': msg(11, b'{"reason":'),
    'bad_still_short.bin': msg(8, b'\x01\x00\x00'),
    'bad_still_json_overrun.bin': msg(8, struct.pack('<I', 50) + b'{"id":"p1"}'),
    'bad_result_short.bin': msg(67, struct.pack('<qI', 1, 0)[:11]),
    'bad_result_header.bin': msg(67, struct.pack('<qI', 1, 4) + struct.pack('<ff', 1.0, 2.0)),
    'bad_result_ragged.bin': msg(67, struct.pack('<qI', 1, 1) + struct.pack('<f', 1.0) + b'\x00\x00'),
    'bad_cloud_count.bin': msg(68, struct.pack('<qI', 1, 3) + struct.pack('<fffB3x', 1, 2, 3, 0) * 2),
    'bad_cloud_short.bin': msg(68, struct.pack('<q', 1) + b'\x00\x00'),
    'bad_pose_short.bin': msg(75, bytes(139)),
    'bad_picture_short.bin': msg(77, struct.pack('<I', 80) + bytes(75)),
    'bad_picture_head.bin': msg(77, struct.pack('<I', 79) + bytes(80)),
    'bad_picture_head_long.bin': msg(77, struct.pack('<I', 85) + bytes(80)),
    'bad_room_short.bin': msg(76, struct.pack('<IffI', 1, 0.25, 0.0625, 0)[:15]),
    'bad_room_dots.bin': msg(76, struct.pack('<IffI', 1, 0.25, 0.0625, 1) + struct.pack('<ifffI', 1, 0, 0, 0, 2) + bytes(15)),
    'bad_room_after.bin': msg(76, struct.pack('<IffI', 1, 0.25, 0.0625, 1) + struct.pack('<ifffI', 1, 0, 0, 0, 1) + bytes(9)),
    # the connection ends inside a message: an error, not a clean end
    'bad_truncated.bin': msg(7, text({'frames_sent': 1}))[:9],
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob('*.bin'):
        old.unlink()
    for name, data in {**VALID, **SEQUENCES, **BAD}.items():
        (OUT / name).write_bytes(data)
    print(f'{len(VALID)} messages, {len(SEQUENCES)} sequences, {len(BAD)} refusals in {OUT}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
