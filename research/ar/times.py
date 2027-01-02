"""Where a frame's time goes today, from what captures wrote down of themselves: no phone, no picture is read.

    python times.py CAPTURE [CAPTURE ...]

ms after the flash, which is the moment the picture shows; without flashes, after the middle of exposure and readout.
- on the phone's clock, of every frame: the readout's end, the camera's result, the encoder's output, the socket (the FRAME records' times, docs/STREAM.md).
- on the PC's, a second at a time, where the two clocks agree to 1 ms (`rms_us` of the stream's fit; in WSL they often do not): arrival, decoded, the engine, the result sent.
- `known`: a check that asks no clock of the PC's: how much later than the frame the newest of the gyroscope's samples is that the engine had when it began with the frame. Its
  samples are some 10 to 25 ms old by then themselves, for the phone sends them every 20 ms.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from shared.film import objects, records  # noqa: E402

READOUT = 29.65  # ms, of the A23, as measured; it says 20.09 of itself


def spread(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return "none" if not len(x) else "{:6.1f} {:6.1f} {:6.1f}".format(*np.percentile(x, [50, 95, 99]))


def one(folder):
    folder = Path(folder)
    rows = [r for v in sorted(folder.glob("video_*.mp4")) for r in records(v)]
    run = json.loads((folder / "run.json").read_text(encoding="utf8"))
    s = run["stream"]
    log = [r for r in objects(folder / "engine.jsonl") if r.get("k") == "frame"] if (folder / "engine.jsonl").is_file() else []
    lit = {r["ts_ns"]: r["meta"]["flash_at_ns"] / 1e6 for r in log if "flash_at_ns" in (r.get("meta") or {})}
    ms = lambda r, k: np.nan if r.get(k) is None else (r[k] - r["ts_ns"]) / 1e6  # noqa: E731
    exposed = lambda r: (r.get("exposure_ns") or np.nan) / 1e6  # noqa: E731
    shows = np.array([lit.get(r["ts_ns"], (exposed(r) + READOUT) / 2) for r in rows])
    size = [r["bytes"] for r in rows if r.get("bytes")]
    clean = s["clock"]["rms_us"] is not None and s["clock"]["rms_us"] < 1000
    print(f"\n== {folder.name}: {len(rows)} frames, exposure {np.nanmedian([exposed(r) for r in rows]):.0f} ms, {100 * len(lit) / max(1, len(rows)):.0f} % with a flash, "
          f"{s['last_status']['bytes_sent'] * 8 / 1e6 / (len(rows) / 30):.0f} Mbit/s up, clocks agree to {s['clock']['rms_us'] / 1000:.2f} ms" + (f", {np.median(size) / 1e3:.0f} kB a frame" if size else ""))
    print("  after the exposure's start: the picture's moment", spread(shows))
    print("  after that moment               median     95     99")
    print("  read out                      ", spread(np.array([exposed(r) + READOUT for r in rows]) - shows))
    for k, name in (("result_ns", "the camera's result           "), ("encoded_ns", "encoded                       "), ("sent_ns", "to the socket                 ")):
        print(" ", name, spread(np.array([ms(r, k) for r in rows]) - shows))
    if clean:
        m = float(np.nanmedian(shows))
        sec = [r for r in objects(folder / "stream.jsonl") if r.get("k") == "second" and (r.get("latency_ms") or {}).get("median")]
        for k, name in (("latency_ms", "arrived, medians of seconds   "), ("result_ms", "result sent, medians of seconds")):
            print(" ", name, spread([r[k]["median"] - m for r in sec]))
        print("  whole run: arrived {median} / {p95}".format(**s["latency_ms"]), "result sent {median} / {p95} after the exposure's start".format(**s["result_latency_ms"]))
    print("  decoding {median} / {p95} ms".format(**s["decode_ms"]), " engine {median} / {p95} ms".format(**s["engine_ms"]))
    known = [(r["imu"]["1"] - r["ts_ns"]) / 1e6 - lit.get(r["ts_ns"], np.nanmedian(shows)) for r in log if (r.get("imu") or {}).get("1")]
    print("  known (by the gyroscope)      ", spread(known))


if __name__ == "__main__":
    for f in sys.argv[1:]:
        one(f)
