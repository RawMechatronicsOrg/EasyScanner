//! The clock exchange of the stream (docs/STREAM.md, "Clock"), whose
//! reference is the host: the phone pings, stamping `t1_ns` on its camera
//! clock; the host answers at once with `t2_us` (the ping read) and `t3_us`
//! (the pong written) on its reference clock, named by `boot`; the phone
//! stamps `t4_ns` once the pong is read and sends the four back as
//! `CLOCK_DONE`. The host writes each as an `x` line of `clock_NNNN.jsonl`
//! (docs/HOSTED.md), the line a phone writes for a hosted recording's
//! exchanges, and fits offset and drift by the lower envelope of the round
//! trips: a ping that waited behind video in the phone's socket has a long
//! round trip and does not count.

use std::time::Instant;

use serde_json::Value;

use crate::message::{ClockDone, ClockPing, ClockPong};

/// The host's reference clock: a monotonic counter in µs, named by `boot`,
/// which is new each time the program starts.
#[derive(Clone, Debug)]
pub struct RefClock {
    start: Instant,
    pub boot: u32,
}

impl RefClock {
    /// A clock that starts at 0 now, with a `boot` that is not the last
    /// run's (the hash of the time and the process, with the standard
    /// library's random keys).
    pub fn new() -> RefClock {
        use std::hash::{BuildHasher, Hasher};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
        h.write_u32(std::process::id());
        RefClock { start: Instant::now(), boot: h.finish() as u32 }
    }

    pub fn now_us(&self) -> i64 {
        self.start.elapsed().as_micros() as i64
    }
}

impl Default for RefClock {
    fn default() -> Self {
        RefClock::new()
    }
}

/// The host's answer to `ping`, read at `t2_us`; its `t3_us` is stamped
/// just before it is written.
pub fn pong(ping: &ClockPing, t2_us: i64, boot: u32) -> ClockPong {
    ClockPong { seq: ping.seq, t1_ns: ping.t1_ns, t2_us, t3_us: 0, boot }
}

/// The phone's finished exchange: `pong`, read whole at `t4_ns`.
pub fn done(pong: &ClockPong, t4_ns: i64) -> ClockDone {
    ClockDone { seq: pong.seq, t1_ns: pong.t1_ns, t2_us: pong.t2_us, t3_us: pong.t3_us, t4_ns, boot: pong.boot }
}

/// One exchange: `t1_ns` and `t4_ns` on the camera clock, `t2_us` and
/// `t3_us` on the reference clock named by `boot` (absent when a reference
/// gave none, as an HTTP reference may).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exchange {
    pub t1_ns: i64,
    pub t2_us: i64,
    pub t3_us: i64,
    pub t4_ns: i64,
    pub boot: Option<i64>,
}

impl From<&ClockDone> for Exchange {
    fn from(d: &ClockDone) -> Self {
        Exchange { t1_ns: d.t1_ns, t2_us: d.t2_us, t3_us: d.t3_us, t4_ns: d.t4_ns, boot: Some(d.boot as i64) }
    }
}

impl Exchange {
    /// The offset of the reference from the camera clock, ns:
    /// `θ = ((t2_us·1000 − t1_ns) + (t3_us·1000 − t4_ns)) / 2`.
    pub fn offset_ns(&self) -> f64 {
        let a = self.t2_us as i128 * 1000 - self.t1_ns as i128;
        let b = self.t3_us as i128 * 1000 - self.t4_ns as i128;
        (a + b) as f64 / 2.0
    }

    /// The round trip on the wire, ns: what the phone waited less what the
    /// reference took, `δ = (t4_ns − t1_ns) − (t3_us − t2_us)·1000`.
    pub fn delay_ns(&self) -> i64 {
        (self.t4_ns - self.t1_ns) - (self.t3_us - self.t2_us) * 1000
    }

    /// The camera clock in the middle of the exchange.
    pub fn mid_ns(&self) -> i64 {
        self.t1_ns + (self.t4_ns - self.t1_ns) / 2
    }

    /// The `x` line of `clock_NNNN.jsonl`, without its line end, the keys
    /// in the order a phone writes them (`ClockExchange.line` in the app).
    pub fn line(&self) -> String {
        let mut s = format!(
            r#"{{"k":"x","t1_ns":{},"t2_us":{},"t3_us":{},"t4_ns":{}"#,
            self.t1_ns, self.t2_us, self.t3_us, self.t4_ns
        );
        if let Some(b) = self.boot {
            s.push_str(&format!(r#","boot":{b}"#));
        }
        s.push('}');
        s
    }

    /// A line of `clock_NNNN.jsonl`: `None` for a line of another `k`,
    /// which a reader skips; `Some(Err)` for an `x` line it cannot read.
    pub fn parse_line(line: &str) -> Option<Result<Exchange, String>> {
        let v: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => return Some(Err(format!("not JSON: {e}"))),
        };
        if v.get("k").and_then(Value::as_str) != Some("x") {
            return None;
        }
        let int = |k: &str| v.get(k).and_then(Value::as_i64).ok_or_else(|| format!("no integer {k}"));
        Some((|| {
            let boot = match v.get("boot") {
                None | Some(Value::Null) => None,
                Some(b) => Some(b.as_i64().ok_or("boot is not an integer")?),
            };
            Ok(Exchange { t1_ns: int("t1_ns")?, t2_us: int("t2_us")?, t3_us: int("t3_us")?, t4_ns: int("t4_ns")?, boot })
        })())
    }
}

/// The exchanges cut where the reference changes: where `boot` changes or
/// `t2_us` goes backwards, another reference clock begins.
pub fn segments(xs: &[Exchange]) -> Vec<&[Exchange]> {
    let mut out = Vec::new();
    let mut start = 0;
    for i in 1..xs.len() {
        if xs[i].boot != xs[i - 1].boot || xs[i].t2_us < xs[i - 1].t2_us {
            out.push(&xs[start..i]);
            start = i;
        }
    }
    if start < xs.len() {
        out.push(&xs[start..]);
    }
    out
}

/// The reference clock as a line of the camera clock, fitted to the lower
/// envelope of one reference's exchanges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit {
    /// The camera time the line is centred on, ns.
    pub t_ref_ns: i64,
    /// The offset θ there, ns: reference minus camera.
    pub offset_ns: f64,
    /// The drift: dθ per ns of camera time (reference ns per camera ns, minus 1).
    pub drift: f64,
    /// The root mean square of the used exchanges' offsets about the line, µs.
    pub rms_us: f64,
    /// The shortest round trip of all, µs.
    pub min_rtt_us: f64,
    pub exchanges: usize,
    pub used: usize,
}

impl Fit {
    /// The reference clock at camera time `cam_ns`, ns.
    pub fn to_ref_ns(&self, cam_ns: i64) -> f64 {
        let dt = (cam_ns - self.t_ref_ns) as f64;
        cam_ns as f64 + self.offset_ns + self.drift * dt
    }

    /// The camera clock at reference time `ref_ns`, ns.
    pub fn to_camera_ns(&self, ref_ns: f64) -> f64 {
        // ref = cam + θ0 + d·(cam − t_ref) ⇒ cam = (ref − θ0 + d·t_ref) / (1 + d)
        (ref_ns - self.offset_ns + self.drift * self.t_ref_ns as f64) / (1.0 + self.drift)
    }
}

/// The fit of one reference's exchanges (cut them with [`segments`]
/// first): in each `bin_ns` of camera time the exchange with the shortest
/// round trip, a least-squares line of their offsets on camera time, then
/// the line again without those further from it than three times the
/// median distance (and 100 µs). One bin gives a line without drift.
/// `None` without an exchange.
pub fn fit(xs: &[Exchange], bin_ns: i64) -> Option<Fit> {
    let first = xs.first()?;
    let bin_ns = bin_ns.max(1);
    let mut best: Vec<&Exchange> = Vec::new();
    let mut bin = i64::MIN;
    for x in xs {
        let b = (x.mid_ns() - first.mid_ns()).div_euclid(bin_ns);
        match best.last_mut() {
            Some(last) if b == bin => {
                if x.delay_ns() < last.delay_ns() {
                    *last = x;
                }
            }
            _ => {
                bin = b;
                best.push(x);
            }
        }
    }
    let t_ref_ns = best.iter().map(|x| x.mid_ns() as i128).sum::<i128>() / best.len() as i128;
    let t_ref_ns = t_ref_ns as i64;
    let pts: Vec<(f64, f64)> = best.iter().map(|x| ((x.mid_ns() - t_ref_ns) as f64, x.offset_ns())).collect();
    let (mut a, mut b) = line(&pts);
    let mut used = pts.clone();
    if pts.len() > 2 {
        let mut dist: Vec<f64> = pts.iter().map(|(t, y)| (y - a - b * t).abs()).collect();
        dist.sort_by(f64::total_cmp);
        let limit = (3.0 * dist[dist.len() / 2]).max(100_000.0);
        let kept: Vec<(f64, f64)> = pts.iter().copied().filter(|(t, y)| (y - a - b * t).abs() <= limit).collect();
        if kept.len() >= 2 && kept.len() < pts.len() {
            (a, b) = line(&kept);
            used = kept;
        }
    }
    let rms = (used.iter().map(|(t, y)| (y - a - b * t).powi(2)).sum::<f64>() / used.len() as f64).sqrt();
    let min_rtt = xs.iter().map(Exchange::delay_ns).min()?;
    Some(Fit {
        t_ref_ns,
        offset_ns: a,
        drift: b,
        rms_us: rms / 1000.0,
        min_rtt_us: min_rtt as f64 / 1000.0,
        exchanges: xs.len(),
        used: used.len(),
    })
}

/// `y = a + b·t` by least squares; with one point, or all at one `t`, `b` is 0.
fn line(pts: &[(f64, f64)]) -> (f64, f64) {
    let n = pts.len() as f64;
    let mt = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let stt: f64 = pts.iter().map(|p| (p.0 - mt).powi(2)).sum();
    if stt == 0.0 {
        return (my, 0.0);
    }
    let sty: f64 = pts.iter().map(|p| (p.0 - mt) * (p.1 - my)).sum();
    let b = sty / stt;
    (my - b * mt, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An exchange against a reference `offset_ns` ahead that drifts by
    /// `drift`, with `out_ns` on the way there and `back_ns` on the way back.
    fn exchange(t1_ns: i64, offset_ns: i64, drift: f64, out_ns: i64, back_ns: i64) -> Exchange {
        let r = |cam: i64| cam + offset_ns + (drift * cam as f64) as i64;
        let t2 = r(t1_ns + out_ns);
        let t3 = t2 + 200_000;
        let t4 = t1_ns + out_ns + 200_000 + back_ns;
        Exchange { t1_ns, t2_us: t2.div_euclid(1000), t3_us: t3.div_euclid(1000), t4_ns: t4, boot: Some(7) }
    }

    #[test]
    fn offset_and_round_trip_are_the_formulas_of_hosted_md() {
        // the line of docs/HOSTED.md
        let x = Exchange { t1_ns: 218_388_400_000_000, t2_us: 123_456_789_012, t3_us: 123_456_789_410, t4_ns: 218_388_408_120_000, boot: Some(3_735_928_559) };
        assert_eq!(x.delay_ns(), 8_120_000 - 398_000);
        let theta = ((123_456_789_012i128 * 1000 - 218_388_400_000_000) + (123_456_789_410i128 * 1000 - 218_388_408_120_000)) as f64 / 2.0;
        assert_eq!(x.offset_ns(), theta);
        assert_eq!(
            x.line(),
            r#"{"k":"x","t1_ns":218388400000000,"t2_us":123456789012,"t3_us":123456789410,"t4_ns":218388408120000,"boot":3735928559}"#
        );
        assert_eq!(Exchange::parse_line(&x.line()), Some(Ok(x)));
        let no_boot = Exchange { boot: None, ..x };
        assert!(!no_boot.line().contains("boot"));
        assert_eq!(Exchange::parse_line(&no_boot.line()), Some(Ok(no_boot)));
        assert_eq!(Exchange::parse_line(r#"{"k":"other","t":1}"#), None);
        assert!(matches!(Exchange::parse_line(r#"{"k":"x","t1_ns":1}"#), Some(Err(_))));
        assert!(matches!(Exchange::parse_line("{"), Some(Err(_))));
    }

    #[test]
    fn a_pong_and_its_done_carry_the_ping() {
        let p = pong(&ClockPing { seq: 9, t1_ns: 100 }, 55, 3);
        assert_eq!((p.seq, p.t1_ns, p.t2_us, p.boot), (9, 100, 55, 3));
        let d = done(&ClockPong { t3_us: 56, ..p }, 900);
        assert_eq!(Exchange::from(&d), Exchange { t1_ns: 100, t2_us: 55, t3_us: 56, t4_ns: 900, boot: Some(3) });
    }

    #[test]
    fn the_lower_envelope_finds_offset_and_drift_through_queued_pings() {
        let offset = -86_400_000_000_000i64;
        let drift = 20e-6;
        let mut xs = Vec::new();
        for i in 0..600 {
            let t1 = 1_000_000_000_000 + i * 100_000_000;
            // most pings wait behind video, out and back alike in ten; some come straight through
            let (out, back) = if i % 7 == 0 { (1_000_000, 1_000_000) } else { (1_000_000 + (i % 13) * 3_000_000, 2_000_000) };
            xs.push(exchange(t1, offset, drift, out, back));
        }
        let f = fit(&xs, 2_000_000_000).unwrap();
        assert_eq!(f.exchanges, 600);
        assert!((f.drift - drift).abs() < 1e-6, "drift {}", f.drift);
        for cam in [1_000_000_000_000i64, 1_030_000_000_000, 1_059_900_000_000] {
            let truth = cam as f64 + offset as f64 + drift * cam as f64;
            assert!((f.to_ref_ns(cam) - truth).abs() < 50_000.0, "at {cam}: {} vs {truth}", f.to_ref_ns(cam));
            assert!((f.to_camera_ns(f.to_ref_ns(cam)) - cam as f64).abs() < 1.0);
        }
        assert!(f.rms_us < 50.0, "rms {}", f.rms_us);
        assert!((f.min_rtt_us - 2000.0).abs() < 1.0, "min rtt {}", f.min_rtt_us);
    }

    #[test]
    fn one_exchange_is_a_line_without_drift() {
        let x = exchange(5_000, 1_000_000, 0.0, 1_000, 1_000);
        let f = fit(&[x], 2_000_000_000).unwrap();
        assert_eq!(f.drift, 0.0);
        assert_eq!(f.used, 1);
        assert!((f.offset_ns - x.offset_ns()).abs() < 1e-6);
        assert!(fit(&[], 1).is_none());
    }

    #[test]
    fn another_boot_or_a_reference_going_back_is_another_segment() {
        let a = Exchange { t1_ns: 1, t2_us: 10, t3_us: 11, t4_ns: 2, boot: Some(1) };
        let xs = [a, Exchange { t2_us: 20, ..a }, Exchange { t2_us: 5, ..a }, Exchange { t2_us: 30, boot: Some(2), ..a }];
        let s = segments(&xs);
        assert_eq!(s.iter().map(|s| s.len()).collect::<Vec<_>>(), vec![2, 1, 1]);
        assert!(segments(&[]).is_empty());
    }

    #[test]
    fn the_reference_clock_runs_from_zero() {
        let c = RefClock::new();
        let a = c.now_us();
        assert!((0..1_000_000).contains(&a));
        assert!(c.now_us() >= a);
    }
}
