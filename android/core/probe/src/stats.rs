//! Quantiles, and the mapping from the phone's camera clock to the PC's.

use easyscanner_stream::clock::{self, Exchange, Fit};
use serde_json::{Value, json};

/// The fit's bins: in each second of camera time the exchange with the
/// shortest round trip counts (`easyscanner_stream::clock::fit`), as the host's.
pub const BIN_NS: i64 = 1_000_000_000;
/// The fit holds once it has this many exchanges, as the host's.
pub const MIN_EXCHANGES: usize = 10;

/// The PC's clock as a line of the camera clock: the lower-envelope fit of
/// the exchanges of the last reference (the probe has one), or `None` with
/// fewer than [`MIN_EXCHANGES`].
pub fn clock_fit(xs: &[Exchange]) -> Option<Fit> {
    clock::segments(xs).last().filter(|s| s.len() >= MIN_EXCHANGES).and_then(|s| clock::fit(s, BIN_NS))
}

/// From camera time `cam_ns` to PC time `t_us` (the reference clock the
/// pongs were stamped on), ms.
pub fn latency_ms(fit: &Fit, cam_ns: i64, t_us: i64) -> f64 {
    (t_us as f64 * 1000.0 - fit.to_ref_ns(cam_ns)) / 1e6
}

/// The quantile `q` (0 to 1) of `sorted`, interpolated between ranks; NaN when empty.
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// How a set of numbers spreads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spread {
    pub n: usize,
    pub min: f64,
    pub mean: f64,
    pub median: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

impl Spread {
    /// The finite values among `values`; `None` when there is none.
    pub fn of(values: impl IntoIterator<Item = f64>) -> Option<Spread> {
        let mut v: Vec<f64> = values.into_iter().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            return None;
        }
        v.sort_by(f64::total_cmp);
        Some(Spread {
            n: v.len(),
            min: v[0],
            mean: v.iter().sum::<f64>() / v.len() as f64,
            median: quantile(&v, 0.5),
            p95: quantile(&v, 0.95),
            p99: quantile(&v, 0.99),
            max: v[v.len() - 1],
        })
    }

    pub fn json(&self) -> Value {
        json!({"n": self.n, "min": r2(self.min), "mean": r2(self.mean), "median": r2(self.median),
               "p95": r2(self.p95), "p99": r2(self.p99), "max": r2(self.max)})
    }
}

pub fn spread_json(s: Option<Spread>) -> Value {
    s.map_or(Value::Null, |s| s.json())
}

/// Rounded to two decimals.
pub fn r2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_interpolate_between_ranks() {
        let v = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(quantile(&v, 0.5), 3.0);
        assert_eq!(quantile(&v, 0.0), 1.0);
        assert_eq!(quantile(&v, 1.0), 5.0);
        assert_eq!(quantile(&v, 0.95), 4.8);
        assert_eq!(quantile(&[7.0], 0.95), 7.0);
        assert!(quantile(&[], 0.5).is_nan());
        let s = Spread::of([5.0, f64::NAN, 1.0, 3.0, 2.0, 4.0]).unwrap();
        assert_eq!((s.n, s.min, s.median, s.max, s.mean), (5, 1.0, 3.0, 5.0, 3.0));
        assert!(Spread::of([f64::INFINITY]).is_none());
    }

    /// An exchange against a PC clock `offset_ns` ahead of the camera's that
    /// runs `drift` faster, `out_ns` on the way to the PC and `back_ns` back.
    fn exchange(t1_ns: i64, offset_ns: i64, drift: f64, out_ns: i64, back_ns: i64) -> Exchange {
        let pc = |cam: i64| cam + offset_ns + (drift * (cam - 1_000_000_000_000) as f64) as i64;
        let t2 = pc(t1_ns + out_ns);
        let t3 = t2 + 50_000;
        let t4 = t1_ns + out_ns + 50_000 + back_ns;
        Exchange { t1_ns, t2_us: t2.div_euclid(1000), t3_us: t3.div_euclid(1000), t4_ns: t4, boot: Some(1) }
    }

    #[test]
    fn the_mapping_finds_the_latency_through_pings_queued_behind_video() {
        // the camera clock is a phone's boot time, the PC's is the probe's run: far apart
        let offset = -1_000_000_000_000i64 + 2_000_000_000;
        let drift = 30e-6;
        let mut xs = Vec::new();
        for i in 0..300 {
            let t1 = 1_000_000_000_000 + i * 100_000_000;
            // one ping in five comes straight (1.5 ms each way); the others wait up to 40 ms behind video
            let (out, back) = if i % 5 == 0 { (1_500_000, 1_500_000) } else { (1_500_000 + (i % 9) * 5_000_000, 1_500_000) };
            xs.push(exchange(t1, offset, drift, out, back));
        }
        assert!(clock_fit(&xs[..MIN_EXCHANGES - 1]).is_none(), "too few exchanges: no fit");
        let fit = clock_fit(&xs).unwrap();
        assert!((fit.min_rtt_us - 3000.0).abs() < 1.0, "min rtt {}", fit.min_rtt_us);
        assert!((fit.drift - drift).abs() < 1e-6, "drift {}", fit.drift);
        // a frame exposed at camera time ts and arriving 87.5 ms later on the PC's clock
        for ts in [1_001_000_000_000i64, 1_015_000_000_000, 1_029_000_000_000] {
            let pc_ns = ts + offset + (drift * (ts - 1_000_000_000_000) as f64) as i64 + 87_500_000;
            let lat = latency_ms(&fit, ts, pc_ns / 1000);
            assert!((lat - 87.5).abs() < 0.05, "at {ts}: {lat} ms");
        }
    }
}
