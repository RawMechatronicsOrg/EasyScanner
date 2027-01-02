//! Rays asked of a room's twin, for a program of another kind: `twin-ask <room.ply or things.json> < rays > answers`.
//!
//! All in the board's frame, mm, little-endian f64. A ray is six: the eye, and where it looks, of any length. Its answer is five: how
//! far off the first surface is, its normal towards the eye, and its number; the first is NaN where there is none.

use std::io::{Read, Write};

use easyscanner_track::twin::Sight;
use easyscanner_twin::Room;
use scan_algo::geom::normalize;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file = std::env::args().nth(1).ok_or("which room?")?;
    let t = std::time::Instant::now();
    let room = Room::read(file.as_ref())?;
    eprintln!("{room:?}, read in {:.2} s", t.elapsed().as_secs_f64());
    let mut bytes = Vec::new();
    std::io::stdin().lock().read_to_end(&mut bytes)?;
    let v: Vec<f64> = bytes.as_chunks().0.iter().map(|b| f64::from_le_bytes(*b)).collect();
    let (mut answers, mut seen) = (Vec::with_capacity(v.len() * 7), Vec::new());
    // a frame's rays are from one place
    for of in v.as_chunks::<6>().0.chunk_by(|a, b| a[..3] == b[..3]) {
        let rays: Vec<_> = of.iter().map(|r| normalize([r[3], r[4], r[5]]).unwrap_or([0.0; 3])).collect();
        room.look([of[0][0], of[0][1], of[0][2]], &rays, &mut seen);
        for s in &seen {
            let a = s.map_or([f64::NAN; 5], |s| [s.far, s.normal[0], s.normal[1], s.normal[2], s.of as f64]);
            a.iter().for_each(|v| answers.extend(v.to_le_bytes()));
        }
    }
    std::io::stdout().lock().write_all(&answers)?;
    Ok(())
}
