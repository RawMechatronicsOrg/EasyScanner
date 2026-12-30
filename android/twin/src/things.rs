//! Planes, boxes and cylinders with numbers, from a `things.json` (README.md has its fields).
//!
//! What it does not know in the file it leaves alone, for the format still grows; what it needs and does not find, it says.
//! A thing whose shape has not been measured well enough is seen as the points it was measured by instead.

use std::path::Path;

use faf_sight::{Shape, Thing};
use glam::{Quat, Vec3};
use serde::Deserialize;

use crate::skin::{self, NOBODY};

/// A shape is taken when laser points that had no say in it lie so near, mm, half of them and nine tenths; and a plane, a wall or a
/// floor, also where there were none. Of a box or a cylinder what was measured is this much at least: what is only supposed hides nothing.
const NEAR_MM: (f64, f64) = (15.0, 45.0);
const MEASURED: f64 = 0.5;

#[derive(Deserialize)]
struct File {
    /// The points beside it; none: there is nothing but the shapes.
    room: Option<String>,
    things: Vec<Told>,
}

#[derive(Deserialize)]
struct Told {
    id: u32,
    shape: Option<Form>,
}

#[derive(Deserialize)]
struct Form {
    error_mm: Option<Error>,
    #[serde(flatten)]
    kind: Kind,
}

#[derive(Deserialize)]
struct Error {
    median: f64,
    p90: f64,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Kind {
    Plane {
        centre: [f64; 3],
        normal: [f64; 3],
        /// None, or an empty one: it is endless.
        #[serde(default)]
        outline: Vec<[f64; 3]>,
        #[serde(default)]
        holes: Vec<Vec<[f64; 3]>>,
    },
    Box {
        centre: [f64; 3],
        size: [f64; 3],
        turn: [f64; 4],
        #[serde(default)]
        faces: std::collections::BTreeMap<String, f64>,
    },
    Cylinder {
        centre: [f64; 3],
        axis: [f64; 3],
        radius: f64,
        height: f64,
        #[serde(default = "whole")]
        seen: f64,
    },
    #[serde(other)]
    Other,
}

fn whole() -> f64 {
    1.0
}

fn at(v: [f64; 3]) -> Vec3 {
    Vec3::from_array(v.map(|v| v as f32))
}

impl Form {
    /// As it is seen, where it is known well enough.
    fn shape(self) -> Option<Shape> {
        let near = self.error_mm.map(|e| e.median <= NEAR_MM.0 && e.p90 <= NEAR_MM.1);
        match self.kind {
            Kind::Plane { centre, normal, outline, holes } if near != Some(false) => {
                Some(Shape::Plane { on: at(centre), normal: at(normal), outline: outline.into_iter().map(at).collect(), holes: holes.into_iter().map(|h| h.into_iter().map(at).collect()).collect() })
            }
            // of the six faces three are seen from any one place
            Kind::Box { centre, size, turn, faces } if near == Some(true) && (faces.is_empty() || faces.values().sum::<f64>() / 3.0 >= MEASURED) => {
                Some(Shape::Box { centre: at(centre), half: 0.5 * at(size), turn: Quat::from_array(turn.map(|v| v as f32)) })
            }
            Kind::Cylinder { centre, axis, radius, height, seen } if near == Some(true) && 2.0 * seen >= MEASURED => {
                Some(Shape::Cylinder { centre: at(centre), axis: at(axis), radius: radius as f32, half_height: 0.5 * height as f32 })
            }
            _ => None,
        }
    }
}

/// What is told in `file`, and of all else the points.
pub fn of(file: &Path) -> Result<Vec<Thing>, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let told: File = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut things: Vec<Thing> = told.things.into_iter().filter_map(|t| Some(Thing { number: t.id, shape: t.shape?.shape()? })).collect();
    let Some(room) = told.room else { return Ok(things) };
    let (ply, bin) = (file.with_file_name(room), file.with_file_name("things.bin"));
    let shaped: std::collections::HashSet<u32> = things.iter().map(|t| t.number).collect();
    if shaped.is_empty() && !bin.exists() {
        return skin::of(&ply, None);
    }
    let whose = std::fs::read(&bin).map_err(|e| format!("{}: {e}; it says which points of {} are whose", bin.display(), ply.display()))?;
    let whose: Vec<u32> = whose.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32).collect();
    // the points of what has a shape are that shape; those past the end are nobody's
    things.extend(skin::of(&ply, Some(&|i| Some(whose.get(i).copied().unwrap_or(NOBODY)).filter(|n| !shaped.contains(n))))?);
    Ok(things)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(name: &str, text: &str) -> Result<Vec<Thing>, String> {
        let file = std::env::temp_dir().join(format!("easyscanner-things-{}-{name}.json", std::process::id()));
        std::fs::write(&file, text).unwrap();
        let got = of(&file);
        std::fs::remove_file(&file).unwrap();
        got
    }

    #[test]
    fn shapes_are_taken_as_far_as_they_were_measured() {
        let near = r#""error_mm": {"median": 3.1, "p90": 8.0, "points": 640}"#;
        let shapes = [
            (1, format!(r#"{{"kind": "plane", "centre": [0,0,0], "normal": [0,0,1], "outline": [[0,0,0],[1,0,0],[1,1,0]], "seen": 0.8, {near}}}"#)),
            (2, r#"{"kind": "plane", "centre": [0,0,1], "normal": [0,0,1], "error_mm": null, "more": {"a": 1}}"#.into()),
            (3, r#"{"kind": "plane", "centre": [0,0,2], "normal": [0,0,1], "error_mm": {"median": 40, "p90": 90, "points": 5}}"#.into()),
            (4, format!(r#"{{"kind": "box", "centre": [0,0,3], "size": [1,2,3], "turn": [0,0,0,1], "faces": {{"+x": 0.9, "-x": 0.0, "+y": 0.8}}, {near}}}"#)),
            (5, format!(r#"{{"kind": "box", "centre": [0,0,3], "size": [1,2,3], "turn": [0,0,0,1], "faces": {{"+x": 0.9, "-x": 0.0}}, {near}}}"#)),
            (6, r#"{"kind": "box", "centre": [0,0,3], "size": [1,2,3], "turn": [0,0,0,1]}"#.into()),
            (7, format!(r#"{{"kind": "cylinder", "centre": [0,0,3], "axis": [0,0,1], "radius": 0.1, "height": 1, "arc_deg": 210, "seen": 0.6, {near}}}"#)),
            (8, format!(r#"{{"kind": "cone", "centre": [0,0,3], {near}}}"#)),
            (9, "null".into()),
        ];
        let all = shapes.iter().map(|(id, s)| format!(r#"{{"id": {id}, "name": "a", "group": "fixed", "shape": {s}}}"#)).collect::<Vec<_>>().join(",");
        let got = read("taken", &format!(r#"{{"version": 1, "room": null, "points": 0, "things": [{all}]}}"#)).unwrap();
        assert_eq!(got.iter().map(|t| t.number).collect::<Vec<_>>(), [1, 2, 4, 7]);
        crate::Room::new(&got).unwrap();
    }

    #[test]
    fn what_is_wrong_is_said() {
        assert!(read("text", "no").unwrap_err().contains("things"));
        assert!(read("none", r#"{"things": [{"id": 1, "shape": {"kind": "plane", "centre": [0,0]}}]}"#).is_err());
        assert!(read("room", r#"{"room": "not-there.ply", "things": []}"#).unwrap_err().contains("not-there.ply"));
    }
}
