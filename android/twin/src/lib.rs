//! The room's twin: what a camera should see of a room that is known, on FAF's rays.
//!
//! - [`Room`]: the twin the tracker asks ([`easyscanner_track::twin::Sight`]), and how it is read from a file;
//! - [`things`]: planes, boxes and cylinders with numbers, from a `things.json`;
//! - [`skin`]: the surface of a room built from a walk, from the points of its `room.ply`.
//!
//! In here everything is in the frame of `room.ply`, in metres and with z up; the map the tracker has is in the board's, in
//! millimetres, with y and z the other way.

pub mod skin;
pub mod things;

use std::path::Path;
use std::sync::Arc;

use easyscanner_track::twin::{Sight, Surface};
use faf_sight::{Ray, Scene, Shared, Thing};
use glam::Vec3;
use scan_algo::geom::V3;

/// Nothing in a room is farther, m.
const REACH_M: f32 = 30.0;

pub struct Room(Shared);

impl std::fmt::Debug for Room {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (triangles, solids) = self.0.now().size();
        write!(f, "a room of {triangles} triangles and {solids} other shapes")
    }
}

impl Room {
    pub fn new(things: &[Thing]) -> Result<Room, String> {
        Ok(Room(Shared::new(Scene::new(things).map_err(|e| e.to_string())?)))
    }

    /// Another room in this one's place: who looks at the moment sees the old one to the end of his look.
    pub fn put(&self, things: &[Thing]) -> Result<(), String> {
        self.0.put(Scene::new(things).map_err(|e| e.to_string())?);
        Ok(())
    }

    /// `file`: a `room.ply`, whose surface it is then, or a `things.json` with the `room.ply` it names beside it, if there is one.
    pub fn read(file: &Path) -> Result<Room, String> {
        // its room.json says so: then all of it stands turned against the board, and a tracker would be told of walls where there are none
        let told = std::fs::read(file.with_file_name("room.json")).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
        if told.is_some_and(|r| r["hangs"] == true) {
            return Err(format!("{}: its board hung on a wall, and the twin knows only rooms whose board lay", file.display()));
        }
        let things = if file.extension().is_some_and(|e| e.eq_ignore_ascii_case("ply")) { skin::of(file, None)? } else { things::of(file)? };
        if things.is_empty() {
            return Err(format!("{}: there is nothing in it to see", file.display()));
        }
        Room::new(&things).map_err(|e| format!("{}: {e}", file.display()))
    }
}

/// For [`easyscanner_host::boardless::OPEN_TWIN`].
pub fn open(file: &Path) -> Result<Arc<dyn Sight>, String> {
    let room = Room::read(file)?;
    eprintln!("the twin of {}: {room:?}", file.display());
    Ok(Arc::new(room))
}

/// A direction of the board's frame in the room's, or the other way: half a turn about x.
fn over(v: V3) -> Vec3 {
    Vec3::new(v[0] as f32, -v[1] as f32, -v[2] as f32)
}

impl Sight for Room {
    fn look(&self, eye: V3, rays: &[V3], seen: &mut Vec<Option<Surface>>) {
        let scene = self.0.now();
        let from = over(eye) * 1e-3;
        let rays: Vec<Ray> = rays.iter().map(|r| Ray { from, towards: over(*r), reach_m: REACH_M }).collect();
        let mut met = Vec::with_capacity(rays.len());
        scene.see_all(&rays, &mut met);
        seen.clear();
        seen.extend(met.into_iter().map(|m| m.map(|m| Surface { far: 1e3 * m.distance_m as f64, normal: [m.normal.x as f64, -m.normal.y as f64, -m.normal.z as f64], of: m.number })));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faf_sight::Shape;

    /// z up and metres in here, z into the table and millimetres in the map: both see one and the same room.
    #[test]
    fn the_map_sees_the_room_in_its_own_frame() {
        let plane = |number, on, normal| Thing { number, shape: Shape::Plane { on, normal, outline: Vec::new(), holes: Vec::new() } };
        // a floor half a metre under the board, and a wall two metres up its sheet
        let room = Room::new(&[plane(1, Vec3::new(0.0, 0.0, -0.5), Vec3::Z), plane(2, Vec3::new(0.0, 2.0, 0.0), Vec3::NEG_Y)]).unwrap();
        let mut seen = vec![None; 5];
        let eye = [100.0, 200.0, -400.0];
        room.look(eye, &[[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], &mut seen);
        let [floor, wall, none] = seen[..] else { panic!("{seen:?}") };
        let near = |s: Option<Surface>, far: f64, normal: V3, of: u32| s.is_some_and(|s| (s.far - far).abs() < 0.01 && (0..3).all(|k| (s.normal[k] - normal[k]).abs() < 1e-6) && s.of == of);
        assert!(near(floor, 900.0, [0.0, 0.0, -1.0], 1), "{floor:?}");
        assert!(near(wall, 2200.0, [0.0, 1.0, 0.0], 2), "{wall:?}");
        assert!(none.is_none());
        room.put(&[plane(3, Vec3::new(0.0, 0.0, -0.1), Vec3::Z)]).unwrap();
        room.look(eye, &[[0.0, 0.0, 1.0]], &mut seen);
        assert!(seen.len() == 1 && near(seen[0], 500.0, [0.0, 0.0, -1.0], 3), "{seen:?}");
        assert!(room.put(&[Thing { number: 4, shape: Shape::Mesh { corners: Vec::new(), triangles: vec![[0, 1, 2]] } }]).is_err());
    }

    #[test]
    fn a_file_without_anything_is_no_room() {
        let file = std::env::temp_dir().join(format!("easyscanner-room-{}.json", std::process::id()));
        std::fs::write(&file, r#"{"room": null, "things": []}"#).unwrap();
        let said = open(&file).unwrap_err();
        std::fs::remove_file(&file).unwrap();
        assert!(said.contains("nothing in it"), "{said}");
    }

    #[test]
    fn a_room_whose_board_hung_is_refused() {
        let folder = std::env::temp_dir().join(format!("easyscanner-hung-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("things.json"), r#"{"room": null, "things": []}"#).unwrap();
        for (told, why) in [(r#"{"hangs": true, "points": 5}"#, "hung on a wall"), (r#"{"points": 5}"#, "nothing in it")] {
            std::fs::write(folder.join("room.json"), told).unwrap();
            let said = open(&folder.join("things.json")).unwrap_err();
            assert!(said.contains(why), "{said}");
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
