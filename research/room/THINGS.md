# things.json, beside room.ply (first draft, may still grow; the names will not change their meaning)

Plain JSON, metres, in the frame of room.ply: z up, from the board (the builder's grid has y and z the other way: x, -y, -z). Written only when labelling is on; room.ply stays as it is.

    {"version": 1, "room": "room.ply", "points": 1982804,
     "things": [
       {"id": 12,                       lasting within the walk; a thing seen again keeps it; never given anew to another
        "name": "box", "second": "container", "certainty": 0.72,      null: not known how sure
        "group": "often",               fixed | hardly | often: how likely it moves by its class
        "moves": {"week": 0.28, "seen": false},     chance to stand elsewhere after a week; seen: it was found elsewhere during the walk
        "parent": 3, "by": "stands on", null, or: stands on | hangs on | part of | in (a bin, a box, a shelf)
        "views": 14, "visits": 2, "seen_s": [66.0, 95.8],
        "count": 4210,                  its points in things.bin
        "bounds": {"centre": [x, y, z], "size": [a, b, c], "turn": [qx, qy, qz, qw]},     about its measured points, z kept upright
        "shape": null                   nothing fits: take the points. Else one of
          {"kind": "plane", "centre": [], "normal": [], "outline": [[x, y, z], ...], "holes": [[...]], "seen": 0.83}      normal towards the room; seen: share of the outline that was measured
          {"kind": "box", "centre": [], "size": [a, b, c], "turn": [qx, qy, qz, qw], "faces": {"+x": 0.9, "-x": 0.0, ...}}     share of each face that was measured; 0: completed, or it stands there
          {"kind": "cylinder", "centre": [], "axis": [], "radius": r, "height": h, "arc_deg": 210, "seen": 0.6}
          each with "error_mm": {"median": 3.1, "p90": 8.0, "points": 640}   against laser points that had no say in the fit (null: there were none)
          and "sure_mm": {...}          one sigma of its sizes and of its distance at `centre`; null: that size is a guess
          and "sure_deg": 0.9           one sigma of how its normal or axis lies: at 1 m from `centre` one degree is 17 mm
        "refused": null                 why no shape was given, where one was tried ("31 % of its inside is seen empty"); null with "shape": null: none was tried
       }, ...]}

things.bin: for each point of room.ply, in its order, <u2: the id, 65535 for none.
What was measured are the points; what a shape adds is told by `seen` and `faces` and never written among the points.
