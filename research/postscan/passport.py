"""One page about a scan: is it good, what it measures, what was guessed. passport.html in the output folder.

  passport.py <folder>     the page again, from the folder's report.json
"""

import argparse
import base64
import html
import sys
from pathlib import Path

import cv2
import numpy as np

import gaps
import look

# value: (good up to, bad from, words, unit). Between the two: usable, with a remark
LIMITS = {
    "kept_back_px": (0.65, 1.0, "Pose error on board corners kept back", "px"),
    "passes_spread_mm": (0.35, 0.6, "Spread between laser passes", "mm"),
    "points_to_mesh_mm": (0.25, 0.5, "From laser points to the model, median", "mm"),
    "guessed_share": (0.12, 0.3, "Share of the surface the laser did not reach", "%"),
    "one_side_share": (0.08, 0.25, "Share of a thin part seen from one side only", "%"),
    "missed_share": (0.08, 0.25, "Share of gaps worth going back for", "%"),
    "stereo_minus_laser_mm": (0.15, 0.3, "Laser against stereo, on average", "mm"),
    "phones_apart_mm": (0.15, 0.4, "From one phone's surface to the other's", "mm"),
    "third_alike": (0.75, 0.5, "Texture likeness to the third of frames kept back", ""),
}
SPOILS = ("kept_back_px", "passes_spread_mm", "points_to_mesh_mm", "stereo_minus_laser_mm", "phones_apart_mm")  # bad here: no shooting more will help
MOVED = (0.1, 0.5)  # degrees, mm: two phones further than this from their calibration have moved on the mount
WORDS = {"good": "good", "more": "scan more", "bad": "unusable"}


def values(report):
    flat = {k: v for step in report.values() if isinstance(step, dict) for k, v in step.items()}
    out = {}
    for k in LIMITS:
        v = flat.get(k)
        v = v[0] if isinstance(v, list) else v
        if isinstance(v, (int, float)) and np.isfinite(v):
            out[k] = abs(float(v))
    return flat, out


def grade(k, v):
    good, bad = LIMITS[k][:2]
    if good < bad:
        return "good" if v <= good else "bad" if v >= bad else "fair"
    return "good" if v >= good else "bad" if v <= bad else "fair"


def verdict(report):
    """good, more (go back and scan what is missing) or bad (scan again), and why."""
    flat, v = values(report)
    worst = [LIMITS[k][2] for k in SPOILS if k in v and grade(k, v[k]) == "bad"]
    if flat.get("posed", 1) < 0.5 * flat.get("frames", 1):
        worst.append("The board was found in less than half of the frames")
    if worst:
        return "bad", worst
    if flat.get("never_touched_cm2", 0) or any(grade(k, v.get(k, 0)) != "good" for k in ("missed_share", "guessed_share", "one_side_share")):
        holes = report.get("gaps with stereo", report.get("gaps"))
        if holes is None:  # two scans joined: there is nothing on the board any more to go back to
            why = {"guessed_share": "Even after joining, {:.0%} of the surface is not measured: where it is red, another scan is needed.",
                   "one_side_share": "{:.0%} of this thin part was seen from one side only: another scan has to show what is behind it."}
            return "more", [words.format(v[k]) for k, words in why.items() if grade(k, v.get(k, 0)) != "good"]
        if not holes["stand"] and holes["out_of_reach_cm2"] == 0:
            return "more", ["No big holes, but the laser missed many small places: sweep the line over the whole object again."]
        return "more", gaps.advice(holes, report.get("surface", {}))
    return "good", []


def decisions(f):
    """What the program chose, in words."""
    out = []
    if "wall_mm" in f:
        out.append(f"A thin part: the two scans lie back to back. The second was turned by {f['turned_deg']}° and laid where its side runs as evenly behind the first "
                   f"as can be, {f['wall_mm']:.1f} mm on most of it. Its sides are kept at least 0.8 mm apart, so of a thinner wall the thickness is not true.")
        if f.get("next_way", 0) > 0.7:
            out.append("It fits in another way nearly as well, and the better one was taken because it was asked for: look whether it is the right one.")
        if "of_the_whole" in f:
            out.append(f"Of the scan of the whole {f['of_the_whole']:.0%} was taken for this part.")
    elif "turned_deg" in f:
        out.append(f"The second scan was turned by {f['turned_deg']}° and laid on the first, {f['apart_mm']:.2f} mm apart; {f['contradicts']:.0%} of the points contradict it.")
    if "flashes_both_saw" in f:
        out.append(f"Two phones: {f['flashes']} flashes, the board seen by both in {f['flashes_both_saw']}. {f['placed_by_the_other']} frames got their place from the other phone.")
        turn, shift = f.get("mount_off_calibration", (0, 0))
        if turn > MOVED[0] or shift > MOVED[1]:
            out.append(f"The phones stand {turn:.2f}° and {shift:.1f} mm from where they were calibrated to each other. This scan has found their place by itself: calibrate them anew before the next.")
    if "lens" in f:
        out.append(f"Lens: {'refined from this film' if f['lens'] == 'refined' else 'taken from the phone calibration'}.")
    off = [f[k][0] for k in ("without_board_kept_back_mm", "without_board_open_kept_back_mm") if k in f]
    if off:
        out.append(f"Frames without the board, placed by the tracker: {f['without_board']}. On test stretches of {f['without_board_kept_back_s']:.0f} s it is {max(off):.2f} mm off the board; "
                   f"the longest stretch without the board is {f['without_board_longest_s']:.0f} s.")
    if any(k in f for k in ("without_board_why", "without_board_open_why")):
        out.append("Some frames without the board were not used: the board and the tracker saw too little of the same place to check the tracker there.")
    if f.get("sheet") == "as calibrated":
        out.append("Laser plane: from the phone calibration, which turned out no worse than a new one.")
    elif "sheet" in f:
        was = f", the phone calibration was off by {abs(f['calibrated_sheet_bias_mm']):.1f} mm" if "calibrated_sheet_bias_mm" in f else ""
        out.append(f"Laser plane: fitted on the board{was}.")
    if "line_shifted" in f:
        out.append("The line of each frame was shifted to fit the board: this made the object more accurate." if f["line_shifted"] else "The line was not shifted frame by frame: it did not make the object more accurate.")
    if "stereo_used" in f:
        out.append("Stereo was added where there is no laser." if f["stereo_used"] else "Stereo was not used: too few points, or they contradict the laser.")
    if "lamp" in f:
        out.append("The place of the flash was found from the white paper." if f["lamp"] == "found" else "The flash is taken to be at the camera: the paper gave nothing more accurate.")
    if "frames_laid_by_the_picture" in f:
        out.append("Frames were also aligned by the picture." if f["frames_laid_by_the_picture"] else "Frames were not aligned by the picture: it did not get better.")
    if f.get("thin_parts_left_out"):
        out.append(f"Thin parts that stick out, left out of the model: {f['thin_parts_left_out']}. The laser does not measure wires and rings this way.")
    if f.get("also_on_the_board"):
        out.append(f"Other things on the board besides the object: {f['also_on_the_board']}. The biggest one was taken.")
    return out


def write(job, mesh, name):
    kind, why = verdict(job.report)
    flat, v = values(job.report)
    pictures = []
    if "colour" in job.report:
        im = cv2.imread(str(job.out / "colour.png"))[..., ::-1]
        paint = look.textured(mesh, np.load(job.work / "uv.npz")["uv"], im)
        pictures.append(("Model", look.sheet([look.picture(mesh, d, colour=paint) for d in look.ring()])))
    pictures.append(("Red was not measured, it is guessed", look.sheet([look.picture(mesh, d, 560, 380, look.guessed(mesh)) for d in [*look.ring(), (0.3, -0.4, -0.8), (0, 0, 1)]], 3)))
    last = "gaps with stereo" if "gaps with stereo" in job.report else "gaps"
    if last in job.report:
        pictures.append(("Gaps and where to scan them from", cv2.imread(str(job.out / f"{last}.png"))[..., ::-1]))
    rows = [("Size over the measured points, mm", " × ".join(f"{x:.1f}" for x in flat["size_mm"]), "")]
    if flat.get("flat_sides_mm"):
        rows.append(("Between flat sides, mm", " × ".join(f"{x:.2f}" for x in flat["flat_sides_mm"]), ""))
    rows += [("Volume, cm³", f"{flat['volume_cm3']:.0f}", "")]
    for k, x in v.items():
        good, _, words, unit = LIMITS[k]
        s = 100 if unit == "%" else 1
        rows.append((f"{words}{', ' + unit if unit else ''}", f"{x * s:.{0 if s == 100 else 2}f}", grade(k, x), f"{'up to' if LIMITS[k][0] < LIMITS[k][1] else 'from'} {good * s:g}"))
    if "finest_real_pairs_per_mm" in flat:
        rows.append(("Finest real detail of the texture, mm", f"{0.5 / flat['finest_real_pairs_per_mm']:.2f}" if flat["finest_real_pairs_per_mm"] else "none", ""))
    table = "".join(f"<tr class='{r[2]}'><td>{html.escape(r[0])}</td><td>{r[1]}</td><td>{r[3] if len(r) > 3 else ''}</td></tr>" for r in rows)
    images = "".join(f"<h2>{t}</h2><img alt='{t}' src='data:image/jpeg;base64,{_jpeg(im)}'>" for t, im in pictures)
    items = lambda x: "<ul>" + "".join(f"<li>{html.escape(s)}</li>" for s in x) + "</ul>"
    took = sum(s.get("seconds", 0) for s in job.report.values() if isinstance(s, dict))
    (job.out / "passport.html").write_text(PAGE.format(
        name=html.escape(name), kind=kind, word=WORDS[kind], why=items(why) if why else "", table=table, images=images, decisions=items(decisions(flat)),
        minutes=f"{took / 60:.0f}"), encoding="utf-8")
    job.report["verdict"] = {"verdict": kind, "why": why}
    job.save()
    return kind, why


def _jpeg(im):
    return base64.b64encode(cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Scan passport {name}</title>
<style>
body {{ font: 16px/1.5 system-ui, sans-serif; max-width: 960px; margin: 24px auto; padding: 0 16px; color: #1c1e21; background: #fff }}
h1 {{ font-size: 24px; margin: 0 0 12px }} h2 {{ font-size: 18px; margin: 32px 0 8px }}
.verdict {{ padding: 14px 18px; border-radius: 8px; color: #fff }} .verdict b {{ font-size: 22px }} .verdict ul {{ margin: 8px 0 0; padding: 0; list-style: none }}
.verdict.good {{ background: #1f7a43 }} .verdict.more {{ background: #9a5b00 }} .verdict.bad {{ background: #b3261e }}
table {{ border-collapse: collapse; width: 100% }} td, th {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid #ddd }}
tr.good td:nth-child(2) {{ color: #1f7a43; font-weight: 600 }} tr.fair td:nth-child(2) {{ color: #9a5b00; font-weight: 600 }} tr.bad td:nth-child(2) {{ color: #b3261e; font-weight: 600 }}
img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 6px }} small {{ color: #666 }}
</style>
<h1>Scan {name}</h1>
<div class="verdict {kind}"><b>{word}</b>{why}</div>
<h2>Numbers</h2><table><tr><th>What</th><th>Result</th><th>Good</th></tr>{table}</table>
<p><small>The scale comes from the board's square: if the print is off size, the model is off by the same factor. The numbers say how far the measurements
agree with each other, not with the object: only calipers check that. Processing time: {minutes} min.</small></p>
{images}
<h2>What the program decided</h2>{decisions}
</html>"""


def newest(job):
    """The mesh the texture is of, once there is one; before that the only one."""
    import mesh
    return mesh.Mesh.load(job.work / ("final.npz" if "colour" in job.report else "mesh.npz"))


def main():
    from stages import Job
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    job = Job(a.folder)
    kind, why = write(job, newest(job), Path(a.folder).name)
    print(WORDS[kind], *why, job.out / "passport.html", sep="\n")


if __name__ == "__main__":
    main()
