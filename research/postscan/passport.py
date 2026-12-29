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
    "kept_back_px": (0.65, 1.0, "Ошибка поз на отложенных углах доски", "px"),
    "passes_spread_mm": (0.35, 0.6, "Разброс проходов лазера", "мм"),
    "points_to_mesh_mm": (0.25, 0.5, "От точек лазера до модели, медиана", "мм"),
    "guessed_share": (0.12, 0.3, "Доля поверхности, которой лазер не коснулся", "%"),
    "missed_share": (0.08, 0.25, "Доля пропусков, за которыми стоит вернуться", "%"),
    "stereo_minus_laser_mm": (0.15, 0.3, "Лазер против стерео, в среднем", "мм"),
    "third_alike": (0.75, 0.5, "Сходство текстуры с отложенной третью кадров", ""),
}
SPOILS = ("kept_back_px", "passes_spread_mm", "points_to_mesh_mm", "stereo_minus_laser_mm")  # bad here: no shooting more will help
WORDS = {"good": "годен", "more": "доснять", "bad": "брак"}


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
        worst.append("Доска найдена меньше чем в половине кадров")
    if worst:
        return "bad", worst
    if flat.get("never_touched_cm2", 0) or any(grade(k, v.get(k, 0)) != "good" for k in ("missed_share", "guessed_share")):
        holes = report.get("gaps with stereo", report.get("gaps"))
        if holes is None:  # two scans joined: there is nothing on the board any more to go back to
            return "more", [f"И после склейки {v['guessed_share']:.0%} поверхности никто не измерил: где красное, нужен ещё один скан."]
        if not holes["stand"] and holes["out_of_reach_cm2"] == 0:
            return "more", ["Больших дыр нет, но лазер пропустил много мелких мест: пройди линией по всему предмету ещё раз."]
        return "more", gaps.advice(holes, report.get("surface", {}))
    return "good", []


def decisions(f):
    """What the program chose, in words."""
    out = []
    if "turned_deg" in f:
        out.append(f"Второй скан повёрнут на {f['turned_deg']}° и лёг на первый с расхождением {f['apart_mm']:.2f} мм; спорит с ним {f['contradicts']:.0%} точек.")
    if "lens" in f:
        out.append(f"Линза: {'уточнена по этой съёмке' if f['lens'] == 'refined' else 'взята из калибровки телефона'}.")
    off = [f[k][0] for k in ("without_board_kept_back_mm", "without_board_open_kept_back_mm") if k in f]
    if off:
        out.append(f"Кадры без доски: {f['without_board']} шт. взяты по трекеру. На проверочных отрезках по {f['without_board_kept_back_s']:.0f} с он расходится с доской на {max(off):.2f} мм; "
                   f"самый длинный кусок без доски {f['without_board_longest_s']:.0f} с.")
    if any(k in f for k in ("without_board_why", "without_board_open_why")):
        out.append("Часть кадров без доски не взята: доска и трекер слишком мало видели одно и то же место, проверить его не на чем.")
    if f.get("sheet") == "as calibrated":
        out.append("Плоскость лазера: из калибровки телефона, она оказалась не хуже новой.")
    elif "sheet" in f:
        was = f", калибровка телефона ошибалась на {abs(f['calibrated_sheet_bias_mm']):.1f} мм" if "calibrated_sheet_bias_mm" in f else ""
        out.append(f"Плоскость лазера: подогнана по доске{was}.")
    if "line_shifted" in f:
        out.append("Линия каждого кадра сдвинута по доске: на предмете от этого стало точнее." if f["line_shifted"] else "Линия по кадрам не сдвигалась: на предмете от этого точнее не становилось.")
    if "stereo_used" in f:
        out.append("Стерео добавлено там, где лазера нет." if f["stereo_used"] else "Стерео не использовано: точек мало или они спорят с лазером.")
    if "lamp" in f:
        out.append("Место вспышки найдено по белой бумаге." if f["lamp"] == "found" else "Вспышка считается стоящей у камеры: точнее по бумаге не вышло.")
    if "frames_laid_by_the_picture" in f:
        out.append("Кадры дополнительно совмещены по рисунку." if f["frames_laid_by_the_picture"] else "Кадры по рисунку не совмещались: лучше не становилось.")
    if f.get("thin_parts_left_out"):
        out.append(f"Тонкие торчащие детали не вошли в модель: {f['thin_parts_left_out']} шт. Проволоку и кольца лазер так не измеряет.")
    if f.get("also_on_the_board"):
        out.append(f"На доске лежало что-то ещё ({f['also_on_the_board']} шт.), взят самый большой предмет.")
    return out


def write(job, mesh, name):
    kind, why = verdict(job.report)
    flat, v = values(job.report)
    pictures = []
    if "colour" in job.report:
        im = cv2.imread(str(job.out / "colour.png"))[..., ::-1]
        paint = look.textured(mesh, np.load(job.work / "uv.npz")["uv"], im)
        pictures.append(("Модель", look.sheet([look.picture(mesh, d, colour=paint) for d in look.ring()])))
    pictures.append(("Красное никто не измерил, оно додумано", look.sheet([look.picture(mesh, d, 560, 380, look.guessed(mesh)) for d in [*look.ring(), (0.3, -0.4, -0.8), (0, 0, 1)]], 3)))
    last = "gaps with stereo" if "gaps with stereo" in job.report else "gaps"
    if last in job.report:
        pictures.append(("Пропуски и откуда их снять", cv2.imread(str(job.out / f"{last}.png"))[..., ::-1]))
    rows = [("Габарит по измеренным точкам, мм", " × ".join(f"{x:.1f}" for x in flat["size_mm"]), "")]
    if flat.get("flat_sides_mm"):
        rows.append(("Между плоскими сторонами, мм", " × ".join(f"{x:.2f}" for x in flat["flat_sides_mm"]), ""))
    rows += [("Объём, см³", f"{flat['volume_cm3']:.0f}", "")]
    for k, x in v.items():
        good, _, words, unit = LIMITS[k]
        s = 100 if unit == "%" else 1
        rows.append((f"{words}{', ' + unit if unit else ''}", f"{x * s:.{0 if s == 100 else 2}f}", grade(k, x), f"{'до' if LIMITS[k][0] < LIMITS[k][1] else 'от'} {good * s:g}"))
    if "finest_real_pairs_per_mm" in flat:
        rows.append(("Мельчайшая настоящая деталь текстуры, мм", f"{0.5 / flat['finest_real_pairs_per_mm']:.2f}" if flat["finest_real_pairs_per_mm"] else "нет", ""))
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


PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Паспорт скана {name}</title>
<style>
body {{ font: 16px/1.5 system-ui, sans-serif; max-width: 960px; margin: 24px auto; padding: 0 16px; color: #1c1e21; background: #fff }}
h1 {{ font-size: 24px; margin: 0 0 12px }} h2 {{ font-size: 18px; margin: 32px 0 8px }}
.verdict {{ padding: 14px 18px; border-radius: 8px; color: #fff }} .verdict b {{ font-size: 22px }} .verdict ul {{ margin: 8px 0 0; padding: 0; list-style: none }}
.verdict.good {{ background: #1f7a43 }} .verdict.more {{ background: #9a5b00 }} .verdict.bad {{ background: #b3261e }}
table {{ border-collapse: collapse; width: 100% }} td, th {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid #ddd }}
tr.good td:nth-child(2) {{ color: #1f7a43; font-weight: 600 }} tr.fair td:nth-child(2) {{ color: #9a5b00; font-weight: 600 }} tr.bad td:nth-child(2) {{ color: #b3261e; font-weight: 600 }}
img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 6px }} small {{ color: #666 }}
</style>
<h1>Скан {name}</h1>
<div class="verdict {kind}"><b>{word}</b>{why}</div>
<h2>Числа</h2><table><tr><th>Что</th><th>Вышло</th><th>Хорошо</th></tr>{table}</table>
<p><small>Масштаб взят из клетки доски: если распечатка не в размер, во столько же раз не в размер и модель. Числа говорят, насколько измерения
согласны между собой, а не с предметом: это проверяет только штангенциркуль. Счёт занял {minutes} мин.</small></p>
{images}
<h2>Что решила программа</h2>{decisions}
</html>"""


def main():
    import mesh
    from stages import Job
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    job = Job(a.folder)
    kind, why = write(job, mesh.Mesh.load(job.work / ("final.npz" if "colour" in job.report else "mesh.npz")), Path(a.folder).name)
    print(WORDS[kind], *why, job.out / "passport.html", sep="\n")


if __name__ == "__main__":
    main()
