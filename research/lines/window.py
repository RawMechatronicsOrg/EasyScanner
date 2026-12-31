"""The window beside the page (../../viewer): the cloud as it grows, drawn by a program of its own. The guide starts it and ends it, looks at it for no answer, and
goes on as ever where it is not built, does not come up, or falls over."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HOME = Path(__file__).resolve().parents[2] / "viewer"
NAME = "easyscanner-viewer" + (".exe" if sys.platform == "win32" else "")
QUIET = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)  # the tracker and the room come first


def built(told=None):
    """Where the program is: what `--viewer` names, or where cargo leaves it; None: it is not built."""
    target = os.environ.get("CARGO_TARGET_DIR")
    for f in [Path(told)] if told else [HOME / "target" / "release" / NAME, *([Path(target) / "release" / NAME] if target else [])]:
        if f.is_file():
            return f
    return None


class Window:
    """`asked`: None, it opens when somebody presses the button; "stay", by itself once a walk or a scan begins, and stays till a hand closes it; "scan", and it closes when that is over.
    When the guide ends, however that is, it closes too, but for one that shows a finished room and is to stay."""

    def __init__(self, asked, program, port, view, log, note=print):
        self.asked, self.program, self.log, self.note = asked, program, Path(log), note
        self.options = ["--room", f"http://127.0.0.1:{port}/room", "--host", f"http://127.0.0.1:{view}", "--led", *([] if asked == "scan" else ["--stays"])]
        self.p, self.lock, self.went, self.by_itself, self.closed = None, threading.Lock(), False, False, False
        if asked and not program:
            note(f"! the window is not built, the scan goes on without it: cargo build --release in {HOME}")

    @property
    def open(self):
        return self.p is not None and self.p.poll() is None

    def told(self):
        """For the page: whether it is open; None: there is none, and no button."""
        return self.open if self.program else None

    def start(self, by_itself=False):
        with self.lock:
            if self.open or not self.program:
                return
            try:
                with open(self.log, "ab") as log:
                    self.p = subprocess.Popen([str(self.program), *self.options], stdin=subprocess.PIPE, stdout=log, stderr=log, creationflags=QUIET)
            except OSError as e:
                self.p = None
                self.note(f"! the window did not open, the scan goes on without it: {e}")
                return
            self.by_itself = by_itself
            self.note("window  opened")

    def end(self):
        with self.lock:
            p, self.p = self.p, None
        if p and p.poll() is None:
            p.terminate()  # it has nothing to finish
            p.wait(5)

    def gone(self, p):
        """Whether `p`, which has ended, was still the one there is: a hand may have ended it, and opened another."""
        with self.lock:
            mine = self.p is p
            if mine:
                self.p = None
            return mine

    def toggle(self):
        if self.open:
            self.closed = True  # a hand did: it does not open by itself again
            self.end()
        else:
            self.closed = False
            self.start()

    def look(self, guide):
        """What becomes of it by what the guide is at."""
        u, p = guide.ui, self.p
        if p is not None and p.poll() is not None and self.gone(p):
            self.closed = True
            self.note("window  closed" if p.returncode == 0 else f"! the window fell over ({p.returncode}), the scan goes on without it: {self.log}")
        goes = guide.run is not None and u.get("view") in ("room", "scan")
        if goes and not self.went and self.asked and not self.closed:
            self.start(by_itself=True)
        self.went = goes
        if self.asked == "scan" and self.by_itself and self.open and not goes and (u.get("view") != "room" or u.get("done")):
            self.end()

    def watch(self, stage):
        def go():
            while True:
                try:
                    self.look(stage.guide)
                except Exception as e:  # nothing of it is worth a scan
                    self.note(f"! window: {e!r}")
                    time.sleep(5)
                time.sleep(0.25)
        if self.program:
            threading.Thread(target=go, daemon=True).start()
