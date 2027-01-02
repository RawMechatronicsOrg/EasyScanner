"""Jobs given out to several cards on several machines at once, each to whoever is free; the answers come as they are done."""

import json
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from wire import receive, send

AHEAD = 2  # jobs a worker holds: one it works on and one that has already travelled
EVEN = 16  # how sure each pixel is where the net does not say: none less than the others, so none is left out for it


def cards(file):
    """What FARM.json names, [(name, command)]: `python` is the one that runs this, `{here}` this folder."""
    here = str(Path(__file__).resolve().parent)
    return [(w["name"], [sys.executable if c == "python" else str(c).replace("{here}", here) for c in w["command"]]) for w in json.loads(Path(file).read_text(encoding="utf8"))["workers"]]


class Worker:
    def __init__(self, farm, number, name, command, log):
        self.farm, self.number, self.name, self.card, self.state = farm, number, name, "", "starting"
        self.has, self.done, self.pictures, self.ms, self.recent = {}, 0, 0, deque(maxlen=30), deque(maxlen=400)
        self.out, self.given, self.typical = queue.Queue(), 0, None  # the number of the last job it was given; ms it takes for one
        self.single = False  # its net looks at each picture by itself, and is sent the new ones only
        try:
            self.p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        except OSError as e:
            self.p, self.state = None, "gone"
            farm.note(f"{name}: {command[0]}: {e}")
            return
        threading.Thread(target=self.listen, daemon=True).start()
        threading.Thread(target=self.speak, daemon=True).start()

    def speak(self):
        """A worker at work does not listen: whoever has a job for it must not wait till it does."""
        while (job := self.out.get()) is not None:
            try:
                send(self.p.stdin, *job.told(self.single))
            except (OSError, ValueError):
                return  # `listen` sees that it is gone
        try:
            self.p.stdin.close()
        except OSError:
            pass

    def listen(self):
        while (got := receive(self.p.stdout)) is not None:
            head, body = got
            if "ready" in head:
                self.card, self.single, self.state = head["ready"], head.get("single", False), "ready"
            elif "failed" in head:
                self.state = "no room on the card"
                self.farm.back(self, head["id"])
                self.farm.note(f"{self.name}: {head['failed']}")
                threading.Timer(5, self.again).start()
            else:
                job = self.has.pop(head["id"])
                n, h, w = head["shape"]
                self.done, self.pictures = self.done + 1, self.pictures + n
                self.ms.append(head["ms"])
                self.typical = float(np.median(self.ms))  # `ms` is this thread's alone
                self.recent.append((time.monotonic(), n))
                depth = np.frombuffer(body, "<u2", n * h * w).reshape(n, h, w)
                sure = np.frombuffer(body, np.uint8, n * h * w, 2 * n * h * w).reshape(n, h, w) if len(body) > depth.nbytes else np.full((n, h, w), EVEN, np.uint8)
                self.farm.answers.put((job, self, depth, sure))
            self.farm.give()
        with self.farm.lock:  # from here on nobody gives it a job
            if self.state == "ended":
                return
            self.state = "gone"
        self.farm.note(f"{self.name} is gone, its jobs go to the others")
        for i in list(self.has):
            self.farm.back(self, i)
        self.farm.give()

    def again(self):
        if self.state == "no room on the card":
            self.state = "ready"
            self.farm.give()

    def told(self):
        now = time.monotonic()
        n = sum(k for t, k in list(self.recent) if now - t < 5)
        return {"name": self.name, "card": self.card, "state": self.state, "pictures": self.pictures, "a_second": round(n / 5, 1), "ms": round(self.typical) if self.typical else None}


class Job:
    """`views`: (.jpg, K, pose) of each, the `new` last ones are asked for; `about` comes back with the answer."""

    def __init__(self, views, new, about=None):
        jpg = [x for x, _, _ in views]
        self.body, self.about, self.new, self.begun = b"".join(jpg), about, new, time.monotonic()
        self.head = {"new": new, "bytes": [len(j) for j in jpg], "K": [k.tolist() for _, k, _ in views], "poses": [p.tolist() for _, _, p in views]}

    def told(self, single):
        """(header, body) as they are sent. A net that looks at each picture by itself is spared those that were kept before the new ones."""
        if not single:
            return self.head, self.body
        first, some = len(self.head["bytes"]) - self.new, self.head["bytes"]
        return self.head | {k: self.head[k][first:] for k in ("bytes", "K", "poses")}, self.body[sum(some[:first]):]


class Farm:
    """`workers`: [(name, command)]; `log`: an open file for what they say. `answers`: (job, worker, depth, sure) of each job:
    depth (new, h, w) in 1/4000 m, sure in 1/16, the same everywhere from a net that does not say."""

    def __init__(self, workers, log=None, most=60, quiet=False):
        self.waiting, self.lock, self.answers, self.notes, self.count, self.most, self.dropped = deque(), threading.Lock(), queue.Queue(), [], 0, most, 0
        self.quiet, self.workers = quiet, []
        for i, (name, command) in enumerate(workers):
            self.workers.append(Worker(self, i, name, command, log))

    def note(self, text):
        self.notes.append(text)
        if not self.quiet:
            print("!", text, flush=True)

    def put(self, job):
        with self.lock:
            job.head["id"] = self.count = self.count + 1
            self.waiting.append(job)
            if len(self.waiting) > self.most:  # they do not keep up: the oldest goes, the picture must not fall behind the hand
                self.waiting.popleft()
                self.dropped += 1
        self.give()

    def back(self, worker, number):
        with self.lock:
            if job := worker.has.pop(number, None):
                self.waiting.appendleft(job)

    def give(self):
        while True:
            with self.lock:
                free = [w for w in self.workers if w.state == "ready" and len(w.has) < AHEAD]
                if not free or not self.waiting:
                    return
                # to the one that has been idle longest, so that all share the work; when none is, to who will be through with it first
                w = min(free, key=lambda w: (1, (len(w.has) + 1) * (w.typical or 200)) if w.has else (0, w.given))
                job = self.waiting.popleft()
                w.has[job.head["id"]], w.given = job, self.count
            w.out.put(job)

    def left(self):
        with self.lock:
            return len(self.waiting) + sum(len(w.has) for w in self.workers) if any(w.state in ("ready", "starting", "no room on the card") for w in self.workers) else 0

    def end(self):
        there = [w for w in self.workers if w.p]
        for w in there:
            w.state = "ended"
            w.out.put(None)
        for w in there:
            try:
                w.p.wait(15)
            except subprocess.TimeoutExpired:
                w.p.kill()
