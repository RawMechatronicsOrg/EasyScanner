"""Jobs given out to several cards on several machines at once, each to whoever is free; the answers come as they are done."""

import queue
import subprocess
import threading
import time
from collections import deque

import numpy as np

from wire import receive, send

AHEAD = 2  # jobs a worker holds: one it works on and one that has already travelled


class Worker:
    def __init__(self, farm, number, name, command, log):
        self.farm, self.number, self.name, self.card, self.state = farm, number, name, "", "starting"
        self.has, self.done, self.pictures, self.ms, self.recent = {}, 0, 0, deque(maxlen=30), deque(maxlen=400)
        self.out = threading.Lock()
        self.p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        threading.Thread(target=self.listen, daemon=True).start()

    def listen(self):
        while (got := receive(self.p.stdout)) is not None:
            head, body = got
            if "ready" in head:
                self.card, self.state = head["ready"], "ready"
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
                self.recent.append((time.monotonic(), n))
                depth = np.frombuffer(body, "<u2", n * h * w).reshape(n, h, w)
                sure = np.frombuffer(body, np.uint8, n * h * w, 2 * n * h * w).reshape(n, h, w)
                self.farm.answers.put((job, self, depth, sure))
            self.farm.give()
        if self.state != "ended":
            self.state = "gone"
            self.farm.note(f"{self.name} is gone, its jobs go to the others")
            for i in list(self.has):
                self.farm.back(self, i)
            self.farm.give()

    def again(self):
        if self.state == "no room on the card":
            self.state = "ready"
            self.farm.give()

    def take(self, job):
        try:
            with self.out:
                send(self.p.stdin, job.head, job.body)
        except OSError:
            pass  # `listen` sees that it is gone

    def told(self):
        now = time.monotonic()
        n = sum(k for t, k in list(self.recent) if now - t < 5)
        return {"name": self.name, "card": self.card, "state": self.state, "pictures": self.pictures, "a_second": round(n / 5, 1), "ms": round(float(np.median(self.ms))) if self.ms else None}


class Job:
    """`views`: (.jpg, K, pose) of each, the `new` last ones are asked for; `about` comes back with the answer."""

    def __init__(self, views, new, about=None):
        jpg = [x for x, _, _ in views]
        self.body, self.about, self.new, self.begun = b"".join(jpg), about, new, time.monotonic()
        self.head = {"new": new, "bytes": [len(j) for j in jpg], "K": [k.tolist() for _, k, _ in views], "poses": [p.tolist() for _, _, p in views]}


class Farm:
    """`workers`: [(name, command)]; `log`: an open file for what they say. `answers`: (job, worker, depth, sure) of each job:
    depth (new, h, w) in 1/4000 m, sure in 1/16."""

    def __init__(self, workers, log=None, most=60):
        self.waiting, self.lock, self.answers, self.notes, self.count, self.most, self.dropped = deque(), threading.Lock(), queue.Queue(), [], 0, most, 0
        self.workers = []
        for i, (name, command) in enumerate(workers):
            self.workers.append(Worker(self, i, name, command, log))

    def note(self, text):
        self.notes.append(text)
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
                # to the one that will be through with it first
                w = min(free, key=lambda w: (len(w.has) + 1) * (np.median(w.ms) if w.ms else 200))
                job = self.waiting.popleft()
                w.has[job.head["id"]] = job
            w.take(job)

    def left(self):
        with self.lock:
            return len(self.waiting) + sum(len(w.has) for w in self.workers) if any(w.state in ("ready", "starting", "no room on the card") for w in self.workers) else 0

    def end(self):
        for w in self.workers:
            w.state = "ended"
            try:
                w.p.stdin.close()
            except OSError:
                pass
        for w in self.workers:
            try:
                w.p.wait(15)
            except subprocess.TimeoutExpired:
                w.p.kill()
