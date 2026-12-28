"""The base tracker with relocate.py's way back: `judge.py ... --tracker with_relocator`. tracker.py is as it was.

The turn is carried by the gyroscope from the board's last pose on, and the tracker's poses only nudge it: over
seconds the gyroscope is the better of the two when few points are seen. A pose turned otherwise is wrong and
counts as lost. When lost, the picture is looked up among those kept while the pose was good, and the tracker
starts again from there: by its own map if that is known from this side, or else by the pose found when many
pieces of the kept pictures fit it, and new points are mapped from it.
"""

from dataclasses import dataclass

import numpy as np

import tracker
from geom import STILL, centre, exp, log, ortho
from relocate import Relocator


@dataclass
class Options(tracker.Options):
    # every so many lost frames the kept pictures are asked
    ask_every: int = 1
    # how far from the gyroscope's turn a pose may be turned, deg; and how much of the difference corrects it, a frame:
    # the gyroscope is 0.06 deg off after 1 s and 0.24 after 8, a pose of few points more than that at once
    agree: float = 0.6
    nudge: float = 0.01
    # a pose of fewer points neither corrects the turn nor is its picture kept
    enough: int = 40
    # a pose found among the kept pictures counts by itself when it is expected so near, mm: of 173 tries (test_relocate.py)
    # those had 94 % within 1.2 mm and none beyond 2.1; at 0.5 one was 13 mm off
    known: float = 0.35
    learned: bool = False


class Tracker(tracker.Tracker):
    def __init__(self, cam, gyro, opt=None):
        super().__init__(cam, gyro, opt or Options())
        if self.opt.learned:
            import learned

            self.back = learned.relocator(cam)
        else:
            self.back = Relocator(cam)
        self.turn, self.lost = None, 0

    def step(self, frame, board=None, blocked=None):
        if self.turn is not None:
            self.turn = frame.t, ortho(self.gyro.turn(self.turn[0], frame.t) @ self.turn[1])
        out = self.honest(super().step(frame, board, blocked))
        if board is not None:
            self.turn = frame.t, board[0][0]
        elif out.pose is None and self.turn is not None:
            self.lost += 1
            if self.lost % self.opt.ask_every == 1 or self.opt.ask_every == 1:
                out = self.ask(frame, blocked, out)
        if out.pose is not None:
            self.lost = 0
            if board is not None or out.points >= self.opt.enough:
                self.turn = frame.t, exp(self.opt.nudge * log(out.pose[0] @ self.turn[1].T)) @ self.turn[1]
                self.keep(frame, out.pose)
        return out

    def honest(self, out):
        """A pose turned otherwise than the gyroscope says is none."""
        if out.pose is not None and out.how == tracker.MAP and np.degrees(np.linalg.norm(log(out.pose[0] @ self.turn[1].T))) > self.opt.agree:
            out.pose, out.how = None, tracker.LOST
        return out

    def keep(self, frame, pose):
        if self.back.kept:
            last = self.back.kept[-1]["pose"]
            if np.degrees(np.linalg.norm(log(pose[0] @ last[0].T))) < 7 and np.linalg.norm(centre(pose) - centre(last)) < 35:
                return
        self.back.add(frame.grey, self.clear, pose)

    def ask(self, frame, blocked, out):
        pose = self.back.find(frame.grey, self.clear, self.turn[1], 0.3)
        if pose is None:
            return out
        # the tracker's own fit, from this place on and at this moment
        before = self.pose, self.t, self.speed
        self.pose, self.t, self.speed = pose, frame.t, np.zeros(3)
        again = self.honest(super().step(frame, None, blocked))
        if again.pose is None and self.back.said["fit"] >= self.opt.enough and self.back.said["mm"] < self.opt.known:
            self.pose, self.t, self.speed = pose, frame.t, np.zeros(3)
            again = super().step(frame, (pose, STILL), blocked)
            again.how, again.points, again.rms = tracker.MAP, self.back.said["fit"], self.back.said["rms"]
        if again.pose is None:
            self.pose, self.t, self.speed = before
            return out
        return again
