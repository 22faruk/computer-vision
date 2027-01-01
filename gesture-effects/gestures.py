"""Turns hand positions into gestures, independent of camera and window."""

from dataclasses import dataclass
from math import dist

# Lengths are in hand sizes, so the distance to the camera does not matter.
PINCH_ON = 0.20
PINCH_OFF = 0.32  # larger than PINCH_ON to prevent flickering
TOUCHING = 0.6  # hands closer than this when pinching start a line, not a zoom
LOST_AFTER = 0.3  # seconds a hand may vanish before its gesture ends


def find_pose(p):
    # A finger is straight if its tip is farther from the wrist than its middle joint.
    reach = [dist(p[0], p[tip]) / max(dist(p[0], p[tip - 2]), 1) for tip in (8, 12, 16, 20)]
    if max(reach) < 1:
        return "fist"
    straight = tuple(r > 1.12 for r in reach)
    return {
        (True, True, True, True): "open",
        (True, False, False, False): "point",
        (True, True, False, False): "peace",
    }.get(straight, "")


@dataclass
class Hand:
    gap: float  # thumb tip to index tip, in hand sizes
    size: float  # pixels
    tip: tuple  # midpoint between thumb tip and index tip
    pose: str = ""  # open, fist, point, peace or empty
    palm: tuple = (0, 0)
    points: tuple = ()

    @classmethod
    def from_points(cls, p):
        size = max(dist(p[0], p[9]), dist(p[5], p[17]), 1)
        tip = ((p[4][0] + p[8][0]) / 2, (p[4][1] + p[8][1]) / 2)
        palm = ((p[0][0] + p[9][0]) / 2, (p[0][1] + p[9][1]) / 2)
        return cls(dist(p[4], p[8]) / size, size, tip, find_pose(p), palm, p)


class Gestures:
    def __init__(self):
        self.state = "idle"  # idle, zoom, line, wait
        self.line = None
        self._seen = [None, None]
        self.pinched = [False, False]  # right, left

    def _track(self, i, hand, now):
        if hand:
            self._seen[i] = (hand, now)
            # A fist also brings thumb and index tip together.
            limit = PINCH_OFF if self.pinched[i] else PINCH_ON
            self.pinched[i] = hand.gap < limit and hand.pose != "fist"
            if self.pinched[i]:
                hand.pose = ""
        elif self._seen[i] and now - self._seen[i][1] > LOST_AFTER:
            self._seen[i], self.pinched[i] = None, False
        return self._seen[i] and self._seen[i][0]

    def update(self, right, left, now):
        """Returns events: ("zoom", factor) or ("line", (start, end))."""
        right, left = self._track(0, right, now), self._track(1, left, now)

        if not all(self.pinched):
            events = [("line", self.line)] if self.line else []
            self.line = None
            # Both hands must open first, otherwise the next gesture starts immediately.
            self.state = "wait" if self.state != "idle" and any(self.pinched) else "idle"
            return events

        gap = max(dist(right.tip, left.tip), 1)
        touching = gap < TOUCHING * (right.size + left.size) / 2
        if self.state == "idle":
            self.state = "line" if touching else "zoom"
        elif self.state == "zoom" and gap != self._gap:
            factor, self._gap = gap / self._gap, gap
            return [("zoom", factor)]
        elif self.state == "line" and (self.line or not touching):
            self.line = (right.tip, left.tip)
        self._gap = gap
        return []
