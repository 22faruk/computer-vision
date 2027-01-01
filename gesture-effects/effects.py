"""Glowing effects drawn on the camera image, triggered by hand poses."""

import math
import random
from collections import deque
from math import dist

import cv2
import numpy as np

# Times are in seconds.
CHARGE_TIME = 1.2
BURST_CHARGE = 0.4  # minimum charge for an explosion
RASENGAN_TIME = 0.8
RASENGAN_OFFSET = (-0.5, -0.5)  # right and down from the middle knuckle, in hand sizes
LOOK_AFTER = 0.6
PORTAL_TIME = 8.0
CIRCLE_TIME = 2.0
MAX_PARTICLES = 1200

LOOKS = ("normal", "neon", "thermal")
FINGERTIPS = (4, 8, 12, 16, 20)
BLUE, WHITE, ORANGE = (255, 140, 40), (255, 255, 255), (30, 130, 255)  # BGR


def whole(point):
    return (int(point[0]), int(point[1]))


def find_circle(trail, min_radius):
    """Returns (center, radius) if the trail ends in a closed circle, else None."""
    points = np.array(trail, float)
    # Try several starts, the finger usually moves into position before circling.
    for start in range(0, len(points) - 11, 3):
        part = points[start:]
        center = (part.min(0) + part.max(0)) / 2
        offset = part - center
        radii = np.hypot(offset[:, 0], offset[:, 1])
        if radii.mean() < min_radius or radii.std() > 0.25 * radii.mean():
            continue
        angles = np.unwrap(np.arctan2(offset[:, 1], offset[:, 0]))
        if abs(angles[-1] - angles[0]) > 5.6:  # almost a full turn in radians
            return tuple(center), radii.mean()
    return None


def rasengan_center(hand):
    return np.array(hand.points[9]) + np.array(RASENGAN_OFFSET) * hand.size


class Particles:
    """Columns: x, y, vx, vy, gravity, time left, lifetime, size, b, g, r."""

    def __init__(self):
        self.data = np.empty((0, 11))

    def emit(self, points, velocities, color, life, size, gravity=0):
        n = len(points)
        lives = life * np.random.uniform(0.5, 1, (n, 1))
        rest = np.tile([size, *color], (n, 1))
        new = np.hstack([points, velocities, np.full((n, 1), gravity), lives, lives, rest])
        self.data = np.vstack([self.data, new])[-MAX_PARTICLES:]

    def step(self, dt):
        d = self.data
        d[:, 3] += d[:, 4] * dt
        d[:, :2] += d[:, 2:4] * dt
        d[:, 5] -= dt
        self.data = d[d[:, 5] > 0]

    def draw(self, layer):
        for x, y, _, _, _, left, life, size, *color in self.data.tolist():
            fade = left / life
            color = [c * fade for c in color]
            cv2.circle(layer, (int(x), int(y)), max(1, int(size * fade)), color, -1)


class Effects:
    def __init__(self):
        self.look = 0
        self.charge = 0.0
        self.portal = None  # (center, radius, start time)
        self.canvas = None
        self.particles = Particles()
        self._waves = []  # (center, start time)
        self._ball = (0, 0)
        self._trail = deque()  # (time, fingertip)
        self.rasengan = 0.0  # size, 0 to 1
        self._rasengan_hand = None
        self._peace_since = None
        self._last = None

    def clear(self):
        self.canvas = self.portal = None

    def add_line(self, line, width=6):
        cv2.line(self.canvas, whole(line[0]), whole(line[1]), BLUE, width, cv2.LINE_AA)

    def render(self, frame, right, left, gestures, now, bones=()):
        dt = min(now - self._last, 0.1) if self._last is not None else 0.0
        self._last = now
        if self.canvas is None or self.canvas.shape != frame.shape:
            self.canvas = np.zeros_like(frame)
        hands = [hand for hand in (right, left) if hand]
        poses = [hand.pose for hand in hands]

        self._switch_look(poses, now)
        layer = self.canvas.copy()
        self._draw_bones(layer, hands, bones)
        if gestures.line:
            cv2.line(layer, *map(whole, gestures.line), BLUE, 6, cv2.LINE_AA)
        if gestures.state != "idle":
            hands, poses, right, left = [], [], None, None
        self._energy(layer, hands, poses, now, dt)
        right_open, left_open = (bool(h) and h.pose == "open" for h in (right, left))
        self._rasengan(layer, right if right_open and not left_open else None, now, dt)
        if left_open and not right_open:
            self._flame(left, dt)
        self._point(hands, poses, now)

        base = self._apply_look(frame)
        base = self._draw_portal(base, frame, now, dt)
        if self.rasengan:
            base = self._darken_behind_rasengan(base)
        self._draw_waves(layer, now)
        self.particles.step(dt)
        self.particles.draw(layer)

        return self._add_glow(base, layer)

    def _draw_bones(self, layer, hands, bones):
        for hand in hands:
            for bone in bones:
                a, b = hand.points[bone.start], hand.points[bone.end]
                cv2.line(layer, whole(a), whole(b), (110, 80, 20), 2, cv2.LINE_AA)

    def _add_glow(self, base, layer):
        # Blurring a quarter-size copy is much faster than blurring the full image.
        height, width = layer.shape[:2]
        glow = cv2.GaussianBlur(cv2.resize(layer, (width // 4, height // 4)), (0, 0), 6)
        glow = cv2.convertScaleAbs(cv2.resize(glow, (width, height)), alpha=1.6)
        return cv2.add(cv2.add(cv2.convertScaleAbs(base, alpha=0.8), layer), glow)

    def _switch_look(self, poses, now):
        if "peace" not in poses:
            self._peace_since = None
        elif self._peace_since is None:
            self._peace_since = now
        elif now - self._peace_since >= LOOK_AFTER:
            self.look = (self.look + 1) % len(LOOKS)
            self._peace_since = math.inf  # switch only once per peace sign

    def _apply_look(self, frame):
        if LOOKS[self.look] == "neon":
            edges = cv2.Canny(cv2.GaussianBlur(frame, (5, 5), 0), 40, 110)
            colors = cv2.applyColorMap(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_COOL)
            return cv2.bitwise_and(colors, colors, mask=cv2.dilate(edges, None))
        if LOOKS[self.look] == "thermal":
            return cv2.applyColorMap(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_INFERNO)
        return frame

    def _rasengan(self, layer, hand, now, dt):
        if hand:
            self._rasengan_hand = hand
            self.rasengan = min(self.rasengan + dt / RASENGAN_TIME, 1)
        else:
            self.rasengan = max(self.rasengan - dt / 0.3, 0)  # fades out to hide short tracking gaps
        if not self.rasengan:
            return
        hand = self._rasengan_hand
        center = rasengan_center(hand)
        radius = hand.size * 0.95 * self.rasengan * random.uniform(0.97, 1.03)
        for scale, color in ((1, (60, 20, 0)), (0.8, (75, 28, 4)), (0.5, (95, 45, 10))):
            cv2.circle(layer, whole(center), int(radius * scale), color, -1, cv2.LINE_AA)
        reach = np.linspace(0.12, 0.97, 24)
        for direction, arms, color in ((1, 7, (200, 110, 30)), (-1, 5, (230, 190, 130))):
            for arm in range(arms):
                angle = direction * (2 * math.pi * arm / arms + 3.2 * reach + 11 * now)
                path = np.column_stack([np.cos(angle), np.sin(angle)]) * (reach * radius)[:, None]
                cv2.polylines(layer, [(center + path).astype(np.int32)], False, color, 2, cv2.LINE_AA)
        # Tilted orbits make the flat disc look like a sphere.
        for i in range(4):
            tilt = 45 * i + now * 200
            axes = (int(radius), int(radius * abs(math.sin(now * 5 + i))))
            cv2.ellipse(layer, whole(center), axes, tilt, 0, 360, (150, 80, 20), 1, cv2.LINE_AA)
        cv2.circle(layer, whole(center), int(radius), (255, 170, 70), 2, cv2.LINE_AA)
        cv2.circle(layer, whole(center), int(radius * 0.22), WHITE, -1, cv2.LINE_AA)
        n = np.random.poisson(120 * dt * self.rasengan)
        angle = np.random.uniform(0, 2 * math.pi, n)
        out = np.column_stack([np.cos(angle), np.sin(angle)])
        spin = np.column_stack([-out[:, 1], out[:, 0]])
        self.particles.emit(center + out * radius, (spin * 3 + out) * hand.size, BLUE, 0.4, 4)

    def _darken_behind_rasengan(self, base):
        # Bright skin would otherwise wash out the spirals.
        hand = self._rasengan_hand
        shade = np.full(base.shape[:2], 255, np.uint8)
        radius = int(hand.size * 0.9 * self.rasengan)
        cv2.circle(shade, whole(rasengan_center(hand)), radius, 75, -1)
        shade = cv2.cvtColor(cv2.blur(shade, (15, 15)), cv2.COLOR_GRAY2BGR)
        return cv2.multiply(base, shade, scale=1 / 255)

    def _flame(self, hand, dt):
        n = np.random.poisson(220 * dt)
        points = np.array([hand.palm] + [hand.points[i] for i in FINGERTIPS])
        points = points[np.random.randint(0, len(points), n)] + np.random.normal(0, hand.size * 0.1, (n, 2))
        speed = np.random.normal((0, -hand.size * 1.2), hand.size * 0.3, (n, 2))
        for part, color in ((slice(0, n // 3), (60, 200, 255)), (slice(n // 3, n), (10, 80, 255))):
            self.particles.emit(points[part], speed[part], color, 0.8, hand.size * 0.09, -hand.size)

    def _energy(self, layer, hands, poses, now, dt):
        if poses == ["open", "open"]:
            a, b = hands[0].palm, hands[1].palm
            self.charge = min(self.charge + dt / CHARGE_TIME, 1)
            self._ball = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            radius = self.charge * min(0.28 * dist(a, b), layer.shape[0] * 0.3) * random.uniform(0.94, 1.06)
            for hand in hands:
                for i in FINGERTIPS:
                    if random.random() < 0.3 + 0.5 * self.charge:
                        self._bolt(layer, hand.points[i], self._ball)
            for scale, color in ((1, (120, 40, 10)), (0.75, (230, 110, 30)), (0.45, WHITE)):
                cv2.circle(layer, whole(self._ball), int(radius * scale), color, -1, cv2.LINE_AA)
        elif poses == ["fist", "fist"] and self.charge >= BURST_CHARGE:
            n = int(500 * self.charge)
            angle = np.random.uniform(0, 2 * math.pi, n)
            speed = np.random.uniform(100, 900, n) * self.charge
            velocities = np.column_stack([np.cos(angle) * speed, np.sin(angle) * speed])
            self.particles.emit(np.tile(self._ball, (n, 1)), velocities, BLUE, 1.4, 7, 250)
            self._waves.append((self._ball, now))
            self.charge = 0.0
        else:
            self.charge = max(self.charge - dt, 0)

    def _bolt(self, layer, a, b):
        steps = np.linspace(0, 1, 9)[:, None]
        path = np.array(a) * (1 - steps) + np.array(b) * steps
        path[1:-1] += np.random.normal(0, dist(a, b) * 0.05, (7, 2))
        path = [path.astype(np.int32)]
        cv2.polylines(layer, path, False, BLUE, 4, cv2.LINE_AA)
        cv2.polylines(layer, path, False, WHITE, 1, cv2.LINE_AA)

    def _draw_waves(self, layer, now):
        self._waves = [wave for wave in self._waves if now - wave[1] < 0.7]
        for center, start in self._waves:
            age = (now - start) / 0.7
            color = [c * (1 - age) for c in WHITE]
            cv2.circle(layer, whole(center), int(age * layer.shape[1] * 0.6), color, 8, cv2.LINE_AA)

    def _point(self, hands, poses, now):
        while self._trail and now - self._trail[0][0] > CIRCLE_TIME:
            self._trail.popleft()
        if "point" not in poses:
            return  # keep the trail, the pose flickers during fast movement
        hand = hands[poses.index("point")]
        tip = hand.points[8]
        self._trail.append((now, tip))
        self.particles.emit(np.tile(tip, (4, 1)), np.random.normal(0, 70, (4, 2)), ORANGE, 0.7, 4, 300)
        circle = find_circle([point for _, point in self._trail], hand.size * 0.5)
        if circle:
            self.portal = (*circle, now)
            self._trail.clear()

    def _draw_portal(self, base, frame, now, dt):
        if not self.portal:
            return base
        center, radius, start = self.portal
        age = now - start
        if age > PORTAL_TIME:
            self.portal = None
            return base
        radius *= min(age / 0.5, 1, (PORTAL_TIME - age) / 0.5)
        gray = cv2.cvtColor(cv2.flip(frame, 0), cv2.COLOR_BGR2GRAY)
        world = cv2.applyColorMap(gray, cv2.COLORMAP_TWILIGHT_SHIFTED)
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv2.circle(mask, whole(center), int(radius), 255, -1)
        base = base.copy()
        cv2.copyTo(world, mask, base)
        n = np.random.poisson(500 * dt)
        angle = np.random.uniform(0, 2 * math.pi, n)
        direction = np.column_stack([np.cos(angle), np.sin(angle)])
        spin = np.column_stack([-direction[:, 1], direction[:, 0]])
        velocities = spin * 260 + direction * np.random.uniform(0, 120, (n, 1))
        self.particles.emit(np.array(center) + direction * radius, velocities, ORANGE, 0.5, 5)
        return base
