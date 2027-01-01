from math import cos, pi, sin

import numpy as np
import pytest

from effects import Effects, find_circle
from gestures import Gestures
from helpers import pose


def test_circle():
    circle = [(200 + 80 * cos(a), 200 + 80 * sin(a)) for a in np.linspace(0, 2 * pi, 30)]
    center, radius = find_circle(circle, 40)
    assert center == pytest.approx((200, 200), abs=5) and radius == pytest.approx(80, abs=5)
    assert find_circle([(x, 200) for x in range(100, 280, 10)] + circle, 40)  # with run-up
    assert not find_circle(circle[:15], 40)
    assert not find_circle([(x, 200) for x in range(0, 300, 10)], 40)
    assert not find_circle(circle, 120)


def run_effects(*frames, step=0.03):
    gestures, effects, now = Gestures(), Effects(), 0.0
    blank = np.zeros((480, 640, 3), np.uint8)
    for seconds, right, left in frames:
        for _ in range(round(seconds / step)):
            gestures.update(right, left, now)
            effects.render(blank, right, left, gestures, now)
            now += step
    return effects


def test_ball_charges_and_bursts():
    opened = pose(1, 1, 1, 1, x=450), pose(1, 1, 1, 1, x=50)
    fists = pose(0, 0, 0, 0, x=450), pose(0, 0, 0, 0, x=50)
    assert run_effects((1.5, *opened)).charge == 1
    burst = run_effects((1.5, *opened), (0.06, *fists))
    assert burst.charge == 0 and len(burst.particles.data) > 300
    assert len(run_effects((0.5, *fists)).particles.data) == 0


def test_peace_switches_look_once():
    peace = pose(1, 1, 0, 0)
    assert run_effects((0.3, peace, None)).look == 0
    assert run_effects((2, peace, None)).look == 1
    assert run_effects((1, peace, None), (0.1, None, None), (1, peace, None)).look == 2


def test_rasengan_only_for_right_hand_alone():
    right, left = pose(1, 1, 1, 1, x=450), pose(1, 1, 1, 1, x=50)
    assert run_effects((1, right, None)).rasengan == 1
    assert run_effects((1, right, pose(0, 0, 0, 0, x=50))).rasengan == 1
    assert run_effects((1, None, left)).rasengan == 0
    assert run_effects((1, right, left)).rasengan == 0
    assert run_effects((1, right, None), (0.5, None, None)).rasengan == 0


def test_circling_finger_opens_portal():
    angles = np.linspace(0, 2 * pi, 40)
    fingers = [pose(1, 0, 0, 0, x=300 + 150 * cos(a), y=200 + 150 * sin(a)) for a in angles]
    assert run_effects(*[(0.03, finger, None) for finger in fingers]).portal
    assert not run_effects(*[(0.03, finger, None) for finger in fingers[:20]]).portal


def test_flame_only_for_left_hand_alone():
    assert len(run_effects((0.5, None, pose(1, 1, 1, 1))).particles.data) > 0
    assert len(run_effects((0.5, None, pose(0, 0, 0, 0))).particles.data) == 0
