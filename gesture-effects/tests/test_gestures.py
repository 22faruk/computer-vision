from math import isclose, prod

from gestures import Gestures, Hand, find_pose
from helpers import hand, skeleton


def play(*frames, step=0.03):
    """Plays (seconds, right hand, left hand) frames and collects the events."""
    gestures, now, events = Gestures(), 0.0, []
    for seconds, right, left in frames:
        for _ in range(round(seconds / step)):
            events += gestures.update(right, left, now)
            now += step
    return events, gestures


def test_one_hand_does_nothing():
    assert play((0.5, hand(0, True), None), (0.5, hand(90, True), hand(0, False)))[0] == []


def test_zoom():
    frames = [(0.1, hand(x, True), hand(0, True)) for x in (300, 400, 500, 600)]
    for order, expected in ((frames, 2), (frames[::-1], 0.5)):
        events = play(*order)[0]
        assert {name for name, _ in events} == {"zoom"}
        assert isclose(prod(factor for _, factor in events), expected)


LINE = [
    (0.1, hand(30, True), hand(0, True)),
    (0.1, hand(400, True), hand(-200, True)),
]


def test_line():
    events, g = play(*LINE, (0.5, hand(400, True), hand(-200, False)))
    assert events == [("line", ((400, 0), (-200, 0)))]
    assert g.state == "wait"


def test_line_survives_short_dropout():
    events, g = play(*LINE, (0.15, None, None), (0.1, hand(500, True), hand(-200, True)))
    assert events == [] and g.line == ((500, 0), (-200, 0))


def test_reopening_only_one_hand_starts_nothing():
    both, one = (hand(400, True), hand(0, True)), (hand(400, True), hand(0, False))
    events, g = play((0.1, *both), (0.1, *one), (0.1, *both), (0.1, hand(600, True), hand(0, True)))
    assert events == [] and g.state == "wait"


def test_touching_without_pulling_draws_nothing():
    assert play(LINE[0], (0.2, hand(30, False), hand(0, False)))[0] == []


def test_poses():
    assert find_pose(skeleton(1, 1, 1, 1)) == "open"
    assert find_pose(skeleton(0, 0, 0, 0)) == "fist"
    assert find_pose(skeleton(1, 0, 0, 0)) == "point"
    assert find_pose(skeleton(1, 1, 0, 0)) == "peace"


def test_fist_is_no_pinch():
    fist = Hand(0.1, 100, (0, 0), "fist")
    gestures = Gestures()
    gestures.update(fist, fist, 0)
    assert gestures.pinched == [False, False] and gestures.state == "idle"
