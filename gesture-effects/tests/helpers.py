"""Synthetic hands shared by the tests."""

from gestures import Hand


def hand(x, pinched):
    return Hand(0.1 if pinched else 0.8, 100, (x, 0))


def skeleton(*straight, x=0, y=0):
    """21 landmarks; straight holds one flag per finger, index to little finger."""
    points = [(x, 300)] * 21
    for finger, is_straight in enumerate(straight):
        base, column = 5 + 4 * finger, x + 25 * finger
        heights = (200, 150, 120, 100) if is_straight else (200, 160, 190, 220)
        points[base : base + 4] = [(column, height) for height in heights]
    return [(px, py + y) for px, py in points]


def pose(*straight, x=0, y=0):
    return Hand.from_points(skeleton(*straight, x=x, y=y))
