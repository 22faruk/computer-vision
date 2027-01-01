"""Runs the real program and hand model with a fake camera, window and speaker."""

from types import SimpleNamespace

import numpy as np
import pytest

import hands


class FakeCamera:
    def __init__(self, index):
        self.available = index == 0

    def isOpened(self):
        return self.available

    def read(self):
        return True, np.zeros((1080, 1920, 3), np.uint8)

    def release(self):
        pass


@pytest.fixture
def shown(monkeypatch):
    frames = []
    monkeypatch.setattr(hands.cv2, "VideoCapture", FakeCamera)
    monkeypatch.setattr(hands.cv2, "imshow", lambda _, frame: frames.append(frame))
    monkeypatch.setattr(hands.cv2, "waitKey", lambda _: ord("q") if len(frames) == 3 else -1)
    monkeypatch.setattr(hands.cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(hands.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(hands, "RasenganSound", lambda: SimpleNamespace(level=0, close=lambda: None))
    return frames


def test_runs_until_q_is_pressed(shown, monkeypatch):
    monkeypatch.setattr("sys.argv", ["hands.py"])
    hands.main()
    assert [frame.shape for frame in shown] == [(720, 1280, 3)] * 3


def test_missing_camera_gives_clear_error(shown, monkeypatch):
    monkeypatch.setattr("sys.argv", ["hands.py", "--camera", "9"])
    with pytest.raises(SystemExit, match="Camera 9 returns no image"):
        hands.main()


def test_sides_are_swapped_back_from_mirrored_image():
    def result(*labels):
        return SimpleNamespace(
            hand_landmarks=[[SimpleNamespace(x=x, y=0.5)] for x in (0.8, 0.2)],
            handedness=[[SimpleNamespace(category_name=label)] for label in labels],
        )

    frame = np.zeros((100, 100, 3), np.uint8)
    expected = {"right": [(80, 50)], "left": [(20, 50)]}
    assert hands.find_hands(frame, result("Left", "Right")) == expected
    assert hands.find_hands(frame, result("Left", "Left")) == expected
