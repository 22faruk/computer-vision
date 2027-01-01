"""Gesture effects on the live camera image.

  Only right hand open        Rasengan (with sound)
  Only left hand open         flame
  Both hands open             charge an energy ball, then two fists: explosion
  Circle with index finger    open a portal
  Hold a peace sign           switch look (normal, neon, thermal)
  Pinch with both hands       pull apart or together: zoom
  Same, hands touching        pull apart: draw a line

Keys in the window: q quit, c clear everything, s toggle skeleton
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp

from effects import Effects
from gestures import Gestures, Hand
from sound import RasenganSound

vision = mp.tasks.vision
MODEL = Path(__file__).with_name("hand_landmarker.task")
BONES = vision.HandLandmarksConnections.HAND_CONNECTIONS
WINDOW = "Gesture effects"
MAX_ZOOM = 5
MAX_WIDTH = 1280  # larger camera images are scaled down to stay fluent


def create_landmarker():
    return vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
    )


def detect(landmarker, frame, timestamp_ms):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return landmarker.detect_for_video(image, timestamp_ms)


def find_hands(frame, result):
    """Returns {"right": points, "left": points} in pixels, from the person's view."""
    height, width = frame.shape[:2]
    hands = [[(p.x * width, p.y * height) for p in hand] for hand in result.hand_landmarks]
    # The image is mirrored, so MediaPipe reports the sides swapped.
    sides = ["right" if h[0].category_name == "Left" else "left" for h in result.handedness]
    if len(hands) == 2 and sides[0] == sides[1]:
        # Same side twice: in a mirrored image the right hand is usually on the right.
        sides = ["right", "left"] if hands[0][0][0] > hands[1][0][0] else ["left", "right"]
    return dict(zip(sides, hands))


def magnify(frame, zoom):
    height, width = frame.shape[:2]
    h, w = int(height / zoom), int(width / zoom)
    y, x = (height - h) // 2, (width - w) // 2
    return cv2.resize(frame[y : y + h, x : x + w], (width, height))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="camera index, in case e.g. an iPhone is 0"
    )
    args = parser.parse_args()

    camera_error = (
        f"Camera {args.camera} returns no image. Allow access in System Settings > "
        "Privacy & Security > Camera (then restart the terminal) "
        "or try another camera with --camera 1."
    )
    gestures, effects, zoom, bones = Gestures(), Effects(), 1.0, BONES
    print(__doc__)
    sound = RasenganSound()
    capture = cv2.VideoCapture(args.camera)
    try:
        if not capture.isOpened():
            sys.exit(camera_error)
        with create_landmarker() as landmarker:
            timestamp = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    sys.exit(camera_error)
                frame = cv2.flip(frame, 1)
                if frame.shape[1] > MAX_WIDTH:
                    scale = MAX_WIDTH / frame.shape[1]
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                # MediaPipe requires strictly increasing timestamps.
                timestamp = max(timestamp + 1, time.monotonic_ns() // 1_000_000)
                hands = find_hands(frame, detect(landmarker, frame, timestamp))
                right, left = (
                    Hand.from_points(hands[side]) if side in hands else None
                    for side in ("right", "left")
                )
                now = timestamp / 1000
                events = gestures.update(right, left, now)
                frame = effects.render(frame, right, left, gestures, now, bones)
                sound.level = effects.rasengan
                for name, value in events:
                    if name == "line":
                        effects.add_line(value)
                    elif name == "zoom":
                        zoom = min(max(zoom * value, 1), MAX_ZOOM)

                frame = magnify(frame, zoom)
                cv2.imshow(WINDOW, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("c"):
                    effects.clear()
                    zoom = 1.0
                if key == ord("s"):
                    bones = () if bones else BONES
    finally:
        sound.close()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
