# Gesture effects

Draws effects on the live camera image, controlled by hand gestures.
Everything runs locally, no images are stored or uploaded.

## Setup

Requires a camera and [uv](https://docs.astral.sh/uv/). Developed on macOS with Apple silicon.

```bash
cd gesture-effects
uv run hands.py
```

macOS asks for camera access on the first start. Allow it, then run the command again.
If the wrong camera is used, for example an iPhone, try `uv run hands.py --camera 1`.

## Gestures

| Gesture | Effect |
|---|---|
| Only right hand open | Rasengan with sound |
| Only left hand open | Flame |
| Both hands open, then two fists | Charge an energy ball, then explode it |
| Draw a circle with the index finger | Open a portal for 8 seconds |
| Hold a peace sign | Switch between normal, neon and thermal look |
| Pinch with both hands, pull apart or together | Zoom in or out |
| Pinch while both hands touch, then pull apart | Draw a line |

Keys in the window: `q` quits, `c` clears lines, portal and zoom, `s` toggles the skeleton.

## Structure

| File | Purpose |
|---|---|
| `hands.py` | Camera, hand detection and window |
| `gestures.py` | Recognizes poses and two-handed gestures |
| `effects.py` | Draws the effects |
| `sound.py` | Synthesizes the Rasengan sound |
| `hand_landmarker.task` | [MediaPipe hand model](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) by Google |

Thresholds and timings are constants at the top of each file.

## Tests

```bash
uv run pytest
```
