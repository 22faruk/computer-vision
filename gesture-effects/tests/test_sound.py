import numpy as np

from sound import RasenganSound, make_loop


def test_sound_follows_level_without_clicks():
    sound = RasenganSound.__new__(RasenganSound)  # skip opening the speaker
    sound.level, sound._gain, sound._position, sound._loop = 0.0, 0.0, 0, make_loop()
    blocks = []
    for sound.level in [0.0, 0.5] + [1.0] * 200 + [0.0, 0.0]:
        out = np.zeros((512, 1), np.float32)
        sound._fill(out, 512)
        blocks.append(out[:, 0])
    audio = np.concatenate(blocks)  # longer than the loop, so it contains the seam
    assert len(audio) > len(sound._loop)
    assert not blocks[0].any() and not blocks[-1].any()
    assert 0.3 < np.abs(audio).max() <= 1
    inside = np.abs(np.diff(sound._loop)).max()
    assert np.abs(np.diff(audio)).max() < inside * 1.1
