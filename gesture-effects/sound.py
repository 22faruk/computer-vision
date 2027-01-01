"""Synthesized Rasengan sound."""

import numpy as np
import sounddevice

RATE = 44100
SECONDS = 2  # every oscillation fits a whole number of times, so the loop has no click
VOLUME = 0.5


def make_loop():
    t = np.arange(RATE * SECONDS) / RATE
    # Noise shaped in the frequency domain is periodic, so it loops seamlessly.
    freqs = np.fft.rfftfreq(len(t), 1 / RATE)
    shape = np.exp(-((np.log(np.maximum(freqs, 1) / 900) / 0.7) ** 2))
    phases = np.random.default_rng(1).uniform(0, 2 * np.pi, len(freqs))
    wind = np.fft.irfft(shape * np.exp(1j * phases), len(t))
    wind *= (0.65 + 0.35 * np.sin(2 * np.pi * 11 * t)) / np.abs(wind).max()
    hum = np.sin(2 * np.pi * 110 * t) + 0.5 * np.sin(2 * np.pi * 221 * t)
    whine = np.sin(2 * np.pi * 1400 * t + 6 * np.sin(2 * np.pi * 5 * t))
    loop = wind + 0.18 * hum + 0.05 * whine
    return (loop / np.abs(loop).max() * VOLUME).astype(np.float32)


class RasenganSound:
    def __init__(self):
        self.level = 0.0  # target volume, 0 to 1
        self._gain = 0.0
        self._position = 0
        self._loop = make_loop()
        try:
            self._stream = sounddevice.OutputStream(RATE, channels=1, callback=self._fill)
            self._stream.start()
        except sounddevice.PortAudioError as error:
            self._stream = None
            print(f"No audio available: {error}")

    def _fill(self, out, frames, *_):
        # Ramp the volume, sudden jumps would click.
        gain = np.linspace(self._gain, self.level, frames)
        index = np.arange(self._position, self._position + frames) % len(self._loop)
        out[:, 0] = self._loop[index] * gain
        self._gain, self._position = self.level, int(index[-1]) + 1

    def close(self):
        if self._stream:
            self._stream.close()
