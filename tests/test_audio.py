"""The mel spectrogram, in numpy, against what the librosa/scipy version gave.

tests/fixtures/melspectrogram.json holds the output of the add-on's former
_melspectrogram (librosa.load, scipy.signal.lfilter, librosa.stft and
librosa.filters.mel) for the signal below, written as a 16-bit WAV as ffmpeg
writes it. The model was trained on those features, so the numpy version must
give the same numbers. No librosa or scipy needed to run this.
"""

import json
import wave
from pathlib import Path

import numpy as np

from wav2lip_addon import __main__ as addon

FIXTURE = json.loads((Path(__file__).parent / 'fixtures' / 'melspectrogram.json').read_text(encoding='utf-8'))


def _signal_wav(path):
    rng = np.random.RandomState(0)
    t = np.arange(int(16000 * 2.5)) / 16000
    x = (0.3 * np.sin(2 * np.pi * 220 * t) * np.sin(2 * np.pi * 1.3 * t)
         + 0.2 * np.sin(2 * np.pi * 3100 * t) * (t > 1) + 0.03 * rng.randn(len(t)))
    pcm = np.clip(x * 32767, -32768, 32767).astype('<i2')
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())
    return path


def test_the_mel_spectrogram_matches_librosa(tmp_path):
    mel = addon._melspectrogram(addon._read_wav_16k_mono(str(_signal_wav(tmp_path / 'a.wav'))))
    assert list(mel.shape) == FIXTURE['shape']
    np.testing.assert_allclose(mel.ravel()[::37], FIXTURE['every_37th'], atol=1e-5)
    assert abs(float(mel.mean()) - FIXTURE['mean']) < 1e-6
    assert abs(float(mel.std()) - FIXTURE['std']) < 1e-6


def test_the_mel_filters_cover_fmin_to_fmax():
    filters = addon._mel_filters(16000, 800, 80, 55, 7600)
    assert filters.shape == (80, 401) and filters.dtype == np.float32
    freqs = np.fft.rfftfreq(800, 1 / 16000)
    used = freqs[filters.max(axis=0) > 0]
    assert used.min() >= 55 and used.max() <= 7600


def test_ffmpeg_runs_the_haiku_way_too(tmp_path, monkeypatch):
    """The spawned-shell path Haiku takes gives the same WAV and the same errors."""
    import shutil
    import pytest
    if not shutil.which('ffmpeg'):
        pytest.skip('no ffmpeg')
    src = _signal_wav(tmp_path / 'src.wav')
    piped = addon._melspectrogram(addon._read_wav_16k_mono(addon._extract_wav_16k_mono(str(src), 'ffmpeg')))
    monkeypatch.setattr(addon, '_HAIKU', True)
    spawned = addon._melspectrogram(addon._read_wav_16k_mono(addon._extract_wav_16k_mono(str(src), 'ffmpeg')))
    np.testing.assert_array_equal(piped, spawned)
    with pytest.raises(addon.BadParams, match='could not decode'):
        addon._extract_wav_16k_mono(str(Path(__file__)), 'ffmpeg')
