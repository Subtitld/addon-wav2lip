"""Protocol smoke test — spawns the add-on and drives the JSON-line loop.

Covers the hello handshake and the parameter-validation / error paths. None of
these download a model or import onnxruntime / librosa (the request is rejected
on a missing path before any heavy import), so the test runs offline in CI and
without those packages installed. A real lip-sync run needs the ~200 MB model
download plus onnxruntime and is left to manual runs.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _spawn():
    return subprocess.Popen(
        [sys.executable, '-m', 'wav2lip_addon'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        cwd=str(ROOT),
    )


def _send(proc, frame):
    proc.stdin.write(json.dumps(frame) + '\n')
    proc.stdin.flush()


def _recv(proc):
    return json.loads(proc.stdout.readline())


def test_protocol_loop():
    proc = _spawn()
    try:
        hello = _recv(proc)
        assert hello['type'] == 'hello'
        assert hello['protocol'] == 1
        assert hello['addon'] == 'wav2lip'
        assert any(c.get('task') == 'video.lipsync' for c in hello['capabilities'])

        _send(proc, {'type': 'ready', 'protocol': 1})

        # Missing required params -> clean bad_params error (no model download).
        _send(proc, {'id': 'a', 'type': 'video.lipsync', 'params': {}})
        r = _recv(proc)
        assert r['id'] == 'a'
        assert r['type'] == 'error'
        assert r['code'] == 'bad_params'

        # Non-existent video_path -> clean bad_params error (short-circuits
        # before importing onnxruntime / librosa or downloading anything).
        _send(proc, {'id': 'b', 'type': 'video.lipsync', 'params': {
            'video_path': '/no/such/video.mp4',
            'audio_path': '/no/such/audio.wav',
            'output_path': '/tmp/out.mp4',
        }})
        r = _recv(proc)
        assert r['id'] == 'b'
        assert r['type'] == 'error'
        assert r['code'] == 'bad_params'
        assert 'video_path' in r['message']

        _send(proc, {'type': 'shutdown'})
        proc.stdin.close()
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
