#!/usr/bin/env python3
"""Generative lip-sync add-on for Subtitld (task: ``video.lipsync``).

Speaks Subtitld's JSON-line add-on protocol on stdin/stdout. Lip-sync runs
fully offline with **Wav2Lip via onnxruntime** — no torch, no tensorflow, CPU
capable. The pretrained wav2lip-256 ONNX weights and an InsightFace SCRFD face
detector are downloaded once on first use into ``~/.cache/subtitld/wav2lip/``
(override with env ``SUBTITLD_ADDON_CACHE``); after that everything is local.

The generative-inference approach mirrors github.com/instant-high/wav2lip-onnx-256
(mel parameters from the original Wav2Lip ``audio.py`` / ``hparams.py``).

IMPORTANT: the pretrained Wav2Lip weights were trained on LRS2 and are licensed
for **research / NON-COMMERCIAL** use only. This wrapper is MIT; the weights are
not. See the README.

Wire protocol (one JSON object per line, stdout only; stderr = free logging):
  add-on -> host : {"type":"hello","protocol":1,"addon":..,"version":..,"capabilities":[..]}
  host -> add-on : {"type":"ready",..}
  host -> add-on : {"id":..,"type":"video.lipsync","params":{"video_path","audio_path","output_path","options"}}
  add-on -> host : {"id":..,"type":"progress","value":0..1,"message":..}
  add-on -> host : {"id":..,"type":"result","data":{"output_path": "<path>"}}
  add-on -> host : {"id":..,"type":"error","code":..,"message":..}
  host -> add-on : {"id":..,"type":"cancel","target":"<rid>"}
  host -> add-on : {"type":"shutdown"}

Heavy dependencies (onnxruntime, cv2, numpy) are imported LAZILY inside
the inference path, so the handshake and the parameter-validation / error paths
run even when those packages are not installed.
"""

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
import urllib.error
import urllib.request

ADDON_ID = 'wav2lip'
ADDON_VERSION = '26.11.1'
PROTOCOL_VERSION = 1

# The wav2lip-256 ONNX weights ship as a GitHub release asset; the SCRFD face
# detector ships in the reference repo tree. Both are fetched once and cached.
# (fp16 model is GPU-only per the upstream release note, so we use fp32.)
MODELS = {
    'wav2lip_256.onnx': {
        'url': 'https://github.com/instant-high/wav2lip-onnx-256/releases/download/v1.0.0/wav2lip_256.onnx',
        'size': 214402122,
    },
    'scrfd_2.5g_bnkps.onnx': {
        'url': 'https://raw.githubusercontent.com/instant-high/wav2lip-onnx-256/main/insightface_func/models/antelope/scrfd_2.5g_bnkps.onnx',
        'size': 3290207,
    },
}

# Some hosts 403 the default urllib User-Agent; send a browser-like one.
_USER_AGENT = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Subtitld-Addon'

# ---- Wav2Lip audio hyperparameters (from the original hparams.py) -----------
_SR = 16000
_N_FFT = 800
_HOP = 200
_WIN = 800
_NUM_MELS = 80
_FMIN = 55
_FMAX = 7600
_MIN_LEVEL_DB = -100
_REF_LEVEL_DB = 20
_PREEMPHASIS = 0.97
_MAX_ABS_VALUE = 4.0
_MEL_STEP_SIZE = 16
_IMG_SIZE = 256  # wav2lip-256 model input


class BadParams(Exception):
    pass


class ModelMissing(Exception):
    pass


class NetworkUnavailable(Exception):
    pass


class _Cancelled(Exception):
    pass


def log(*args):
    print('[wav2lip]', *args, file=sys.stderr, flush=True)


def send(frame):
    sys.stdout.write(json.dumps(frame, ensure_ascii=False, separators=(',', ':')) + '\n')
    sys.stdout.flush()


def send_progress(req_id, value, message):
    send({'id': req_id, 'type': 'progress',
          'value': round(max(0.0, min(1.0, float(value))), 4), 'message': message})


def _cache_dir():
    root = os.environ.get('SUBTITLD_ADDON_CACHE') or os.path.join(
        os.path.expanduser('~'), '.cache', 'subtitld', 'wav2lip')
    os.makedirs(root, exist_ok=True)
    return root


def _resolve_ffmpeg():
    return os.environ.get('SUBTITLD_FFMPEG_EXECUTABLE') or shutil.which('ffmpeg')


# -----------------------------------------------------------------------------
# Model download (first use only)
# -----------------------------------------------------------------------------

def _http_open(url, timeout):
    req = urllib.request.Request(url, headers={'User-Agent': _USER_AGENT})
    return urllib.request.urlopen(req, timeout=timeout)


def _download(url, dest, progress_cb, base, span, expected_size):
    tmp = dest + '.part'
    try:
        with _http_open(url, timeout=60) as resp:
            total = int(resp.headers.get('Content-Length') or 0) or (expected_size or 0)
            got = 0
            with open(tmp, 'wb') as fh:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    fh.write(chunk)
                    got += len(chunk)
                    if progress_cb and total:
                        progress_cb(base + span * min(1.0, got / total))
    except urllib.error.HTTPError as exc:
        _safe_unlink(tmp)
        raise ModelMissing(f'HTTP {exc.code} for {url}') from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        _safe_unlink(tmp)
        # No route / DNS / connection issue -> network; otherwise a bad URL.
        raise NetworkUnavailable(f'network error fetching {url}: {exc}') from exc
    os.replace(tmp, dest)


def _safe_unlink(path):
    try:
        os.remove(path)
    except OSError:
        pass


def ensure_models(progress_cb):
    """Return (wav2lip_path, detector_path), downloading each once if absent.

    A model already present under the cache dir (e.g. placed there manually) is
    used as-is. If a missing model cannot be fetched, raises ModelMissing (with
    a manual-placement hint) or NetworkUnavailable.
    """
    cache = _cache_dir()
    items = list(MODELS.items())
    n = len(items)
    for i, (name, meta) in enumerate(items):
        dest = os.path.join(cache, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            continue
        base = 0.15 * (i / n)
        span = 0.15 / n
        log(f'downloading {name} from {meta["url"]}')
        try:
            _download(meta['url'], dest, progress_cb, base, span, meta.get('size'))
        except NetworkUnavailable:
            raise
        except ModelMissing as exc:
            raise ModelMissing(
                f'{exc}. Could not obtain "{name}". Download it manually and '
                f'place it at {dest}. Source: {meta["url"]}') from exc
    return (os.path.join(cache, 'wav2lip_256.onnx'),
            os.path.join(cache, 'scrfd_2.5g_bnkps.onnx'))


# -----------------------------------------------------------------------------
# Audio -> mel spectrogram (Wav2Lip audio.py, ported to be self-contained)
# -----------------------------------------------------------------------------

_MEL_BASIS = None


# Haiku's fork() fails with "Out of memory" once the models have run (it
# reserves room to copy what they wrote), and its posix_spawn forks too as soon
# as it has file actions to carry out; both ffmpeg runs come after the models
# load. So on Haiku a shell is spawned with none, sets up ffmpeg's files itself
# and becomes ffmpeg.
_HAIKU = sys.platform.startswith('haiku')
_HAIKU_SCRIPT = 'err=$1; shift; exec "$@" </dev/null >/dev/null 2>"$err"'


def _run_ffmpeg(cmd):
    """Run ffmpeg to the end: (exit code, what it wrote on stderr)."""
    if not _HAIKU:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return proc.returncode, proc.stderr
    with tempfile.TemporaryDirectory(prefix='wav2lip_') as folder:
        err = os.path.join(folder, 'errors.txt')
        exe = shutil.which(cmd[0]) or cmd[0]
        pid = os.posix_spawn('/bin/sh', ['sh', '-c', _HAIKU_SCRIPT, 'sh', err, exe, *cmd[1:]], os.environ)
        _, status = os.waitpid(pid, 0)
        errors = b''
        if os.path.exists(err):
            with open(err, 'rb') as f:
                errors = f.read()
        return os.waitstatus_to_exitcode(status), errors


def _extract_wav_16k_mono(audio_path, ffmpeg):
    fd, wav_path = tempfile.mkstemp(suffix='.wav', prefix='wav2lip_')
    os.close(fd)
    cmd = [ffmpeg, '-y', '-loglevel', 'error', '-i', audio_path,
           '-vn', '-ac', '1', '-ar', str(_SR), '-f', 'wav', wav_path]
    returncode, errors = _run_ffmpeg(cmd)
    if returncode != 0:
        _safe_unlink(wav_path)
        raise BadParams('ffmpeg could not decode audio_path: '
                        + errors.decode('utf-8', 'replace')[-400:])
    return wav_path


def _read_wav_16k_mono(wav_path):
    """The samples of the 16-bit mono WAV ffmpeg wrote, as float32 in [-1, 1)
    (what librosa.load gave for it)."""
    import wave

    import numpy as np

    with wave.open(wav_path, 'rb') as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise BadParams('ffmpeg wrote an unexpected WAV format')
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, '<i2').astype(np.float32) / 32768.0


def _hz_to_mel(f):
    """Slaney's mel scale (librosa's default): linear below 1 kHz, log above."""
    import numpy as np

    f = np.asanyarray(f, dtype=np.float64)
    f_sp, min_log_hz, logstep = 200.0 / 3, 1000.0, np.log(6.4) / 27.0
    return np.where(f >= min_log_hz,
                    min_log_hz / f_sp + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep,
                    f / f_sp)


def _mel_to_hz(m):
    import numpy as np

    m = np.asanyarray(m, dtype=np.float64)
    f_sp, min_log_hz, logstep = 200.0 / 3, 1000.0, np.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def _mel_filters(sr, n_fft, n_mels, fmin, fmax):
    """librosa.filters.mel(sr=..., n_fft=..., n_mels=..., fmin=..., fmax=...):
    triangular filters on Slaney's mel scale, Slaney-normalized, float32."""
    import numpy as np

    fftfreqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sr)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
    return weights.astype(np.float32)


def _stft_magnitude(y, n_fft, hop):
    """abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, win_length=n_fft)):
    frames centred on every hop, the signal zero-padded by n_fft // 2 at each
    end, a periodic Hann window."""
    import numpy as np

    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    y = np.pad(y, n_fft // 2, mode='constant')
    frames = 1 + (len(y) - n_fft) // hop
    index = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    return np.abs(np.fft.rfft(y[index] * window, n=n_fft, axis=1)).T


def _melspectrogram(wav):
    """Wav2Lip's mel spectrogram, in numpy only. It used librosa (stft, mel
    filters) and scipy (lfilter); tests/test_audio.py checks it against what
    librosa 1.0 and scipy 1.18 give."""
    import numpy as np

    global _MEL_BASIS
    # preemphasis: y[n] - 0.97*y[n-1] (scipy.signal.lfilter([1, -0.97], [1], wav))
    wav = np.asarray(wav, dtype=np.float64)
    emphasized = wav.copy()
    emphasized[1:] -= _PREEMPHASIS * wav[:-1]
    D = _stft_magnitude(emphasized, _N_FFT, _HOP)
    if _MEL_BASIS is None:
        _MEL_BASIS = _mel_filters(_SR, _N_FFT, _NUM_MELS, _FMIN, _FMAX)
    mel = np.dot(_MEL_BASIS, D)
    # amp -> dB
    min_level = np.exp(_MIN_LEVEL_DB / 20 * np.log(10))
    mel = 20 * np.log10(np.maximum(min_level, mel)) - _REF_LEVEL_DB
    # symmetric normalization into [-max_abs, +max_abs]
    mel = np.clip(
        (2 * _MAX_ABS_VALUE) * ((mel - _MIN_LEVEL_DB) / (-_MIN_LEVEL_DB)) - _MAX_ABS_VALUE,
        -_MAX_ABS_VALUE, _MAX_ABS_VALUE)
    return mel


# -----------------------------------------------------------------------------
# SCRFD face detector (InsightFace), self-contained numpy post-processing
# -----------------------------------------------------------------------------

class _SCRFD:
    def __init__(self, onnx_path, session_options, providers):
        import onnxruntime
        self.session = onnxruntime.InferenceSession(
            onnx_path, sess_options=session_options, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.nms_thresh = 0.4
        self.center_cache = {}
        num = len(self.output_names)
        # Layout is inferred from the number of outputs, exactly as InsightFace does.
        if num == 6:
            self.fmc, self._feat_stride_fpn, self._num_anchors, self.use_kps = 3, [8, 16, 32], 2, False
        elif num == 9:
            self.fmc, self._feat_stride_fpn, self._num_anchors, self.use_kps = 3, [8, 16, 32], 2, True
        elif num == 10:
            self.fmc, self._feat_stride_fpn, self._num_anchors, self.use_kps = 5, [8, 16, 32, 64, 128], 1, False
        elif num == 15:
            self.fmc, self._feat_stride_fpn, self._num_anchors, self.use_kps = 5, [8, 16, 32, 64, 128], 1, True
        else:  # sensible default for the shipped scrfd_2.5g_bnkps (9 outputs)
            self.fmc, self._feat_stride_fpn, self._num_anchors, self.use_kps = 3, [8, 16, 32], 2, True

    @staticmethod
    def _distance2bbox(points, distance):
        import numpy as np
        x1 = points[:, 0] - distance[:, 0]
        y1 = points[:, 1] - distance[:, 1]
        x2 = points[:, 0] + distance[:, 2]
        y2 = points[:, 1] + distance[:, 3]
        return np.stack([x1, y1, x2, y2], axis=-1)

    def _nms(self, dets):
        import numpy as np
        x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= self.nms_thresh)[0]
            order = order[inds + 1]
        return keep

    def _forward(self, det_img, thresh):
        import numpy as np
        import cv2
        input_size = (det_img.shape[1], det_img.shape[0])
        blob = cv2.dnn.blobFromImage(
            det_img, 1.0 / 128, input_size, (127.5, 127.5, 127.5), swapRB=True)
        net_outs = self.session.run(self.output_names, {self.input_name: blob})
        input_height, input_width = blob.shape[2], blob.shape[3]
        scores_list, bboxes_list = [], []
        for idx, stride in enumerate(self._feat_stride_fpn):
            scores = net_outs[idx]
            bbox_preds = net_outs[idx + self.fmc] * stride
            height, width = input_height // stride, input_width // stride
            key = (height, width, stride)
            if key in self.center_cache:
                anchor_centers = self.center_cache[key]
            else:
                anchor_centers = np.stack(
                    np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
                anchor_centers = (anchor_centers * stride).reshape((-1, 2))
                if self._num_anchors > 1:
                    anchor_centers = np.stack(
                        [anchor_centers] * self._num_anchors, axis=1).reshape((-1, 2))
                if len(self.center_cache) < 100:
                    self.center_cache[key] = anchor_centers
            scores = scores.reshape((-1,))
            pos_inds = np.where(scores >= thresh)[0]
            bboxes = self._distance2bbox(anchor_centers, bbox_preds.reshape((-1, 4)))
            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes[pos_inds])
        return scores_list, bboxes_list

    def detect_largest(self, img, thresh=0.3, input_size=(320, 320)):
        """Return the largest detected face box (x1, y1, x2, y2) ints, or None."""
        import numpy as np
        import cv2
        im_ratio = float(img.shape[0]) / img.shape[1]
        model_ratio = float(input_size[1]) / input_size[0]
        if im_ratio > model_ratio:
            new_height = input_size[1]
            new_width = int(new_height / im_ratio)
        else:
            new_width = input_size[0]
            new_height = int(new_width * im_ratio)
        det_scale = float(new_height) / img.shape[0]
        resized = cv2.resize(img, (new_width, new_height))
        det_img = np.zeros((input_size[1], input_size[0], 3), dtype=np.uint8)
        det_img[:new_height, :new_width, :] = resized

        scores_list, bboxes_list = self._forward(det_img, thresh)
        scores = np.concatenate(scores_list) if scores_list else np.zeros((0,))
        if scores.shape[0] == 0:
            return None
        bboxes = np.concatenate(bboxes_list) / det_scale
        order = scores.argsort()[::-1]
        pre_det = np.hstack((bboxes, scores[:, None])).astype(np.float32)[order]
        keep = self._nms(pre_det)
        det = pre_det[keep]
        if det.shape[0] == 0:
            return None
        # largest-area face
        areas = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
        best = det[int(np.argmax(areas))]
        x1, y1, x2, y2 = best[:4]
        return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


def _smooth_boxes(boxes, T=5):
    import numpy as np
    boxes = boxes.astype(np.float32)
    out = boxes.copy()
    n = len(boxes)
    for i in range(n):
        window = boxes[i:i + T] if i + T <= n else boxes[n - T:]
        out[i] = np.mean(window, axis=0)
    return out


# -----------------------------------------------------------------------------
# Mouth-region paste-back with a feathered seam
# -----------------------------------------------------------------------------

def _paste_with_seam(frame, patch, x1, y1, x2, y2, feather=8):
    import numpy as np
    import cv2
    h, w = patch.shape[:2]
    if h <= 0 or w <= 0:
        return frame
    m = max(0, min(feather, h // 2 - 1, w // 2 - 1))
    mask = np.zeros((h, w), dtype=np.float32)
    if m > 0:
        mask[m:h - m, m:w - m] = 1.0
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=m / 2.0, sigmaY=m / 2.0)
    else:
        mask[:] = 1.0
    mask3 = mask[:, :, None]
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    blended = patch.astype(np.float32) * mask3 + roi * (1.0 - mask3)
    frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame


# -----------------------------------------------------------------------------
# The lip-sync task
# -----------------------------------------------------------------------------

def _pick_input_names(session):
    """Return (mel_input_name, image_input_name) for the wav2lip session."""
    mel_name = img_name = None
    for inp in session.get_inputs():
        shp = [d for d in inp.shape if isinstance(d, int)]
        name = inp.name.lower()
        if 80 in shp or 'mel' in name:
            mel_name = inp.name
        else:
            img_name = inp.name
    inputs = session.get_inputs()
    if mel_name is None or img_name is None:
        # Fall back to the reference model's declared names / order.
        names = [i.name for i in inputs]
        if 'mel_spectrogram' in names and 'video_frames' in names:
            return 'mel_spectrogram', 'video_frames'
        mel_name = mel_name or names[0]
        img_name = img_name or names[-1]
    return mel_name, img_name


def run_lipsync(req_id, video_path, audio_path, output_path, options, state):
    import numpy as np
    import cv2
    import onnxruntime

    def _abort_if_cancelled():
        if _is_cancelled(state, req_id):
            raise _Cancelled()

    ffmpeg = _resolve_ffmpeg()
    if not ffmpeg:
        raise BadParams('ffmpeg not found; set SUBTITLD_FFMPEG_EXECUTABLE or install ffmpeg')

    pads = options.get('pads')
    if isinstance(pads, str):
        pads = pads.replace(',', ' ').split()
    if not pads:
        pads = [0, 10, 0, 0]
    try:
        pady1, pady2, padx1, padx2 = (int(v) for v in pads)
    except (TypeError, ValueError):
        pady1, pady2, padx1, padx2 = 0, 10, 0, 0
    resize_factor = max(1, int(options.get('resize_factor', 1) or 1))
    det_thresh = float(options.get('det_thresh', 0.3) or 0.3)
    nosmooth = bool(options.get('nosmooth', False))

    send_progress(req_id, 0.0, 'preparing models')
    w2l_path, det_path = ensure_models(lambda v: send_progress(req_id, v, 'downloading models'))
    _abort_if_cancelled()

    sess_opts = onnxruntime.SessionOptions()
    sess_opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    avail = set(onnxruntime.get_available_providers())
    providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in avail] \
        or ['CPUExecutionProvider']
    log(f'onnxruntime providers: {providers}')

    w2l = onnxruntime.InferenceSession(w2l_path, sess_options=sess_opts, providers=providers)
    mel_in, img_in = _pick_input_names(w2l)
    detector = _SCRFD(det_path, sess_opts, providers)

    # ---- audio -> mel -------------------------------------------------------
    send_progress(req_id, 0.16, 'extracting audio')
    wav_path = _extract_wav_16k_mono(audio_path, ffmpeg)
    temp_video = None
    try:
        wav = _read_wav_16k_mono(wav_path)
        mel = _melspectrogram(wav)
        if np.isnan(mel).any():
            raise BadParams('mel spectrogram contains NaN (audio too short/silent)')
        # Guarantee at least one full mel window.
        if mel.shape[1] < _MEL_STEP_SIZE:
            pad = _MEL_STEP_SIZE - mel.shape[1]
            mel = np.pad(mel, ((0, 0), (0, pad)), mode='edge')

        # ---- read video frames ---------------------------------------------
        send_progress(req_id, 0.18, 'reading video')
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 0:
            fps = 25.0
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if resize_factor > 1:
                fr = cv2.resize(fr, (fr.shape[1] // resize_factor, fr.shape[0] // resize_factor))
            frames.append(fr)
        cap.release()
        if not frames:
            raise BadParams('no frames decoded from video_path')
        _abort_if_cancelled()

        # ---- mel chunks aligned to fps -------------------------------------
        mel_chunks = []
        mel_idx_multiplier = 80.0 / fps
        i = 0
        while True:
            start_idx = int(i * mel_idx_multiplier)
            if start_idx + _MEL_STEP_SIZE > mel.shape[1]:
                mel_chunks.append(mel[:, mel.shape[1] - _MEL_STEP_SIZE:])
                break
            mel_chunks.append(mel[:, start_idx:start_idx + _MEL_STEP_SIZE])
            i += 1

        # ---- per-frame face detection (0.20 -> 0.35) -----------------------
        n_unique = len(frames)
        results = []
        for idx, fr in enumerate(frames):
            _abort_if_cancelled()
            box = detector.detect_largest(fr, thresh=det_thresh)
            if box is None:
                raise BadParams(f'no face detected in frame {idx}')
            y1 = max(0, box[1] - pady1)
            y2 = min(fr.shape[0], box[3] + pady2)
            x1 = max(0, box[0] - padx1)
            x2 = min(fr.shape[1], box[2] + padx2)
            results.append([x1, y1, x2, y2])
            if idx % 8 == 0:
                send_progress(req_id, 0.20 + 0.15 * (idx / max(1, n_unique)),
                              'detecting faces')
        boxes = np.array(results)
        if not nosmooth and len(boxes) > 1:
            boxes = _smooth_boxes(boxes, T=5)

        # ---- inference + paste-back (0.35 -> 0.95) -------------------------
        h, w = frames[0].shape[:2]
        fd, temp_video = tempfile.mkstemp(suffix='.mp4', prefix='wav2lip_')
        os.close(fd)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(temp_video, fourcc, fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError('cv2.VideoWriter failed to open')

        total = len(mel_chunks)
        for i, mel_chunk in enumerate(mel_chunks):
            _abort_if_cancelled()
            frame = frames[i % n_unique].copy()
            x1, y1, x2, y2 = (int(v) for v in boxes[i % n_unique])
            if x2 <= x1 or y2 <= y1:
                writer.write(frame)
                continue
            face = cv2.resize(frame[y1:y2, x1:x2], (_IMG_SIZE, _IMG_SIZE))

            img_batch = np.asarray([face], dtype=np.float32)
            img_masked = img_batch.copy()
            img_masked[:, _IMG_SIZE // 2:] = 0
            img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.0
            img_batch = img_batch.transpose(0, 3, 1, 2).astype(np.float32)

            mel_batch = np.asarray([mel_chunk], dtype=np.float32)
            mel_batch = np.reshape(
                mel_batch, [1, mel_batch.shape[1], mel_batch.shape[2], 1])
            mel_batch = mel_batch.transpose(0, 3, 1, 2).astype(np.float32)

            pred = w2l.run(None, {mel_in: mel_batch, img_in: img_batch})[0]
            pred = pred.transpose(0, 2, 3, 1)[0] * 255.0
            pred = np.clip(pred, 0, 255).astype(np.uint8)
            pred = cv2.resize(pred, (x2 - x1, y2 - y1))
            frame = _paste_with_seam(frame, pred, x1, y1, x2, y2)
            writer.write(frame)

            if i % 5 == 0 or i == total - 1:
                send_progress(req_id, 0.35 + 0.60 * ((i + 1) / total), 'lip-syncing')
        writer.release()

        # ---- mux processed video + original audio --------------------------
        _abort_if_cancelled()
        send_progress(req_id, 0.96, 'muxing audio + video')
        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        def mux(video_codec):
            return [ffmpeg, '-y', '-loglevel', 'error',
                    '-i', temp_video, '-i', audio_path,
                    *video_codec, '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac', '-b:a', '192k', '-shortest', output_path]

        returncode, errors = _run_ffmpeg(mux(['-c:v', 'libx264', '-crf', '18']))
        if returncode != 0 and b"Unknown encoder 'libx264'" in errors:
            # An ffmpeg built without x264 (Haiku's, for one): MPEG-4 part 2
            # at its best quality, which every player and Subtitld read.
            returncode, errors = _run_ffmpeg(mux(['-c:v', 'mpeg4', '-q:v', '2']))
        if returncode != 0:
            raise RuntimeError('ffmpeg mux failed: '
                               + errors.decode('utf-8', 'replace')[-400:])
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise RuntimeError('output video was not produced')

        send_progress(req_id, 1.0, 'done')
        send({'id': req_id, 'type': 'result', 'data': {'output_path': output_path}})
    finally:
        _safe_unlink(wav_path)
        if temp_video:
            _safe_unlink(temp_video)


# -----------------------------------------------------------------------------
# Protocol loop
# -----------------------------------------------------------------------------

def _is_cancelled(state, req_id):
    with state['lock']:
        return state['shutdown'].is_set() or req_id in state['cancelled']


def handle_request(frame, state):
    req_id = frame.get('id')
    params = frame.get('params') or {}
    video_path = params.get('video_path')
    audio_path = params.get('audio_path')
    output_path = params.get('output_path')

    if not video_path or not audio_path or not output_path:
        send({'id': req_id, 'type': 'error', 'code': 'bad_params',
              'message': 'video_path, audio_path and output_path are required'})
        return
    if not os.path.exists(video_path):
        send({'id': req_id, 'type': 'error', 'code': 'bad_params',
              'message': f'video_path not found: {video_path}'})
        return
    if not os.path.exists(audio_path):
        send({'id': req_id, 'type': 'error', 'code': 'bad_params',
              'message': f'audio_path not found: {audio_path}'})
        return

    options = params.get('options') or {}
    try:
        run_lipsync(req_id, video_path, audio_path, output_path, options, state)
    except _Cancelled:
        send({'id': req_id, 'type': 'error', 'code': 'internal',
              'message': 'cancelled by host'})
    except BadParams as exc:
        send({'id': req_id, 'type': 'error', 'code': 'bad_params', 'message': str(exc)})
    except ModelMissing as exc:
        send({'id': req_id, 'type': 'error', 'code': 'model_missing', 'message': str(exc)})
    except NetworkUnavailable as exc:
        send({'id': req_id, 'type': 'error', 'code': 'network_unavailable', 'message': str(exc)})
    except Exception as exc:  # noqa: BLE001
        log('inference failed:\n' + traceback.format_exc())
        send({'id': req_id, 'type': 'error', 'code': 'internal', 'message': repr(exc)})


def _reader(work, state):
    """Read stdin frames on a background thread so long jobs stay cancellable."""
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                frame = json.loads(line)
            except json.JSONDecodeError:
                continue
            ftype = frame.get('type')
            if ftype == 'ready':
                log('handshake complete')
            elif ftype == 'shutdown':
                log('shutdown requested')
                state['shutdown'].set()
                work.put(None)
                return
            elif ftype == 'cancel':
                target = frame.get('target')
                if target:
                    with state['lock']:
                        state['cancelled'].add(target)
                    log(f'cancel requested for {target}')
            elif ftype == 'video.lipsync':
                work.put(frame)
            # unknown frame types are ignored
    except Exception:  # noqa: BLE001
        log('reader thread error:\n' + traceback.format_exc())
    # stdin closed -> behave like shutdown
    state['shutdown'].set()
    work.put(None)


def main():
    send({
        'type': 'hello',
        'protocol': PROTOCOL_VERSION,
        'addon': ADDON_ID,
        'version': ADDON_VERSION,
        'capabilities': [{'task': 'video.lipsync'}],
    })

    work = queue.Queue()
    state = {
        'shutdown': threading.Event(),
        'cancelled': set(),
        'lock': threading.Lock(),
    }
    reader = threading.Thread(target=_reader, args=(work, state), daemon=True)
    reader.start()

    while True:
        frame = work.get()
        if frame is None:  # shutdown / EOF sentinel
            break
        handle_request(frame, state)

    log('exiting')


if __name__ == '__main__':
    main()
