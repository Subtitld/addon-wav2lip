# Wav2Lip (offline lip-sync) add-on for Subtitld

Offline **generative lip-sync** for [Subtitld](https://github.com/Subtitld/subtitld).
Re-syncs the mouth of a talking-head video to a given audio track using
[Wav2Lip](https://github.com/Rudrabha/Wav2Lip), running on
**[onnxruntime](https://onnxruntime.ai/)** — **no torch, no tensorflow, CPU-capable**.

- Serves the `video.lipsync` task over Subtitld's add-on protocol.
- Inference approach mirrors
  [instant-high/wav2lip-onnx-256](https://github.com/instant-high/wav2lip-onnx-256):
  the wav2lip-256 ONNX generator + an InsightFace **SCRFD** face detector, all torch-free.
- Model weights (~200 MB generator + ~3 MB detector) download **once** on first
  use into `~/.cache/subtitld/wav2lip/` (override with env `SUBTITLD_ADDON_CACHE`);
  after that everything runs locally.

> ## Licensing — please read
> This wrapper is **MIT**. The pretrained **Wav2Lip weights are trained on LRS2 and
> are licensed for RESEARCH / NON-COMMERCIAL use ONLY** — do **not** use them
> commercially. The SCRFD detector weights (InsightFace) are likewise non-commercial
> research weights. You are responsible for complying with those model licenses.
> See [`LICENSE`](LICENSE).

## How it works

1. Extract a 16 kHz mono WAV from the input audio with **ffmpeg** (resolved from
   env `SUBTITLD_FFMPEG_EXECUTABLE`, else `ffmpeg` on `PATH`).
2. Compute the Wav2Lip mel spectrogram (80 mel bins; `sr=16000`, `n_fft=800`,
   `hop=200`, `win=800`, `fmin=55`, `fmax=7600`, preemphasis 0.97, symmetric
   log-mel normalization) and chunk it into 16-frame windows aligned to the video fps.
3. Read frames with OpenCV, detect the face per frame with the SCRFD ONNX detector,
   crop + resize to 256×256, run the wav2lip-256 ONNX generator, and paste the
   generated mouth back into the frame with a feathered seam blend.
4. Write frames to a temporary video, then mux with the original audio into the
   requested `output_path` (H.264 + AAC) via ffmpeg.

Progress is streamed throughout: model download `0 → 0.15`, face detection /
inference `0.15 → 0.95`, muxing `→ 1.0`.

## Protocol

One JSON object per line on stdin/stdout (stderr is free-form logging):

```jsonc
// add-on -> host, on startup
{"type":"hello","protocol":1,"addon":"wav2lip","version":"26.11.1","capabilities":[{"task":"video.lipsync"}]}
// host -> add-on
{"type":"ready"}
// host -> add-on : a request
{"id":"r1","type":"video.lipsync","params":{"video_path":"in.mp4","audio_path":"voice.wav","output_path":"out.mp4","options":{"pads":"0 10 0 0","resize_factor":1}}}
// add-on -> host : progress (0..1)
{"id":"r1","type":"progress","value":0.4,"message":"lip-syncing"}
// add-on -> host : success
{"id":"r1","type":"result","data":{"output_path":"out.mp4"}}
// add-on -> host : failure  (code: model_missing | network_unavailable | bad_params | internal)
{"id":"r1","type":"error","code":"bad_params","message":"..."}
// host -> add-on : cancel / shutdown
{"id":"r1","type":"cancel","target":"r1"}
{"type":"shutdown"}
```

## Options

| key             | default     | meaning                                                        |
|-----------------|-------------|----------------------------------------------------------------|
| `pads`          | `0 10 0 0`  | extra px around the face box: top bottom left right            |
| `resize_factor` | `1`         | downscale frames by this factor before processing (faster)     |
| `det_thresh`    | `0.3`       | SCRFD face-detector confidence threshold                       |

## Manual model placement (offline install)

If the machine has no network on first use, the add-on returns a `model_missing`
error telling you where to put the files. Download them yourself and drop them in
`~/.cache/subtitld/wav2lip/` (or `$SUBTITLD_ADDON_CACHE/`):

- `wav2lip_256.onnx` — <https://github.com/instant-high/wav2lip-onnx-256/releases/download/v1.0.0/wav2lip_256.onnx>
- `scrfd_2.5g_bnkps.onnx` — <https://raw.githubusercontent.com/instant-high/wav2lip-onnx-256/main/insightface_func/models/antelope/scrfd_2.5g_bnkps.onnx>

## Development

```bash
pip install -e '.[dev]'
python -m wav2lip_addon        # runs the add-on (speaks the protocol on stdio)
pytest                         # protocol smoke test (no model download, no onnxruntime needed)
```

Build a self-contained bundle:

```bash
pip install -e '.[build]'
pyinstaller pyinstaller.spec --noconfirm   # -> dist/wav2lip-addon/
```

Releases are built for linux/macOS/Windows by the `Release` GitHub Action on a `v*`
tag and published to the Subtitld add-ons catalog.

## License

MIT for this wrapper (see [`LICENSE`](LICENSE)). **The downloaded Wav2Lip and SCRFD
model weights are research / non-commercial only** and are not covered by the MIT
license.
