# Running Speechless PL in Google Colab (Linux + NVIDIA GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/almera-vs/speechless-pl-colab/blob/main/colab_transcribe_pl.ipynb)

Upload Polish talking-head or silent video files (`.mp4`, `.mov`, `.webm`, `.mkv`) directly in your browser and get **timestamped, punctuated Polish transcripts** (`.txt`, `.srt`, `.json`) with full Polish diacritics (`ąćęłńóśźż`) — with zero local storage required.

## Quick Start in Google Colab

1. Open **[`colab_transcribe_pl.ipynb`](colab_transcribe_pl.ipynb)** in Google Colab:
   - From GitHub: `https://colab.research.google.com/github/almera-vs/speechless-pl-colab/blob/main/colab_transcribe_pl.ipynb`
   - Or upload `colab_transcribe_pl.ipynb` directly via **File → Upload notebook** in [colab.research.google.com](https://colab.research.google.com).
2. Enable a GPU runtime: **Runtime → Change runtime type → T4 GPU** (CPU fallback also works, just slower).
3. Run the cells in order:
   - **Cell 1:** Checks GPU (`torch.cuda.is_available()`), FFmpeg, and Python version.
   - **Cell 2 (Optional):** Toggle `USE_GOOGLE_DRIVE_CACHE = True` to cache the ~1 GB [`wwydmanski/speechless-flare-large-pl`](https://huggingface.co/wwydmanski/speechless-flare-large-pl) bundle in Google Drive across Colab resets.
   - **Cell 3:** Clones the repo and installs only the lightweight packages Colab lacks (`requirements-colab.txt`), leaving Colab's pre-installed CUDA PyTorch untouched.
   - **Cell 4:** Downloads `wwydmanski/speechless-flare-large-pl` (if not already cached) and verifies `flare.sha256` checksums.
   - **Cell 5:** Launches the Gradio web UI inline (plus a public `gradio.live` link) where you can upload videos, click timestamped Polish segments to seek the video player, inspect optional aligned lip/face debug crops, and download `.txt`, `.srt`, and `.json`.

## Standalone Linux / Local CLI & Gradio Usage

### 1. Install dependencies (Python 3.10–3.12)
```bash
pip install torch opencv-python-headless
pip install -r requirements-colab.txt
```

### 2. Download the Polish model bundle (~1 GB)
```bash
hf download wwydmanski/speechless-flare-large-pl --local-dir .build/flare-large-pl
```

### 3. Transcribe a video via CLI
```bash
python transcribe_video.py input.mp4 --model-dir .build/flare-large-pl --out-dir ./outputs
```

Useful CLI flags:
- `--chunk-duration 8.0` / `--overlap 1.0` — windowing for multi-minute videos (with automatic mouth-pause snapping and overlap word deduplication)
- `--beam 10` — beam search width (`1`–`15`)
- `--no-punctuation` — skip `polish.onnx` capitalization & punctuation
- `--debug-crops` — also export a `192×96` side-by-side (`lip | face`) preview video
- `--verify` — verify SHA-256 checksums against `flare.sha256` before loading
- `--device auto|cuda|cpu` — force CUDA or CPU

### 4. Launch the Gradio UI standalone
```bash
python app_gradio.py --model-dir .build/flare-large-pl --share
```

## Preprocessing & Inference Contract (1:1 with `Engine/` & `manifest.json`)

| Parameter | Exact Value | Source |
|---|---|---|
| Target frame rate | `25 fps` | `manifest.json` (`preprocess.fps`) |
| Face landmarks | MediaPipe Tasks `FaceLandmarker` (`landmarks.task`, RGB `SRGB` in `VIDEO` mode) | `Engine/flface.py` |
| Anchor points | 4-point mean anchors: right eye, left eye, nose base, lips | `Engine/flanchors.py` |
| Temporal smoothing | Symmetric window of `12` frames (`±6`), re-centered to current frame | `Engine/flcrops.py` |
| Crop geometry | `256×256` similarity-aligned grayscale canvas → `96×96` lip crop & `96×96` face crop | `Engine/flcrops.py` |
| Model normalization | Centre crop `88×88`, `x / 255.0`, `(x - 0.421) / 0.165` | `Engine/flare/encoder.py` |
| Visual encoder + decoder | FP16 on CUDA / FP32 on CPU (`encoder.safetensors`, `decoder.safetensors`, 512-token `dict.wrd.txt`) | `Engine/flare/` + `Engine/fast_beam.py` |
| Polish punctuation | `polish.onnx` + `polish.model` (CPU ONNX, chunked safely under the 128-token limit) | `Engine/punctuation.py` |

## Running Automated Tests (Linux / macOS, No macOS Hardware Needed)

```bash
python -m unittest discover -s Tests/Engine -v
```
