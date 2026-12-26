#!/usr/bin/env python3
"""Gradio web app for Polish silent video lip-reading & transcription (Google Colab & standalone)."""
from __future__ import annotations

import argparse
import atexit
import html
import inspect
from pathlib import Path
import shutil
import tempfile
import threading
import uuid

import gradio as gr
import torch

from video_pipeline import (
    DEFAULT_MODEL_DIR,
    FlareVideoTranscriber,
    TranscriptSegment,
    export_outputs,
    resolve_device,
)

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], FlareVideoTranscriber] = {}
_SESSION_TMP_ROOT = Path(tempfile.mkdtemp(prefix="speechless_pl_gradio_"))
atexit.register(lambda: shutil.rmtree(_SESSION_TMP_ROOT, ignore_errors=True))


def get_transcriber(model_dir: Path | str, device: str = "auto") -> FlareVideoTranscriber:
    key = (str(Path(model_dir).resolve()), resolve_device(device))
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = FlareVideoTranscriber(model_dir=key[0], device=key[1], load_punctuator=True)
        return _MODEL_CACHE[key]


def _device_banner(device: str) -> str:
    dev = resolve_device(device)
    if dev.startswith("cuda") and torch.cuda.is_available():
        return f"GPU active: **{torch.cuda.get_device_name(0)}** (`{dev}`, FP16)"
    return "Running on **CPU** (FP32) — enable **Runtime → Change runtime type → T4 GPU** in Colab for faster decoding."


def _fmt_mmss(seconds: float) -> str:
    s = max(0.0, float(seconds))
    mins = int(s // 60)
    return f"{mins:02d}:{s - mins * 60:04.1f}"


def render_clickable_segments_html(segments: list[TranscriptSegment]) -> str:
    if not segments:
        return (
            "<div style='padding:14px;border-radius:8px;border:1px solid #e5e7eb;"
            "color:#6b7280;font-size:14px;'>"
            "No speech segments detected. Try lowering <b>Face detection confidence</b> (e.g. 0.15) "
            "or changing <b>Video rotation</b> in Settings, and ensure the speaker's face is upright and clearly visible.</div>"
        )
    rows: list[str] = []
    for seg in segments:
        t_start = max(0.0, float(seg.start))
        label = f"{_fmt_mmss(seg.start)} – {_fmt_mmss(seg.end)}"
        onclick = (
            "(function(sec){var root=document.getElementById('uploaded-video');"
            "var v=root?root.querySelector('video'):document.querySelector('video');"
            f"if(v){{v.currentTime=sec;v.play().catch(function(){{}});}}}})({t_start:.3f});"
        )
        rows.append(
            f"<div onclick=\"{onclick}\" style='display:flex;gap:12px;align-items:flex-start;padding:10px 12px;"
            "margin-bottom:8px;border-radius:8px;border:1px solid #d1d5db;cursor:pointer;transition:background 0.15s;' "
            "onmouseover=\"this.style.background='rgba(59,130,246,0.08)'\" onmouseout=\"this.style.background='transparent'\">"
            f"<span style='flex-shrink:0;font-family:monospace;font-size:12px;padding:3px 8px;border-radius:999px;"
            f"background:#2563eb;color:#fff;font-weight:600;'>{label}</span>"
            f"<span style='font-size:15px;line-height:1.45;'>{html.escape(seg.text)}</span></div>"
        )
    return (
        "<div style='max-height:420px;overflow-y:auto;padding-right:4px;'>"
        "<div style='font-size:12px;color:#6b7280;margin-bottom:8px;'>"
        "Click any timestamped segment to jump the video player to that moment.</div>"
        + "".join(rows)
        + "</div>"
    )


def _extract_video_path(video_input) -> str | None:
    if video_input is None:
        return None
    if isinstance(video_input, (str, Path)):
        return str(video_input)
    if isinstance(video_input, dict):
        return video_input.get("video") or video_input.get("path") or video_input.get("name")
    return getattr(video_input, "name", None)


def create_demo(model_dir: Path | str = DEFAULT_MODEL_DIR, device: str = "auto") -> gr.Blocks:
    model_dir = Path(model_dir)
    last_run_dir: dict[str, Path | None] = {"path": None}

    def transcribe_handler(
        video_input, chunk_duration: float, overlap: float, beam_size: int,
        min_face_conf: float, rotation_choice: str,
        use_punctuation: bool, smart_split: bool, show_debug_crops: bool,
        progress=gr.Progress(track_tqdm=False),
    ):
        video_path_str = _extract_video_path(video_input)
        if not video_path_str:
            raise gr.Error("Please upload a video file (.mp4, .mov, .webm, .mkv) first.")
        video_path = Path(video_path_str)
        if not video_path.is_file():
            raise gr.Error(f"Uploaded video file could not be read: {video_path}")

        if last_run_dir["path"] is not None and last_run_dir["path"].exists():
            shutil.rmtree(last_run_dir["path"], ignore_errors=True)
        run_dir = _SESSION_TMP_ROOT / f"run_{uuid.uuid4().hex[:10]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        last_run_dir["path"] = run_dir

        progress(0.01, desc="Loading FLARE Large PL model...")
        transcriber = get_transcriber(model_dir, device=device)

        def _cb(frac: float, desc: str) -> None:
            progress(max(0.02, min(0.99, frac)), desc=desc)

        rot_map = {"Auto": "auto", "0°": 0, "90° CW": 90, "180°": 180, "90° CCW": 270}
        debug_path = (run_dir / f"{video_path.stem}_debug_crops.mp4") if show_debug_crops else None
        result = transcriber.transcribe_video(
            video_path, chunk_duration=float(chunk_duration), overlap=float(overlap),
            beam=int(beam_size), min_face_confidence=float(min_face_conf),
            rotation=rot_map.get(rotation_choice, "auto"),
            use_punctuation=bool(use_punctuation), smart_split=bool(smart_split),
            debug_video_path=debug_path, progress_cb=_cb,
        )
        exported = export_outputs(result, run_dir, video_path.stem)
        meta = result.metadata
        status = (
            f"**Done in {meta.get('elapsed_sec', 0):.1f}s** · Device: `{meta.get('device')}` ({meta.get('dtype')}) · "
            f"Video: `{meta.get('decoded_resolution', '?')}` (rot `{meta.get('rotation_deg', 0)}°`) · "
            f"Faces detected: `{meta.get('detected_frames', 0)}/{meta.get('total_frames', 0)}` frames "
            f"(`{meta.get('interpolated_frames', 0)}` interpolated) · Segments: `{len(result.segments)}`"
        )
        progress(1.0, desc="Finished!")
        return (
            status, render_clickable_segments_html(result.segments), result.text,
            str(exported["txt"]), str(exported["srt"]), str(exported["json"]),
            gr.update(value=result.debug_video_path, visible=bool(result.debug_video_path)),
        )

    blocks_kwargs = {"title": "Speechless PL — Polish Video Lip-Reading"}
    if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["theme"] = gr.themes.Soft()

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            "# Speechless PL — Polish Video Lip-Reading & Transcription\n"
            "Upload a silent or talking-head Polish video (`.mp4`, `.mov`, `.webm`, `.mkv`) to generate "
            "timestamped, punctuated Polish transcripts (`ąćęłńóśźż`) using **FLARE Large PL**.\n\n"
            + _device_banner(device)
        )
        with gr.Row():
            with gr.Column(scale=5):
                video_in = gr.Video(label="Upload Polish Video (.mp4, .mov, .webm, .mkv)", elem_id="uploaded-video")
                with gr.Accordion("Decoding, Face Tracking & Chunking Settings", open=False):
                    chunk_slider = gr.Slider(4.0, 14.0, value=8.0, step=0.5, label="Chunk duration (seconds)")
                    overlap_slider = gr.Slider(0.0, 3.0, value=1.0, step=0.25, label="Chunk overlap (seconds)")
                    beam_slider = gr.Slider(1, 15, value=10, step=1, label="Beam search width")
                    face_conf_slider = gr.Slider(0.10, 0.80, value=0.25, step=0.05, label="Face detection confidence (lower detects smaller/dimmer faces)")
                    rotation_dropdown = gr.Dropdown(["Auto", "0°", "90° CW", "180°", "90° CCW"], value="Auto", label="Video rotation")
                    punct_checkbox = gr.Checkbox(value=True, label="Polish punctuation & capitalization (polish.onnx)")
                    smart_split_checkbox = gr.Checkbox(value=True, label="Snap chunk splits to mouth-inactivity pauses")
                    debug_crops_checkbox = gr.Checkbox(value=False, label="Generate debug mouth-crop preview clip (lip | face 96×96)")
                run_btn = gr.Button("Transcribe Video", variant="primary", size="lg")
                status_md = gr.Markdown("Ready. Upload a video and click **Transcribe Video**.")
                debug_video_out = gr.Video(label="Debug Aligned Crops (Left: Lip 96×96 | Right: Face 96×96)", visible=False)
            with gr.Column(scale=6):
                segments_html_out = gr.HTML(
                    label="Timestamped Polish Segments",
                    value="<div style='padding:14px;border-radius:8px;border:1px solid #e5e7eb;color:#6b7280;font-size:14px;'>Timestamped Polish segments will appear here.</div>",
                )
                full_text_out = gr.Textbox(label="Full Polish Transcript", lines=6, placeholder="Punctuated Polish transcript will appear here...")
                with gr.Row():
                    txt_file_out = gr.File(label="Download .txt")
                    srt_file_out = gr.File(label="Download .srt")
                    json_file_out = gr.File(label="Download .json")

        run_btn.click(
            fn=transcribe_handler,
            inputs=[
                video_in, chunk_slider, overlap_slider, beam_slider,
                face_conf_slider, rotation_dropdown,
                punct_checkbox, smart_split_checkbox, debug_crops_checkbox,
            ],
            outputs=[status_md, segments_html_out, full_text_out, txt_file_out, srt_file_out, json_file_out, debug_video_out],
        )
    return demo


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args(argv)
    create_demo(model_dir=args.model_dir, device=args.device).queue().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
