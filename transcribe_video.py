#!/usr/bin/env python3
"""CLI entrypoint for offline Polish video lip-reading & transcription."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from video_pipeline import DEFAULT_MODEL_DIR, FlareVideoTranscriber, export_outputs, format_srt_timestamp


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Transcribe Polish talking-head video files using FLARE Large PL.")
    ap.add_argument("video", type=Path)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--beam", type=int, default=10)
    ap.add_argument("--chunk-duration", type=float, default=8.0)
    ap.add_argument("--overlap", type=float, default=1.0)
    ap.add_argument("--max-gap-frames", type=int, default=3)
    ap.add_argument("--min-face-confidence", type=float, default=0.25)
    ap.add_argument("--rotation", default="auto", choices=("auto", "0", "90", "180", "270"))
    ap.add_argument("--no-punctuation", action="store_true")
    ap.add_argument("--no-smart-split", action="store_true")
    ap.add_argument("--debug-crops", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--backend", choices=("auto", "ffmpeg", "opencv"), default="auto")
    args = ap.parse_args(argv)

    def _progress(frac: float, msg: str) -> None:
        print(f"[{int(round(max(0.0, min(1.0, frac)) * 100)):3d}%] {msg}", file=sys.stderr, flush=True)

    transcriber = FlareVideoTranscriber(
        model_dir=args.model_dir, device=args.device,
        load_punctuator=not args.no_punctuation, verify_checksums=args.verify,
    )
    debug_path = (args.out_dir / f"{args.video.stem}_debug_crops.mp4") if args.debug_crops else None
    try:
        result = transcriber.transcribe_video(
            args.video, chunk_duration=args.chunk_duration, overlap=args.overlap, beam=args.beam,
            min_face_confidence=args.min_face_confidence, rotation=args.rotation,
            use_punctuation=not args.no_punctuation, smart_split=not args.no_smart_split,
            max_gap_frames=args.max_gap_frames, video_backend=args.backend,
            debug_video_path=debug_path, progress_cb=_progress,
        )
    finally:
        transcriber.close()

    written = export_outputs(result, args.out_dir, args.video.stem)
    for kind, path in written.items():
        print(f"  {kind.upper():4s}: {path}", file=sys.stderr)
    print("\n--- Polish Transcript ---\n" + (result.text or "(No speech/face segments detected.)"))
    for seg in result.segments:
        print(f"[{format_srt_timestamp(seg.start)} --> {format_srt_timestamp(seg.end)}] {seg.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
