from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "Engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "Engine"))

from flanchors import anchors as compute_anchors
from flcrops import CropParams, face_crops, lip_crops
import video_pipeline as vp
import app_gradio


DEFAULT_LIP_REF = np.asarray(
    [[102.074, 94.272], [156.361, 93.578], [129.004, 135.903], [129.313, 157.823]],
    dtype=np.float32,
)


def make_crop_params() -> CropParams:
    return CropParams(
        size=96,
        lip_reference=DEFAULT_LIP_REF,
        face_reference=DEFAULT_LIP_REF,
        reference_canvas=256,
        face_canvas=256,
        smoothing_window=12,
    )


def make_synthetic_landmarks(cx: float = 160.0, cy: float = 120.0, mouth_open_px: float = 4.0) -> np.ndarray:
    """Create a valid 478x2 MediaPipe-like landmark array centered at (cx, cy)."""
    lm = np.full((478, 2), [cx, cy], dtype=np.float32)
    # Right eye (subject right = image left)
    for idx in [33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246, 7]:
        lm[idx] = [cx - 28.0, cy - 22.0]
    # Left eye (subject left = image right)
    for idx in [263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466, 249]:
        lm[idx] = [cx + 28.0, cy - 22.0]
    # Nose base
    for idx in [97, 98, 2, 326, 327]:
        lm[idx] = [cx, cy + 16.0]
    # Lips
    for idx in [
        0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181,
        185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402,
        405, 409, 415,
    ]:
        lm[idx] = [cx, cy + 38.0]
    lm[61] = [cx - 20.0, cy + 38.0]
    lm[291] = [cx + 20.0, cy + 38.0]
    lm[13] = [cx, cy + 38.0 - mouth_open_px * 0.5]
    lm[14] = [cx, cy + 38.0 + mouth_open_px * 0.5]
    return lm


def write_test_mp4(path: Path, num_frames: int = 60, fps: float = 30.0, width: int = 320, height: int = 240) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    try:
        for i in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (i * 4) % 256
            cv2.circle(frame, (width // 2, height // 2), 45, (180, 160, 140), -1)
            cv2.ellipse(frame, (width // 2, height // 2 + 25), (18, 4 + (i % 8)), 0, 0, 360, (40, 40, 200), -1)
            writer.write(frame)
    finally:
        writer.release()


class VideoPipelineTests(unittest.TestCase):
    def test_resample_frame_indices_30fps_and_60fps_to_25fps(self):
        # 2.0 seconds at 30 fps -> ~50 frames at 25 fps
        ts_30 = np.arange(60, dtype=np.float64) / 30.0
        idx_30 = vp.resample_frame_indices(ts_30, target_fps=25.0)
        self.assertEqual(len(idx_30), 50)
        self.assertTrue(np.all(np.diff(idx_30) >= 0))
        self.assertEqual(idx_30[0], 0)
        self.assertEqual(idx_30[-1], 59)

        # 2.0 seconds at 60 fps (ts[0]=0, ts[-1]=119/60=1.983s) -> 50..51 frames at 25 fps
        ts_60 = np.arange(120, dtype=np.float64) / 60.0
        idx_60 = vp.resample_frame_indices(ts_60, target_fps=25.0)
        self.assertIn(len(idx_60), (50, 51))
        self.assertTrue(np.all(np.diff(idx_60) >= 0))
        self.assertEqual(idx_60[0], 0)
        self.assertEqual(idx_60[-1], 119)

    def test_iter_resampled_frames_opencv_and_ffmpeg_normalize_30fps_to_25fps(self):
        with TemporaryDirectory() as td:
            mp4 = Path(td) / "clip_30fps.mp4"
            write_test_mp4(mp4, num_frames=60, fps=30.0)

            cv_frames = list(vp.iter_resampled_frames(mp4, target_fps=25.0, backend="opencv"))
            self.assertGreaterEqual(len(cv_frames), 48)
            self.assertLessEqual(len(cv_frames), 52)
            self.assertAlmostEqual(cv_frames[1][1] - cv_frames[0][1], 1.0 / 25.0, places=5)

            if shutil.which("ffmpeg"):
                ff_frames = list(vp.iter_resampled_frames(mp4, target_fps=25.0, backend="ffmpeg"))
                self.assertGreaterEqual(len(ff_frames), 48)
                self.assertLessEqual(len(ff_frames), 52)
                self.assertEqual(ff_frames[0][2].shape, (240, 320, 3))

    def test_streaming_extract_face_tracks_matches_flcrops_bit_for_bit(self):
        rng = np.random.default_rng(42)
        n = 35
        frames_bgr = [rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8) for _ in range(n)]
        grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
        lms = [make_synthetic_landmarks(cx=155.0 + 0.4 * i, cy=118.0 + 0.2 * i, mouth_open_px=3.0 + (i % 6)) for i in range(n)]
        raw_anchors = [compute_anchors(lm) for lm in lms]

        p = make_crop_params()
        expected_lips = lip_crops(grays, raw_anchors, p)
        expected_faces = face_crops(grays, raw_anchors, p)

        det = Mock()
        det.detect.side_effect = lms
        frame_stream = ((i, i / 25.0, frames_bgr[i]) for i in range(n))
        tracks, stats = vp.extract_face_tracks(frame_stream, det, p, fps=25.0)

        self.assertEqual(len(tracks), 1)
        self.assertEqual(stats["detected_frames"], n)
        self.assertEqual(stats["interpolated_frames"], 0)
        np.testing.assert_array_equal(tracks[0].lips, expected_lips)
        np.testing.assert_array_equal(tracks[0].faces, expected_faces)

    def test_missing_face_interpolates_short_gaps_and_splits_long_gaps(self):
        # 5 intro blanks | 10 face | 2 blank (interp) | 10 face | 6 blank (split) | 12 face | 4 trailing blanks
        lm_a = make_synthetic_landmarks(cx=150.0, cy=120.0, mouth_open_px=2.0)
        lm_b = make_synthetic_landmarks(cx=170.0, cy=120.0, mouth_open_px=8.0)
        sequence = (
            [None] * 5
            + [lm_a] * 10
            + [None] * 2
            + [lm_b] * 10
            + [None] * 6
            + [lm_a] * 12
            + [None] * 4
        )
        dummy_frame = np.full((240, 320, 3), 128, dtype=np.uint8)
        det = Mock()
        det.detect.side_effect = sequence

        tracks, stats = vp.extract_face_tracks(
            ((i, i / 25.0, dummy_frame) for i in range(len(sequence))),
            det,
            make_crop_params(),
            fps=25.0,
            max_gap_frames=3,
            min_track_frames=8,
        )

        self.assertEqual(len(tracks), 2)
        self.assertEqual(tracks[0].start_frame, 5)
        self.assertEqual(len(tracks[0].lips), 22)  # 10 + 2 interpolated + 10
        self.assertEqual(tracks[1].start_frame, 33)  # 5 + 22 + 6
        self.assertEqual(len(tracks[1].lips), 12)
        self.assertEqual(stats["interpolated_frames"], 2)
        self.assertEqual(stats["detected_frames"], 32)

    def test_zero_face_video_returns_empty_without_crashing(self):
        dummy_frame = np.zeros((120, 160, 3), dtype=np.uint8)
        det = Mock()
        det.detect.return_value = None
        tracks, stats = vp.extract_face_tracks(
            ((i, i / 25.0, dummy_frame) for i in range(25)),
            det,
            make_crop_params(),
            fps=25.0,
        )
        self.assertEqual(tracks, [])
        self.assertEqual(stats["detected_frames"], 0)
        self.assertEqual(stats["total_frames"], 25)

    def test_multi_chunk_timestamp_splitting_and_smart_pause(self):
        # 22 seconds = 550 frames at 25 fps, with clear silent pause around frame 190
        fps = 25.0
        n = 550
        mouth = np.sin(np.linspace(0, 60, n)).astype(np.float32) * 0.15 + 0.2
        mouth[180:200] = 0.05  # quiet pause near target split 200

        chunks = vp.plan_track_chunks(
            n,
            fps=fps,
            chunk_duration=8.0,
            overlap=1.0,
            mouth_openings=mouth,
            smart_split=True,
        )
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0][0], 0)
        self.assertEqual(chunks[-1][1], n)
        # First split should snap into the quiet window [180..200]
        self.assertGreaterEqual(chunks[0][1], 180)
        self.assertLessEqual(chunks[0][1], 200)
        # Adjacent chunks should overlap by ~1 second (25 frames)
        self.assertEqual(chunks[0][1] - chunks[1][0], 25)

    def test_trim_overlap_words_with_polish_diacritics(self):
        self.assertEqual(
            vp.trim_overlap_words("spotkanie w łodzi na piątek", "na piątek możemy przełożyć"),
            "możemy przełożyć",
        )
        self.assertEqual(
            vp.trim_overlap_words("cześć wszystkim!", "Wszystkim dzień dobry"),
            "dzień dobry",
        )
        self.assertEqual(
            vp.trim_overlap_words("pierwsze zdanie", "zupełnie inne słowa"),
            "zupełnie inne słowa",
        )

    def test_srt_formatting_and_utf8_polish_exports(self):
        self.assertEqual(vp.format_srt_timestamp(0.0), "00:00:00,000")
        self.assertEqual(vp.format_srt_timestamp(61.5), "00:01:01,500")
        self.assertEqual(vp.format_srt_timestamp(3661.234), "01:01:01,234")

        segments = [
            vp.TranscriptSegment(0.0, 4.2, "Cześć, dziękuję, czy możemy przełożyć spotkanie na piątek?", "cześć dziękuję czy możemy przełożyć spotkanie na piątek"),
            vp.TranscriptSegment(4.2, 5.0, "   ", ""),
            vp.TranscriptSegment(5.0, 9.8, "Łódź, Gdańsk, Wrocław, źródło, żółć.", "łódź gdańsk wrocław źródło żółć"),
        ]
        result = vp.TranscriptionResult(
            segments=segments,
            text="Cześć, dziękuję, czy możemy przełożyć spotkanie na piątek? Łódź, Gdańsk, Wrocław, źródło, żółć.",
            raw_text="cześć dziękuję czy możemy przełożyć spotkanie na piątek łódź gdańsk wrocław źródło żółć",
            metadata={"language": "pl"},
        )

        srt = vp.format_srt(segments)
        self.assertIn("1\n00:00:00,000 --> 00:00:04,200\nCześć, dziękuję, czy możemy przełożyć spotkanie na piątek?\n", srt)
        self.assertIn("2\n00:00:05,000 --> 00:00:09,800\nŁódź, Gdańsk, Wrocław, źródło, żółć.\n", srt)
        self.assertNotIn("\n3\n", srt)

        with TemporaryDirectory() as td:
            paths = vp.export_outputs(result, Path(td), "sample_pl")
            txt_body = paths["txt"].read_text(encoding="utf-8")
            srt_body = paths["srt"].read_text(encoding="utf-8")
            json_body = paths["json"].read_text(encoding="utf-8")
            parsed = json.loads(json_body)

            for ch in "ąćęłńóśźżŁ":
                self.assertIn(ch, txt_body)
                self.assertIn(ch, srt_body)
                self.assertIn(ch, json_body)  # ensure_ascii=False
            self.assertEqual(len(parsed["segments"]), 3)
            self.assertEqual(parsed["metadata"]["language"], "pl")

    def test_punctuate_polish_text_chunks_long_inputs_under_128_token_limit(self):
        fake_punct = Mock()
        fake_punct.max_len = 128
        # Simulate 2 tokens per word (+2 for bos/eos)
        fake_punct.tokenizer.encode.side_effect = lambda text, **kw: list(range(len(text.split()) * 2 + 2))
        fake_punct.format.side_effect = lambda s: s[0].upper() + s[1:] + "."

        long_polish = " ".join(["żółć" if i % 2 == 0 else "piątek" for i in range(90)])
        out = vp.punctuate_polish_text(fake_punct, long_polish)

        self.assertGreaterEqual(fake_punct.format.call_count, 2)
        for call_args in fake_punct.format.call_args_list:
            chunk_str = call_args.args[0]
            self.assertLessEqual(len(chunk_str.split()) * 2 + 2, 128)
        self.assertIn("Żółć", out)
        self.assertIn("piątek", out)

    def test_end_to_end_pipeline_with_mocked_model_on_real_mp4(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            mp4 = tmp / "polish_clip.mp4"
            write_test_mp4(mp4, num_frames=120, fps=30.0)  # 4 seconds -> 100 frames at 25 fps

            transcriber = vp.FlareVideoTranscriber.__new__(vp.FlareVideoTranscriber)
            transcriber.model_dir = tmp
            transcriber.bundle_info = {"name": "flare-large-pl", "language": "pl", "has_punctuation": True}
            transcriber.crop_params = make_crop_params()
            transcriber.fps = 25.0
            transcriber.device = "cpu"
            transcriber.model = Mock(dtype="float32")
            transcriber.punctuator = Mock()
            transcriber.punctuator.max_len = 128
            transcriber.punctuator.tokenizer.encode.side_effect = lambda t, **kw: list(range(len(t.split()) + 2))
            transcriber.punctuator.format.side_effect = lambda s: s[0].upper() + s[1:] + "."

            lm = make_synthetic_landmarks()
            fake_tracker = Mock()
            fake_tracker.detect.return_value = lm

            chunk_texts = iter(["cześć czy możemy", "możemy przełożyć spotkanie na piątek"])
            transcriber._decode_crops = Mock(side_effect=lambda lip, face, beam=10: next(chunk_texts, ""))

            debug_mp4 = tmp / "debug_crops.mp4"
            with patch.object(vp, "RobustFaceTracker", return_value=fake_tracker):
                result = transcriber.transcribe_video(
                    mp4,
                    chunk_duration=2.5,
                    overlap=0.5,
                    beam=4,
                    use_punctuation=True,
                    debug_video_path=debug_mp4,
                    video_backend="opencv",
                )

            self.assertEqual(len(result.segments), 2)
            self.assertEqual(result.raw_text, "cześć czy możemy przełożyć spotkanie na piątek")
            self.assertEqual(result.text, "Cześć czy możemy przełożyć spotkanie na piątek.")
            self.assertTrue(debug_mp4.is_file())
            self.assertGreater(debug_mp4.stat().st_size, 0)

            exported = vp.export_outputs(result, tmp / "out", "polish_clip")
            self.assertTrue(exported["txt"].is_file())
            self.assertTrue(exported["srt"].is_file())
            self.assertTrue(exported["json"].is_file())

    def test_gradio_demo_and_clickable_segments_html(self):
        demo = app_gradio.create_demo(model_dir=ROOT / ".build/flare-large-pl", device="cpu")
        self.assertIsNotNone(demo)
        html_out = app_gradio.render_clickable_segments_html([
            vp.TranscriptSegment(1.25, 4.5, "Cześć, Łódź <test>!", "cześć łódź"),
        ])
        self.assertIn("00:01.2", html_out)
        self.assertIn("Cześć, Łódź &lt;test&gt;!", html_out)
        self.assertIn("currentTime=sec", html_out)

    def test_colab_notebook_structure(self):
        nb_path = ROOT / "colab_transcribe_pl.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual(nb["metadata"].get("accelerator"), "GPU")
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        joined = "\n".join(code_cells)
        self.assertIn("torch.cuda.is_available()", joined)
        self.assertIn("USE_GOOGLE_DRIVE_CACHE", joined)
        self.assertIn("requirements-colab.txt", joined)
        self.assertIn("wwydmanski/speechless-flare-large-pl", joined)
        self.assertIn("demo.queue().launch(share=True, inline=True", joined)

    @unittest.skipUnless((ROOT / ".build/flare-large-pl/polish.onnx").is_file(), "Requires local flare-large-pl bundle")
    def test_real_polish_punctuation_and_long_text_chunking(self):
        from punctuation import Punctuator

        punct = Punctuator(ROOT / ".build/flare-large-pl")
        short_out = vp.punctuate_polish_text(punct, "cześć czy możemy przełożyć spotkanie na piątek")
        self.assertTrue(short_out[0].isupper())
        self.assertIn("piątek", short_out)
        self.assertTrue(short_out.endswith((".", "?")))

        # Exceed the 128-token ONNX limit deliberately to verify safe chunked punctuation
        repeated = " ".join(["cześć czy możemy przełożyć spotkanie na piątek w łodzi"] * 15)
        long_out = vp.punctuate_polish_text(punct, repeated)
        self.assertTrue(long_out[0].isupper())
        self.assertIn("Łodzi", long_out)
        self.assertNotEqual(long_out, repeated)


if __name__ == "__main__":
    unittest.main()
