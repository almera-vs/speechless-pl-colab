"""Offline Polish lip-reading & video transcription pipeline built on Speechless FLARE Large."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Callable, Iterator, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
ENGINE_DIR = ROOT / "Engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from flanchors import anchors as compute_anchors, mouth_open
from flcrops import CropParams, _transform

SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".mov", ".webm", ".mkv")
DEFAULT_MODEL_DIR = ROOT / ".build" / "flare-large-pl"

ProgressCallback = Callable[[float, str], None]


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    raw_text: str

    def to_dict(self) -> dict:
        return {
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "text": self.text,
            "raw_text": self.raw_text,
        }


@dataclass
class TranscriptionResult:
    segments: list[TranscriptSegment]
    text: str
    raw_text: str
    metadata: dict = field(default_factory=dict)
    debug_video_path: str | None = None

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "raw_text": self.raw_text,
            "segments": [seg.to_dict() for seg in self.segments],
            "metadata": self.metadata,
        }


@dataclass
class FaceTrack:
    start_frame: int
    timestamps: np.ndarray
    lips: np.ndarray
    faces: np.ndarray
    mouth_openings: np.ndarray
    fps: float


class RobustFaceTracker:
    """MediaPipe FaceLandmarker with configurable confidence and largest-face selection."""

    def __init__(
        self,
        model_path: Path | str,
        min_confidence: float = 0.25,
        num_faces: int = 3,
        use_image_mode: bool = False,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Face landmarker model missing: {model_path}")
        self._mp = mp
        self._image_mode = use_image_mode
        conf = float(max(0.05, min(0.95, min_confidence)))
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path.resolve())),
            running_mode=vision.RunningMode.IMAGE if use_image_mode else vision.RunningMode.VIDEO,
            num_faces=max(1, int(num_faces)),
            min_face_detection_confidence=conf,
            min_face_presence_confidence=conf,
            min_tracking_confidence=conf,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, t_ms: int) -> np.ndarray | None:
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self._image_mode:
            res = self._lm.detect(img)
        else:
            t_ms = max(int(t_ms), self._last_ts + 1)
            self._last_ts = t_ms
            res = self._lm.detect_for_video(img, t_ms)
        if not res.face_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        best_lm = None
        best_span = -1.0
        for face in res.face_landmarks:
            pts = np.array([(p.x * w, p.y * h) for p in face], dtype=np.float32)
            span = float(np.linalg.norm(pts[33] - pts[263])) if len(pts) > 263 else 0.0
            if span > best_span:
                best_span = span
                best_lm = pts
        return best_lm

    def close(self) -> None:
        self._lm.close()


def rotate_bgr(frame: np.ndarray, degrees: int) -> np.ndarray:
    d = int(degrees) % 360
    if d == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if d == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if d == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def detect_best_rotation(
    video_path: Path | str,
    landmarks_path: Path | str,
    min_confidence: float = 0.25,
    sample_count: int = 8,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    samples: list[np.ndarray] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 0:
            indices = np.linspace(0, max(0, total - 1), min(sample_count, total), dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok and frame is not None:
                    samples.append(frame)
        else:
            for _ in range(sample_count):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                samples.append(frame)
    finally:
        cap.release()

    if not samples:
        return 0

    probe = RobustFaceTracker(landmarks_path, min_confidence=min_confidence, num_faces=3, use_image_mode=True)
    try:
        if sum(1 for f in samples if probe.detect(f, 0) is not None) > 0:
            return 0
        best_deg, best_hits = 0, 0
        for deg in (90, 270, 180):
            hits = sum(1 for f in samples if probe.detect(rotate_bgr(f, deg), 0) is not None)
            if hits > best_hits:
                best_deg, best_hits = deg, hits
        return best_deg
    finally:
        probe.close()


def load_manifest(model_dir: Path | str) -> dict:
    model_dir = Path(model_dir)
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {model_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("decoder") != "small":
        raise ValueError(f"Unsupported FLARE decoder in manifest: {manifest.get('decoder')!r}")
    return manifest


def load_crop_params(model_dir: Path | str) -> tuple[CropParams, float]:
    manifest = load_manifest(model_dir)
    prep = manifest["preprocess"]
    fps = float(prep.get("fps", 25))
    return CropParams.from_dict(prep), fps


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_bundle(model_dir: Path | str, check_sha256: bool = False) -> dict:
    model_dir = Path(model_dir)
    required = ["manifest.json", "encoder.safetensors", "decoder.safetensors", "landmarks.task"]
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Model bundle in {model_dir} is missing: {', '.join(missing)}")

    manifest = load_manifest(model_dir)
    verified_files: list[str] = []
    if check_sha256:
        digest_file = model_dir / "flare.sha256"
        if not digest_file.is_file():
            raise FileNotFoundError(f"Checksum file flare.sha256 not found in {model_dir}")
        for line in digest_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected, name = line.split()
            fpath = model_dir / name
            if not fpath.is_file():
                raise FileNotFoundError(f"Listed asset missing: {name}")
            actual = _sha256_file(fpath)
            if actual != expected:
                raise ValueError(f"Checksum mismatch for {name}: expected {expected}, got {actual}")
            verified_files.append(name)

    return {
        "model_dir": str(model_dir),
        "name": manifest.get("name", "flare-large-pl"),
        "language": manifest.get("language", "pl"),
        "fps": float(manifest["preprocess"].get("fps", 25)),
        "has_punctuation": (model_dir / "polish.onnx").is_file() and (model_dir / "polish.model").is_file(),
        "verified_files": verified_files,
    }


def resolve_device(device: str = "auto") -> str:
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


def probe_video_info(video_path: Path | str) -> dict:
    video_path = Path(video_path)
    info = {"duration": None, "fps": None, "width": None, "height": None}
    if shutil.which("ffprobe"):
        try:
            proc = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=width,height,r_frame_rate,duration:format=duration",
                    "-of", "json", str(video_path),
                ],
                capture_output=True, text=True, timeout=20, check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                streams = data.get("streams") or []
                if streams:
                    st = streams[0]
                    info["width"] = int(st["width"]) if st.get("width") else None
                    info["height"] = int(st["height"]) if st.get("height") else None
                    rate = st.get("r_frame_rate", "")
                    if "/" in rate:
                        num, den = rate.split("/", 1)
                        if float(den) > 0:
                            info["fps"] = float(num) / float(den)
                    if st.get("duration"):
                        info["duration"] = float(st["duration"])
                fmt = data.get("format") or {}
                if info["duration"] is None and fmt.get("duration"):
                    info["duration"] = float(fmt["duration"])
        except Exception:
            pass

    if info["duration"] is None or info["fps"] is None:
        cap = cv2.VideoCapture(str(video_path))
        try:
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
                count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
                if fps > 0:
                    info["fps"] = info["fps"] or float(fps)
                    if count > 0 and info["duration"] is None:
                        info["duration"] = float(count / fps)
                if info["width"] is None:
                    info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) or None
                if info["height"] is None:
                    info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) or None
        finally:
            cap.release()
    return info


def resample_frame_indices(timestamps: Sequence[float] | np.ndarray, target_fps: float = 25.0) -> np.ndarray:
    ts = np.asarray(timestamps, dtype=np.float64)
    if ts.size == 0:
        return np.empty(0, dtype=np.int64)
    if ts.size == 1:
        return np.array([0], dtype=np.int64)
    dt = 1.0 / float(target_fps)
    grid = np.arange(ts[0], ts[-1] + dt * 0.5, dt)
    midpoints = (ts[1:] + ts[:-1]) * 0.5
    return np.searchsorted(midpoints, grid).astype(np.int64)


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            return bytes(buf[:got])
        view[got:got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def _read_ppm_frame(stream) -> np.ndarray | None:
    tokens: list[bytes] = []
    while len(tokens) < 4:
        b = stream.read(1)
        if not b:
            return None
        if b == b"#":
            stream.readline()
            continue
        if b in b" \t\r\n":
            continue
        tok = bytearray(b)
        while True:
            c = stream.read(1)
            if not c or c in b" \t\r\n":
                break
            tok.extend(c)
        tokens.append(bytes(tok))

    if tokens[0] != b"P6":
        raise ValueError(f"Expected PPM P6 header, got {tokens[0]!r}")
    width, height, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    if maxval != 255 or width <= 0 or height <= 0:
        raise ValueError(f"Unsupported PPM frame format: {width}x{height} maxval={maxval}")
    nbytes = width * height * 3
    raw = _read_exact(stream, nbytes)
    if len(raw) < nbytes:
        return None
    return np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))


def _iter_frames_ffmpeg(
    video_path: Path, target_fps: float, max_height: int | None = 1080
) -> Iterator[tuple[int, float, np.ndarray]]:
    vf_parts = [f"fps={target_fps:g}"]
    if max_height and max_height > 0:
        vf_parts.append(f"scale=-2:'min({int(max_height)},ih)'")
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(video_path),
        "-an", "-vf", ",".join(vf_parts), "-f", "image2pipe", "-vcodec", "ppm", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    idx = 0
    try:
        while True:
            rgb = _read_ppm_frame(proc.stdout)
            if rgb is None:
                break
            yield idx, idx / float(target_fps), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            idx += 1
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait()
        if ret != 0 and idx == 0:
            raise RuntimeError(f"FFmpeg failed to decode {video_path.name}: {stderr_bytes.decode('utf-8', 'replace').strip()}")
    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def _iter_frames_opencv(
    video_path: Path, target_fps: float, max_height: int | None = 1080
) -> Iterator[tuple[int, float, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(src_fps) or src_fps <= 0:
            src_fps = target_fps
        dt = 1.0 / float(target_fps)

        def _maybe_resize(img: np.ndarray) -> np.ndarray:
            if max_height and img.shape[0] > max_height:
                scale = max_height / float(img.shape[0])
                new_w = max(2, int(round(img.shape[1] * scale)) & ~1)
                return cv2.resize(img, (new_w, int(max_height)), interpolation=cv2.INTER_AREA)
            return img

        ok, prev_frame = cap.read()
        if not ok or prev_frame is None:
            return
        prev_frame = _maybe_resize(prev_frame)
        prev_ts = 0.0
        src_idx = 1
        out_idx = 0
        next_t = 0.0
        while True:
            ok, curr_frame = cap.read()
            if not ok or curr_frame is None:
                break
            curr_frame = _maybe_resize(curr_frame)
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            curr_ts = (pos_ms / 1000.0) if (pos_ms and pos_ms > prev_ts * 1000.0 + 0.5) else (src_idx / src_fps)
            src_idx += 1
            midpoint = 0.5 * (prev_ts + curr_ts)
            while next_t < midpoint:
                yield out_idx, out_idx * dt, prev_frame
                out_idx += 1
                next_t = out_idx * dt
            prev_frame = curr_frame
            prev_ts = curr_ts
        while next_t <= prev_ts + dt * 0.5:
            yield out_idx, out_idx * dt, prev_frame
            out_idx += 1
            next_t = out_idx * dt
    finally:
        cap.release()


def iter_resampled_frames(
    video_path: Path | str, target_fps: float = 25.0, backend: str = "auto", max_height: int | None = 1080
) -> Iterator[tuple[int, float, np.ndarray]]:
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if backend == "opencv" or (backend == "auto" and not shutil.which("ffmpeg")):
        yield from _iter_frames_opencv(video_path, target_fps=target_fps, max_height=max_height)
        return
    try:
        yield from _iter_frames_ffmpeg(video_path, target_fps=target_fps, max_height=max_height)
    except Exception:
        if backend == "ffmpeg":
            raise
        yield from _iter_frames_opencv(video_path, target_fps=target_fps, max_height=max_height)


def _crop_pair(gray: np.ndarray, sm_anchors: np.ndarray, p: CropParams) -> tuple[np.ndarray, np.ndarray]:
    canvas, half = p.reference_canvas, p.size // 2
    tf_lip = _transform(sm_anchors, p.lip_reference)
    warped_lip = cv2.warpAffine(
        gray, tf_lip, (canvas, canvas),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    mouth = sm_anchors[3] @ tf_lip[:2, :2].T + tf_lip[:, 2]
    cx = int(round(float(np.clip(mouth[0], half, canvas - half))))
    cy = int(round(float(np.clip(mouth[1], half, canvas - half))))
    lip = warped_lip[cy - half:cy + half, cx - half:cx + half]

    side = p.face_canvas
    scale = side / p.reference_canvas
    ref_face = p.face_reference * scale
    if side == canvas and np.array_equal(p.face_reference, p.lip_reference):
        warped_face = warped_lip
    else:
        tf_face = _transform(sm_anchors, ref_face)
        warped_face = cv2.warpAffine(
            gray, tf_face, (side, side),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
    face = cv2.resize(warped_face, (p.size, p.size), interpolation=cv2.INTER_AREA)
    return lip, face


def _smoothed_anchor_at(all_anchors: Sequence[np.ndarray], i: int, half_window: int, total_len: int) -> np.ndarray:
    m = min(half_window, i, total_len - 1 - i)
    sm = np.mean(all_anchors[i - m:i + m + 1], axis=0)
    return sm + (all_anchors[i].mean(axis=0) - sm.mean(axis=0))


def extract_face_tracks(
    frames_iter: Iterator[tuple[int, float, np.ndarray]],
    detector,
    crop_params: CropParams,
    fps: float = 25.0,
    max_gap_frames: int = 3,
    min_track_frames: int = 8,
    rotation: int = 0,
    progress_cb: ProgressCallback | None = None,
    expected_frames: int | None = None,
) -> tuple[list[FaceTrack], dict]:
    half_win = crop_params.smoothing_window // 2
    tracks: list[FaceTrack] = []
    total_frames = detected_frames = interpolated_frames = 0
    frame_shape = None
    track_start_frame = -1
    grays_buf: deque[tuple[int, np.ndarray]] = deque()
    anchors_list: list[np.ndarray] = []
    timestamps_list: list[float] = []
    mouth_list: list[float] = []
    lips_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    pending_gap: list[tuple[int, float, np.ndarray]] = []

    def _flush_ready(final: bool = False) -> None:
        n = len(anchors_list)
        while grays_buf:
            local_i, gray_img = grays_buf[0]
            if not final and local_i + half_win >= n:
                break
            grays_buf.popleft()
            sm = _smoothed_anchor_at(anchors_list, local_i, half_win, n)
            lip, face = _crop_pair(gray_img, sm, crop_params)
            lips_list.append(lip)
            faces_list.append(face)

    def _finalize_track() -> None:
        nonlocal track_start_frame
        pending_gap.clear()
        if anchors_list:
            _flush_ready(final=True)
            if len(lips_list) >= min_track_frames:
                tracks.append(
                    FaceTrack(
                        start_frame=track_start_frame,
                        timestamps=np.asarray(timestamps_list, dtype=np.float64),
                        lips=np.stack(lips_list, axis=0),
                        faces=np.stack(faces_list, axis=0),
                        mouth_openings=np.asarray(mouth_list, dtype=np.float32),
                        fps=fps,
                    )
                )
        track_start_frame = -1
        grays_buf.clear()
        anchors_list.clear()
        timestamps_list.clear()
        mouth_list.clear()
        lips_list.clear()
        faces_list.clear()

    for frame_idx, ts, frame_bgr in frames_iter:
        if rotation:
            frame_bgr = rotate_bgr(frame_bgr, rotation)
        if frame_shape is None:
            frame_shape = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))
        total_frames += 1
        lm = detector.detect(frame_bgr, int(round(ts * 1000.0)))
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if lm is not None:
            detected_frames += 1
            anc = compute_anchors(lm)
            m_val = mouth_open(lm)
            if not anchors_list:
                pending_gap.clear()
                track_start_frame = frame_idx
            elif pending_gap:
                gap_len = len(pending_gap)
                prev_anc, prev_m = anchors_list[-1], mouth_list[-1]
                for k, (_g_idx, g_ts, g_gray) in enumerate(pending_gap, start=1):
                    alpha = k / float(gap_len + 1)
                    local_i = len(anchors_list)
                    anchors_list.append((prev_anc + (anc - prev_anc) * alpha).astype(np.float32))
                    timestamps_list.append(g_ts)
                    mouth_list.append(float(prev_m + (m_val - prev_m) * alpha))
                    grays_buf.append((local_i, g_gray))
                    interpolated_frames += 1
                pending_gap.clear()
            local_i = len(anchors_list)
            anchors_list.append(anc)
            timestamps_list.append(ts)
            mouth_list.append(m_val)
            grays_buf.append((local_i, gray))
            _flush_ready(final=False)
        else:
            if anchors_list:
                pending_gap.append((frame_idx, ts, gray))
                if len(pending_gap) > max_gap_frames:
                    _finalize_track()

        if progress_cb and expected_frames and expected_frames > 0 and (total_frames % 15 == 0):
            frac = min(1.0, total_frames / float(expected_frames))
            progress_cb(0.05 + 0.45 * frac, f"Tracking face & landmarks ({total_frames}/{expected_frames} frames)...")

    _finalize_track()
    return tracks, {
        "total_frames": total_frames,
        "detected_frames": detected_frames,
        "interpolated_frames": interpolated_frames,
        "tracks": len(tracks),
        "decoded_resolution": f"{frame_shape[0]}x{frame_shape[1]}" if frame_shape else "0x0",
        "rotation_deg": int(rotation),
    }


def plan_track_chunks(
    num_frames: int,
    fps: float = 25.0,
    chunk_duration: float = 8.0,
    overlap: float = 1.0,
    mouth_openings: np.ndarray | None = None,
    smart_split: bool = True,
    min_chunk_seconds: float = 0.6,
    max_chunk_seconds: float = 14.0,
) -> list[tuple[int, int]]:
    if num_frames <= 0:
        return []
    chunk_frames = max(int(round(min_chunk_seconds * fps)), int(round(chunk_duration * fps)))
    max_frames = max(chunk_frames, int(round(max_chunk_seconds * fps)))
    min_frames = max(1, int(round(min_chunk_seconds * fps)))
    overlap_frames = max(0, min(int(round(overlap * fps)), max(0, chunk_frames // 2 - 1)))
    if num_frames <= chunk_frames:
        return [(0, num_frames)]

    energy = None
    if smart_split and mouth_openings is not None and len(mouth_openings) == num_frames:
        diff = np.abs(np.diff(mouth_openings.astype(np.float32), prepend=mouth_openings[0]))
        energy = np.convolve(diff, np.ones(5, dtype=np.float32) / 5.0, mode="same")

    search_radius = min(int(round(1.0 * fps)), max(1, chunk_frames // 4))
    chunks: list[tuple[int, int]] = []
    start = 0
    while start < num_frames:
        remaining = num_frames - start
        if remaining <= chunk_frames:
            if chunks and remaining < min_frames and (num_frames - chunks[-1][0]) <= max_frames:
                chunks[-1] = (chunks[-1][0], num_frames)
            else:
                chunks.append((start, num_frames))
            break
        target_end = start + chunk_frames
        if num_frames - target_end < min_frames and (num_frames - start) <= max_frames:
            chunks.append((start, num_frames))
            break
        split_end = target_end
        if energy is not None:
            lo = max(start + min_frames, target_end - search_radius)
            hi = min(num_frames, target_end + search_radius + 1)
            if hi > lo:
                split_end = lo + int(np.argmin(energy[lo:hi]))
        chunks.append((start, split_end))
        next_start = split_end - overlap_frames
        start = split_end if next_start <= start else next_start
    return chunks


_PUNCT_STRIP_RE = re.compile(r"^[^\w]+|[^\w]+$", re.UNICODE)


def _norm_word(word: str) -> str:
    return _PUNCT_STRIP_RE.sub("", word).lower()


def trim_overlap_words(prev_text: str, curr_text: str, max_overlap_words: int = 6) -> str:
    prev_words, curr_words = prev_text.split(), curr_text.split()
    if not prev_words or not curr_words:
        return curr_text.strip()
    prev_norm = [_norm_word(w) for w in prev_words]
    curr_norm = [_norm_word(w) for w in curr_words]
    for k in range(min(max_overlap_words, len(prev_norm), len(curr_norm)), 0, -1):
        if prev_norm[-k:] == curr_norm[:k]:
            if k == 1 and len(curr_norm[0]) < 2:
                continue
            return " ".join(curr_words[k:]).strip()
    return curr_text.strip()


def punctuate_polish_text(punctuator, text: str) -> str:
    cleaned = " ".join(text.split())
    if not cleaned or punctuator is None:
        return cleaned
    max_len = int(getattr(punctuator, "max_len", 128))
    tokenizer = getattr(punctuator, "tokenizer", None)
    if tokenizer is None:
        return punctuator.format(cleaned)
    ids = tokenizer.encode(cleaned.replace("’", "'").lower(), add_bos=True, add_eos=True)
    if len(ids) <= max_len:
        return punctuator.format(cleaned)
    safe_budget = max(32, max_len - 16)
    out_parts: list[str] = []
    batch: list[str] = []
    for word in cleaned.split(" "):
        candidate = " ".join(batch + [word])
        cand_ids = tokenizer.encode(candidate.replace("’", "'").lower(), add_bos=True, add_eos=True)
        if batch and len(cand_ids) > safe_budget:
            out_parts.append(punctuator.format(" ".join(batch)))
            batch = [word]
        else:
            batch.append(word)
    if batch:
        out_parts.append(punctuator.format(" ".join(batch)))
    return " ".join(p for p in out_parts if p).strip()


def write_debug_crop_video(tracks: Sequence[FaceTrack], out_path: Path | str, fps: float = 25.0) -> str | None:
    if not tracks:
        return None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames_bgr: list[np.ndarray] = []
    for tr in tracks:
        for i in range(len(tr.lips)):
            bgr = cv2.cvtColor(np.hstack([tr.lips[i], tr.faces[i]]), cv2.COLOR_GRAY2BGR)
            cv2.line(bgr, (96, 0), (96, 95), (80, 220, 80), 1)
            frames_bgr.append(bgr)
    if not frames_bgr:
        return None
    h, w = frames_bgr[0].shape[:2]
    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
            "-movflags", "+faststart", str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for f in frames_bgr:
                proc.stdin.write(f.tobytes())
            proc.stdin.close()
            if proc.wait() == 0 and out_path.is_file():
                return str(out_path)
        except Exception:
            if proc.poll() is None:
                proc.kill()
        finally:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            if proc.stderr and not proc.stderr.closed:
                proc.stderr.close()
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    try:
        for f in frames_bgr:
            writer.write(f)
    finally:
        writer.release()
    return str(out_path) if out_path.is_file() else None


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_srt(segments: Sequence[TranscriptSegment]) -> str:
    blocks: list[str] = []
    idx = 1
    for seg in segments:
        txt = seg.text.strip()
        if not txt:
            continue
        blocks.append(f"{idx}\n{format_srt_timestamp(seg.start)} --> {format_srt_timestamp(max(seg.end, seg.start + 0.04))}\n{txt}\n")
        idx += 1
    return "\n".join(blocks)


def format_txt(result: TranscriptionResult) -> str:
    return (result.text.strip() + "\n") if result.text.strip() else ""


def format_json(result: TranscriptionResult) -> str:
    return json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n"


def export_outputs(result: TranscriptionResult, out_dir: Path | str, stem: str) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"txt": out_dir / f"{stem}.txt", "srt": out_dir / f"{stem}.srt", "json": out_dir / f"{stem}.json"}
    paths["txt"].write_text(format_txt(result), encoding="utf-8")
    paths["srt"].write_text(format_srt(result.segments), encoding="utf-8")
    paths["json"].write_text(format_json(result), encoding="utf-8")
    return paths


class FlareVideoTranscriber:
    def __init__(
        self,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        device: str = "auto",
        load_punctuator: bool = True,
        verify_checksums: bool = False,
    ) -> None:
        import flare
        from punctuation import Punctuator

        self.model_dir = Path(model_dir)
        self.bundle_info = verify_model_bundle(self.model_dir, check_sha256=verify_checksums)
        self.crop_params, self.fps = load_crop_params(self.model_dir)
        self.device = resolve_device(device)
        self.model = flare.load(self.model_dir, device=self.device)
        self.punctuator = Punctuator(self.model_dir) if (load_punctuator and self.bundle_info["has_punctuation"]) else None

    def _decode_crops(self, lip: np.ndarray, face: np.ndarray, beam: int = 10) -> str:
        import torch
        from fast_beam import decode as fast_decode
        from flare.small_decoder import detokenise

        with torch.inference_mode():
            enc = self.model.encode(lip, face)
            if not torch.isfinite(enc).all():
                raise ArithmeticError("Non-finite visual encoder output")
            try:
                return fast_decode(self.model, enc, lambda: False, beam=beam)
            except Exception:
                ids = self.model.decoder.beam_search(enc, beam=beam, max_len=min(110, enc.shape[1] // 3 + 8))
                return detokenise(ids, self.model.symbols)

    def transcribe_video(
        self,
        video_path: Path | str,
        *,
        chunk_duration: float = 8.0,
        overlap: float = 1.0,
        beam: int = 10,
        use_punctuation: bool = True,
        smart_split: bool = True,
        max_gap_frames: int = 3,
        min_track_frames: int = 8,
        min_face_confidence: float = 0.25,
        rotation: int | str = "auto",
        video_backend: str = "auto",
        debug_video_path: Path | str | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> TranscriptionResult:
        t0 = time.monotonic()
        video_path = Path(video_path)
        landmarks_path = self.model_dir / "landmarks.task"
        if progress_cb:
            progress_cb(0.02, f"Probing video ({video_path.name})...")
        vinfo = probe_video_info(video_path)
        expected_frames = int(round(vinfo["duration"] * self.fps)) if vinfo.get("duration") else None

        if rotation == "auto":
            rot_deg = detect_best_rotation(video_path, landmarks_path, min_confidence=min_face_confidence)
        else:
            rot_deg = int(rotation) % 360

        if progress_cb:
            rot_msg = f" (auto-rotated {rot_deg}°)" if rot_deg else ""
            progress_cb(0.05, f"Extracting {self.fps:g} fps frames & tracking face landmarks{rot_msg}...")

        tracker = RobustFaceTracker(landmarks_path, min_confidence=min_face_confidence, num_faces=3, use_image_mode=False)
        try:
            tracks, track_stats = extract_face_tracks(
                iter_resampled_frames(video_path, target_fps=self.fps, backend=video_backend),
                tracker, self.crop_params, fps=self.fps,
                max_gap_frames=max_gap_frames, min_track_frames=min_track_frames,
                rotation=rot_deg, progress_cb=progress_cb, expected_frames=expected_frames,
            )
        finally:
            tracker.close()

        if track_stats["detected_frames"] == 0 and track_stats["total_frames"] > 0:
            if progress_cb:
                progress_cb(0.40, "No faces in VIDEO mode; retrying per-frame IMAGE detection...")
            img_tracker = RobustFaceTracker(
                landmarks_path, min_confidence=min(0.15, min_face_confidence), num_faces=3, use_image_mode=True
            )
            try:
                tracks, track_stats = extract_face_tracks(
                    iter_resampled_frames(video_path, target_fps=self.fps, backend=video_backend),
                    img_tracker, self.crop_params, fps=self.fps,
                    max_gap_frames=max_gap_frames, min_track_frames=min_track_frames,
                    rotation=rot_deg, progress_cb=progress_cb, expected_frames=expected_frames,
                )
            finally:
                img_tracker.close()

        debug_out = None
        if debug_video_path is not None and tracks:
            if progress_cb:
                progress_cb(0.52, "Rendering debug mouth-crop preview...")
            debug_out = write_debug_crop_video(tracks, debug_video_path, fps=self.fps)

        planned_chunks: list[tuple[FaceTrack, int, int, bool]] = []
        for tr in tracks:
            windows = plan_track_chunks(
                len(tr.lips), fps=self.fps, chunk_duration=chunk_duration, overlap=overlap,
                mouth_openings=tr.mouth_openings, smart_split=smart_split,
            )
            for idx_w, (c_start, c_end) in enumerate(windows):
                planned_chunks.append((tr, c_start, c_end, idx_w > 0 and c_start < windows[idx_w - 1][1]))

        segments: list[TranscriptSegment] = []
        raw_pieces: list[str] = []
        total_chunks = len(planned_chunks)
        for idx_c, (tr, c_start, c_end, overlaps_prev) in enumerate(planned_chunks, start=1):
            if progress_cb:
                progress_cb(0.55 + 0.35 * (idx_c / max(1, total_chunks)), f"Decoding chunk {idx_c}/{total_chunks} (beam={beam})...")
            raw_chunk = self._decode_crops(tr.lips[c_start:c_end], tr.faces[c_start:c_end], beam=beam).strip()
            if not raw_chunk:
                continue
            deduped = trim_overlap_words(raw_pieces[-1], raw_chunk) if (overlaps_prev and raw_pieces) else raw_chunk
            if not deduped:
                continue
            raw_pieces.append(deduped)
            segments.append(TranscriptSegment(
                start=float(tr.timestamps[c_start]),
                end=float(tr.timestamps[c_end - 1]) + (1.0 / self.fps),
                text=deduped, raw_text=deduped,
            ))

        combined_raw = " ".join(raw_pieces).strip()
        punct = self.punctuator if use_punctuation else None
        if punct is not None and combined_raw:
            if progress_cb:
                progress_cb(0.92, "Restoring Polish punctuation & capitalization...")
            for seg in segments:
                seg.text = punctuate_polish_text(punct, seg.raw_text)
            combined_text = punctuate_polish_text(punct, combined_raw)
        else:
            combined_text = combined_raw

        elapsed = round(time.monotonic() - t0, 2)
        if progress_cb:
            progress_cb(1.0, f"Done in {elapsed:.1f}s ({len(segments)} segments).")
        return TranscriptionResult(
            segments=segments, text=combined_text, raw_text=combined_raw,
            metadata={
                "video": video_path.name,
                "duration_sec": round(vinfo["duration"], 3) if vinfo.get("duration") else round(track_stats["total_frames"] / self.fps, 3),
                "target_fps": self.fps, "device": self.device,
                "dtype": str(self.model.dtype).replace("torch.", ""),
                "model_name": self.bundle_info["name"], "language": self.bundle_info["language"],
                "beam": int(beam), "chunk_duration": float(chunk_duration), "overlap": float(overlap),
                "min_face_confidence": float(min_face_confidence),
                "punctuation_enabled": bool(punct is not None), "elapsed_sec": elapsed,
                **track_stats, "chunks_decoded": total_chunks,
            },
            debug_video_path=debug_out,
        )

    def close(self) -> None:
        self.model.close()
