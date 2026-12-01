"""Unit tests for P1.2 frame sources and P1.3 recorder/replay round-trip."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from leafbot.sources.camera import (
    CameraSource,
    CameraSourceConfig,
    apply_orientation,
    resolve_camera_config,
)
from leafbot.sources.folder import FolderSource, FolderSourceConfig
from leafbot.sources.image import ImageSource, ImageSourceConfig
from leafbot.sources.recorder import record_source
from leafbot.sources.replay import ReplaySource, ReplaySourceConfig
from leafbot.sources.video import VideoSource, VideoSourceConfig
from leafbot.testing.synth import generate_synthetic_frame, generate_synthetic_video

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_video_source_10_frames_preserves_fps_and_timestamps(tmp_path: Path) -> None:
    """P1.2 Done when: generated 10-frame video preserves frame count, FPS, and timestamps."""
    video_path = generate_synthetic_video(
        tmp_path / "ten_frames.mp4", seed=10, num_frames=10, fps=20.0, width=320, height=240
    )
    src = VideoSource(
        VideoSourceConfig(path=str(video_path), session_id="s_vid", camera_id="c_vid")
    )
    frames = list(src)

    assert len(frames) == 10
    assert src.fps == pytest.approx(20.0, rel=0.05)
    assert [f.frame_id for f in frames] == list(range(10))
    for idx, frame in enumerate(frames):
        assert frame.image.shape == (240, 320, 3)
        assert frame.image.dtype == np.uint8
        assert frame.timestamp == pytest.approx(idx / src.fps, abs=1e-6)
        assert frame.session_id == "s_vid"
        assert frame.camera_id == "c_vid"


def test_folder_source_3_images_sorted_and_glob(tmp_path: Path) -> None:
    """P1.2 Done when: 3-image folder yields sorted frames matching glob."""
    rng = np.random.default_rng(123)
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for name in ("b_02.png", "a_01.png", "c_03.png"):
        img, _ = generate_synthetic_frame(rng, width=160, height=120, num_leaves=2)
        cv2.imwrite(str(img_dir / name), img)
    # Non-matching file should be ignored by glob
    (img_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    src = FolderSource(
        FolderSourceConfig(
            path=str(img_dir),
            glob="*.png",
            fps=5.0,
            session_id="s_dir",
            camera_id="c_dir",
        )
    )
    frames = list(src)
    assert len(frames) == 3
    names = [Path(f.meta["source_path"]).name for f in frames]
    assert names == ["a_01.png", "b_02.png", "c_03.png"]
    assert [f.frame_id for f in frames] == [0, 1, 2]
    assert [f.timestamp for f in frames] == pytest.approx([0.0, 0.2, 0.4])


def test_image_source_single_frame(tmp_path: Path) -> None:
    """ImageSource yields one frame with configured metadata."""
    rng = np.random.default_rng(5)
    img, _ = generate_synthetic_frame(rng, width=320, height=240, num_leaves=1)
    img_path = tmp_path / "single.png"
    cv2.imwrite(str(img_path), img)

    src = ImageSource(
        ImageSourceConfig(path=str(img_path), session_id="s_img", camera_id="c_img", timestamp=12.5)
    )
    frames = list(src)
    assert len(frames) == 1
    assert frames[0].frame_id == 0
    assert frames[0].timestamp == 12.5
    assert frames[0].session_id == "s_img"
    assert frames[0].camera_id == "c_img"
    assert np.array_equal(frames[0].image, img)


def test_camera_orientation_and_yaml_config() -> None:
    """Camera orientation helper and `configs/cameras/default.yaml` loading are deterministic."""
    img = np.zeros((4, 6, 3), dtype=np.uint8)
    img[0, 0] = [10, 20, 30]  # top-left marker

    flipped_h = apply_orientation(img, flip_h=True)
    assert list(flipped_h[0, -1]) == [10, 20, 30]

    flipped_v = apply_orientation(img, flip_v=True)
    assert list(flipped_v[-1, 0]) == [10, 20, 30]

    rot90 = apply_orientation(img, rotate=90)
    assert rot90.shape == (6, 4, 3)
    assert list(rot90[0, -1]) == [10, 20, 30]

    cfg = resolve_camera_config(
        CameraSourceConfig(camera_config=str(REPO_ROOT / "configs" / "cameras" / "default.yaml"))
    )
    assert cfg.width == 640
    assert cfg.height == 480
    assert cfg.camera_id == "cam0"


def test_camera_source_with_mocked_capture() -> None:
    """CameraSource requests 640x480 and yields oriented frames (mocked VideoCapture)."""
    dummy_frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.side_effect = [(True, dummy_frame), (True, dummy_frame), (False, None)]

    with patch("leafbot.sources.camera.cv2.VideoCapture", return_value=mock_cap):
        src = CameraSource(CameraSourceConfig(device=0, flip_h=True, max_frames=2))
        frames = list(src)

    assert len(frames) == 2
    assert [f.frame_id for f in frames] == [0, 1]
    mock_cap.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 640.0)
    mock_cap.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 480.0)
    mock_cap.release.assert_called()


def test_recorder_and_replay_round_trip(tmp_path: Path) -> None:
    """P1.3: recording then replaying gives identical frame IDs, timestamps, and images."""
    video_path = generate_synthetic_video(
        tmp_path / "source.mp4", seed=99, num_frames=6, fps=12.0, width=320, height=240
    )
    orig_frames = list(
        VideoSource(VideoSourceConfig(path=str(video_path), session_id="s01", camera_id="cam0"))
    )

    rec_dir = tmp_path / "recordings" / "s01"
    record_source(orig_frames, rec_dir, jpeg_quality=100)

    assert (rec_dir / "index.csv").is_file()
    assert len(list(rec_dir.glob("*.jpg"))) == 6

    replayed = list(ReplaySource(ReplaySourceConfig(path=str(rec_dir))))
    assert len(replayed) == len(orig_frames)
    for orig, rep in zip(orig_frames, replayed, strict=True):
        assert rep.frame_id == orig.frame_id
        assert rep.timestamp == orig.timestamp
        assert rep.session_id == orig.session_id
        assert rep.camera_id == orig.camera_id
        assert rep.image.shape == orig.image.shape
        assert rep.image.dtype == orig.image.dtype
        # JPEG compression preserves image content closely (mean abs diff < 2 intensity levels)
        mae = float(np.mean(np.abs(rep.image.astype(np.float32) - orig.image.astype(np.float32))))
        assert mae < 2.0
