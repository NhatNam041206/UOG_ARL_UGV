"""Unit tests for P2.3 inventory stats, agreement, and P2.4 frame sampler & pHash dedup."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from leafbot.data.dedup import compute_phash, group_near_duplicates, hamming_distance
from leafbot.data.sample_frames import sample_recording_frames, sample_video_frames
from leafbot.data.stats import (
    compute_dataset_stats,
    compute_inter_annotator_f1,
    discover_coco_datasets,
    write_inventory,
)
from leafbot.sources.recorder import record_source
from leafbot.sources.video import VideoSource, VideoSourceConfig
from leafbot.testing.synth import (
    generate_synthetic_dataset,
    generate_synthetic_frame,
    generate_synthetic_video,
)


def test_dataset_stats_and_inventory_generation(tmp_path: Path) -> None:
    """`write_inventory` recounts images, boxes, masks, sizes, and writes primary + doc copy."""
    synth = generate_synthetic_dataset(tmp_path / "synth", seed=7, num_train=4, num_val=2)
    # Add an extra COCO file with an empty image, a mask, and an ignore annotation
    custom_coco = {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 640, "height": 480},
            {"id": 2, "file_name": "b.jpg", "width": 640, "height": 480},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 20, 20],
                "area": 400,
                "segmentation": [[10, 10, 30, 10, 30, 30, 10, 30]],
                "ignore": 0,
                "truncated": True,
                "attributes": {"original_class": "field_leaf"},
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 1,
                "bbox": [100, 100, 120, 120],
                "area": 14400,
                "ignore": 1,
                "truncated": False,
                "attributes": {"original_class": "tiny_ignore"},
            },
        ],
        "categories": [{"id": 1, "name": "leaf", "supercategory": "plant"}],
    }
    custom_path = tmp_path / "custom" / "annotations" / "coco_all.json"
    custom_path.parent.mkdir(parents=True)
    custom_path.write_text(json.dumps(custom_coco), encoding="utf-8")

    st = compute_dataset_stats("custom", custom_path)
    assert st.num_images == 2
    assert st.num_annotated_images == 1
    assert st.num_empty_images == 1
    assert st.num_boxes == 2
    assert st.num_masks == 1
    assert st.num_ignore == 1
    assert st.num_truncated == 1
    assert st.size_buckets["small"] == 1
    assert st.size_buckets["large"] == 1
    assert st.resolutions == {"640x480": 2}

    discovered = discover_coco_datasets(tmp_path)
    assert len(discovered) >= 2

    artifact_root = tmp_path / "drive"
    doc_copy = tmp_path / "docs_copy" / "DATA_INVENTORY.md"
    json_out = tmp_path / "stats.json"
    stats_list, inv_path = write_inventory(
        {"synth_train": synth.coco_train, "custom": custom_path},
        artifact_root=artifact_root,
        doc_copy_path=doc_copy,
        json_out_path=json_out,
    )
    assert len(stats_list) == 2
    assert inv_path == artifact_root / "data" / "INVENTORY.md"
    assert inv_path.is_file()
    assert doc_copy.is_file()
    assert inv_path.read_text(encoding="utf-8") == doc_copy.read_text(encoding="utf-8")
    assert "| custom |" in inv_path.read_text(encoding="utf-8")
    assert json_out.is_file()


def test_inter_annotator_f1_agreement() -> None:
    """Inter-annotator box F1 matches identical boxes at 1.0 and reflects missed boxes."""
    coco_a = {
        "images": [{"id": 1, "file_name": "img1.jpg", "width": 640, "height": 480}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [50, 50, 100, 80], "ignore": 0},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [250, 100, 90, 90], "ignore": 0},
        ],
        "categories": [{"id": 1, "name": "leaf"}],
    }
    coco_b_same = {
        "images": [{"id": 1, "file_name": "img1.jpg", "width": 640, "height": 480}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [52, 51, 98, 79], "ignore": 0},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [250, 100, 90, 90], "ignore": 0},
        ],
        "categories": [{"id": 1, "name": "leaf"}],
    }
    res_same = compute_inter_annotator_f1(coco_a, coco_b_same, iou_threshold=0.5)
    assert res_same["f1"] == 1.0

    coco_b_half = {
        "images": [{"id": 1, "file_name": "img1.jpg", "width": 640, "height": 480}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [50, 50, 100, 80], "ignore": 0},
        ],
        "categories": [{"id": 1, "name": "leaf"}],
    }
    res_half = compute_inter_annotator_f1(coco_a, coco_b_half, iou_threshold=0.5)
    assert abs(res_half["f1"] - 0.6667) < 1e-3


def test_sample_video_and_recording_frames(tmp_path: Path) -> None:
    """`sample_video_frames` and `sample_recording_frames` extract at target FPS + `frames.csv`."""
    clip = generate_synthetic_video(tmp_path / "clip.mp4", seed=12, num_frames=30, fps=10.0)
    sampled_vid = sample_video_frames(clip, tmp_path / "vid_out", target_fps=2.0, session_id="s01")
    # 3 seconds @ 2 FPS -> 6 frames (t = 0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
    assert len(sampled_vid.frames) == 6
    assert sampled_vid.index_csv.is_file()
    assert all(f.path.is_file() for f in sampled_vid.frames)

    # Record 20 frames from video and sample from recording
    rec_dir = tmp_path / "recordings" / "s02"
    record_source(VideoSource(VideoSourceConfig(path=str(clip), max_frames=20)), rec_dir)
    sampled_rec = sample_recording_frames(rec_dir, tmp_path / "rec_out", target_fps=2.0)
    # 2 seconds (t=0.0..1.9) @ 2 FPS -> 4 frames
    assert len(sampled_rec.frames) == 4
    assert sampled_rec.index_csv.is_file()


def test_dedup_groups_duplicates_and_keeps_distinct(tmp_path: Path) -> None:
    """P2.4 Done when: duplicated and near-duplicate frames are grouped (Hamming <= 6)."""
    img_dir = tmp_path / "frames"
    img_dir.mkdir()
    rng = np.random.default_rng(77)

    # Scene A + exact copy + slight JPEG/brightness jitter copy
    scene_a, _ = generate_synthetic_frame(rng, width=320, height=240, num_leaves=4)
    a_exact = scene_a.copy()
    a_near = np.clip(scene_a.astype(np.float32) * 1.03 + 2.0, 0, 255).astype(np.uint8)

    # Scene B: totally distinct synthetic layout with bright top-left block vs dark bottom-right
    scene_b = np.zeros((240, 320, 3), dtype=np.uint8)
    scene_b[:120, :160] = (20, 210, 40)
    scene_b[120:, 160:] = (200, 40, 30)

    p_a1 = img_dir / "a1.jpg"
    p_a2 = img_dir / "a2.jpg"
    p_a3 = img_dir / "a3.jpg"
    p_b1 = img_dir / "b1.jpg"
    cv2.imwrite(str(p_a1), scene_a, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    cv2.imwrite(str(p_a2), a_exact, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    cv2.imwrite(str(p_a3), a_near, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    cv2.imwrite(str(p_b1), scene_b, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    assert hamming_distance(compute_phash(p_a1), compute_phash(p_a2)) <= 6
    assert hamming_distance(compute_phash(p_a1), compute_phash(p_a3)) <= 6
    assert hamming_distance(compute_phash(p_a1), compute_phash(p_b1)) > 6

    res = group_near_duplicates(
        img_dir,
        max_hamming=6,
        keep="sharpest",
        out_csv=tmp_path / "dedup_groups.csv",
        out_json=tmp_path / "dedup_summary.json",
    )
    assert len(res.groups) == 2
    assert len(res.kept) == 2
    assert len(res.dropped) == 2
    assert res.csv_path is not None and res.csv_path.is_file()

    # All three A variants share one group; B is in its own singleton group
    group_sets = [set(members) for members in res.groups.values()]
    assert {"a1.jpg", "a2.jpg", "a3.jpg"} in group_sets
    assert {"b1.jpg"} in group_sets
