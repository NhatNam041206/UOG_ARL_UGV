"""PersonSuppressor: use a small COCO person detector to reject or trim leaf boxes (default off).

The person detector (any COCO-pretrained YOLO exported to ONNX, for example yolo11n) runs every
`every_n` frames, and only on frames that look suspicious (a large box or a skin-coloured box)
unless `trigger="always"`. Results are carried between runs for at most `max_stale` frames.

Rules per accepted leaf box `L` and person box `P`, with `cover = area(L and P) / area(L)`:

- `cover >= reject_cover` and the box is not clearly green: reject with reason `PERSON`.
- `P` lies at least `contain_person_frac` inside `L`, `L` is larger than `P` (the box extends
  beyond the person) and `cover >= shrink_cover`: cut the person away, keeping the largest
  rectangle of `L` minus `P` (when it keeps at least `min_keep_frac` of `L`). A foliage-blob
  refinement can follow. A partial overlap (a leaf in front of a person's box edge) is left
  alone, because the person box is a loose rectangle.

No training happens here: the detector weights are used as downloaded and exported.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from leafbot.confidence.foliage_map import foliage_masks, skin_fraction
from leafbot.core.config import PersonSuppressorConfig
from leafbot.core.registry import POST_STAGES
from leafbot.core.types import Detection, Frame
from leafbot.detectors.onnx_det import letterbox, nms_numpy

Box = tuple[float, float, float, float]


def _area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a: Box, b: Box) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def cut_person(leaf: Box, person: Box, image: np.ndarray | None = None) -> Box | None:
    """Rectangle of `leaf` that does not overlap `person`.

    With an image the candidate (left, right, above, below the person) holding the most strong
    green pixels wins, so a leaf beside a person is kept rather than empty background; without an
    image, or without green anywhere, the largest rectangle wins.
    """
    cands: list[Box] = [
        (leaf[0], leaf[1], min(leaf[2], person[0]), leaf[3]),  # left of person
        (max(leaf[0], person[2]), leaf[1], leaf[2], leaf[3]),  # right of person
        (leaf[0], leaf[1], leaf[2], min(leaf[3], person[1])),  # above person
        (leaf[0], max(leaf[1], person[3]), leaf[2], leaf[3]),  # below person
    ]
    cands = [c for c in cands if c[2] - c[0] >= 2.0 and c[3] - c[1] >= 2.0]
    if not cands:
        return None
    if image is not None:
        ih, iw = image.shape[:2]
        best_c: Box | None = None
        best_g = 0.0
        for c in cands:
            x1, y1 = int(max(0, c[0])), int(max(0, c[1]))
            x2, y2 = min(iw, max(int(c[2]), x1 + 2)), min(ih, max(int(c[3]), y1 + 2))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            tile = cv2.resize(image[y1:y2, x1:x2], (48, 48), interpolation=cv2.INTER_AREA)
            core, _ = foliage_masks(tile)
            g = float(np.mean(core)) * _area(c)
            if g > best_g:
                best_c, best_g = c, g
        if best_c is not None:
            return best_c
    return max(cands, key=_area)


@POST_STAGES.register("person_suppressor", config_model=PersonSuppressorConfig)
class PersonSuppressor:
    """Reject or trim leaf boxes that overlap a detected person."""

    name = "person_suppressor"
    config_model = PersonSuppressorConfig

    def __init__(self, cfg: PersonSuppressorConfig) -> None:
        self.cfg = cfg
        self._session: Any = None
        self._input_name = ""
        self._step = 0
        self._persons: list[tuple[float, float, float, float, float]] = []
        self._stale = 10**9
        self.runs = 0
        if cfg.enabled:
            self._load()

    def _load(self) -> None:
        import onnxruntime as ort

        if not self.cfg.weights:
            raise ValueError("person.weights is required when person.enabled is true.")
        path = Path(self.cfg.weights)
        if not path.is_file():
            raise FileNotFoundError(f"Person detector weights not found: {path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(self.cfg.intra_threads)
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name

    def reset(self) -> None:
        self._step = 0
        self._persons = []
        self._stale = 10**9

    def detect_persons(self, image: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        """Run the person detector now; returns `(x1, y1, x2, y2, score)` rows."""
        if self._session is None:
            self._load()
        h, w = image.shape[:2]
        blob, scale, left, top = letterbox(image, int(self.cfg.imgsz))
        raw = self._session.run(None, {self._input_name: blob})[0]
        arr = np.asarray(raw)[0]
        if arr.ndim == 2 and arr.shape[-1] == 6:  # end-to-end rows: x1,y1,x2,y2,score,cls
            sel = (arr[:, 5] == 0) & (arr[:, 4] >= float(self.cfg.conf))
            rows = arr[sel]
            boxes = rows[:, :4]
            scores = rows[:, 4]
        else:  # (84, N): cx, cy, w, h, 80 class scores
            if arr.shape[0] < arr.shape[1]:
                arr = arr.T  # (N, 84)
            scores_all = arr[:, 4]
            sel = scores_all >= float(self.cfg.conf)
            rows = arr[sel]
            scores = rows[:, 4]
            cx, cy, bw, bh = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
            boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
            keep = nms_numpy(boxes, scores, 0.5)
            boxes, scores = boxes[keep], scores[keep]
        out: list[tuple[float, float, float, float, float]] = []
        for b, s in zip(boxes, scores, strict=True):
            x1 = float(np.clip((b[0] - left) / scale, 0, w))
            y1 = float(np.clip((b[1] - top) / scale, 0, h))
            x2 = float(np.clip((b[2] - left) / scale, 0, w))
            y2 = float(np.clip((b[3] - top) / scale, 0, h))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                out.append((x1, y1, x2, y2, float(s)))
        self.runs += 1
        return out

    def _suspicious(self, image: np.ndarray, boxes: list[Box]) -> bool:
        ih, iw = image.shape[:2]
        for b in boxes:
            if _area(b) / float(max(1, ih * iw)) >= float(self.cfg.large_box_ratio):
                return True
            x1, y1, x2, y2 = (int(max(0, v)) for v in b)
            x2, y2 = min(iw, max(x2, x1 + 2)), min(ih, max(y2, y1 + 2))
            tile = cv2.resize(image[y1:y2, x1:x2], (32, 32), interpolation=cv2.INTER_AREA)
            if skin_fraction(tile) >= float(self.cfg.skin_frac_trigger):
                return True
        return False

    def _green_core_frac(self, image: np.ndarray, box: Box) -> float:
        ih, iw = image.shape[:2]
        x1, y1 = int(max(0, box[0])), int(max(0, box[1]))
        x2, y2 = min(iw, max(int(box[2]), x1 + 2)), min(ih, max(int(box[3]), y1 + 2))
        tile = cv2.resize(image[y1:y2, x1:x2], (48, 48), interpolation=cv2.INTER_AREA)
        core, _ = foliage_masks(tile)
        return float(np.mean(core))

    def apply_rules(
        self, detections: list[Detection], image: np.ndarray, persons: list[Box]
    ) -> list[dict[str, Any]]:
        """Apply the PERSON rules to accepted boxes in place; returns diagnostics."""
        cfg = self.cfg
        diag: list[dict[str, Any]] = []
        for idx, det in enumerate(detections):
            if det.status != "accepted":
                continue
            for person in persons:
                leaf = det.box_xyxy
                a_leaf = _area(leaf)
                if a_leaf <= 0.0:
                    break
                inter = _inter(leaf, person)
                cover = inter / a_leaf
                if cover < float(cfg.shrink_cover):
                    continue
                a_person = max(1e-6, _area(person))
                extends_beyond = a_leaf > 1.1 * a_person
                contains = inter / a_person >= float(cfg.contain_person_frac)
                if extends_beyond and contains:
                    cut = cut_person(leaf, person, image)
                    if cut is not None and _area(cut) >= float(cfg.min_keep_frac) * a_leaf:
                        det.box_xyxy = cut
                        diag.append({"index": idx, "action": "cut", "cover": round(cover, 3)})
                        continue
                if cover >= float(cfg.reject_cover):
                    if self._green_core_frac(image, leaf) < float(cfg.green_keep_frac):
                        det.status = "rejected"
                        det.reject_reason = "PERSON"
                        diag.append({"index": idx, "action": "reject", "cover": round(cover, 3)})
                        break
        return diag

    def evaluate(self, detections: list[Detection], frame: Frame) -> list[Detection]:
        """Apply the person rules to accepted boxes (no-op when disabled)."""
        if not self.cfg.enabled or frame.image.size == 0:
            return detections
        cfg = self.cfg
        accepted = [d.box_xyxy for d in detections if d.status == "accepted"]
        due = self._step % int(cfg.every_n) == 0
        self._step += 1
        ran = False
        if accepted and due:
            if cfg.trigger == "always" or self._suspicious(frame.image, accepted):
                self._persons = self.detect_persons(frame.image)
                self._stale = 0
                ran = True
        if not ran:
            self._stale += 1
        persons: list[Box] = (
            [p[:4] for p in self._persons] if self._stale <= int(cfg.max_stale) else []
        )
        diag = self.apply_rules(detections, frame.image, persons) if persons else []
        frame.meta["persons"] = [list(p) for p in persons]
        frame.meta["person_diag"] = diag
        return detections
