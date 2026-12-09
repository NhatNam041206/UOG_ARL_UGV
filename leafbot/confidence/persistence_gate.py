"""PersistenceGate: temporal IoU confirmation of leaf boxes (guard v2, default off).

A box is confirmed only when its track (matched by IoU between consecutive processed frames)
has at least `k` hits inside the last `n` processed frames and its score reached `enter_score`
once. After that, later frames keep counting as hits while the score stays at or above
`stay_score` (score hysteresis). A confirmed track survives `grace` missed frames, so a real
leaf does not blink.

Time base: one processed frame is one step. The gate never reads wall time and never relies on
`frame_id` arithmetic. A frame that the realtime queue dropped is simply not seen, so it
neither counts as a hit nor as a miss; IoU matching (not frame numbers) bridges the movement
between the two frames that were seen. Change of `Frame.session_id` resets the gate.

The gate is independent of the tracker plugin (it works with `bytetrack`, `iou` and `none`).
It also looks at boxes the confidence stage rejected as `LOW_SCORE`: they still feed the
hysteresis (score >= stay) and, with `rescue_low_score`, are shown when their track is confirmed.
Boxes rejected for any other reason (guard, frame gates, PERSON) are never touched.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from leafbot.core.config import PersistenceGateConfig
from leafbot.core.registry import POST_STAGES
from leafbot.core.types import Detection, Frame
from leafbot.tracking.iou_tracker import greedy_iou_match


@dataclass
class _GateTrack:
    gid: int
    box: tuple[float, float, float, float]
    window: int
    hits: deque[bool] = field(default_factory=deque)
    scores: deque[float] = field(default_factory=deque)
    entered: bool = False
    confirmed: bool = False
    misses: int = 0
    last_score: float = 0.0
    age: int = 0

    def __post_init__(self) -> None:
        self.hits = deque(maxlen=max(1, self.window))
        self.scores = deque(maxlen=max(1, self.window))

    def recent_hits(self) -> int:
        return sum(1 for h in self.hits if h)

    def mean_score(self) -> float:
        return float(sum(self.scores) / len(self.scores)) if self.scores else 0.0


def _score_of(det: Detection) -> float:
    raw = det.score_cal if det.score_cal is not None else det.score_raw
    return float(min(1.0, max(0.0, float(raw))))


def _eligible(det: Detection) -> bool:
    if det.status in ("accepted", "uncertain"):
        return True
    return det.status == "rejected" and det.reject_reason == "LOW_SCORE"


@POST_STAGES.register("persistence", config_model=PersistenceGateConfig)
class PersistenceGate:
    """Confirm a box only after it stays on the same object for k of the last n frames."""

    name = "persistence"
    config_model = PersistenceGateConfig

    def __init__(self, cfg: PersistenceGateConfig) -> None:
        self.cfg = cfg
        self._tracks: dict[int, _GateTrack] = {}
        self._next_id = 1
        self._session: str | None = None

    def reset(self) -> None:
        """Forget every track (new clip or new session)."""
        self._tracks.clear()
        self._next_id = 1
        self._session = None

    def evaluate(self, detections: list[Detection], frame: Frame) -> list[Detection]:
        """Annotate `detections` in place and return the (possibly extended) list."""
        if not self.cfg.enabled:
            return detections
        cfg = self.cfg
        if self._session is not None and frame.session_id != self._session:
            self.reset()
        self._session = frame.session_id

        cand_idx = [
            i
            for i, d in enumerate(detections)
            if _eligible(d) and _score_of(d) >= float(cfg.stay_score)
        ]
        tracks = list(self._tracks.values())
        matches, unmatched_t, unmatched_d = greedy_iou_match(
            [t.box for t in tracks],
            [detections[i].box_xyxy for i in cand_idx],
            min_iou=float(cfg.iou_match),
        )

        diag: list[dict[str, Any]] = []
        det_track: dict[int, _GateTrack] = {}

        for t_pos, d_pos in matches:
            trk = tracks[t_pos]
            det = detections[cand_idx[d_pos]]
            score = _score_of(det)
            trk.box = det.box_xyxy
            trk.misses = 0
            trk.age += 1
            trk.hits.append(True)
            trk.scores.append(score)
            trk.last_score = score
            if score >= float(cfg.enter_score):
                trk.entered = True
            det_track[cand_idx[d_pos]] = trk

        for d_pos in unmatched_d:
            det = detections[cand_idx[d_pos]]
            score = _score_of(det)
            trk = _GateTrack(gid=self._next_id, box=det.box_xyxy, window=int(cfg.n))
            self._next_id += 1
            trk.hits.append(True)
            trk.scores.append(score)
            trk.last_score = score
            trk.age = 1
            trk.entered = score >= float(cfg.enter_score)
            self._tracks[trk.gid] = trk
            det_track[cand_idx[d_pos]] = trk

        ghosts: list[Detection] = []
        for t_pos in unmatched_t:
            trk = tracks[t_pos]
            trk.misses += 1
            trk.age += 1
            trk.hits.append(False)
            if trk.confirmed:
                if trk.misses > int(cfg.grace):
                    self._tracks.pop(trk.gid, None)
                elif cfg.hold_missing:
                    ghosts.append(
                        Detection(
                            box_xyxy=trk.box,
                            score_raw=trk.last_score,
                            score_cal=round(trk.last_score, 6),
                            track_id=None,
                            status="accepted",
                            reject_reason=None,
                        )
                    )
            elif trk.misses >= int(cfg.n) or trk.recent_hits() == 0:
                self._tracks.pop(trk.gid, None)

        for trk in det_track.values():
            if not trk.confirmed and trk.entered and trk.recent_hits() >= int(cfg.k):
                trk.confirmed = True

        for idx, trk in det_track.items():
            det = detections[idx]
            hits = trk.recent_hits()
            if trk.confirmed:
                if (
                    cfg.rescue_low_score
                    and det.status == "rejected"
                    and det.reject_reason == "LOW_SCORE"
                ):
                    det.status = "accepted"
                    det.reject_reason = None
                if cfg.score_mode == "mean_n" and det.status == "accepted":
                    det.score_cal = round(trk.mean_score(), 6)
            elif det.status == "accepted":
                det.status = "uncertain"
                det.reject_reason = (
                    f"CONFIRMING ({min(hits, int(cfg.k))}/{cfg.k})"
                    if trk.entered or hits < int(cfg.k)
                    else "CONFIRMING (enter)"
                )
            diag.append(
                {
                    "index": idx,
                    "gate_track": trk.gid,
                    "hits": hits,
                    "k": int(cfg.k),
                    "n": int(cfg.n),
                    "confirmed": trk.confirmed,
                    "entered": trk.entered,
                }
            )

        frame.meta["persistence"] = diag
        if ghosts:
            detections = [*detections, *ghosts]
        if len(self._tracks) > 256:
            for gid in sorted(self._tracks)[: len(self._tracks) - 256]:
                self._tracks.pop(gid, None)
        return detections
