"""STUB (guard v2 section 4): summarise Lab snapshot sidecars of marked frames.

The Lab snapshots feature (Hold, Save frame, Mark as no-leaf / leaf-missed) is not in this
worktree yet, so the sidecar format is unknown and nothing is implemented here on purpose.

TODO when the feature is merged:
  - read the sidecar JSON files and split frames by mark (`no-leaf`, `leaf-missed`, `leaf`);
  - print score distributions (min, p10, median, p90, max of `score_cal`) of marked no-leaf boxes
    versus leaf boxes (boss observation: leaf 40-80 percent, noise 20-49 percent);
  - print a proposed operating point (the `enter_score` / `stay_score` / `accept_threshold`
    that separate the two with the fewest leaf losses) and the number of frames it rests on;
  - never invent numbers: with fewer than 20 marked frames per class print `not measured`.
"""

from __future__ import annotations


def main() -> int:
    print("not implemented: Lab snapshots feature is not available in this worktree (TODO above)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
