"""Bundle of Web Lab services attached to the FastAPI app as `app.state.lab`."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from leafbot.web.services.clips_service import ClipStore
from leafbot.web.services.profiles_service import ProfileStore
from leafbot.web.services.snapshots_service import SnapshotStore

DEFAULT_QUOTA_BYTES = 10 * 1024 * 1024 * 1024  # 10 GB, overridable via env or the Lab page


@dataclass
class LabContext:
    """Storage roots and services of the Lab. All paths live under `lab_root`."""

    lab_root: Path
    profiles: ProfileStore
    clips: ClipStore
    snapshots: SnapshotStore | None = None
    models_dir: Path = Path("models")
    # Last settings applied through the Lab (model_id + full validated config), if any.
    current: dict[str, Any] | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.snapshots is None:
            self.snapshots = SnapshotStore(self.lab_root)

    @property
    def quota_bytes(self) -> int:
        return self.clips.quota_bytes

    @property
    def clips_dir(self) -> Path:
        return self.lab_root / "clips"

    @property
    def negatives_dir(self) -> Path:
        return self.lab_root / "negatives"

    @property
    def snapshots_dir(self) -> Path:
        return self.lab_root / "snapshots"
