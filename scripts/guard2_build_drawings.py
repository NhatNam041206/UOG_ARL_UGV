"""Build the drawings/patterns negative set (guard v2, handoff section 3).

Sources (licences ignored, personal demo; names recorded in the manifest and dataset card):
  - `dtd`: Describable Textures Dataset (VGG, Oxford): textures and prints. REAL photos.
  - `quickdraw`: Google Quick, Draw! simplified strokes (leaf, tree, bush, grass, flower, ...),
    rendered by this script as pen/marker strokes on a paper-like background. SYNTHETIC render.
  - `procedural`: leaf-like outlines, leaf wallpaper patterns and flat printed green shapes drawn
    with OpenCV on paper-like backgrounds. SYNTHETIC render.

Everything is written outside git under `datasets_v2/negatives/drawings/`; the manifest has
the same columns as `datasets/negatives_manifest.csv` plus a `synthetic` flag. The dev/test halves
are a deterministic hash-ordered 50/50 split per group (as in phase R3).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np

SEED = 20261209
CANVAS_W, CANVAS_H = 640, 480
PEN_COLOURS_BGR = {
    "black": (25, 25, 25),
    "blue": (150, 60, 20),
    "green": (60, 150, 40),
    "darkgreen": (40, 100, 30),
    "red": (40, 40, 190),
    "brown": (40, 70, 110),
}
PEN_WEIGHTS = {
    "black": 0.25,
    "blue": 0.15,
    "green": 0.3,
    "darkgreen": 0.12,
    "red": 0.08,
    "brown": 0.1,
}


def _paper(rng: np.random.Generator) -> np.ndarray:
    """Paper-like background with lighting gradient, grain and optional ruling."""
    base = np.array(
        [
            rng.integers(215, 255),
            rng.integers(220, 255),
            rng.integers(220, 255),
        ],
        dtype=np.float32,
    )
    if rng.random() < 0.25:  # cream / yellowish paper
        base = base * np.array([0.88, 0.95, 1.0], dtype=np.float32)
    img = np.ones((CANVAS_H, CANVAS_W, 3), dtype=np.float32) * base
    gx = np.linspace(-1, 1, CANVAS_W, dtype=np.float32)[None, :]
    gy = np.linspace(-1, 1, CANVAS_H, dtype=np.float32)[:, None]
    ang = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(ang) * gx + np.sin(ang) * gy) * rng.uniform(5, 25)
    img += grad[:, :, None]
    img += rng.normal(0, rng.uniform(1.5, 5.0), size=img.shape).astype(np.float32)
    if rng.random() < 0.3:  # ruled lines
        for y in range(40, CANVAS_H, int(rng.integers(28, 40))):
            cv2.line(img, (0, y), (CANVAS_W, y), (200, 170, 140), 1)
    return np.clip(img, 0, 255).astype(np.uint8)


def _finish(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Make a render look like a webcam photo: blur, noise, vignette, brightness, JPEG."""
    if rng.random() < 0.6:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    f = img.astype(np.float32) * rng.uniform(0.75, 1.1)
    f += rng.normal(0, rng.uniform(1.0, 5.0), size=f.shape)
    yy, xx = np.mgrid[0:CANVAS_H, 0:CANVAS_W].astype(np.float32)
    r2 = ((xx - CANVAS_W / 2) / (CANVAS_W / 2)) ** 2 + ((yy - CANVAS_H / 2) / (CANVAS_H / 2)) ** 2
    f *= (1.0 - rng.uniform(0.0, 0.25) * r2)[:, :, None]
    img = np.clip(f, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 90))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


def _pen(rng: np.random.Generator) -> tuple[str, tuple[int, int, int]]:
    names = list(PEN_WEIGHTS)
    w = np.array([PEN_WEIGHTS[n] for n in names])
    name = str(rng.choice(names, p=w / w.sum()))
    return name, PEN_COLOURS_BGR[name]


def render_quickdraw(strokes: list[list[list[int]]], rng: np.random.Generator) -> np.ndarray:
    img = _paper(rng)
    size = float(rng.uniform(0.35, 0.95)) * CANVAS_H
    ox = float(rng.uniform(0, max(1.0, CANVAS_W - size)))
    oy = float(rng.uniform(0, max(1.0, CANVAS_H - size)))
    _name, colour = _pen(rng)
    thick = int(rng.integers(2, 9))
    for xs, ys in strokes:
        pts = np.array(
            [[ox + x / 255.0 * size, oy + y / 255.0 * size] for x, y in zip(xs, ys, strict=True)],
            dtype=np.float32,
        )
        cv2.polylines(img, [pts.astype(np.int32)], False, colour, thick, lineType=cv2.LINE_AA)
    return _finish(img, rng)


def _leaf_polygon(cx: float, cy: float, length: float, width: float, ang: float) -> np.ndarray:
    t = np.linspace(0, np.pi, 24)
    xs = np.concatenate([np.cos(t) * length / 2, -np.cos(t[::-1]) * length / 2])
    ys = np.concatenate([np.sin(t) * width / 2 * np.sin(t) ** 0.3, -np.sin(t[::-1]) * width / 2])
    pts = np.stack([xs, ys], axis=1)
    c, s = np.cos(ang), np.sin(ang)
    rot = pts @ np.array([[c, -s], [s, c]]).T
    return (rot + np.array([cx, cy])).astype(np.int32)


def render_procedural(kind: str, rng: np.random.Generator) -> np.ndarray:
    img = _paper(rng)
    _name, colour = _pen(rng)
    green = (int(rng.integers(30, 90)), int(rng.integers(110, 190)), int(rng.integers(30, 90)))
    if kind == "outline":
        for _ in range(int(rng.integers(1, 4))):
            cx = float(rng.uniform(120, CANVAS_W - 120))
            cy = float(rng.uniform(100, CANVAS_H - 100))
            length = float(rng.uniform(120, 340))
            width = length * float(rng.uniform(0.3, 0.6))
            ang = float(rng.uniform(0, np.pi))
            poly = _leaf_polygon(cx, cy, length, width, ang)
            if rng.random() < 0.5:
                cv2.fillPoly(img, [poly], green, lineType=cv2.LINE_AA)
            cv2.polylines(img, [poly], True, colour, int(rng.integers(2, 7)), cv2.LINE_AA)
            tip1 = np.array([cx + np.cos(ang) * length / 2, cy + np.sin(ang) * length / 2])
            tip2 = np.array([cx - np.cos(ang) * length / 2, cy - np.sin(ang) * length / 2])
            cv2.line(img, tuple(tip1.astype(int)), tuple(tip2.astype(int)), colour, 2, cv2.LINE_AA)
            for f in np.linspace(-0.35, 0.35, int(rng.integers(3, 6))):
                p = (tip1 + tip2) / 2 + (tip1 - tip2) * f
                nrm = np.array([-np.sin(ang), np.cos(ang)]) * width * 0.4
                cv2.line(img, tuple(p.astype(int)), tuple((p + nrm).astype(int)), colour, 1)
                cv2.line(img, tuple(p.astype(int)), tuple((p - nrm).astype(int)), colour, 1)
    elif kind == "wallpaper":
        step = int(rng.integers(50, 110))
        for y in range(-step, CANVAS_H + step, step):
            for x in range(-step, CANVAS_W + step, step):
                jitter = rng.uniform(-8, 8, size=2)
                poly = _leaf_polygon(
                    x + jitter[0] + (step / 2 if (y // step) % 2 else 0),
                    y + jitter[1],
                    step * 0.8,
                    step * 0.35,
                    float(rng.uniform(0, np.pi)) if rng.random() < 0.4 else np.pi / 4,
                )
                cv2.fillPoly(img, [poly], green, lineType=cv2.LINE_AA)
    elif kind == "scribble":
        for _ in range(int(rng.integers(2, 8))):
            pts = np.cumsum(rng.normal(0, 25, size=(int(rng.integers(8, 30)), 2)), axis=0)
            pts += np.array([rng.uniform(100, CANVAS_W - 100), rng.uniform(80, CANVAS_H - 80)])
            cv2.polylines(
                img, [pts.astype(np.int32)], False, colour, int(rng.integers(3, 12)), cv2.LINE_AA
            )
    else:  # flat printed shapes (green blobs, circles, rectangles)
        for _ in range(int(rng.integers(1, 5))):
            c = (int(rng.uniform(80, CANVAS_W - 80)), int(rng.uniform(70, CANVAS_H - 70)))
            if rng.random() < 0.5:
                cv2.ellipse(
                    img,
                    c,
                    (int(rng.uniform(30, 140)), int(rng.uniform(20, 100))),
                    float(rng.uniform(0, 180)),
                    0,
                    360,
                    green,
                    -1,
                    cv2.LINE_AA,
                )
            else:
                w, h = int(rng.uniform(50, 220)), int(rng.uniform(40, 160))
                cv2.rectangle(
                    img, (c[0] - w // 2, c[1] - h // 2), (c[0] + w // 2, c[1] + h // 2), green, -1
                )
    return _finish(img, rng)


def _split_halves(rel_paths: list[str]) -> dict[str, str]:
    ordered = sorted(rel_paths, key=lambda r: hashlib.sha256(r.encode()).hexdigest())
    return {r: ("dev" if i % 2 == 0 else "test") for i, r in enumerate(ordered)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo-manifest", type=Path, default=None)
    ap.add_argument("--n-dtd", type=int, default=600)
    ap.add_argument("--n-quickdraw", type=int, default=450)
    ap.add_argument("--n-procedural", type=int, default=300)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(SEED)
    out: Path = args.out
    rows: list[dict[str, str]] = []

    def _add(
        group: str, source: str, rel: str, img: np.ndarray, synthetic: bool, note: str
    ) -> None:
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        data = path.read_bytes()
        rows.append(
            {
                "rel_path": rel,
                "source": source,
                "group": group,
                "split": "",
                "license": "ignored (personal demo); see dataset card",
                "flag": note,
                "sha256": hashlib.sha256(data).hexdigest(),
                "width": str(img.shape[1]),
                "height": str(img.shape[0]),
                "synthetic": "1" if synthetic else "0",
            }
        )

    # DTD: random pick over all images, REAL photos. Stream the archive twice (names, then
    # extraction) because random access into a gzip tar is quadratic.
    dtd_tar = args.raw / "dtd" / "dtd-r1.0.1.tar.gz"
    with tarfile.open(dtd_tar, "r|gz") as tf:
        names = sorted(
            m.name
            for m in tf
            if m.isfile() and m.name.lower().endswith(".jpg") and "/images/" in m.name
        )
    pick_names = {
        names[int(i)]
        for i in rng.choice(len(names), size=min(args.n_dtd, len(names)), replace=False)
    }
    with tarfile.open(dtd_tar, "r|gz") as tf:
        for m in tf:
            if m.name not in pick_names:
                continue
            raw = tf.extractfile(m)
            if raw is None:
                continue
            img = cv2.imdecode(np.frombuffer(raw.read(), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            cat = m.name.split("/")[-2]
            _add(
                "drawings_dtd",
                "dtd",
                f"drawings/dtd/{Path(m.name).name}",
                img,
                False,
                f"texture:{cat}",
            )

    # QuickDraw: rendered strokes
    qd_files = sorted((args.raw / "quickdraw").glob("*.ndjson"))
    per_file = max(1, args.n_quickdraw // max(1, len(qd_files)))
    qd_count = 0
    for qf in qd_files:
        got = 0
        with qf.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if got >= per_file:
                    break
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # truncated final line of a partial download
                if not rec.get("recognized", True):
                    continue
                img = render_quickdraw(rec["drawing"], rng)
                _add(
                    "drawings_quickdraw",
                    "quickdraw",
                    f"drawings/quickdraw/{qf.stem}_{got:04d}.jpg",
                    img,
                    True,
                    f"doodle:{qf.stem}",
                )
                got += 1
                qd_count += 1

    kinds = ["outline", "wallpaper", "scribble", "flat"]
    for i in range(args.n_procedural):
        kind = kinds[i % len(kinds)]
        img = render_procedural(kind, rng)
        _add(
            "drawings_procedural",
            "procedural",
            f"drawings/procedural/{kind}_{i:04d}.jpg",
            img,
            True,
            f"proc:{kind}",
        )

    for group in sorted({r["group"] for r in rows}):
        rels = [r["rel_path"] for r in rows if r["group"] == group]
        halves = _split_halves(rels)
        for r in rows:
            if r["group"] == group:
                r["split"] = halves[r["rel_path"]]

    fields = list(rows[0])
    for dest in (out / "drawings" / "manifest.csv", args.repo_manifest):
        if dest is None:
            continue
        if dest.exists():
            raise FileExistsError(f"Refusing to overwrite existing manifest: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    counts: dict[str, dict[str, int]] = {}
    for r in rows:
        counts.setdefault(r["group"], {}).setdefault(r["split"], 0)
        counts[r["group"]][r["split"]] += 1
    print(
        json.dumps({"total": len(rows), "counts": counts, "quickdraw_rendered": qd_count}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
