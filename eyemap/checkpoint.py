"""Resume support for `eyemap run`: each finished recording is saved, and a re-run reuses it only if nothing that could change
its result has changed (config, screenshots, video, gaze file, mapping code). Anything else is simply recomputed.

Files live in <output>/checkpoints/ on this machine only: <name>.pkl (the two result tables) + <name>.json (what they were made from)."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
from pathlib import Path

from .references import IMG_EXT
from .safeio import safe_name

FORMAT = 1
_CODE = ("__init__", "pipeline", "matcher", "temporal", "verify", "video", "gaze_io", "g3", "references", "track")
_CFG_SECTIONS = ("matching", "review", "temporal", "tracking", "gaze")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sig(p: Path) -> list:
    st = Path(p).stat()
    return [Path(p).name, st.st_size, st.st_mtime_ns]


def _tree_sig(p: Path) -> list:
    """A recording's gaze source: a TSV/CSV file, or a Glasses 3 folder (its raw gaze + video + meta files)."""
    p = Path(p)
    if p.is_dir():
        return [_file_sig(f) for f in sorted(p.rglob("*")) if f.is_file() and f.name != "Thumbs.db"]
    return _file_sig(p)


def code_hash() -> str:
    here = Path(__file__).parent
    h = hashlib.sha256()
    for m in _CODE:
        f = here / f"{m}.py"
        h.update(m.encode() + (f.read_bytes() if f.exists() else b"-"))
    return h.hexdigest()


def screens_hash(folder: Path, exclude=()) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(folder).iterdir()):
        if p.suffix.lower() in IMG_EXT and p.stem not in set(exclude):
            h.update(p.name.encode() + b"\0" + _sha(p.read_bytes()).encode())
    return h.hexdigest()


def fingerprint(rec: dict, cfg: dict, screens: str, code: str, lightglue: bool) -> str:
    parts = dict(
        format=FORMAT, code=code, screens=screens, lightglue=lightglue,
        cfg={k: cfg.get(k) for k in _CFG_SECTIONS},
        rec={k: rec.get(k) for k in ("name", "participant", "recording_filter", "participant_filter", "time_offset_ms")},
        video=_file_sig(rec["video"]), gaze=_tree_sig(rec["gaze"]),
    )
    return _sha(json.dumps(parts, sort_keys=True, default=str).encode())


def _paths(out_dir: Path, name: str):
    d = Path(out_dir) / "checkpoints"
    return d / f"{safe_name(name)}.pkl", d / f"{safe_name(name)}.json"


def save(out_dir: Path, name: str, fp: str, rows, cands) -> None:
    pkl, meta = _paths(out_dir, name)
    pkl.parent.mkdir(parents=True, exist_ok=True)
    blob = pickle.dumps((rows, cands), protocol=4)
    for path, data in ((pkl, blob), (meta, json.dumps(dict(recording=name, fingerprint=fp, sha256=_sha(blob), rows=len(rows),
                                                           saved=time.strftime("%Y-%m-%d %H:%M:%S"))).encode())):
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)                     # the .json goes last: without it the .pkl is never trusted


def load(out_dir: Path, name: str, fp: str):
    """(rows, cands, saved_time) when a checkpoint exists, is intact and was made from exactly this input; else None and why."""
    pkl, meta = _paths(out_dir, name)
    if not meta.exists() or not pkl.exists():
        return None, "no checkpoint"
    try:
        m = json.loads(meta.read_text())
        blob = pkl.read_bytes()
    except (OSError, ValueError):
        return None, "checkpoint unreadable"
    if m.get("sha256") != _sha(blob):
        return None, "checkpoint damaged"
    if m.get("fingerprint") != fp:
        return None, "inputs or settings changed since it was saved"
    try:
        rows, cands = pickle.loads(blob)
    except Exception:                              # noqa: BLE001 - any failure just means: recompute
        return None, "checkpoint unreadable"
    return (rows, cands, m.get("saved", "")), ""
