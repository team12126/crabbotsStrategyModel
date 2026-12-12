"""First start of an installed app: the models and the event list come with the program (the `seed` folder next to
`app`) and are copied into the data folder once. A development checkout has no seed folder and needs none."""
from __future__ import annotations

import shutil
import threading
from pathlib import Path

CHUNK = 8 << 20
KEEP_IF_PRESENT = {"manifest.db"}      # the program changes this file as matches are downloaded: a newer seed never replaces it


def seed_folder(root: Path) -> Path | None:
    f = Path(root) / "seed"
    return f if f.is_dir() else None


def pending(root: Path, data: Path) -> list[tuple[Path, Path, int]]:
    """(from, to, bytes) for every seed file that is not yet in the data folder in full (files in KEEP_IF_PRESENT: at all)."""
    src = seed_folder(root)
    if src is None:
        return []
    out = []
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = f.relative_to(src)
        to = Path(data) / rel
        if not to.exists() or (to.stat().st_size != f.stat().st_size and rel.as_posix() not in KEEP_IF_PRESENT):
            out.append((f, to, f.stat().st_size))
    return out


class Seeder:
    """Copies the pending files in a thread of its own; `state()` is what the setup screen shows."""

    def __init__(self, root: Path, data: Path):
        self.root, self.data = Path(root), Path(data)
        self.files = pending(self.root, self.data)
        self.total = sum(n for _, _, n in self.files)
        self.done_bytes = 0
        self.current = ""
        self.error = ""
        self.finished = not self.files
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.finished or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for src, dst, size in self.files:
                self.current = dst.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".part")
                with open(src, "rb") as a, open(tmp, "wb") as b:
                    while True:
                        chunk = a.read(CHUNK)
                        if not chunk:
                            break
                        b.write(chunk)
                        self.done_bytes += len(chunk)
                tmp.replace(dst)
            self.finished = True
        except OSError as e:
            free = shutil.disk_usage(self.data).free / 1e9 if self.data.exists() else 0
            self.error = f"Could not copy {self.current}: {e.strerror or e}" + (
                f" ({free:.1f} GB free in {self.data})" if free < 3 else "")

    def state(self) -> dict:
        return {"done": self.finished, "error": self.error, "file": self.current, "total_mb": round(self.total / 1e6),
                "done_mb": round(self.done_bytes / 1e6), "share": round(self.done_bytes / self.total, 3) if self.total else 1.0}
