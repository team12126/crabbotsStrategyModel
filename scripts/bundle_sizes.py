"""Export a bundle for every finished run in a runs folder and print the sizes: python scripts/bundle_sizes.py <runs> [out]"""
import sys
import tempfile
from pathlib import Path

from app import bundle

runs = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp())
for run in sorted(p for p in runs.iterdir() if (p / "tracks.parquet").exists() and (p / "run_meta.json").exists()):
    shared = bundle.export(run, out / f"{run.name}.zip")
    kb = (out / f"{run.name}.zip").stat().st_size / 1024
    print(f"{run.name:28} {kb:8.0f} KB  quality {shared['quality']}  {shared['pipeline']}")
