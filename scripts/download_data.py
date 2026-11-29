"""Download both Kaggle datasets via the Kaggle API or kagglehub fallback.

Reads ~/.kaggle/kaggle.json (or KAGGLE_USERNAME / KAGGLE_KEY) when available,
and falls back automatically to unauthenticated `kagglehub` downloads for public
datasets so reproduction works out-of-the-box.

Usage:
    python scripts/download_data.py [--skip-spotify] [--force]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW  # noqa: E402

DATASETS = {
    "billboard": "dhruvildave/billboard-the-hot-100-songs",
    "spotify": "asaniczka/top-spotify-songs-in-73-countries-daily-updated",
}


def _download_with_kaggle_api(slug: str, out: Path) -> bool:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(slug, path=str(out), unzip=True, quiet=False)
        return any(out.glob("*.csv"))
    except Exception:
        return False


def _download_with_kagglehub(slug: str, out: Path) -> bool:
    try:
        import kagglehub

        cached_dir = Path(kagglehub.dataset_download(slug))
        copied = False
        for csv_file in cached_dir.rglob("*.csv"):
            shutil.copy2(csv_file, out / csv_file.name)
            copied = True
        return copied
    except Exception as exc:
        print(f"[kagglehub error] {exc}", file=sys.stderr)
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Download raw Billboard and Spotify datasets.")
    ap.add_argument("--skip-spotify", action="store_true", help="skip multi-hundred-MB Spotify dump")
    ap.add_argument("--force", action="store_true", help="re-download even if CSV files exist")
    args = ap.parse_args()

    for name, slug in DATASETS.items():
        if name == "spotify" and args.skip_spotify:
            continue
        out = RAW / name
        out.mkdir(parents=True, exist_ok=True)
        if any(out.glob("*.csv")) and not args.force:
            print(f"[skip] {name}: already in {out}")
            continue
        print(f"[download] {slug} -> {out}")
        ok = _download_with_kaggle_api(slug, out) or _download_with_kagglehub(slug, out)
        if not ok:
            sys.exit(
                f"Failed to download {slug}. Install `kagglehub` or configure `~/.kaggle/kaggle.json`."
            )

    print(
        "Ready: data/raw/billboard/charts.csv and "
        "data/raw/spotify/universal_top_spotify_songs.csv"
    )


if __name__ == "__main__":
    main()
