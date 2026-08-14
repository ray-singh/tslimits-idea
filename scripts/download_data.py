"""Download/layout instructions for FI-2010 (README §3).

FI-2010 isn't fetchable via a stable direct-download URL (Fairdata gates it
behind their portal), so this script documents the manual step and then
verifies the expected local layout rather than trying to scrape it.

Expected layout after manual download into data/raw/:
  data/raw/Train_Dst_NoAuction_ZScore_CF_7.txt   (or split per-day files)
  data/raw/Test_Dst_NoAuction_ZScore_CF_7.txt
(exact filenames depend on which archive variant you pull — check against
one of the reference repos in README §3 and adjust configs/base.yaml's
data.raw_dir contents accordingly.)
"""
from __future__ import annotations

import sys
from pathlib import Path

SOURCE_URL = "https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    print(f"FI-2010 must be downloaded manually from:\n  {SOURCE_URL}")
    print(f"Place the z-score-normalized (no-auction) files under:\n  {RAW_DIR}\n")

    files = sorted(RAW_DIR.glob("*.txt"))
    if not files:
        print(f"No .txt files found in {RAW_DIR} yet.")
        sys.exit(1)

    print(f"Found {len(files)} file(s) in {RAW_DIR}:")
    for f in files:
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
