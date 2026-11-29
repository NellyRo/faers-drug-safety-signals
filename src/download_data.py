"""Download FAERS quarterly data and the OMOP drug-safety reference set; verify with SHA-256.

Sources
-------
1. **FDA Adverse Event Reporting System (FAERS) Quarterly Data Extract Files**, ASCII format,
   eight quarters 2024 Q4 to 2026 Q3 (public domain):
   https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html
   Each quarter holds DEMO (case demographics and versions), DRUG, REAC (MedDRA preferred
   terms), OUTC (outcomes) and a list of deleted cases. The other tables are not used.
2. **OMOP reference set** (Ryan et al., Drug Safety 2013): 399 drug-outcome pairs for four
   outcomes (acute liver injury, acute kidney injury, acute myocardial infarction, upper GI
   bleeding), 165 known positive and 234 negative controls. Distributed in the OHDSI
   MethodEvaluation R package (Apache-2.0), version 2.4.2.

Reproducibility
---------------
``reports/data_manifest.json`` (tracked in Git) pins the SHA-256 of every downloaded archive.
A normal run downloads anything missing, verifies everything, and stops with a list of changed
files if FDA re-issues a quarter. ``--accept-new-version`` accepts the changes and re-pins.

Usage:
    python src/download_data.py
    python src/download_data.py --accept-new-version
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST = REPO_ROOT / "reports" / "data_manifest.json"

FAERS_BASE = "https://fis.fda.gov/content/Exports/"
# File names exactly as linked from the FDA download page (the case is not consistent).
QUARTERS = {
    "2024Q4": "faers_ascii_2024Q4.zip",
    "2025Q1": "faers_ascii_2025q1.zip",
    "2025Q2": "faers_ascii_2025q2.zip",
    "2025Q3": "faers_ascii_2025q3.zip",
    "2025Q4": "faers_ascii_2025Q4.zip",
    "2026Q1": "faers_ascii_2026q1.zip",
    "2026Q2": "faers_ascii_2026q2.zip",
    "2026Q3": "faers_ascii_2026q3.zip",
}
TABLES = ("DEMO", "DRUG", "REAC", "OUTC")
REFERENCE_URL = ("https://raw.githubusercontent.com/OHDSI/MethodEvaluation/"
                 "v2.4.2/data/omopReferenceSet.rda")
REFERENCE_FALLBACK = ("https://raw.githubusercontent.com/OHDSI/MethodEvaluation/"
                      "main/data/omopReferenceSet.rda")

log = logging.getLogger("download")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, retries: int = 4) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            tmp.rename(dest)
            return
        except requests.RequestException as e:
            log.warning("attempt %d for %s failed: %s", attempt, url, e)
            time.sleep(2 ** attempt)
    raise SystemExit(f"Could not download {url}")


def extract_quarter(zip_path: Path, quarter: str) -> None:
    """Extract the four ASCII tables and the deleted-case list into data/raw/<quarter>/."""
    out = RAW_DIR / quarter
    out.mkdir(parents=True, exist_ok=True)
    yyqq = quarter[2:4] + "Q" + quarter[-1]
    with zipfile.ZipFile(zip_path) as z:
        names = {Path(n).name.upper(): n for n in z.namelist() if not n.endswith("/")}
        wanted = {f"{t}{yyqq}.TXT": f"{t}.txt" for t in TABLES}
        wanted[f"DELETE{yyqq}.TXT"] = "DELETED.txt"
        for src_upper, dest_name in wanted.items():
            if src_upper not in names:
                if dest_name == "DELETED.txt":   # not every quarter lists deletions
                    (out / dest_name).write_text("")
                    continue
                raise SystemExit(f"{zip_path.name} is missing {src_upper}")
            with z.open(names[src_upper]) as src, (out / dest_name).open("wb") as dst:
                dst.write(src.read())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--accept-new-version", action="store_true",
                   help="accept files whose SHA-256 differs from the manifest and re-pin them")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    files: dict[str, dict] = {}
    for quarter, name in QUARTERS.items():
        dest = RAW_DIR / name
        if not dest.exists():
            log.info("downloading %s", name)
            download(FAERS_BASE + name, dest)
        files[name] = {"url": FAERS_BASE + name, "sha256": sha256(dest), "bytes": dest.stat().st_size}
        if not (RAW_DIR / quarter / "DEMO.txt").exists():
            extract_quarter(dest, quarter)

    ref = RAW_DIR / "omopReferenceSet.rda"
    ref_url = REFERENCE_URL
    if not ref.exists():
        try:
            download(REFERENCE_URL, ref, retries=1)
        except SystemExit:
            ref_url = REFERENCE_FALLBACK
            download(REFERENCE_FALLBACK, ref)
    files[ref.name] = {"url": ref_url, "sha256": sha256(ref), "bytes": ref.stat().st_size}

    if MANIFEST.exists():
        pinned = json.loads(MANIFEST.read_text())["files"]
        changed = [n for n, f in files.items() if pinned.get(n, {}).get("sha256") != f["sha256"]]
        if changed and not args.accept_new_version:
            sys.exit("SHA-256 differs from reports/data_manifest.json for: " + ", ".join(changed)
                     + "\nRe-run with --accept-new-version to accept and re-pin these files.")
        if not changed:
            log.info("all %d files match reports/data_manifest.json", len(files))
            return
        # Keep the URL recorded at pinning time for unchanged files.
        for n in files:
            if n not in changed and n in pinned:
                files[n]["url"] = pinned[n]["url"]

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({
        "description": "SHA-256 pins for FAERS quarterly ASCII extracts and the OMOP reference set",
        "pinned_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files,
    }, indent=2) + "\n")
    log.info("pinned %d files in %s", len(files), MANIFEST.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
