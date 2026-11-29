"""Map FAERS active-ingredient strings and reference-set drug names to RxNorm ingredients.

FAERS records the active ingredient (``prod_ai``) as free text, often as a salt
("SERTRALINE HYDROCHLORIDE") and with multi-ingredient products joined by a backslash. Every
distinct ingredient string is resolved with the public NLM RxNav API:

1. ``/REST/rxcui.json?name=<string>&search=2`` (exact, then normalised match) gives an RxCUI;
2. ``/REST/rxcui/<rxcui>/related.json?tty=IN`` gives its RxNorm ingredient(s), which turns a
   salt (precise ingredient) into its base ingredient: sertraline hydrochloride -> sertraline.

The 182 OMOP reference-set drug names are resolved the same way, so both sides of the
benchmark join on the same RxNorm ingredient names. Results are cached in
``data/raw/rxnav_ingredients.json``; its SHA-256 is pinned in ``reports/data_manifest.json``
under ``derived`` because RxNav is updated monthly. A changed cache stops the run unless
``--accept-new-version`` is given.

Usage:
    python src/normalize_drugs.py
    python src/normalize_drugs.py --accept-new-version
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import logging
import sys
import threading
import time
from pathlib import Path

import duckdb
import pyreadr
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
CACHE = RAW_DIR / "rxnav_ingredients.json"
MANIFEST = REPO_ROOT / "reports" / "data_manifest.json"
RXNAV = "https://rxnav.nlm.nih.gov/REST"
MAX_RATE = 15.0  # requests per second; NLM asks clients to stay under 20

log = logging.getLogger("normalize")


def split_ingredients(prod_ai: str) -> list[str]:
    """Split a FAERS prod_ai value into single-ingredient strings (lower case, trimmed)."""
    parts = [p.strip().lower() for p in prod_ai.replace("/", "\\").split("\\")]
    return [p for p in parts if p]


class RateLimiter:
    def __init__(self, rate: float) -> None:
        self.interval = 1.0 / rate
        self.lock = threading.Lock()
        self.next_time = time.monotonic()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = self.next_time - now
            self.next_time = max(now, self.next_time) + self.interval
        if delay > 0:
            time.sleep(delay)


LIMITER = RateLimiter(MAX_RATE)
SESSION = requests.Session()


def get_json(url: str, params: dict | None = None) -> dict:
    for attempt in range(5):
        LIMITER.wait()
        try:
            r = SESSION.get(url, params=params, timeout=60)
            if r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            log.warning("retrying %s (%s)", url, e)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"RxNav request failed: {url} {params}")


def resolve(name: str) -> list[str]:
    """Return the sorted RxNorm ingredient names for one ingredient string ([] if unmatched)."""
    ids = get_json(f"{RXNAV}/rxcui.json", {"name": name, "search": 2})
    rxcuis = (ids.get("idGroup") or {}).get("rxnormId") or []
    ingredients: set[str] = set()
    for rxcui in rxcuis:
        rel = get_json(f"{RXNAV}/rxcui/{rxcui}/related.json", {"tty": "IN"})
        for group in (rel.get("relatedGroup") or {}).get("conceptGroup") or []:
            for c in group.get("conceptProperties") or []:
                ingredients.add(c["name"].lower())
    return sorted(ingredients)


def faers_ingredient_strings() -> set[str]:
    con = duckdb.connect()
    rows = con.execute(f"""
        SELECT DISTINCT prod_ai FROM read_csv('{RAW_DIR}/*/DRUG.txt', delim = '$', header = true,
               quote = '', escape = '', all_varchar = true)
        WHERE role_cod IN ('PS', 'SS') AND coalesce(prod_ai, '') <> ''
    """).fetchall()
    out: set[str] = set()
    for (prod_ai,) in rows:
        out.update(split_ingredients(prod_ai))
    return out


def reference_names() -> set[str]:
    ref = pyreadr.read_r(str(RAW_DIR / "omopReferenceSet.rda"))["omopReferenceSet"]
    return {str(n).strip().lower() for n in ref["exposureName"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--accept-new-version", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cache: dict[str, list[str]] = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    wanted = sorted((faers_ingredient_strings() | reference_names()) - set(cache))
    log.info("%d strings cached, %d to resolve with RxNav", len(cache), len(wanted))
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for i, (name, ingredients) in enumerate(zip(wanted, pool.map(resolve, wanted)), 1):
            cache[name] = ingredients
            if i % 500 == 0:
                log.info("resolved %d / %d", i, len(wanted))
    if wanted:
        CACHE.write_text(json.dumps(dict(sorted(cache.items())), indent=0) + "\n")

    digest = hashlib.sha256(CACHE.read_bytes()).hexdigest()
    manifest = json.loads(MANIFEST.read_text())
    pinned = manifest.get("derived", {}).get(CACHE.name, {}).get("sha256")
    if pinned and pinned != digest and not args.accept_new_version:
        sys.exit(f"{CACHE.name} differs from the pinned SHA-256 (RxNav has changed). "
                 "Re-run with --accept-new-version to accept and re-pin it.")
    if pinned != digest:
        manifest.setdefault("derived", {})[CACHE.name] = {
            "source": f"{RXNAV} (rxcui.json search=2, related.json tty=IN)", "sha256": digest}
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
        log.info("pinned %s", CACHE.name)
    matched = sum(1 for v in cache.values() if v)
    log.info("%d of %d strings map to an RxNorm ingredient", matched, len(cache))


if __name__ == "__main__":
    main()
