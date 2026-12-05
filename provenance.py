"""
Data provenance tracking for MedicalAI - Light Weight.

Every piece of downloaded medical knowledge in this app is *volatile*: drug
interactions, allergy cross-reactivity, and pathogen epidemiology all change as
research accumulates. The model's weights are deliberately NOT trained on any of
it (see README) - it is looked up at runtime instead, so it can be refreshed
without retraining. That only works if the app can answer three questions about
every dataset it holds:

    1. Where did this come from, and is that source legitimate?
    2. When was it pulled?
    3. How stale is it now, and should the user be warned?

This module is the single source of truth for those answers. It maintains
`data/sources.csv`, a plain-CSV manifest (one row per dataset) that any tool can
read without this codebase.

Sources are restricted to a hard-coded allowlist of recognised, citable medical
data providers. A URL that is not on the allowlist is refused - this prevents a
typo'd or tampered URL from silently becoming the app's drug-safety data.
"""

import csv
import hashlib
import os
from datetime import datetime, timezone
from urllib.parse import urlparse

from csv_safety import sanitize_row, desanitize_row

DATA_DIR = "./data"
MANIFEST_PATH = os.path.join(DATA_DIR, "sources.csv")

MANIFEST_FIELDS = [
    "dataset",       # short id, e.g. "drug_interactions"
    "source_name",   # human-readable provider
    "source_url",    # exact URL fetched
    "licence",       # licence string, incl. commercial-use restrictions
    "fetched_at",    # ISO-8601 UTC timestamp of the pull
    "row_count",     # rows ingested
    "sha256",        # checksum of the raw payload, for tamper/version detection
    "notes",
]

# How old each dataset may get before the app warns the user. Drug safety data
# moves fastest (new interactions, withdrawn drugs), so it has the tightest
# window; anatomy-adjacent reference data is far more stable.
STALENESS_DAYS = {
    "drug_interactions": 180,
    "allergy_cross_reactivity": 365,
    "pathogens": 180,
    "regional_prevalence": 365,
    "default": 365,
}

# ── Source allowlist ──────────────────────────────────────────────────────
# Only these hosts may be fetched from. Each entry records the licence, because
# it constrains what the project may legally do with the data - DDInter is
# non-commercial, whereas the NLM/NIH sources are US-government public domain
# and carry no such restriction.

ALLOWED_SOURCES = {
    "ddinter.scbdd.com": {
        "name": "DDInter 2.0",
        "licence": "CC BY-NC-SA 4.0 (NON-COMMERCIAL - attribution, share-alike)",
        "commercial_use": False,
    },
    "rxnav.nlm.nih.gov": {
        "name": "RxNorm / RxNav (US National Library of Medicine)",
        "licence": "Public domain (US Government work)",
        "commercial_use": True,
    },
    "dailymed.nlm.nih.gov": {
        "name": "DailyMed (US National Library of Medicine)",
        "licence": "Public domain (US Government work)",
        "commercial_use": True,
    },
    "www.who.int": {
        "name": "World Health Organization",
        "licence": "CC BY-NC-SA 3.0 IGO",
        "commercial_use": False,
    },
    "ftp.ebi.ac.uk": {
        "name": "EMBL-EBI",
        "licence": "CC0 / EMBL-EBI terms",
        "commercial_use": True,
    },
    "disease-ontology.org": {
        "name": "Human Disease Ontology",
        "licence": "CC0 1.0 (public domain dedication)",
        "commercial_use": True,
    },
}


class UntrustedSourceError(ValueError):
    """Raised when a fetch is attempted against a host not on the allowlist."""


def check_source_allowed(url):
    """Return the allowlist entry for `url`, or raise UntrustedSourceError.

    Called before any network fetch. Note this checks the HOST only: DDInter is
    served over plain HTTP, so transport is not authenticated and the recorded
    sha256 is the only integrity signal available for that source. Prefer the
    HTTPS NLM sources where a dataset is available from both.
    """
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_SOURCES:
        raise UntrustedSourceError(
            f"Refusing to fetch medical data from untrusted host {host!r}.\n"
            f"Allowed sources: {', '.join(sorted(ALLOWED_SOURCES))}\n"
            f"To add one, edit ALLOWED_SOURCES in provenance.py - deliberately a "
            f"code change, so adding a data source is reviewable."
        )
    return ALLOWED_SOURCES[host]


def sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


# ── Manifest read/write ───────────────────────────────────────────────────

def _read_manifest():
    if not os.path.exists(MANIFEST_PATH):
        return []
    with open(MANIFEST_PATH, newline="", encoding="utf-8") as f:
        return [desanitize_row(dict(row)) for row in csv.DictReader(f)]


def _write_manifest(rows):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(sanitize_row({k: row.get(k, "") for k in MANIFEST_FIELDS}))


def record_pull(dataset, source_url, row_count, payload=None, notes=""):
    """Record (or update) the provenance row for `dataset` after a successful
    download. Returns the row written. One row per dataset - a re-pull replaces
    the previous entry, since only the currently-installed data matters."""
    entry = check_source_allowed(source_url)
    row = {
        "dataset": dataset,
        "source_name": entry["name"],
        "source_url": source_url,
        "licence": entry["licence"],
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "row_count": str(row_count),
        "sha256": sha256_bytes(payload) if payload is not None else "",
        "notes": notes,
    }
    rows = [r for r in _read_manifest() if r.get("dataset") != dataset]
    rows.append(row)
    _write_manifest(rows)
    return row


def get_pull(dataset):
    """Provenance row for one dataset, or None if it was never pulled."""
    for row in _read_manifest():
        if row.get("dataset") == dataset:
            return row
    return None


def all_pulls():
    return _read_manifest()


def age_days(dataset):
    """Whole days since `dataset` was pulled, or None if unknown/unparseable."""
    row = get_pull(dataset)
    if not row or not row.get("fetched_at"):
        return None
    try:
        fetched = datetime.fromisoformat(row["fetched_at"])
    except ValueError:
        return None
    if fetched.tzinfo is None:
        fetched = fetched.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - fetched).days


def is_stale(dataset):
    """True if the dataset is older than its staleness window. A dataset that
    was never pulled is NOT 'stale' - it is absent, which callers must treat as
    a separate and more serious condition."""
    days = age_days(dataset)
    if days is None:
        return False
    return days > STALENESS_DAYS.get(dataset, STALENESS_DAYS["default"])


def freshness_line(dataset, label=None):
    """One-line human-readable freshness statement, suitable for a UI footer.

    Always returns something printable: medical data must never be shown without
    the user being told how old it is.
    """
    label = label or dataset.replace("_", " ")
    row = get_pull(dataset)
    if row is None:
        return f"{label}: NOT INSTALLED - no data downloaded, results will be incomplete."

    days = age_days(dataset)
    when = row.get("fetched_at", "unknown date")[:10]
    base = f"{label}: installed {when} ({days} days ago), source: {row.get('source_name', 'unknown')}"
    if is_stale(dataset):
        limit = STALENESS_DAYS.get(dataset, STALENESS_DAYS["default"])
        return (f"{base} - OUT OF DATE (older than {limit} days). "
                f"Medical knowledge has almost certainly changed since; re-download before relying on it.")
    return base


# ── Global disclaimer ─────────────────────────────────────────────────────

GLOBAL_DISCLAIMER = (
    "This application is an educational demonstration, not a medical device. "
    "It does not diagnose, treat, or prescribe. Its X-ray model is trained on a "
    "limited research dataset and WILL make mistakes, including confident ones. "
    "Its drug, allergy, and pathogen data is a snapshot taken on the dates shown "
    "below and may be outdated or incomplete - an absence of any warning here is "
    "NOT evidence that a combination is safe. Always confirm with a qualified "
    "clinician or pharmacist before making any health decision."
)


def data_status_report():
    """Full freshness report across every tracked dataset, for UI/CLI display."""
    lines = [GLOBAL_DISCLAIMER, ""]
    tracked = ["drug_interactions", "allergy_cross_reactivity", "pathogens", "regional_prevalence"]
    for dataset in tracked:
        lines.append("  - " + freshness_line(dataset))
    non_commercial = {r["dataset"]: r["licence"] for r in _read_manifest()
                      if "NON-COMMERCIAL" in (r.get("licence") or "").upper()}
    if non_commercial:
        lines.append("")
        lines.append("  Licence note - the following are installed under NON-COMMERCIAL terms:")
        for dataset, licence in non_commercial.items():
            lines.append(f"    {dataset}: {licence}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(data_status_report())
