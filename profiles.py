"""
Patient profiles for MedicalAI - Light Weight.

A profile is the user-supplied context the app needs to personalise its output:
allergies, current medications, existing conditions, and - importantly -
geography. Disease probability is not uniform across the world: the same cough
plus fever plus weight loss carries very different implications in a region with
high tuberculosis incidence than in one with almost none, and endemic fungal
diseases (coccidioidomycosis, histoplasmosis) are effectively region-locked.
Region therefore participates in interpreting symptoms, and is stored here.

Storage is plain CSV (`data/profiles.csv`) so a user can read, edit, back up, or
delete their own health information with a spreadsheet and no special tooling.
List-valued fields are stored pipe-delimited, matching the convention already
used by `data/dataset.csv`.

PRIVACY: this file contains personal health information. It is written to the
local disk only, is never uploaded anywhere by this app, and is excluded from
version control via .gitignore. Deleting the file deletes the data.
"""

import csv
import os
from datetime import datetime, timezone

from csv_safety import sanitize_row, desanitize_row

DATA_DIR = "./data"
PROFILES_PATH = os.path.join(DATA_DIR, "profiles.csv")

PROFILE_FIELDS = [
    "profile_id",
    "display_name",
    "age",
    "sex",
    "continent",
    "country",
    "region",          # state/province, optional but sharpens endemic-disease context
    "allergies",       # pipe-delimited
    "medications",     # pipe-delimited
    "conditions",      # pipe-delimited chronic conditions
    "pregnant",
    "smoker",
    "notes",
    "created_at",
    "updated_at",
]

LIST_FIELDS = ("allergies", "medications", "conditions")

CONTINENTS = [
    "Africa", "Asia", "Europe", "North America", "South America", "Oceania", "Antarctica",
]


def _split_list(value):
    if not value:
        return []
    return [part.strip() for part in value.split("|") if part.strip()]


def _join_list(values):
    if not values:
        return ""
    if isinstance(values, str):
        values = [v.strip() for v in values.replace(",", "|").split("|")]
    return "|".join(v.strip() for v in values if v and v.strip())


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _decode(row):
    """CSV row -> profile dict with real list types."""
    profile = desanitize_row(dict(row))
    for field in LIST_FIELDS:
        profile[field] = _split_list(row.get(field, ""))
    for flag in ("pregnant", "smoker"):
        profile[flag] = str(row.get(flag, "")).strip().lower() in ("1", "true", "yes")
    return profile


def _encode(profile):
    """Profile dict -> CSV-safe row."""
    row = {}
    for field in PROFILE_FIELDS:
        value = profile.get(field, "")
        if field in LIST_FIELDS:
            row[field] = _join_list(value)
        elif field in ("pregnant", "smoker"):
            row[field] = "yes" if value else "no"
        else:
            row[field] = "" if value is None else str(value)
    return row


def load_profiles():
    """All stored profiles. Returns [] when nothing has been created yet."""
    if not os.path.isfile(PROFILES_PATH):
        return []
    try:
        with open(PROFILES_PATH, newline="", encoding="utf-8", errors="replace") as f:
            return [_decode(row) for row in csv.DictReader(f)]
    except (OSError, csv.Error, UnicodeError):
        # An unreadable or corrupt store must not take the app down; the
        # caller sees 'no profiles' and can recreate one.
        return []


def _write_profiles(profiles):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(PROFILES_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PROFILE_FIELDS)
        writer.writeheader()
        for profile in profiles:
            # Guarded at the CSV boundary: this file is meant to be opened
            # in a spreadsheet, where a leading = would execute.
            writer.writerow(sanitize_row(_encode(profile)))


def get_profile(profile_id):
    for profile in load_profiles():
        if profile.get("profile_id") == profile_id:
            return profile
    return None


def _next_id(profiles):
    used = {p.get("profile_id", "") for p in profiles}
    n = 1
    while f"p{n}" in used:
        n += 1
    return f"p{n}"


def save_profile(profile):
    """Create or update a profile. Returns the stored profile.

    A profile without an id is created; one with a known id is updated in place,
    preserving its original created_at.
    """
    profiles = load_profiles()
    profile = dict(profile)

    # Callers (CLI flags, web forms) pass list fields as delimited strings.
    # Normalize on the way in so the returned profile has the same shape as one
    # from load_profiles(), rather than a string that later gets iterated
    # character by character.
    for field in LIST_FIELDS:
        value = profile.get(field, "")
        profile[field] = _split_list(_join_list(value)) if value else []

    pid = profile.get("profile_id")
    if not pid:
        pid = _next_id(profiles)
        profile["profile_id"] = pid

    existing = next((p for p in profiles if p.get("profile_id") == pid), None)
    profile["created_at"] = (existing or {}).get("created_at") or _now()
    profile["updated_at"] = _now()

    profiles = [p for p in profiles if p.get("profile_id") != pid]
    profiles.append(profile)
    _write_profiles(profiles)
    return profile


def delete_profile(profile_id):
    """Delete a profile. Returns True if one was removed."""
    profiles = load_profiles()
    remaining = [p for p in profiles if p.get("profile_id") != profile_id]
    if len(remaining) == len(profiles):
        return False
    _write_profiles(remaining)
    return True


def describe_profile(profile):
    """Compact human-readable summary, for confirming what context is in use."""
    if not profile:
        return "No profile selected - results are not personalised."
    bits = []
    if profile.get("age"):
        bits.append(f"{profile['age']}y")
    if profile.get("sex"):
        bits.append(profile["sex"])
    where = profile.get("country") or profile.get("continent")
    if where:
        bits.append(where)
    head = f"{profile.get('display_name') or profile.get('profile_id')} ({', '.join(bits)})" if bits \
        else str(profile.get("display_name") or profile.get("profile_id"))

    lines = [head]
    for field, label in (("allergies", "Allergies"), ("medications", "Medications"),
                         ("conditions", "Conditions")):
        values = profile.get(field) or []
        lines.append(f"  {label}: {', '.join(values) if values else 'none recorded'}")
    if profile.get("pregnant"):
        lines.append("  Pregnancy: yes")
    if profile.get("smoker"):
        lines.append("  Smoker: yes")
    return "\n".join(lines)


def location_of(profile):
    """(continent, country, region) for epidemiological lookups, '' where unset."""
    if not profile:
        return ("", "", "")
    return (profile.get("continent", "") or "",
            profile.get("country", "") or "",
            profile.get("region", "") or "")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Manage local patient profiles (stored in data/profiles.csv)")
    parser.add_argument("--list", action="store_true", help="List stored profiles")
    parser.add_argument("--show", metavar="ID", help="Show one profile")
    parser.add_argument("--delete", metavar="ID", help="Delete a profile")
    parser.add_argument("--add", action="store_true", help="Add a profile from the flags below")
    parser.add_argument("--name"); parser.add_argument("--age"); parser.add_argument("--sex")
    parser.add_argument("--continent", choices=CONTINENTS); parser.add_argument("--country")
    parser.add_argument("--region")
    parser.add_argument("--allergies", help="Pipe- or comma-delimited")
    parser.add_argument("--medications", help="Pipe- or comma-delimited")
    parser.add_argument("--conditions", help="Pipe- or comma-delimited")
    args = parser.parse_args()

    if args.list:
        found = load_profiles()
        print(f"{len(found)} profile(s) in {PROFILES_PATH}" if found else "No profiles stored yet.")
        for p in found:
            print("\n" + describe_profile(p))
    elif args.show:
        print(describe_profile(get_profile(args.show)) if get_profile(args.show)
              else f"No profile with id {args.show!r}")
    elif args.delete:
        print("Deleted." if delete_profile(args.delete) else f"No profile with id {args.delete!r}")
    elif args.add:
        saved = save_profile({
            "display_name": args.name or "Unnamed", "age": args.age or "", "sex": args.sex or "",
            "continent": args.continent or "", "country": args.country or "", "region": args.region or "",
            "allergies": args.allergies or "", "medications": args.medications or "",
            "conditions": args.conditions or "",
        })
        print(f"Saved profile {saved['profile_id']}:\n{describe_profile(saved)}")
    else:
        parser.print_help()
