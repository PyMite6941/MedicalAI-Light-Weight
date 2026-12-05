"""
Clinic formulary support for MedicalAI - Light Weight.

A remote clinic does not have every drug. It has whatever is on the shelf, and a
recommendation naming something it cannot obtain is worse than useless - it costs
time the patient may not have. This module reads the clinic's own stock list and
answers a narrower, more honest question than "what should this patient take":

    Of the drugs THIS clinic actually has, which are plausible for this
    condition, and which of those must NOT be given to THIS patient?

SCOPE - READ THIS
-----------------
This is a screening and filtering aid, NOT a prescriber. It deliberately does
not output doses, routes, durations, or a single "give this" answer. Choosing
and dosing a drug requires renal and hepatic function, weight, pregnancy status,
severity, local resistance patterns, and clinical judgment that this application
does not have and cannot infer from an X-ray. What it does do is narrow a shelf
to a shortlist and loudly flag the options that would harm this specific patient
- which is the part a tired clinician at 2am most benefits from.

The indication table maps conditions to drug CLASSES rather than specific drugs,
because which member of a class is stocked varies by clinic, and because class
is the level at which allergy cross-reactivity operates.

Stock lists are CSV so a clinic can export one from whatever inventory system it
has, or type it in a spreadsheet.
"""

import csv
import os

from allergies import check_drug_against_allergies, classes_of, DISCLAIMER as ALLERGY_DISCLAIMER
from drug_interactions import check_interaction
from provenance import freshness_line

DATA_DIR = "./data"
FORMULARY_CSV = os.path.join(DATA_DIR, "formulary.csv")
INDICATIONS_CSV = os.path.join(DATA_DIR, "indications.csv")

FORMULARY_FIELDS = ["drug_name", "form", "strength", "quantity", "expiry", "notes"]

DISCLAIMER = (
    "This is a stock-availability and safety screen, NOT a prescription. It does "
    "not provide doses, routes, or durations, and it cannot account for renal or "
    "hepatic function, weight, pregnancy, severity, or local resistance patterns. "
    "A qualified prescriber must make and dose every treatment decision."
)

# Condition -> plausible drug classes. Deliberately coarse and conservative:
# first-line, widely-taught associations only. An empty list means this app has
# no business suggesting anything for that condition.
INDICATIONS = {
    "Pneumonia": ["penicillin", "macrolide", "cephalosporin", "fluoroquinolone", "tetracycline"],
    "Tuberculosis": ["antitubercular"],
    "COPD": ["bronchodilator", "corticosteroid_inhaled", "corticosteroid_systemic"],
    "Empyema": ["penicillin", "cephalosporin", "carbapenem"],
    "Bronchiectasis": ["macrolide", "penicillin", "fluoroquinolone"],
    "Pulmonary_Edema": ["loop_diuretic", "ace_inhibitor", "nitrate"],
    "Edema": ["loop_diuretic"],
    "Aspergillosis": ["azole_antifungal"],
    "Pulmonary_Embolism": ["anticoagulant"],
    # Explicitly no drug recommendation - these are structural, oncologic, or
    # require a procedure rather than a medication.
    "Pneumothorax": [], "Lung_Cancer": [], "Mass": [], "Nodule": [],
    "Rib_Fracture": [], "No Finding": [], "Hernia": [], "Cardiomegaly": [],
}

# Extra classes needed by the indication table beyond those in allergies.py.
EXTRA_CLASSES = {
    "antitubercular": ["isoniazid", "rifampin", "rifampicin", "pyrazinamide", "ethambutol",
                       "streptomycin", "rifapentine"],
    "bronchodilator": ["salbutamol", "albuterol", "ipratropium", "salmeterol", "formoterol",
                       "tiotropium", "theophylline"],
    "corticosteroid_inhaled": ["budesonide", "fluticasone", "beclomethasone"],
    "corticosteroid_systemic": ["prednisone", "prednisolone", "dexamethasone",
                                "methylprednisolone", "hydrocortisone"],
    "loop_diuretic": ["furosemide", "bumetanide", "torsemide"],
    "nitrate": ["nitroglycerin", "isosorbide dinitrate", "isosorbide mononitrate"],
    "azole_antifungal": ["itraconazole", "voriconazole", "fluconazole", "posaconazole"],
    "anticoagulant": ["heparin", "enoxaparin", "warfarin", "apixaban", "rivaroxaban"],
}


def normalize(name):
    return " ".join((name or "").strip().lower().split())


def all_classes_of(drug_name):
    """Classes for a drug, spanning both the allergy table and the extra
    treatment classes this module needs."""
    found = set(classes_of(drug_name))
    n = normalize(drug_name)
    for klass, members in EXTRA_CLASSES.items():
        if any(member in n or n in member for member in members):
            found.add(klass)
    return sorted(found)


# ── Stock list ────────────────────────────────────────────────────────────

def load_formulary(path=FORMULARY_CSV):
    """Read the clinic's stock list. Returns [] when none has been provided.

    Only `drug_name` is required - a clinic typing a list into a spreadsheet
    should not have to fill in six columns for the tool to be useful.
    """
    if not os.path.exists(path):
        return []
    items = []
    try:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = (row.get("drug_name") or "").strip()
                if not name:
                    continue
                try:
                    quantity = int(float(row.get("quantity") or 0))
                except ValueError:
                    quantity = 0
                items.append({
                    "drug_name": name,
                    "form": (row.get("form") or "").strip(),
                    "strength": (row.get("strength") or "").strip(),
                    "quantity": quantity,
                    "expiry": (row.get("expiry") or "").strip(),
                    "notes": (row.get("notes") or "").strip(),
                    "classes": all_classes_of(name),
                })
    except (OSError, csv.Error):
        return []
    return items


def write_example_formulary(path=FORMULARY_CSV):
    """Write a small starter stock list so a clinic can see the expected shape."""
    os.makedirs(DATA_DIR, exist_ok=True)
    example = [
        ("amoxicillin", "capsule", "500mg", 200, "2027-06-30", ""),
        ("azithromycin", "tablet", "250mg", 60, "2027-01-31", ""),
        ("ceftriaxone", "injection", "1g", 25, "2026-12-31", ""),
        ("doxycycline", "capsule", "100mg", 90, "2028-03-31", ""),
        ("isoniazid", "tablet", "300mg", 120, "2027-09-30", "TB programme stock"),
        ("rifampin", "capsule", "300mg", 120, "2027-09-30", "TB programme stock"),
        ("furosemide", "tablet", "40mg", 150, "2027-04-30", ""),
        ("prednisone", "tablet", "20mg", 80, "2027-08-31", ""),
        ("salbutamol", "inhaler", "100mcg", 30, "2027-02-28", ""),
        ("ciprofloxacin", "tablet", "500mg", 70, "2027-05-31", ""),
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FORMULARY_FIELDS)
        writer.writerows(example)
    return path


def _load_indication_overrides():
    """Condition -> classes overrides from data/indications.csv, so a clinic can
    align the table with its own protocols without editing code."""
    if not os.path.exists(INDICATIONS_CSV):
        return {}
    overrides = {}
    try:
        with open(INDICATIONS_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                condition = (row.get("condition") or "").strip()
                if not condition:
                    continue
                classes = [c.strip() for c in (row.get("drug_classes") or "").replace(",", "|").split("|")
                           if c.strip()]
                overrides[condition] = classes
    except (OSError, csv.Error):
        return {}
    return overrides


def classes_for_condition(condition):
    """Plausible drug classes for a condition, or [] when this app should not
    be suggesting drugs for it at all."""
    overrides = _load_indication_overrides()
    if condition in overrides:
        return overrides[condition]
    return INDICATIONS.get(condition, [])


# ── The screen ────────────────────────────────────────────────────────────

def recommend_for_condition(condition, profile=None, formulary=None):
    """Shortlist in-stock drugs plausible for `condition`, screened against the
    patient's allergies and current medications.

    Returns a dict with three disjoint buckets so nothing is hidden:
        available  - in stock, plausible, no contraindication found
        blocked    - in stock and plausible, but contraindicated for THIS patient
        missing    - indicated classes with nothing on the shelf
    """
    formulary = load_formulary() if formulary is None else formulary
    profile = profile or {}
    allergies = profile.get("allergies") or []
    current_meds = profile.get("medications") or []

    wanted = classes_for_condition(condition)
    if not wanted:
        return {
            "condition": condition, "available": [], "blocked": [], "missing": [],
            "no_drug_indication": True,
            "message": (f"No medication shortlist is offered for {condition}. This app only "
                        f"suggests classes for conditions with a clear, first-line drug "
                        f"treatment; {condition} is not one of them."),
        }

    available, blocked = [], []
    covered_classes = set()

    for item in formulary:
        if item["quantity"] <= 0:
            continue
        matched = set(item["classes"]) & set(wanted)
        if not matched:
            continue
        covered_classes |= matched

        reasons = []
        allergy_hits = check_drug_against_allergies(item["drug_name"], allergies)
        for hit in allergy_hits:
            reasons.append({
                "type": "allergy", "severity": hit["severity"],
                "detail": f"{hit['kind']} allergy match against recorded '{hit['allergy']}' "
                          f"({hit['rate']}): {hit['note']}",
            })

        for med in current_meds:
            interaction = check_interaction(item["drug_name"], med)
            if interaction and interaction["level"] in ("Major", "Moderate"):
                reasons.append({
                    "type": "interaction", "severity": interaction["level"],
                    "detail": f"{interaction['level']} interaction with current medication "
                              f"'{med}'" + (f": {interaction['note']}" if interaction.get("note") else ""),
                })

        entry = {**item, "matched_classes": sorted(matched), "reasons": reasons}
        (blocked if reasons else available).append(entry)

    missing = sorted(set(wanted) - covered_classes)

    # Surface the most severe blocks first, and prefer larger stock among the
    # options that are actually usable.
    severity_rank = {"High": 0, "Major": 0, "Moderate": 1, "Low": 2}
    blocked.sort(key=lambda e: min(severity_rank.get(r["severity"], 3) for r in e["reasons"]))
    available.sort(key=lambda e: -e["quantity"])

    return {"condition": condition, "available": available, "blocked": blocked,
            "missing": missing, "no_drug_indication": False, "message": ""}


def format_recommendation(result):
    """Render recommend_for_condition() output as plain text."""
    lines = [f"CONDITION: {result['condition']}", ""]

    if result.get("no_drug_indication"):
        lines.append(result["message"])
        lines.append("")
        lines.append(DISCLAIMER)
        return "\n".join(lines)

    if result["available"]:
        lines.append("IN STOCK, NO CONTRAINDICATION FOUND")
        for e in result["available"]:
            detail = " ".join(x for x in (e["strength"], e["form"]) if x)
            lines.append(f"  - {e['drug_name']}" + (f" ({detail})" if detail else "")
                         + f"  qty {e['quantity']}"
                         + (f"  exp {e['expiry']}" if e["expiry"] else "")
                         + f"  [{', '.join(e['matched_classes'])}]")
    elif result["blocked"]:
        # Every stocked option carries a flag. This is a real clinical situation,
        # not a dead end - saying only "none" invites reading it as "give
        # nothing", when the actual answer is that the choice needs a clinician
        # weighing severities rather than being made by a filter.
        lines.append("IN STOCK, NO CONTRAINDICATION FOUND: none - every stocked option below is "
                     "flagged for this patient.")
        lines.append("  This does NOT mean withhold treatment. Untreated infection carries its own")
        lines.append("  risk. The lower-severity flags below are often manageable with monitoring")
        lines.append("  (e.g. checking INR) - a prescriber must weigh them against that risk.")
    else:
        lines.append("IN STOCK, NO CONTRAINDICATION FOUND: none.")

    if result["blocked"]:
        lines.append("")
        lines.append("IN STOCK BUT CONTRAINDICATED FOR THIS PATIENT - DO NOT GIVE WITHOUT REVIEW")
        for e in result["blocked"]:
            lines.append(f"  - {e['drug_name']}  qty {e['quantity']}")
            for r in e["reasons"]:
                lines.append(f"      [{r['type'].upper()} / {r['severity']}] {r['detail']}")

    if result["missing"]:
        lines.append("")
        lines.append("INDICATED CLASSES WITH NOTHING IN STOCK")
        for klass in result["missing"]:
            lines.append(f"  - {klass}")

    lines.append("")
    lines.append("DATA FRESHNESS")
    lines.append("  - " + freshness_line("drug_interactions"))
    lines.append("")
    lines.append(DISCLAIMER)
    lines.append(ALLERGY_DISCLAIMER)
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Screen a clinic's in-stock medicines for a condition and patient")
    parser.add_argument("--condition", help="Condition to shortlist for, e.g. Pneumonia")
    parser.add_argument("--profile", help="Profile id (see profiles.py --list)")
    parser.add_argument("--formulary", default=FORMULARY_CSV, help="Path to the clinic stock CSV")
    parser.add_argument("--init", action="store_true", help="Write an example stock list and exit")
    parser.add_argument("--list", action="store_true", help="Show the loaded stock list")
    args = parser.parse_args()

    if args.init:
        print(f"Wrote example stock list to {write_example_formulary(args.formulary)}")
        raise SystemExit(0)

    stock = load_formulary(args.formulary)
    if args.list:
        if not stock:
            raise SystemExit(f"No stock list at {args.formulary}. Create one with --init")
        print(f"{len(stock)} item(s) in {args.formulary}:")
        for item in stock:
            print(f"  {item['drug_name']:<18} qty {item['quantity']:<5} "
                  f"[{', '.join(item['classes']) or 'unclassified'}]")
        raise SystemExit(0)

    if not args.condition:
        parser.error("--condition is required (or use --init / --list)")

    profile = None
    if args.profile:
        from profiles import get_profile, describe_profile
        profile = get_profile(args.profile)
        if not profile:
            raise SystemExit(f"No profile with id {args.profile!r}")
        print(describe_profile(profile) + "\n")

    print(format_recommendation(recommend_for_condition(args.condition, profile, stock)))
