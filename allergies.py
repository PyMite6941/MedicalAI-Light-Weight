"""
Allergy screening for MedicalAI - Light Weight.

Checks a proposed medication against a profile's recorded allergies. Two kinds
of hit matter, and conflating them would be a serious error:

  DIRECT       - the drug IS the allergen, or a member of the allergen's class.
                 (Patient allergic to penicillin; drug is amoxicillin.)
  CROSS-REACT  - the drug belongs to a DIFFERENT class that shares enough
                 structure to trigger the same immune response in some patients.
                 (Patient allergic to penicillin; drug is cefazolin, a
                 cephalosporin. Real but far lower risk than a direct match.)

Cross-reactivity is probabilistic, not binary - the frequently-quoted "10%
penicillin/cephalosporin cross-reactivity" figure is now considered a large
overestimate for later-generation cephalosporins. Rates here are therefore given
as ranges with a note, and are for education only.

Like the drug-interaction data, this is deliberately runtime lookup data rather
than something baked into model weights: allergy cross-reactivity estimates get
revised as evidence accumulates, and a retrain must not be required to correct
them. The seed table below ships offline; `data/allergy_cross_reactivity.csv`
overrides and extends it when present.
"""

import csv
import os

from provenance import freshness_line

DATA_DIR = "./data"
CROSS_REACT_CSV = os.path.join(DATA_DIR, "allergy_cross_reactivity.csv")

SEVERITY_LOW, SEVERITY_MODERATE, SEVERITY_HIGH = "Low", "Moderate", "High"

DISCLAIMER = (
    "Allergy screening here is a coarse name/class match, not an allergy "
    "assessment. It cannot know your reaction history or severity, it will miss "
    "allergens it has no data for, and NOTHING FOUND DOES NOT MEAN SAFE. Anyone "
    "with a history of anaphylaxis must consult a clinician before any new drug."
)

# ── Drug class membership ─────────────────────────────────────────────────
# Maps a class to the drugs/stems belonging to it. Matching is by substring on
# normalized names so that salt forms ("amoxicillin trihydrate") still match.

DRUG_CLASSES = {
    "penicillin": ["penicillin", "amoxicillin", "ampicillin", "dicloxacillin", "nafcillin",
                   "oxacillin", "piperacillin", "ticarcillin", "augmentin", "amoxiclav"],
    "cephalosporin": ["cephalexin", "cefazolin", "cefuroxime", "ceftriaxone", "cefdinir",
                      "cefepime", "ceftazidime", "cefotaxime", "cefaclor", "cefoxitin"],
    "carbapenem": ["meropenem", "imipenem", "ertapenem", "doripenem"],
    "sulfonamide": ["sulfamethoxazole", "trimethoprim-sulfamethoxazole", "bactrim", "sulfadiazine",
                    "sulfasalazine"],
    "macrolide": ["erythromycin", "azithromycin", "clarithromycin"],
    "fluoroquinolone": ["ciprofloxacin", "levofloxacin", "moxifloxacin", "ofloxacin"],
    "tetracycline": ["tetracycline", "doxycycline", "minocycline"],
    "aminoglycoside": ["gentamicin", "tobramycin", "amikacin", "streptomycin"],
    "nsaid": ["ibuprofen", "naproxen", "ketorolac", "diclofenac", "indomethacin", "celecoxib",
              "meloxicam", "aspirin"],
    "opioid": ["morphine", "codeine", "oxycodone", "hydrocodone", "hydromorphone", "fentanyl",
               "tramadol"],
    "statin": ["atorvastatin", "simvastatin", "rosuvastatin", "pravastatin", "lovastatin"],
    "ace_inhibitor": ["lisinopril", "enalapril", "ramipril", "captopril", "benazepril"],
    "iodinated_contrast": ["iodinated contrast media", "iohexol", "iopamidol", "ioversol"],
    "anticonvulsant_aromatic": ["carbamazepine", "phenytoin", "phenobarbital", "lamotrigine",
                                "oxcarbazepine"],
}

# ── Cross-reactivity between classes ──────────────────────────────────────
# (class_a, class_b, severity, approximate rate, explanatory note)

CROSS_REACTIVITY = [
    ("penicillin", "cephalosporin", SEVERITY_MODERATE, "~1-3%",
     "Shared beta-lactam ring. Risk is highest with 1st-generation cephalosporins and similar "
     "side chains; much lower for 3rd/4th generation. The classic '10%' figure is now considered "
     "a substantial overestimate."),
    ("penicillin", "carbapenem", SEVERITY_LOW, "<1%",
     "Shared beta-lactam ring, but measured cross-reactivity is low."),
    ("cephalosporin", "carbapenem", SEVERITY_LOW, "<1%",
     "Shared beta-lactam ring; low measured cross-reactivity."),
    ("sulfonamide", "sulfonamide", SEVERITY_HIGH, "high",
     "Antibiotic sulfonamides cross-react strongly with each other. Note: non-antibiotic "
     "sulfonamides (thiazides, furosemide, celecoxib) generally do NOT cross-react."),
    ("nsaid", "nsaid", SEVERITY_HIGH, "high",
     "NSAID hypersensitivity is usually COX-1-mediated and therefore class-wide rather than "
     "drug-specific; reactions typically recur across different NSAIDs."),
    ("anticonvulsant_aromatic", "anticonvulsant_aromatic", SEVERITY_HIGH, "40-80%",
     "Aromatic anticonvulsants cross-react extensively in hypersensitivity syndrome; this is one "
     "of the highest-risk cross-reactivities in medicine."),
    ("opioid", "opioid", SEVERITY_LOW, "variable",
     "Many reported 'opioid allergies' are predictable histamine-release side effects (itching, "
     "flushing) rather than true immune allergy; true cross-reactivity is uncommon."),
    ("macrolide", "macrolide", SEVERITY_MODERATE, "moderate",
     "Structurally similar macrolides may cross-react."),
    ("fluoroquinolone", "fluoroquinolone", SEVERITY_MODERATE, "moderate",
     "Class-wide cross-reactivity is reported."),
    ("tetracycline", "tetracycline", SEVERITY_MODERATE, "moderate",
     "Structurally similar tetracyclines may cross-react."),
]


def normalize(name):
    return " ".join((name or "").strip().lower().split())


def _load_csv_overrides():
    """Extra cross-reactivity rows from data/allergy_cross_reactivity.csv, if the
    user has downloaded or hand-authored one. CSV keeps the data inspectable and
    updatable without touching code."""
    if not os.path.exists(CROSS_REACT_CSV):
        return []
    rows = []
    try:
        with open(CROSS_REACT_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                a, b = normalize(row.get("class_a", "")), normalize(row.get("class_b", ""))
                if not a or not b:
                    continue
                rows.append((a, b, row.get("severity", SEVERITY_MODERATE).strip() or SEVERITY_MODERATE,
                             row.get("rate", "").strip(), row.get("note", "").strip()))
    except (OSError, csv.Error):
        return []
    return rows


def classes_of(drug_name):
    """Every class a drug belongs to (usually one, occasionally none)."""
    n = normalize(drug_name)
    if not n:
        return []
    found = []
    for klass, members in DRUG_CLASSES.items():
        if any(member in n or n in member for member in members):
            found.append(klass)
    return found


def _all_cross_rules():
    return CROSS_REACTIVITY + _load_csv_overrides()


def check_drug_against_allergies(drug_name, allergies):
    """Screen one drug against a list of recorded allergy names.

    Returns a list of finding dicts, most severe first:
        {kind: "direct"|"cross-reactive", allergy, drug, severity, rate, note}

    An empty list means nothing was found in the data available - which is NOT
    the same as safe. See DISCLAIMER.
    """
    drug_n = normalize(drug_name)
    if not drug_n:
        return []

    drug_classes = set(classes_of(drug_name))
    findings = []

    for allergy in allergies or []:
        allergy_n = normalize(allergy)
        if not allergy_n:
            continue

        # Direct: the recorded allergen names this drug, or names its class.
        if allergy_n in drug_n or drug_n in allergy_n:
            findings.append({
                "kind": "direct", "allergy": allergy, "drug": drug_name,
                "severity": SEVERITY_HIGH, "rate": "direct match",
                "note": "The recorded allergy names this drug directly.",
            })
            continue

        allergy_classes = set(classes_of(allergy)) | ({allergy_n} & set(DRUG_CLASSES))
        if allergy_classes & drug_classes:
            shared = ", ".join(sorted(allergy_classes & drug_classes))
            findings.append({
                "kind": "direct", "allergy": allergy, "drug": drug_name,
                "severity": SEVERITY_HIGH, "rate": "same class",
                "note": f"Same drug class ({shared}) as the recorded allergy.",
            })
            continue

        # Cross-reactive: different classes with a documented relationship.
        for a, b, severity, rate, note in _all_cross_rules():
            if (a in allergy_classes and b in drug_classes) or (b in allergy_classes and a in drug_classes):
                findings.append({
                    "kind": "cross-reactive", "allergy": allergy, "drug": drug_name,
                    "severity": severity, "rate": rate, "note": note,
                })
                break

    order = {SEVERITY_HIGH: 0, SEVERITY_MODERATE: 1, SEVERITY_LOW: 2}
    findings.sort(key=lambda f: (f["kind"] != "direct", order.get(f["severity"], 3)))
    return findings


def screen_profile(profile, proposed_drugs):
    """Screen proposed drugs against a profile's allergies AND its current
    medication list, returning a combined report.

    This is the function the UI should call: it answers "given everything we
    know about this person, what should they be warned about before taking
    these?" - covering both allergy hits and drug-drug interactions.
    """
    from drug_interactions import check_medication_list, DISCLAIMER as DDI_DISCLAIMER

    allergies = (profile or {}).get("allergies", []) or []
    current = (profile or {}).get("medications", []) or []
    proposed = [d for d in (proposed_drugs or []) if d and d.strip()]

    allergy_findings = []
    for drug in proposed:
        allergy_findings.extend(check_drug_against_allergies(drug, allergies))

    interactions, unrecognized = check_medication_list(list(current) + proposed)

    # check_medication_list only knows the interaction database, so it reports a
    # drug as unrecognised even when the allergy class table clearly knows it.
    # Telling the user "amoxicillin not recognised" right after warning them that
    # amoxicillin is a penicillin would undermine trust in both messages.
    unrecognized = [name for name in unrecognized if not classes_of(name)]

    return {
        "allergy_findings": allergy_findings,
        "interactions": interactions,
        "unrecognized": unrecognized,
        "checked_against": {"allergies": allergies, "current_medications": current,
                            "proposed": proposed},
        "disclaimers": [DISCLAIMER, DDI_DISCLAIMER],
        "data_freshness": [freshness_line("drug_interactions"),
                           freshness_line("allergy_cross_reactivity")],
    }


def format_report(report):
    """Render screen_profile() output as plain text for CLI or a UI textbox."""
    lines = []
    allergy_findings = report.get("allergy_findings") or []
    if allergy_findings:
        lines.append("ALLERGY WARNINGS")
        for f in allergy_findings:
            tag = "DIRECT" if f["kind"] == "direct" else "CROSS-REACTIVE"
            lines.append(f"  [{tag} / {f['severity']}] {f['drug']} vs recorded allergy '{f['allergy']}'"
                         f" ({f['rate']})")
            lines.append(f"      {f['note']}")
    else:
        lines.append("ALLERGY WARNINGS: none found in the available data (this does not mean safe).")

    lines.append("")
    interactions = report.get("interactions") or []
    if interactions:
        lines.append("DRUG INTERACTIONS")
        for r in interactions:
            line = f"  [{r['level']}] {r['drug_a']} + {r['drug_b']}"
            if r.get("note"):
                line += f" - {r['note']}"
            lines.append(line + f"  (source: {r['source']})")
    else:
        lines.append("DRUG INTERACTIONS: none found in the available data (this does not mean safe).")

    if report.get("unrecognized"):
        lines.append("")
        lines.append(f"NOT RECOGNISED (no data on file - could be a misspelling or a newer drug): "
                     f"{', '.join(report['unrecognized'])}")

    lines.append("")
    lines.append("DATA FRESHNESS")
    for line in report.get("data_freshness", []):
        lines.append(f"  - {line}")

    lines.append("")
    for d in report.get("disclaimers", []):
        lines.append(d)
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    from profiles import get_profile, describe_profile

    parser = argparse.ArgumentParser(description="Screen drugs against a profile's allergies and medications")
    parser.add_argument("--profile", help="Profile id (see profiles.py --list)")
    parser.add_argument("--allergies", help="Ad-hoc pipe/comma-delimited allergies, if no profile")
    parser.add_argument("--drugs", nargs="+", required=True, help="Proposed drug name(s)")
    args = parser.parse_args()

    if args.profile:
        profile = get_profile(args.profile)
        if not profile:
            raise SystemExit(f"No profile with id {args.profile!r}. Create one with profiles.py --add")
        print(describe_profile(profile) + "\n")
    else:
        raw = (args.allergies or "").replace(",", "|")
        profile = {"allergies": [a.strip() for a in raw.split("|") if a.strip()], "medications": []}

    print(format_report(screen_profile(profile, args.drugs)))
