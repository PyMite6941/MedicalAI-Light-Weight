"""
Geographic context for diagnosis in MedicalAI - Light Weight.

The X-ray model is trained on US research datasets (IU-Xray, NIH ChestX-ray14).
Those datasets carry the disease mix of the population they were collected from,
and the model inherits it: it has effectively learned a prior of "tuberculosis is
rare" because TB *is* rare in the training population. Deployed in a region where
TB incidence is two orders of magnitude higher, that inherited prior is simply
wrong, and it is wrong in the dangerous direction - it under-calls the finding
that matters most.

This module corrects for that without retraining, which is the whole point: the
model handles the *stable* perceptual task (what does this image look like),
while the *volatile* epidemiological context stays as CSV data that can be
updated when WHO figures are revised.

THE CORRECTION
--------------
Standard prior correction on the logits. For a finding with training-set
prevalence p_train and regional prevalence p_region, the log-odds shift is:

    adjusted_logit = logit + DAMPING * log( odds(p_region) / odds(p_train) )

This is the textbook adjustment for a classifier deployed under label shift,
tempered by DAMPING (see below). It assumes the *appearance* of a disease on
X-ray does not change by region (a reasonable assumption - a cavitary lesion
looks like a cavitary lesion) while its *base rate* does (unambiguously true).

IMPORTANT LIMITS
----------------
  - This shifts probabilities, it does not add diagnostic skill. If the model
    cannot see TB, a prior will not make it see TB.
  - Prevalence data here is coarse (country/continent level) and seeded from
    published estimates. It is a starting point, not a surveillance feed.
  - Adjustment is OFF unless a region is supplied, and the unadjusted
    probability is always returned alongside the adjusted one, so a clinician
    can see exactly what geography changed. Never silently rewrite a prediction.
"""

import csv
import math
import os

from provenance import freshness_line

DATA_DIR = "./data"
PREVALENCE_CSV = os.path.join(DATA_DIR, "regional_prevalence.csv")

PREVALENCE_FIELDS = ["scope", "region", "condition", "prevalence_per_100k", "endemic", "note"]

DISCLAIMER = (
    "Geographic adjustment shifts probabilities using population base rates; it "
    "does not add diagnostic skill and cannot confirm or exclude any diagnosis. "
    "Prevalence figures are coarse regional estimates and may be outdated. Local "
    "epidemiology, outbreaks, and individual risk factors override these numbers."
)

# Approximate prevalence in the training population (US clinical chest X-ray
# cohorts), per 100k. Used as the denominator of the correction: what the model
# implicitly already assumes. Only findings whose base rate varies meaningfully
# by geography need an entry.
TRAINING_PREVALENCE = {
    "Tuberculosis": 3.0,
    "Aspergillosis": 2.0,
    "Sarcoidosis": 10.0,
    "Pneumonia": 1500.0,
    "Lung_Cancer": 55.0,
    "COPD": 6000.0,
    "Pneumoconiosis": 8.0,
    "Silicosis": 3.0,
    "Asbestosis": 4.0,
    "Empyema": 12.0,
    "Bronchiectasis": 50.0,
}

# Seed regional prevalence. Figures are order-of-magnitude estimates drawn from
# published WHO/national incidence reporting, sufficient to move a prior in the
# right direction. `scope` is "continent" or "country"; country wins when both
# match. This table ships offline and is overridden by PREVALENCE_CSV when the
# user downloads or authors one.
SEED_PREVALENCE = [
    # scope,      region,          condition,        per100k, endemic, note
    ("continent", "Africa",        "Tuberculosis",     212.0, True,  "WHO African region has among the highest TB incidence globally."),
    ("continent", "Asia",          "Tuberculosis",     130.0, True,  "South-East Asia accounts for the largest share of global TB cases."),
    ("continent", "Europe",        "Tuberculosis",       8.0, False, ""),
    ("continent", "North America", "Tuberculosis",       3.0, False, ""),
    ("continent", "South America", "Tuberculosis",      45.0, False, ""),
    ("continent", "Oceania",       "Tuberculosis",      10.0, False, ""),
    ("country",   "Thailand",      "Tuberculosis",     143.0, True,  "Thailand is a WHO high-TB-burden country."),
    ("country",   "Kenya",         "Tuberculosis",     251.0, True,  "Kenya is a WHO high-TB-burden country."),
    ("country",   "India",         "Tuberculosis",     199.0, True,  ""),
    ("country",   "United States", "Tuberculosis",       2.5, False, ""),

    ("continent", "Africa",        "Empyema",           30.0, False, "Higher post-infectious empyema burden where TB and pneumonia are common."),
    ("continent", "Asia",          "Empyema",           25.0, False, ""),

    ("continent", "Africa",        "Bronchiectasis",   150.0, False, "Post-infectious bronchiectasis is more common where TB is endemic."),
    ("continent", "Asia",          "Bronchiectasis",   120.0, False, ""),

    ("country",   "South Africa",  "Silicosis",        200.0, True,  "Occupational silica exposure in mining populations."),
    ("country",   "China",         "Pneumoconiosis",   180.0, True,  "Large reported coal-worker pneumoconiosis burden."),
    ("country",   "India",         "Silicosis",         90.0, True,  "Stone-crushing and mining exposure."),

    ("continent", "Africa",        "Pneumonia",       2600.0, False, "Higher childhood and HIV-associated pneumonia incidence."),
    ("continent", "Asia",          "Pneumonia",       2000.0, False, ""),

    ("continent", "Europe",        "Lung_Cancer",       60.0, False, ""),
    ("continent", "North America", "Lung_Cancer",       55.0, False, ""),
    ("continent", "Africa",        "Lung_Cancer",       12.0, False, "Lower reported incidence, though under-diagnosis contributes."),
]


def _normalize(text):
    return " ".join((text or "").strip().lower().split())


def _load_csv_prevalence():
    """Rows from data/regional_prevalence.csv, if present. CSV keeps the figures
    inspectable and updatable without a code change or a retrain."""
    if not os.path.exists(PREVALENCE_CSV):
        return []
    rows = []
    try:
        with open(PREVALENCE_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    per100k = float(row.get("prevalence_per_100k", "") or 0)
                except ValueError:
                    continue
                if not row.get("region") or not row.get("condition"):
                    continue
                rows.append((
                    _normalize(row.get("scope", "country")) or "country",
                    row.get("region", "").strip(),
                    row.get("condition", "").strip(),
                    per100k,
                    _normalize(row.get("endemic", "")) in ("1", "true", "yes"),
                    (row.get("note", "") or "").strip(),
                ))
    except (OSError, csv.Error):
        return []
    return rows


def _all_prevalence():
    # CSV rows come last so they override seeded values for the same key.
    return SEED_PREVALENCE + _load_csv_prevalence()


def prevalence_for(condition, continent="", country=""):
    """Regional prevalence per 100k for a condition, or None if unknown.

    A country match is preferred over a continent match, since it is more
    specific - Thailand's TB burden should not be diluted into an Asia average
    when we know the country.
    """
    cond_n = _normalize(condition)
    country_n, continent_n = _normalize(country), _normalize(continent)

    best_country = best_continent = None
    for scope, region, cond, per100k, endemic, note in _all_prevalence():
        if _normalize(cond) != cond_n:
            continue
        region_n = _normalize(region)
        if scope == "country" and country_n and region_n == country_n:
            best_country = (per100k, endemic, note)
        elif scope == "continent" and continent_n and region_n == continent_n:
            best_continent = (per100k, endemic, note)

    return best_country or best_continent


def _odds(p):
    p = min(max(p, 1e-9), 1 - 1e-9)
    return p / (1 - p)


# The full textbook correction assumes two things that are not true here:
#   1. The prevalence figures are exact. They are order-of-magnitude estimates.
#   2. The model's output is a calibrated posterior under the training prior. It
#      is a BCE head on a small trainable capacity, so it is only roughly so.
#   3. Population prevalence stands in for prevalence among people who actually
#      receive a chest X-ray. Anyone imaged is already enriched for disease, and
#      that enrichment differs by condition and by health system.
#
# Applying the raw odds ratio under those assumptions can turn an 8% finding into
# an 80% one on geography alone - mathematically correct, clinically reckless.
# We therefore temper the shift by raising the odds ratio to DAMPING. At 0.5 a
# 48x regional excess becomes a ~7x shift: still a strong, visible push toward
# the endemic diagnosis, without manufacturing false certainty. Set to 1.0 for
# the untempered correction.
DAMPING = 0.5


def adjust_probability(condition, probability, continent="", country="", damping=None):
    """Apply regional prior correction to one predicted probability.

    Returns (adjusted_probability, explanation) where explanation is None when
    no adjustment applied - either because there is no regional data for the
    condition or because no location was supplied.
    """
    if not (continent or country):
        return probability, None

    regional = prevalence_for(condition, continent, country)
    if regional is None:
        return probability, None
    train_rate = TRAINING_PREVALENCE.get(condition)
    if not train_rate:
        return probability, None

    per100k, endemic, note = regional
    p_region, p_train = per100k / 100_000.0, train_rate / 100_000.0
    if p_region <= 0 or p_train <= 0:
        return probability, None

    alpha = DAMPING if damping is None else damping
    shift = alpha * math.log(_odds(p_region) / _odds(p_train))
    adjusted_logit = math.log(_odds(probability)) + shift
    adjusted = 1.0 / (1.0 + math.exp(-adjusted_logit))

    where = country or continent
    ratio = p_region / p_train
    direction = "more" if ratio > 1 else "less"
    explanation = (
        f"{condition} is ~{ratio:.1f}x {direction} common in {where} "
        f"({per100k:.0f}/100k) than in the model's training population "
        f"({train_rate:.0f}/100k). Tempered by damping={alpha}, its probability "
        f"was adjusted {probability:.1%} -> {adjusted:.1%}."
    )
    if endemic:
        explanation += f" {where} is flagged ENDEMIC for this condition."
    if note:
        explanation += f" {note}"
    return adjusted, explanation


def adjust_predictions(predictions, profile=None, continent="", country="", damping=None):
    """Apply regional correction across a set of predictions.

    `predictions` is {condition: probability}. Returns a list of dicts sorted by
    adjusted probability, each carrying BOTH the original and adjusted value so
    the effect of geography is always visible and auditable:

        {condition, original, adjusted, changed, explanation}
    """
    if profile:
        from profiles import location_of
        p_continent, p_country, _ = location_of(profile)
        continent = continent or p_continent
        country = country or p_country

    results = []
    for condition, probability in (predictions or {}).items():
        adjusted, explanation = adjust_probability(condition, probability, continent, country, damping)
        results.append({
            "condition": condition,
            "original": float(probability),
            "adjusted": float(adjusted),
            "changed": explanation is not None,
            "explanation": explanation,
        })
    results.sort(key=lambda r: r["adjusted"], reverse=True)
    return results


def endemic_conditions(continent="", country=""):
    """Conditions flagged endemic for a location - worth surfacing to a clinician
    as 'consider these here' even when the model did not rank them highly."""
    country_n, continent_n = _normalize(country), _normalize(continent)
    found = {}
    for scope, region, cond, per100k, endemic, note in _all_prevalence():
        if not endemic:
            continue
        region_n = _normalize(region)
        if (scope == "country" and country_n and region_n == country_n) or \
           (scope == "continent" and continent_n and region_n == continent_n):
            found[cond] = (per100k, note)
    return found


def format_adjustment_report(results, continent="", country=""):
    """Render adjust_predictions() output as plain text."""
    where = country or continent
    lines = []
    if not where:
        lines.append("No location set - predictions are NOT geographically adjusted.")
        lines.append("Set a country/continent on the profile to enable regional context.")
    else:
        lines.append(f"Geographic context: {where}")
    lines.append("")
    lines.append(f"{'Condition':<28}{'Model':>9}{'Adjusted':>11}")
    lines.append("-" * 48)
    for r in results[:10]:
        marker = " *" if r["changed"] else ""
        lines.append(f"{r['condition']:<28}{r['original']:>8.1%}{r['adjusted']:>10.1%}{marker}")

    changed = [r for r in results if r["changed"]]
    if changed:
        lines.append("")
        lines.append("Adjustments applied (*):")
        for r in changed:
            lines.append(f"  - {r['explanation']}")

    endemic = endemic_conditions(continent, country)
    if endemic:
        lines.append("")
        lines.append(f"Flagged ENDEMIC in {where} - consider even when not top-ranked:")
        for cond, (per100k, note) in sorted(endemic.items()):
            lines.append(f"  - {cond} ({per100k:.0f}/100k)" + (f": {note}" if note else ""))

    lines.append("")
    lines.append("DATA FRESHNESS")
    lines.append("  - " + freshness_line("regional_prevalence"))
    lines.append("")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Regional prevalence adjustment for predictions")
    parser.add_argument("--profile", help="Profile id to take location from")
    parser.add_argument("--continent"); parser.add_argument("--country")
    parser.add_argument("--endemic", action="store_true", help="List endemic conditions for the location")
    args = parser.parse_args()

    continent, country = args.continent or "", args.country or ""
    profile = None
    if args.profile:
        from profiles import get_profile
        profile = get_profile(args.profile)
        if not profile:
            raise SystemExit(f"No profile with id {args.profile!r}")

    if args.endemic:
        if profile:
            from profiles import location_of
            continent, country, _ = location_of(profile)
        found = endemic_conditions(continent, country)
        print(f"Endemic conditions for {country or continent or '(nowhere set)'}:")
        for cond, (per100k, note) in sorted(found.items()) or []:
            print(f"  - {cond} ({per100k:.0f}/100k) {note}")
        if not found:
            print("  (none on file)")
    else:
        demo = {"Tuberculosis": 0.08, "Pneumonia": 0.35, "No Finding": 0.40,
                "Lung_Cancer": 0.05, "Effusion": 0.12}
        results = adjust_predictions(demo, profile=profile, continent=continent, country=country)
        if profile:
            from profiles import location_of
            continent, country, _ = location_of(profile)
        print(format_adjustment_report(results, continent, country))
