import math
import os

import epidemiology as epi


def test_prevalence_for_prefers_country_over_continent():
    # Thailand has its own seeded row; it must win over the broader Asia figure.
    result = epi.prevalence_for("Tuberculosis", continent="Asia", country="Thailand")
    assert result is not None
    per100k, endemic, note = result
    assert per100k == 143.0
    assert endemic is True


def test_prevalence_for_falls_back_to_continent():
    result = epi.prevalence_for("Tuberculosis", continent="Africa", country="Nowhereland")
    assert result is not None
    assert result[0] == 212.0


def test_prevalence_for_unknown_condition_or_place_is_none():
    assert epi.prevalence_for("Totally Unknown Condition", continent="Asia") is None
    assert epi.prevalence_for("Tuberculosis", continent="Antarctica") is None


def test_no_adjustment_without_a_location():
    prob, explanation = epi.adjust_probability("Tuberculosis", 0.08)
    assert prob == 0.08
    assert explanation is None


def test_no_adjustment_for_a_condition_with_no_regional_data():
    prob, explanation = epi.adjust_probability("No Finding", 0.5, country="Thailand")
    assert prob == 0.5
    assert explanation is None


def test_damped_shift_matches_the_documented_formula():
    # Reproduce adjust_probability's own math independently, so a refactor
    # that silently changes the formula (not just its implementation) fails
    # this test even if it still "runs".
    probability = 0.08
    per100k, train_rate, damping = 143.0, 3.0, 0.5
    p_region, p_train = per100k / 100_000.0, train_rate / 100_000.0
    odds = lambda p: p / (1 - p)
    expected_logit = math.log(odds(probability)) + damping * math.log(odds(p_region) / odds(p_train))
    expected = 1.0 / (1.0 + math.exp(-expected_logit))

    adjusted, explanation = epi.adjust_probability(
        "Tuberculosis", probability, country="Thailand", damping=damping
    )
    assert adjusted == expected
    assert explanation is not None
    assert "Thailand" in explanation


def test_higher_damping_produces_a_larger_shift_in_an_endemic_region():
    low, _ = epi.adjust_probability("Tuberculosis", 0.08, country="Thailand", damping=0.2)
    high, _ = epi.adjust_probability("Tuberculosis", 0.08, country="Thailand", damping=1.0)
    # Thailand has much higher TB prevalence than the training population,
    # so a stronger (higher-damping) correction must push the probability
    # further upward, never down or unchanged.
    assert 0.08 < low < high


def test_adjust_predictions_returns_original_and_adjusted_for_every_class():
    predictions = {"Tuberculosis": 0.08, "No Finding": 0.40}
    results = epi.adjust_predictions(predictions, country="Thailand")
    by_condition = {r["condition"]: r for r in results}

    assert by_condition["Tuberculosis"]["changed"] is True
    assert by_condition["Tuberculosis"]["adjusted"] > by_condition["Tuberculosis"]["original"]
    assert by_condition["No Finding"]["changed"] is False
    assert by_condition["No Finding"]["adjusted"] == by_condition["No Finding"]["original"]


def test_adjust_predictions_reads_location_from_a_profile():
    profile = {"continent": "Africa", "country": "Kenya", "region": ""}
    results = epi.adjust_predictions({"Tuberculosis": 0.08}, profile=profile)
    assert results[0]["changed"] is True
    assert "Kenya" in results[0]["explanation"]


def test_endemic_conditions_lookup():
    found = epi.endemic_conditions(country="Kenya")
    assert "Tuberculosis" in found


def test_csv_override_takes_precedence_over_seed_data():
    os.makedirs("data", exist_ok=True)
    with open(epi.PREVALENCE_CSV, "w", newline="", encoding="utf-8") as f:
        f.write("scope,region,condition,prevalence_per_100k,endemic,note\n")
        f.write("country,Thailand,Tuberculosis,999,false,Overridden for a test\n")

    result = epi.prevalence_for("Tuberculosis", country="Thailand")
    assert result == (999.0, False, "Overridden for a test")


def test_format_adjustment_report_without_location_says_so():
    results = epi.adjust_predictions({"Tuberculosis": 0.08})
    report = epi.format_adjustment_report(results, "", "")
    assert "No location set" in report
    assert epi.DISCLAIMER in report
