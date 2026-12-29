import os

import formulary as fm


def test_load_formulary_empty_when_no_file():
    assert fm.load_formulary() == []


def test_write_example_formulary_then_load():
    path = fm.write_example_formulary()
    assert os.path.exists(path)
    stock = fm.load_formulary()
    assert len(stock) > 0
    amox = next(item for item in stock if item["drug_name"] == "amoxicillin")
    assert "penicillin" in amox["classes"]
    assert amox["quantity"] > 0


def test_classes_for_condition_known_and_unknown():
    assert "penicillin" in fm.classes_for_condition("Pneumonia")
    assert fm.classes_for_condition("No Finding") == []
    assert fm.classes_for_condition("Totally Unmapped Condition") == []


def test_indications_csv_override(tmp_path):
    os.makedirs("data", exist_ok=True)
    with open(fm.INDICATIONS_CSV, "w", newline="", encoding="utf-8") as f:
        f.write("condition,drug_classes\n")
        f.write("No Finding,penicillin|macrolide\n")

    # A clinic's own override must win over the built-in table, even when
    # the built-in table explicitly says "no drugs for this condition".
    assert fm.classes_for_condition("No Finding") == ["penicillin", "macrolide"]


def test_recommend_for_condition_with_no_indication():
    result = fm.recommend_for_condition("No Finding")
    assert result["no_drug_indication"] is True
    assert result["available"] == result["blocked"] == result["missing"] == []


def test_recommend_for_condition_with_empty_formulary_reports_everything_missing():
    result = fm.recommend_for_condition("Pneumonia", formulary=[])
    assert result["no_drug_indication"] is False
    assert result["available"] == []
    assert result["blocked"] == []
    assert set(result["missing"]) == set(fm.INDICATIONS["Pneumonia"])


def test_recommend_for_condition_flags_allergy_conflict():
    fm.write_example_formulary()
    stock = fm.load_formulary()
    profile = {"allergies": ["penicillin"], "medications": []}

    result = fm.recommend_for_condition("Pneumonia", profile, stock)
    blocked_names = {item["drug_name"] for item in result["blocked"]}
    assert "amoxicillin" in blocked_names
    assert all(
        any(r["type"] == "allergy" for r in item["reasons"])
        for item in result["blocked"] if item["drug_name"] == "amoxicillin"
    )


def test_recommend_for_condition_flags_interaction_conflict():
    fm.write_example_formulary()
    stock = fm.load_formulary()
    profile = {"allergies": [], "medications": ["warfarin"]}

    result = fm.recommend_for_condition("Pneumonia", profile, stock)
    blocked_names = {item["drug_name"] for item in result["blocked"]}
    # ciprofloxacin is in the example stock and has a documented Major
    # interaction with warfarin in the built-in seed set.
    assert "ciprofloxacin" in blocked_names


def test_recommend_for_condition_without_a_profile_has_no_conflicts_flagged():
    fm.write_example_formulary()
    stock = fm.load_formulary()
    result = fm.recommend_for_condition("Pneumonia", profile=None, formulary=stock)
    assert result["blocked"] == []
    assert len(result["available"]) > 0


def test_format_recommendation_includes_disclaimers():
    result = fm.recommend_for_condition("No Finding")
    text = fm.format_recommendation(result)
    assert fm.DISCLAIMER in text


def test_format_recommendation_explains_when_every_option_is_blocked():
    fm.write_example_formulary()
    stock = fm.load_formulary()
    # Allergic to every antibiotic class actually in the example stock.
    profile = {"allergies": ["penicillin", "macrolide", "cephalosporin", "tetracycline",
                              "fluoroquinolone"], "medications": []}
    result = fm.recommend_for_condition("Pneumonia", profile, stock)
    assert result["available"] == []
    assert len(result["blocked"]) > 0
    text = fm.format_recommendation(result)
    assert "does NOT mean withhold treatment" in text
