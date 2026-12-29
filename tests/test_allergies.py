import os

import allergies as al


def test_classes_of_recognizes_class_members():
    assert "penicillin" in al.classes_of("amoxicillin")
    assert "penicillin" in al.classes_of("Amoxicillin Trihydrate")  # salt forms still match
    assert "nsaid" in al.classes_of("ibuprofen")
    assert al.classes_of("some unrelated supplement") == []


def test_direct_match_by_name():
    findings = al.check_drug_against_allergies("Penicillin", ["penicillin"])
    assert len(findings) == 1
    assert findings[0]["kind"] == "direct"
    assert findings[0]["severity"] == al.SEVERITY_HIGH


def test_direct_match_by_class():
    # Patient allergic to "penicillin" (the class), proposed drug is a
    # specific member of that class - still a DIRECT hit, not cross-reactive.
    findings = al.check_drug_against_allergies("amoxicillin", ["penicillin"])
    assert len(findings) == 1
    assert findings[0]["kind"] == "direct"


def test_cross_reactive_match_between_different_classes():
    # Penicillin allergy + a cephalosporin: real but much lower risk than direct.
    findings = al.check_drug_against_allergies("cefazolin", ["penicillin"])
    assert len(findings) == 1
    assert findings[0]["kind"] == "cross-reactive"
    assert findings[0]["severity"] == al.SEVERITY_MODERATE


def test_no_match_returns_empty_list():
    assert al.check_drug_against_allergies("acetaminophen", ["penicillin"]) == []
    assert al.check_drug_against_allergies("amoxicillin", []) == []


def test_findings_are_sorted_direct_and_severity_first():
    # Allergic to both penicillin (-> direct hit on amoxicillin) and, via a
    # separate recorded allergy, something that would only cross-react.
    findings = al.check_drug_against_allergies("amoxicillin", ["carbapenem", "penicillin"])
    assert findings[0]["kind"] == "direct"


def test_screen_profile_combines_allergy_and_interaction_findings():
    profile = {"allergies": ["penicillin"], "medications": ["warfarin"]}
    report = al.screen_profile(profile, ["amoxicillin", "ibuprofen"])

    assert any(f["drug"] == "amoxicillin" for f in report["allergy_findings"])
    assert any(
        {r["drug_a"], r["drug_b"]} == {"warfarin", "ibuprofen"} for r in report["interactions"]
    )
    assert al.DISCLAIMER in report["disclaimers"]


def test_screen_profile_does_not_double_flag_known_drugs_as_unrecognized():
    profile = {"allergies": ["penicillin"], "medications": []}
    report = al.screen_profile(profile, ["amoxicillin"])
    # amoxicillin is recognized by the allergy class table even though it
    # has no drug-drug interaction partner here - it must not also show up
    # as "not recognised", which would contradict the allergy warning above it.
    assert "amoxicillin" not in report["unrecognized"]


def test_csv_override_is_merged_with_builtin_rules(tmp_path):
    os.makedirs("data", exist_ok=True)
    with open(al.CROSS_REACT_CSV, "w", newline="", encoding="utf-8") as f:
        f.write("class_a,class_b,severity,rate,note\n")
        f.write(f"nsaid,opioid,{al.SEVERITY_LOW},unknown,Test-only override row\n")

    rules = al._all_cross_rules()
    assert ("nsaid", "opioid", al.SEVERITY_LOW, "unknown", "Test-only override row") in rules
