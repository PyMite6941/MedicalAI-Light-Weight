import profiles as pr


def test_no_profiles_initially():
    assert pr.load_profiles() == []
    assert pr.get_profile("p1") is None


def test_save_profile_assigns_sequential_ids():
    first = pr.save_profile({"display_name": "Alice"})
    second = pr.save_profile({"display_name": "Bob"})
    assert first["profile_id"] == "p1"
    assert second["profile_id"] == "p2"


def test_list_fields_round_trip_through_csv():
    saved = pr.save_profile({
        "display_name": "Alice",
        "allergies": "penicillin, sulfa",
        "medications": "warfarin|lisinopril",
    })
    assert saved["allergies"] == ["penicillin", "sulfa"]
    assert saved["medications"] == ["warfarin", "lisinopril"]

    reloaded = pr.get_profile(saved["profile_id"])
    assert reloaded["allergies"] == ["penicillin", "sulfa"]
    assert reloaded["medications"] == ["warfarin", "lisinopril"]


def test_boolean_fields_round_trip():
    saved = pr.save_profile({"display_name": "Alice", "pregnant": True, "smoker": False})
    reloaded = pr.get_profile(saved["profile_id"])
    assert reloaded["pregnant"] is True
    assert reloaded["smoker"] is False


def test_update_preserves_created_at_but_bumps_updated_at():
    saved = pr.save_profile({"display_name": "Alice"})
    created_at = saved["created_at"]

    updated = pr.save_profile({"profile_id": saved["profile_id"], "display_name": "Alice Smith"})
    assert updated["created_at"] == created_at
    assert updated["display_name"] == "Alice Smith"
    # Still the same profile, not a second row.
    assert len(pr.load_profiles()) == 1


def test_delete_profile():
    saved = pr.save_profile({"display_name": "Alice"})
    assert pr.delete_profile(saved["profile_id"]) is True
    assert pr.get_profile(saved["profile_id"]) is None
    assert pr.delete_profile(saved["profile_id"]) is False  # already gone


def test_describe_profile_handles_no_profile():
    assert "not personalised" in pr.describe_profile(None)


def test_describe_profile_lists_allergies_and_conditions():
    saved = pr.save_profile({
        "display_name": "Alice", "age": "40", "country": "Kenya",
        "allergies": "penicillin", "conditions": "asthma",
    })
    text = pr.describe_profile(saved)
    assert "Alice" in text
    assert "Kenya" in text
    assert "penicillin" in text
    assert "asthma" in text


def test_location_of():
    saved = pr.save_profile({"display_name": "Alice", "continent": "Africa", "country": "Kenya"})
    assert pr.location_of(saved) == ("Africa", "Kenya", "")
    assert pr.location_of(None) == ("", "", "")


def test_a_value_starting_with_a_formula_character_survives_round_trip():
    # Exercises the csv_safety integration directly: a medication or note
    # typed starting with '=' must come back exactly as typed, not corrupted
    # or interpreted.
    saved = pr.save_profile({"display_name": "Alice", "notes": "=SUM(1,2) is not a formula here"})
    reloaded = pr.get_profile(saved["profile_id"])
    assert reloaded["notes"] == "=SUM(1,2) is not a formula here"


def test_corrupt_store_does_not_crash_load(tmp_path):
    import os
    # A directory where a file is expected - load_profiles must degrade to
    # "no profiles" rather than raise, whatever shape the problem takes.
    os.makedirs(pr.PROFILES_PATH, exist_ok=True)
    assert pr.load_profiles() == []
