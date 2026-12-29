import drug_interactions as di


def test_normalize_name():
    assert di.normalize_name("  Warfarin  ") == "warfarin"
    assert di.normalize_name("WARFARIN") == "warfarin"
    assert di.normalize_name("multi   space") == "multi space"


def test_db_not_available_in_a_fresh_environment():
    # The isolated_cwd fixture guarantees no data/drug_interactions.db
    # exists here - this is the state every fresh install starts in.
    assert di.db_available() is False


def test_seed_set_has_a_known_major_interaction():
    result = di.check_interaction("Warfarin", "Ibuprofen")
    assert result is not None
    assert result["level"] == "Major"
    assert result["source"] == "built-in reference set"


def test_seed_set_lookup_is_order_independent():
    a = di.check_interaction("Warfarin", "Ibuprofen")
    b = di.check_interaction("Ibuprofen", "Warfarin")
    assert a == b


def test_unknown_pair_returns_none():
    assert di.check_interaction("Totally Fake Drug One", "Totally Fake Drug Two") is None


def test_check_medication_list_covers_every_pair():
    interactions, unrecognized = di.check_medication_list(
        ["Warfarin", "Ibuprofen", "Nonexistent Drug XYZ"]
    )
    pairs = {frozenset((r["drug_a"], r["drug_b"])) for r in interactions}
    assert frozenset(("Warfarin", "Ibuprofen")) in pairs
    assert "Nonexistent Drug XYZ" in unrecognized
    # A drug involved in a found interaction must never also be reported
    # "unrecognized" - that would contradict the warning right above it.
    assert "Warfarin" not in unrecognized
    assert "Ibuprofen" not in unrecognized


def test_check_medication_list_needs_at_least_two_names():
    interactions, unrecognized = di.check_medication_list(["Warfarin"])
    assert interactions == []


def test_level_maps_are_consistent():
    for name, value in di.LEVEL_FROM_STR.items():
        assert di.LEVEL_NAMES[value] == name
