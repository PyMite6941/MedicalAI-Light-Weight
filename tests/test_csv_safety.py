from csv_safety import desanitize_cell, desanitize_row, is_dangerous, sanitize_cell, sanitize_row

ROUND_TRIP_CASES = [
    "hello",
    "normal text",
    "",
    "=SUM(A1)",
    "+1",
    "-1",
    "@foo",
    "\tfoo",
    "\rfoo",
    "'hello",
    "'=foo",          # the original bug: a literal quote immediately followed by '='
    "''already-doubled",
    "'''triple",
    "=HYPERLINK(\"http://evil\", \"click\")",
    "warfarin",
]


def test_round_trip_every_case():
    for case in ROUND_TRIP_CASES:
        sanitized = sanitize_cell(case)
        assert desanitize_cell(sanitized) == case, f"round-trip broke for {case!r} -> {sanitized!r}"


def test_none_becomes_empty_string():
    assert sanitize_cell(None) == ""


def test_dangerous_values_are_guarded_on_write():
    for value in ("=1+1", "+1", "-1", "@cmd", "\t1", "\r1"):
        sanitized = sanitize_cell(value)
        assert sanitized.startswith("'")
        assert not is_dangerous(sanitized), "a guarded cell must not still look like a formula"


def test_is_dangerous():
    assert is_dangerous("=1+1")
    assert is_dangerous("+1")
    assert is_dangerous("-1")
    assert is_dangerous("@cmd")
    assert not is_dangerous("hello")
    assert not is_dangerous("'hello")  # a leading quote alone does not trigger formula evaluation
    assert not is_dangerous(123)  # non-strings are never "dangerous"


def test_non_string_values_are_stringified():
    assert sanitize_cell(123) == "123"
    assert desanitize_cell(sanitize_cell(123)) == "123"


def test_row_round_trip():
    row = {"name": "=EVIL()", "note": "fine", "empty": None}
    sanitized = sanitize_row(row)
    assert sanitized["name"] == "'=EVIL()"
    assert sanitized["note"] == "fine"
    assert sanitized["empty"] == ""

    restored = desanitize_row(sanitized)
    assert restored["name"] == "=EVIL()"
    assert restored["note"] == "fine"
    assert restored["empty"] == ""
