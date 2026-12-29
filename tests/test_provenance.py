from datetime import datetime, timedelta, timezone

import pytest

import provenance as prov


def test_check_source_allowed_accepts_a_known_host():
    entry = prov.check_source_allowed("http://ddinter.scbdd.com/static/media/download/x.csv")
    assert entry["name"] == "DDInter 2.0"
    assert entry["commercial_use"] is False


def test_check_source_allowed_rejects_unknown_hosts():
    with pytest.raises(prov.UntrustedSourceError):
        prov.check_source_allowed("https://evil.example.com/drug_data.csv")


def test_sha256_bytes_is_deterministic():
    assert prov.sha256_bytes(b"hello") == prov.sha256_bytes(b"hello")
    assert prov.sha256_bytes(b"hello") != prov.sha256_bytes(b"goodbye")


def test_record_pull_and_get_pull_round_trip():
    row = prov.record_pull(
        "drug_interactions",
        "http://ddinter.scbdd.com/static/media/download/x.csv",
        row_count=1234,
        payload=b"fake csv bytes",
    )
    assert row["dataset"] == "drug_interactions"
    assert row["row_count"] == "1234"
    assert row["sha256"] == prov.sha256_bytes(b"fake csv bytes")

    fetched = prov.get_pull("drug_interactions")
    assert fetched == row


def test_record_pull_rejects_an_untrusted_source():
    with pytest.raises(prov.UntrustedSourceError):
        prov.record_pull("drug_interactions", "https://evil.example.com/data.csv", row_count=1)


def test_a_dataset_never_pulled_is_not_stale():
    assert prov.get_pull("never_pulled_anything") is None
    assert prov.is_stale("never_pulled_anything") is False
    assert "NOT INSTALLED" in prov.freshness_line("never_pulled_anything")


def test_freshly_pulled_dataset_is_not_stale():
    prov.record_pull("drug_interactions", "http://ddinter.scbdd.com/x.csv", row_count=1)
    assert prov.is_stale("drug_interactions") is False
    line = prov.freshness_line("drug_interactions")
    assert "OUT OF DATE" not in line


def test_an_old_pull_is_reported_stale(monkeypatch):
    prov.record_pull("drug_interactions", "http://ddinter.scbdd.com/x.csv", row_count=1)

    # Backdate the manifest's fetched_at past drug_interactions' 180-day
    # staleness window without waiting 180 days for a real clock to pass.
    rows = prov._read_manifest()
    old = (datetime.now(timezone.utc) - timedelta(days=200)).isoformat(timespec="seconds")
    for row in rows:
        if row["dataset"] == "drug_interactions":
            row["fetched_at"] = old
    prov._write_manifest(rows)

    assert prov.is_stale("drug_interactions") is True
    assert "OUT OF DATE" in prov.freshness_line("drug_interactions")


def test_re_pulling_a_dataset_replaces_its_old_row():
    prov.record_pull("drug_interactions", "http://ddinter.scbdd.com/x.csv", row_count=1)
    prov.record_pull("drug_interactions", "http://ddinter.scbdd.com/x.csv", row_count=2)
    all_rows = [r for r in prov.all_pulls() if r["dataset"] == "drug_interactions"]
    assert len(all_rows) == 1
    assert all_rows[0]["row_count"] == "2"


def test_data_status_report_flags_non_commercial_licenses():
    prov.record_pull("drug_interactions", "http://ddinter.scbdd.com/x.csv", row_count=1)
    report = prov.data_status_report()
    assert prov.GLOBAL_DISCLAIMER in report
    assert "NON-COMMERCIAL" in report
