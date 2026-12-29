"""
Shared pytest fixtures.

Everything under test here (csv_safety, profiles, allergies, drug_interactions,
epidemiology, formulary, provenance, knowledge) is deliberately pure-stdlib —
no torch/transformers — so this whole suite runs fast, without a GPU, and
without installing the ML stack. Keep it that way: if a test file here needs
`import torch`, it belongs in a slower, separately-run integration suite
instead.
"""
import os
import sys

# Modules under test live at the repo root, one level up from tests/.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path, monkeypatch):
    """Run every test from a throwaway directory.

    profiles.py, allergies.py, drug_interactions.py, formulary.py, and
    provenance.py all read/write CSV/SQLite files under a relative "./data"
    path. Without this, running the suite would create or mutate
    data/profiles.csv etc. in the real checkout. Each test gets its own
    empty directory, so tests never see each other's "stored" data either.
    """
    monkeypatch.chdir(tmp_path)
    yield tmp_path
