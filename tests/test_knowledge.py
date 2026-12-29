from knowledge import CONDITION_INFO, DISCLAIMER, format_condition_info, get_condition_info

# Mirrors training_fusion.CANONICAL_LABELS. Copied rather than imported:
# training_fusion.py imports torch/transformers at module level, and this
# whole test suite is deliberately kept torch-free (see conftest.py).
# If this list and training_fusion.CANONICAL_LABELS drift apart, the
# wiring that renames or adds a class without updating the knowledge base
# won't be caught by this test alone - keep them in sync by hand.
CANONICAL_LABELS = [
    "No Finding", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation",
    "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
    "Calcified_Granuloma", "Granulomatous_Disease", "Bronchiectasis",
    "Hiatal_Hernia", "Pneumoperitoneum", "Pericardial_Effusion",
    "Rib_Fracture", "COPD", "Interstitial_Lung_Disease", "Sarcoidosis",
    "Lung_Cancer", "Metastatic_Disease", "Mediastinal_Mass",
    "Aortic_Aneurysm", "Aortic_Dissection",
    "Pulmonary_Embolism", "Pulmonary_Hypertension",
    "Tuberculosis", "Aspergillosis",
    "ARDS", "Pulmonary_Edema", "Alveolar_Hemorrhage",
    "Organizing_Pneumonia", "Hypersensitivity_Pneumonitis",
    "Lymphangitic_Carcinomatosis", "Lymphadenopathy",
    "Pleural_Plaque", "Pneumoconiosis", "Silicosis", "Asbestosis",
    "Empyema", "Hemothorax", "Chylothorax",
    "Round_Atelectasis", "Mucus_Plugging", "Tree_in_Bud",
    "Cavitary_Lesion", "Cystic_Lung_Disease",
    "Post_Surgical_Changes", "Support_Devices",
    "Pancoast_Tumor", "Diaphragmatic_Hernia",
    "Eventration", "Subcutaneous_Emphysema",
    "Ankylosing_Spondylitis", "Kyphoscoliosis",
    "Thoracic_Spine_Fracture",
]

# bone_xray_training.BONE_LABELS - also torch-free to import normally, but
# listed explicitly here to keep this file's "every label is covered"
# invariant self-contained and obviously correct at a glance.
BONE_LABELS = ["Fracture", "Hardware"]


def test_every_canonical_chest_label_is_covered():
    missing = [label for label in CANONICAL_LABELS if label not in CONDITION_INFO]
    assert not missing, f"knowledge.py is missing entries for: {missing}"


def test_every_bone_label_is_covered():
    missing = [label for label in BONE_LABELS if label not in CONDITION_INFO]
    assert not missing, f"knowledge.py is missing entries for: {missing}"


def test_exact_match_lookup():
    info = get_condition_info("Cardiomegaly")
    assert info["urgency"] == "follow-up"
    assert "enlarged cardiac silhouette" in info["description"].lower()


def test_lookup_is_case_and_whitespace_insensitive():
    a = get_condition_info("Cardiomegaly")
    b = get_condition_info("  cardiomegaly  ")
    c = get_condition_info("CARDIOMEGALY")
    assert a == b == c


def test_free_text_report_lookup_finds_the_most_specific_match():
    report = (
        "FINDINGS: severe cardiomegaly with signs of CHF. "
        "IMPRESSION: Cardiomegaly with pulmonary edema."
    )
    info = get_condition_info(report)
    # "Pulmonary_Edema" (longer, more specific) should win over "Edema"
    # for a report that mentions both - same principle as the
    # map_to_canonical fix in training_fusion.py.
    assert info == get_condition_info("Pulmonary_Edema")


def test_unknown_label_falls_back_to_generic():
    info = get_condition_info("Some Totally Unrecognized Finding Name")
    assert info["urgency"] == "follow-up"
    assert "doesn't have a detailed entry" in info["description"]


def test_empty_label_falls_back_to_generic():
    assert get_condition_info("")["description"] == get_condition_info(None)["description"]


def test_format_condition_info_includes_disclaimer_and_confidence():
    text = format_condition_info("Pneumonia", confidence=0.812)
    assert DISCLAIMER in text
    assert "81.2%" in text
