"""
Browser-based UI for MedicalAI - Light Weight.
Auto-installs gradio if missing.
Auto-generates default models if none are trained.
"""
import importlib
import os
import subprocess
import sys
import tempfile

from PIL import Image

from allergies import screen_profile, format_report as format_allergy_report
from bone_fracture import infer_bone_fracture, model_available as bone_model_available
from drug_interactions import LEVEL_FROM_STR, check_medication_list, db_available
from drug_interactions import DISCLAIMER as DRUG_DISCLAIMER
from epidemiology import adjust_predictions, format_adjustment_report
from formulary import recommend_for_condition, format_recommendation, write_example_formulary
from knowledge import get_condition_info, DISCLAIMER
from optimize import (
    clear_memory,
    get_available_models,
    get_device,
    infer_blip,
    infer_fusion_detailed,
    infer_fusion_onnx_detailed,
    set_cpu_threads,
)
from profiles import (
    CONTINENTS, PROFILES_PATH, delete_profile, describe_profile, get_profile,
    load_profiles, location_of, save_profile,
)
from provenance import data_status_report

CHECKPOINT_PATH = "./checkpoints/fusion_model.pth"
ONNX_FULL_DIR = "./checkpoints/onnx_full"
DEFAULT_MODEL_DIR = "./models/default"


def _ensure_gradio():
    try:
        return importlib.import_module("gradio")
    except ImportError:
        from rich.console import Console
        console = Console()
        console.print("[yellow]'gradio' is required for the web UI.[/yellow]")
        import questionary
        install = questionary.confirm("Install gradio now?", default=True).ask()
        if not install:
            console.print("[red]gradio is required. Exiting.[/red]")
            sys.exit(1)
        console.print("[cyan]Installing gradio...[/cyan]")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gradio"])
        return importlib.import_module("gradio")


def _ensure_default_models():
    """Generate default ONNX models if none exist at all."""
    if os.path.exists(os.path.join(DEFAULT_MODEL_DIR, "fusion_classifier.onnx")):
        return
    if os.path.exists(CHECKPOINT_PATH):
        return
    print("No models found. Generating default models...")
    subprocess.check_call(
        [sys.executable, "setup_default.py"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print("Default models ready.")


def analyze_vision(image):
    if image is None:
        return "Please upload an X-ray image."
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        path = f.name
        Image.fromarray(image).save(path)
    try:
        caption = infer_blip(path, use_onnx=False)
        return caption
    except Exception as e:
        return f"Error: {e}"
    finally:
        os.unlink(path)
        clear_memory()


def analyze_symptom(image, symptoms, use_onnx, profile_id):
    if image is None:
        return "Please upload an X-ray image.", "", "", "", ""
    if not symptoms:
        symptoms = "No symptoms provided"
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        path = f.name
        Image.fromarray(image).save(path)
    try:
        if use_onnx:
            diagnosis, confidence, probs = infer_fusion_onnx_detailed(path, symptoms)
        else:
            diagnosis, confidence, probs = infer_fusion_detailed(path, symptoms)
        if diagnosis is None:
            return confidence, "No result", "", "", ""

        info = get_condition_info(diagnosis)
        context_lines = [info["description"]]
        if info["common_symptoms"]:
            context_lines.append("Commonly associated with: " + ", ".join(info["common_symptoms"]) + ".")
        context_lines.append(f"Urgency: {info['urgency']}. {info['follow_up']}")
        context_lines.append(DISCLAIMER)

        # Geography and the clinic's own formulary never change which label is
        # shown as "the diagnosis" above - they're always a second, clearly
        # separate panel, per epidemiology.py's own design: never silently
        # rewrite a prediction. Both run whether or not a profile is picked
        # (with no profile they still explain why nothing was adjusted),
        # specifically so the capability is visible before anyone sets one up.
        profile = get_profile(profile_id.strip()) if profile_id and profile_id.strip() else None
        continent, country, _ = location_of(profile) if profile else ("", "", "")
        geo_results = adjust_predictions(probs, profile=profile)
        geo_report = format_adjustment_report(geo_results, continent, country)

        formulary_report = format_recommendation(recommend_for_condition(diagnosis, profile))

        return diagnosis, f"{confidence:.1%}", "\n".join(context_lines), geo_report, formulary_report
    except Exception as e:
        return f"Error: {e}", "", "", "", ""
    finally:
        os.unlink(path)
        clear_memory()


def analyze_medications(meds_text):
    if not meds_text or not meds_text.strip():
        return "Enter medications, one per line or comma-separated."

    meds = [m.strip() for line in meds_text.splitlines() for m in line.split(",") if m.strip()]
    if len(meds) < 2:
        return "Enter at least 2 medications to check for interactions."

    interactions, unrecognized = check_medication_list(meds)

    lines = []
    if interactions:
        for r in sorted(interactions, key=lambda x: LEVEL_FROM_STR.get(x["level"], 0), reverse=True):
            line = f"{r['drug_a']} + {r['drug_b']}: {r['level']}"
            if r.get("note"):
                line += f" — {r['note']}"
            line += f" (source: {r['source']})"
            lines.append(line)
    else:
        lines.append("No known interactions found among these medications.")

    if unrecognized:
        lines.append(f"Not found in the interaction database: {', '.join(unrecognized)}")
    if not db_available():
        lines.append("Using the small built-in reference set only. Run 'python drug_interactions.py --download' for much broader coverage (needs network, one-time).")
    lines.append("")
    lines.append(DRUG_DISCLAIMER)

    return "\n".join(lines)


def analyze_bone(image):
    if image is None:
        return "Please upload an X-ray image."
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        path = f.name
        Image.fromarray(image).save(path)
    try:
        findings, confidences = infer_bone_fracture(path)
        if findings is None:
            return confidences  # "not trained yet" message

        lines = []
        if findings:
            for label in findings:
                info = get_condition_info(label)
                lines.append(f"{label} ({confidences[label]:.1%}): {info['description']}")
        else:
            lines.append("No fracture or hardware detected above threshold.")
        lines.append("")
        lines.append("All confidences: " + ", ".join(f"{k}={v:.1%}" for k, v in confidences.items()))
        lines.append(DISCLAIMER)
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"
    finally:
        os.unlink(path)
        clear_memory()


def _split_list_field(text):
    return [part.strip() for line in (text or "").splitlines() for part in line.split(",") if part.strip()]


def list_profiles_ui():
    found = load_profiles()
    if not found:
        return f"No profiles stored yet in {PROFILES_PATH}. Create one below."
    return "\n\n".join(describe_profile(p) for p in found)


def create_profile_ui(name, age, sex, continent, country, region,
                       allergies_text, medications_text, conditions_text, pregnant, smoker):
    saved = save_profile({
        "display_name": name or "Unnamed",
        "age": age or "",
        "sex": sex or "",
        "continent": continent or "",
        "country": country or "",
        "region": region or "",
        "allergies": "|".join(_split_list_field(allergies_text)),
        "medications": "|".join(_split_list_field(medications_text)),
        "conditions": "|".join(_split_list_field(conditions_text)),
        "pregnant": bool(pregnant),
        "smoker": bool(smoker),
    })
    msg = f"Saved profile {saved['profile_id']}:\n{describe_profile(saved)}"
    return msg, list_profiles_ui()


def delete_profile_ui(profile_id):
    if not profile_id or not profile_id.strip():
        return "Enter a profile ID to delete.", list_profiles_ui()
    ok = delete_profile(profile_id.strip())
    msg = "Deleted." if ok else f"No profile with id {profile_id.strip()!r}"
    return msg, list_profiles_ui()


def analyze_allergy_screen(profile_id, adhoc_allergies, drugs_text):
    drugs = _split_list_field(drugs_text)
    if not drugs:
        return "Enter at least one proposed drug."

    profile = get_profile(profile_id.strip()) if profile_id and profile_id.strip() else None
    if not profile:
        profile = {"allergies": _split_list_field(adhoc_allergies), "medications": []}

    return format_allergy_report(screen_profile(profile, drugs))


def recommend_formulary_ui(condition, profile_id):
    if not condition or not condition.strip():
        return "Enter a condition (e.g. Pneumonia)."
    profile = get_profile(profile_id.strip()) if profile_id and profile_id.strip() else None
    return format_recommendation(recommend_for_condition(condition.strip(), profile))


def init_formulary_ui():
    path = write_example_formulary()
    return f"Wrote an example stock list to {path}. Edit it in a spreadsheet with your clinic's real inventory, or re-run this to reset it."


def main():
    set_cpu_threads()
    _ensure_default_models()
    gr = _ensure_gradio()

    models = get_available_models()
    has_trained = models["trained_pytorch"]
    has_default = models["default_classifier"]
    has_onnx_full = models["onnx_full_pipeline"]

    model_source = "ONNX (full pipeline)" if has_onnx_full else \
                   "Trained PyTorch" if has_trained else \
                   "Default (random weights)" if has_default else \
                   "NOT AVAILABLE"

    print(f"Device: {get_device().upper()}")
    print(f"Model:  {model_source}")
    print()
    print("Launching web UI... open the URL below in your browser.")

    with gr.Blocks(title="MedicalAI - Light Weight") as demo:
        gr.Markdown(
            """
            # MedicalAI - Light Weight
            Upload a chest X-ray for AI-assisted analysis.
            """
        )

        with gr.Tab("Vision - Generate Report"):
            gr.Markdown("Upload an X-ray and get an AI-generated radiology caption.")
            with gr.Row():
                img_in = gr.Image(label="X-ray Image", type="numpy")
            with gr.Row():
                btn_vision = gr.Button("Generate Report", variant="primary")
            with gr.Row():
                caption_out = gr.Textbox(label="Radiology Caption", lines=6)

            btn_vision.click(fn=analyze_vision, inputs=img_in, outputs=caption_out)

        with gr.Tab("Symptom Check - Diagnosis"):
            gr.Markdown("Upload an X-ray, enter symptoms, and get a diagnosis.")
            with gr.Row():
                img_in2 = gr.Image(label="X-ray Image", type="numpy")
            with gr.Row():
                symptoms_in = gr.Textbox(
                    label="Patient Symptoms / Clinical Indication",
                    placeholder="e.g., shortness of breath, cough, fever...",
                    lines=3,
                )
            with gr.Row():
                profile_id_in = gr.Textbox(
                    label="Patient Profile ID (optional — see Patient Profiles tab)",
                    placeholder="e.g. p1",
                )
            with gr.Row():
                onnx_checkbox = gr.Checkbox(
                    label="Use ONNX (no PyTorch backend)",
                    value=has_onnx_full,
                    interactive=has_onnx_full,
                )
            with gr.Row():
                btn_diag = gr.Button("Diagnose", variant="primary")
            with gr.Row():
                with gr.Column():
                    diag_out = gr.Textbox(label="Diagnosis", lines=4)
                    conf_out = gr.Textbox(label="Confidence")
            with gr.Row():
                context_out = gr.Textbox(label="Clinical Context (general education, not a diagnosis)", lines=5)
            with gr.Row():
                geo_out = gr.Textbox(
                    label="Geographic Context (shown with or without a profile — set one to activate it)",
                    lines=8,
                )
            with gr.Row():
                formulary_out = gr.Textbox(
                    label="Formulary / Safety Screen for this diagnosis",
                    lines=10,
                )

            btn_diag.click(
                fn=analyze_symptom,
                inputs=[img_in2, symptoms_in, onnx_checkbox, profile_id_in],
                outputs=[diag_out, conf_out, context_out, geo_out, formulary_out],
            )

        with gr.Tab("Bone X-ray (experimental)"):
            gr.Markdown(
                "Upload an extremity X-ray (hand/leg/hip/shoulder) to screen for fracture or surgical hardware. "
                "**Separate, experimental model** — " +
                ("a trained checkpoint is available." if bone_model_available() else
                 "no trained checkpoint yet. Run `python bone_xray_training.py --mode prepare-data` "
                 "then `--mode train` to enable this tab.")
            )
            with gr.Row():
                bone_img_in = gr.Image(label="Extremity X-ray", type="numpy")
            with gr.Row():
                btn_bone = gr.Button("Screen for Fracture", variant="primary")
            with gr.Row():
                bone_out = gr.Textbox(label="Result (general education, not a diagnosis)", lines=6)

            btn_bone.click(fn=analyze_bone, inputs=bone_img_in, outputs=bone_out)

        with gr.Tab("Medication Check"):
            gr.Markdown(
                "Enter the patient's current medications (one per line, or comma-separated) "
                "to screen for known interactions. " +
                ("Using the full offline database." if db_available() else
                 "Using the small built-in reference set — run `python drug_interactions.py --download` "
                 "once while online for much broader coverage.")
            )
            with gr.Row():
                meds_in = gr.Textbox(
                    label="Current Medications",
                    placeholder="e.g.\nWarfarin\nIbuprofen\nMetoprolol",
                    lines=5,
                )
            with gr.Row():
                btn_meds = gr.Button("Check Interactions", variant="primary")
            with gr.Row():
                meds_out = gr.Textbox(label="Interaction Results (general education, not a diagnosis)", lines=8)

            btn_meds.click(fn=analyze_medications, inputs=meds_in, outputs=meds_out)

        with gr.Tab("Patient Profiles"):
            gr.Markdown(
                f"Profiles are stored locally as plain CSV (`{PROFILES_PATH}`) — never uploaded "
                "anywhere. Delete the file to delete all profile data. A profile's age, sex, "
                "allergies, medications, conditions, and location are what the Symptom Check, "
                "Allergy Screen, and Clinic Formulary tabs personalise against."
            )
            with gr.Row():
                profiles_out = gr.Textbox(label="Stored Profiles", lines=10, value=list_profiles_ui())
            with gr.Row():
                btn_refresh_profiles = gr.Button("Refresh List")
            btn_refresh_profiles.click(fn=list_profiles_ui, outputs=profiles_out)

            gr.Markdown("### Create / Update a Profile")
            with gr.Row():
                name_in = gr.Textbox(label="Name")
                age_in = gr.Textbox(label="Age")
                sex_in = gr.Textbox(label="Sex")
            with gr.Row():
                continent_in = gr.Dropdown(label="Continent", choices=CONTINENTS, value=None)
                country_in = gr.Textbox(label="Country")
                region_in = gr.Textbox(label="Region / State (optional)")
            with gr.Row():
                allergies_in = gr.Textbox(label="Allergies (comma or newline separated)", lines=2)
                medications_in = gr.Textbox(label="Current Medications (comma or newline separated)", lines=2)
                conditions_in = gr.Textbox(label="Chronic Conditions (comma or newline separated)", lines=2)
            with gr.Row():
                pregnant_in = gr.Checkbox(label="Pregnant")
                smoker_in = gr.Checkbox(label="Smoker")
            with gr.Row():
                btn_save_profile = gr.Button("Save Profile", variant="primary")
            with gr.Row():
                save_profile_out = gr.Textbox(label="Result", lines=6)

            btn_save_profile.click(
                fn=create_profile_ui,
                inputs=[name_in, age_in, sex_in, continent_in, country_in, region_in,
                        allergies_in, medications_in, conditions_in, pregnant_in, smoker_in],
                outputs=[save_profile_out, profiles_out],
            )

            gr.Markdown("### Delete a Profile")
            with gr.Row():
                delete_id_in = gr.Textbox(label="Profile ID to delete", placeholder="e.g. p1")
                btn_delete_profile = gr.Button("Delete")
            with gr.Row():
                delete_profile_out = gr.Textbox(label="Result")

            btn_delete_profile.click(
                fn=delete_profile_ui, inputs=delete_id_in, outputs=[delete_profile_out, profiles_out],
            )

        with gr.Tab("Allergy & Drug Safety Screen"):
            gr.Markdown(
                "Screen proposed drugs against a patient's allergies (direct and cross-reactive) "
                "and their current medications (drug-drug interactions)."
            )
            with gr.Row():
                allergy_profile_in = gr.Textbox(label="Patient Profile ID (optional)", placeholder="e.g. p1")
                adhoc_allergies_in = gr.Textbox(
                    label="Or: ad-hoc allergies if no profile (comma-separated)",
                    placeholder="penicillin, sulfa",
                )
            with gr.Row():
                proposed_drugs_in = gr.Textbox(
                    label="Proposed Drugs",
                    placeholder="e.g.\nAmoxicillin\nIbuprofen",
                    lines=3,
                )
            with gr.Row():
                btn_screen = gr.Button("Screen", variant="primary")
            with gr.Row():
                screen_out = gr.Textbox(label="Result (general education, not a diagnosis)", lines=12)

            btn_screen.click(
                fn=analyze_allergy_screen,
                inputs=[allergy_profile_in, adhoc_allergies_in, proposed_drugs_in],
                outputs=screen_out,
            )

        with gr.Tab("Clinic Formulary"):
            gr.Markdown(
                "Narrows the clinic's own in-stock medicines to what's plausible for a condition, "
                "and flags anything that would be contraindicated for a selected patient. This is a "
                "stock-availability and safety screen, **not a prescription** — no doses, routes, "
                "or durations."
            )
            with gr.Row():
                btn_init_formulary = gr.Button("Load Example Stock List (first-time setup)")
                init_formulary_out = gr.Textbox(label="", lines=2)
            btn_init_formulary.click(fn=init_formulary_ui, outputs=init_formulary_out)

            with gr.Row():
                condition_in = gr.Textbox(label="Condition", placeholder="e.g. Pneumonia")
                formulary_profile_in = gr.Textbox(label="Patient Profile ID (optional)", placeholder="e.g. p1")
            with gr.Row():
                btn_formulary = gr.Button("Shortlist", variant="primary")
            with gr.Row():
                formulary_tab_out = gr.Textbox(label="Result (not a prescription)", lines=14)

            btn_formulary.click(
                fn=recommend_formulary_ui, inputs=[condition_in, formulary_profile_in], outputs=formulary_tab_out,
            )

        with gr.Tab("System Info"):
            gr.Markdown(f"""
            **Device:** `{get_device().upper()}`
            **Model:** `{model_source}`
            **Trained checkpoint:** {'Yes' if has_trained else 'No'}
            **ONNX full pipeline:** {'Yes' if has_onnx_full else 'No'}
            **Default model:** {'Yes' if has_default else 'No'}
            **Dataset:** `{os.path.abspath('./data/dataset.csv')}`

            ### 3 ways to improve accuracy
            1. **Train** — `python training.py --mode prepare-data && python training.py --mode train`
            2. **Update** — `python update.py --models` (downloads pre-trained model from Hugging Face)
            3. **Export to ONNX** — `python quantization.py --mode export-full`
            """)
            gr.Markdown("### Data Freshness & Licensing")
            gr.Textbox(label="", value=data_status_report(), lines=10, interactive=False)

    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
