import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import psutil

from drug_interactions import check_medication_list, db_available as drug_db_available
from knowledge import get_condition_info
from optimize import (
    clear_memory,
    get_available_models,
    get_device,
    get_memory_usage,
    infer_blip,
    infer_fusion_detailed,
    infer_fusion_onnx_detailed,
    set_cpu_threads,
)

DEFAULT_MODEL_DIR = "./models/default"
CHECKPOINT_PATH = "./checkpoints/fusion_model.pth"
ONNX_FULL_DIR = "./checkpoints/onnx_full"
FUSION_ONNX_DIR = "./checkpoints/onnx"

def _ensure_default_models():
    if os.path.exists(os.path.join(DEFAULT_MODEL_DIR, "fusion_classifier.onnx")):
        return
    if os.path.exists(CHECKPOINT_PATH):
        return
    print("No models found. Generating default models...")
    subprocess.check_call(
        [sys.executable, "setup_default.py"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

def _get_model_source():
    models = get_available_models()
    if models["onnx_full_pipeline"]:
        return "ONNX (full pipeline)"
    if models["trained_pytorch"]:
        return "Trained PyTorch"
    if models["default_classifier"]:
        return "Default (random weights)"
    return "NOT AVAILABLE"

# ── FastAPI App (lazy-loaded) ────────────────────────────────

app = None
_executor = None

def _get_app():
    global app, _executor
    if app is not None:
        return app

    import asyncio
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import asynccontextmanager
    from typing import Optional

    from fastapi import FastAPI, File, Form, UploadFile, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    _executor = ThreadPoolExecutor(max_workers=2)

    @asynccontextmanager
    async def _app_lifespan(fapp: FastAPI):
        set_cpu_threads()
        _ensure_default_models()
        yield
        clear_memory()

    a = FastAPI(
        title="MedicalAI - Light Weight API",
        description="REST API for chest X-ray analysis. Upload images for radiology captions or symptom-based diagnosis.",
        version="1.0.0",
        lifespan=_app_lifespan,
    )

    a.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    class HealthResponse(BaseModel):
        model_config = {"protected_namespaces": ()}
        status: str
        device: str
        model_source: str
        memory: dict
        models: dict
        onnx_providers: list
        cpu_threads: int

    class VisionResponse(BaseModel):
        caption: str
        inference_time_ms: float

    class SymptomResponse(BaseModel):
        diagnosis: str
        confidence: float
        inference_time_ms: float
        description: str
        urgency: str
        follow_up: str
        geographic_context: Optional[str] = None
        formulary_screen: Optional[str] = None

    class InteractionRequest(BaseModel):
        medications: list[str]

    class InteractionCheckResponse(BaseModel):
        interactions: list
        unrecognized: list
        full_database_used: bool
        disclaimer: str

    class ProfileIn(BaseModel):
        profile_id: Optional[str] = None
        display_name: str = ""
        age: str = ""
        sex: str = ""
        continent: str = ""
        country: str = ""
        region: str = ""
        allergies: str = ""     # comma- or pipe-delimited; see profiles.py
        medications: str = ""
        conditions: str = ""
        pregnant: bool = False
        smoker: bool = False

    class ProfileOut(BaseModel):
        profile_id: str
        display_name: str = ""
        age: str = ""
        sex: str = ""
        continent: str = ""
        country: str = ""
        region: str = ""
        allergies: list[str] = []
        medications: list[str] = []
        conditions: list[str] = []
        pregnant: bool = False
        smoker: bool = False
        notes: str = ""
        created_at: str = ""
        updated_at: str = ""

    class AllergyScreenRequest(BaseModel):
        profile_id: Optional[str] = None
        adhoc_allergies: list[str] = []
        drugs: list[str]

    class AllergyScreenResponse(BaseModel):
        allergy_findings: list
        interactions: list
        unrecognized: list
        checked_against: dict
        disclaimers: list[str]
        data_freshness: list[str]

    class FormularyRequest(BaseModel):
        condition: str
        profile_id: Optional[str] = None

    class FormularyResponse(BaseModel):
        condition: str
        available: list
        blocked: list
        missing: list
        no_drug_indication: bool
        message: str

    @a.get("/health", response_model=HealthResponse)
    @a.get("/api/health", response_model=HealthResponse)
    async def health():
        from optimize import device_summary
        models = get_available_models()
        summary = device_summary()
        return HealthResponse(
            status="ok",
            device=get_device().upper(),
            model_source=_get_model_source(),
            memory=get_memory_usage(),
            models=models,
            onnx_providers=summary["onnx_providers"],
            cpu_threads=summary["cpu_threads"],
        )

    @a.post("/api/vision", response_model=VisionResponse)
    async def analyze_vision(file: UploadFile = File(...)):
        ext = Path(file.filename).suffix if file.filename else ".jpg"
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
            content = await file.read()
            f.write(content)
            path = f.name
        loop = asyncio.get_event_loop()
        try:
            t0 = time.perf_counter()
            caption = await loop.run_in_executor(_executor, infer_blip, path, False)
            elapsed = (time.perf_counter() - t0) * 1000
            return VisionResponse(caption=caption, inference_time_ms=round(elapsed, 1))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            os.unlink(path)
            await loop.run_in_executor(None, clear_memory)

    @a.post("/api/symptom-check", response_model=SymptomResponse)
    async def analyze_symptom(
        file: UploadFile = File(...),
        symptoms: str = Form("No symptoms provided"),
        use_onnx: Optional[bool] = None,
        profile_id: Optional[str] = Form(None),
    ):
        ext = Path(file.filename).suffix if file.filename else ".jpg"
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
            content = await file.read()
            f.write(content)
            path = f.name
        loop = asyncio.get_event_loop()
        try:
            if use_onnx is None:
                models = get_available_models()
                use_onnx = models.get("onnx_full_pipeline", False)

            t0 = time.perf_counter()
            if use_onnx:
                diagnosis, confidence, probs = await loop.run_in_executor(
                    _executor, infer_fusion_onnx_detailed, path, symptoms
                )
            else:
                diagnosis, confidence, probs = await loop.run_in_executor(
                    _executor, infer_fusion_detailed, path, symptoms
                )
            elapsed = (time.perf_counter() - t0) * 1000

            if diagnosis is None:
                raise HTTPException(status_code=500, detail=confidence)

            info = get_condition_info(diagnosis)

            # Geography and the clinic's own formulary never change which
            # label is returned as "diagnosis" above - always a separate,
            # clearly-labeled field, per epidemiology.py's own design: never
            # silently rewrite a prediction. Only computed when a profile_id
            # is actually given, unlike the CLI/web UI (which show them
            # unconditionally to make the feature discoverable) - an API
            # client already knows the feature exists and gets a leaner
            # response without it.
            geographic_context = None
            formulary_screen = None
            if profile_id:
                from epidemiology import adjust_predictions, format_adjustment_report
                from formulary import recommend_for_condition, format_recommendation
                from profiles import get_profile, location_of

                profile = get_profile(profile_id)
                continent, country, _ = location_of(profile) if profile else ("", "", "")
                geo_results = await loop.run_in_executor(
                    _executor, adjust_predictions, probs, profile
                )
                geographic_context = format_adjustment_report(geo_results, continent, country)
                formulary_result = await loop.run_in_executor(
                    _executor, recommend_for_condition, diagnosis, profile
                )
                formulary_screen = format_recommendation(formulary_result)

            return SymptomResponse(
                diagnosis=diagnosis,
                confidence=round(confidence, 4),
                inference_time_ms=round(elapsed, 1),
                description=info["description"],
                urgency=info["urgency"],
                follow_up=info["follow_up"],
                geographic_context=geographic_context,
                formulary_screen=formulary_screen,
            )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            os.unlink(path)
            await loop.run_in_executor(None, clear_memory)

    @a.get("/api/models")
    async def list_models():
        return get_available_models()

    @a.get("/api/profiles", response_model=list[ProfileOut])
    async def list_profiles_api():
        from profiles import load_profiles
        return [ProfileOut(**p) for p in load_profiles()]

    @a.get("/api/profiles/{profile_id}", response_model=ProfileOut)
    async def get_profile_api(profile_id: str):
        from profiles import get_profile
        profile = get_profile(profile_id)
        if not profile:
            raise HTTPException(status_code=404, detail=f"No profile with id {profile_id!r}")
        return ProfileOut(**profile)

    @a.post("/api/profiles", response_model=ProfileOut)
    async def save_profile_api(req: ProfileIn):
        from profiles import save_profile
        saved = save_profile(req.model_dump())
        return ProfileOut(**saved)

    @a.delete("/api/profiles/{profile_id}")
    async def delete_profile_api(profile_id: str):
        from profiles import delete_profile
        if not delete_profile(profile_id):
            raise HTTPException(status_code=404, detail=f"No profile with id {profile_id!r}")
        return {"deleted": True}

    @a.post("/api/allergy-screen", response_model=AllergyScreenResponse)
    async def allergy_screen_api(req: AllergyScreenRequest):
        from allergies import screen_profile
        from profiles import get_profile

        if not req.drugs:
            raise HTTPException(status_code=400, detail="Provide at least one proposed drug.")

        profile = get_profile(req.profile_id) if req.profile_id else None
        if not profile:
            profile = {"allergies": req.adhoc_allergies, "medications": []}

        loop = asyncio.get_event_loop()
        report = await loop.run_in_executor(_executor, screen_profile, profile, req.drugs)
        return AllergyScreenResponse(**report)

    @a.post("/api/formulary", response_model=FormularyResponse)
    async def formulary_api(req: FormularyRequest):
        from formulary import recommend_for_condition
        from profiles import get_profile

        if not req.condition.strip():
            raise HTTPException(status_code=400, detail="Provide a condition.")

        profile = get_profile(req.profile_id) if req.profile_id else None
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            _executor, recommend_for_condition, req.condition.strip(), profile
        )
        return FormularyResponse(**result)

    @a.post("/api/check-interactions", response_model=InteractionCheckResponse)
    async def check_interactions(req: InteractionRequest):
        from drug_interactions import DISCLAIMER as DRUG_DISCLAIMER
        if len(req.medications) < 2:
            raise HTTPException(status_code=400, detail="Provide at least 2 medications.")
        loop = asyncio.get_event_loop()
        interactions, unrecognized = await loop.run_in_executor(
            _executor, check_medication_list, req.medications
        )
        return InteractionCheckResponse(
            interactions=interactions,
            unrecognized=unrecognized,
            full_database_used=drug_db_available(),
            disclaimer=DRUG_DISCLAIMER,
        )

    app = a
    return app

# ── Original CLI Modes ──────────────────────────────────────

def quantize_fusion():
    from optimize import quantize_fusion as _do
    _do()

def export_full():
    from optimize import export_full_fusion_onnx
    export_full_fusion_onnx()

def quantize_blip():
    from optimize import quantize_blip as _do
    _do()

def quantize_int8():
    """Apply INT8 dynamic quantization to any ONNX models that exist but
    haven't been quantized yet (does not export anything new)."""
    from rich.console import Console
    from optimize import quantize_onnx_model
    console = Console()

    targets = [
        os.path.join(FUSION_ONNX_DIR, "fusion_classifier.onnx"),
        os.path.join(ONNX_FULL_DIR, "fusion_full.onnx"),
        os.path.join(DEFAULT_MODEL_DIR, "fusion_classifier.onnx"),
        os.path.join(DEFAULT_MODEL_DIR, "fusion_full.onnx"),
    ]
    blip_onnx_dir = "./blip-xray-finetuned/onnx"
    if os.path.isdir(blip_onnx_dir):
        targets += [
            os.path.join(blip_onnx_dir, f)
            for f in os.listdir(blip_onnx_dir)
            if f.endswith(".onnx") and not f.endswith(".int8.onnx")
        ]

    found = False
    for path in targets:
        if not os.path.exists(path):
            continue
        found = True
        int8_path = path.replace(".onnx", ".int8.onnx")
        if os.path.exists(int8_path):
            console.print(f"[dim]Already quantized: {int8_path}[/dim]")
            continue
        console.print(f"[cyan]Quantizing {path}...[/cyan]")
        result = quantize_onnx_model(path)
        if result:
            orig = os.path.getsize(path) / 1024
            new = os.path.getsize(result) / 1024
            console.print(f"[green]  -> {result} ({orig:.0f} KB -> {new:.0f} KB)[/green]")
        else:
            console.print(f"[yellow]  Skipped (onnxruntime not installed).[/yellow]")

    if not found:
        console.print("[yellow]No ONNX models found to quantize. Export one first (export-full, quantize-fusion, or setup_default.py).[/yellow]")

def optimize_all():
    from rich.console import Console
    console = Console()
    console.print("[bold cyan]Full Optimization Pipeline[/bold cyan]")
    console.print()
    console.print(f"[cyan]Device: {get_device().upper()}[/cyan]")
    console.print()
    console.print("[cyan]Quantizing fusion model...[/cyan]")
    from optimize import quantize_fusion as qf
    qf()
    console.print()
    console.print("[cyan]Exporting full ONNX pipeline...[/cyan]")
    from optimize import export_full_fusion_onnx as ef
    ef()
    console.print()
    console.print("[cyan]Exporting + quantizing BLIP vision model...[/cyan]")
    from optimize import quantize_blip as qb
    qb()
    console.print()
    console.print("[green]Optimization complete![/green]")
    console.print("  Fusion classifier (fp32/int8): ./checkpoints/onnx/")
    console.print("  Full pipeline (fp32/int8):     ./checkpoints/onnx_full/")
    console.print("  BLIP vision (fp32/int8):       ./blip-xray-finetuned/onnx/")

def set_threads():
    from optimize import set_cpu_threads as sct, get_memory_usage as gmu
    n = sct()
    mem = gmu()
    print(f"CPU threads set to {n}")
    print(f"Current RAM: {mem['rss_mb']:.0f} MB")

def show_status():
    import torch
    from optimize import device_summary, get_available_models as gam
    mem = get_memory_usage()
    summary = device_summary()
    print(f"Device:        {summary['device']}")
    print(f"FP16 mode:     {'ON' if summary['fp16'] else 'OFF'}")
    print(f"Process RAM:   {mem['rss_mb']:.0f} MB")
    print(f"Torch threads: {torch.get_num_threads()} (capped from {psutil.cpu_count(logical=True)} logical cores)")
    print(f"ONNX providers: {', '.join(summary['onnx_providers'])}")
    print()
    models = gam()
    fusion_onnx = models["onnx_classifier"]
    fusion_pt = models["trained_pytorch"]
    fusion_full = models["onnx_full_pipeline"]
    fusion_int8 = models["onnx_quantized"]
    blip_onnx = os.path.exists("./blip-xray-finetuned/onnx")
    print(f"Fusion ONNX (classifier): {'yes' if fusion_onnx else 'no'}")
    print(f"Fusion ONNX (full):       {'yes' if fusion_full else 'no'}")
    print(f"Fusion ONNX quantized:    {'yes' if fusion_int8 else 'no'}")
    print(f"Fusion .pth:              {'yes' if fusion_pt else 'no'}")
    print(f"BLIP model:    {'fine-tuned' if os.path.exists('./blip-xray-finetuned') else 'stock (no fine-tune)'}")
    print(f"BLIP ONNX:     {'yes' if blip_onnx else 'no'}")

def explain():
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    console = Console()
    console.print(Panel.fit("[bold cyan]Model Optimization - How It Works[/bold cyan]"))
    console.print()
    console.print("[bold]Deployment options:[/bold]")
    console.print()
    t = Table(title="Deployment Options")
    t.add_column("Option", style="cyan", width=22)
    t.add_column("What it is", style="white")
    t.add_column("Best for", style="green")
    t.add_row("PyTorch (default)", "Full model in PyTorch.", "Development, GPU users")
    t.add_row("ONNX Classifier", "Exports classifier head only.", "Minor CPU speedup")
    t.add_row("ONNX Full Pipeline", "Exports entire pipeline to ONNX.", "Production, no-PyTorch")
    t.add_row("ONNX INT8 (any of the above)", "Dynamic weight quantization.", "Low-RAM / older CPUs")
    console.print(t)
    console.print()
    t2 = Table(title="Fusion Model Components")
    t2.add_column("Part", style="cyan", width=18)
    t2.add_column("Role", style="white")
    t2.add_column("Size", style="green")
    t2.add_row("CLIP encoder", "Image -> 512 features", "~600 MB")
    t2.add_row("Bio_ClinicalBERT", "Symptoms -> 768 features", "~400 MB")
    t2.add_row("Classifier head", "1280 -> 256 -> N classes", "~0.5 MB")
    console.print(t2)
    console.print()
    console.print("[bold]Device priority:[/bold] TPU > CUDA (NVIDIA GPU) > MPS (Apple GPU) > CPU")
    console.print("[bold]Quantization:[/bold] every ONNX export is followed by INT8 dynamic")
    console.print("  quantization (onnxruntime.quantization.quantize_dynamic), producing a")
    console.print("  '*.int8.onnx' file alongside the full-precision one. Inference always")
    console.print("  prefers the quantized file when present.")

# ── API Server Mode ─────────────────────────────────────────

def serve_api(host="127.0.0.1", port=8000, reload=False):
    global app
    _get_app()
    import uvicorn
    print(f"MedicalAI API Server starting on http://{host}:{port}")
    print(f"Device: {get_device().upper()}")
    print(f"Docs:   http://{host}:{port}/docs")
    print(f"Health: http://{host}:{port}/health")
    print()
    print("Your website can connect to this API using the endpoints above.")
    uvicorn.run("quantization:app", host=host, port=port, reload=reload)

# ── Main ─────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MedicalAI - Export & Web API server")
    parser.add_argument("--mode",
                        choices=[
                            "quantize-fusion", "export-full", "quantize-blip",
                            "quantize-int8", "optimize-all",
                            "set-threads", "status", "explain",
                            "serve-api",
                        ],
                        default="status")
    parser.add_argument("--host", default="127.0.0.1", help="Host for serve-api (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port for serve-api (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Auto-reload for development")
    args = parser.parse_args()

    if args.mode == "quantize-fusion":
        quantize_fusion()
    elif args.mode == "export-full":
        export_full()
    elif args.mode == "quantize-blip":
        quantize_blip()
    elif args.mode == "quantize-int8":
        quantize_int8()
    elif args.mode == "optimize-all":
        optimize_all()
    elif args.mode == "set-threads":
        set_threads()
    elif args.mode == "explain":
        explain()
    elif args.mode == "serve-api":
        serve_api(host=args.host, port=args.port, reload=args.reload)
    else:
        show_status()
