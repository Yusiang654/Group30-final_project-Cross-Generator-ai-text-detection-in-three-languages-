# ==============================================================================
# GROUP 30 — EXISTING OPEN-SOURCE DETECTOR BENCHMARK (FULL MAIN + EXTRA SUITES)
# Single-Cell End-to-End Google Colab Script — NVIDIA TESLA T4 OPTIMIZED
#
# Benchmarks our ALREADY-TRAINED mDeBERTa-v3-base & Char-TFIDF models (loaded
# directly from saved Drive CSV predictions — ZERO retraining & ZERO .pt reload!)
# against 6 reputable open-source AI-text detectors spanning all 3 paradigms:
#
#   [Paradigm 1 — Zero-Shot Multilingual Statistical / Probability Curvature]
#     1. Fast-DetectGPT (Bao et al., ICLR 2024) via Qwen/Qwen2.5-1.5B  [EN/ID/ZH]
#     2. Log-Likelihood / Perplexity (Solaiman et al., 2019) via Qwen2.5-1.5B [EN/ID/ZH]
#
#   [Paradigm 2 — Off-the-Shelf Multilingual Pretrained Classifier]
#     3. XLM-R-HC3 (mrm8488/xlm-roberta-base-finetuned-HC3-mix)        [EN/ID/ZH]
#
#   [Paradigm 3 — Top-Venue & Language-Specialized Pretrained Classifiers]
#     4. RADAR-Vicuna-7B (TrustSafeAI, NeurIPS 2023 adversarial)       [EN fair / all]
#     5. HC3-RoBERTa-EN (Hello-SimpleAI/chatgpt-detector-roberta)      [EN fair / all]
#     6. HC3-RoBERTa-ZH (Hello-SimpleAI/chatgpt-detector-roberta-chinese) [ZH fair / all]
#
# Evaluated across ALL 2,197 test samples (+ 359 val samples for zero-leakage
# threshold calibration tau_val* on every detector!):
#   * Main Test Set (1,495 texts: Seen Gemini/Qwen + Unseen OOD GPT-6.2/Claude + Human)
#   * Extra Stress-Test Set (702 texts: BBC 300 + Self-Written v2 90 + Paraphrase A/B 312)
#
# Exact Workflow Execution Order:
#   1. Mount Google Drive & locate saved run_20261202_195944 + newest extra_stress_tests_*
#   2. Interactive Upload #1 (Original main dataset zip, e.g. main_test/main_test_datasets.zip)
#      & Upload #2 (Latest extra dataset zip, e.g. extra_test/extra_test_datasets.zip)
#      (Order-independent: even if swapped, script auto-detects all CSVs cleanly!)
#   3. Run all 6 open-source detectors on Tesla T4 (~3.5-5 min, Peak VRAM < 5.5 GB),
#      generate Table 7, Table 8, Fig 8, Fig 9, Markdown report, & 1-click bundle zip
#   4. Sequential save to Drive, atomic Drive flush + runtime.unassign()
# ==============================================================================

import os
import re
import gc
import sys
import json
import math
import time
import shutil
import random
import hashlib
import zipfile
import logging
import warnings
import traceback
import subprocess
import unicodedata
import importlib.util
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ==============================================================================
# 0. GLOBAL CONFIGURATION
# ==============================================================================
BENCH_CONFIG = {
    "drive_root_subpath": "MyDrive/G30_Multilingual_AI_Detection",
    "preferred_run_folder": "run_20261202_195944",
    "stream_chunk_mb": 32,
    "seed": 42,
    "target_tpr": 0.95,
    "qwen_lm_id": "Qwen/Qwen2.5-1.5B",          # Multilingual EN/ID/ZH open LM for Fast-DetectGPT & Log-Likelihood
    "qwen_batch_size": 4,                        # ~4.2 GB Peak VRAM on T4 (14.56 GB)
    "qwen_max_length": 512,
    "clf_batch_size": 32,                        # For RoBERTa / XLM-RoBERTa classifiers
    "auto_disconnect": True,                     # Step 4: runtime.unassign() once safely saved & flushed
    "disconnect_on_runtime_error": False,
}

# ==============================================================================
# STEP 1: MOUNT GOOGLE DRIVE & LOCATE PREVIOUS PREDICTIONS (NO .PT RELOAD!)
# ==============================================================================
print("=" * 82)
print("STEP 1/4: Mounting Google Drive & Locating Existing Main + Extra Predictions...")
print("=" * 82)

try:
    from google.colab import drive, files, runtime
    IN_COLAB = True
except ImportError as exc:
    raise RuntimeError(
        "This single-cell script is designed for Google Colab "
        "(requires google.colab.drive, files, and runtime)."
    ) from exc

DRIVE_MOUNT_POINT = Path("/content/drive")
drive.mount(str(DRIVE_MOUNT_POINT), force_remount=False)

DRIVE_PROJECT_ROOT = DRIVE_MOUNT_POINT / BENCH_CONFIG["drive_root_subpath"]
if not DRIVE_PROJECT_ROOT.exists():
    raise FileNotFoundError(f"Project folder not found on Google Drive: {DRIVE_PROJECT_ROOT}")


def find_trained_run_dir(project_root: Path, preferred_name: str) -> Path:
    preferred_dir = project_root / preferred_name
    if (preferred_dir / "predictions" / "test_predictions_all_regimes.csv").is_file():
        return preferred_dir
    candidates = sorted(
        [
            d for d in project_root.glob("run_*")
            if d.is_dir() and (d / "predictions" / "test_predictions_all_regimes.csv").is_file()
        ],
        key=lambda p: p.name,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No run_* folder with predictions/test_predictions_all_regimes.csv under {project_root}")
    return candidates[0]


def find_latest_extra_run_dir(trained_run_dir: Path) -> Path:
    candidates = sorted(
        [
            d for d in trained_run_dir.glob("extra_stress_tests_*")
            if d.is_dir() and (d / "predictions" / "extra_stress_test_predictions.csv").is_file()
        ],
        key=lambda p: p.name,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No extra_stress_tests_* folder with predictions/extra_stress_test_predictions.csv found under {trained_run_dir}"
        )
    return candidates[0]


DRIVE_TRAINED_RUN_DIR = find_trained_run_dir(DRIVE_PROJECT_ROOT, BENCH_CONFIG["preferred_run_folder"])
DRIVE_EXTRA_RUN_DIR = find_latest_extra_run_dir(DRIVE_TRAINED_RUN_DIR)
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
DRIVE_OUT_DIR = DRIVE_TRAINED_RUN_DIR / f"detector_benchmark_{RUN_TIMESTAMP}"

# Fast local NVMe workspace
LOCAL_WORK_DIR = Path("/content/g30_detector_benchmark_local")
if LOCAL_WORK_DIR.exists():
    shutil.rmtree(LOCAL_WORK_DIR)
LOCAL_EXTRACT_DIR = LOCAL_WORK_DIR / "uploaded_extracted"
LOCAL_CACHE_DIR = LOCAL_WORK_DIR / "drive_preds"
LOCAL_OUT_DIR = LOCAL_WORK_DIR / "outputs"
for p in (
    LOCAL_EXTRACT_DIR / "zip1",
    LOCAL_EXTRACT_DIR / "zip2",
    LOCAL_CACHE_DIR,
    LOCAL_OUT_DIR / "tables",
    LOCAL_OUT_DIR / "predictions",
    LOCAL_OUT_DIR / "figures",
    LOCAL_OUT_DIR / "logs",
):
    p.mkdir(parents=True, exist_ok=True)

# Dual logger (Console + local SSD log)
LOCAL_LOG_PATH = LOCAL_OUT_DIR / "logs" / "detector_benchmark_execution.log"
logger = logging.getLogger("G30_DetectorBench")
logger.setLevel(logging.INFO)
logger.handlers.clear()
_fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(_fmt)
_fh = logging.FileHandler(LOCAL_LOG_PATH, mode="w", encoding="utf-8")
_fh.setFormatter(_fmt)
logger.addHandler(_sh)
logger.addHandler(_fh)
logger.propagate = False

logger.info(f"Main run directory  : {DRIVE_TRAINED_RUN_DIR}")
logger.info(f"Latest extra run    : {DRIVE_EXTRA_RUN_DIR}")
logger.info(f"Outputs destination : {DRIVE_OUT_DIR}")

# ==============================================================================
# STEP 2: INTERACTIVE UPLOAD OF THE 2 RAW-TEXT DATASET .ZIP ARCHIVES
# ==============================================================================
def extract_uploaded_zip(uploaded_dict: dict, target_dir: Path, tag: str) -> None:
    if not uploaded_dict:
        raise ValueError(f"No file uploaded for {tag}. Please re-run and select the required .zip archive.")
    for fname, raw_bytes in uploaded_dict.items():
        if not fname.lower().endswith(".zip"):
            raise ValueError(f"Expected a .zip file for {tag}, but received '{fname}'.")
        sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
        zpath = LOCAL_WORK_DIR / f"{tag}_{fname}"
        zpath.write_bytes(raw_bytes)
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.infolist():
                if "__MACOSX" in member.filename or Path(member.filename).name.startswith("._"):
                    continue
                zf.extract(member, target_dir)
        logger.info(f"Extracted [{tag}] {fname} ({len(raw_bytes) / 1024:.1f} KB | SHA256: {sha}...)")


print("\n" + "=" * 82)
print("STEP 2A/4: Upload #1 — ORIGINAL Main Dataset .zip (e.g., main_test/main_test_datasets.zip)")
print("  Contains data_en / data_id / data_zh / unseen_gpt_responses.csv / unseen_claude_responses.csv")
print("  (NOT the results zip — upload the raw dataset zip used in your first experiment!)")
print("=" * 82)
up1 = files.upload()
extract_uploaded_zip(up1, LOCAL_EXTRACT_DIR / "zip1", "upload1")
del up1
gc.collect()

print("\n" + "=" * 82)
print("STEP 2B/4: Upload #2 — LATEST Extra Stress-Test Dataset .zip (e.g., extra_test/extra_test_datasets.zip)")
print("  Contains the 9 BBC / Paraphrase / updated Self-Written CSVs from your latest run.")
print("=" * 82)
up2 = files.upload()
extract_uploaded_zip(up2, LOCAL_EXTRACT_DIR / "zip2", "upload2")
del up2
gc.collect()


def fast_stream_copy(src: Path, dst: Path, chunk_mb: int = 32) -> float:
    dst.parent.mkdir(parents=True, exist_ok=True)
    buf_size = int(chunk_mb) * 1024 * 1024
    t0 = time.time()
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        shutil.copyfileobj(fsrc, fdst, length=buf_size)
    return max(time.time() - t0, 1e-6)


def sync_outputs_to_drive_and_disconnect(exit_status: str, unassign_runtime: bool = True) -> None:
    logger.info(f"Syncing outputs to Google Drive ({DRIVE_OUT_DIR}) [status={exit_status}]...")
    for h in list(logger.handlers):
        try:
            h.flush()
            if isinstance(h, logging.FileHandler):
                h.close()
                logger.removeHandler(h)
        except Exception:
            pass

    DRIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    for local_fp in sorted(LOCAL_OUT_DIR.rglob("*")):
        if local_fp.is_file():
            rel = local_fp.relative_to(LOCAL_OUT_DIR)
            fast_stream_copy(local_fp, DRIVE_OUT_DIR / rel, chunk_mb=BENCH_CONFIG["stream_chunk_mb"])

    try:
        os.sync()
    except Exception:
        pass
    time.sleep(2)

    if IN_COLAB and unassign_runtime:
        try:
            print("Flushing Google Drive FUSE write-back cache (drive.flush_and_unmount)...")
            drive.flush_and_unmount()
            print("Google Drive safely flushed and unmounted.")
        except Exception as e:
            print(f"Warning during drive.flush_and_unmount(): {e}")
        time.sleep(3)
        if BENCH_CONFIG["auto_disconnect"]:
            print("Calling google.colab.runtime.unassign() to release Tesla T4 GPU now...")
            runtime.unassign()


# ==============================================================================
# STEP 3: RUN EXTERNAL OPEN-SOURCE DETECTOR BENCHMARK ON TESLA T4
# ==============================================================================
pipeline_t0 = time.time()

try:
    print("\n" + "=" * 82)
    print("STEP 3/4: Running Open-Source AI-Text Detector Benchmark on Tesla T4 (~3.5-5 min)")
    print("=" * 82)

    # --------------------------------------------------------------------------
    # 3.1 Verify Required Dependencies
    # --------------------------------------------------------------------------
    REQUIRED_SPECS = [
        ("transformers", "transformers>=4.40.0"),
        ("sentencepiece", "sentencepiece"),
        ("sklearn", "scikit-learn"),
        ("scipy", "scipy"),
        ("seaborn", "seaborn"),
    ]
    missing_pkgs = [
        pip_pkg for mod_name, pip_pkg in REQUIRED_SPECS
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing_pkgs:
        logger.info(f"Installing missing dependencies: {missing_pkgs}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs])

    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import roc_auc_score, roc_curve, f1_score

    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification

    transformers.logging.set_verbosity_error()

    # --------------------------------------------------------------------------
    # 3.2 Hardware Setup
    # --------------------------------------------------------------------------
    SEED = BENCH_CONFIG["seed"]
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
        gpu_props = torch.cuda.get_device_properties(0)
        gpu_name = gpu_props.name
        gpu_vram_gb = gpu_props.total_memory / (1024 ** 3)
        cc_major, cc_minor = gpu_props.major, gpu_props.minor
        LM_DTYPE = torch.bfloat16 if cc_major >= 8 else torch.float16
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = True
    else:
        DEVICE = torch.device("cpu")
        gpu_name = "CPU"
        gpu_vram_gb = 0.0
        cc_major, cc_minor = 0, 0
        LM_DTYPE = torch.float32

    logger.info(
        f"Hardware Ready | Device: {gpu_name} (CC {cc_major}.{cc_minor}, {gpu_vram_gb:.2f} GB VRAM) | "
        f"PyTorch: {torch.__version__} | Transformers: {transformers.__version__}"
    )

    # --------------------------------------------------------------------------
    # 3.3 Copy Lightweight Existing Prediction CSVs from Drive (< 2 MB total)
    # --------------------------------------------------------------------------
    local_val_pred = LOCAL_CACHE_DIR / "validation_predictions.csv"
    local_test_pred = LOCAL_CACHE_DIR / "test_predictions_all_regimes.csv"
    local_extra_pred = LOCAL_CACHE_DIR / "extra_stress_test_predictions.csv"

    fast_stream_copy(DRIVE_TRAINED_RUN_DIR / "predictions" / "validation_predictions.csv", local_val_pred)
    fast_stream_copy(DRIVE_TRAINED_RUN_DIR / "predictions" / "test_predictions_all_regimes.csv", local_test_pred)
    fast_stream_copy(DRIVE_EXTRA_RUN_DIR / "predictions" / "extra_stress_test_predictions.csv", local_extra_pred)

    val_pred_df = pd.read_csv(local_val_pred, encoding="utf-8-sig")
    test_pred_df = pd.read_csv(local_test_pred, encoding="utf-8-sig")
    extra_pred_df = pd.read_csv(local_extra_pred, encoding="utf-8-sig")
    logger.info(
        f"Loaded Saved Group-30 Predictions | Val: {len(val_pred_df)} | "
        f"Main Test: {len(test_pred_df)} | Extra Stress: {len(extra_pred_df)}"
    )

    # --------------------------------------------------------------------------
    # 3.4 Exact Universal Text Hygiene + Match 100% of Raw Texts from Both Zips
    # --------------------------------------------------------------------------
    _CJK_BLOCK = r"\u3000-\u303f\u4e00-\u9fff\uff00-\uffef"

    def clean_text_universal(text: str, lang: str) -> str:
        t = unicodedata.normalize("NFC", str(text))
        t = t.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
        t = re.sub(r"[\u2018\u2019\u201b\u2032]", "'", t)
        t = re.sub(r"[\u201c\u201d\u201e\u2033]", '"', t)
        t = re.sub(r"\[\s*\d+\s*\]", "", t)
        t = re.sub(r"[*#`]+", "", t)
        t = re.sub(r"(?<!\w)_+|_+(?!\w)", "", t)
        if lang == "zh":
            t = t.replace("\u3000", "")
            t = re.sub(r"\s*\n+\s*", "", t)
            t = re.sub(rf"(?<=[{_CJK_BLOCK}])\s+(?=[{_CJK_BLOCK}A-Za-z0-9])", "", t)
            t = re.sub(rf"(?<=[A-Za-z0-9])\s+(?=[{_CJK_BLOCK}])", "", t)
        else:
            t = re.sub(r"\s*\n+\s*", " ", t)
        t = re.sub(r"[ \t]{2,}", " ", t).strip()
        return t

    def _safe_str(row, col: str, default: str = "") -> str:
        val = row.get(col, default)
        return default if pd.isna(val) else str(val).strip()

    def locate_unique_csv(filename: str, required: bool = True) -> Path | None:
        matches = [
            p for p in LOCAL_EXTRACT_DIR.rglob(filename)
            if "__MACOSX" not in str(p) and not p.name.startswith("._")
        ]
        if not matches:
            if required:
                raise FileNotFoundError(
                    f"Required file '{filename}' not found inside uploaded zips! "
                    "Please make sure you uploaded BOTH the original main dataset zip AND the latest extra dataset zip."
                )
            return None
        matches.sort(key=lambda p: (len(p.parts), str(p)))
        return matches[0]

    def find_best_extra_csv(prefix: str, lang: str) -> Path:
        all_csvs = [
            p for p in LOCAL_EXTRACT_DIR.rglob("*.csv")
            if "__MACOSX" not in str(p) and not p.name.startswith("._")
        ]
        pat = re.compile(rf"^{re.escape(prefix)}_{re.escape(lang)}(?:\s*\((\d+)\))?\.csv$", re.IGNORECASE)
        matched = []
        for p in all_csvs:
            m = pat.match(p.name)
            if m:
                ver = int(m.group(1)) if m.group(1) else 0
                matched.append((ver, p))
        if not matched:
            raise FileNotFoundError(f"Could not locate {prefix}_{lang}.csv inside uploaded zips!")
        matched.sort(key=lambda x: (-x[0], len(x[1].parts)))
        return matched[0][1]

    LANGS = ["en", "id", "zh"]

    # A) Build Main Dataset (Val + Test) ID -> raw text map
    main_id_to_text: dict[str, str] = {}
    for lang in LANGS:
        main_p = locate_unique_csv(f"main_{lang}.csv", required=False)
        if main_p is not None:
            df_m = pd.read_csv(main_p, encoding="utf-8-sig")
            for rid, txt in zip(df_m["id"].astype(str).str.strip(), df_m["text"].astype(str)):
                main_id_to_text[rid] = txt
        else:
            for comp_name in (f"human_{lang}_split.csv", f"ai_{lang}_gemini.csv", f"ai_{lang}_qwen.csv"):
                cp = locate_unique_csv(comp_name, required=True)
                df_c = pd.read_csv(cp, encoding="utf-8-sig")
                for rid, txt in zip(df_c["id"].astype(str).str.strip(), df_c["text"].astype(str)):
                    main_id_to_text[rid] = txt

    for ood_name in ("unseen_gpt_responses.csv", "unseen_claude_responses.csv"):
        op = locate_unique_csv(ood_name, required=True)
        df_o = pd.read_csv(op, encoding="utf-8-sig")
        for rid, txt in zip(df_o["id"].astype(str).str.strip(), df_o["text"].astype(str)):
            main_id_to_text[rid] = txt

    val_pred_df["id"] = val_pred_df["id"].astype(str).str.strip()
    test_pred_df["id"] = test_pred_df["id"].astype(str).str.strip()
    extra_pred_df["id"] = extra_pred_df["id"].astype(str).str.strip()

    missing_val = [i for i in val_pred_df["id"] if i not in main_id_to_text]
    missing_test = [i for i in test_pred_df["id"] if i not in main_id_to_text]
    assert not missing_val, f"Missing {len(missing_val)} validation texts from uploaded main zip (e.g., {missing_val[:3]})!"
    assert not missing_test, f"Missing {len(missing_test)} test texts from uploaded main zip (e.g., {missing_test[:3]})!"

    val_pred_df["text_clean"] = [
        clean_text_universal(main_id_to_text[rid], lg)
        for rid, lg in zip(val_pred_df["id"], val_pred_df["language"])
    ]
    test_pred_df["text_clean"] = [
        clean_text_universal(main_id_to_text[rid], lg)
        for rid, lg in zip(test_pred_df["id"], test_pred_df["language"])
    ]

    # B) Build Extra Stress-Test (BBC + Self-Written v2 + Paraphrase A/B) ID -> raw text map
    extra_id_to_text: dict[str, str] = {}
    for lang in LANGS:
        fp_bbc = find_best_extra_csv("external_xlsum", lang)
        df_b = pd.read_csv(fp_bbc, encoding="utf-8-sig")
        df_b = df_b[df_b["text"].fillna("").astype(str).str.strip().ne("")].reset_index(drop=True)
        for i, r in df_b.iterrows():
            rid = _safe_str(r, "id", f"{lang}_xlsum_{i+1:04d}") or f"{lang}_xlsum_{i+1:04d}"
            extra_id_to_text[rid] = str(r["text"])

        fp_sw = find_best_extra_csv("selfwritten", lang)
        df_s = pd.read_csv(fp_sw, encoding="utf-8-sig")
        df_s = df_s[df_s["text"].fillna("").astype(str).str.strip().ne("")].reset_index(drop=True)
        for i, r in df_s.iterrows():
            rid = _safe_str(r, "id", "") or f"{lang}_self_{i+1:04d}"
            extra_id_to_text[rid] = str(r["text"])

        fp_pa = find_best_extra_csv("paraphrase", lang)
        df_p = pd.read_csv(fp_pa, encoding="utf-8-sig")
        df_p = df_p[df_p["text"].fillna("").astype(str).str.strip().ne("")].reset_index(drop=True)
        for i, r in df_p.iterrows():
            rid = _safe_str(r, "id", f"{lang}_para_{i+1:04d}")
            extra_id_to_text[rid] = str(r["text"])

    missing_extra = [i for i in extra_pred_df["id"] if i not in extra_id_to_text]
    assert not missing_extra, (
        f"Missing {len(missing_extra)} extra stress-test texts from uploaded extra zip (e.g., {missing_extra[:3]})! "
        "Please make sure you uploaded the SAME latest extra zip used in your latest extra_stress_tests run."
    )
    extra_pred_df["text_clean"] = [
        clean_text_universal(extra_id_to_text[rid], lg)
        for rid, lg in zip(extra_pred_df["id"], extra_pred_df["language"])
    ]

    # Combine all 2,556 texts into a single contiguous array for unified batched inference
    N_VAL = len(val_pred_df)
    N_TEST = len(test_pred_df)
    N_EXTRA = len(extra_pred_df)
    ALL_TEXTS = (
        val_pred_df["text_clean"].tolist()
        + test_pred_df["text_clean"].tolist()
        + extra_pred_df["text_clean"].tolist()
    )
    logger.info(
        f"100% Text Alignment Verified | Val: {N_VAL} + Main Test: {N_TEST} + Extra Stress: {N_EXTRA} = {len(ALL_TEXTS)} total texts."
    )

    def split_scores(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            arr[:N_VAL].copy(),
            arr[N_VAL:N_VAL + N_TEST].copy(),
            arr[N_VAL + N_TEST:].copy(),
        )

    # Registry of all evaluated detectors
    # Each entry: key -> {name, short_name, paradigm, scope_langs, is_prob, val, test, extra, tau_val, default_thr}
    DETECTORS: dict[str, dict] = {}

    def calibrate_val_threshold(scores_val: np.ndarray, y_val: np.ndarray, mask: np.ndarray | None = None) -> float:
        s = scores_val[mask] if mask is not None else scores_val
        y = y_val[mask] if mask is not None else y_val
        finite = np.isfinite(s)
        s, y = s[finite], y[finite]
        lo, hi = float(np.percentile(s, 1)), float(np.percentile(s, 99))
        if hi <= lo:
            return float(np.median(s))
        grid = np.linspace(lo, hi, 401)
        best_f1, best_t = -1.0, float(np.median(s))
        for t in grid:
            mf1 = f1_score(y, (s >= t).astype(int), average="macro", zero_division=0)
            if mf1 > best_f1:
                best_f1, best_t = mf1, float(t)
        return best_t

    VAL_Y = val_pred_df["label_id"].values.astype(int)
    VAL_LANGS = val_pred_df["language"].values

    # Register Group 30's Already-Saved Models (Exact Original Scores & Thresholds)
    DETECTORS["ours_mdeberta"] = {
        "name": "mDeBERTa-v3-base (Ours)",
        "short_name": "mDeBERTa-v3\n(Ours)",
        "paradigm": "Ours (Multilingual Supervised)",
        "scope_langs": ["en", "id", "zh"],
        "is_prob": True,
        "val": val_pred_df["prob_ai_calibrated"].values.astype(float),
        "test": test_pred_df["prob_ai_calibrated"].values.astype(float),
        "extra": extra_pred_df["prob_ai_calibrated"].values.astype(float),
        "tau_val": 0.8740,
        "default_thr": 0.50,
    }
    DETECTORS["ours_tfidf"] = {
        "name": "Char-TFIDF + LogReg (Ours Baseline)",
        "short_name": "Char-TFIDF\n(Baseline)",
        "paradigm": "Surface Stylometric",
        "scope_langs": ["en", "id", "zh"],
        "is_prob": True,
        "val": val_pred_df["prob_ai_tfidf_baseline"].values.astype(float),
        "test": test_pred_df["prob_ai_tfidf_baseline"].values.astype(float),
        "extra": extra_pred_df["prob_ai_tfidf"].values.astype(float),
        "tau_val": 0.4840,
        "default_thr": 0.50,
    }

    # --------------------------------------------------------------------------
    # 3.5 PARADIGM 1: Zero-Shot Multilingual Fast-DetectGPT & Log-Likelihood
    #     via Qwen/Qwen2.5-1.5B (Bao et al., ICLR 2024 Analytical Curvature)
    # --------------------------------------------------------------------------
    def run_qwen_zero_shot_detectors(texts: list[str], repo_id: str) -> tuple[np.ndarray, np.ndarray]:
        logger.info(f"[Paradigm 1] Loading Zero-Shot Multilingual LM: {repo_id} ({LM_DTYPE})...")
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(repo_id, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"

        try:
            lm = AutoModelForCausalLM.from_pretrained(repo_id, dtype=LM_DTYPE)
        except TypeError:
            lm = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=LM_DTYPE)
        lm = lm.to(DEVICE)
        lm.eval()

        # Length-sort indices to minimize padding overhead on T4
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
        fast_scores = np.zeros(len(texts), dtype=np.float32)
        ll_scores = np.zeros(len(texts), dtype=np.float32)

        bsz = BENCH_CONFIG["qwen_batch_size"]
        max_len = BENCH_CONFIG["qwen_max_length"]
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)

        with torch.inference_mode():
            for start in range(0, len(order), bsz):
                batch_idx = order[start:start + bsz]
                batch_txt = [texts[i] for i in batch_idx]
                enc = tok(
                    batch_txt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                )
                input_ids = enc["input_ids"].to(DEVICE, non_blocking=True)
                attn_mask = enc["attention_mask"].to(DEVICE, non_blocking=True)

                outputs = lm(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                # Process 1 sequence at a time in FP32 so vocab=151,936 never spikes VRAM!
                logits_all_b = outputs.logits
                for bi, orig_idx in enumerate(batch_idx):
                    seq_len = int(attn_mask[bi].sum().item())
                    if seq_len < 2:
                        fast_scores[orig_idx] = 0.0
                        ll_scores[orig_idx] = 0.0
                        continue
                    lgt = logits_all_b[bi, :seq_len - 1, :].float()
                    tgt = input_ids[bi, 1:seq_len]
                    lprobs = F.log_softmax(lgt, dim=-1)
                    probs = lprobs.exp()
                    obs_lp = lprobs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    mean_lp = (probs * lprobs).sum(dim=-1)
                    var_lp = (probs * ((lprobs - mean_lp.unsqueeze(-1)) ** 2)).sum(dim=-1)
                    var_lp = var_lp.clamp(min=0.0)
                    denom = torch.sqrt(var_lp.sum() + 1e-8)
                    curv = ((obs_lp - mean_lp).sum() / denom).item()
                    mean_ll = obs_lp.mean().item()
                    fast_scores[orig_idx] = float(curv) if math.isfinite(curv) else 0.0
                    ll_scores[orig_idx] = float(mean_ll) if math.isfinite(mean_ll) else 0.0

                del outputs, logits_all_b, input_ids, attn_mask, enc

        peak_gb = (torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 3)) if DEVICE.type == "cuda" else 0.0
        el = time.time() - t0
        logger.info(
            f"[Paradigm 1] Finished {repo_id} ({len(texts)} texts in {el:.1f}s | Peak VRAM: {peak_gb:.2f} GB)"
        )
        del lm, tok
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        return fast_scores, ll_scores

    try:
        fdgpt_all, ll_all = run_qwen_zero_shot_detectors(ALL_TEXTS, BENCH_CONFIG["qwen_lm_id"])
        fv, ft, fe = split_scores(fdgpt_all)
        lv, lt, le = split_scores(ll_all)
        tau_fdgpt = calibrate_val_threshold(fv, VAL_Y)
        tau_ll = calibrate_val_threshold(lv, VAL_Y)
        DETECTORS["fast_detectgpt"] = {
            "name": "Fast-DetectGPT (Qwen2.5-1.5B, ICLR'24)",
            "short_name": "Fast-DetectGPT\n(Zero-Shot)",
            "paradigm": "Zero-Shot Curvature",
            "scope_langs": ["en", "id", "zh"],
            "is_prob": False,
            "val": fv, "test": ft, "extra": fe,
            "tau_val": tau_fdgpt,
            "default_thr": np.nan,
        }
        DETECTORS["log_likelihood"] = {
            "name": "Log-Likelihood (Qwen2.5-1.5B, Zero-Shot)",
            "short_name": "Log-Likelihood\n(Zero-Shot)",
            "paradigm": "Zero-Shot Perplexity",
            "scope_langs": ["en", "id", "zh"],
            "is_prob": False,
            "val": lv, "test": lt, "extra": le,
            "tau_val": tau_ll,
            "default_thr": np.nan,
        }
        logger.info(
            f"  -> Val ROC-AUC | Fast-DetectGPT: {roc_auc_score(VAL_Y, fv):.4f} (tau*={tau_fdgpt:.3f}) | "
            f"Log-Likelihood: {roc_auc_score(VAL_Y, lv):.4f} (tau*={tau_ll:.3f})"
        )
    except Exception as exc:
        logger.warning(f"Skipping Paradigm 1 (Qwen2.5-1.5B) due to error: {exc}")

    # --------------------------------------------------------------------------
    # 3.6 PARADIGMS 2 & 3: Off-the-Shelf Pretrained HF Sequence Classifiers
    # --------------------------------------------------------------------------
    def resolve_ai_label_idx(id2label: dict, forced_idx: int | None, val_probs_c0: np.ndarray, val_probs_c1: np.ndarray, val_mask: np.ndarray) -> tuple[int, str]:
        if forced_idx is not None:
            return forced_idx, f"official_spec (idx={forced_idx}, id2label={id2label})"
        ai_keywords = ("ai", "chatgpt", "gpt", "machine", "fake", "generated", "bot", "llm", "synthetic")
        human_keywords = ("human", "real", "original")
        norm_map = {int(k): str(v).strip().lower() for k, v in id2label.items()}
        for idx, lbl in norm_map.items():
            if any(kw in lbl for kw in ai_keywords) and not any(hw in lbl for hw in human_keywords):
                return idx, f"id2label_match (idx={idx}='{id2label[idx]}')"
        # Generic LABEL_0 / LABEL_1 fallback: orient strictly via validation AUC
        auc0 = roc_auc_score(VAL_Y[val_mask], val_probs_c0[val_mask])
        auc1 = roc_auc_score(VAL_Y[val_mask], val_probs_c1[val_mask])
        best_idx = 1 if auc1 >= auc0 else 0
        return best_idx, f"val_oriented_generic (idx={best_idx}, auc0={auc0:.3f}, auc1={auc1:.3f})"

    def run_hf_classifier_detector(
        texts: list[str],
        repo_id: str,
        forced_ai_idx: int | None,
        fallback_tok_repo: str | None,
        scope_langs: list[str],
    ) -> tuple[np.ndarray, str]:
        logger.info(f"Loading Pretrained HF Classifier: {repo_id} ...")
        t0 = time.time()
        tok = None
        for tok_repo, use_fast in (
            (repo_id, True),
            (repo_id, False),
            (fallback_tok_repo, True),
            (fallback_tok_repo, False),
        ):
            if tok_repo is None:
                continue
            try:
                tok = AutoTokenizer.from_pretrained(tok_repo, use_fast=use_fast)
                break
            except Exception:
                continue
        if tok is None:
            raise RuntimeError(f"Could not initialize tokenizer for {repo_id}")

        clf = AutoModelForSequenceClassification.from_pretrained(repo_id)
        clf = clf.to(device=DEVICE, dtype=torch.float32)
        clf.eval()

        # Safe max_length for RoBERTa / XLM-RoBERTa (padding_idx=1 means usable positions = max_pos - 2)
        max_pos = int(getattr(clf.config, "max_position_embeddings", 512))
        mtype = str(getattr(clf.config, "model_type", "")).lower()
        safe_max_len = min(512, max_pos - 2) if mtype in ("roberta", "xlm-roberta", "camembert") else min(512, max_pos)
        safe_max_len = max(64, safe_max_len)

        order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
        probs_2d = np.zeros((len(texts), 2), dtype=np.float32)
        bsz = BENCH_CONFIG["clf_batch_size"]

        with torch.inference_mode():
            for start in range(0, len(order), bsz):
                batch_idx = order[start:start + bsz]
                batch_txt = [texts[i] for i in batch_idx]
                enc = tok(
                    batch_txt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=safe_max_len,
                )
                enc = {k: v.to(DEVICE, non_blocking=True) for k, v in enc.items()}
                with torch.amp.autocast(device_type=DEVICE.type, dtype=LM_DTYPE, enabled=(DEVICE.type == "cuda")):
                    logits = clf(**enc).logits.float()
                probs = F.softmax(logits, dim=-1).cpu().numpy()
                if probs.shape[-1] == 1:
                    p1 = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                    probs = np.stack([1.0 - p1, p1], axis=-1)
                for bi, orig_idx in enumerate(batch_idx):
                    probs_2d[orig_idx] = probs[bi, :2]
                del enc, logits

        val_mask = np.isin(VAL_LANGS, scope_langs)
        ai_idx, reason = resolve_ai_label_idx(
            getattr(clf.config, "id2label", {}),
            forced_ai_idx,
            probs_2d[:N_VAL, 0],
            probs_2d[:N_VAL, 1],
            val_mask,
        )
        p_ai = probs_2d[:, ai_idx].copy()
        el = time.time() - t0
        logger.info(
            f"Finished {repo_id} in {el:.1f}s | max_len={safe_max_len} | AI label: {reason}"
        )
        del clf, tok
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        return p_ai, reason

    HF_PRETRAINED_SPECS = [
        {
            "key": "xlmr_hc3_multi",
            "repo_id": "mrm8488/xlm-roberta-base-finetuned-HC3-mix",
            "fallback_tok": "xlm-roberta-base",
            "forced_ai_idx": None,
            "name": "XLM-R-HC3 (Multilingual Pretrained)",
            "short_name": "XLM-R-HC3\n(Multilingual)",
            "paradigm": "Off-the-Shelf Multilingual",
            "scope_langs": ["en", "id", "zh"],
        },
        {
            "key": "radar_vicuna",
            "repo_id": "TrustSafeAI/RADAR-Vicuna-7B",
            "fallback_tok": "roberta-large",
            "forced_ai_idx": 0,   # Verified official TrustSafeAI code: index 0 = AI-generated
            "name": "RADAR-Vicuna-7B (NeurIPS'23, EN-trained)",
            "short_name": "RADAR\n(NeurIPS'23 EN)",
            "paradigm": "Off-the-Shelf Adversarial (EN)",
            "scope_langs": ["en"],
        },
        {
            "key": "hc3_roberta_en",
            "repo_id": "Hello-SimpleAI/chatgpt-detector-roberta",
            "fallback_tok": "roberta-base",
            "forced_ai_idx": None,
            "name": "HC3-RoBERTa-EN (Hello-SimpleAI, EN)",
            "short_name": "HC3-RoBERTa\n(EN Spec.)",
            "paradigm": "Off-the-Shelf Specialist (EN)",
            "scope_langs": ["en"],
        },
        {
            "key": "hc3_roberta_zh",
            "repo_id": "Hello-SimpleAI/chatgpt-detector-roberta-chinese",
            "fallback_tok": "hfl/chinese-roberta-wwm-ext",
            "forced_ai_idx": None,
            "name": "HC3-RoBERTa-ZH (Hello-SimpleAI, ZH)",
            "short_name": "HC3-RoBERTa\n(ZH Spec.)",
            "paradigm": "Off-the-Shelf Specialist (ZH)",
            "scope_langs": ["zh"],
        },
    ]

    for spec in HF_PRETRAINED_SPECS:
        try:
            p_all, _ = run_hf_classifier_detector(
                ALL_TEXTS,
                repo_id=spec["repo_id"],
                forced_ai_idx=spec["forced_ai_idx"],
                fallback_tok_repo=spec["fallback_tok"],
                scope_langs=spec["scope_langs"],
            )
            pv, pt, pe = split_scores(p_all)
            val_mask = np.isin(VAL_LANGS, spec["scope_langs"])
            tau_v = calibrate_val_threshold(pv, VAL_Y, mask=val_mask)
            val_auc_scope = roc_auc_score(VAL_Y[val_mask], pv[val_mask])
            DETECTORS[spec["key"]] = {
                "name": spec["name"],
                "short_name": spec["short_name"],
                "paradigm": spec["paradigm"],
                "scope_langs": spec["scope_langs"],
                "is_prob": True,
                "val": pv, "test": pt, "extra": pe,
                "tau_val": tau_v,
                "default_thr": 0.50,
            }
            logger.info(
                f"  -> Scope Val ROC-AUC ({'/'.join(spec['scope_langs'])}): {val_auc_scope:.4f} | Val Thr tau*={tau_v:.4f}"
            )
        except Exception as exc:
            logger.warning(f"Skipping {spec['repo_id']} due to error: {exc}")

    # Save unified row-level benchmark score tables for full reproducibility
    main_scores_out = test_pred_df[["id", "language", "gen_family", "label", "label_id"]].copy()
    extra_scores_out = extra_pred_df[["id", "suite", "scenario", "language", "true_label", "true_label_id", "parent_id", "parent_gen_family"]].copy()
    for dkey, dinfo in DETECTORS.items():
        main_scores_out[f"score_{dkey}"] = dinfo["test"]
        extra_scores_out[f"score_{dkey}"] = dinfo["extra"]
    main_scores_out.to_csv(LOCAL_OUT_DIR / "predictions" / "benchmark_main_test_scores.csv", index=False, encoding="utf-8-sig")
    extra_scores_out.to_csv(LOCAL_OUT_DIR / "predictions" / "benchmark_extra_stress_scores.csv", index=False, encoding="utf-8-sig")

    # --------------------------------------------------------------------------
    # 3.7 Compute Table 7 (Main Test: Seen vs Unseen OOD) & Table 8 (Extra Stress)
    # --------------------------------------------------------------------------
    def fpr_at_95tpr(y_true: np.ndarray, y_score: np.ndarray) -> float:
        fpr, tpr, _ = roc_curve(y_true, y_score, drop_intermediate=False)
        idx = int(np.where(tpr >= BENCH_CONFIG["target_tpr"] - 1e-12)[0][0])
        return float(fpr[idx])

    def eval_binary_slice(y_true: np.ndarray, scores: np.ndarray, tau_val: float, default_thr: float) -> dict:
        auc = float(roc_auc_score(y_true, scores))
        fpr95 = fpr_at_95tpr(y_true, scores)
        f1_val = float(f1_score(y_true, (scores >= tau_val).astype(int), average="macro", zero_division=0))
        f1_def = (
            float(f1_score(y_true, (scores >= default_thr).astype(int), average="macro", zero_division=0))
            if not np.isnan(default_thr)
            else np.nan
        )
        return {"roc_auc": auc, "fpr_at_95tpr": fpr95, "macro_f1_val_thr": f1_val, "macro_f1_default": f1_def}

    # TABLE 7: Main Test Set (1,495 texts) across Regimes & Languages
    test_fams = test_pred_df["gen_family"].values
    test_langs = test_pred_df["language"].values
    test_y = test_pred_df["label_id"].values.astype(int)

    seen_mask = np.isin(test_fams, ["human", "gemini", "qwen"])
    ood_mask = np.isin(test_fams, ["human", "gpt", "claude"])

    main_slices = [
        ("Overall_Seen", "ALL", seen_mask),
        ("Overall_Unseen_OOD", "ALL", ood_mask),
        ("Seen_EN", "en", seen_mask & (test_langs == "en")),
        ("Seen_ID", "id", seen_mask & (test_langs == "id")),
        ("Seen_ZH", "zh", seen_mask & (test_langs == "zh")),
        ("Unseen_OOD_EN", "en", ood_mask & (test_langs == "en")),
        ("Unseen_OOD_ID", "id", ood_mask & (test_langs == "id")),
        ("Unseen_OOD_ZH", "zh", ood_mask & (test_langs == "zh")),
        ("OOD_GPT62_ALL", "ALL", np.isin(test_fams, ["human", "gpt"])),
        ("OOD_Claude55_ALL", "ALL", np.isin(test_fams, ["human", "claude"])),
    ]

    t7_rows = []
    for dkey, dinfo in DETECTORS.items():
        for slice_id, lg_tag, mask in main_slices:
            m = eval_binary_slice(test_y[mask], dinfo["test"][mask], dinfo["tau_val"], dinfo["default_thr"])
            in_scope = (lg_tag == "ALL" and len(dinfo["scope_langs"]) == 3) or (lg_tag in dinfo["scope_langs"])
            t7_rows.append({
                "detector_key": dkey,
                "detector_name": dinfo["name"],
                "paradigm": dinfo["paradigm"],
                "scope": "/".join(dinfo["scope_langs"]),
                "in_language_scope": in_scope,
                "slice": slice_id,
                "language": lg_tag,
                "n_samples": int(mask.sum()),
                "roc_auc": m["roc_auc"],
                "fpr_at_95tpr": m["fpr_at_95tpr"],
                "macro_f1_val_thr": m["macro_f1_val_thr"],
                "macro_f1_default_050": m["macro_f1_default"],
                "tau_val_calibrated": dinfo["tau_val"],
            })
    table7_df = pd.DataFrame(t7_rows)
    table7_df.to_csv(LOCAL_OUT_DIR / "tables" / "table7_detector_benchmark_main_test.csv", index=False)

    # TABLE 8: Extra Stress Tests (BBC External, Self-Written v2, Paraphrase A & B)
    ex_suite = extra_pred_df["suite"].values
    ex_scen = extra_pred_df["scenario"].values
    ex_lang = extra_pred_df["language"].values
    test_human_mask = (test_fams == "human")

    t8_rows = []
    for dkey, dinfo in DETECTORS.items():
        s_ex = dinfo["extra"]
        s_te = dinfo["test"]
        tau_v = dinfo["tau_val"]
        thr_d = dinfo["default_thr"]

        for lg_tag in ["ALL", "en", "id", "zh"]:
            lg_ex_m = np.ones(len(extra_pred_df), dtype=bool) if lg_tag == "ALL" else (ex_lang == lg_tag)
            lg_th_m = test_human_mask if lg_tag == "ALL" else (test_human_mask & (test_langs == lg_tag))
            in_scope = (lg_tag == "ALL" and len(dinfo["scope_langs"]) == 3) or (lg_tag in dinfo["scope_langs"])

            # 1) BBC External Human FPR
            m_bbc = (ex_suite == "bbc_external") & lg_ex_m
            bbc_fpr_v = float((s_ex[m_bbc] >= tau_v).mean())
            bbc_fpr_d = float((s_ex[m_bbc] >= thr_d).mean()) if not np.isnan(thr_d) else np.nan

            # 2) Self-Written Pure Human FPR
            m_sw = (ex_suite == "selfwritten") & lg_ex_m
            sw_fpr_v = float((s_ex[m_sw] >= tau_v).mean())
            sw_fpr_d = float((s_ex[m_sw] >= thr_d).mean()) if not np.isnan(thr_d) else np.nan

            # 3) Paraphrase Scenario A (AI -> AI): Recall & ROC-AUC vs Human test ref
            m_pa = (ex_scen == "A_ai_paraphrased") & lg_ex_m
            pa_tpr_v = float((s_ex[m_pa] >= tau_v).mean())
            pa_tpr_d = float((s_ex[m_pa] >= thr_d).mean()) if not np.isnan(thr_d) else np.nan
            y_pa = np.concatenate([np.zeros(int(lg_th_m.sum()), dtype=int), np.ones(int(m_pa.sum()), dtype=int)])
            sc_pa = np.concatenate([s_te[lg_th_m], s_ex[m_pa]])
            pa_auc = float(roc_auc_score(y_pa, sc_pa))
            pa_fpr95 = fpr_at_95tpr(y_pa, sc_pa)

            # 4) Paraphrase Scenario B (Human -> AI): Flagged-as-AI Rate
            m_pb = (ex_scen == "B_human_paraphrased") & lg_ex_m
            pb_flag_v = float((s_ex[m_pb] >= tau_v).mean())
            pb_flag_d = float((s_ex[m_pb] >= thr_d).mean()) if not np.isnan(thr_d) else np.nan

            t8_rows.append({
                "detector_key": dkey,
                "detector_name": dinfo["name"],
                "paradigm": dinfo["paradigm"],
                "scope": "/".join(dinfo["scope_langs"]),
                "in_language_scope": in_scope,
                "language": lg_tag,
                "bbc_fpr_val_thr": bbc_fpr_v,
                "bbc_fpr_default_050": bbc_fpr_d,
                "selfwritten_fpr_val_thr": sw_fpr_v,
                "selfwritten_fpr_default_050": sw_fpr_d,
                "paraA_tpr_val_thr": pa_tpr_v,
                "paraA_tpr_default_050": pa_tpr_d,
                "paraA_roc_auc_vs_human": pa_auc,
                "paraA_fpr95_vs_human": pa_fpr95,
                "paraB_flagged_val_thr": pb_flag_v,
                "paraB_flagged_default_050": pb_flag_d,
            })

    table8_df = pd.DataFrame(t8_rows)
    table8_df.to_csv(LOCAL_OUT_DIR / "tables" / "table8_detector_benchmark_extra_stress.csv", index=False)

    # --------------------------------------------------------------------------
    # 3.8 Render Publication-Ready 300-DPI Benchmark Figures (Fig 8 & Fig 9)
    # --------------------------------------------------------------------------
    logger.info("Rendering 300-DPI Detector Benchmark Figures (Fig 8 & Fig 9)...")
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]

    # FIGURE 8: Main Test Benchmark (Panel A: Multilingual Overall Seen vs OOD; Panel B: Per-Language Fair OOD Duel)
    fig8, (ax8a, ax8b) = plt.subplots(1, 2, figsize=(18.5, 6.0))

    multi_keys = [k for k in ("ours_mdeberta", "ours_tfidf", "fast_detectgpt", "log_likelihood", "xlmr_hc3_multi") if k in DETECTORS]
    p8a_rows = []
    for k in multi_keys:
        sub_s = table7_df[(table7_df["detector_key"] == k) & (table7_df["slice"] == "Overall_Seen")].iloc[0]
        sub_o = table7_df[(table7_df["detector_key"] == k) & (table7_df["slice"] == "Overall_Unseen_OOD")].iloc[0]
        p8a_rows.append({"Detector": DETECTORS[k]["short_name"], "Regime": "Seen LLMs (Gemini + Qwen)", "AUC": sub_s["roc_auc"]})
        p8a_rows.append({"Detector": DETECTORS[k]["short_name"], "Regime": "Unseen OOD (GPT-6.2 + Claude)", "AUC": sub_o["roc_auc"]})
    p8a_df = pd.DataFrame(p8a_rows)
    sns.barplot(data=p8a_df, x="Detector", y="AUC", hue="Regime", palette=["#1f77b4", "#d62728"], ax=ax8a)
    ax8a.set_ylim(0.35, 1.08)
    ax8a.axhline(0.50, color="#888888", ls=":", lw=1.2, label="Random Chance (0.50)")
    ax8a.set_xlabel("")
    ax8a.set_ylabel("ROC-AUC (Threshold-Free, Higher = Better)")
    ax8a.set_title("A. All-Language (EN+ID+ZH) Detectors: Seen vs. Unseen OOD", fontweight="bold", pad=26)
    ax8a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=8.5, frameon=False)
    for cont in ax8a.containers:
        try:
            ax8a.bar_label(cont, fmt="%.3f", fontsize=8.0, padding=2)
        except Exception:
            pass

    # Panel B: Per-Language Unseen OOD ROC-AUC (Fair Language-Matched Specialists + Multilingual Detectors)
    p8b_rows = []
    lang_panel_specs = [
        ("Unseen_OOD_EN", "English\n(OOD)", ["ours_mdeberta", "ours_tfidf", "fast_detectgpt", "xlmr_hc3_multi", "radar_vicuna", "hc3_roberta_en"]),
        ("Unseen_OOD_ID", "Indonesian\n(OOD)", ["ours_mdeberta", "ours_tfidf", "fast_detectgpt", "xlmr_hc3_multi", "radar_vicuna"]),
        ("Unseen_OOD_ZH", "Trad. Chinese\n(OOD)", ["ours_mdeberta", "ours_tfidf", "fast_detectgpt", "xlmr_hc3_multi", "hc3_roberta_zh"]),
    ]
    det_plot_labels = {
        "ours_mdeberta": "mDeBERTa-v3 (Ours)",
        "ours_tfidf": "Char-TFIDF (Ours)",
        "fast_detectgpt": "Fast-DetectGPT (ICLR'24)",
        "xlmr_hc3_multi": "XLM-R-HC3 (Multi)",
        "radar_vicuna": "RADAR (NeurIPS'23 EN)",
        "hc3_roberta_en": "HC3-RoBERTa (EN)",
        "hc3_roberta_zh": "HC3-RoBERTa (ZH)",
    }
    det_palette = {
        "mDeBERTa-v3 (Ours)": "#1b4f72",
        "Char-TFIDF (Ours)": "#5dade2",
        "Fast-DetectGPT (ICLR'24)": "#27ae60",
        "XLM-R-HC3 (Multi)": "#f39c12",
        "RADAR (NeurIPS'23 EN)": "#c0392b",
        "HC3-RoBERTa (EN)": "#8e44ad",
        "HC3-RoBERTa (ZH)": "#d35400",
    }
    for sl_id, lg_lbl, klist in lang_panel_specs:
        for k in klist:
            if k not in DETECTORS:
                continue
            r = table7_df[(table7_df["detector_key"] == k) & (table7_df["slice"] == sl_id)].iloc[0]
            p8b_rows.append({"Language": lg_lbl, "Detector": det_plot_labels[k], "AUC": r["roc_auc"]})
    p8b_df = pd.DataFrame(p8b_rows)
    sns.barplot(data=p8b_df, x="Language", y="AUC", hue="Detector", palette=det_palette, ax=ax8b)
    ax8b.set_ylim(0.35, 1.09)
    ax8b.axhline(0.50, color="#888888", ls=":", lw=1.2)
    ax8b.set_xlabel("")
    ax8b.set_ylabel("Unseen OOD ROC-AUC (GPT-6.2 + Claude)")
    ax8b.set_title("B. Per-Language Unseen OOD Duel (incl. Language Specialists)", fontweight="bold", pad=26)
    ax8b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, fontsize=7.6, frameon=False)
    for cont in ax8b.containers:
        try:
            ax8b.bar_label(cont, fmt="%.2f", fontsize=7.2, padding=2)
        except Exception:
            pass

    fig8.suptitle("Benchmark Comparison Against Existing Open-Source AI-Text Detectors (Main Test Set, n=1,495)", fontweight="bold", y=1.04)
    fig8.tight_layout()
    fig8.savefig(LOCAL_OUT_DIR / "figures" / "fig8_detector_benchmark_ood_comparison.png", bbox_inches="tight")
    fig8.savefig(LOCAL_OUT_DIR / "figures" / "fig8_detector_benchmark_ood_comparison.pdf", bbox_inches="tight")
    plt.close(fig8)

    # FIGURE 9: Extra Stress-Test Benchmark (Panel A: External Human FPR; Panel B: Paraphrase A ROC-AUC vs Paraphrase B Shift)
    fig9, (ax9a, ax9b) = plt.subplots(1, 2, figsize=(17.0, 5.6))

    p9a_rows = []
    for k in multi_keys:
        r = table8_df[(table8_df["detector_key"] == k) & (table8_df["language"] == "ALL")].iloc[0]
        p9a_rows.append({"Detector": DETECTORS[k]["short_name"], "Suite": "BBC News External (n=300)", "FPR": r["bbc_fpr_val_thr"] * 100.0})
        p9a_rows.append({"Detector": DETECTORS[k]["short_name"], "Suite": "Team Self-Written v2 (n=90)", "FPR": r["selfwritten_fpr_val_thr"] * 100.0})
    p9a_df = pd.DataFrame(p9a_rows)
    sns.barplot(data=p9a_df, x="Detector", y="FPR", hue="Suite", palette=["#2e86c1", "#28b463"], ax=ax9a)
    ax9a.set_ylim(0, min(115.0, max(20.0, float(p9a_df["FPR"].max()) + 15.0)))
    ax9a.set_xlabel("")
    ax9a.set_ylabel("Pure-Human False Positive Rate (%) @ Val Thr")
    ax9a.set_title("A. External Pure-Human Generalization (All 3 Languages, Lower = Better)", fontweight="bold", pad=26)
    ax9a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=8.5, frameon=False)
    for cont in ax9a.containers:
        try:
            ax9a.bar_label(cont, fmt="%.1f%%", fontsize=8.0, padding=2)
        except Exception:
            pass

    # Panel B: Paraphrase Scenario A ROC-AUC (All 3 Langs + Fair EN Comparison with RADAR)
    p9b_rows = []
    para_compare_keys = [k for k in ("ours_mdeberta", "ours_tfidf", "fast_detectgpt", "xlmr_hc3_multi", "radar_vicuna", "hc3_roberta_en") if k in DETECTORS]
    for k in para_compare_keys:
        # Show EN Paraphrase A AUC (where RADAR & HC3-RoBERTa-EN are 100% fair!) alongside ALL-lang AUC for multilingual models
        r_en = table8_df[(table8_df["detector_key"] == k) & (table8_df["language"] == "en")].iloc[0]
        p9b_rows.append({"Detector": DETECTORS[k]["short_name"], "Scope": "English Paraphrase A (n=52)", "AUC": r_en["paraA_roc_auc_vs_human"]})
        if len(DETECTORS[k]["scope_langs"]) == 3:
            r_all = table8_df[(table8_df["detector_key"] == k) & (table8_df["language"] == "ALL")].iloc[0]
            p9b_rows.append({"Detector": DETECTORS[k]["short_name"], "Scope": "All-3-Lang Paraphrase A (n=156)", "AUC": r_all["paraA_roc_auc_vs_human"]})
    p9b_df = pd.DataFrame(p9b_rows)
    sns.barplot(data=p9b_df, x="Detector", y="AUC", hue="Scope", palette=["#e74c3c", "#7d3c98"], ax=ax9b)
    ax9b.set_ylim(0.35, 1.08)
    ax9b.axhline(0.50, color="#888888", ls=":", lw=1.2)
    ax9b.set_xlabel("")
    ax9b.set_ylabel("Paraphrase Scenario A ROC-AUC vs. Human")
    ax9b.set_title("B. Paraphrase A Robustness (incl. NeurIPS'23 RADAR on EN)", fontweight="bold", pad=26)
    ax9b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=8.3, frameon=False)
    for cont in ax9b.containers:
        try:
            ax9b.bar_label(cont, fmt="%.3f", fontsize=7.8, padding=2)
        except Exception:
            pass

    fig9.suptitle("External Stress-Test Benchmark: Pure-Human Safety & Paraphrase Robustness (n=702)", fontweight="bold", y=1.04)
    fig9.tight_layout()
    fig9.savefig(LOCAL_OUT_DIR / "figures" / "fig9_detector_benchmark_stress_tests.png", bbox_inches="tight")
    fig9.savefig(LOCAL_OUT_DIR / "figures" / "fig9_detector_benchmark_stress_tests.pdf", bbox_inches="tight")
    plt.close(fig9)

    # --------------------------------------------------------------------------
    # 3.9 Write Comprehensive Markdown Benchmark Report
    # --------------------------------------------------------------------------
    elapsed_sec = time.time() - pipeline_t0
    md = [
        f"# Group 30 — Existing Open-Source Detector Benchmark Report (`{RUN_TIMESTAMP}`)",
        "",
        "## 1. Experimental Fairness & Methodology",
        f"- **Evaluated Datasets:** Exact Main Test Set (`n={N_TEST}`, Seen `Gemini/Qwen` + Unseen OOD `GPT-6.2/Claude` + `Human`) AND Latest Extra Stress-Test Set (`n={N_EXTRA}`, BBC `300` + Self-Written v2 `90` + Paraphrase A/B `312` from `{DRIVE_EXTRA_RUN_DIR.name}`).",
        "- **Identical Input Preprocessing:** Every external detector receives the exact same `clean_text_universal` text used for `mDeBERTa-v3-base` and `Char-TFIDF` (no Wikipedia `[1]` bracket shortcuts).",
        "- **Fair Evaluation Protocol:** Primary comparison uses threshold-free **`ROC-AUC`** and **`FPR @ 95% TPR`**. Thresholded metrics (`Macro-F1`, `External Human FPR`, `Paraphrase Recall/Flagged`) calibrate `tau_val*` strictly on the held-out **Validation Set (`n=359`, Seen only, zero test leakage)** within each detector's native language scope; default `0.50` probabilities are also logged in CSVs.",
        "- **Zero-Shot Neutrality Note:** `Fast-DetectGPT` and `Log-Likelihood` use open multilingual `Qwen/Qwen2.5-1.5B` (natively fluent in EN/ID/ZH) and are completely generator-neutral on the critical **Unseen OOD (`GPT-6.2 + Claude Haiku 5.5`)** evaluation.",
        f"- **Hardware & Total Runtime:** `{gpu_name}` (`{elapsed_sec:.1f}s` total for all detectors across `{len(ALL_TEXTS)}` texts).",
        "",
        "## 2. Table 7A — All-Language Benchmark (Main Test: Seen vs. Unseen OOD, EN+ID+ZH)",
        "| Detector | Paradigm | Scope | Seen AUC | Seen FPR@95% | **OOD AUC** | **OOD FPR@95%** | OOD Macro-F1 (`tau_val*`) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for dkey, dinfo in DETECTORS.items():
        rs = table7_df[(table7_df["detector_key"] == dkey) & (table7_df["slice"] == "Overall_Seen")].iloc[0]
        ro = table7_df[(table7_df["detector_key"] == dkey) & (table7_df["slice"] == "Overall_Unseen_OOD")].iloc[0]
        md.append(
            f"| {dinfo['name']} | {dinfo['paradigm']} | `{'/'.join(dinfo['scope_langs'])}` | "
            f"`{rs['roc_auc']:.4f}` | `{rs['fpr_at_95tpr']:.2%}` | "
            f"**`{ro['roc_auc']:.4f}`** | **`{ro['fpr_at_95tpr']:.2%}`** | `{ro['macro_f1_val_thr']:.4f}` |"
        )

    md.extend([
        "",
        "## 3. Table 7B — Per-Language Unseen OOD Duel (`GPT-6.2 + Claude Haiku 5.5`, ROC-AUC / FPR@95%)",
        "*Note: `RADAR` & `HC3-RoBERTa-EN` are evaluated fairly on EN (with ID/ZH shown to illustrate monolingual breakdown); `HC3-RoBERTa-ZH` is evaluated fairly on ZH.*",
        "",
        "| Detector | Scope | EN OOD AUC (FPR@95%) | ID OOD AUC (FPR@95%) | ZH OOD AUC (FPR@95%) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for dkey, dinfo in DETECTORS.items():
        ren = table7_df[(table7_df["detector_key"] == dkey) & (table7_df["slice"] == "Unseen_OOD_EN")].iloc[0]
        rid = table7_df[(table7_df["detector_key"] == dkey) & (table7_df["slice"] == "Unseen_OOD_ID")].iloc[0]
        rzh = table7_df[(table7_df["detector_key"] == dkey) & (table7_df["slice"] == "Unseen_OOD_ZH")].iloc[0]
        md.append(
            f"| {dinfo['name']} | `{'/'.join(dinfo['scope_langs'])}` | "
            f"`{ren['roc_auc']:.4f}` (`{ren['fpr_at_95tpr']:.1%}`) | "
            f"`{rid['roc_auc']:.4f}` (`{rid['fpr_at_95tpr']:.1%}`) | "
            f"`{rzh['roc_auc']:.4f}` (`{rzh['fpr_at_95tpr']:.1%}`) |"
        )

    md.extend([
        "",
        "## 4. Table 8 — Extra Stress-Test Comparison (BBC External, Self-Written v2, Paraphrase A & B)",
        "*Showing ALL-3-language metrics for multilingual detectors, plus native-language rows (`EN` for RADAR/HC3-EN, `ZH` for HC3-ZH).*",
        "",
        "| Detector | Eval Lang | BBC FPR (`tau_val*`) | Self-Written FPR (`tau_val*`) | Para A Recall (`tau_val*`) | **Para A AUC vs Human** | Para B Flagged (`tau_val*`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dkey, dinfo in DETECTORS.items():
        target_lg = "ALL" if len(dinfo["scope_langs"]) == 3 else dinfo["scope_langs"][0]
        r = table8_df[(table8_df["detector_key"] == dkey) & (table8_df["language"] == target_lg)].iloc[0]
        md.append(
            f"| {dinfo['name']} | `{target_lg}` | `{r['bbc_fpr_val_thr']:.2%}` | "
            f"`{r['selfwritten_fpr_val_thr']:.2%}` | `{r['paraA_tpr_val_thr']:.2%}` | "
            f"**`{r['paraA_roc_auc_vs_human']:.4f}`** | `{r['paraB_flagged_val_thr']:.2%}` |"
        )

    report_path = LOCAL_OUT_DIR / "G30_Detector_Benchmark_Report.md"
    report_text = "\n".join(md) + "\n"
    report_path.write_text(report_text, encoding="utf-8")

    logger.info("=" * 82)
    logger.info("EXTERNAL DETECTOR BENCHMARK COMPLETE! Headline Unseen OOD ROC-AUC:")
    for dkey, dinfo in DETECTORS.items():
        ro = table7_df[(table7_df["detector_key"] == dkey) & (table7_df["slice"] == "Overall_Unseen_OOD")].iloc[0]
        ren = table7_df[(table7_df["detector_key"] == dkey) & (table7_df["slice"] == "Unseen_OOD_EN")].iloc[0]
        rzh = table7_df[(table7_df["detector_key"] == dkey) & (table7_df["slice"] == "Unseen_OOD_ZH")].iloc[0]
        logger.info(
            f"  - {dinfo['name']:<44} | OOD ALL: {ro['roc_auc']:.4f} (FPR@95%: {ro['fpr_at_95tpr']:.1%}) | "
            f"EN: {ren['roc_auc']:.4f} | ZH: {rzh['roc_auc']:.4f}"
        )
    logger.info("=" * 82)
    for _h in logger.handlers:
        _h.flush()

    # Package 1-click results bundle locally
    bundle_zip = LOCAL_OUT_DIR / f"G30_Detector_Benchmark_Bundle_{RUN_TIMESTAMP}.zip"
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder in ("tables", "predictions", "figures", "logs"):
            for fp in (LOCAL_OUT_DIR / folder).rglob("*"):
                if fp.is_file():
                    zf.write(fp, fp.relative_to(LOCAL_OUT_DIR))
        zf.write(report_path, report_path.name)

    print("\n" + report_text)

    # ==========================================================================
    # STEP 4: SEQUENTIAL SAVE TO DRIVE, FLUSH FUSE & AUTO-DISCONNECT RUNTIME
    # ==========================================================================
    print("\n" + "=" * 82)
    print("STEP 4/4: Saving Benchmark Results to Google Drive, Flushing & Auto-Disconnecting T4...")
    print("=" * 82)
    sync_outputs_to_drive_and_disconnect(exit_status="SUCCESS", unassign_runtime=True)

except Exception:
    tb_text = traceback.format_exc()
    try:
        (LOCAL_OUT_DIR / "logs" / "FATAL_ERROR_TRACEBACK.txt").write_text(tb_text, encoding="utf-8")
        logger.error(f"Benchmark error:\n{tb_text}")
    except Exception:
        print(tb_text)
    sync_outputs_to_drive_and_disconnect(
        exit_status="ERROR_LOG_SAVED",
        unassign_runtime=bool(BENCH_CONFIG["disconnect_on_runtime_error"]),
    )
    raise
