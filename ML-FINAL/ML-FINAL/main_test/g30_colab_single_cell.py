# ==============================================================================
# GROUP 30 — MULTILINGUAL CROSS-GENERATOR AI-TEXT DETECTION (ACL/EMNLP PIPELINE)
# Single-Cell End-to-End Google Colab Execution Script (NVIDIA L4 Optimized)
#
# Exact Workflow Execution Order:
#   1. Mount Google Drive (/content/drive) & verify persistent write access
#   2. Interactive dataset .zip upload via google.colab.files.upload()
#   3. Full preprocessing, debiasing, Char-TFIDF baseline + mDeBERTa-v3-base
#      BF16/TF32 training (FP32 master weights, remainder-exact grad accumulation,
#      ZERO GradScaler), validation calibration, OOD & shortcut evaluation, and
#      saving all weights, CSV tables, predictions, logs, and 300-DPI charts
#      directly to Google Drive
#   4. Atomic Google Drive flush (os.sync + drive.flush_and_unmount) followed
#      by automatic Colab runtime termination (runtime.unassign())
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
# 0. GLOBAL EXPERIMENT HYPERPARAMETERS & WORKFLOW FLAGS
# ==============================================================================
EXP_CONFIG = {
    "project_name": "G30_Multilingual_AI_Detection",
    "drive_root_subpath": "MyDrive/G30_Multilingual_AI_Detection",
    "model_name": "microsoft/mdeberta-v3-base",   # Alternative: "FacebookAI/xlm-roberta-base"
    "seed": 42,
    "val_topic_fraction": 0.20,                   # 160 Train shared topics / 40 Val shared topics
    "max_length": 512,                            # Zero-truncation coverage across EN, ID, Traditional ZH
    "pad_to_multiple_of": 8,                      # Tensor Core 8-multiple dimension alignment
    "micro_batch_size": 16,                       # ~7.5 GB VRAM on 22 GB NVIDIA L4
    "eval_batch_size": 32,
    "grad_accum_steps": 2,                        # Effective batch size = 16 * 2 = 32
    "epochs": 5,
    "encoder_lr": 2.0e-5,
    "head_lr": 5.0e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.10,
    "label_smoothing": 0.05,
    "dropout": 0.20,
    "max_grad_norm": 1.0,
    "bootstrap_iters": 1000,                      # Stratified 95% CIs on ROC-AUC and FPR@95%TPR
    "target_tpr": 0.95,                           # Neyman-Pearson operational target (95% TPR)
    "auto_disconnect": True,                      # Step 4: runtime.unassign() upon completion
    "disconnect_on_runtime_error": True,          # Prevent idle GPU billing if an unattended run crashes
}

# ==============================================================================
# STEP 1: AUTOMATICALLY MOUNT GOOGLE DRIVE & INITIALIZE OUTPUT DIRECTORIES
# ==============================================================================
print("=" * 82)
print("STEP 1/4: Mounting Google Drive & Preparing Persistent Output Workspace...")
print("=" * 82)

try:
    from google.colab import drive, files, runtime
    IN_COLAB = True
except ImportError as exc:
    raise RuntimeError(
        "This single-cell pipeline is designed for Google Colab "
        "(requires google.colab.drive, files, and runtime)."
    ) from exc

DRIVE_MOUNT_POINT = Path("/content/drive")
drive.mount(str(DRIVE_MOUNT_POINT), force_remount=False)

RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
DRIVE_PROJECT_ROOT = DRIVE_MOUNT_POINT / EXP_CONFIG["drive_root_subpath"]
DRIVE_RUN_DIR = DRIVE_PROJECT_ROOT / f"run_{RUN_TIMESTAMP}"

DIRS = {
    "checkpoints": DRIVE_RUN_DIR / "checkpoints",
    "tables": DRIVE_RUN_DIR / "tables",
    "predictions": DRIVE_RUN_DIR / "predictions",
    "figures": DRIVE_RUN_DIR / "figures",
    "logs": DRIVE_RUN_DIR / "logs",
}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

# Verify Google Drive write permission immediately before proceeding
_sentinel = DRIVE_RUN_DIR / "_write_probe.tmp"
_sentinel.write_text("ok", encoding="utf-8")
_sentinel.unlink()

LOCAL_WORK_DIR = Path("/content/g30_local_workspace")
if LOCAL_WORK_DIR.exists():
    shutil.rmtree(LOCAL_WORK_DIR)
LOCAL_EXTRACT_DIR = LOCAL_WORK_DIR / "extracted"
LOCAL_EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

# Configure dual logging (Console + Persistent Google Drive Log File)
LOG_FILE_PATH = DIRS["logs"] / "experiment_execution.log"
logger = logging.getLogger("G30_Pipeline")
logger.setLevel(logging.INFO)
logger.handlers.clear()
_fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
_sh = logging.StreamHandler(sys.stdout)
_sh.setFormatter(_fmt)
_fh = logging.FileHandler(LOG_FILE_PATH, mode="w", encoding="utf-8")
_fh.setFormatter(_fmt)
logger.addHandler(_sh)
logger.addHandler(_fh)
logger.propagate = False

logger.info(f"Google Drive mounted successfully. Output directory: {DRIVE_RUN_DIR}")

# ==============================================================================
# STEP 2: INTERACTIVE DATASET .ZIP UPLOAD PROMPT
# ==============================================================================
print("\n" + "=" * 82)
print("STEP 2/4: Interactive Dataset Archive Upload")
print("Please select your dataset .zip file (e.g., MLFinal_datasets.zip or G30_Handover_Files.zip).")
print("Once upload reaches 100%, the rest of the pipeline runs 100% unattended!")
print("=" * 82)

uploaded_files = files.upload()
if not uploaded_files:
    raise ValueError("No file was uploaded. Please re-run the cell and upload your dataset .zip archive.")

uploaded_name = next(iter(uploaded_files.keys()))
if not uploaded_name.lower().endswith(".zip"):
    raise ValueError(f"Expected a .zip archive, but received '{uploaded_name}'.")

raw_zip_bytes = uploaded_files[uploaded_name]
zip_sha256 = hashlib.sha256(raw_zip_bytes).hexdigest()
local_zip_path = LOCAL_WORK_DIR / uploaded_name
local_zip_path.write_bytes(raw_zip_bytes)
del raw_zip_bytes, uploaded_files
gc.collect()

logger.info(
    f"Uploaded archive saved: {uploaded_name} "
    f"({local_zip_path.stat().st_size / (1024 * 1024):.2f} MB | SHA256: {zip_sha256[:16]}...)"
)


def extract_zip_recursively(zip_path: Path, target_dir: Path, max_depth: int = 3) -> None:
    """Extracts outer .zip and any nested dataset .zip archives (ignoring macOS resource forks)."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if "__MACOSX" in member.filename or Path(member.filename).name.startswith("._"):
                continue
            zf.extract(member, target_dir)
    if max_depth > 0:
        nested_zips = [
            p for p in target_dir.rglob("*.zip")
            if "__MACOSX" not in str(p) and not p.name.startswith("._")
        ]
        for nz in nested_zips:
            sub_out = nz.parent / f"_unzipped_{nz.stem}"
            if not sub_out.exists():
                sub_out.mkdir(parents=True, exist_ok=True)
                extract_zip_recursively(nz, sub_out, max_depth=max_depth - 1)


extract_zip_recursively(local_zip_path, LOCAL_EXTRACT_DIR)
logger.info("Dataset archive extracted cleanly.")


def flush_drive_and_disconnect(exit_status: str) -> None:
    """Flushes Linux page cache and unmounts Google Drive FUSE cleanly before runtime.unassign()."""
    logger.info(f"Finalizing Google Drive persistence (status={exit_status})...")
    for h in list(logger.handlers):
        try:
            h.flush()
            if isinstance(h, logging.FileHandler):
                h.close()
                logger.removeHandler(h)
        except Exception:
            pass
    try:
        os.sync()
    except Exception:
        pass
    time.sleep(2)
    if IN_COLAB:
        try:
            print("Flushing Google Drive FUSE write-back cache (drive.flush_and_unmount)...")
            drive.flush_and_unmount()
            print("Google Drive safely flushed and unmounted.")
        except Exception as e:
            print(f"Warning during drive.flush_and_unmount(): {e}")
    time.sleep(3)
    if IN_COLAB and EXP_CONFIG["auto_disconnect"]:
        print("Calling google.colab.runtime.unassign() to release L4 GPU resources now...")
        runtime.unassign()


# ==============================================================================
# STEP 3: FULL COMPUTATION, MODEL TRAINING, EVALUATION & GOOGLE DRIVE STORAGE
# ==============================================================================
pipeline_start_time = time.time()

try:
    print("\n" + "=" * 82)
    print("STEP 3/4: Installing/Verifying Dependencies, Configuring L4 GPU & Running Pipeline")
    print("=" * 82)

    # --------------------------------------------------------------------------
    # 3.1 Verify / Install Required Python Packages
    # --------------------------------------------------------------------------
    REQUIRED_SPECS = [
        ("transformers", "transformers>=4.40.0"),
        ("sentencepiece", "sentencepiece"),
        ("google.protobuf", "protobuf"),
        ("tiktoken", "tiktoken"),
        ("safetensors", "safetensors"),
        ("sklearn", "scikit-learn"),
        ("scipy", "scipy"),
        ("seaborn", "seaborn"),
        ("joblib", "joblib"),
    ]
    missing_pkgs = [
        pip_pkg for mod_name, pip_pkg in REQUIRED_SPECS
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing_pkgs:
        logger.info(f"Installing missing dependencies: {missing_pkgs}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs])

    import joblib
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy.special import softmax as scipy_softmax
    from scipy.optimize import minimize_scalar
    from sklearn.model_selection import StratifiedShuffleSplit, ShuffleSplit
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline as SklearnPipeline
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        roc_auc_score,
        average_precision_score,
        roc_curve,
        confusion_matrix,
    )

    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    transformers.logging.set_verbosity_error()

    # --------------------------------------------------------------------------
    # 3.2 Reproducibility & NVIDIA L4 Ada Lovelace Hardware Configuration
    # --------------------------------------------------------------------------
    def seed_everything(seed: int) -> None:
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

    SEED = EXP_CONFIG["seed"]
    seed_everything(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected! Please select an NVIDIA L4 GPU runtime in Google Colab "
            "(Runtime -> Change runtime type -> L4 GPU)."
        )

    DEVICE = torch.device("cuda")
    gpu_props = torch.cuda.get_device_properties(0)
    gpu_name = gpu_props.name
    gpu_vram_gb = gpu_props.total_memory / (1024 ** 3)
    compute_cap = f"{gpu_props.major}.{gpu_props.minor}"
    bf16_supported = bool(torch.cuda.is_bf16_supported())

    # Enable Ada Lovelace TF32 Tensor Core acceleration without mixing legacy/new PyTorch 2.9+ APIs
    tf32_status = "disabled"
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        tf32_status = (
            f"Matmul={torch.backends.cuda.matmul.allow_tf32}, "
            f"cuDNN={torch.backends.cudnn.allow_tf32}"
        )
    except Exception:
        try:
            torch.set_float32_matmul_precision("high")
            tf32_status = "float32_matmul_precision=high"
        except Exception as e_tf32:
            tf32_status = f"unavailable ({e_tf32})"

    logger.info(
        f"Hardware Ready | GPU: {gpu_name} (CC {compute_cap}, {gpu_vram_gb:.2f} GB VRAM) | "
        f"PyTorch: {torch.__version__} | Transformers: {transformers.__version__} | "
        f"BF16 Native: {bf16_supported} | TF32 ({tf32_status})"
    )

    if not bf16_supported:
        raise RuntimeError(
            f"Current GPU ({gpu_name}, CC {compute_cap}) does not support native BFloat16. "
            "Please attach an Ampere/Ada Lovelace GPU (such as NVIDIA L4)."
        )

    # --------------------------------------------------------------------------
    # 3.3 Forensic Dataset Discovery, Schema Harmonization & Debiasing
    # --------------------------------------------------------------------------
    def locate_unique_csv(filename: str, required: bool = True) -> Path | None:
        matches = [
            p for p in LOCAL_EXTRACT_DIR.rglob(filename)
            if "__MACOSX" not in str(p) and not p.name.startswith("._")
        ]
        if not matches:
            if required:
                raise FileNotFoundError(f"Required dataset file '{filename}' was not found inside the uploaded .zip!")
            return None
        matches.sort(key=lambda p: ("_unzipped_" in str(p), len(p.parts), str(p)))
        return matches[0]

    LANGS = ["en", "id", "zh"]

    # Load shared 300-topic parallel concept table
    topics_csv_path = locate_unique_csv("topics_shared.csv", required=False)
    topic_section_map: dict[str, str] = {}
    if topics_csv_path is not None:
        topics_df = pd.read_csv(topics_csv_path, encoding="utf-8-sig")
        for _, r in topics_df.iterrows():
            t_idx = f"{int(r['topic_no']):04d}"
            topic_section_map[t_idx] = str(r.get("section", "General")).strip() or "General"
        logger.info(f"Loaded topics_shared.csv ({len(topic_section_map)} parallel cross-lingual topics).")

    def extract_topic_idx(row_id: str) -> str:
        m = re.search(r"(\d{4})$", str(row_id).strip())
        if not m:
            raise ValueError(f"Cannot parse 4-digit canonical topic_idx from id='{row_id}'.")
        return m.group(1)

    def normalize_generator_family(gen_str: str) -> str:
        g = str(gen_str).strip().lower()
        if g == "human":
            return "human"
        for fam in ("gemini", "qwen", "gpt", "claude"):
            if fam in g:
                return fam
        return g.split(":")[0]

    # Load Human + Seen-AI master tables (strictly partitioning 'train' vs 'test' inside main_{lang}.csv)
    seen_frames = []
    for lang in LANGS:
        main_path = locate_unique_csv(f"main_{lang}.csv", required=False)
        h_split_path = locate_unique_csv(f"human_{lang}_split.csv", required=False)
        gem_path = locate_unique_csv(f"ai_{lang}_gemini.csv", required=False)
        qwen_path = locate_unique_csv(f"ai_{lang}_qwen.csv", required=False)

        if main_path is not None:
            df_lang = pd.read_csv(main_path, encoding="utf-8-sig")
            component_paths = [p for p in (h_split_path, gem_path, qwen_path) if p is not None]
            if len(component_paths) == 3:
                comp_ids = set()
                for cp in component_paths:
                    comp_ids.update(pd.read_csv(cp, encoding="utf-8-sig")["id"].astype(str))
                assert set(df_lang["id"].astype(str)) == comp_ids, (
                    f"ID mismatch between main_{lang}.csv and component split files!"
                )
        else:
            if any(p is None for p in (h_split_path, gem_path, qwen_path)):
                raise FileNotFoundError(
                    f"Neither main_{lang}.csv nor complete split CSVs found for language '{lang}'."
                )
            h_df = pd.read_csv(h_split_path, encoding="utf-8-sig").assign(role="human")
            g_df = pd.read_csv(gem_path, encoding="utf-8-sig")
            q_df = pd.read_csv(qwen_path, encoding="utf-8-sig")
            keep_cols = ["id", "language", "label", "generator", "topic", "text", "source_and_license", "role", "split"]
            df_lang = pd.concat([h_df[keep_cols], g_df[keep_cols], q_df[keep_cols]], ignore_index=True)

        seen_frames.append(df_lang)

    seen_master_df = pd.concat(seen_frames, ignore_index=True)

    # Load Unseen OOD Test Tables (ChatGPT & Claude) and harmonize schema
    gpt_path = locate_unique_csv("unseen_gpt_responses.csv", required=True)
    claude_path = locate_unique_csv("unseen_claude_responses.csv", required=True)

    gpt_raw = pd.read_csv(gpt_path, encoding="utf-8-sig")
    gpt_chat_models = gpt_raw["chat_model"].astype(str).str.strip() if "chat_model" in gpt_raw.columns else "GPT-6.2"
    gpt_df = pd.DataFrame({
        "id": gpt_raw["id"].astype(str).str.strip(),
        "language": gpt_raw["language"].astype(str).str.strip().str.lower(),
        "label": "ai",
        "generator": "gpt:" + gpt_chat_models,
        "topic": gpt_raw["topic"].astype(str).str.strip(),
        "text": gpt_raw["text"].astype(str),
        "source_and_license": "Generated OOD (ChatGPT)",
        "role": "unseen_test",
        "split": "test",
    })

    claude_raw = pd.read_csv(claude_path, encoding="utf-8-sig")
    claude_gen_col = claude_raw["generator"].astype(str).str.strip()
    claude_gen_norm = claude_gen_col.map(lambda s: s if s.startswith("claude:") else f"claude:{s}")
    claude_df = pd.DataFrame({
        "id": claude_raw["id"].astype(str).str.strip(),
        "language": claude_raw["language"].astype(str).str.strip().str.lower(),
        "label": "ai",
        "generator": claude_gen_norm,
        "topic": claude_raw["topic"].astype(str).str.strip(),
        "text": claude_raw["text"].astype(str),
        "source_and_license": claude_raw.get("source_and_license", "Generated OOD (Claude)"),
        "role": "unseen_test",
        "split": "test",
    })

    canonical_cols = ["id", "language", "label", "generator", "topic", "text", "source_and_license", "role", "split"]
    full_df = pd.concat([seen_master_df[canonical_cols], gpt_df[canonical_cols], claude_df[canonical_cols]], ignore_index=True)

    full_df["id"] = full_df["id"].astype(str).str.strip()
    full_df["language"] = full_df["language"].astype(str).str.strip().str.lower()
    full_df["label"] = full_df["label"].astype(str).str.strip().str.lower()
    full_df["split"] = full_df["split"].astype(str).str.strip().str.lower()
    full_df["topic"] = full_df["topic"].astype(str).str.strip()
    full_df["topic_idx"] = full_df["id"].map(extract_topic_idx)
    full_df["section"] = full_df["topic_idx"].map(lambda idx: topic_section_map.get(idx, "General"))
    full_df["gen_family"] = full_df["generator"].map(normalize_generator_family)
    full_df["label_id"] = full_df["label"].map({"human": 0, "ai": 1})

    # --------------------------------------------------------------------------
    # 3.4 Universal Deterministic Text Hygiene & Counterfactual Shortcut Stripping
    # --------------------------------------------------------------------------
    _CJK_BLOCK = r"\u3000-\u303f\u4e00-\u9fff\uff00-\uffef"

    def clean_text_universal(text: str, lang: str) -> str:
        """
        Applies uniform NFC Unicode canonicalization, straightens residual curly quotes,
        removes stray markdown/citation artifacts, and eliminates CJK-adjacent ASCII
        paragraph-join spaces in Traditional Chinese while preserving Latin spacing.
        """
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

    def strip_parenthetical_shortcuts(text: str, lang: str) -> str:
        """
        Counterfactual diagnostic transform: removes inline parenthetical glosses (...) / （...）
        that appear in ~60% of Wikipedia human lead paragraphs vs <2% of Gemini/GPT texts.
        """
        t = str(text)
        for _ in range(2):
            t = re.sub(r"\s*\([^()]{1,160}\)", "", t)
            t = re.sub(r"\s*\uff08[^\uff08\uff09]{1,160}\uff09", "", t)
        t = re.sub(r"\s+([,.;:!?])", r"\1", t)
        return clean_text_universal(t, lang)

    full_df["text_clean"] = [
        clean_text_universal(txt, lg) for txt, lg in zip(full_df["text"], full_df["language"])
    ]
    full_df["text_no_parens"] = [
        strip_parenthetical_shortcuts(txt, lg) for txt, lg in zip(full_df["text_clean"], full_df["language"])
    ]

    # --------------------------------------------------------------------------
    # 3.5 Cross-Lingual Stratified Group Split (Zero Intra- or Cross-Lingual Leakage)
    # --------------------------------------------------------------------------
    raw_train_pool = full_df[full_df["split"] == "train"].copy()
    test_master_df = full_df[full_df["split"] == "test"].copy()

    unique_train_topics = (
        raw_train_pool[["topic_idx", "section"]]
        .drop_duplicates("topic_idx")
        .sort_values("topic_idx")
        .reset_index(drop=True)
    )
    sec_counts = unique_train_topics["section"].value_counts()
    strat_labels = unique_train_topics["section"].map(lambda s: s if sec_counts[s] >= 2 else "Other_Rare")

    if strat_labels.value_counts().min() >= 2:
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=EXP_CONFIG["val_topic_fraction"], random_state=SEED
        )
        tr_idx, va_idx = next(splitter.split(unique_train_topics["topic_idx"], strat_labels))
    else:
        splitter = ShuffleSplit(
            n_splits=1, test_size=EXP_CONFIG["val_topic_fraction"], random_state=SEED
        )
        tr_idx, va_idx = next(splitter.split(unique_train_topics["topic_idx"]))

    train_topic_set = set(unique_train_topics.iloc[tr_idx]["topic_idx"])
    val_topic_set = set(unique_train_topics.iloc[va_idx]["topic_idx"])
    test_topic_set = set(test_master_df["topic_idx"])

    train_df = raw_train_pool[raw_train_pool["topic_idx"].isin(train_topic_set)].reset_index(drop=True)
    val_df = raw_train_pool[raw_train_pool["topic_idx"].isin(val_topic_set)].reset_index(drop=True)
    test_df = test_master_df.reset_index(drop=True)

    # Hard Pre-Training Integrity & Zero-Leakage Gate
    assert full_df["id"].is_unique, "Duplicate sample IDs detected in harmonized dataset!"
    assert full_df["label_id"].isin([0, 1]).all(), "Invalid labels found outside {'human', 'ai'}!"
    assert (full_df["text_clean"].str.len() > 0).all(), "Empty text detected after normalization!"
    assert train_topic_set.isdisjoint(val_topic_set), "LEAKAGE: Train and Validation share topic_idx!"
    assert (train_topic_set | val_topic_set).isdisjoint(test_topic_set), "LEAKAGE: Train/Val and Test share topic_idx!"
    assert set(train_df["gen_family"]) <= {"human", "gemini", "qwen"}, "LEAKAGE: Unseen generator in Train!"
    assert set(val_df["gen_family"]) <= {"human", "gemini", "qwen"}, "LEAKAGE: Unseen generator in Validation!"
    assert set(full_df[full_df["gen_family"].isin(["gpt", "claude"])]["topic_idx"]) == test_topic_set, (
        "OOD topic mismatch: GPT/Claude topics do not match the exact 100 test topics!"
    )

    logger.info(
        f"Zero-Leakage Partition Verified | "
        f"Train: {len(train_df)} rows ({len(train_topic_set)} shared topics) | "
        f"Val: {len(val_df)} rows ({len(val_topic_set)} shared topics) | "
        f"Test (Seen+OOD): {len(test_df)} rows ({len(test_topic_set)} shared topics)"
    )
    logger.info(
        "Generator Breakdown Across Splits:\n"
        + full_df.assign(
            final_partition=np.where(
                full_df["topic_idx"].isin(train_topic_set),
                "train",
                np.where(full_df["topic_idx"].isin(val_topic_set), "val", "test"),
            )
        )
        .groupby(["final_partition", "gen_family", "language"])["id"]
        .count()
        .unstack(fill_value=0)
        .to_string()
    )

    # --------------------------------------------------------------------------
    # 3.6 Metric, Calibration & Stratified Bootstrap Utilities
    # --------------------------------------------------------------------------
    def fit_temperature_scaling(logits: np.ndarray, y_true: np.ndarray) -> float:
        """Fits post-hoc scalar temperature T > 0 on Validation logits via class-balanced NLL."""
        w = np.where(
            y_true == 0,
            len(y_true) / (2.0 * max(1, (y_true == 0).sum())),
            len(y_true) / (2.0 * max(1, (y_true == 1).sum())),
        )

        def _nll(temp: float) -> float:
            scaled = logits / max(temp, 1e-4)
            probs = scipy_softmax(scaled, axis=-1)
            p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
            return float(-np.mean(w * np.log(p_true)))

        res = minimize_scalar(_nll, bounds=(0.25, 5.0), method="bounded")
        return float(res.x) if res.success else 1.0

    def select_validation_thresholds(y_val: np.ndarray, p_val: np.ndarray, target_tpr: float = 0.95) -> dict:
        """Selects optimal Macro-F1 threshold and 95%-TPR Neyman-Pearson threshold STRICTLY on Validation."""
        grid = np.linspace(0.02, 0.98, 481)
        best_thr, best_f1 = 0.50, -1.0
        for thr in grid:
            preds = (p_val >= thr).astype(int)
            mf1 = f1_score(y_val, preds, average="macro", zero_division=0)
            if mf1 > best_f1:
                best_f1 = mf1
                best_thr = float(thr)

        fpr, tpr, roc_thrs = roc_curve(y_val, p_val, drop_intermediate=False)
        valid_idx = np.where(tpr >= target_tpr - 1e-12)[0]
        idx95 = int(valid_idx[0])
        thr_95_val = float(np.clip(roc_thrs[idx95], 0.0, 1.0))
        val_fpr95 = float(fpr[idx95])
        return {
            "tau_macro_f1": best_thr,
            "val_best_macro_f1": best_f1,
            "tau_tpr95": thr_95_val,
            "val_fpr_at_tpr95": val_fpr95,
        }

    def compute_fpr_at_target_tpr(y_true: np.ndarray, y_score: np.ndarray, target_tpr: float = 0.95) -> tuple[float, float]:
        fpr, tpr, thrs = roc_curve(y_true, y_score, drop_intermediate=False)
        valid = np.where(tpr >= target_tpr - 1e-12)[0]
        idx = int(valid[0])
        return float(fpr[idx]), float(thrs[idx])

    def evaluate_slice(
        y_true: np.ndarray,
        y_score: np.ndarray,
        tau_val_f1: float,
        tau_val_tpr95: float,
        n_boot: int = 1000,
        target_tpr: float = 0.95,
    ) -> dict:
        """Computes full conference metrics + 1,000-resample Stratified Bootstrap 95% CIs."""
        y_true = np.asarray(y_true, dtype=int)
        y_score = np.asarray(y_score, dtype=float)

        roc_auc = float(roc_auc_score(y_true, y_score))
        pr_auc = float(average_precision_score(y_true, y_score))
        fpr95, oracle_thr95 = compute_fpr_at_target_tpr(y_true, y_score, target_tpr=target_tpr)

        pred_cal = (y_score >= tau_val_f1).astype(int)
        pred_050 = (y_score >= 0.50).astype(int)
        pred_np95 = (y_score >= tau_val_tpr95).astype(int)

        acc_cal = float(accuracy_score(y_true, pred_cal))
        mf1_cal = float(f1_score(y_true, pred_cal, average="macro", zero_division=0))
        acc_050 = float(accuracy_score(y_true, pred_050))
        mf1_050 = float(f1_score(y_true, pred_050, average="macro", zero_division=0))

        tn, fp, fn, tp = confusion_matrix(y_true, pred_np95, labels=[0, 1]).ravel()
        realized_tpr_at_val95 = float(tp / max(1, tp + fn))
        realized_fpr_at_val95 = float(fp / max(1, fp + tn))

        auc_ci_lo, auc_ci_hi = np.nan, np.nan
        fpr95_ci_lo, fpr95_ci_hi = np.nan, np.nan
        mf1_ci_lo, mf1_ci_hi = np.nan, np.nan
        if n_boot > 0:
            rng = np.random.default_rng(SEED)
            idx0 = np.where(y_true == 0)[0]
            idx1 = np.where(y_true == 1)[0]
            b_aucs = np.empty(n_boot, dtype=float)
            b_fprs = np.empty(n_boot, dtype=float)
            b_mf1s = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                s0 = rng.choice(idx0, size=len(idx0), replace=True)
                s1 = rng.choice(idx1, size=len(idx1), replace=True)
                sb = np.concatenate([s0, s1])
                yb, pb = y_true[sb], y_score[sb]
                b_aucs[b] = roc_auc_score(yb, pb)
                b_fprs[b], _ = compute_fpr_at_target_tpr(yb, pb, target_tpr=target_tpr)
                b_mf1s[b] = f1_score(yb, (pb >= tau_val_f1).astype(int), average="macro", zero_division=0)
            auc_ci_lo, auc_ci_hi = np.percentile(b_aucs, [2.5, 97.5])
            fpr95_ci_lo, fpr95_ci_hi = np.percentile(b_fprs, [2.5, 97.5])
            mf1_ci_lo, mf1_ci_hi = np.percentile(b_mf1s, [2.5, 97.5])

        return {
            "n_total": int(len(y_true)),
            "n_human": int((y_true == 0).sum()),
            "n_ai": int((y_true == 1).sum()),
            "roc_auc": roc_auc,
            "roc_auc_ci95_lo": float(auc_ci_lo),
            "roc_auc_ci95_hi": float(auc_ci_hi),
            "pr_auc": pr_auc,
            "fpr_at_95tpr": fpr95,
            "fpr95_ci95_lo": float(fpr95_ci_lo),
            "fpr95_ci95_hi": float(fpr95_ci_hi),
            "macro_f1_val_thr": mf1_cal,
            "macro_f1_ci95_lo": float(mf1_ci_lo),
            "macro_f1_ci95_hi": float(mf1_ci_hi),
            "accuracy_val_thr": acc_cal,
            "macro_f1_thr050": mf1_050,
            "accuracy_thr050": acc_050,
            "realized_tpr_at_val_tau95": realized_tpr_at_val95,
            "realized_fpr_at_val_tau95": realized_fpr_at_val95,
            "oracle_thr_at_95tpr": oracle_thr95,
        }

    # --------------------------------------------------------------------------
    # 3.7 Model 1: Upgraded Lexical Baseline (Char 2-5 n-gram TF-IDF + LogReg)
    # --------------------------------------------------------------------------
    logger.info("Training Surface Stylometric Baseline (Char 2-5 n-gram TF-IDF + Balanced Logistic Regression)...")
    tfidf_baseline = SklearnPipeline([
        (
            "tfidf",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5),
                max_features=50000,
                sublinear_tf=True,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                C=1.0,
                max_iter=3000,
                class_weight="balanced",
                random_state=SEED,
            ),
        ),
    ])
    tfidf_baseline.fit(train_df["text_clean"].tolist(), train_df["label_id"].values)
    joblib.dump(tfidf_baseline, DIRS["checkpoints"] / "baseline_char_tfidf_logreg.joblib")

    val_probs_tfidf = tfidf_baseline.predict_proba(val_df["text_clean"].tolist())[:, 1]
    tfidf_val_cal = select_validation_thresholds(
        val_df["label_id"].values, val_probs_tfidf, target_tpr=EXP_CONFIG["target_tpr"]
    )
    test_probs_tfidf = tfidf_baseline.predict_proba(test_df["text_clean"].tolist())[:, 1]
    test_probs_tfidf_noparens = tfidf_baseline.predict_proba(test_df["text_no_parens"].tolist())[:, 1]

    logger.info(
        f"Baseline Ready | Val ROC-AUC: {roc_auc_score(val_df['label_id'].values, val_probs_tfidf):.4f} | "
        f"Val FPR@95%TPR: {tfidf_val_cal['val_fpr_at_tpr95']:.4f} | "
        f"Val Optimal Thr: {tfidf_val_cal['tau_macro_f1']:.3f}"
    )

    # --------------------------------------------------------------------------
    # 3.8 Model 2: Primary Neural Detector (microsoft/mdeberta-v3-base)
    #     L4 Hardware Optimization & Exact Fix for FP16/BF16 GradScaler Error:
    #       - Explicit FP32 master parameters & buffers (no inherited FP16 weights)
    #       - Native BF16 forward/loss autocast (8-bit exponent == FP32 range)
    #       - ZERO GradScaler (eliminates scaler.unscale_ FP16 crash completely)
    #       - Remainder-exact Gradient Accumulation + direct FP32 grad clipping
    # --------------------------------------------------------------------------
    MODEL_NAME = EXP_CONFIG["model_name"]
    logger.info(f"Loading Multilingual Tokenizer & Backbone: {MODEL_NAME}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    def pretokenize_texts(texts: list[str], labels: np.ndarray) -> list[dict]:
        enc = tokenizer(
            texts,
            truncation=True,
            max_length=EXP_CONFIG["max_length"],
            padding=False,
            return_token_type_ids=False,
        )
        items = []
        for idx, (ids, lbl) in enumerate(zip(enc["input_ids"], labels)):
            items.append({"input_ids": ids, "label": int(lbl), "row_idx": idx, "length": len(ids)})
        return items

    train_items = pretokenize_texts(train_df["text_clean"].tolist(), train_df["label_id"].values)
    val_items = pretokenize_texts(val_df["text_clean"].tolist(), val_df["label_id"].values)
    test_items = pretokenize_texts(test_df["text_clean"].tolist(), test_df["label_id"].values)
    test_noparens_items = pretokenize_texts(test_df["text_no_parens"].tolist(), test_df["label_id"].values)

    max_obs_tokens = max(
        max(x["length"] for x in train_items),
        max(x["length"] for x in val_items),
        max(x["length"] for x in test_items),
    )
    trunc_count = sum(
        x["length"] >= EXP_CONFIG["max_length"]
        for pool in (train_items, val_items, test_items)
        for x in pool
    )
    logger.info(
        f"Pre-Tokenization Complete | Max observed sequence length: {max_obs_tokens} subwords "
        f"(limit={EXP_CONFIG['max_length']}, truncated_samples={trunc_count})"
    )

    class PreTokenizedDataset(Dataset):
        def __init__(self, items: list[dict], sort_by_length: bool = False):
            self.items = sorted(items, key=lambda d: d["length"], reverse=True) if sort_by_length else list(items)

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict:
            return self.items[idx]

    class TensorCorePadCollator:
        """Pads each batch dynamically to a multiple of 8 for Ada Lovelace Tensor Core alignment."""
        def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
            self.pad_token_id = int(pad_token_id)
            self.multiple = int(pad_to_multiple_of)

        def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
            max_len = max(len(x["input_ids"]) for x in batch)
            if self.multiple > 1 and (max_len % self.multiple != 0):
                max_len = ((max_len + self.multiple - 1) // self.multiple) * self.multiple
            bsz = len(batch)
            input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
            labels = torch.empty(bsz, dtype=torch.long)
            row_idx = torch.empty(bsz, dtype=torch.long)
            for i, x in enumerate(batch):
                seq = x["input_ids"]
                L = len(seq)
                input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
                attention_mask[i, :L] = 1
                labels[i] = x["label"]
                row_idx[i] = x["row_idx"]
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "row_idx": row_idx,
            }

    collator = TensorCorePadCollator(
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
        pad_to_multiple_of=EXP_CONFIG["pad_to_multiple_of"],
    )

    train_gen = torch.Generator()
    train_gen.manual_seed(SEED)
    train_loader = DataLoader(
        PreTokenizedDataset(train_items, sort_by_length=False),
        batch_size=EXP_CONFIG["micro_batch_size"],
        shuffle=True,
        collate_fn=collator,
        pin_memory=True,
        num_workers=0,
        generator=train_gen,
    )
    val_loader = DataLoader(
        PreTokenizedDataset(val_items, sort_by_length=True),
        batch_size=EXP_CONFIG["eval_batch_size"],
        shuffle=False,
        collate_fn=collator,
        pin_memory=True,
        num_workers=0,
    )
    test_loader = DataLoader(
        PreTokenizedDataset(test_items, sort_by_length=True),
        batch_size=EXP_CONFIG["eval_batch_size"],
        shuffle=False,
        collate_fn=collator,
        pin_memory=True,
        num_workers=0,
    )
    test_noparens_loader = DataLoader(
        PreTokenizedDataset(test_noparens_items, sort_by_length=True),
        batch_size=EXP_CONFIG["eval_batch_size"],
        shuffle=False,
        collate_fn=collator,
        pin_memory=True,
        num_workers=0,
    )

    class MultilingualAIDetector(nn.Module):
        """
        RTD-pretrained multilingual backbone + Masked Mean Pooling + LayerNorm + Linear Head.
        Enforces strict FP32 master weights & buffers so BF16 autocast never produces FP16 leaf grads.
        """
        def __init__(self, model_name: str, dropout: float = 0.20):
            super().__init__()
            self.hf_config = AutoConfig.from_pretrained(model_name)
            try:
                self.encoder = AutoModel.from_pretrained(model_name, config=self.hf_config, dtype=torch.float32)
            except TypeError:
                self.encoder = AutoModel.from_pretrained(model_name, config=self.hf_config, torch_dtype=torch.float32)
            self.encoder.float()
            hidden_size = self.hf_config.hidden_size
            self.layer_norm = nn.LayerNorm(hidden_size, dtype=torch.float32)
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(hidden_size, 2, dtype=torch.float32)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state.float()
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            logits = self.classifier(self.dropout(self.layer_norm(pooled)))
            return logits

    model = MultilingualAIDetector(MODEL_NAME, dropout=EXP_CONFIG["dropout"]).to(device=DEVICE, dtype=torch.float32)

    # Hard Pre-Flight Precision Assertion (Guarantees Zero FP16 Master Weights or Buffers)
    non_fp32_params = [n for n, p in model.named_parameters() if p.is_floating_point() and p.dtype != torch.float32]
    non_fp32_bufs = [n for n, b in model.named_buffers() if b.is_floating_point() and b.dtype != torch.float32]
    assert not non_fp32_params and not non_fp32_bufs, (
        f"Non-FP32 tensors remain in model: params={non_fp32_params}, buffers={non_fp32_bufs}"
    )
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Model Initialized ({total_params / 1e6:.1f}M params) | "
        "Master Weights Verified 100% FP32 | GradScaler=DISABLED (Native BF16 Autocast)"
    )

    # Inverse-Frequency Class-Weighted Cross-Entropy (corrects 1:2 Human:AI training imbalance)
    y_train_arr = train_df["label_id"].values
    n_train_human = int((y_train_arr == 0).sum())
    n_train_ai = int((y_train_arr == 1).sum())
    w_human = len(y_train_arr) / (2.0 * n_train_human)
    w_ai = len(y_train_arr) / (2.0 * n_train_ai)
    class_weights_tensor = torch.tensor([w_human, w_ai], dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights_tensor,
        label_smoothing=EXP_CONFIG["label_smoothing"],
    )
    logger.info(f"Class-Weighted CE Configured | w_human={w_human:.4f}, w_ai={w_ai:.4f}, label_smoothing={EXP_CONFIG['label_smoothing']}")

    # Differential LR + Weight Decay Parameter Groups + Fused CUDA AdamW
    no_decay_tokens = ("bias", "LayerNorm.weight", "layer_norm.weight")
    optimizer_groups = [
        {
            "params": [p for n, p in model.encoder.named_parameters() if not any(nd in n for nd in no_decay_tokens)],
            "lr": EXP_CONFIG["encoder_lr"],
            "weight_decay": EXP_CONFIG["weight_decay"],
        },
        {
            "params": [p for n, p in model.encoder.named_parameters() if any(nd in n for nd in no_decay_tokens)],
            "lr": EXP_CONFIG["encoder_lr"],
            "weight_decay": 0.0,
        },
        {
            "params": [
                p for n, p in list(model.layer_norm.named_parameters()) + list(model.classifier.named_parameters())
                if not any(nd in n for nd in no_decay_tokens)
            ],
            "lr": EXP_CONFIG["head_lr"],
            "weight_decay": EXP_CONFIG["weight_decay"],
        },
        {
            "params": [
                p for n, p in list(model.layer_norm.named_parameters()) + list(model.classifier.named_parameters())
                if any(nd in n for nd in no_decay_tokens)
            ],
            "lr": EXP_CONFIG["head_lr"],
            "weight_decay": 0.0,
        },
    ]

    try:
        optimizer = torch.optim.AdamW(optimizer_groups, betas=(0.9, 0.999), eps=1e-8, fused=True)
        used_fused_adamw = True
    except Exception:
        optimizer = torch.optim.AdamW(optimizer_groups, betas=(0.9, 0.999), eps=1e-8)
        used_fused_adamw = False

    def build_cosine_warmup_scheduler(opt: torch.optim.Optimizer, n_warmup: int, n_total: int):
        def _lr_lambda(step: int) -> float:
            if step < n_warmup:
                return float(step + 1) / float(max(1, n_warmup))
            progress = float(step - n_warmup) / float(max(1, n_total - n_warmup))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))
        return torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    GRAD_ACCUM = EXP_CONFIG["grad_accum_steps"]
    steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM)
    total_opt_steps = steps_per_epoch * EXP_CONFIG["epochs"]
    warmup_steps = max(1, int(round(total_opt_steps * EXP_CONFIG["warmup_ratio"])))
    scheduler = build_cosine_warmup_scheduler(optimizer, warmup_steps, total_opt_steps)
    logger.info(
        f"Optimizer Ready (fused_adamw={used_fused_adamw}) | "
        f"Micro-Batch={EXP_CONFIG['micro_batch_size']} x Accum={GRAD_ACCUM} -> Effective Batch={EXP_CONFIG['micro_batch_size'] * GRAD_ACCUM} | "
        f"Total Steps={total_opt_steps} (Warmup={warmup_steps})"
    )

    @torch.inference_mode()
    def predict_logits(loader: DataLoader, n_samples: int) -> tuple[np.ndarray, float]:
        model.eval()
        ordered_logits = np.zeros((n_samples, 2), dtype=np.float32)
        total_loss, total_count = 0.0, 0
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
            attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
            labels = batch["labels"].to(DEVICE, non_blocking=True)
            r_idx = batch["row_idx"].numpy()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(logits.float(), labels)
            bs = labels.size(0)
            total_loss += float(loss.item()) * bs
            total_count += bs
            ordered_logits[r_idx] = logits.float().cpu().numpy()
        return ordered_logits, total_loss / max(1, total_count)

    # --------------------------------------------------------------------------
    # 3.9 Remainder-Exact BF16 Training Loop (Zero GradScaler Crash)
    # --------------------------------------------------------------------------
    torch.cuda.reset_peak_memory_stats(DEVICE)
    best_state_cpu = None
    best_epoch = -1
    best_selection_tuple = (-1.0, -1.0, -1e9)
    history_rows = []
    num_train_batches = len(train_loader)

    for epoch in range(1, EXP_CONFIG["epochs"] + 1):
        ep_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_examples = 0
        grad_norms = []

        for step_idx, batch in enumerate(train_loader):
            window_start = (step_idx // GRAD_ACCUM) * GRAD_ACCUM
            actual_accum_divisor = min(GRAD_ACCUM, num_train_batches - window_start)

            input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
            attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
            labels = batch["labels"].to(DEVICE, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                raw_loss = criterion(logits.float(), labels)
                scaled_loss = raw_loss / float(actual_accum_divisor)

            # Direct backward into FP32 master .grad tensors (NO GradScaler needed for BF16!)
            scaled_loss.backward()

            bs = labels.size(0)
            running_loss += float(raw_loss.item()) * bs
            running_examples += bs

            is_sync_step = ((step_idx + 1) % GRAD_ACCUM == 0) or ((step_idx + 1) == num_train_batches)
            if is_sync_step:
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=EXP_CONFIG["max_grad_norm"])
                grad_norms.append(float(gnorm.item()))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        train_loss_ep = running_loss / max(1, running_examples)
        val_logits_ep, val_loss_ep = predict_logits(val_loader, len(val_df))
        val_probs_raw = scipy_softmax(val_logits_ep, axis=-1)[:, 1]
        y_val_true = val_df["label_id"].values

        val_auc_ep = float(roc_auc_score(y_val_true, val_probs_raw))
        val_fpr95_ep, _ = compute_fpr_at_target_tpr(y_val_true, val_probs_raw, target_tpr=EXP_CONFIG["target_tpr"])
        val_mf1_ep = float(f1_score(y_val_true, (val_probs_raw >= 0.50).astype(int), average="macro", zero_division=0))
        peak_vram_gb = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 3)
        ep_sec = time.time() - ep_t0

        history_rows.append({
            "epoch": epoch,
            "train_loss": train_loss_ep,
            "val_loss": val_loss_ep,
            "val_roc_auc": val_auc_ep,
            "val_fpr_at_95tpr": val_fpr95_ep,
            "val_macro_f1_050": val_mf1_ep,
            "mean_grad_norm": float(np.mean(grad_norms)),
            "lr_end": float(scheduler.get_last_lr()[0]),
            "peak_vram_gb": peak_vram_gb,
            "epoch_seconds": ep_sec,
        })

        cand_tuple = (round(val_auc_ep, 6), -round(val_fpr95_ep, 6), -round(val_loss_ep, 6))
        is_best = cand_tuple > best_selection_tuple
        if is_best:
            best_selection_tuple = cand_tuple
            best_epoch = epoch
            best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        logger.info(
            f"Epoch {epoch}/{EXP_CONFIG['epochs']} ({ep_sec:.1f}s) | "
            f"Train Loss: {train_loss_ep:.4f} | Val Loss: {val_loss_ep:.4f} | "
            f"Val AUC: {val_auc_ep:.4f} | Val FPR@95%TPR: {val_fpr95_ep:.4f} | "
            f"Val Macro-F1: {val_mf1_ep:.4f} | Peak VRAM: {peak_vram_gb:.2f} GB"
            + ("  <-- BEST" if is_best else "")
        )

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(DIRS["tables"] / "training_history.csv", index=False)

    # Restore best validation checkpoint & run post-hoc Validation Temperature Calibration
    assert best_state_cpu is not None, "Training failed to record a valid checkpoint!"
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state_cpu.items()})
    logger.info(f"Restored Best Validation Checkpoint from Epoch {best_epoch}.")

    val_logits_best, _ = predict_logits(val_loader, len(val_df))
    y_val_true = val_df["label_id"].values
    optimal_temp = fit_temperature_scaling(val_logits_best, y_val_true)
    val_probs_cal = scipy_softmax(val_logits_best / optimal_temp, axis=-1)[:, 1]
    neural_val_cal = select_validation_thresholds(
        y_val_true, val_probs_cal, target_tpr=EXP_CONFIG["target_tpr"]
    )
    logger.info(
        f"Validation Calibration Complete (Zero Test Peek) | "
        f"Optimal Temp T*={optimal_temp:.4f} | "
        f"Val Optimal Macro-F1 Thr tau*={neural_val_cal['tau_macro_f1']:.4f} | "
        f"Val 95%-TPR Thr tau_95={neural_val_cal['tau_tpr95']:.4f}"
    )

    # Save complete Neural Checkpoint + Tokenizer + Config directly to Google Drive
    hf_tokenizer_dir = DIRS["checkpoints"] / "tokenizer_and_config"
    hf_tokenizer_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(hf_tokenizer_dir))
    model.hf_config.save_pretrained(str(hf_tokenizer_dir))

    checkpoint_payload = {
        "model_name": MODEL_NAME,
        "best_epoch": best_epoch,
        "optimal_temperature": optimal_temp,
        "validation_thresholds": neural_val_cal,
        "exp_config": EXP_CONFIG,
        "model_state_dict": best_state_cpu,
    }
    torch.save(checkpoint_payload, DIRS["checkpoints"] / "best_mdeberta_v3_detector.pt")
    logger.info("Saved best neural model weights and tokenizer to Google Drive checkpoints/.")

    # --------------------------------------------------------------------------
    # 3.10 Full Inference on Seen & Unseen OOD Test Splits (+ Counterfactual Audit)
    # --------------------------------------------------------------------------
    test_logits_nat, _ = predict_logits(test_loader, len(test_df))
    test_probs_neural = scipy_softmax(test_logits_nat / optimal_temp, axis=-1)[:, 1]
    test_probs_neural_raw = scipy_softmax(test_logits_nat, axis=-1)[:, 1]

    test_logits_noparens, _ = predict_logits(test_noparens_loader, len(test_df))
    test_probs_neural_noparens = scipy_softmax(test_logits_noparens / optimal_temp, axis=-1)[:, 1]

    # Save row-level validation & test predictions to Google Drive
    val_out_df = val_df[["id", "topic_idx", "section", "language", "gen_family", "generator", "label", "label_id", "topic"]].copy()
    val_out_df["logit_human"] = val_logits_best[:, 0]
    val_out_df["logit_ai"] = val_logits_best[:, 1]
    val_out_df["prob_ai_calibrated"] = val_probs_cal
    val_out_df["pred_ai_val_thr"] = (val_probs_cal >= neural_val_cal["tau_macro_f1"]).astype(int)
    val_out_df["prob_ai_tfidf_baseline"] = val_probs_tfidf
    val_out_df.to_csv(DIRS["predictions"] / "validation_predictions.csv", index=False, encoding="utf-8-sig")

    test_out_df = test_df[["id", "topic_idx", "section", "language", "role", "gen_family", "generator", "label", "label_id", "topic"]].copy()
    test_out_df["logit_human"] = test_logits_nat[:, 0]
    test_out_df["logit_ai"] = test_logits_nat[:, 1]
    test_out_df["prob_ai_raw"] = test_probs_neural_raw
    test_out_df["prob_ai_calibrated"] = test_probs_neural
    test_out_df["pred_label_val_thr"] = np.where(test_probs_neural >= neural_val_cal["tau_macro_f1"], "ai", "human")
    test_out_df["pred_label_np95_thr"] = np.where(test_probs_neural >= neural_val_cal["tau_tpr95"], "ai", "human")
    test_out_df["prob_ai_noparens_counterfactual"] = test_probs_neural_noparens
    test_out_df["prob_ai_tfidf_baseline"] = test_probs_tfidf
    test_out_df["prob_ai_tfidf_noparens"] = test_probs_tfidf_noparens
    test_out_df.to_csv(DIRS["predictions"] / "test_predictions_all_regimes.csv", index=False, encoding="utf-8-sig")

    # --------------------------------------------------------------------------
    # 3.11 Build All Conference Evaluation Tables (Bootstrap 95% CIs)
    # --------------------------------------------------------------------------
    logger.info(f"Computing Conference Metrics & {EXP_CONFIG['bootstrap_iters']}-Resample Stratified Bootstrap 95% CIs...")

    y_test_all = test_df["label_id"].values
    mask_human = (test_df["gen_family"] == "human").values
    mask_seen_ai = test_df["gen_family"].isin(["gemini", "qwen"]).values
    mask_ood_ai = test_df["gen_family"].isin(["gpt", "claude"]).values

    # Table 1: Overall Regime Comparison (Baseline vs mDeBERTa-v3-base on Seen vs Unseen OOD)
    regime_defs = [
        ("Seen In-Domain (Gemini + Qwen)", mask_human | mask_seen_ai),
        ("Unseen OOD (ChatGPT + Claude)", mask_human | mask_ood_ai),
    ]
    for lang in LANGS:
        m_lang = (test_df["language"] == lang).values
        regime_defs.append((f"Seen In-Domain [{lang.upper()}]", m_lang & (mask_human | mask_seen_ai)))
        regime_defs.append((f"Unseen OOD [{lang.upper()}]", m_lang & (mask_human | mask_ood_ai)))

    overall_rows = []
    for model_tag, probs_vec, cal_dict in [
        ("Char-TFIDF + LogReg (Baseline)", test_probs_tfidf, tfidf_val_cal),
        ("mDeBERTa-v3-base (Ours)", test_probs_neural, neural_val_cal),
    ]:
        for reg_name, m_sel in regime_defs:
            res = evaluate_slice(
                y_test_all[m_sel],
                probs_vec[m_sel],
                tau_val_f1=cal_dict["tau_macro_f1"],
                tau_val_tpr95=cal_dict["tau_tpr95"],
                n_boot=EXP_CONFIG["bootstrap_iters"],
                target_tpr=EXP_CONFIG["target_tpr"],
            )
            overall_rows.append({"model": model_tag, "regime": reg_name, **res})

    overall_metrics_df = pd.DataFrame(overall_rows)
    overall_metrics_df.to_csv(DIRS["tables"] / "table1_overall_seen_vs_ood_metrics.csv", index=False)

    # Table 2: Balanced 1:1 Per-Generator Benchmark (300 Human vs Each Individual Generator)
    GEN_SPECS = [
        ("gemini", "Gemini 3.5 Flash-Lite", "Seen"),
        ("qwen", "Qwen 3.8-27B", "Seen"),
        ("gpt", "GPT-6.2 (ChatGPT)", "Unseen OOD"),
        ("claude", "Claude Haiku 5.5", "Unseen OOD"),
    ]
    per_gen_rows = []
    for model_tag, probs_vec, cal_dict in [
        ("Char-TFIDF + LogReg (Baseline)", test_probs_tfidf, tfidf_val_cal),
        ("mDeBERTa-v3-base (Ours)", test_probs_neural, neural_val_cal),
    ]:
        for g_key, g_label, g_dist in GEN_SPECS:
            ai_sub = test_df[test_df["gen_family"] == g_key]
            valid_pairs = set(zip(ai_sub["language"], ai_sub["topic_idx"]))
            m_matched_human = np.array([
                (fam == "human") and ((lg, tidx) in valid_pairs)
                for fam, lg, tidx in zip(test_df["gen_family"], test_df["language"], test_df["topic_idx"])
            ])
            m_slice = m_matched_human | (test_df["gen_family"] == g_key).values
            res = evaluate_slice(
                y_test_all[m_slice],
                probs_vec[m_slice],
                tau_val_f1=cal_dict["tau_macro_f1"],
                tau_val_tpr95=cal_dict["tau_tpr95"],
                n_boot=EXP_CONFIG["bootstrap_iters"],
                target_tpr=EXP_CONFIG["target_tpr"],
            )
            per_gen_rows.append({
                "model": model_tag,
                "generator_key": g_key,
                "generator_name": g_label,
                "distribution": g_dist,
                **res,
            })

    per_gen_df = pd.DataFrame(per_gen_rows)
    per_gen_df.to_csv(DIRS["tables"] / "table2_per_generator_1to1_matched_metrics.csv", index=False)

    # Table 3: Granular 3 Languages x 4 Generators Matrix (12 Cells, 1:1 Topic-Matched)
    matrix_rows = []
    for lang in LANGS:
        for g_key, g_label, g_dist in GEN_SPECS:
            ai_cell = test_df[(test_df["language"] == lang) & (test_df["gen_family"] == g_key)]
            cell_tidxs = set(ai_cell["topic_idx"])
            m_cell = (
                (test_df["language"] == lang).values
                & (
                    ((test_df["gen_family"] == "human").values & test_df["topic_idx"].isin(cell_tidxs).values)
                    | (test_df["gen_family"] == g_key).values
                )
            )
            res_neural = evaluate_slice(
                y_test_all[m_cell],
                test_probs_neural[m_cell],
                tau_val_f1=neural_val_cal["tau_macro_f1"],
                tau_val_tpr95=neural_val_cal["tau_tpr95"],
                n_boot=EXP_CONFIG["bootstrap_iters"],
                target_tpr=EXP_CONFIG["target_tpr"],
            )
            res_base = evaluate_slice(
                y_test_all[m_cell],
                test_probs_tfidf[m_cell],
                tau_val_f1=tfidf_val_cal["tau_macro_f1"],
                tau_val_tpr95=tfidf_val_cal["tau_tpr95"],
                n_boot=0,
                target_tpr=EXP_CONFIG["target_tpr"],
            )
            matrix_rows.append({
                "language": lang,
                "generator_key": g_key,
                "generator_name": g_label,
                "distribution": g_dist,
                **res_neural,
                "baseline_roc_auc": res_base["roc_auc"],
                "baseline_fpr_at_95tpr": res_base["fpr_at_95tpr"],
                "baseline_macro_f1": res_base["macro_f1_val_thr"],
            })

    lang_gen_matrix_df = pd.DataFrame(matrix_rows)
    lang_gen_matrix_df.to_csv(DIRS["tables"] / "table3_language_x_generator_matrix.csv", index=False)

    # Table 4: Counterfactual Parenthetical-Stripped Shortcut Sensitivity Audit
    shortcut_rows = []
    for model_tag, p_nat, p_strip, cal_dict in [
        ("Char-TFIDF + LogReg (Baseline)", test_probs_tfidf, test_probs_tfidf_noparens, tfidf_val_cal),
        ("mDeBERTa-v3-base (Ours)", test_probs_neural, test_probs_neural_noparens, neural_val_cal),
    ]:
        for reg_name, m_sel in [
            ("Seen In-Domain (Pooled)", mask_human | mask_seen_ai),
            ("Unseen OOD (Pooled)", mask_human | mask_ood_ai),
        ]:
            r_nat = evaluate_slice(
                y_test_all[m_sel], p_nat[m_sel],
                cal_dict["tau_macro_f1"], cal_dict["tau_tpr95"], n_boot=500, target_tpr=EXP_CONFIG["target_tpr"]
            )
            r_str = evaluate_slice(
                y_test_all[m_sel], p_strip[m_sel],
                cal_dict["tau_macro_f1"], cal_dict["tau_tpr95"], n_boot=500, target_tpr=EXP_CONFIG["target_tpr"]
            )
            shortcut_rows.append({
                "model": model_tag,
                "regime": reg_name,
                "natural_roc_auc": r_nat["roc_auc"],
                "stripped_roc_auc": r_str["roc_auc"],
                "delta_roc_auc": r_str["roc_auc"] - r_nat["roc_auc"],
                "natural_fpr95": r_nat["fpr_at_95tpr"],
                "stripped_fpr95": r_str["fpr_at_95tpr"],
                "delta_fpr95": r_str["fpr_at_95tpr"] - r_nat["fpr_at_95tpr"],
                "natural_macro_f1": r_nat["macro_f1_val_thr"],
                "stripped_macro_f1": r_str["macro_f1_val_thr"],
            })

    shortcut_audit_df = pd.DataFrame(shortcut_rows)
    shortcut_audit_df.to_csv(DIRS["tables"] / "table4_shortcut_counterfactual_audit.csv", index=False)

    # --------------------------------------------------------------------------
    # 3.12 Generate Publication-Ready 300-DPI Figures Directly to Google Drive
    # --------------------------------------------------------------------------
    logger.info("Rendering 300-DPI Publication Figures (PNG + PDF) to Google Drive figures/...")
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]

    # FIGURE 1: ROC Curves Across Pooled & Individual Languages
    fig1, axes1 = plt.subplots(1, 4, figsize=(21, 5.0), sharey=True)
    panel_specs = [
        ("All Languages (Pooled)", np.ones(len(test_df), dtype=bool)),
        ("English (en)", (test_df["language"] == "en").values),
        ("Indonesian (id)", (test_df["language"] == "id").values),
        ("Trad. Chinese (zh)", (test_df["language"] == "zh").values),
    ]
    for ax, (p_title, m_panel) in zip(axes1, panel_specs):
        m_s = m_panel & (mask_human | mask_seen_ai)
        fpr_s, tpr_s, _ = roc_curve(y_test_all[m_s], test_probs_neural[m_s], drop_intermediate=False)
        auc_s = roc_auc_score(y_test_all[m_s], test_probs_neural[m_s])
        f95_s, _ = compute_fpr_at_target_tpr(y_test_all[m_s], test_probs_neural[m_s])
        ax.plot(fpr_s, tpr_s, lw=2.3, color="#1f77b4", label=f"Seen (AUC={auc_s:.3f}, FPR95={f95_s:.2%})")

        m_g = m_panel & (mask_human | (test_df["gen_family"] == "gpt").values)
        fpr_g, tpr_g, _ = roc_curve(y_test_all[m_g], test_probs_neural[m_g], drop_intermediate=False)
        auc_g = roc_auc_score(y_test_all[m_g], test_probs_neural[m_g])
        f95_g, _ = compute_fpr_at_target_tpr(y_test_all[m_g], test_probs_neural[m_g])
        ax.plot(fpr_g, tpr_g, lw=2.3, color="#d62728", label=f"OOD GPT-6.2 (AUC={auc_g:.3f}, FPR95={f95_g:.2%})")

        m_c = m_panel & (mask_human | (test_df["gen_family"] == "claude").values)
        fpr_c, tpr_c, _ = roc_curve(y_test_all[m_c], test_probs_neural[m_c], drop_intermediate=False)
        auc_c = roc_auc_score(y_test_all[m_c], test_probs_neural[m_c], drop_intermediate=False if False else None) if False else roc_auc_score(y_test_all[m_c], test_probs_neural[m_c])
        f95_c, _ = compute_fpr_at_target_tpr(y_test_all[m_c], test_probs_neural[m_c])
        ax.plot(fpr_c, tpr_c, lw=2.3, color="#2ca02c", label=f"OOD Claude (AUC={auc_c:.3f}, FPR95={f95_c:.2%})")

        m_o = m_panel & (mask_human | mask_ood_ai)
        fpr_b, tpr_b, _ = roc_curve(y_test_all[m_o], test_probs_tfidf[m_o], drop_intermediate=False)
        auc_b = roc_auc_score(y_test_all[m_o], test_probs_tfidf[m_o])
        ax.plot(fpr_b, tpr_b, lw=1.6, ls="--", color="#7f7f7f", label=f"TF-IDF OOD (AUC={auc_b:.3f})")

        ax.axhline(0.95, color="#333333", ls=":", lw=1.2, alpha=0.85, label="95% Target TPR")
        ax.plot([0, 1], [0, 1], color="#cccccc", ls="-.", lw=1.0)
        ax.set_title(p_title, fontweight="bold")
        ax.set_xlabel("False Positive Rate (Human Flagged as AI)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.03)
        ax.legend(loc="lower right", fontsize=8.3, frameon=True)
    axes1[0].set_ylabel("True Positive Rate (AI Caught)")
    fig1.suptitle("Cross-Generator Multilingual ROC Curves: mDeBERTa-v3-base vs. Char-TFIDF Baseline", fontweight="bold", y=1.03)
    fig1.tight_layout()
    fig1.savefig(DIRS["figures"] / "fig1_roc_curves_seen_vs_ood.png", bbox_inches="tight")
    fig1.savefig(DIRS["figures"] / "fig1_roc_curves_seen_vs_ood.pdf", bbox_inches="tight")
    plt.close(fig1)

    # FIGURE 2: Language x Generator Heatmaps (ROC-AUC and FPR @ 95% TPR)
    col_order = ["Gemini 3.5 Flash-Lite", "Qwen 3.8-27B", "GPT-6.2 (ChatGPT)", "Claude Haiku 5.5"]
    short_cols = ["Gemini 3.5\n(Seen)", "Qwen 3.8-27B\n(Seen)", "GPT-6.2\n(Unseen OOD)", "Claude Haiku 5.5\n(Unseen OOD)"]
    lang_labels_map = {"en": "English (en)", "id": "Indonesian (id)", "zh": "Trad. Chinese (zh)"}

    piv_auc = lang_gen_matrix_df.pivot(index="language", columns="generator_name", values="roc_auc").loc[LANGS, col_order]
    piv_auc.index = [lang_labels_map[l] for l in piv_auc.index]
    piv_auc.columns = short_cols

    piv_fpr = lang_gen_matrix_df.pivot(index="language", columns="generator_name", values="fpr_at_95tpr").loc[LANGS, col_order] * 100.0
    piv_fpr.index = [lang_labels_map[l] for l in piv_fpr.index]
    piv_fpr.columns = short_cols

    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(15.5, 4.8))
    sns.heatmap(
        piv_auc, annot=True, fmt=".4f", cmap="YlGnBu", vmin=max(0.5, float(piv_auc.values.min()) - 0.03), vmax=1.0,
        cbar_kws={"label": "ROC-AUC (Higher = Better)"}, ax=ax2a, linewidths=1.2, linecolor="white"
    )
    ax2a.axvline(2.0, color="#d62728", lw=3.0, ls="--")
    ax2a.set_title("A. Cross-Generator ROC-AUC by Language", fontweight="bold")
    ax2a.set_xlabel("")
    ax2a.set_ylabel("")

    sns.heatmap(
        piv_fpr, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0.0, vmax=max(15.0, float(piv_fpr.values.max()) + 3.0),
        cbar_kws={"label": "FPR @ 95% TPR (%) (Lower = Safer)"}, ax=ax2b, linewidths=1.2, linecolor="white"
    )
    ax2b.axvline(2.0, color="#1f77b4", lw=3.0, ls="--")
    ax2b.set_title("B. False Positive Rate (%) @ 95% AI Catch Rate", fontweight="bold")
    ax2b.set_xlabel("")
    ax2b.set_ylabel("")

    fig2.suptitle("mDeBERTa-v3-base Generalization Matrix: Seen LLMs (Left of Dashed Line) -> Unseen OOD LLMs (Right)", fontweight="bold", y=1.04)
    fig2.tight_layout()
    fig2.savefig(DIRS["figures"] / "fig2_language_x_generator_heatmaps.png", bbox_inches="tight")
    fig2.savefig(DIRS["figures"] / "fig2_language_x_generator_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig2)

    # FIGURE 3: Calibrated Score Distributions Across Sources & Languages
    plot_df = test_out_df.copy()
    fam_display = {
        "human": "Human\n(Wikipedia)",
        "gemini": "Gemini 3.5\n(Seen)",
        "qwen": "Qwen 3.8\n(Seen)",
        "gpt": "GPT-6.2\n(OOD)",
        "claude": "Claude 5.5\n(OOD)",
    }
    plot_df["Source"] = plot_df["gen_family"].map(fam_display)
    plot_df["Language"] = plot_df["language"].map(lang_labels_map)
    src_order = ["Human\n(Wikipedia)", "Gemini 3.5\n(Seen)", "Qwen 3.8\n(Seen)", "GPT-6.2\n(OOD)", "Claude 5.5\n(OOD)"]
    palette_map = {
        "Human\n(Wikipedia)": "#4c72b0",
        "Gemini 3.5\n(Seen)": "#dd8452",
        "Qwen 3.8\n(Seen)": "#f2b701",
        "GPT-6.2\n(OOD)": "#c44e52",
        "Claude 5.5\n(OOD)": "#55a868",
    }

    fig3, axes3 = plt.subplots(1, 3, figsize=(18, 5.2), sharey=True)
    for ax, lg_code in zip(axes3, LANGS):
        lg_name = lang_labels_map[lg_code]
        sub_p = plot_df[plot_df["language"] == lg_code]
        sns.violinplot(
            data=sub_p, x="Source", y="prob_ai_calibrated", order=src_order,
            palette=palette_map, cut=0, inner="quartile", ax=ax
        )
        ax.axhline(neural_val_cal["tau_macro_f1"], color="#111111", ls="--", lw=1.4,
                   label=f"Val F1 Thr ({neural_val_cal['tau_macro_f1']:.2f})")
        ax.axhline(neural_val_cal["tau_tpr95"], color="#d62728", ls=":", lw=1.5,
                   label=f"Val 95% TPR Thr ({neural_val_cal['tau_tpr95']:.2f})")
        ax.set_title(lg_name, fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelsize=9.2)
        ax.set_ylim(-0.03, 1.03)
        ax.legend(loc="center right", fontsize=8.5, frameon=True)
    axes3[0].set_ylabel("Calibrated P(AI | Text)")
    fig3.suptitle("Calibrated AI-Probability Distributions & Validation Threshold Transfer Across Generators", fontweight="bold", y=1.03)
    fig3.tight_layout()
    fig3.savefig(DIRS["figures"] / "fig3_calibrated_score_distributions.png", bbox_inches="tight")
    fig3.savefig(DIRS["figures"] / "fig3_calibrated_score_distributions.pdf", bbox_inches="tight")
    plt.close(fig3)

    # FIGURE 4: Training Dynamics & Counterfactual Shortcut Robustness Audit
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(15.0, 4.8))
    ax4a.plot(history_df["epoch"], history_df["train_loss"], marker="o", lw=2.2, color="#1f77b4", label="Train CE Loss")
    ax4a.plot(history_df["epoch"], history_df["val_loss"], marker="s", lw=2.2, color="#ff7f0e", label="Val CE Loss")
    ax4a_twin = ax4a.twinx()
    ax4a_twin.grid(False)
    ax4a_twin.plot(history_df["epoch"], history_df["val_roc_auc"], marker="^", lw=2.2, ls="--", color="#2ca02c", label="Val ROC-AUC")
    ax4a.axvline(best_epoch, color="#888888", ls=":", lw=1.3, label=f"Best Epoch ({best_epoch})")
    ax4a.set_xlabel("Epoch")
    ax4a.set_ylabel("Weighted Cross-Entropy Loss")
    ax4a_twin.set_ylabel("Validation ROC-AUC")
    ax4a.set_xticks(history_df["epoch"].tolist())
    ax4a.set_title("A. L4 BF16 Training Convergence (No GradScaler)", fontweight="bold")
    lines_l, labels_l = ax4a.get_legend_handles_labels()
    lines_r, labels_r = ax4a_twin.get_legend_handles_labels()
    ax4a.legend(lines_l + lines_r, labels_l + labels_r, loc="center right", fontsize=8.8)

    sc_bar_rows = []
    for _, r in shortcut_audit_df.iterrows():
        short_mod = "mDeBERTa-v3" if "mDeBERTa" in r["model"] else "Char-TFIDF"
        short_reg = "Seen" if "Seen" in r["regime"] else "Unseen OOD"
        sc_bar_rows.append({"Group": f"{short_mod}\n({short_reg})", "Condition": "Standard Natural Test", "ROC_AUC": r["natural_roc_auc"]})
        sc_bar_rows.append({"Group": f"{short_mod}\n({short_reg})", "Condition": "Parentheses-Stripped Counterfactual", "ROC_AUC": r["stripped_roc_auc"]})
    sc_bar_df = pd.DataFrame(sc_bar_rows)
    sns.barplot(
        data=sc_bar_df, x="Group", y="ROC_AUC", hue="Condition",
        palette=["#2b5c8f", "#e07a5f"], ax=ax4b
    )
    ax4b.set_ylim(max(0.5, float(sc_bar_df["ROC_AUC"].min()) - 0.08), 1.02)
    ax4b.set_xlabel("")
    ax4b.set_ylabel("ROC-AUC")
    ax4b.set_title("B. Wikipedia Parenthetical-Shortcut Sensitivity Audit", fontweight="bold")
    ax4b.legend(loc="lower right", fontsize=8.8)
    for container in ax4b.containers:
        try:
            ax4b.bar_label(container, fmt="%.3f", fontsize=8.2, padding=2)
        except Exception:
            pass

    fig4.suptitle("Training Stability & Counterfactual Shortcut Debiasing Verification", fontweight="bold", y=1.03)
    fig4.tight_layout()
    fig4.savefig(DIRS["figures"] / "fig4_training_and_shortcut_audit.png", bbox_inches="tight")
    fig4.savefig(DIRS["figures"] / "fig4_training_and_shortcut_audit.pdf", bbox_inches="tight")
    plt.close(fig4)

    # --------------------------------------------------------------------------
    # 3.13 Generate Conference Markdown Summary Report & Portable .zip Bundle
    # --------------------------------------------------------------------------
    neural_seen = overall_metrics_df[
        (overall_metrics_df["model"] == "mDeBERTa-v3-base (Ours)")
        & (overall_metrics_df["regime"] == "Seen In-Domain (Gemini + Qwen)")
    ].iloc[0]
    neural_ood = overall_metrics_df[
        (overall_metrics_df["model"] == "mDeBERTa-v3-base (Ours)")
        & (overall_metrics_df["regime"] == "Unseen OOD (ChatGPT + Claude)")
    ].iloc[0]
    base_seen = overall_metrics_df[
        (overall_metrics_df["model"] == "Char-TFIDF + LogReg (Baseline)")
        & (overall_metrics_df["regime"] == "Seen In-Domain (Gemini + Qwen)")
    ].iloc[0]
    base_ood = overall_metrics_df[
        (overall_metrics_df["model"] == "Char-TFIDF + LogReg (Baseline)")
        & (overall_metrics_df["regime"] == "Unseen OOD (ChatGPT + Claude)")
    ].iloc[0]

    total_elapsed_min = (time.time() - pipeline_start_time) / 60.0

    summary_md_lines = [
        f"# Group 30 — Multilingual Cross-Generator AI-Text Detection Results (`run_{RUN_TIMESTAMP}`)",
        "",
        "## 1. Run Provenance & Hardware Summary",
        f"- **GPU:** `{gpu_name}` (Compute Capability `{compute_cap}`, `{gpu_vram_gb:.2f} GB` VRAM)",
        f"- **Precision Stack:** `FP32` Master Parameters + Native `BFloat16` Autocast (`GradScaler=Disabled`) + `TF32` Matmul/cuDNN",
        f"- **Primary Backbone:** `{MODEL_NAME}` (Best Epoch: `{best_epoch}/{EXP_CONFIG['epochs']}`, Post-hoc Temp `T* = {optimal_temp:.4f}`)",
        f"- **Zero-Leakage Partition:** `{len(train_df)}` Train (`160` topics) / `{len(val_df)}` Val (`40` topics) / `{len(test_df)}` Test (`100` topics)",
        f"- **Total Runtime:** `{total_elapsed_min:.2f} minutes` | **Peak GPU Memory:** `{history_df['peak_vram_gb'].max():.2f} GB`",
        "",
        "## 2. Primary Seen vs. Unseen OOD Generalization Summary",
        "",
        "| Model | Evaluation Regime | ROC-AUC [95% CI] | FPR @ 95% TPR [95% CI] | Macro-F1 (@ Val Thr) | Accuracy (@ Val Thr) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| **Char-TFIDF + LogReg** | Seen (Gemini + Qwen) | `{base_seen['roc_auc']:.4f}` [`{base_seen['roc_auc_ci95_lo']:.4f}`, `{base_seen['roc_auc_ci95_hi']:.4f}`] | `{base_seen['fpr_at_95tpr']:.2%}` [`{base_seen['fpr95_ci95_lo']:.2%}`, `{base_seen['fpr95_ci95_hi']:.2%}`] | `{base_seen['macro_f1_val_thr']:.4f}` | `{base_seen['accuracy_val_thr']:.4f}` |",
        f"| **Char-TFIDF + LogReg** | **Unseen OOD (GPT-6.2 + Claude)** | `{base_ood['roc_auc']:.4f}` [`{base_ood['roc_auc_ci95_lo']:.4f}`, `{base_ood['roc_auc_ci95_hi']:.4f}`] | `{base_ood['fpr_at_95tpr']:.2%}` [`{base_ood['fpr95_ci95_lo']:.2%}`, `{base_ood['fpr95_ci95_hi']:.2%}`] | `{base_ood['macro_f1_val_thr']:.4f}` | `{base_ood['accuracy_val_thr']:.4f}` |",
        f"| **mDeBERTa-v3-base (Ours)** | Seen (Gemini + Qwen) | `{neural_seen['roc_auc']:.4f}` [`{neural_seen['roc_auc_ci95_lo']:.4f}`, `{neural_seen['roc_auc_ci95_hi']:.4f}`] | `{neural_seen['fpr_at_95tpr']:.2%}` [`{neural_seen['fpr95_ci95_lo']:.2%}`, `{neural_seen['fpr95_ci95_hi']:.2%}`] | `{neural_seen['macro_f1_val_thr']:.4f}` | `{neural_seen['accuracy_val_thr']:.4f}` |",
        f"| **mDeBERTa-v3-base (Ours)** | **Unseen OOD (GPT-6.2 + Claude)** | **`{neural_ood['roc_auc']:.4f}`** [`{neural_ood['roc_auc_ci95_lo']:.4f}`, `{neural_ood['roc_auc_ci95_hi']:.4f}`] | **`{neural_ood['fpr_at_95tpr']:.2%}`** [`{neural_ood['fpr95_ci95_lo']:.2%}`, `{neural_ood['fpr95_ci95_hi']:.2%}`] | **`{neural_ood['macro_f1_val_thr']:.4f}`** | **`{neural_ood['accuracy_val_thr']:.4f}`** |",
        f"| *Generalization Gap (OOD - Seen)* | *mDeBERTa-v3-base* | `{neural_ood['roc_auc'] - neural_seen['roc_auc']:+.4f}` | `{neural_ood['fpr_at_95tpr'] - neural_seen['fpr_at_95tpr']:+.2%}` | `{neural_ood['macro_f1_val_thr'] - neural_seen['macro_f1_val_thr']:+.4f}` | `{neural_ood['accuracy_val_thr'] - neural_seen['accuracy_val_thr']:+.4f}` |",
        "",
        "## 3. Granular Language x Generator Matrix (`mDeBERTa-v3-base`, 1:1 Topic-Matched)",
        "",
        "| Language | Generator | Regime | N (H/AI) | ROC-AUC [95% CI] | FPR @ 95% TPR | Macro-F1 | Accuracy |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for _, r in lang_gen_matrix_df.iterrows():
        summary_md_lines.append(
            f"| `{r['language']}` | {r['generator_name']} | {r['distribution']} | "
            f"`{r['n_human']}/{r['n_ai']}` | `{r['roc_auc']:.4f}` [`{r['roc_auc_ci95_lo']:.4f}`, `{r['roc_auc_ci95_hi']:.4f}`] | "
            f"`{r['fpr_at_95tpr']:.2%}` | `{r['macro_f1_val_thr']:.4f}` | `{r['accuracy_val_thr']:.4f}` |"
        )

    summary_md_lines.extend([
        "",
        "## 4. Counterfactual Parenthetical-Shortcut Audit",
        "",
        "| Model | Regime | Natural ROC-AUC | Stripped ROC-AUC | Delta AUC | Natural FPR@95% | Stripped FPR@95% |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for _, r in shortcut_audit_df.iterrows():
        summary_md_lines.append(
            f"| {r['model']} | {r['regime']} | `{r['natural_roc_auc']:.4f}` | `{r['stripped_roc_auc']:.4f}` | "
            f"`{r['delta_roc_auc']:+.4f}` | `{r['natural_fpr95']:.2%}` | `{r['stripped_fpr95']:.2%}` |"
        )

    report_md_path = DRIVE_RUN_DIR / "G30_Executive_Results_Report.md"
    report_md_path.write_text("\n".join(summary_md_lines) + "\n", encoding="utf-8")

    # Save JSON metadata manifest
    manifest = {
        "run_timestamp": RUN_TIMESTAMP,
        "uploaded_archive": uploaded_name,
        "uploaded_sha256": zip_sha256,
        "gpu": gpu_name,
        "compute_capability": compute_cap,
        "vram_gb": round(gpu_vram_gb, 2),
        "peak_vram_gb": round(float(history_df["peak_vram_gb"].max()), 3),
        "elapsed_minutes": round(total_elapsed_min, 2),
        "best_epoch": best_epoch,
        "optimal_temperature": round(optimal_temp, 4),
        "neural_validation_calibration": neural_val_cal,
        "headline_seen_auc": round(float(neural_seen["roc_auc"]), 4),
        "headline_ood_auc": round(float(neural_ood["roc_auc"]), 4),
        "headline_seen_fpr95": round(float(neural_seen["fpr_at_95tpr"]), 4),
        "headline_ood_fpr95": round(float(neural_ood["fpr_at_95tpr"]), 4),
    }
    (DRIVE_RUN_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Create lightweight downloadable bundle (all tables, predictions, figures, logs & report, excluding 1.1GB .pt)
    bundle_zip_path = DRIVE_RUN_DIR / f"G30_Report_Tables_and_Figures_{RUN_TIMESTAMP}.zip"
    with zipfile.ZipFile(bundle_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder_key in ("tables", "predictions", "figures", "logs"):
            for fp in DIRS[folder_key].rglob("*"):
                if fp.is_file():
                    zf.write(fp, fp.relative_to(DRIVE_RUN_DIR))
        zf.write(report_md_path, report_md_path.relative_to(DRIVE_RUN_DIR))
        zf.write(DRIVE_RUN_DIR / "run_manifest.json", "run_manifest.json")

    # Verify every critical artifact is non-empty on Google Drive
    critical_files = [
        DIRS["checkpoints"] / "best_mdeberta_v3_detector.pt",
        DIRS["checkpoints"] / "baseline_char_tfidf_logreg.joblib",
        DIRS["tables"] / "table1_overall_seen_vs_ood_metrics.csv",
        DIRS["tables"] / "table2_per_generator_1to1_matched_metrics.csv",
        DIRS["tables"] / "table3_language_x_generator_matrix.csv",
        DIRS["tables"] / "table4_shortcut_counterfactual_audit.csv",
        DIRS["predictions"] / "test_predictions_all_regimes.csv",
        DIRS["figures"] / "fig1_roc_curves_seen_vs_ood.png",
        DIRS["figures"] / "fig2_language_x_generator_heatmaps.png",
        DIRS["figures"] / "fig3_calibrated_score_distributions.png",
        DIRS["figures"] / "fig4_training_and_shortcut_audit.png",
        report_md_path,
        bundle_zip_path,
    ]
    for cf in critical_files:
        assert cf.exists() and cf.stat().st_size > 0, f"Missing or empty output file on Drive: {cf}"

    logger.info("=" * 82)
    logger.info("ALL EXPERIMENTS & ARTIFACTS COMPLETED AND VERIFIED ON GOOGLE DRIVE!")
    logger.info(f"Drive Folder : {DRIVE_RUN_DIR}")
    logger.info(
        f"mDeBERTa-v3  | Seen AUC={neural_seen['roc_auc']:.4f} (FPR@95%TPR={neural_seen['fpr_at_95tpr']:.2%}) "
        f"-> Unseen OOD AUC={neural_ood['roc_auc']:.4f} (FPR@95%TPR={neural_ood['fpr_at_95tpr']:.2%})"
    )
    logger.info(
        f"Char-TFIDF   | Seen AUC={base_seen['roc_auc']:.4f} (FPR@95%TPR={base_seen['fpr_at_95tpr']:.2%}) "
        f"-> Unseen OOD AUC={base_ood['roc_auc']:.4f} (FPR@95%TPR={base_ood['fpr_at_95tpr']:.2%})"
    )
    logger.info("=" * 82)

    # ==========================================================================
    # STEP 4: ATOMIC GOOGLE DRIVE FLUSH & AUTO-DISCONNECT COLAB RUNTIME
    # ==========================================================================
    print("\n" + "=" * 82)
    print("STEP 4/4: Flushing Google Drive & Auto-Disconnecting Colab Runtime...")
    print("=" * 82)
    flush_drive_and_disconnect(exit_status="SUCCESS")

except Exception as fatal_err:
    tb_text = traceback.format_exc()
    err_path = DIRS["logs"] / "FATAL_ERROR_TRACEBACK.txt"
    try:
        err_path.write_text(tb_text, encoding="utf-8")
        logger.error(f"Pipeline encountered an error:\n{tb_text}")
    except Exception:
        print(tb_text)
    if EXP_CONFIG["disconnect_on_runtime_error"]:
        flush_drive_and_disconnect(exit_status="ERROR_SAVED_TO_DRIVE")
    raise