# ==============================================================================
# GROUP 30 — TASK 1: SCENARIO C (AI TEXT EDITED BY HUMANS) INFERENCE PIPELINE
# Single-Cell End-to-End Google Colab Script — NVIDIA TESLA T4 OPTIMIZED
#
# Evaluates the ALREADY-TRAINED mDeBERTa-v3-base & Char-TFIDF models saved in
# Google Drive (NO retraining!) using the EXACT same preprocessing, temperature
# T* (=0.5347), and validation threshold tau* (=0.8740) on 30 human-edited AI
# texts (10 EN / 10 ID / 10 ZH: 3 Gemini + 3 Qwen + 4 GPT-6.2 per language),
# paired 1:1 against their original unedited AI test scores via `id`.
#
# Drive I/O Speed & T4 Stability Protections:
#   * Streams best_mdeberta_v3_detector.pt sequentially in 32 MB chunks to a
#     persistent local NVMe SSD cache (/content/_g30_ckpt_ssd_cache/) so Drive
#     FUSE never stalls during torch.load().
#   * Instantiates mDeBERTa-v3 completely offline from saved config.json +
#     spm.model (zero 1.1 GB HF Hub download & immune to Transformers 5.x bug).
#   * Runs exact FP32 inference on Tesla T4 (~2 seconds for 60 texts, ~2 GB VRAM)
#     preventing any DeBERTa-v3 FP16 disentangled-attention overflow.
#
# Exact Workflow Execution Order:
#   1. Mount Google Drive & locate saved run_20261202_195944 checkpoint folder
#   2. Interactive upload of human_edited_datasets.zip (files.upload())
#   3. Fast Drive->NVMe stage, T4 inference, 1:1 before-vs-after comparison,
#      edit-intensity analysis, Table 6C, 300-DPI Fig 10, report & bundle zip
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
import difflib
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
SCEN_C_CONFIG = {
    "drive_root_subpath": "MyDrive/G30_Multilingual_AI_Detection",
    "preferred_run_folder": "run_20261202_195944",
    "stream_chunk_mb": 32,
    "eval_batch_size": 32,
    "max_length": 512,
    "pad_to_multiple_of": 8,
    "seed": 42,
    "target_tpr": 0.95,
    "auto_disconnect": True,
    "disconnect_on_runtime_error": False,
}

# ==============================================================================
# STEP 1: MOUNT GOOGLE DRIVE & LOCATE PREVIOUS TRAINED RUN
# ==============================================================================
print("=" * 82)
print("STEP 1/4: Mounting Google Drive & Locating Saved Checkpoint Directory...")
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

DRIVE_PROJECT_ROOT = DRIVE_MOUNT_POINT / SCEN_C_CONFIG["drive_root_subpath"]
if not DRIVE_PROJECT_ROOT.exists():
    raise FileNotFoundError(
        f"Project folder not found on Google Drive: {DRIVE_PROJECT_ROOT}"
    )


def find_trained_run_dir(project_root: Path, preferred_name: str) -> Path:
    preferred_dir = project_root / preferred_name
    if (preferred_dir / "checkpoints" / "best_mdeberta_v3_detector.pt").is_file():
        return preferred_dir
    candidates = sorted(
        [
            d for d in project_root.glob("run_*")
            if d.is_dir() and (d / "checkpoints" / "best_mdeberta_v3_detector.pt").is_file()
        ],
        key=lambda p: p.name,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No run_* folder containing checkpoints/best_mdeberta_v3_detector.pt found under {project_root}"
        )
    return candidates[0]


DRIVE_TRAINED_RUN_DIR = find_trained_run_dir(DRIVE_PROJECT_ROOT, SCEN_C_CONFIG["preferred_run_folder"])
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
DRIVE_OUT_DIR = DRIVE_TRAINED_RUN_DIR / f"scenario_c_human_edited_{RUN_TIMESTAMP}"

# Persistent local SSD cache for the 1.1 GB .pt checkpoint
LOCAL_CACHE_DIR = Path("/content/_g30_ckpt_ssd_cache") / DRIVE_TRAINED_RUN_DIR.name

# Fresh local NVMe workspace for uploaded dataset + newly generated outputs
LOCAL_WORK_DIR = Path("/content/g30_scenario_c_local")
if LOCAL_WORK_DIR.exists():
    shutil.rmtree(LOCAL_WORK_DIR)
LOCAL_EXTRACT_DIR = LOCAL_WORK_DIR / "uploaded_extracted"
LOCAL_OUT_DIR = LOCAL_WORK_DIR / "outputs"
for p in (
    LOCAL_EXTRACT_DIR,
    LOCAL_CACHE_DIR / "tokenizer_and_config",
    LOCAL_OUT_DIR / "tables",
    LOCAL_OUT_DIR / "predictions",
    LOCAL_OUT_DIR / "figures",
    LOCAL_OUT_DIR / "logs",
):
    p.mkdir(parents=True, exist_ok=True)

LOCAL_LOG_PATH = LOCAL_OUT_DIR / "logs" / "scenario_c_execution.log"
logger = logging.getLogger("G30_ScenarioC")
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

logger.info(f"Located saved trained run on Drive : {DRIVE_TRAINED_RUN_DIR}")
logger.info(f"Final outputs will be saved to     : {DRIVE_OUT_DIR}")

# ==============================================================================
# STEP 2: INTERACTIVE UPLOAD OF human_edited_datasets.zip
# ==============================================================================
print("\n" + "=" * 82)
print("STEP 2/4: Interactive Upload of Scenario C Archive")
print("Please upload human_edited_datasets.zip (containing human_edited_en/id/zh.csv).")
print("Once upload reaches 100%, the pipeline finishes automatically in ~45 seconds!")
print("=" * 82)

uploaded_files = files.upload()
if not uploaded_files:
    raise ValueError("No file uploaded. Please re-run and select human_edited_datasets.zip.")

uploaded_name = next(iter(uploaded_files.keys()))
if not uploaded_name.lower().endswith(".zip"):
    raise ValueError(f"Expected a .zip archive, but received '{uploaded_name}'.")

raw_zip_bytes = uploaded_files[uploaded_name]
zip_sha256 = hashlib.sha256(raw_zip_bytes).hexdigest()
local_zip_path = LOCAL_WORK_DIR / uploaded_name
local_zip_path.write_bytes(raw_zip_bytes)
del raw_zip_bytes, uploaded_files
gc.collect()

with zipfile.ZipFile(local_zip_path, "r") as zf:
    for member in zf.infolist():
        if "__MACOSX" in member.filename or Path(member.filename).name.startswith("._"):
            continue
        zf.extract(member, LOCAL_EXTRACT_DIR)

logger.info(
    f"Uploaded & extracted {uploaded_name} "
    f"({local_zip_path.stat().st_size / 1024:.1f} KB | SHA256: {zip_sha256[:16]}...)"
)


def fast_stream_copy(
    src: Path,
    dst: Path,
    chunk_mb: int = 32,
    skip_if_same_size: bool = False,
    log_progress: bool = False,
) -> tuple[float, bool]:
    src_size = src.stat().st_size
    if skip_if_same_size and dst.is_file() and dst.stat().st_size == src_size:
        return 0.0, True

    dst.parent.mkdir(parents=True, exist_ok=True)
    target_path = dst.with_suffix(dst.suffix + ".part") if skip_if_same_size else dst
    buf_size = int(chunk_mb) * 1024 * 1024
    copied = 0
    next_pct_mark = 25
    t0 = time.time()
    with open(src, "rb") as fsrc, open(target_path, "wb") as fdst:
        while True:
            buf = fsrc.read(buf_size)
            if not buf:
                break
            fdst.write(buf)
            copied += len(buf)
            if log_progress and src_size > 0:
                pct = int(100 * copied / src_size)
                if pct >= next_pct_mark:
                    el = max(time.time() - t0, 1e-6)
                    logger.info(
                        f"  Streaming {src.name}: {pct:3d}% "
                        f"({copied / (1024**2):.0f}/{src_size / (1024**2):.0f} MB | "
                        f"{(copied / (1024**2)) / el:.1f} MB/s)"
                    )
                    next_pct_mark += 25
    if skip_if_same_size:
        os.replace(target_path, dst)
    return max(time.time() - t0, 1e-6), False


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
            fast_stream_copy(local_fp, DRIVE_OUT_DIR / rel, chunk_mb=SCEN_C_CONFIG["stream_chunk_mb"])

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
        if SCEN_C_CONFIG["auto_disconnect"]:
            print("Calling google.colab.runtime.unassign() to release Tesla T4 GPU now...")
            runtime.unassign()


# ==============================================================================
# STEP 3: FAST DRIVE->NVMe STAGE, T4 INFERENCE & SCENARIO C REPORT GENERATION
# ==============================================================================
pipeline_t0 = time.time()

try:
    print("\n" + "=" * 82)
    print("STEP 3/4: Staging Model to Local SSD, Running Scenario C Inference & Exporting Report")
    print("=" * 82)

    REQUIRED_SPECS = [
        ("transformers", "transformers>=4.40.0"),
        ("sentencepiece", "sentencepiece"),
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
    import sentencepiece as spm
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy.special import softmax as scipy_softmax
    from sklearn.metrics import roc_auc_score, roc_curve, f1_score

    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    import transformers
    from transformers import AutoConfig, AutoModel

    transformers.logging.set_verbosity_error()

    # --------------------------------------------------------------------------
    # 3.1 Hardware Setup (Exact FP32 on Tesla T4 / Native BF16 on CC >= 8.0)
    # --------------------------------------------------------------------------
    SEED = SCEN_C_CONFIG["seed"]
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
        gpu_props = torch.cuda.get_device_properties(0)
        gpu_name = gpu_props.name
        gpu_vram_gb = gpu_props.total_memory / (1024 ** 3)
        cc_major, cc_minor = gpu_props.major, gpu_props.minor
        if cc_major >= 8:
            AMP_DTYPE = torch.bfloat16
            AMP_ENABLED = True
        else:
            AMP_DTYPE = torch.float32
            AMP_ENABLED = False
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = True
    else:
        DEVICE = torch.device("cpu")
        gpu_name = "CPU"
        gpu_vram_gb = 0.0
        cc_major, cc_minor = 0, 0
        AMP_DTYPE = torch.float32
        AMP_ENABLED = False

    logger.info(
        f"Hardware Ready | Device: {gpu_name} (CC {cc_major}.{cc_minor}, {gpu_vram_gb:.2f} GB VRAM) | "
        f"PyTorch: {torch.__version__} | Precision: {'BF16 (native)' if AMP_ENABLED else 'FP32 (DeBERTa-v3 T4-safe)'}"
    )

    # --------------------------------------------------------------------------
    # 3.2 Fast Sequential Stream Copy from Google Drive -> Local NVMe SSD
    # --------------------------------------------------------------------------
    logger.info("Staging checkpoint & reference predictions from Google Drive -> Local NVMe SSD...")
    drive_pt_path = DRIVE_TRAINED_RUN_DIR / "checkpoints" / "best_mdeberta_v3_detector.pt"
    local_pt_path = LOCAL_CACHE_DIR / "best_mdeberta_v3_detector.pt"
    pt_sec, pt_hit = fast_stream_copy(
        drive_pt_path,
        local_pt_path,
        chunk_mb=SCEN_C_CONFIG["stream_chunk_mb"],
        skip_if_same_size=True,
        log_progress=True,
    )
    pt_mb = local_pt_path.stat().st_size / (1024 * 1024)
    if pt_hit:
        logger.info(f"Local NVMe cache hit for best_mdeberta_v3_detector.pt ({pt_mb:.1f} MB) — 0.00s copy!")
    else:
        logger.info(f"Streamed best_mdeberta_v3_detector.pt ({pt_mb:.1f} MB) in {pt_sec:.2f}s ({pt_mb / pt_sec:.1f} MB/s)")

    drive_tfidf_path = DRIVE_TRAINED_RUN_DIR / "checkpoints" / "baseline_char_tfidf_logreg.joblib"
    local_tfidf_path = LOCAL_CACHE_DIR / "baseline_char_tfidf_logreg.joblib"
    if drive_tfidf_path.is_file():
        fast_stream_copy(drive_tfidf_path, local_tfidf_path, chunk_mb=SCEN_C_CONFIG["stream_chunk_mb"], skip_if_same_size=True)

    drive_tok_dir = DRIVE_TRAINED_RUN_DIR / "checkpoints" / "tokenizer_and_config"
    local_tok_dir = LOCAL_CACHE_DIR / "tokenizer_and_config"
    for fname in ("spm.model", "config.json", "tokenizer_config.json"):
        fp = drive_tok_dir / fname
        if fp.is_file():
            fast_stream_copy(fp, local_tok_dir / fname, chunk_mb=SCEN_C_CONFIG["stream_chunk_mb"], skip_if_same_size=True)

    drive_orig_test_pred = DRIVE_TRAINED_RUN_DIR / "predictions" / "test_predictions_all_regimes.csv"
    local_orig_test_pred = LOCAL_CACHE_DIR / "test_predictions_all_regimes.csv"
    fast_stream_copy(drive_orig_test_pred, local_orig_test_pred, chunk_mb=SCEN_C_CONFIG["stream_chunk_mb"], skip_if_same_size=True)

    drive_orig_val_pred = DRIVE_TRAINED_RUN_DIR / "predictions" / "validation_predictions.csv"
    local_orig_val_pred = LOCAL_CACHE_DIR / "validation_predictions.csv"
    if drive_orig_val_pred.is_file():
        fast_stream_copy(drive_orig_val_pred, local_orig_val_pred, chunk_mb=SCEN_C_CONFIG["stream_chunk_mb"], skip_if_same_size=True)

    # --------------------------------------------------------------------------
    # 3.3 Load Trained Checkpoint, Offline Model & Native SentencePiece Tokenizer
    # --------------------------------------------------------------------------
    t_load0 = time.time()
    try:
        checkpoint = torch.load(local_pt_path, map_location="cpu", weights_only=False, mmap=True)
    except (TypeError, RuntimeError):
        checkpoint = torch.load(local_pt_path, map_location="cpu", weights_only=False)
    logger.info(f"Loaded .pt checkpoint from local SSD in {time.time() - t_load0:.2f}s.")

    MODEL_NAME = checkpoint.get("model_name", "microsoft/mdeberta-v3-base")
    BEST_EPOCH = checkpoint.get("best_epoch", "N/A")
    OPTIMAL_TEMP = float(checkpoint["optimal_temperature"])
    VAL_CAL = checkpoint["validation_thresholds"]
    TAU_VAL_F1 = float(VAL_CAL["tau_macro_f1"])
    DROPOUT = float(checkpoint.get("exp_config", {}).get("dropout", 0.20))

    logger.info(
        f"Restored Exact Calibration | Model: {MODEL_NAME} (Epoch {BEST_EPOCH}) | "
        f"T*={OPTIMAL_TEMP:.4f} | Val Macro-F1 Thr tau*={TAU_VAL_F1:.4f}"
    )

    class LocalSentencePieceDebertaTokenizer:
        def __init__(self, tok_dir: Path, fallback_model_name: str):
            spm_path = tok_dir / "spm.model"
            if not spm_path.is_file():
                from huggingface_hub import hf_hub_download
                spm_path = Path(hf_hub_download(repo_id=fallback_model_name, filename="spm.model"))
            cfg_path = tok_dir / "tokenizer_config.json"
            meta = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
            self.do_lower_case = bool(meta.get("do_lower_case", False))
            self.sp = spm.SentencePieceProcessor()
            if not self.sp.Load(str(spm_path)):
                raise RuntimeError(f"SentencePiece failed to load {spm_path}")
            self.vocab_size = int(self.sp.GetPieceSize())

            def _resolve(cands, default_idx):
                for tok in cands:
                    tid = int(self.sp.PieceToId(tok))
                    if 0 <= tid < self.vocab_size and self.sp.IdToPiece(tid) == tok:
                        return tid
                return default_idx

            self.pad_token_id = int(meta.get("pad_token_id", _resolve(["[PAD]", "<pad>"], 0)))
            self.cls_token_id = int(meta.get("cls_token_id", _resolve(["[CLS]", "<s>"], 1)))
            self.sep_token_id = int(meta.get("sep_token_id", _resolve(["[SEP]", "</s>"], 2)))

        def encode_batch(self, texts: list[str], max_length: int = 512) -> list[list[int]]:
            proc = [t.lower() for t in texts] if self.do_lower_case else list(texts)
            try:
                raw = self.sp.EncodeAsIds(proc)
            except Exception:
                raw = [self.sp.EncodeAsIds(t) for t in proc]
            max_body = max(1, max_length - 2)
            return [[self.cls_token_id] + list(seq[:max_body]) + [self.sep_token_id] for seq in raw]

    tokenizer = LocalSentencePieceDebertaTokenizer(local_tok_dir, fallback_model_name=MODEL_NAME)

    class MultilingualAIDetectorOffline(nn.Module):
        def __init__(self, config_dir: Path, fallback_model_name: str, dropout: float = 0.20):
            super().__init__()
            if (config_dir / "config.json").is_file():
                self.hf_config = AutoConfig.from_pretrained(str(config_dir))
            else:
                self.hf_config = AutoConfig.from_pretrained(fallback_model_name)
            self.encoder = AutoModel.from_config(self.hf_config)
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
            return self.classifier(self.dropout(self.layer_norm(pooled)))

    model = MultilingualAIDetectorOffline(local_tok_dir, fallback_model_name=MODEL_NAME, dropout=DROPOUT)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device=DEVICE, dtype=torch.float32)
    model.eval()
    del checkpoint
    gc.collect()
    logger.info("mDeBERTa-v3-base weights loaded offline (strict=True) cleanly!")

    tfidf_baseline = joblib.load(local_tfidf_path) if local_tfidf_path.is_file() else None
    TAU_TFIDF_F1 = 0.484
    if local_orig_val_pred.is_file():
        _vdf = pd.read_csv(local_orig_val_pred, encoding="utf-8-sig")
        if "prob_ai_tfidf_baseline" in _vdf.columns and "label_id" in _vdf.columns:
            _grid = np.linspace(0.02, 0.98, 481)
            _best_f1, _best_t = -1.0, 0.484
            _yv = _vdf["label_id"].values
            _pv = _vdf["prob_ai_tfidf_baseline"].values
            for _t in _grid:
                _mf1 = f1_score(_yv, (_pv >= _t).astype(int), average="macro", zero_division=0)
                if _mf1 > _best_f1:
                    _best_f1, _best_t = _mf1, float(_t)
            TAU_TFIDF_F1 = _best_t
    logger.info(f"Char-TFIDF Baseline Loaded | Available: {tfidf_baseline is not None} | Val Thr={TAU_TFIDF_F1:.4f}")

    # --------------------------------------------------------------------------
    # 3.4 Exact Universal Text Hygiene + Load All 3 human_edited_{en,id,zh}.csv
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

    def find_csv_by_lang(lang: str) -> Path:
        all_csvs = [
            p for p in LOCAL_EXTRACT_DIR.rglob("*.csv")
            if "__MACOSX" not in str(p) and not p.name.startswith("._")
        ]
        pat = re.compile(rf"^human_edited_{re.escape(lang)}(?:\s*\((\d+)\))?\.csv$", re.IGNORECASE)
        matched = []
        for p in all_csvs:
            m = pat.match(p.name)
            if m:
                ver = int(m.group(1)) if m.group(1) else 0
                matched.append((ver, p))
        if not matched:
            raise FileNotFoundError(f"Could not locate human_edited_{lang}.csv inside uploaded zip!")
        matched.sort(key=lambda x: (-x[0], len(x[1].parts)))
        return matched[0][1]

    LANGS = ["en", "id", "zh"]
    orig_test_df = pd.read_csv(local_orig_test_pred, encoding="utf-8-sig")
    orig_test_df["id"] = orig_test_df["id"].astype(str).str.strip()
    orig_by_id = orig_test_df.set_index("id").to_dict(orient="index")
    orig_human_df = orig_test_df[orig_test_df["gen_family"] == "human"].copy()

    rows = []
    for lang in LANGS:
        fp = find_csv_by_lang(lang)
        df = pd.read_csv(fp, encoding="utf-8-sig")
        df = df[df["human_edited_text"].fillna("").astype(str).str.strip().ne("")].reset_index(drop=True)
        for _, r in df.iterrows():
            rid = str(r["id"]).strip()
            assert rid in orig_by_id, f"ID '{rid}' from {fp.name} not found in test_predictions_all_regimes.csv!"
            orig_meta = orig_by_id[rid]
            orig_raw = str(r["original_text"])
            edit_raw = str(r["human_edited_text"])
            orig_clean = clean_text_universal(orig_raw, lang)
            edit_clean = clean_text_universal(edit_raw, lang)
            # Edit intensity: 1 - SequenceMatcher similarity ratio (0 = identical, 1 = completely rewritten)
            edit_change_frac = 1.0 - difflib.SequenceMatcher(None, orig_clean, edit_clean).ratio()
            len_ratio = len(edit_clean) / max(1, len(orig_clean))
            rows.append({
                "id": rid,
                "language": lang,
                "topic": str(r.get("topic", orig_meta.get("topic", ""))).strip(),
                "generator": str(r.get("generator", orig_meta.get("generator", ""))).strip(),
                "gen_family": str(orig_meta["gen_family"]).strip(),
                "distribution": "Seen" if str(orig_meta["gen_family"]).strip() in ("gemini", "qwen") else "Unseen OOD",
                "original_text_clean": orig_clean,
                "edited_text_clean": edit_clean,
                "len_ratio_edit_over_orig": len_ratio,
                "edit_change_fraction": edit_change_frac,
                "orig_prob_neural_saved": float(orig_meta["prob_ai_calibrated"]),
                "orig_prob_tfidf_saved": float(orig_meta["prob_ai_tfidf_baseline"]),
            })
        logger.info(f"Loaded {fp.name:<22} -> {len(df):2d} paired human-edited AI texts ({lang}) | 100% test ID match")

    scen_df = pd.DataFrame(rows)
    logger.info(
        f"Total Scenario C pairs ready: {len(scen_df)} | "
        f"Mean edit intensity: {scen_df['edit_change_fraction'].mean():.1%} | "
        f"Mean length ratio: {scen_df['len_ratio_edit_over_orig'].mean():.2f}x"
    )

    # --------------------------------------------------------------------------
    # 3.5 Run Inference on Both Edited Texts & Original Texts (Sanity Check!)
    # --------------------------------------------------------------------------
    def predict_neural_probs(texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        enc_ids = tokenizer.encode_batch(texts, max_length=SCEN_C_CONFIG["max_length"])
        items = [{"input_ids": ids, "row_idx": idx, "length": len(ids)} for idx, ids in enumerate(enc_ids)]

        class _DS(Dataset):
            def __init__(self, r):
                self.r = sorted(r, key=lambda d: d["length"], reverse=True)
            def __len__(self):
                return len(self.r)
            def __getitem__(self, i):
                return self.r[i]

        def _collate(batch):
            ml = max(len(x["input_ids"]) for x in batch)
            mult = SCEN_C_CONFIG["pad_to_multiple_of"]
            if mult > 1 and ml % mult != 0:
                ml = ((ml + mult - 1) // mult) * mult
            bsz = len(batch)
            iids = torch.full((bsz, ml), tokenizer.pad_token_id, dtype=torch.long)
            amsk = torch.zeros((bsz, ml), dtype=torch.long)
            ridx = torch.empty(bsz, dtype=torch.long)
            for i, x in enumerate(batch):
                L = len(x["input_ids"])
                iids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
                amsk[i, :L] = 1
                ridx[i] = x["row_idx"]
            return {"input_ids": iids, "attention_mask": amsk, "row_idx": ridx}

        loader = DataLoader(
            _DS(items),
            batch_size=SCEN_C_CONFIG["eval_batch_size"],
            shuffle=False,
            collate_fn=_collate,
            pin_memory=(DEVICE.type == "cuda"),
            num_workers=0,
        )
        logits_out = np.zeros((len(texts), 2), dtype=np.float32)
        with torch.inference_mode():
            for batch in loader:
                ids_t = batch["input_ids"].to(DEVICE, non_blocking=True)
                msk_t = batch["attention_mask"].to(DEVICE, non_blocking=True)
                with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=AMP_ENABLED):
                    lgt = model(input_ids=ids_t, attention_mask=msk_t)
                logits_out[batch["row_idx"].numpy()] = lgt.float().cpu().numpy()
        assert np.isfinite(logits_out).all(), "Non-finite logits encountered!"
        p_raw = scipy_softmax(logits_out, axis=-1)[:, 1]
        p_cal = scipy_softmax(logits_out / OPTIMAL_TEMP, axis=-1)[:, 1]
        return logits_out, p_raw, p_cal

    t_inf0 = time.time()
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)

    _, _, orig_fresh_cal = predict_neural_probs(scen_df["original_text_clean"].tolist())
    edit_logits, edit_raw, edit_cal = predict_neural_probs(scen_df["edited_text_clean"].tolist())

    inf_sec = time.time() - t_inf0
    peak_vram_gb = (torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 3)) if DEVICE.type == "cuda" else 0.0
    max_repro_diff = float(np.max(np.abs(orig_fresh_cal - scen_df["orig_prob_neural_saved"].values)))
    logger.info(
        f"Inference Done in {inf_sec:.2f}s | Peak VRAM: {peak_vram_gb:.2f} GB | "
        f"Original-Text Reproducibility Check max |T4_FP32 - L4_BF16| = {max_repro_diff:.5f}"
    )

    edit_tfidf = (
        tfidf_baseline.predict_proba(scen_df["edited_text_clean"].tolist())[:, 1]
        if tfidf_baseline is not None
        else np.full(len(scen_df), np.nan)
    )

    scen_df["orig_prob_neural"] = scen_df["orig_prob_neural_saved"]
    scen_df["edited_logit_human"] = edit_logits[:, 0]
    scen_df["edited_logit_ai"] = edit_logits[:, 1]
    scen_df["edited_prob_neural_raw"] = edit_raw
    scen_df["edited_prob_neural"] = edit_cal
    scen_df["delta_prob_neural"] = scen_df["edited_prob_neural"] - scen_df["orig_prob_neural"]
    scen_df["orig_pred_neural_val_thr"] = (scen_df["orig_prob_neural"] >= TAU_VAL_F1).astype(int)
    scen_df["edited_pred_neural_val_thr"] = (scen_df["edited_prob_neural"] >= TAU_VAL_F1).astype(int)
    scen_df["orig_pred_neural_050"] = (scen_df["orig_prob_neural"] >= 0.50).astype(int)
    scen_df["edited_pred_neural_050"] = (scen_df["edited_prob_neural"] >= 0.50).astype(int)
    scen_df["evaded_val_thr"] = ((scen_df["orig_pred_neural_val_thr"] == 1) & (scen_df["edited_pred_neural_val_thr"] == 0)).astype(int)

    scen_df["orig_prob_tfidf"] = scen_df["orig_prob_tfidf_saved"]
    scen_df["edited_prob_tfidf"] = edit_tfidf
    scen_df["orig_pred_tfidf_val_thr"] = (scen_df["orig_prob_tfidf"] >= TAU_TFIDF_F1).astype(int)
    scen_df["edited_pred_tfidf_val_thr"] = (scen_df["edited_prob_tfidf"] >= TAU_TFIDF_F1).astype(int) if tfidf_baseline is not None else -1

    pred_cols = [
        "id", "language", "topic", "gen_family", "distribution", "generator",
        "len_ratio_edit_over_orig", "edit_change_fraction",
        "orig_prob_neural", "edited_prob_neural", "delta_prob_neural",
        "orig_pred_neural_val_thr", "edited_pred_neural_val_thr", "evaded_val_thr",
        "orig_pred_neural_050", "edited_pred_neural_050",
        "orig_prob_tfidf", "edited_prob_tfidf", "orig_pred_tfidf_val_thr", "edited_pred_tfidf_val_thr",
    ]
    scen_df[pred_cols].to_csv(
        LOCAL_OUT_DIR / "predictions" / "scenario_c_human_edited_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------------------------
    # 3.6 Compute Table 6C (Scenario C Summary Across Slices & Models)
    # --------------------------------------------------------------------------
    def fpr_at_95tpr(y_true: np.ndarray, y_score: np.ndarray) -> float:
        fpr, tpr, _ = roc_curve(y_true, y_score, drop_intermediate=False)
        idx = int(np.where(tpr >= SCEN_C_CONFIG["target_tpr"] - 1e-12)[0][0])
        return float(fpr[idx])

    slices = [
        ("ALL", "All 30 Human-Edited AI Texts", scen_df, orig_human_df),
        ("en", "English [EN] (n=10)", scen_df[scen_df["language"] == "en"], orig_human_df[orig_human_df["language"] == "en"]),
        ("id", "Indonesian [ID] (n=10)", scen_df[scen_df["language"] == "id"], orig_human_df[orig_human_df["language"] == "id"]),
        ("zh", "Trad. Chinese [ZH] (n=10)", scen_df[scen_df["language"] == "zh"], orig_human_df[orig_human_df["language"] == "zh"]),
        ("ALL", "Seen Origin (Gemini + Qwen)", scen_df[scen_df["gen_family"].isin(["gemini", "qwen"])], orig_human_df),
        ("ALL", "Unseen OOD Origin (GPT-6.2)", scen_df[scen_df["gen_family"] == "gpt"], orig_human_df),
        ("ALL", "Origin: Gemini 3.5 Flash-Lite", scen_df[scen_df["gen_family"] == "gemini"], orig_human_df),
        ("ALL", "Origin: Qwen 3.8-27B", scen_df[scen_df["gen_family"] == "qwen"], orig_human_df),
    ]

    t6c_rows = []
    for lg_tag, sname, sub, ref_h in slices:
        n = len(sub)
        if n == 0:
            continue
        for mod_name, p_old_col, p_new_col, h_col, tau_v in [
            ("mDeBERTa-v3-base (Ours)", "orig_prob_neural", "edited_prob_neural", "prob_ai_calibrated", TAU_VAL_F1),
            ("Char-TFIDF + LogReg (Baseline)", "orig_prob_tfidf", "edited_prob_tfidf", "prob_ai_tfidf_baseline", TAU_TFIDF_F1),
        ]:
            p_old = sub[p_old_col].values.astype(float)
            p_new = sub[p_new_col].values.astype(float)
            if np.isnan(p_old).any() or np.isnan(p_new).any():
                continue
            old_hit = p_old >= tau_v
            new_hit = p_new >= tau_v
            evaded = int((old_hit & (~new_hit)).sum())
            newly_caught = int(((~old_hit) & new_hit).sum())
            y_comb = np.concatenate([np.zeros(len(ref_h), dtype=int), np.ones(n, dtype=int)])
            s_orig = np.concatenate([ref_h[h_col].values.astype(float), p_old])
            s_edit = np.concatenate([ref_h[h_col].values.astype(float), p_new])
            t6c_rows.append({
                "model": mod_name,
                "language": lg_tag,
                "slice": sname,
                "n_pairs": n,
                "orig_tpr_val_thr": float(old_hit.mean()),
                "edited_tpr_val_thr": float(new_hit.mean()),
                "delta_tpr_val_thr": float(new_hit.mean() - old_hit.mean()),
                "orig_tpr_050": float((p_old >= 0.50).mean()),
                "edited_tpr_050": float((p_new >= 0.50).mean()),
                "evasion_flips_ai_to_human": evaded,
                "flips_human_to_ai": newly_caught,
                "orig_mean_prob": float(np.mean(p_old)),
                "edited_mean_prob": float(np.mean(p_new)),
                "delta_mean_prob": float(np.mean(p_new - p_old)),
                "orig_roc_auc_vs_human": float(roc_auc_score(y_comb, s_orig)),
                "edited_roc_auc_vs_human": float(roc_auc_score(y_comb, s_edit)),
                "edited_fpr95_vs_human": fpr_at_95tpr(y_comb, s_edit),
                "mean_edit_change_frac": float(sub["edit_change_fraction"].mean()),
                "mean_len_ratio": float(sub["len_ratio_edit_over_orig"].mean()),
            })

    table6c_df = pd.DataFrame(t6c_rows)
    table6c_df.to_csv(LOCAL_OUT_DIR / "tables" / "table6c_scenario_c_human_edited.csv", index=False)

    # --------------------------------------------------------------------------
    # 3.7 Render Publication-Ready 300-DPI Figure 10 (Scenario C Before vs After)
    # --------------------------------------------------------------------------
    logger.info("Rendering 300-DPI Figure 10 (Scenario C: Human-Edited AI Robustness)...")
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]

    fig10, (ax10a, ax10b) = plt.subplots(1, 2, figsize=(16.5, 5.5))

    # Panel A: Grouped Bar Chart (Detection Recall Before vs After Human Editing)
    c_neural = table6c_df[
        (table6c_df["model"] == "mDeBERTa-v3-base (Ours)")
        & (table6c_df["slice"].isin([
            "All 30 Human-Edited AI Texts",
            "English [EN] (n=10)",
            "Indonesian [ID] (n=10)",
            "Trad. Chinese [ZH] (n=10)",
            "Seen Origin (Gemini + Qwen)",
            "Unseen OOD Origin (GPT-6.2)",
        ]))
    ].copy()
    c_lbl_map = {
        "All 30 Human-Edited AI Texts": "All\n(n=30)",
        "English [EN] (n=10)": "EN\n(n=10)",
        "Indonesian [ID] (n=10)": "ID\n(n=10)",
        "Trad. Chinese [ZH] (n=10)": "ZH\n(n=10)",
        "Seen Origin (Gemini + Qwen)": "Seen AI\n(n=18)",
        "Unseen OOD Origin (GPT-6.2)": "OOD GPT-6.2\n(n=12)",
    }
    p10a_rows = []
    for _, r in c_neural.iterrows():
        lbl = c_lbl_map[r["slice"]]
        p10a_rows.append({"Group": lbl, "Stage": "Original AI (Before Edit)", "Rate": r["orig_tpr_val_thr"] * 100.0})
        p10a_rows.append({"Group": lbl, "Stage": "Human-Edited AI (Scenario C)", "Rate": r["edited_tpr_val_thr"] * 100.0})
    p10a_df = pd.DataFrame(p10a_rows)
    sns.barplot(data=p10a_df, x="Group", y="Rate", hue="Stage", palette=["#1f77b4", "#e67e22"], ax=ax10a)
    ax10a.set_ylim(0, 118)
    ax10a.set_xlabel("")
    ax10a.set_ylabel("AI Detection Recall (%) @ Val Thr tau*")
    ax10a.set_title("A. AI Detection Recall: Before vs. After Human Editing", fontweight="bold", pad=26)
    ax10a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=8.6, frameon=False)
    for cont in ax10a.containers:
        try:
            ax10a.bar_label(cont, fmt="%.1f%%", fontsize=7.8, padding=2)
        except Exception:
            pass

    # Panel B: Paired Slope Trajectory per Sample (Original P(AI) -> Human-Edited P(AI))
    lang_colors = {"en": "#2b5c8f", "id": "#e07a5f", "zh": "#2e8b57"}
    lang_names = {"en": "English (en)", "id": "Indonesian (id)", "zh": "Trad. Chinese (zh)"}
    seen_legend = set()
    rng = np.random.default_rng(SEED)
    for _, r in scen_df.iterrows():
        lg = r["language"]
        j0 = rng.uniform(-0.04, 0.04)
        j1 = rng.uniform(-0.04, 0.04)
        lbl = lang_names[lg] if lg not in seen_legend else None
        seen_legend.add(lg)
        ax10b.plot(
            [0 + j0, 1 + j1],
            [r["orig_prob_neural"], r["edited_prob_neural"]],
            color=lang_colors[lg],
            alpha=0.72,
            lw=1.6,
            marker="o",
            markersize=5.5,
            label=lbl,
        )
    ax10b.axhline(TAU_VAL_F1, color="#111111", ls="--", lw=1.5, label=f"Val Thr tau* ({TAU_VAL_F1:.3f})")
    ax10b.axhline(0.50, color="#7f7f7f", ls=":", lw=1.3, label="Default Thr (0.50)")
    ax10b.set_xticks([0, 1])
    ax10b.set_xticklabels(["Original AI Text\n(Before Human Edit)", "Human-Edited AI Text\n(Scenario C)"], fontweight="bold")
    ax10b.set_xlim(-0.22, 1.22)
    ax10b.set_ylim(-0.04, 1.04)
    ax10b.set_ylabel("Calibrated P(AI | Text)")
    ax10b.set_title("B. Per-Sample Probability Trajectories (n=30 Paired Texts)", fontweight="bold", pad=12)
    ax10b.legend(loc="lower left", fontsize=8.3, frameon=True)

    fig10.suptitle(f"Scenario C Stress Test: Human Post-Editing of AI Texts (mDeBERTa-v3-base, tau*={TAU_VAL_F1:.3f})", fontweight="bold", y=1.03)
    fig10.tight_layout()
    fig10.savefig(LOCAL_OUT_DIR / "figures" / "fig10_scenario_c_human_editing.png", bbox_inches="tight")
    fig10.savefig(LOCAL_OUT_DIR / "figures" / "fig10_scenario_c_human_editing.pdf", bbox_inches="tight")
    plt.close(fig10)

    # --------------------------------------------------------------------------
    # 3.8 Write Comprehensive Scenario C Markdown Report
    # --------------------------------------------------------------------------
    elapsed_sec = time.time() - pipeline_t0
    md = [
        f"# Group 30 — Task 1: Scenario C (Human-Edited AI Texts) Evaluation Report (`{RUN_TIMESTAMP}`)",
        "",
        "## 1. Evaluation Provenance",
        f"- **Evaluated Checkpoint:** `{DRIVE_TRAINED_RUN_DIR.name}/checkpoints/best_mdeberta_v3_detector.pt` (`{MODEL_NAME}`, Best Epoch `{BEST_EPOCH}`, **Inference-Only / Zero Retraining**)",
        f"- **Exact Calibration Reused:** `T* = {OPTIMAL_TEMP:.4f}` | `mDeBERTa tau* = {TAU_VAL_F1:.4f}` | `Char-TFIDF tau* = {TAU_TFIDF_F1:.4f}`",
        f"- **Dataset:** `30` paired AI texts (`10` EN / `10` ID / `10` ZH; `3` Gemini + `3` Qwen + `4` GPT-6.2 per language) manually edited by human team members without AI assistance.",
        f"- **Edit Statistics:** Mean edit-change fraction = `{scen_df['edit_change_fraction'].mean():.1%}` | Mean length ratio = `{scen_df['len_ratio_edit_over_orig'].mean():.2f}x` | Repro check `max |T4-L4| = {max_repro_diff:.5f}`",
        f"- **Hardware & Runtime:** `{gpu_name}` (`{inf_sec:.2f}s` inference, `{elapsed_sec:.1f}s` total, Peak VRAM `{peak_vram_gb:.2f} GB`)",
        "",
        "## 2. Table 6C — Scenario C Summary (`AI -> Human-Edited AI`)",
        "| Model | Slice | N | Orig Recall (`tau*`) | **Edited Recall (`tau*`)** | Delta | Orig (`0.50`) | Edited (`0.50`) | Evaded | Mean `P(AI)` Shift | Edited AUC vs Human | Mean Edit % |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in table6c_df.iterrows():
        md.append(
            f"| {r['model']} | {r['slice']} | `{r['n_pairs']}` | `{r['orig_tpr_val_thr']:.1%}` | "
            f"**`{r['edited_tpr_val_thr']:.1%}`** | `{r['delta_tpr_val_thr']:+.1%}` | "
            f"`{r['orig_tpr_050']:.1%}` | `{r['edited_tpr_050']:.1%}` | `{r['evasion_flips_ai_to_human']}` | "
            f"`{r['orig_mean_prob']:.3f} -> {r['edited_mean_prob']:.3f}` | `{r['edited_roc_auc_vs_human']:.4f}` | `{r['mean_edit_change_frac']:.1%}` |"
        )

    md.extend([
        "",
        "## 3. Per-Sample Audit (All 30 Paired Texts — `mDeBERTa-v3-base`)",
        "| ID | Lang | Generator | Edit % | Orig `P(AI)` | Edited `P(AI)` | Delta | Status (`tau*=0.874`) |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in scen_df.iterrows():
        if r["orig_pred_neural_val_thr"] == 1 and r["edited_pred_neural_val_thr"] == 0:
            status = "EVADED (AI -> Human)"
        elif r["orig_pred_neural_val_thr"] == 1 and r["edited_pred_neural_val_thr"] == 1:
            status = "CAUGHT (Still AI)"
        elif r["orig_pred_neural_val_thr"] == 0 and r["edited_pred_neural_val_thr"] == 1:
            status = "NEWLY CAUGHT"
        else:
            status = "MISSED (Both Human)"
        md.append(
            f"| `{r['id']}` | `{r['language']}` | `{r['gen_family']}` | `{r['edit_change_fraction']:.1%}` | "
            f"`{r['orig_prob_neural']:.4f}` | `{r['edited_prob_neural']:.4f}` | `{r['delta_prob_neural']:+.4f}` | {status} |"
        )

    report_path = LOCAL_OUT_DIR / "G30_Scenario_C_Report.md"
    report_text = "\n".join(md) + "\n"
    report_path.write_text(report_text, encoding="utf-8")

    m_all = table6c_df[(table6c_df["model"] == "mDeBERTa-v3-base (Ours)") & (table6c_df["slice"] == "All 30 Human-Edited AI Texts")].iloc[0]
    logger.info("=" * 82)
    logger.info("SCENARIO C EVALUATION COMPLETE (mDeBERTa-v3-base @ Val Thr tau*):")
    logger.info(
        f"  Overall (n=30) : Recall {m_all['orig_tpr_val_thr']:.1%} -> {m_all['edited_tpr_val_thr']:.1%} "
        f"({m_all['delta_tpr_val_thr']:+.1%}) | Evaded: {m_all['evasion_flips_ai_to_human']}/30 | "
        f"Edited AUC vs Human: {m_all['edited_roc_auc_vs_human']:.4f}"
    )
    logger.info("=" * 82)
    for _h in logger.handlers:
        _h.flush()

    bundle_zip = LOCAL_OUT_DIR / f"G30_Scenario_C_Bundle_{RUN_TIMESTAMP}.zip"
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
    print("STEP 4/4: Saving Scenario C Results to Google Drive, Flushing & Auto-Disconnecting T4...")
    print("=" * 82)
    sync_outputs_to_drive_and_disconnect(exit_status="SUCCESS", unassign_runtime=True)

except Exception:
    tb_text = traceback.format_exc()
    try:
        (LOCAL_OUT_DIR / "logs" / "FATAL_ERROR_TRACEBACK.txt").write_text(tb_text, encoding="utf-8")
        logger.error(f"Scenario C evaluation error:\n{tb_text}")
    except Exception:
        print(tb_text)
    sync_outputs_to_drive_and_disconnect(
        exit_status="ERROR_LOG_SAVED",
        unassign_runtime=bool(SCEN_C_CONFIG["disconnect_on_runtime_error"]),
    )
    raise
