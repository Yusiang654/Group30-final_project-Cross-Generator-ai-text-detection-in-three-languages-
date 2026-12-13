# ==============================================================================
# GROUP 30 — EXTRA STRESS-TEST & EXTERNAL VALIDATION PIPELINE (INFERENCE-ONLY)
# Single-Cell End-to-End Google Colab Script — NVIDIA TESLA T4 OPTIMIZED
#
# Evaluates the ALREADY-TRAINED mDeBERTa-v3-base & Char-TFIDF models saved in
# Google Drive (NO retraining!) using the EXACT same preprocessing, temperature
# T*, and validation thresholds from run_20261202_195944 across:
#   1. BBC External Human News (XL-Sum, 300 texts: 100 en / 100 id / 100 zh)
#   2. Team Self-Written Pure Human Texts (90 texts: 30 en / 30 id / 30 zh)
#   3. Paraphrase Robustness A & B (312 texts via openai/gpt-oss-20b, 1:1 paired
#      against original test_predictions_all_regimes.csv via parent_id)
#   + Regenerates fixed Fig 2 heatmap (horizontal y-labels) & full final report
#     with exact file model names (GPT-6.2) and Indonesian Gemini 95/100 note.
#
# Drive I/O Speed & T4 Stability Protections:
#   * NEVER calls torch.load() directly on /content/drive (avoids Drive FUSE
#     random-seek throttling!). Streams .pt sequentially in 32 MB chunks to a
#     persistent local NVMe SSD cache (/content/_g30_ckpt_ssd_cache/), instantiates
#     mDeBERTa-v3 offline from saved config.json + spm.model (zero 1.1 GB HF Hub
#     download & zero Transformers 5.23.0 tiktoken bug!).
#   * On Tesla T4 (CC 7.5), runs exact FP32 inference (~5-10s for 702 texts,
#     ~2.5 GB VRAM) to avoid DeBERTa-v3's known FP16 disentangled-attention
#     overflow; auto-enables native BF16 on Ampere/Ada GPUs (CC >= 8.0).
#
# Exact Workflow Execution Order:
#   1. Mount Google Drive & locate saved run_20261202_195944 checkpoint folder
#   2. Interactive upload of G30_Extra_Eval_Datasets.zip (files.upload())
#   3. Fast sequential Drive->NVMe staging, T4 inference, paired comparisons,
#      300-DPI figures, consolidated report, and sequential save back to Drive
#   4. Atomic Drive flush (os.sync + drive.flush_and_unmount) + runtime.unassign()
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
EVAL_CONFIG = {
    "drive_root_subpath": "MyDrive/G30_Multilingual_AI_Detection",
    "preferred_run_folder": "run_20261202_195944",  # Exact L4 run; falls back to newest run_* if absent
    "stream_chunk_mb": 32,                          # 32 MB sequential buffer avoids Drive FUSE random-seek slowdown
    "eval_batch_size": 32,                          # ~2.5 GB VRAM in FP32 on Tesla T4 (14.56 GB VRAM)
    "max_length": 512,
    "pad_to_multiple_of": 8,                        # Clean tensor alignment
    "seed": 42,
    "target_tpr": 0.95,
    "auto_disconnect": True,                        # Step 4: runtime.unassign() once safely saved & flushed
    "disconnect_on_runtime_error": False,           # Keep runtime alive for inspection if an unexpected error occurs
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

DRIVE_PROJECT_ROOT = DRIVE_MOUNT_POINT / EVAL_CONFIG["drive_root_subpath"]
if not DRIVE_PROJECT_ROOT.exists():
    raise FileNotFoundError(
        f"Project folder not found on Google Drive: {DRIVE_PROJECT_ROOT}\n"
        "Please verify your previous run was saved under MyDrive/G30_Multilingual_AI_Detection/."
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


DRIVE_TRAINED_RUN_DIR = find_trained_run_dir(DRIVE_PROJECT_ROOT, EVAL_CONFIG["preferred_run_folder"])
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
DRIVE_OUT_DIR = DRIVE_TRAINED_RUN_DIR / f"extra_stress_tests_{RUN_TIMESTAMP}"

# Persistent local NVMe SSD cache for the 1.1 GB .pt (avoids re-copying from Drive if cell is re-run)
LOCAL_CACHE_DIR = Path("/content/_g30_ckpt_ssd_cache") / DRIVE_TRAINED_RUN_DIR.name

# Fresh local NVMe workspace for uploaded dataset + newly generated outputs
LOCAL_WORK_DIR = Path("/content/g30_extra_eval_local")
if LOCAL_WORK_DIR.exists():
    shutil.rmtree(LOCAL_WORK_DIR)
LOCAL_EXTRACT_DIR = LOCAL_WORK_DIR / "uploaded_extracted"
LOCAL_OUT_DIR = LOCAL_WORK_DIR / "outputs"
for p in (
    LOCAL_EXTRACT_DIR,
    LOCAL_CACHE_DIR / "tokenizer_and_config",
    LOCAL_CACHE_DIR / "orig_tables",
    LOCAL_OUT_DIR / "tables",
    LOCAL_OUT_DIR / "predictions",
    LOCAL_OUT_DIR / "figures",
    LOCAL_OUT_DIR / "logs",
):
    p.mkdir(parents=True, exist_ok=True)

# Dual logger (Console + Local SSD log file, copied to Drive at end so zero FUSE log-write stalls)
LOCAL_LOG_PATH = LOCAL_OUT_DIR / "logs" / "extra_eval_execution.log"
logger = logging.getLogger("G30_ExtraEval")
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
# STEP 2: INTERACTIVE UPLOAD OF NEW EXTRA EVALUATION DATASET .ZIP
# ==============================================================================
print("\n" + "=" * 82)
print("STEP 2/4: Interactive Upload of New Evaluation Archive")
print("Please upload G30_Extra_Eval_Datasets.zip (containing the 9 BBC / Paraphrase / Self-Written CSVs).")
print("Once upload reaches 100%, the rest of the pipeline runs automatically (~30-60s)!")
print("=" * 82)

uploaded_files = files.upload()
if not uploaded_files:
    raise ValueError("No file uploaded. Please re-run and select G30_Extra_Eval_Datasets.zip.")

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
    """
    Sequentially streams a file using large buffered chunks to prevent Google Drive
    FUSE random-seek throttling. Uses atomic temp-file rename when caching locally.
    Returns (elapsed_seconds, was_cached_hit).
    """
    src_size = src.stat().st_size
    if skip_if_same_size and dst.is_file() and dst.stat().st_size == src_size:
        return 0.0, True

    dst.parent.mkdir(parents=True, exist_ok=True)
    # Use atomic .part + rename only for local SSD cache; write directly when uploading back to Drive FUSE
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
    """Copies completed local output tree sequentially to Drive, flushes FUSE, and unassigns."""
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
            fast_stream_copy(local_fp, DRIVE_OUT_DIR / rel, chunk_mb=EVAL_CONFIG["stream_chunk_mb"])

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
        if EVAL_CONFIG["auto_disconnect"]:
            print("Calling google.colab.runtime.unassign() to release Tesla T4 GPU now...")
            runtime.unassign()


# ==============================================================================
# STEP 3: FAST DRIVE->NVMe STAGE, T4 INFERENCE & REPORT GENERATION
# ==============================================================================
pipeline_t0 = time.time()

try:
    print("\n" + "=" * 82)
    print("STEP 3/4: Staging Model to Local SSD, Running T4 Inference & Exporting Report")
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
    # 3.2 Hardware Setup (Tesla T4 Exact FP32 / Ampere+ Native BF16)
    # --------------------------------------------------------------------------
    SEED = EVAL_CONFIG["seed"]
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
        gpu_props = torch.cuda.get_device_properties(0)
        gpu_name = gpu_props.name
        gpu_vram_gb = gpu_props.total_memory / (1024 ** 3)
        cc_major, cc_minor = gpu_props.major, gpu_props.minor
        # On Ampere/Ada (CC >= 8.0) use native BF16 (matches L4 training exponent range).
        # On Turing Tesla T4 (CC 7.5), run exact FP32 to guarantee zero DeBERTa-v3 FP16
        # disentangled-attention overflow while finishing 702 texts in <10 seconds (~2.5 GB VRAM).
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
        f"PyTorch: {torch.__version__} | Inference Precision: "
        f"{'BF16 (native)' if AMP_ENABLED else 'FP32 (DeBERTa-v3 T4-safe)'}"
    )

    # --------------------------------------------------------------------------
    # 3.3 Fast Sequential Copy of Saved Model & Artifacts from Drive -> Local NVMe
    #     (Prevents Drive FUSE random-seek slowdown during torch.load!)
    # --------------------------------------------------------------------------
    logger.info("Staging saved checkpoint & reference files sequentially from Google Drive -> Local NVMe SSD...")
    drive_pt_path = DRIVE_TRAINED_RUN_DIR / "checkpoints" / "best_mdeberta_v3_detector.pt"
    local_pt_path = LOCAL_CACHE_DIR / "best_mdeberta_v3_detector.pt"
    pt_sec, pt_hit = fast_stream_copy(
        drive_pt_path,
        local_pt_path,
        chunk_mb=EVAL_CONFIG["stream_chunk_mb"],
        skip_if_same_size=True,
        log_progress=True,
    )
    pt_mb = local_pt_path.stat().st_size / (1024 * 1024)
    if pt_hit:
        logger.info(f"Local NVMe cache hit for best_mdeberta_v3_detector.pt ({pt_mb:.1f} MB) — 0.00s copy!")
    else:
        logger.info(f"Streamed best_mdeberta_v3_detector.pt ({pt_mb:.1f} MB) to local SSD in {pt_sec:.2f}s ({pt_mb / pt_sec:.1f} MB/s)")

    drive_tfidf_path = DRIVE_TRAINED_RUN_DIR / "checkpoints" / "baseline_char_tfidf_logreg.joblib"
    local_tfidf_path = LOCAL_CACHE_DIR / "baseline_char_tfidf_logreg.joblib"
    if drive_tfidf_path.is_file():
        fast_stream_copy(drive_tfidf_path, local_tfidf_path, chunk_mb=EVAL_CONFIG["stream_chunk_mb"], skip_if_same_size=True)

    drive_tok_dir = DRIVE_TRAINED_RUN_DIR / "checkpoints" / "tokenizer_and_config"
    local_tok_dir = LOCAL_CACHE_DIR / "tokenizer_and_config"
    for fname in ("spm.model", "config.json", "tokenizer_config.json"):
        fp = drive_tok_dir / fname
        if fp.is_file():
            fast_stream_copy(fp, local_tok_dir / fname, chunk_mb=EVAL_CONFIG["stream_chunk_mb"], skip_if_same_size=True)

    drive_orig_test_pred = DRIVE_TRAINED_RUN_DIR / "predictions" / "test_predictions_all_regimes.csv"
    local_orig_test_pred = LOCAL_CACHE_DIR / "test_predictions_all_regimes.csv"
    if not drive_orig_test_pred.is_file():
        raise FileNotFoundError(f"Missing original test predictions needed for Paraphrase A/B pairing: {drive_orig_test_pred}")
    fast_stream_copy(drive_orig_test_pred, local_orig_test_pred, chunk_mb=EVAL_CONFIG["stream_chunk_mb"], skip_if_same_size=True)

    drive_orig_val_pred = DRIVE_TRAINED_RUN_DIR / "predictions" / "validation_predictions.csv"
    local_orig_val_pred = LOCAL_CACHE_DIR / "validation_predictions.csv"
    if drive_orig_val_pred.is_file():
        fast_stream_copy(drive_orig_val_pred, local_orig_val_pred, chunk_mb=EVAL_CONFIG["stream_chunk_mb"], skip_if_same_size=True)

    for tname in (
        "table1_overall_seen_vs_ood_metrics.csv",
        "table2_per_generator_1to1_matched_metrics.csv",
        "table3_language_x_generator_matrix.csv",
        "table4_shortcut_counterfactual_audit.csv",
    ):
        tp = DRIVE_TRAINED_RUN_DIR / "tables" / tname
        if tp.is_file():
            fast_stream_copy(tp, LOCAL_CACHE_DIR / "orig_tables" / tname, chunk_mb=EVAL_CONFIG["stream_chunk_mb"], skip_if_same_size=True)

    # --------------------------------------------------------------------------
    # 3.4 Load Trained Checkpoint, Offline Backbone & Native SentencePiece Tokenizer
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
    TAU_VAL_TPR95 = float(VAL_CAL["tau_tpr95"])
    DROPOUT = float(checkpoint.get("exp_config", {}).get("dropout", 0.20))

    logger.info(
        f"Restored Exact Calibration | Model: {MODEL_NAME} (Epoch {BEST_EPOCH}) | "
        f"T*={OPTIMAL_TEMP:.4f} | Val Macro-F1 Thr tau*={TAU_VAL_F1:.4f} | Val 95%-TPR Thr={TAU_VAL_TPR95:.4f}"
    )

    class LocalSentencePieceDebertaTokenizer:
        """Offline C++ SentencePiece tokenizer loading directly from saved spm.model (immune to Transformers 5.x bug)."""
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
        """Identical architecture to training; initializes offline from saved config.json (zero 1.1 GB HF Hub download)."""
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
    logger.info("mDeBERTa-v3-base weights loaded offline (strict=True) and moved to GPU cleanly!")

    # Load saved Char-TFIDF baseline & recover its exact validation threshold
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
    logger.info(f"Char-TFIDF Baseline Loaded | Available: {tfidf_baseline is not None} | Val Macro-F1 Thr={TAU_TFIDF_F1:.4f}")

    # --------------------------------------------------------------------------
    # 3.5 Exact Training Text Hygiene + Smart Discovery of All 9 New CSV Files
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

    def find_best_csv(prefix: str, lang: str) -> Path:
        """Finds clean filename or newest numbered variant e.g. paraphrase_zh (2).csv > paraphrase_zh.csv."""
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
            raise FileNotFoundError(f"Could not locate {prefix}_{lang}.csv inside uploaded archive!")
        matched.sort(key=lambda x: (-x[0], len(x[1].parts)))
        return matched[0][1]

    LANGS = ["en", "id", "zh"]
    orig_test_df = pd.read_csv(local_orig_test_pred, encoding="utf-8-sig")
    orig_by_id = orig_test_df.set_index("id").to_dict(orient="index")

    records = []
    # 1) BBC External Human News (XL-Sum)
    for lang in LANGS:
        fp = find_best_csv("external_xlsum", lang)
        df = pd.read_csv(fp, encoding="utf-8-sig")
        df = df[df["text"].fillna("").astype(str).str.strip().ne("")].reset_index(drop=True)
        for i, r in df.iterrows():
            records.append({
                "id": _safe_str(r, "id", f"{lang}_xlsum_{i+1:04d}") or f"{lang}_xlsum_{i+1:04d}",
                "suite": "bbc_external",
                "scenario": "BBC_External_Human",
                "language": lang,
                "true_label": "human",
                "true_label_id": 0,
                "parent_id": "",
                "parent_gen_family": "human_bbc",
                "paraphraser": "",
                "topic": _safe_str(r, "topic", ""),
                "text": str(r["text"]),
            })
        logger.info(f"Loaded {fp.name:<28} -> {len(df):3d} BBC external human texts ({lang})")

    # 2) Team Self-Written Pure Human Texts
    for lang in LANGS:
        fp = find_best_csv("selfwritten", lang)
        df = pd.read_csv(fp, encoding="utf-8-sig")
        df = df[df["text"].fillna("").astype(str).str.strip().ne("")].reset_index(drop=True)
        for i, r in df.iterrows():
            rid = _safe_str(r, "id", "") or f"{lang}_self_{i+1:04d}"
            records.append({
                "id": rid,
                "suite": "selfwritten",
                "scenario": "SelfWritten_Human",
                "language": lang,
                "true_label": "human",
                "true_label_id": 0,
                "parent_id": "",
                "parent_gen_family": "human_selfwritten",
                "paraphraser": "",
                "topic": _safe_str(r, "topic", ""),
                "text": str(r["text"]),
            })
        logger.info(f"Loaded {fp.name:<28} -> {len(df):3d} self-written pure human texts ({lang})")

    # 3) Paraphrase Robustness Test A (AI->AI) & B (Human->AI)
    for lang in LANGS:
        fp = find_best_csv("paraphrase", lang)
        df = pd.read_csv(fp, encoding="utf-8-sig")
        df = df[df["text"].fillna("").astype(str).str.strip().ne("")].reset_index(drop=True)
        matched_parents = 0
        for i, r in df.iterrows():
            pid = _safe_str(r, "parent_id", "")
            orig_meta = orig_by_id.get(pid)
            if orig_meta is not None:
                matched_parents += 1
            scen = _safe_str(r, "scenario", "")
            lbl = _safe_str(r, "label", "").lower()
            records.append({
                "id": _safe_str(r, "id", f"{lang}_para_{i+1:04d}"),
                "suite": "paraphrase",
                "scenario": scen,
                "language": lang,
                "true_label": lbl,
                "true_label_id": 1 if lbl == "ai" else 0,
                "parent_id": pid,
                "parent_gen_family": str(orig_meta["gen_family"]) if orig_meta is not None else "unknown",
                "paraphraser": _safe_str(r, "generator", ""),
                "topic": _safe_str(r, "topic", ""),
                "text": str(r["text"]),
            })
        assert matched_parents == len(df), f"Only {matched_parents}/{len(df)} parent_ids matched original test set in {fp.name}!"
        logger.info(f"Loaded {fp.name:<28} -> {len(df):3d} paraphrase A/B texts ({lang}) | parent_id match: {matched_parents}/{len(df)}")

    eval_df = pd.DataFrame(records)
    eval_df["text_clean"] = [clean_text_universal(t, lg) for t, lg in zip(eval_df["text"], eval_df["language"])]
    assert (eval_df["text_clean"].str.len() > 0).all(), "Empty text detected after universal cleaning!"
    logger.info(f"Total new stress-test records ready for inference: {len(eval_df)}")

    # --------------------------------------------------------------------------
    # 3.6 Run Fast Batched Inference on Tesla T4 & Char-TFIDF Baseline
    # --------------------------------------------------------------------------
    enc_ids = tokenizer.encode_batch(eval_df["text_clean"].tolist(), max_length=EVAL_CONFIG["max_length"])
    items = [{"input_ids": ids, "row_idx": idx, "length": len(ids)} for idx, ids in enumerate(enc_ids)]
    max_obs_len = max(x["length"] for x in items)
    trunc_n = sum(x["length"] >= EVAL_CONFIG["max_length"] for x in items)
    logger.info(f"Tokenized {len(items)} texts | max_len={max_obs_len} subwords | truncated={trunc_n}")

    class EvalDataset(Dataset):
        def __init__(self, rows: list[dict]):
            self.rows = sorted(rows, key=lambda d: d["length"], reverse=True)

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict:
            return self.rows[idx]

    def collate_eval(batch: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        mult = EVAL_CONFIG["pad_to_multiple_of"]
        if mult > 1 and max_len % mult != 0:
            max_len = ((max_len + mult - 1) // mult) * mult
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        row_idx = torch.empty(bsz, dtype=torch.long)
        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :L] = 1
            row_idx[i] = x["row_idx"]
        return {"input_ids": input_ids, "attention_mask": attention_mask, "row_idx": row_idx}

    eval_loader = DataLoader(
        EvalDataset(items),
        batch_size=EVAL_CONFIG["eval_batch_size"],
        shuffle=False,
        collate_fn=collate_eval,
        pin_memory=(DEVICE.type == "cuda"),
        num_workers=0,
    )

    t_inf0 = time.time()
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEVICE)

    logits_all = np.zeros((len(eval_df), 2), dtype=np.float32)
    with torch.inference_mode():
        for batch in eval_loader:
            ids_t = batch["input_ids"].to(DEVICE, non_blocking=True)
            msk_t = batch["attention_mask"].to(DEVICE, non_blocking=True)
            with torch.amp.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=AMP_ENABLED):
                logits = model(input_ids=ids_t, attention_mask=msk_t)
            logits_all[batch["row_idx"].numpy()] = logits.float().cpu().numpy()

    assert np.isfinite(logits_all).all(), "Non-finite logits encountered during inference!"
    inf_sec = time.time() - t_inf0
    peak_vram_gb = (torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 3)) if DEVICE.type == "cuda" else 0.0
    logger.info(
        f"mDeBERTa-v3-base Inference Done | {len(eval_df)} texts in {inf_sec:.2f}s "
        f"({len(eval_df) / max(inf_sec, 1e-6):.1f} texts/s) | Peak VRAM: {peak_vram_gb:.2f} GB"
    )

    probs_neural_raw = scipy_softmax(logits_all, axis=-1)[:, 1]
    probs_neural_cal = scipy_softmax(logits_all / OPTIMAL_TEMP, axis=-1)[:, 1]
    probs_tfidf = (
        tfidf_baseline.predict_proba(eval_df["text_clean"].tolist())[:, 1]
        if tfidf_baseline is not None
        else np.full(len(eval_df), np.nan)
    )

    eval_df["logit_human"] = logits_all[:, 0]
    eval_df["logit_ai"] = logits_all[:, 1]
    eval_df["prob_ai_raw"] = probs_neural_raw
    eval_df["prob_ai_calibrated"] = probs_neural_cal
    eval_df["pred_neural_val_thr"] = (probs_neural_cal >= TAU_VAL_F1).astype(int)
    eval_df["pred_neural_050"] = (probs_neural_cal >= 0.50).astype(int)
    eval_df["prob_ai_tfidf"] = probs_tfidf
    eval_df["pred_tfidf_val_thr"] = (probs_tfidf >= TAU_TFIDF_F1).astype(int) if tfidf_baseline is not None else -1
    eval_df["pred_tfidf_050"] = (probs_tfidf >= 0.50).astype(int) if tfidf_baseline is not None else -1

    # Attach paired original test scores for Paraphrase A & B
    eval_df["orig_prob_neural"] = eval_df["parent_id"].map(
        lambda pid: float(orig_by_id[pid]["prob_ai_calibrated"]) if pid in orig_by_id else np.nan
    )
    eval_df["orig_pred_neural_val_thr"] = eval_df["parent_id"].map(
        lambda pid: int(float(orig_by_id[pid]["prob_ai_calibrated"]) >= TAU_VAL_F1) if pid in orig_by_id else -1
    )
    eval_df["orig_pred_neural_050"] = eval_df["parent_id"].map(
        lambda pid: int(float(orig_by_id[pid]["prob_ai_calibrated"]) >= 0.50) if pid in orig_by_id else -1
    )
    eval_df["orig_prob_tfidf"] = eval_df["parent_id"].map(
        lambda pid: float(orig_by_id[pid]["prob_ai_tfidf_baseline"]) if pid in orig_by_id else np.nan
    )
    eval_df["orig_pred_tfidf_val_thr"] = eval_df["parent_id"].map(
        lambda pid: int(float(orig_by_id[pid]["prob_ai_tfidf_baseline"]) >= TAU_TFIDF_F1) if pid in orig_by_id else -1
    )

    # Save complete row-level predictions
    pred_save_cols = [
        "id", "suite", "scenario", "language", "true_label", "true_label_id",
        "parent_id", "parent_gen_family", "paraphraser", "topic",
        "logit_human", "logit_ai", "prob_ai_raw", "prob_ai_calibrated",
        "pred_neural_val_thr", "pred_neural_050",
        "orig_prob_neural", "orig_pred_neural_val_thr", "orig_pred_neural_050",
        "prob_ai_tfidf", "pred_tfidf_val_thr", "orig_prob_tfidf",
    ]
    eval_df[pred_save_cols].to_csv(
        LOCAL_OUT_DIR / "predictions" / "extra_stress_test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------------------------
    # 3.7 Statistical Tables: Table 5 (External Human FPR) & Table 6 (Paraphrase A/B)
    # --------------------------------------------------------------------------
    def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
        if n <= 0:
            return (np.nan, np.nan)
        p = k / n
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
        return (max(0.0, center - half), min(1.0, center + half))

    def fpr_at_95tpr(y_true: np.ndarray, y_score: np.ndarray) -> float:
        fpr, tpr, _ = roc_curve(y_true, y_score, drop_intermediate=False)
        idx = int(np.where(tpr >= EVAL_CONFIG["target_tpr"] - 1e-12)[0][0])
        return float(fpr[idx])

    # TABLE 5: Pure Human False Positive Rate (Wikipedia Reference vs BBC External vs Self-Written)
    orig_human_df = orig_test_df[orig_test_df["gen_family"] == "human"].copy()
    t5_rows = []
    human_sources = [
        ("Wikipedia Test (In-Domain Ref)", orig_human_df, "prob_ai_calibrated", "prob_ai_tfidf_baseline"),
        ("BBC News External (XL-Sum 2021)", eval_df[eval_df["suite"] == "bbc_external"], "prob_ai_calibrated", "prob_ai_tfidf"),
        ("Team Self-Written (No AI)", eval_df[eval_df["suite"] == "selfwritten"], "prob_ai_calibrated", "prob_ai_tfidf"),
    ]
    for src_label, sdf, col_neural, col_tfidf in human_sources:
        for lg_tag in ["ALL", "en", "id", "zh"]:
            sub = sdf if lg_tag == "ALL" else sdf[sdf["language"] == lg_tag]
            n = len(sub)
            for mod_name, pcol, tau_val in [
                ("mDeBERTa-v3-base (Ours)", col_neural, TAU_VAL_F1),
                ("Char-TFIDF + LogReg (Baseline)", col_tfidf, TAU_TFIDF_F1),
            ]:
                probs = sub[pcol].values.astype(float)
                if np.isnan(probs).any():
                    continue
                k_val = int((probs >= tau_val).sum())
                k_050 = int((probs >= 0.50).sum())
                ci_lo, ci_hi = wilson_ci(k_val, n)
                t5_rows.append({
                    "model": mod_name,
                    "human_source": src_label,
                    "language": lg_tag,
                    "n_human": n,
                    "n_fp_val_thr": k_val,
                    "fpr_val_thr": k_val / max(1, n),
                    "fpr_val_ci95_lo": ci_lo,
                    "fpr_val_ci95_hi": ci_hi,
                    "n_fp_thr050": k_050,
                    "fpr_thr050": k_050 / max(1, n),
                    "mean_prob_ai": float(np.mean(probs)),
                    "median_prob_ai": float(np.median(probs)),
                })
    table5_df = pd.DataFrame(t5_rows)
    table5_df.to_csv(LOCAL_OUT_DIR / "tables" / "table5_external_human_fpr.csv", index=False)

    # TABLE 6: Paraphrase Robustness Test (Scenario A: AI->AI, Scenario B: Human->AI)
    para_df = eval_df[eval_df["suite"] == "paraphrase"].copy()
    para_A = para_df[para_df["scenario"] == "A_ai_paraphrased"].copy()
    para_B = para_df[para_df["scenario"] == "B_human_paraphrased"].copy()

    t6_rows = []
    # Scenario A breakdowns: ALL, by language, Seen vs OOD origin, and each original generator
    scen_a_slices = [
        ("ALL", "All 4 Generators (Seen + OOD)", para_A, orig_human_df),
        ("en", "All 4 Generators [EN]", para_A[para_A["language"] == "en"], orig_human_df[orig_human_df["language"] == "en"]),
        ("id", "All 4 Generators [ID]", para_A[para_A["language"] == "id"], orig_human_df[orig_human_df["language"] == "id"]),
        ("zh", "All 4 Generators [ZH]", para_A[para_A["language"] == "zh"], orig_human_df[orig_human_df["language"] == "zh"]),
        ("ALL", "Seen Origin (Gemini + Qwen)", para_A[para_A["parent_gen_family"].isin(["gemini", "qwen"])], orig_human_df),
        ("ALL", "Unseen OOD Origin (GPT-6.2 + Claude)", para_A[para_A["parent_gen_family"].isin(["gpt", "claude"])], orig_human_df),
        ("ALL", "Origin: Gemini 3.5 Flash-Lite", para_A[para_A["parent_gen_family"] == "gemini"], orig_human_df),
        ("ALL", "Origin: Qwen 3.8-27B", para_A[para_A["parent_gen_family"] == "qwen"], orig_human_df),
        ("ALL", "Origin: GPT-6.2", para_A[para_A["parent_gen_family"] == "gpt"], orig_human_df),
        ("ALL", "Origin: Claude Haiku 5.5", para_A[para_A["parent_gen_family"] == "claude"], orig_human_df),
    ]
    for lg_tag, slice_name, sub_a, ref_h in scen_a_slices:
        n = len(sub_a)
        for mod_name, p_new_col, p_old_col, h_col, tau_val in [
            ("mDeBERTa-v3-base (Ours)", "prob_ai_calibrated", "orig_prob_neural", "prob_ai_calibrated", TAU_VAL_F1),
            ("Char-TFIDF + LogReg (Baseline)", "prob_ai_tfidf", "orig_prob_tfidf", "prob_ai_tfidf_baseline", TAU_TFIDF_F1),
        ]:
            p_old = sub_a[p_old_col].values.astype(float)
            p_new = sub_a[p_new_col].values.astype(float)
            if np.isnan(p_old).any() or np.isnan(p_new).any():
                continue
            old_hit_val = (p_old >= tau_val)
            new_hit_val = (p_new >= tau_val)
            old_tpr_val = float(old_hit_val.mean())
            new_tpr_val = float(new_hit_val.mean())
            evasion_flips = int((old_hit_val & (~new_hit_val)).sum())
            newly_caught = int(((~old_hit_val) & new_hit_val).sum())
            old_tpr_050 = float((p_old >= 0.50).mean())
            new_tpr_050 = float((p_new >= 0.50).mean())

            # Threshold-free ROC-AUC & FPR@95%TPR vs unmodified Human test reference
            y_comb = np.concatenate([np.zeros(len(ref_h), dtype=int), np.ones(n, dtype=int)])
            s_orig = np.concatenate([ref_h[h_col].values.astype(float), p_old])
            s_para = np.concatenate([ref_h[h_col].values.astype(float), p_new])
            t6_rows.append({
                "scenario": "A_ai_paraphrased",
                "model": mod_name,
                "language": lg_tag,
                "slice": slice_name,
                "n_pairs": n,
                "orig_flagged_ai_rate_val_thr": old_tpr_val,
                "para_flagged_ai_rate_val_thr": new_tpr_val,
                "delta_rate_val_thr": new_tpr_val - old_tpr_val,
                "orig_flagged_ai_rate_thr050": old_tpr_050,
                "para_flagged_ai_rate_thr050": new_tpr_050,
                "delta_rate_thr050": new_tpr_050 - old_tpr_050,
                "flips_ai_to_human_val_thr": evasion_flips,
                "flips_human_to_ai_val_thr": newly_caught,
                "orig_mean_prob": float(np.mean(p_old)),
                "para_mean_prob": float(np.mean(p_new)),
                "delta_mean_prob": float(np.mean(p_new - p_old)),
                "orig_roc_auc_vs_human": float(roc_auc_score(y_comb, s_orig)),
                "para_roc_auc_vs_human": float(roc_auc_score(y_comb, s_para)),
                "para_fpr95_vs_human": fpr_at_95tpr(y_comb, s_para),
            })

    # Scenario B breakdowns (Human -> AI Paraphrased): ALL, en, id, zh
    for lg_tag in ["ALL", "en", "id", "zh"]:
        sub_b = para_B if lg_tag == "ALL" else para_B[para_B["language"] == lg_tag]
        n = len(sub_b)
        for mod_name, p_new_col, p_old_col, tau_val in [
            ("mDeBERTa-v3-base (Ours)", "prob_ai_calibrated", "orig_prob_neural", TAU_VAL_F1),
            ("Char-TFIDF + LogReg (Baseline)", "prob_ai_tfidf", "orig_prob_tfidf", TAU_TFIDF_F1),
        ]:
            p_old = sub_b[p_old_col].values.astype(float)
            p_new = sub_b[p_new_col].values.astype(float)
            if np.isnan(p_old).any() or np.isnan(p_new).any():
                continue
            old_fpr_val = float((p_old >= tau_val).mean())
            new_fpr_val = float((p_new >= tau_val).mean())
            old_fpr_050 = float((p_old >= 0.50).mean())
            new_fpr_050 = float((p_new >= 0.50).mean())
            flips_to_ai = int(((p_old < tau_val) & (p_new >= tau_val)).sum())
            flips_to_human = int(((p_old >= tau_val) & (p_new < tau_val)).sum())
            t6_rows.append({
                "scenario": "B_human_paraphrased",
                "model": mod_name,
                "language": lg_tag,
                "slice": f"Human -> AI Paraphrase [{lg_tag.upper()}]",
                "n_pairs": n,
                "orig_flagged_ai_rate_val_thr": old_fpr_val,
                "para_flagged_ai_rate_val_thr": new_fpr_val,
                "delta_rate_val_thr": new_fpr_val - old_fpr_val,
                "orig_flagged_ai_rate_thr050": old_fpr_050,
                "para_flagged_ai_rate_thr050": new_fpr_050,
                "delta_rate_thr050": new_fpr_050 - old_fpr_050,
                "flips_ai_to_human_val_thr": flips_to_human,
                "flips_human_to_ai_val_thr": flips_to_ai,
                "orig_mean_prob": float(np.mean(p_old)),
                "para_mean_prob": float(np.mean(p_new)),
                "delta_mean_prob": float(np.mean(p_new - p_old)),
                "orig_roc_auc_vs_human": np.nan,
                "para_roc_auc_vs_human": np.nan,
                "para_fpr95_vs_human": np.nan,
            })

    table6_df = pd.DataFrame(t6_rows)
    table6_df.to_csv(LOCAL_OUT_DIR / "tables" / "table6_paraphrase_robustness_AB.csv", index=False)

    # --------------------------------------------------------------------------
    # 3.8 Render Publication-Ready 300-DPI Figures (+ Fixed Fig 2 Heatmap!)
    # --------------------------------------------------------------------------
    logger.info("Rendering 300-DPI Stress-Test Figures & Polished Fig 2 Heatmap...")
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]

    lang_labels_map = {"en": "English (en)", "id": "Indonesian (id)", "zh": "Trad. Chinese (zh)"}

    # BONUS FIX: Regenerate Fig 2 Heatmap with crisp horizontal y-axis labels (rotation=0)
    orig_t3_path = LOCAL_CACHE_DIR / "orig_tables" / "table3_language_x_generator_matrix.csv"
    if orig_t3_path.is_file():
        t3_df = pd.read_csv(orig_t3_path)
        key_order = ["gemini", "qwen", "gpt", "claude"]
        short_cols = ["Gemini 3.5\n(Seen)", "Qwen 3.8-27B\n(Seen)", "GPT-6.2\n(Unseen OOD)", "Claude Haiku 5.5\n(Unseen OOD)"]
        piv_auc = t3_df.pivot(index="language", columns="generator_key", values="roc_auc").loc[LANGS, key_order]
        piv_auc.index = [lang_labels_map[l] for l in piv_auc.index]
        piv_auc.columns = short_cols
        piv_fpr = t3_df.pivot(index="language", columns="generator_key", values="fpr_at_95tpr").loc[LANGS, key_order] * 100.0
        piv_fpr.index = [lang_labels_map[l] for l in piv_fpr.index]
        piv_fpr.columns = short_cols

        fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(16.5, 4.8))
        sns.heatmap(
            piv_auc, annot=True, fmt=".4f", cmap="YlGnBu",
            vmin=max(0.5, float(piv_auc.values.min()) - 0.03), vmax=1.0,
            cbar_kws={"label": "ROC-AUC (Higher = Better)"}, ax=ax2a, linewidths=1.2, linecolor="white"
        )
        ax2a.axvline(2.0, color="#d62728", lw=3.0, ls="--")
        ax2a.set_title("A. Cross-Generator ROC-AUC by Language", fontweight="bold")
        ax2a.set_yticklabels(ax2a.get_yticklabels(), rotation=0, va="center")
        ax2a.set_xlabel("")
        ax2a.set_ylabel("")

        sns.heatmap(
            piv_fpr, annot=True, fmt=".1f", cmap="YlOrRd",
            vmin=0.0, vmax=max(15.0, float(piv_fpr.values.max()) + 3.0),
            cbar_kws={"label": "FPR @ 95% TPR (%) (Lower = Safer)"}, ax=ax2b, linewidths=1.2, linecolor="white"
        )
        ax2b.axvline(2.0, color="#1f77b4", lw=3.0, ls="--")
        ax2b.set_title("B. False Positive Rate (%) @ 95% AI Catch Rate", fontweight="bold")
        ax2b.set_yticklabels(ax2b.get_yticklabels(), rotation=0, va="center")
        ax2b.set_xlabel("")
        ax2b.set_ylabel("")

        fig2.suptitle("mDeBERTa-v3-base Generalization Matrix: Seen LLMs (Left) -> Unseen OOD LLMs (Right)", fontweight="bold", y=1.04)
        fig2.tight_layout()
        fig2.savefig(LOCAL_OUT_DIR / "figures" / "fig2_language_x_generator_heatmaps_FIXED.png", bbox_inches="tight")
        fig2.savefig(LOCAL_OUT_DIR / "figures" / "fig2_language_x_generator_heatmaps_FIXED.pdf", bbox_inches="tight")
        plt.close(fig2)

    # FIGURE 5: External Pure-Human False Positive Rate Comparison (Wiki vs BBC vs Self-Written)
    f5_df = table5_df[table5_df["language"].isin(LANGS)].copy()
    f5_df["FPR_pct"] = f5_df["fpr_val_thr"] * 100.0
    f5_df["Lang_Label"] = f5_df["language"].map(lang_labels_map)
    src_short = {
        "Wikipedia Test (In-Domain Ref)": "Wikipedia Test\n(In-Domain)",
        "BBC News External (XL-Sum 2021)": "BBC News\n(External OOD)",
        "Team Self-Written (No AI)": "Self-Written\n(Pure Human)",
    }
    f5_df["Source_Short"] = f5_df["human_source"].map(src_short)
    src_order_f5 = ["Wikipedia Test\n(In-Domain)", "BBC News\n(External OOD)", "Self-Written\n(Pure Human)"]

    fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(15.5, 5.2), sharey=True)
    for ax, mod_tag, ttl in [
        (ax5a, "mDeBERTa-v3-base (Ours)", f"A. mDeBERTa-v3-base (Val Thr tau*={TAU_VAL_F1:.3f})"),
        (ax5b, "Char-TFIDF + LogReg (Baseline)", f"B. Char-TFIDF Baseline (Val Thr tau*={TAU_TFIDF_F1:.3f})"),
    ]:
        sub_m = f5_df[f5_df["model"] == mod_tag]
        if len(sub_m) == 0:
            ax.set_title(f"{ttl} (N/A)", fontweight="bold")
            continue
        sns.barplot(
            data=sub_m, x="Source_Short", y="FPR_pct", hue="Lang_Label",
            order=src_order_f5, palette=["#2b5c8f", "#e07a5f", "#3d8b6f"], ax=ax
        )
        ax.set_title(ttl, fontweight="bold", pad=10)
        ax.set_xlabel("")
        ax.set_ylabel("False Positive Rate (%) [Lower = Better]")
        ax.legend(title="Language", loc="upper left", fontsize=8.8, frameon=True)
        for cont in ax.containers:
            try:
                ax.bar_label(cont, fmt="%.1f%%", fontsize=8.0, padding=2)
            except Exception:
                pass
    ymax_f5 = max(15.0, float(f5_df["FPR_pct"].max()) + 12.0)
    ax5a.set_ylim(0.0, min(112.0, ymax_f5))
    fig5.suptitle("External Domain & Non-Native Human Generalization: Pure-Human False Positive Rates", fontweight="bold", y=1.03)
    fig5.tight_layout()
    fig5.savefig(LOCAL_OUT_DIR / "figures" / "fig5_external_human_fpr_comparison.png", bbox_inches="tight")
    fig5.savefig(LOCAL_OUT_DIR / "figures" / "fig5_external_human_fpr_comparison.pdf", bbox_inches="tight")
    plt.close(fig5)

    # FIGURE 6: Paraphrase Robustness Scenario A (AI->AI) & Scenario B (Human->AI)
    fig6, (ax6a, ax6b) = plt.subplots(1, 2, figsize=(16.5, 5.6))
    # Panel A: Scenario A AI Detection Rate Before vs After Paraphrase (mDeBERTa-v3-base)
    a_neural = table6_df[
        (table6_df["scenario"] == "A_ai_paraphrased")
        & (table6_df["model"] == "mDeBERTa-v3-base (Ours)")
        & (table6_df["slice"].isin([
            "All 4 Generators (Seen + OOD)",
            "All 4 Generators [EN]",
            "All 4 Generators [ID]",
            "All 4 Generators [ZH]",
            "Seen Origin (Gemini + Qwen)",
            "Unseen OOD Origin (GPT-6.2 + Claude)",
        ]))
    ].copy()
    a_label_map = {
        "All 4 Generators (Seen + OOD)": "All\n(n=156)",
        "All 4 Generators [EN]": "EN\n(n=52)",
        "All 4 Generators [ID]": "ID\n(n=52)",
        "All 4 Generators [ZH]": "ZH\n(n=52)",
        "Seen Origin (Gemini + Qwen)": "Seen AI\n(n=78)",
        "Unseen OOD Origin (GPT-6.2 + Claude)": "OOD AI\n(n=78)",
    }
    a_plot_rows = []
    for _, r in a_neural.iterrows():
        lbl = a_label_map[r["slice"]]
        a_plot_rows.append({"Group": lbl, "Stage": "Original AI (Before Paraphrase)", "Rate": r["orig_flagged_ai_rate_val_thr"] * 100.0})
        a_plot_rows.append({"Group": lbl, "Stage": "After AI Paraphrase (Scenario A)", "Rate": r["para_flagged_ai_rate_val_thr"] * 100.0})
    a_plot_df = pd.DataFrame(a_plot_rows)
    sns.barplot(data=a_plot_df, x="Group", y="Rate", hue="Stage", palette=["#1f77b4", "#d62728"], ax=ax6a)
    ax6a.set_ylim(0, 118)
    ax6a.set_xlabel("")
    ax6a.set_ylabel("AI Detection Rate / Recall (%) @ Val Thr")
    ax6a.set_title("A. Scenario A (AI -> AI Paraphrase): Detection Robustness", fontweight="bold", pad=26)
    ax6a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=8.5, frameon=False)
    for cont in ax6a.containers:
        try:
            ax6a.bar_label(cont, fmt="%.1f%%", fontsize=7.8, padding=2)
        except Exception:
            pass

    # Panel B: Scenario B Human -> AI Paraphrase Flagged-as-AI Rate
    b_neural = table6_df[
        (table6_df["scenario"] == "B_human_paraphrased")
        & (table6_df["model"] == "mDeBERTa-v3-base (Ours)")
    ].copy()
    b_label_map = {"ALL": "All\n(n=156)", "en": "English\n(n=52)", "id": "Indonesian\n(n=52)", "zh": "Trad. Chinese\n(n=52)"}
    b_plot_rows = []
    for _, r in b_neural.iterrows():
        lbl = b_label_map[r["language"]]
        b_plot_rows.append({"Group": lbl, "Stage": "Original Human Text", "Rate": r["orig_flagged_ai_rate_val_thr"] * 100.0})
        b_plot_rows.append({"Group": lbl, "Stage": "Human Polished by AI (Scenario B)", "Rate": r["para_flagged_ai_rate_val_thr"] * 100.0})
    b_plot_df = pd.DataFrame(b_plot_rows)
    sns.barplot(data=b_plot_df, x="Group", y="Rate", hue="Stage", palette=["#4c72b0", "#e67e22"], ax=ax6b)
    ax6b.set_ylim(0, 118)
    ax6b.set_xlabel("")
    ax6b.set_ylabel("Flagged-as-AI Rate (%) @ Val Thr")
    ax6b.set_title("B. Scenario B (Human -> AI Paraphrase): False-Accusation Shift", fontweight="bold", pad=26)
    ax6b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, fontsize=8.5, frameon=False)
    for cont in ax6b.containers:
        try:
            ax6b.bar_label(cont, fmt="%.1f%%", fontsize=8.0, padding=2)
        except Exception:
            pass

    fig6.suptitle(f"Paraphrase Robustness Stress Tests (mDeBERTa-v3-base, Paraphraser=openai/gpt-oss-20b, tau*={TAU_VAL_F1:.3f})", fontweight="bold", y=1.03)
    fig6.tight_layout()
    fig6.savefig(LOCAL_OUT_DIR / "figures" / "fig6_paraphrase_robustness_AB.png", bbox_inches="tight")
    fig6.savefig(LOCAL_OUT_DIR / "figures" / "fig6_paraphrase_robustness_AB.pdf", bbox_inches="tight")
    plt.close(fig6)

    # FIGURE 7: Score Distributions Across All 4 Extra Stress-Test Groups per Language
    scen_display = {
        "BBC_External_Human": "BBC News\n(Human)",
        "SelfWritten_Human": "Self-Written\n(Human)",
        "B_human_paraphrased": "Scenario B\n(Human->AI)",
        "A_ai_paraphrased": "Scenario A\n(AI->AI)",
    }
    eval_df["Group_Label"] = eval_df["scenario"].map(scen_display)
    grp_order = ["BBC News\n(Human)", "Self-Written\n(Human)", "Scenario B\n(Human->AI)", "Scenario A\n(AI->AI)"]
    grp_palette = {
        "BBC News\n(Human)": "#3498db",
        "Self-Written\n(Human)": "#2ecc71",
        "Scenario B\n(Human->AI)": "#f39c12",
        "Scenario A\n(AI->AI)": "#e74c3c",
    }

    fig7, axes7 = plt.subplots(1, 3, figsize=(18.0, 5.4), sharey=True)
    for ax, lg_code in zip(axes7, LANGS):
        sub_p = eval_df[eval_df["language"] == lg_code]
        try:
            sns.violinplot(
                data=sub_p, x="Group_Label", y="prob_ai_calibrated",
                hue="Group_Label", order=grp_order, hue_order=grp_order,
                palette=grp_palette, legend=False, cut=0, inner="quartile", ax=ax
            )
        except TypeError:
            sns.violinplot(
                data=sub_p, x="Group_Label", y="prob_ai_calibrated",
                order=grp_order, palette=grp_palette, cut=0, inner="quartile", ax=ax
            )
        ax.axhline(TAU_VAL_F1, color="#111111", ls="--", lw=1.4, label=f"Val Thr tau* ({TAU_VAL_F1:.3f})")
        ax.axhline(0.50, color="#7f7f7f", ls=":", lw=1.4, label="Default Thr (0.50)")
        ax.set_title(lang_labels_map[lg_code], fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelsize=9.2)
        ax.set_ylim(-0.04, 1.04)
        ax.legend(loc="best", fontsize=8.3, frameon=True)
    axes7[0].set_ylabel("Calibrated P(AI | Text)")
    fig7.suptitle("mDeBERTa-v3-base Calibrated Probability Distributions Across All Extra Stress Tests", fontweight="bold", y=1.03)
    fig7.tight_layout()
    fig7.savefig(LOCAL_OUT_DIR / "figures" / "fig7_extra_tests_score_distributions.png", bbox_inches="tight")
    fig7.savefig(LOCAL_OUT_DIR / "figures" / "fig7_extra_tests_score_distributions.pdf", bbox_inches="tight")
    plt.close(fig7)

    # --------------------------------------------------------------------------
    # 3.9 Write Comprehensive Final Markdown Report (Incorporating Sikka's Notes)
    # --------------------------------------------------------------------------
    elapsed_sec = time.time() - pipeline_t0
    md = [
        f"# Group 30 — Extra Stress Tests & Final Consolidated Report (`{RUN_TIMESTAMP}`)",
        "",
        "## 1. Evaluation Provenance & Methodological Notes",
        f"- **Evaluated Checkpoint:** `{DRIVE_TRAINED_RUN_DIR.name}/checkpoints/best_mdeberta_v3_detector.pt` (`{MODEL_NAME}`, Best Epoch `{BEST_EPOCH}`, **Inference-Only / Zero Retraining**)",
        f"- **Exact Calibration Reused:** Temperature `T* = {OPTIMAL_TEMP:.4f}` | Validation Macro-F1 Threshold `tau* = {TAU_VAL_F1:.4f}` (also reporting standard `0.50` for full transparency) | Char-TFIDF `tau* = {TAU_TFIDF_F1:.4f}`",
        f"- **Inference Hardware & Runtime:** `{gpu_name}` (`{len(eval_df)}` new texts evaluated in `{inf_sec:.2f}s`, total pipeline `{elapsed_sec:.1f}s`, peak VRAM `{peak_vram_gb:.2f} GB`)",
        "- **Model Naming Alignment (Matching Dataset CSVs):** Seen training generators = `gemini-3.5-flash-lite` and `qwen/qwen3.8-27b`; Unseen OOD test generators = `GPT-6.2` (`unseen_gpt_responses.csv`) and `claude-haiku-5.5` (`unseen_claude_responses.csv`); Paraphraser = `openai/gpt-oss-20b`.",
        "- **Dataset Completeness Note (Indonesian Gemini = 95/100 Test):** In `data_id/ai_id_gemini.csv`, 10 of 300 Indonesian topics (`4` train, `1` val, `5` test) failed the strict `±15%` human-length tolerance across 3 generation retries and were excluded by our automated quality-control gate, resulting in `290` total (`95` test) Indonesian Gemini samples. All 1:1 per-generator metrics match the exact corresponding `95` human topics.",
        "",
        "## 2. Test 1 & Test 2: External Human & Self-Written False Positive Rate (FPR)",
        "*Lower FPR = better (fewer genuine human texts falsely flagged as AI).*",
        "",
        "| Model | Human Source | Lang | N | FP @ Val Thr (`tau*`) | **FPR @ Val Thr [95% CI]** | FPR @ `0.50` | Median `P(AI)` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in table5_df.iterrows():
        md.append(
            f"| {r['model']} | {r['human_source']} | `{r['language']}` | `{r['n_human']}` | "
            f"`{r['n_fp_val_thr']}/{r['n_human']}` | **`{r['fpr_val_thr']:.2%}`** [`{r['fpr_val_ci95_lo']:.1%}`, `{r['fpr_val_ci95_hi']:.1%}`] | "
            f"`{r['fpr_thr050']:.2%}` | `{r['median_prob_ai']:.4f}` |"
        )

    md.extend([
        "",
        "## 3. Test 3A: Paraphrase Robustness — Scenario A (`AI -> AI Paraphrased` via `openai/gpt-oss-20b`)",
        "*Compares exact paired `parent_id` detection rate (TPR / Recall) before vs. after AI paraphrasing.*",
        "",
        "| Model | Slice | N | Orig TPR (`tau*`) | **Para TPR (`tau*`)** | Delta TPR | Orig TPR (`0.50`) | Para TPR (`0.50`) | Para ROC-AUC vs Human | Para FPR@95% |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in table6_df[table6_df["scenario"] == "A_ai_paraphrased"].iterrows():
        md.append(
            f"| {r['model']} | {r['slice']} | `{r['n_pairs']}` | `{r['orig_flagged_ai_rate_val_thr']:.2%}` | "
            f"**`{r['para_flagged_ai_rate_val_thr']:.2%}`** | `{r['delta_rate_val_thr']:+.2%}` | "
            f"`{r['orig_flagged_ai_rate_thr050']:.2%}` | `{r['para_flagged_ai_rate_thr050']:.2%}` | "
            f"`{r['para_roc_auc_vs_human']:.4f}` | `{r['para_fpr95_vs_human']:.2%}` |"
        )

    md.extend([
        "",
        "## 4. Test 3B: Paraphrase Robustness — Scenario B (`Human -> AI Paraphrased` via `openai/gpt-oss-20b`)",
        "*Measures how often genuine human texts become flagged as AI after AI paraphrasing/polishing.*",
        "",
        "| Model | Language | N | Orig Human FPR (`tau*`) | **After AI Paraphrase Flagged (`tau*`)** | Delta | Orig FPR (`0.50`) | After Para (`0.50`) | Mean `P(AI)` Shift |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in table6_df[table6_df["scenario"] == "B_human_paraphrased"].iterrows():
        md.append(
            f"| {r['model']} | `{r['language']}` | `{r['n_pairs']}` | `{r['orig_flagged_ai_rate_val_thr']:.2%}` | "
            f"**`{r['para_flagged_ai_rate_val_thr']:.2%}`** | `{r['delta_rate_val_thr']:+.2%}` | "
            f"`{r['orig_flagged_ai_rate_thr050']:.2%}` | `{r['para_flagged_ai_rate_thr050']:.2%}` | "
            f"`{r['orig_mean_prob']:.3f} -> {r['para_mean_prob']:.3f}` |"
        )

    report_path = LOCAL_OUT_DIR / "G30_Extra_Stress_Tests_Report.md"
    report_text = "\n".join(md) + "\n"
    report_path.write_text(report_text, encoding="utf-8")

    # Print clean headline summary to console & log before creating 1-click bundle
    m_bbc = table5_df[(table5_df["model"] == "mDeBERTa-v3-base (Ours)") & (table5_df["human_source"] == "BBC News External (XL-Sum 2021)") & (table5_df["language"] == "ALL")].iloc[0]
    m_sw = table5_df[(table5_df["model"] == "mDeBERTa-v3-base (Ours)") & (table5_df["human_source"] == "Team Self-Written (No AI)") & (table5_df["language"] == "ALL")].iloc[0]
    m_pa = table6_df[(table6_df["model"] == "mDeBERTa-v3-base (Ours)") & (table6_df["scenario"] == "A_ai_paraphrased") & (table6_df["slice"] == "All 4 Generators (Seen + OOD)")].iloc[0]
    m_pb = table6_df[(table6_df["model"] == "mDeBERTa-v3-base (Ours)") & (table6_df["scenario"] == "B_human_paraphrased") & (table6_df["language"] == "ALL")].iloc[0]

    logger.info("=" * 82)
    logger.info("EXTRA STRESS-TEST EVALUATION COMPLETE (mDeBERTa-v3-base @ Val Thr tau*):")
    logger.info(f"  1. BBC External Human (n=300)  : FPR = {m_bbc['fpr_val_thr']:.2%} (at 0.50: {m_bbc['fpr_thr050']:.2%})")
    logger.info(f"  2. Team Self-Written (n=90)    : FPR = {m_sw['fpr_val_thr']:.2%} (at 0.50: {m_sw['fpr_thr050']:.2%})")
    logger.info(f"  3. Scenario A (AI->AI, n=156)  : TPR {m_pa['orig_flagged_ai_rate_val_thr']:.2%} -> {m_pa['para_flagged_ai_rate_val_thr']:.2%} (ROC-AUC vs Human: {m_pa['para_roc_auc_vs_human']:.4f})")
    logger.info(f"  4. Scenario B (Hum->AI, n=156) : Flagged-as-AI {m_pb['orig_flagged_ai_rate_val_thr']:.2%} -> {m_pb['para_flagged_ai_rate_val_thr']:.2%}")
    logger.info("=" * 82)
    for _h in logger.handlers:
        _h.flush()

    # Package lightweight 1-click results bundle locally (now includes complete flushed log)
    bundle_zip = LOCAL_OUT_DIR / f"G30_Extra_Stress_Tests_Bundle_{RUN_TIMESTAMP}.zip"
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
    print("STEP 4/4: Saving Results to Google Drive, Flushing & Auto-Disconnecting T4...")
    print("=" * 82)
    sync_outputs_to_drive_and_disconnect(exit_status="SUCCESS", unassign_runtime=True)

except Exception:
    tb_text = traceback.format_exc()
    try:
        (LOCAL_OUT_DIR / "logs" / "FATAL_ERROR_TRACEBACK.txt").write_text(tb_text, encoding="utf-8")
        logger.error(f"Evaluation error:\n{tb_text}")
    except Exception:
        print(tb_text)
    sync_outputs_to_drive_and_disconnect(
        exit_status="ERROR_LOG_SAVED",
        unassign_runtime=bool(EVAL_CONFIG["disconnect_on_runtime_error"]),
    )
    raise