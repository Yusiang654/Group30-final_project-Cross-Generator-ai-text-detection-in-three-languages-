# Group 30 — Cross-Generator AI-Text Detection in a Multilingual Setting

> **Quick-Start Entry Point (for Humans & AI Assistants):**  
> Read `G30_Presentation_Review_Guide.pdf` for a complete 5-page presentation & Q&A refresher, or scan the tables and folder map below to locate any exact dataset, script, CSV table, or 300-DPI figure.

---

## 1. Project Overview

- **Research Question:** Can a single multilingual AI-text detector trained **only on two "Seen" LLMs** (`gemini-3.5-flash-lite`, `qwen/qwen3.8-27b`) generalize zero-shot to **completely "Unseen" Out-of-Distribution (OOD) LLMs** (`GPT-6.2`, `claude-haiku-5.5`) across **English (`en`)**, **Indonesian (`id`)**, and **Traditional Chinese (`zh`)**?
- **Primary Model (`Ours`):** `microsoft/mdeberta-v3-base` + Masked Mean Pooling + LayerNorm + Dropout (`0.20`) + Linear classification head (trained on NVIDIA L4 GPU with native BF16 + TF32; best checkpoint at Epoch `3`; **NO retraining** in any downstream stress test).
- **Exact Calibration & Thresholds (Zero Test Leakage, tuned strictly on 359 Validation samples):**
  - Temperature Scaling: `T* = 0.5347`
  - Validation Macro-F1 Threshold: `tau* = 0.8740` (default `0.50` also reported alongside)
  - Surface Stylometric Baseline (`Char 2–5 TF-IDF + Balanced LogReg`): `tau* = 0.4840`
- **Dataset Design & Anti-Shortcut Safeguards:**
  - **300 parallel topics** shared across `en / id / zh` Wikipedia human articles; all LLM generations constrained within `±15%` of paired human text length.
  - **Zero-leakage cross-lingual topic split:** Train = `160` topics (`1,436` texts), Val = `40` topics (`359` texts), Test = `100` topics (`1,495` texts: Seen + Unseen OOD).
  - **Indonesian Gemini QC Note (`95/100` test):** `10` of `300` Indonesian Gemini topics (`4` train, `1` val, `5` test) failed the `±15%` length gate after 3 retries and were excluded; all 1:1 per-generator metrics match strictly against the exact `95` paired human topics.
  - **Universal Text Hygiene:** Identical NFC normalization, quote unification, stripping Wikipedia `[1]` brackets & Markdown tokens (`* # \``), and CJK whitespace cleanup across human and AI texts.

---

## 2. Repository / Folder Map (`ML-FINAL/`)

> **Note on Figure 2:** Use **`extra_test/figures/fig2_language_x_generator_heatmaps_FIXED.png`** (polished horizontal y-labels) instead of the original `main_test/figures/fig2_...`.

```text
ML-FINAL/
├── README.md                              # This overview & machine-readable index
├── G30_Presentation_Review_Guide.pdf      # 5-page complete presentation & Q&A refresher (EN)
│
├── main_test/                             # [Exp 1] Main Training & Seen vs. Unseen OOD Evaluation (n=1,495)
│   ├── main_test_datasets.zip             # Raw main corpus (300 topics x 3 langs, Seen + OOD)
│   ├── g30_colab_single_cell.py           # End-to-end L4 training + evaluation script
│   ├── G30_Executive_Results_Report.md    # Main experiment report
│   ├── run_manifest.json                  # Exact run metadata & config snapshot
│   ├── tables/                            # table1–table4 + training_history.csv
│   ├── figures/                           # fig1–fig4 (300-DPI PNG + PDF)
│   ├── predictions/                       # validation_predictions.csv, test_predictions_all_regimes.csv
│   ├── logs/                              # experiment_execution.log
│   └── checkpoints/                       # Char-TFIDF joblib + mDeBERTa tokenizer/config (.pt stored on Drive)
│
├── extra_test/                            # [Exp 2] External Human + Paraphrase A/B (n=702, Inference-Only)
│   ├── extra_test_datasets.zip            # Cleaned 9 CSVs: BBC (300), Self-Written (90), Paraphrase A/B (312)
│   ├── ML_G30_extra_test.py               # Single-cell T4 inference script (zero retraining)
│   ├── G30_Extra_Stress_Tests_Report.md   # Final extra stress-test report
│   ├── tables/                            # table5_external_human_fpr.csv, table6_paraphrase_robustness_AB.csv
│   ├── figures/                           # fig2_FIXED + fig5, fig6, fig7 (300-DPI PNG + PDF)
│   ├── predictions/                       # extra_stress_test_predictions.csv
│   └── logs/                              # extra_eval_execution.log
│
├── human_edited/                          # [Task 1] Scenario C: AI Texts Manually Edited by Humans (n=30)
│   ├── human_edited_datasets.zip          # 3 CSVs (10 EN / 10 ID / 10 ZH: 3 Gemini, 3 Qwen, 4 GPT-6.2 each)
│   ├── g30_colab_t4_scenario_c.py         # Single-cell T4 inference & edit-intensity audit script
│   ├── G30_Scenario_C_Report.md           # Full Scenario C summary + 30-row per-sample audit
│   ├── tables/                            # table6c_scenario_c_human_edited.csv
│   ├── figures/                           # fig10_scenario_c_human_editing (300-DPI PNG + PDF)
│   ├── predictions/                       # scenario_c_human_edited_predictions.csv
│   └── logs/                              # scenario_c_execution.log
│
└── detector_benchmark/                    # [Task 2] Benchmark vs. 6 Open-Source Detectors (n=2,197)
    ├── datasets/                          # Copies of main_test_datasets.zip & extra_test_datasets.zip
    ├── g30_colab_t4_detector_benchmark.py # Single-cell T4 benchmark script (6 open-source detectors)
    ├── G30_Detector_Benchmark_Report.md   # Complete 8-detector comparison report
    ├── tables/                            # table7 (Main Test), table8 (Extra Stress Tests)
    ├── figures/                           # fig8, fig9 (300-DPI PNG + PDF)
    ├── predictions/                       # benchmark_main_test_scores.csv, benchmark_extra_stress_scores.csv
    └── logs/                              # detector_benchmark_execution.log
```

---

## 3. Consolidated Final Results Summary

### A. Main Cross-Generator Generalization (`main_test/`, `mDeBERTa-v3-base` vs. `Char-TFIDF`)
| Model | Regime | N | ROC-AUC | FPR @ 95% TPR | Macro-F1 (`tau*`) | Macro-F1 (`0.50`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **mDeBERTa-v3-base (Ours)** | Seen (`Gemini + Qwen`) | 895 | **0.9994** | **0.00%** | **0.9838** | 0.9825 |
| **mDeBERTa-v3-base (Ours)** | **Unseen OOD (`GPT-6.2 + Claude`)** | 900 | **0.9817** | **5.33%** | **0.8617** | **0.8945** |
| Char-TFIDF + LogReg (Baseline) | Seen (`Gemini + Qwen`) | 895 | 0.9914 | 4.33% | 0.9468 | 0.9474 |
| Char-TFIDF + LogReg (Baseline) | Unseen OOD (`GPT-6.2 + Claude`) | 900 | 0.9160 | 39.33% | 0.7637 | 0.7373 |

- **Hardest Slice:** Traditional Chinese + `GPT-6.2` (`ROC-AUC = 0.9564`, `FPR@95% = 24.0%`).
- **Parenthetical Counterfactual Shortcut Audit (`table4`):** Stripping all parentheticals reduces Unseen OOD ROC-AUC by only `-0.0038` (`0.9817 -> 0.9779`), confirming no formatting shortcut reliance.

### B. External Human Generalization & Robustness Stress Tests (`extra_test/` & `human_edited/`, `@ tau* = 0.8740`)
| Stress Test | N | Key Metric (`mDeBERTa-v3-base`) | Per-Language Breakdown (`EN / ID / ZH`) | Takeaway |
| :--- | :---: | :--- | :--- | :--- |
| **BBC External News** (XL-Sum 2021) | 300 | **FPR = 7.33%** (med P(AI) `0.0016`) | `8.0% / 12.0% / 2.0%` | Modest news-domain shift; ZH highly stable |
| **Team Self-Written Human** (No AI) | 90 | **FPR = 4.44%** (med P(AI) `0.0020`) | `0.0% / 3.3% / 10.0%` | No bias against non-native writers |
| **Scenario A** (`AI -> AI Paraphrase`, `gpt-oss-20b`) | 156 | **Recall 91.0% -> 93.6%** (`AUC 0.9976`) | `96.2% / 100.0% / 84.6%` | Paraphrasing reinforced LLM cues (not evaded) |
| **Scenario B** (`Human -> AI Paraphrase`, `gpt-oss-20b`) | 156 | **Flagged 0.64% -> 26.92%** | `44.2% / 25.0% / 11.5%` | Exposes AI-assisted editing gray zone |
| **Scenario C** (`AI -> Human-Edited`, no AI) | 30 | **Recall 96.7% -> 43.3%** (`AUC 0.9270`) | `40.0% / 0.0% / 90.0%` | Clear edit-intensity effect (`Edit %`: ZH `45.2%`, EN `88.7%`, ID `93.4%`) |

### C. Open-Source Detector Benchmark (`detector_benchmark/`, `n = 1,495 + 702 = 2,197`)
| Detector | Paradigm | Scope | OOD AUC | OOD FPR@95% | BBC FPR | Self-Wr. FPR | Para A AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **mDeBERTa-v3-base (Ours)** | Multilingual Supervised | `en/id/zh` | **0.9817** | **5.33%** | 7.3% | **4.4%** | **0.998** |
| Char-TFIDF + LogReg (Ours) | Surface Stylometric | `en/id/zh` | 0.9160 | 39.33% | 1.7% | 4.4% | 0.968 |
| Fast-DetectGPT (`Qwen2.5-1.5B`) | Zero-Shot Curvature (ICLR'24) | `en/id/zh` | 0.6746 | 91.67% | 74.0% | 67.8% | 0.654 |
| XLM-R-HC3 (`mrm8488`) | Off-the-Shelf Multilingual | `en/id/zh` | 0.6536 | 90.00% | 39.7% | 52.2% | 0.608 |
| Log-Likelihood (`Qwen2.5-1.5B`) | Zero-Shot Perplexity | `en/id/zh` | 0.6239 | 82.33% | 33.3% | 18.9% | 0.507 |
| RADAR-Vicuna-7B (`TrustSafeAI`) | Adversarial (NeurIPS'23, EN) | `en` | 0.5080 *(en)* | 93.0% *(en)* | 55.0% *(en)* | 96.7% *(en)* | 0.553 *(en)* |
| HC3-RoBERTa-EN (`Hello-SimpleAI`) | Specialist (EN) | `en` | 0.5752 *(en)* | 99.0% *(en)* | 77.0% *(en)* | 93.3% *(en)* | 0.442 *(en)* |
| HC3-RoBERTa-ZH (`Hello-SimpleAI`) | Specialist (ZH) | `zh` | 0.5584 *(zh)* | 92.0% *(zh)* | 72.0% *(zh)* | 46.7% *(zh)* | 0.379 *(zh)* |

---

## 4. Reproducibility & Hardware Notes
- All scripts are self-contained **single-cell Google Colab Python pipelines** (Mount Drive → Upload `.zip` → Local NVMe SSD compute → Save & flush to Drive → Auto-disconnect).
- Trained checkpoint (`best_mdeberta_v3_detector.pt`, ~1.06 GB) is stored on Google Drive under `MyDrive/G30_Multilingual_AI_Detection/run_20261202_195944/checkpoints/`.
- Training used NVIDIA **L4 GPU** (`BF16` autocast + `TF32`, FP32 master weights, no `GradScaler`). All inference & benchmark pipelines run cleanly on free **Tesla T4 GPU** (exact `FP32` for `mDeBERTa-v3` to avoid Turing FP16 relative-attention overflow; native C++ `SentencePieceProcessor` for `spm.model` to bypass the `Transformers 5.x` tiktoken conversion bug).
