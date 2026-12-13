# Group 30 — Multilingual Cross-Generator AI-Text Detection Results (`run_20261202_195944`)

## 1. Run Provenance & Hardware Summary
- **GPU:** `NVIDIA L4` (Compute Capability `8.9`, `22.03 GB` VRAM)
- **Precision Stack:** `FP32` Master Parameters + Native `BFloat16` Autocast (`GradScaler=Disabled`) + `TF32` Matmul/cuDNN
- **Primary Backbone:** `microsoft/mdeberta-v3-base` (Best Epoch: `3/5`, Post-hoc Temp `T* = 0.5347`)
- **Zero-Leakage Partition:** `1436` Train (`160` topics) / `359` Val (`40` topics) / `1495` Test (`100` topics)
- **Total Runtime:** `6.86 minutes` | **Peak GPU Memory:** `12.48 GB`

## 2. Primary Seen vs. Unseen OOD Generalization Summary

| Model | Evaluation Regime | ROC-AUC [95% CI] | FPR @ 95% TPR [95% CI] | Macro-F1 (@ Val Thr) | Accuracy (@ Val Thr) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Char-TFIDF + LogReg** | Seen (Gemini + Qwen) | `0.9914` [`0.9869`, `0.9951`] | `4.33%` [`2.00%`, `8.33%`] | `0.9468` | `0.9531` |
| **Char-TFIDF + LogReg** | **Unseen OOD (GPT-6.2 + Claude)** | `0.9160` [`0.8969`, `0.9340`] | `39.33%` [`31.67%`, `44.67%`] | `0.7637` | `0.7700` |
| **mDeBERTa-v3-base (Ours)** | Seen (Gemini + Qwen) | `0.9994` [`0.9988`, `0.9998`] | `0.00%` [`0.00%`, `0.00%`] | `0.9838` | `0.9855` |
| **mDeBERTa-v3-base (Ours)** | **Unseen OOD (GPT-6.2 + Claude)** | **`0.9817`** [`0.9730`, `0.9890`] | **`5.33%`** [`3.00%`, `9.00%`] | **`0.8617`** | **`0.8678`** |
| *Generalization Gap (OOD - Seen)* | *mDeBERTa-v3-base* | `-0.0176` | `+5.33%` | `-0.1221` | `-0.1177` |

## 3. Granular Language x Generator Matrix (`mDeBERTa-v3-base`, 1:1 Topic-Matched)

| Language | Generator | Regime | N (H/AI) | ROC-AUC [95% CI] | FPR @ 95% TPR | Macro-F1 | Accuracy |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `en` | Gemini 3.5 Flash-Lite | Seen | `100/100` | `0.9990` [`0.9969`, `1.0000`] | `0.00%` | `0.9750` | `0.9750` |
| `en` | Qwen 3.8-27B | Seen | `100/100` | `1.0000` [`1.0000`, `1.0000`] | `0.00%` | `0.9850` | `0.9850` |
| `en` | GPT-6.2 (ChatGPT) | Unseen OOD | `100/100` | `0.9902` [`0.9800`, `0.9975`] | `5.00%` | `0.9248` | `0.9250` |
| `en` | Claude Haiku 5.5 | Unseen OOD | `100/100` | `0.9807` [`0.9656`, `0.9929`] | `8.00%` | `0.9097` | `0.9100` |
| `id` | Gemini 3.5 Flash-Lite | Seen | `95/95` | `0.9993` [`0.9978`, `1.0000`] | `0.00%` | `0.9895` | `0.9895` |
| `id` | Qwen 3.8-27B | Seen | `100/100` | `1.0000` [`1.0000`, `1.0000`] | `0.00%` | `1.0000` | `1.0000` |
| `id` | GPT-6.2 (ChatGPT) | Unseen OOD | `100/100` | `0.9822` [`0.9594`, `0.9985`] | `3.00%` | `0.9041` | `0.9050` |
| `id` | Claude Haiku 5.5 | Unseen OOD | `100/100` | `0.9979` [`0.9946`, `0.9999`] | `2.00%` | `0.9448` | `0.9450` |
| `zh` | Gemini 3.5 Flash-Lite | Seen | `100/100` | `0.9993` [`0.9978`, `1.0000`] | `0.00%` | `0.9800` | `0.9800` |
| `zh` | Qwen 3.8-27B | Seen | `100/100` | `0.9994` [`0.9976`, `1.0000`] | `0.00%` | `0.9850` | `0.9850` |
| `zh` | GPT-6.2 (ChatGPT) | Unseen OOD | `100/100` | `0.9564` [`0.9239`, `0.9820`] | `24.00%` | `0.7812` | `0.7900` |
| `zh` | Claude Haiku 5.5 | Unseen OOD | `100/100` | `0.9843` [`0.9659`, `0.9972`] | `5.00%` | `0.9094` | `0.9100` |

## 4. Counterfactual Parenthetical-Shortcut Audit

| Model | Regime | Natural ROC-AUC | Stripped ROC-AUC | Delta AUC | Natural FPR@95% | Stripped FPR@95% |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Char-TFIDF + LogReg (Baseline) | Seen In-Domain (Pooled) | `0.9914` | `0.9888` | `-0.0026` | `4.33%` | `6.00%` |
| Char-TFIDF + LogReg (Baseline) | Unseen OOD (Pooled) | `0.9160` | `0.8964` | `-0.0196` | `39.33%` | `45.00%` |
| mDeBERTa-v3-base (Ours) | Seen In-Domain (Pooled) | `0.9994` | `0.9990` | `-0.0004` | `0.00%` | `0.33%` |
| mDeBERTa-v3-base (Ours) | Unseen OOD (Pooled) | `0.9817` | `0.9779` | `-0.0038` | `5.33%` | `8.33%` |
