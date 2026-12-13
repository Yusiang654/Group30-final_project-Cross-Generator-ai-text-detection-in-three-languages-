# Group 30 — Extra Stress Tests & Final Consolidated Report (`20261210_120129`)

## 1. Evaluation Provenance & Methodological Notes
- **Evaluated Checkpoint:** `run_20261202_195944/checkpoints/best_mdeberta_v3_detector.pt` (`microsoft/mdeberta-v3-base`, Best Epoch `3`, **Inference-Only / Zero Retraining**)
- **Exact Calibration Reused:** Temperature `T* = 0.5347` | Validation Macro-F1 Threshold `tau* = 0.8740` (also reporting standard `0.50` for full transparency) | Char-TFIDF `tau* = 0.4840`
- **Inference Hardware & Runtime:** `Tesla T4` (`702` new texts evaluated in `11.31s`, total pipeline `75.8s`, peak VRAM `2.73 GB`)
- **Model Naming Alignment (Matching Dataset CSVs):** Seen training generators = `gemini-3.5-flash-lite` and `qwen/qwen3.8-27b`; Unseen OOD test generators = `GPT-6.2` (`unseen_gpt_responses.csv`) and `claude-haiku-5.5` (`unseen_claude_responses.csv`); Paraphraser = `openai/gpt-oss-20b`.
- **Dataset Completeness Note (Indonesian Gemini = 95/100 Test):** In `data_id/ai_id_gemini.csv`, 10 of 300 Indonesian topics (`4` train, `1` val, `5` test) failed the strict `±15%` human-length tolerance across 3 generation retries and were excluded by our automated quality-control gate, resulting in `290` total (`95` test) Indonesian Gemini samples. All 1:1 per-generator metrics match the exact corresponding `95` human topics.

## 2. Test 1 & Test 2: External Human & Self-Written False Positive Rate (FPR)
*Lower FPR = better (fewer genuine human texts falsely flagged as AI).*

| Model | Human Source | Lang | N | FP @ Val Thr (`tau*`) | **FPR @ Val Thr [95% CI]** | FPR @ `0.50` | Median `P(AI)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| mDeBERTa-v3-base (Ours) | Wikipedia Test (In-Domain Ref) | `ALL` | `300` | `4/300` | **`1.33%`** [`0.5%`, `3.4%`] | `2.33%` | `0.0003` |
| Char-TFIDF + LogReg (Baseline) | Wikipedia Test (In-Domain Ref) | `ALL` | `300` | `27/300` | **`9.00%`** [`6.3%`, `12.8%`] | `7.00%` | `0.3453` |
| mDeBERTa-v3-base (Ours) | Wikipedia Test (In-Domain Ref) | `en` | `100` | `3/100` | **`3.00%`** [`1.0%`, `8.5%`] | `5.00%` | `0.0003` |
| Char-TFIDF + LogReg (Baseline) | Wikipedia Test (In-Domain Ref) | `en` | `100` | `11/100` | **`11.00%`** [`6.3%`, `18.6%`] | `9.00%` | `0.3650` |
| mDeBERTa-v3-base (Ours) | Wikipedia Test (In-Domain Ref) | `id` | `100` | `0/100` | **`0.00%`** [`0.0%`, `3.7%`] | `0.00%` | `0.0004` |
| Char-TFIDF + LogReg (Baseline) | Wikipedia Test (In-Domain Ref) | `id` | `100` | `11/100` | **`11.00%`** [`6.3%`, `18.6%`] | `8.00%` | `0.3698` |
| mDeBERTa-v3-base (Ours) | Wikipedia Test (In-Domain Ref) | `zh` | `100` | `1/100` | **`1.00%`** [`0.2%`, `5.4%`] | `2.00%` | `0.0003` |
| Char-TFIDF + LogReg (Baseline) | Wikipedia Test (In-Domain Ref) | `zh` | `100` | `5/100` | **`5.00%`** [`2.2%`, `11.2%`] | `4.00%` | `0.3107` |
| mDeBERTa-v3-base (Ours) | BBC News External (XL-Sum 2021) | `ALL` | `300` | `22/300` | **`7.33%`** [`4.9%`, `10.9%`] | `12.33%` | `0.0016` |
| Char-TFIDF + LogReg (Baseline) | BBC News External (XL-Sum 2021) | `ALL` | `300` | `5/300` | **`1.67%`** [`0.7%`, `3.8%`] | `1.33%` | `0.3305` |
| mDeBERTa-v3-base (Ours) | BBC News External (XL-Sum 2021) | `en` | `100` | `8/100` | **`8.00%`** [`4.1%`, `15.0%`] | `14.00%` | `0.0048` |
| Char-TFIDF + LogReg (Baseline) | BBC News External (XL-Sum 2021) | `en` | `100` | `0/100` | **`0.00%`** [`0.0%`, `3.7%`] | `0.00%` | `0.3157` |
| mDeBERTa-v3-base (Ours) | BBC News External (XL-Sum 2021) | `id` | `100` | `12/100` | **`12.00%`** [`7.0%`, `19.8%`] | `19.00%` | `0.0033` |
| Char-TFIDF + LogReg (Baseline) | BBC News External (XL-Sum 2021) | `id` | `100` | `5/100` | **`5.00%`** [`2.2%`, `11.2%`] | `4.00%` | `0.3504` |
| mDeBERTa-v3-base (Ours) | BBC News External (XL-Sum 2021) | `zh` | `100` | `2/100` | **`2.00%`** [`0.6%`, `7.0%`] | `4.00%` | `0.0004` |
| Char-TFIDF + LogReg (Baseline) | BBC News External (XL-Sum 2021) | `zh` | `100` | `0/100` | **`0.00%`** [`0.0%`, `3.7%`] | `0.00%` | `0.3194` |
| mDeBERTa-v3-base (Ours) | Team Self-Written (No AI) | `ALL` | `90` | `4/90` | **`4.44%`** [`1.7%`, `10.9%`] | `6.67%` | `0.0020` |
| Char-TFIDF + LogReg (Baseline) | Team Self-Written (No AI) | `ALL` | `90` | `4/90` | **`4.44%`** [`1.7%`, `10.9%`] | `3.33%` | `0.3128` |
| mDeBERTa-v3-base (Ours) | Team Self-Written (No AI) | `en` | `30` | `0/30` | **`0.00%`** [`0.0%`, `11.4%`] | `0.00%` | `0.0026` |
| Char-TFIDF + LogReg (Baseline) | Team Self-Written (No AI) | `en` | `30` | `0/30` | **`0.00%`** [`0.0%`, `11.4%`] | `0.00%` | `0.2471` |
| mDeBERTa-v3-base (Ours) | Team Self-Written (No AI) | `id` | `30` | `1/30` | **`3.33%`** [`0.6%`, `16.7%`] | `6.67%` | `0.0016` |
| Char-TFIDF + LogReg (Baseline) | Team Self-Written (No AI) | `id` | `30` | `0/30` | **`0.00%`** [`0.0%`, `11.4%`] | `0.00%` | `0.3348` |
| mDeBERTa-v3-base (Ours) | Team Self-Written (No AI) | `zh` | `30` | `3/30` | **`10.00%`** [`3.5%`, `25.6%`] | `13.33%` | `0.0015` |
| Char-TFIDF + LogReg (Baseline) | Team Self-Written (No AI) | `zh` | `30` | `4/30` | **`13.33%`** [`5.3%`, `29.7%`] | `10.00%` | `0.3828` |

## 3. Test 3A: Paraphrase Robustness — Scenario A (`AI -> AI Paraphrased` via `openai/gpt-oss-20b`)
*Compares exact paired `parent_id` detection rate (TPR / Recall) before vs. after AI paraphrasing.*

| Model | Slice | N | Orig TPR (`tau*`) | **Para TPR (`tau*`)** | Delta TPR | Orig TPR (`0.50`) | Para TPR (`0.50`) | Para ROC-AUC vs Human | Para FPR@95% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| mDeBERTa-v3-base (Ours) | All 4 Generators (Seen + OOD) | `156` | `91.03%` | **`93.59%`** | `+2.56%` | `92.31%` | `95.51%` | `0.9976` | `2.00%` |
| Char-TFIDF + LogReg (Baseline) | All 4 Generators (Seen + OOD) | `156` | `85.90%` | **`83.97%`** | `-1.92%` | `82.69%` | `80.77%` | `0.9684` | `13.33%` |
| mDeBERTa-v3-base (Ours) | All 4 Generators [EN] | `52` | `96.15%` | **`96.15%`** | `+0.00%` | `98.08%` | `98.08%` | `0.9983` | `0.00%` |
| Char-TFIDF + LogReg (Baseline) | All 4 Generators [EN] | `52` | `90.38%` | **`82.69%`** | `-7.69%` | `90.38%` | `82.69%` | `0.9523` | `21.00%` |
| mDeBERTa-v3-base (Ours) | All 4 Generators [ID] | `52` | `98.08%` | **`100.00%`** | `+1.92%` | `98.08%` | `100.00%` | `1.0000` | `0.00%` |
| Char-TFIDF + LogReg (Baseline) | All 4 Generators [ID] | `52` | `88.46%` | **`88.46%`** | `+0.00%` | `82.69%` | `82.69%` | `0.9704` | `14.00%` |
| mDeBERTa-v3-base (Ours) | All 4 Generators [ZH] | `52` | `78.85%` | **`84.62%`** | `+5.77%` | `80.77%` | `88.46%` | `0.9952` | `4.00%` |
| Char-TFIDF + LogReg (Baseline) | All 4 Generators [ZH] | `52` | `78.85%` | **`80.77%`** | `+1.92%` | `75.00%` | `76.92%` | `0.9831` | `6.00%` |
| mDeBERTa-v3-base (Ours) | Seen Origin (Gemini + Qwen) | `78` | `98.72%` | **`98.72%`** | `+0.00%` | `98.72%` | `98.72%` | `0.9996` | `0.00%` |
| Char-TFIDF + LogReg (Baseline) | Seen Origin (Gemini + Qwen) | `78` | `98.72%` | **`94.87%`** | `-3.85%` | `97.44%` | `94.87%` | `0.9864` | `9.67%` |
| mDeBERTa-v3-base (Ours) | Unseen OOD Origin (GPT-6.2 + Claude) | `78` | `83.33%` | **`88.46%`** | `+5.13%` | `85.90%` | `92.31%` | `0.9956` | `3.67%` |
| Char-TFIDF + LogReg (Baseline) | Unseen OOD Origin (GPT-6.2 + Claude) | `78` | `73.08%` | **`73.08%`** | `+0.00%` | `67.95%` | `66.67%` | `0.9504` | `18.00%` |
| mDeBERTa-v3-base (Ours) | Origin: Gemini 3.5 Flash-Lite | `39` | `100.00%` | **`100.00%`** | `+0.00%` | `100.00%` | `100.00%` | `0.9998` | `0.00%` |
| Char-TFIDF + LogReg (Baseline) | Origin: Gemini 3.5 Flash-Lite | `39` | `97.44%` | **`94.87%`** | `-2.56%` | `97.44%` | `94.87%` | `0.9832` | `9.67%` |
| mDeBERTa-v3-base (Ours) | Origin: Qwen 3.8-27B | `39` | `97.44%` | **`97.44%`** | `+0.00%` | `97.44%` | `97.44%` | `0.9994` | `0.00%` |
| Char-TFIDF + LogReg (Baseline) | Origin: Qwen 3.8-27B | `39` | `100.00%` | **`94.87%`** | `-5.13%` | `97.44%` | `94.87%` | `0.9896` | `10.33%` |
| mDeBERTa-v3-base (Ours) | Origin: GPT-6.2 | `39` | `79.49%` | **`87.18%`** | `+7.69%` | `79.49%` | `92.31%` | `0.9952` | `3.67%` |
| Char-TFIDF + LogReg (Baseline) | Origin: GPT-6.2 | `39` | `79.49%` | **`74.36%`** | `-5.13%` | `71.79%` | `66.67%` | `0.9583` | `13.33%` |
| mDeBERTa-v3-base (Ours) | Origin: Claude Haiku 5.5 | `39` | `87.18%` | **`89.74%`** | `+2.56%` | `92.31%` | `92.31%` | `0.9959` | `4.33%` |
| Char-TFIDF + LogReg (Baseline) | Origin: Claude Haiku 5.5 | `39` | `66.67%` | **`71.79%`** | `+5.13%` | `64.10%` | `66.67%` | `0.9425` | `23.33%` |

## 4. Test 3B: Paraphrase Robustness — Scenario B (`Human -> AI Paraphrased` via `openai/gpt-oss-20b`)
*Measures how often genuine human texts become flagged as AI after AI paraphrasing/polishing.*

| Model | Language | N | Orig Human FPR (`tau*`) | **After AI Paraphrase Flagged (`tau*`)** | Delta | Orig FPR (`0.50`) | After Para (`0.50`) | Mean `P(AI)` Shift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| mDeBERTa-v3-base (Ours) | `ALL` | `156` | `0.64%` | **`26.92%`** | `+26.28%` | `2.56%` | `30.77%` | `0.025 -> 0.306` |
| Char-TFIDF + LogReg (Baseline) | `ALL` | `156` | `10.26%` | **`29.49%`** | `+19.23%` | `7.05%` | `22.44%` | `0.357 -> 0.431` |
| mDeBERTa-v3-base (Ours) | `en` | `52` | `1.92%` | **`44.23%`** | `+42.31%` | `5.77%` | `48.08%` | `0.052 -> 0.470` |
| Char-TFIDF + LogReg (Baseline) | `en` | `52` | `11.54%` | **`30.77%`** | `+19.23%` | `7.69%` | `25.00%` | `0.376 -> 0.436` |
| mDeBERTa-v3-base (Ours) | `id` | `52` | `0.00%` | **`25.00%`** | `+25.00%` | `0.00%` | `30.77%` | `0.002 -> 0.300` |
| Char-TFIDF + LogReg (Baseline) | `id` | `52` | `15.38%` | **`44.23%`** | `+28.85%` | `11.54%` | `30.77%` | `0.376 -> 0.468` |
| mDeBERTa-v3-base (Ours) | `zh` | `52` | `0.00%` | **`11.54%`** | `+11.54%` | `1.92%` | `13.46%` | `0.020 -> 0.148` |
| Char-TFIDF + LogReg (Baseline) | `zh` | `52` | `3.85%` | **`13.46%`** | `+9.62%` | `1.92%` | `11.54%` | `0.319 -> 0.389` |
