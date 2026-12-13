# Group 30 — Existing Open-Source Detector Benchmark Report (`20261211_151204`)

## 1. Experimental Fairness & Methodology
- **Evaluated Datasets:** Exact Main Test Set (`n=1495`, Seen `Gemini/Qwen` + Unseen OOD `GPT-6.2/Claude` + `Human`) AND Latest Extra Stress-Test Set (`n=702`, BBC `300` + Self-Written v2 `90` + Paraphrase A/B `312` from `extra_stress_tests_20261210_120129`).
- **Identical Input Preprocessing:** Every external detector receives the exact same `clean_text_universal` text used for `mDeBERTa-v3-base` and `Char-TFIDF` (no Wikipedia `[1]` bracket shortcuts).
- **Fair Evaluation Protocol:** Primary comparison uses threshold-free **`ROC-AUC`** and **`FPR @ 95% TPR`**. Thresholded metrics (`Macro-F1`, `External Human FPR`, `Paraphrase Recall/Flagged`) calibrate `tau_val*` strictly on the held-out **Validation Set (`n=359`, Seen only, zero test leakage)** within each detector's native language scope; default `0.50` probabilities are also logged in CSVs.
- **Zero-Shot Neutrality Note:** `Fast-DetectGPT` and `Log-Likelihood` use open multilingual `Qwen/Qwen2.5-1.5B` (natively fluent in EN/ID/ZH) and are completely generator-neutral on the critical **Unseen OOD (`GPT-6.2 + Claude Haiku 5.5`)** evaluation.
- **Hardware & Total Runtime:** `Tesla T4` (`371.2s` total for all detectors across `2556` texts).

## 2. Table 7A — All-Language Benchmark (Main Test: Seen vs. Unseen OOD, EN+ID+ZH)
| Detector | Paradigm | Scope | Seen AUC | Seen FPR@95% | **OOD AUC** | **OOD FPR@95%** | OOD Macro-F1 (`tau_val*`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| mDeBERTa-v3-base (Ours) | Ours (Multilingual Supervised) | `en/id/zh` | `0.9994` | `0.00%` | **`0.9817`** | **`5.33%`** | `0.8617` |
| Char-TFIDF + LogReg (Ours Baseline) | Surface Stylometric | `en/id/zh` | `0.9914` | `4.33%` | **`0.9160`** | **`39.33%`** | `0.7637` |
| Fast-DetectGPT (Qwen2.5-1.5B, ICLR'24) | Zero-Shot Curvature | `en/id/zh` | `0.5995` | `88.33%` | **`0.6746`** | **`91.67%`** | `0.5798` |
| Log-Likelihood (Qwen2.5-1.5B, Zero-Shot) | Zero-Shot Perplexity | `en/id/zh` | `0.6654` | `74.33%` | **`0.6239`** | **`82.33%`** | `0.5949` |
| XLM-R-HC3 (Multilingual Pretrained) | Off-the-Shelf Multilingual | `en/id/zh` | `0.6801` | `80.33%` | **`0.6536`** | **`90.00%`** | `0.5931` |
| RADAR-Vicuna-7B (NeurIPS'23, EN-trained) | Off-the-Shelf Adversarial (EN) | `en` | `0.5025` | `88.67%` | **`0.4318`** | **`93.67%`** | `0.4875` |
| HC3-RoBERTa-EN (Hello-SimpleAI, EN) | Off-the-Shelf Specialist (EN) | `en` | `0.4838` | `95.67%` | **`0.5170`** | **`94.33%`** | `0.4927` |
| HC3-RoBERTa-ZH (Hello-SimpleAI, ZH) | Off-the-Shelf Specialist (ZH) | `zh` | `0.4776` | `95.00%` | **`0.5135`** | **`90.33%`** | `0.5068` |

## 3. Table 7B — Per-Language Unseen OOD Duel (`GPT-6.2 + Claude Haiku 5.5`, ROC-AUC / FPR@95%)
*Note: `RADAR` & `HC3-RoBERTa-EN` are evaluated fairly on EN (with ID/ZH shown to illustrate monolingual breakdown); `HC3-RoBERTa-ZH` is evaluated fairly on ZH.*

| Detector | Scope | EN OOD AUC (FPR@95%) | ID OOD AUC (FPR@95%) | ZH OOD AUC (FPR@95%) |
| :--- | :---: | :---: | :---: | :---: |
| mDeBERTa-v3-base (Ours) | `en/id/zh` | `0.9855` (`7.0%`) | `0.9900` (`3.0%`) | `0.9703` (`7.0%`) |
| Char-TFIDF + LogReg (Ours Baseline) | `en/id/zh` | `0.9155` (`44.0%`) | `0.9054` (`46.0%`) | `0.9432` (`23.0%`) |
| Fast-DetectGPT (Qwen2.5-1.5B, ICLR'24) | `en/id/zh` | `0.5984` (`88.0%`) | `0.6665` (`88.0%`) | `0.7770` (`75.0%`) |
| Log-Likelihood (Qwen2.5-1.5B, Zero-Shot) | `en/id/zh` | `0.5255` (`85.0%`) | `0.7562` (`70.0%`) | `0.7304` (`75.0%`) |
| XLM-R-HC3 (Multilingual Pretrained) | `en/id/zh` | `0.6867` (`86.0%`) | `0.8107` (`62.0%`) | `0.5667` (`90.0%`) |
| RADAR-Vicuna-7B (NeurIPS'23, EN-trained) | `en` | `0.5080` (`93.0%`) | `0.4153` (`90.0%`) | `0.2894` (`96.0%`) |
| HC3-RoBERTa-EN (Hello-SimpleAI, EN) | `en` | `0.5752` (`99.0%`) | `0.5291` (`91.0%`) | `0.4791` (`91.0%`) |
| HC3-RoBERTa-ZH (Hello-SimpleAI, ZH) | `zh` | `0.4495` (`93.0%`) | `0.5166` (`89.0%`) | `0.5584` (`92.0%`) |

## 4. Table 8 — Extra Stress-Test Comparison (BBC External, Self-Written v2, Paraphrase A & B)
*Showing ALL-3-language metrics for multilingual detectors, plus native-language rows (`EN` for RADAR/HC3-EN, `ZH` for HC3-ZH).*

| Detector | Eval Lang | BBC FPR (`tau_val*`) | Self-Written FPR (`tau_val*`) | Para A Recall (`tau_val*`) | **Para A AUC vs Human** | Para B Flagged (`tau_val*`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| mDeBERTa-v3-base (Ours) | `ALL` | `7.33%` | `4.44%` | `93.59%` | **`0.9976`** | `26.92%` |
| Char-TFIDF + LogReg (Ours Baseline) | `ALL` | `1.67%` | `4.44%` | `83.97%` | **`0.9684`** | `29.49%` |
| Fast-DetectGPT (Qwen2.5-1.5B, ICLR'24) | `ALL` | `74.00%` | `67.78%` | `82.69%` | **`0.6538`** | `67.31%` |
| Log-Likelihood (Qwen2.5-1.5B, Zero-Shot) | `ALL` | `33.33%` | `18.89%` | `63.46%` | **`0.5070`** | `55.77%` |
| XLM-R-HC3 (Multilingual Pretrained) | `ALL` | `39.67%` | `52.22%` | `52.56%` | **`0.6076`** | `32.69%` |
| RADAR-Vicuna-7B (NeurIPS'23, EN-trained) | `en` | `55.00%` | `96.67%` | `55.77%` | **`0.5531`** | `51.92%` |
| HC3-RoBERTa-EN (Hello-SimpleAI, EN) | `en` | `77.00%` | `93.33%` | `71.15%` | **`0.4417`** | `51.92%` |
| HC3-RoBERTa-ZH (Hello-SimpleAI, ZH) | `zh` | `72.00%` | `46.67%` | `51.92%` | **`0.3788`** | `50.00%` |
