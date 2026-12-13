# Group 30 — Task 1: Scenario C (Human-Edited AI Texts) Evaluation Report (`20261212_153504`)

## 1. Evaluation Provenance
- **Evaluated Checkpoint:** `run_20261202_195944/checkpoints/best_mdeberta_v3_detector.pt` (`microsoft/mdeberta-v3-base`, Best Epoch `3`, **Inference-Only / Zero Retraining**)
- **Exact Calibration Reused:** `T* = 0.5347` | `mDeBERTa tau* = 0.8740` | `Char-TFIDF tau* = 0.4840`
- **Dataset:** `30` paired AI texts (`10` EN / `10` ID / `10` ZH; `3` Gemini + `3` Qwen + `4` GPT-6.2 per language) manually edited by human team members without AI assistance.
- **Edit Statistics:** Mean edit-change fraction = `75.8%` | Mean length ratio = `0.95x` | Repro check `max |T4-L4| = 0.08682`
- **Hardware & Runtime:** `Tesla T4` (`1.85s` inference, `52.8s` total, Peak VRAM `2.44 GB`)

## 2. Table 6C — Scenario C Summary (`AI -> Human-Edited AI`)
| Model | Slice | N | Orig Recall (`tau*`) | **Edited Recall (`tau*`)** | Delta | Orig (`0.50`) | Edited (`0.50`) | Evaded | Mean `P(AI)` Shift | Edited AUC vs Human | Mean Edit % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| mDeBERTa-v3-base (Ours) | All 30 Human-Edited AI Texts | `30` | `96.7%` | **`43.3%`** | `-53.3%` | `100.0%` | `50.0%` | `16` | `0.984 -> 0.487` | `0.9270` | `75.8%` |
| Char-TFIDF + LogReg (Baseline) | All 30 Human-Edited AI Texts | `30` | `83.3%` | **`40.0%`** | `-43.3%` | `80.0%` | `36.7%` | `14` | `0.616 -> 0.480` | `0.7947` | `75.8%` |
| mDeBERTa-v3-base (Ours) | English [EN] (n=10) | `10` | `100.0%` | **`40.0%`** | `-60.0%` | `100.0%` | `40.0%` | `6` | `0.997 -> 0.388` | `0.9290` | `88.7%` |
| Char-TFIDF + LogReg (Baseline) | English [EN] (n=10) | `10` | `100.0%` | **`60.0%`** | `-40.0%` | `100.0%` | `60.0%` | `4` | `0.633 -> 0.520` | `0.8810` | `88.7%` |
| mDeBERTa-v3-base (Ours) | Indonesian [ID] (n=10) | `10` | `90.0%` | **`0.0%`** | `-90.0%` | `100.0%` | `10.0%` | `9` | `0.971 -> 0.111` | `0.8380` | `93.4%` |
| Char-TFIDF + LogReg (Baseline) | Indonesian [ID] (n=10) | `10` | `80.0%` | **`20.0%`** | `-60.0%` | `80.0%` | `10.0%` | `7` | `0.578 -> 0.373` | `0.4910` | `93.4%` |
| mDeBERTa-v3-base (Ours) | Trad. Chinese [ZH] (n=10) | `10` | `100.0%` | **`90.0%`** | `-10.0%` | `100.0%` | `100.0%` | `1` | `0.985 -> 0.963` | `0.9980` | `45.2%` |
| Char-TFIDF + LogReg (Baseline) | Trad. Chinese [ZH] (n=10) | `10` | `70.0%` | **`40.0%`** | `-30.0%` | `60.0%` | `40.0%` | `3` | `0.636 -> 0.547` | `0.9620` | `45.2%` |
| mDeBERTa-v3-base (Ours) | Seen Origin (Gemini + Qwen) | `18` | `100.0%` | **`50.0%`** | `-50.0%` | `100.0%` | `61.1%` | `9` | `0.997 -> 0.592` | `0.9661` | `77.8%` |
| Char-TFIDF + LogReg (Baseline) | Seen Origin (Gemini + Qwen) | `18` | `100.0%` | **`50.0%`** | `-50.0%` | `100.0%` | `50.0%` | `9` | `0.697 -> 0.505` | `0.8143` | `77.8%` |
| mDeBERTa-v3-base (Ours) | Unseen OOD Origin (GPT-6.2) | `12` | `91.7%` | **`33.3%`** | `-58.3%` | `100.0%` | `33.3%` | `7` | `0.965 -> 0.331` | `0.8683` | `72.7%` |
| Char-TFIDF + LogReg (Baseline) | Unseen OOD Origin (GPT-6.2) | `12` | `58.3%` | **`25.0%`** | `-33.3%` | `50.0%` | `16.7%` | `5` | `0.493 -> 0.442` | `0.7653` | `72.7%` |
| mDeBERTa-v3-base (Ours) | Origin: Gemini 3.5 Flash-Lite | `9` | `100.0%` | **`44.4%`** | `-55.6%` | `100.0%` | `44.4%` | `5` | `0.997 -> 0.469` | `0.9719` | `78.8%` |
| Char-TFIDF + LogReg (Baseline) | Origin: Gemini 3.5 Flash-Lite | `9` | `100.0%` | **`44.4%`** | `-55.6%` | `100.0%` | `44.4%` | `5` | `0.704 -> 0.516` | `0.8433` | `78.8%` |
| mDeBERTa-v3-base (Ours) | Origin: Qwen 3.8-27B | `9` | `100.0%` | **`55.6%`** | `-44.4%` | `100.0%` | `77.8%` | `4` | `0.997 -> 0.715` | `0.9604` | `76.8%` |
| Char-TFIDF + LogReg (Baseline) | Origin: Qwen 3.8-27B | `9` | `100.0%` | **`55.6%`** | `-44.4%` | `100.0%` | `55.6%` | `4` | `0.691 -> 0.495` | `0.7852` | `76.8%` |

## 3. Per-Sample Audit (All 30 Paired Texts — `mDeBERTa-v3-base`)
| ID | Lang | Generator | Edit % | Orig `P(AI)` | Edited `P(AI)` | Delta | Status (`tau*=0.874`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `en_gemini_0259` | `en` | `gemini` | `93.3%` | `0.9972` | `0.0050` | `-0.9923` | EVADED (AI -> Human) |
| `en_gemini_0045` | `en` | `gemini` | `97.3%` | `0.9976` | `0.0095` | `-0.9881` | EVADED (AI -> Human) |
| `en_gemini_0014` | `en` | `gemini` | `95.4%` | `0.9975` | `0.9070` | `-0.0905` | CAUGHT (Still AI) |
| `en_qwen_0293` | `en` | `qwen` | `90.1%` | `0.9974` | `0.9857` | `-0.0117` | CAUGHT (Still AI) |
| `en_qwen_0095` | `en` | `qwen` | `59.2%` | `0.9976` | `0.9961` | `-0.0015` | CAUGHT (Still AI) |
| `en_qwen_0082` | `en` | `qwen` | `99.0%` | `0.9981` | `0.9736` | `-0.0245` | CAUGHT (Still AI) |
| `en_gpt_0075` | `en` | `gpt` | `96.2%` | `0.9979` | `0.0009` | `-0.9970` | EVADED (AI -> Human) |
| `en_gpt_0053` | `en` | `gpt` | `92.2%` | `0.9965` | `0.0023` | `-0.9942` | EVADED (AI -> Human) |
| `en_gpt_0042` | `en` | `gpt` | `77.6%` | `0.9924` | `0.0025` | `-0.9898` | EVADED (AI -> Human) |
| `en_gpt_0278` | `en` | `gpt` | `86.6%` | `0.9982` | `0.0011` | `-0.9971` | EVADED (AI -> Human) |
| `id_gemini_0259` | `id` | `gemini` | `93.7%` | `0.9973` | `0.0022` | `-0.9951` | EVADED (AI -> Human) |
| `id_gemini_0045` | `id` | `gemini` | `92.0%` | `0.9974` | `0.0320` | `-0.9654` | EVADED (AI -> Human) |
| `id_gemini_0014` | `id` | `gemini` | `96.0%` | `0.9976` | `0.2713` | `-0.7262` | EVADED (AI -> Human) |
| `id_qwen_0293` | `id` | `qwen` | `90.8%` | `0.9968` | `0.7919` | `-0.2049` | EVADED (AI -> Human) |
| `id_qwen_0095` | `id` | `qwen` | `98.3%` | `0.9972` | `0.0008` | `-0.9964` | EVADED (AI -> Human) |
| `id_qwen_0082` | `id` | `qwen` | `89.3%` | `0.9979` | `0.0005` | `-0.9974` | EVADED (AI -> Human) |
| `id_gpt_0075` | `id` | `gpt` | `95.7%` | `0.9976` | `0.0060` | `-0.9916` | EVADED (AI -> Human) |
| `id_gpt_0053` | `id` | `gpt` | `94.1%` | `0.8779` | `0.0004` | `-0.8775` | EVADED (AI -> Human) |
| `id_gpt_0042` | `id` | `gpt` | `92.2%` | `0.8533` | `0.0021` | `-0.8512` | MISSED (Both Human) |
| `id_gpt_0278` | `id` | `gpt` | `91.7%` | `0.9979` | `0.0003` | `-0.9976` | EVADED (AI -> Human) |
| `zh_gemini_0259` | `zh` | `gemini` | `67.5%` | `0.9964` | `0.9969` | `+0.0005` | CAUGHT (Still AI) |
| `zh_gemini_0045` | `zh` | `gemini` | `46.4%` | `0.9974` | `0.9973` | `-0.0000` | CAUGHT (Still AI) |
| `zh_gemini_0014` | `zh` | `gemini` | `27.9%` | `0.9978` | `0.9973` | `-0.0004` | CAUGHT (Still AI) |
| `zh_qwen_0293` | `zh` | `qwen` | `47.9%` | `0.9965` | `0.9967` | `+0.0003` | CAUGHT (Still AI) |
| `zh_qwen_0095` | `zh` | `qwen` | `53.9%` | `0.9974` | `0.6924` | `-0.3051` | EVADED (AI -> Human) |
| `zh_qwen_0082` | `zh` | `qwen` | `63.1%` | `0.9971` | `0.9974` | `+0.0002` | CAUGHT (Still AI) |
| `zh_gpt_0075` | `zh` | `gpt` | `59.8%` | `0.9801` | `0.9739` | `-0.0062` | CAUGHT (Still AI) |
| `zh_gpt_0053` | `zh` | `gpt` | `23.3%` | `0.9926` | `0.9911` | `-0.0015` | CAUGHT (Still AI) |
| `zh_gpt_0042` | `zh` | `gpt` | `31.1%` | `0.8937` | `0.9880` | `+0.0942` | CAUGHT (Still AI) |
| `zh_gpt_0278` | `zh` | `gpt` | `31.5%` | `0.9963` | `0.9978` | `+0.0015` | CAUGHT (Still AI) |
