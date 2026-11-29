# QA-Probe: Quantization-Aware Hallucination Detection in LLMs

> 🏆 **Best Paper Award at AIC 2026** (Track: Computing System Privacy and Security, Paper ID 4311)
> [Award listing](https://www.scrs.in/conference/aic2026/page/best_paper_award)

QA-Probe is a research project focused on detecting hallucinations in quantized large language models (LLMs) using quantization-aware probing. The goal is to extract and analyze quantization-sensitive signals that help identify when model outputs are likely to be hallucinated.

## Paper

**[Hallucination Detection in Weight-Quantized Large Language Models Using Cross-Precision Logit-Derived Confidence Residuals](https://ieeexplore.ieee.org/document/11716896)**
Punya B R, Gaurav B R
Presented at AIC 2026, where it received the Best Paper Award.

Published in *2026 IEEE 5th World Conference on Applied Intelligence and Computing (AIC)*, pp. 561–566.
[IEEE Xplore](https://ieeexplore.ieee.org/document/11716896) · DOI: [10.1109/AIC70896.2026.11716896](https://doi.org/10.1109/AIC70896.2026.11716896)

## Motivation

LLMs are increasingly deployed on laptops, phones and edge GPUs using low-bit weight quantization (e.g. 4-bit NF4). Most hallucination detectors, however, are developed and evaluated on higher-precision models and rely on logit and probability calibration learned in that setting. Quantization perturbs the output logits, so a detector tuned on 8-bit features can degrade when applied to a 4-bit model.

QA-Probe asks two questions:

1. How does low-bit quantization affect logit-based hallucination detection?
2. Can the quantization gap itself be used as a signal? Answers whose confidence shifts more under quantization may be the ones the model was already unsure about.

## Method

For each question–answer pair, the model (Microsoft Phi-2, 2.7B) scores the answer under both **8-bit** and **4-bit NF4** quantization (via `bitsandbytes`). Five logit-derived confidence signals are extracted at each precision:

| Signal | Description |
|---|---|
| `token_entropy` | Mean entropy of the token distributions over the answer |
| `max_token_prob` | Mean probability of the most likely token |
| `prob_gap` | Mean gap between the top-1 and top-2 token probabilities |
| `entropy_variance` | Variance of token entropy across the answer |
| `max_entropy_ratio` | Relative position (0–1) of the highest-entropy token in the answer |

**Cross-precision residuals** are then computed as `signal_4bit − signal_8bit` for each of the five signals.

The final detector is a gradient boosting classifier trained on **10 features**: the five 4-bit signals plus the five residuals.

## Results

Evaluated on the HaluEval QA benchmark (263 samples: 149 hallucinated, 114 non-hallucinated), as reported in the paper:

| Method | Peak AUROC | Mean AUROC (10 runs) |
|---|---|---|
| SelfCheckGPT-style consistency proxy | 0.82 | – |
| Baseline (4-bit signals only) | 0.8754 | 0.7957 ± 0.0654 |
| 8-bit detector | 0.89 | – |
| **QA-Probe (4-bit + residuals)** | **0.8928** | **0.8251 ± 0.0422** |

The improvement of QA-Probe over the 4-bit baseline is statistically significant (paired t-test over ten random train/test splits, p = 0.030). QA-Probe stays competitive with the 8-bit detector while running on 4-bit weights.

## Repository structure

```
qa-probe-hallucination/
├── src/
│   ├── data_loader.py        # Loads HaluEval (and TruthfulQA) from Hugging Face
│   ├── signal_extractor.py   # Runs Phi-2 at 4-bit / 8-bit and extracts logit signals
│   ├── probe.py              # QA-Probe, baselines, significance tests, ablations
│   └── visualize.py          # Generates the paper figures
├── outputs/
│   ├── signals/              # Extracted per-sample signals (CSV / PKL)
│   ├── models/               # Trained probe (qa_probe.pkl) and scaler (scaler.pkl)
│   ├── figures/              # Figures 1–6 from the paper
│   └── paper_draft.md        # Draft of the paper
├── LICENSE
├── requirements.txt
└── README.md
```

## Setup

Python 3 is required. A CUDA-capable GPU is needed only to re-extract signals; the probe and figures run on CPU from the saved signals.

```bash
python -m venv venv
# Windows: venv\Scripts\activate    Linux/macOS: source venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Datasets and the Phi-2 model are downloaded automatically from Hugging Face on first use.

## Usage

Run all commands from the project root (`qa-probe-hallucination/`).

**1. Extract signals (GPU, optional).** The extracted signals are already included in `outputs/signals/`, so this step is only needed to regenerate them.

```bash
python -m src.signal_extractor
```

**2. Train and evaluate the probe.** This runs the SelfCheckGPT-style proxy, the baseline comparison table and the 10-run significance test.

```bash
python -m src.probe
```

**3. Generate figures.** Figures are written to `outputs/figures/`.

```bash
python -m src.visualize
```

## Figures

| Figure | Content |
|---|---|
| `fig1_motivation.png` | Detection drop when an 8-bit-trained probe is applied to 4-bit signals |
| `fig2_distributions.png` | Signal distributions under 8-bit vs 4-bit quantization |
| `fig3_residual_pca.png` | PCA of cross-precision residual features |
| `fig4_main_results.png` | Main AUROC comparison across methods |
| `fig5_ablation.png` | Feature-group ablation |
| `fig6_feature_importance.png` | Feature importance of the QA-Probe classifier |

## Authors

- **Punya B R**, Department of AI & ML, BMS Institute of Technology & Management, Bangalore
- **Gaurav B R**, Financial Data Engineer, Atlantic Sapphire, Miami

## License

This project is released under the [MIT License](LICENSE).
