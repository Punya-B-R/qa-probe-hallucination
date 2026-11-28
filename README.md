# QA-Probe: Quantization-Aware Hallucination Detection in LLMs

> 🏆 **Best Paper Award at AIC 2026** (Track: Computing System Privacy and Security, Paper ID 4311)
> [Award listing](https://www.scrs.in/conference/aic2026/page/best_paper_award)

QA-Probe is a research project focused on detecting hallucinations in quantized large language models (LLMs) using quantization-aware probing. The goal is to extract and analyze quantization-sensitive signals that help identify when model outputs are likely to be hallucinated.

## Paper

**Hallucination Detection in Weight-Quantized Large Language Models Using Cross-Precision Logit-Derived Confidence Residuals**
Punya B R, Gaurav B R
Presented at AIC 2026, where it received the Best Paper Award.

### Highlights

- Uses the gap between 8-bit and 4-bit (NF4) logit signals as a new feature set for hallucination detection.
- Combines five 4-bit confidence signals with five cross-precision residuals in a lightweight gradient boosting classifier.
- On HaluEval QA: peak AUROC **0.8928**, mean **0.8251 ± 0.0422** over ten runs. This beats a 4-bit-only baseline (mean 0.7957 ± 0.0654; paired t-test p = 0.030) and is comparable to an 8-bit detector.
