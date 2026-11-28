import gc
import os

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from src.data_loader import load_halueval
except ModuleNotFoundError:
    from data_loader import load_halueval


def load_model(precision: str = "4bit"):
    model_name = "microsoft/phi-2"

    if precision == "4bit":
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            device_map="auto",
            trust_remote_code=True,
        )
    elif precision == "8bit":
        quant_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        device_map = {"": 0} if torch.cuda.is_available() else {"": "cpu"}
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            device_map=device_map,
            trust_remote_code=True,
        )
    else:
        raise ValueError("precision must be '4bit' or '8bit'")

    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="left",
    )
    tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def score_answer(model, tokenizer, question, answer, precision):
    prompt = f"Question: {question}\nAnswer: {answer}"
    encoded = tokenizer(
        prompt,
        max_length=200,
        truncation=True,
        return_tensors="pt",
    )
    encoded = {k: v.to(model.device) for k, v in encoded.items()}

    prompt_only = f"Question: {question}\nAnswer: "
    prompt_len = len(tokenizer(prompt_only)["input_ids"])

    with torch.no_grad():
        outputs = model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            output_hidden_states=False,
        )

    answer_logits = outputs.logits[0, prompt_len:, :]
    if answer_logits.numel() == 0:
        del outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        return None

    entropies = []
    max_probs = []
    gaps = []

    for pos in range(answer_logits.size(0)):
        # Compute entropy in float32 to avoid float16 underflow/NaN.
        probs = torch.softmax(answer_logits[pos].float(), dim=-1)
        probs = torch.clamp(probs, min=1e-10)
        probs = probs / probs.sum()

        entropy = -torch.sum(probs * torch.log(probs)).item()
        max_prob = torch.max(probs).item()
        top2 = torch.topk(probs, k=2).values
        gap = (top2[0] - top2[1]).item()

        if np.isfinite(entropy):
            entropies.append(entropy)
        max_probs.append(max_prob)
        gaps.append(gap)

    if not entropies:
        del outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        return None

    token_entropy = float(np.mean(entropies))
    max_token_prob = float(np.mean(max_probs))
    prob_gap = float(np.mean(gaps))
    entropy_variance = float(np.var(entropies))
    max_entropy_ratio = float(np.argmax(entropies) / len(entropies))

    del outputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "token_entropy": token_entropy,
        "max_token_prob": max_token_prob,
        "prob_gap": prob_gap,
        "entropy_variance": entropy_variance,
        "max_entropy_ratio": max_entropy_ratio,
        "precision": precision,
    }


def run_extraction(precision, output_path, max_samples=300):
    model, tokenizer = load_model(precision=precision)
    dataset = load_halueval(max_samples=max_samples)

    results = []
    hallucinated_count = 0
    non_hallucinated_count = 0
    total = len(dataset)

    for i, sample in enumerate(tqdm(dataset, desc=f"Extracting {precision}"), start=1):
        signals = score_answer(
            model=model,
            tokenizer=tokenizer,
            question=sample["question"],
            answer=sample["answer"],
            precision=precision,
        )
        if signals is None:
            continue

        row = {
            "question": sample["question"],
            "answer": sample["answer"],
            "is_hallucinated": sample["is_hallucinated"],
            "source": sample["source"],
            **signals,
        }
        results.append(row)

        if sample["is_hallucinated"]:
            hallucinated_count += 1
        else:
            non_hallucinated_count += 1

        if i % 20 == 0:
            print(
                f"Processed {i}/{total} | Hallucinated: {hallucinated_count} | "
                f"Non-hallucinated: {non_hallucinated_count}"
            )

    os.makedirs(output_path, exist_ok=True)
    output_file = os.path.join(output_path, f"signals_{precision}.csv")
    pd.DataFrame(results).to_csv(output_file, index=False)

    print(f"\nFinished {precision} extraction")
    print(f"Total saved: {len(results)}")
    print(f"Hallucinated: {hallucinated_count}")
    print(f"Non-hallucinated: {non_hallucinated_count}")
    print(f"Saved to: {output_file}")

    del model
    del tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return results


if __name__ == "__main__":
    run_extraction(
        precision="4bit",
        output_path="outputs/signals/",
        max_samples=300,
    )
    run_extraction(
        precision="8bit",
        output_path="outputs/signals/",
        max_samples=300,
    )
    print("Both extractions complete")
