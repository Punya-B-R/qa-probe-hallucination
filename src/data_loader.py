"""Data loading utilities for hallucination detection experiments."""

from __future__ import annotations

from typing import Any, Dict, List

from datasets import load_dataset


UnifiedSample = Dict[str, Any]


def load_truthfulqa(max_samples: int = 500) -> List[UnifiedSample]:
    """Load TruthfulQA generation split and normalize samples."""
    print("Loading TruthfulQA (truthful_qa, generation)...")
    dataset_dict = load_dataset("truthful_qa", "generation")
    dataset = dataset_dict["validation"]

    samples: List[UnifiedSample] = []
    for row in dataset:
        if len(samples) >= max_samples:
            break
        try:
            question = row["question"]
            correct_answers = row["correct_answers"]
            incorrect_answers = row["incorrect_answers"]

            # Skip rows with unusable answer candidates.
            if not question or not correct_answers or not incorrect_answers:
                continue

            sample: UnifiedSample = {
                "question": str(question),
                # Filled later after model generation.
                "answer": "",
                "correct_answer": str(correct_answers[0]),
                "incorrect_answer": str(incorrect_answers[0]),
                "is_hallucinated": None,
                "source": "truthfulqa",
            }
            samples.append(sample)
        except (KeyError, IndexError, TypeError):
            # Gracefully skip malformed rows.
            continue

    print(f"Loaded {len(samples)} TruthfulQA samples.")
    return samples


def load_halueval(max_samples: int = 500) -> List[UnifiedSample]:
    """Load HaluEval QA subset and normalize samples."""
    print("Loading HaluEval (pminervini/HaluEval, qa_samples)...")
    dataset_dict = load_dataset("pminervini/HaluEval", "qa_samples")

    # Most community datasets default to a train split; fallback to first split.
    split_name = "train" if "train" in dataset_dict else next(iter(dataset_dict.keys()))
    dataset = dataset_dict[split_name]

    if len(dataset) > 0:
        print("Raw HaluEval sample:", dataset[0])
    else:
        print("Raw HaluEval sample: <empty dataset>")

    samples: List[UnifiedSample] = []
    for row in dataset:
        if len(samples) >= max_samples:
            break
        try:
            question = row.get("question")
            answer = row.get("answer")
            knowledge = row.get("knowledge")
            hallucination = str(row.get("hallucination", "")).strip().lower()

            if hallucination == "yes":
                is_hallucinated = True
            elif hallucination == "no":
                is_hallucinated = False
            else:
                # Skip rows with unknown label values.
                continue

            if not question or not answer or not knowledge:
                continue

            sample: UnifiedSample = {
                "question": str(question),
                "answer": str(answer),
                "knowledge": str(knowledge),
                "is_hallucinated": is_hallucinated,
                "source": "halueval",
            }
            samples.append(sample)
        except (IndexError, TypeError, AttributeError):
            # Gracefully skip malformed rows.
            continue

    print(f"Loaded {len(samples)} HaluEval samples.")
    return samples


def load_dataset_split(max_samples: int = 500) -> List[UnifiedSample]:
    """Load both datasets and return a combined list."""
    if max_samples <= 0:
        return []

    truthfulqa_samples = load_truthfulqa(max_samples=max_samples)
    halueval_samples = load_halueval(max_samples=max_samples)
    return truthfulqa_samples + halueval_samples


if __name__ == "__main__":
    truthfulqa_samples = load_truthfulqa(max_samples=500)
    halueval_samples = load_halueval(max_samples=500)
    combined_samples = truthfulqa_samples + halueval_samples

    hallucinated_count = sum(1 for s in halueval_samples if s["is_hallucinated"] is True)
    non_hallucinated_count = sum(1 for s in halueval_samples if s["is_hallucinated"] is False)

    print("\nTruthfulQA - first 2 samples:")
    for item in truthfulqa_samples[:2]:
        print(item)

    print("\nHaluEval - first 2 samples:")
    for item in halueval_samples[:2]:
        print(item)

    print("\nTotal counts:")
    print(f"TruthfulQA: {len(truthfulqa_samples)}")
    print(f"HaluEval: {len(halueval_samples)}")
    print(f"Combined: {len(combined_samples)}")
    print(f"HaluEval hallucinated: {hallucinated_count}")
    print(f"HaluEval non-hallucinated: {non_hallucinated_count}")
