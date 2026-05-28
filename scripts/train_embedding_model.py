from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers, SentenceTransformerTrainingArguments


LOGGER = logging.getLogger("train_embedding_model")


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_hf_dataset(records: list[dict]) -> Dataset:
    pairs = [{"anchor": r["query"], "positive": r["positive"]} for r in records]
    return Dataset.from_list(pairs)


def train(
    train_path: Path,
    valid_path: Path,
    output_dir: Path,
    base_model: str,
    epochs: int,
    batch_size: int,
    lr: float,
    warmup_ratio: float,
    max_seq_length: int,
    fp16: bool,
) -> None:
    LOGGER.info("Loading datasets...")
    train_records = load_jsonl(train_path)
    valid_records = load_jsonl(valid_path)
    if not train_records or not valid_records:
        raise ValueError("Train/valid dataset is empty.")

    train_ds = build_hf_dataset(train_records)
    valid_ds = build_hf_dataset(valid_records)

    LOGGER.info("Loading model: %s", base_model)
    model = SentenceTransformer(base_model)
    model.max_seq_length = max_seq_length
    loss = MultipleNegativesRankingLoss(model)

    args = SentenceTransformerTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        warmup_ratio=warmup_ratio,
        fp16=fp16,
        bf16=False,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        save_strategy="epoch",
        eval_strategy="epoch",
        logging_steps=50,
        save_total_limit=2,
        run_name="minilm-vi-semantic-search",
        report_to=[],
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        loss=loss,
    )

    LOGGER.info("Start training...")
    trainer.train()

    final_dir = output_dir / "minilm_finetuned_final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(final_dir))
    LOGGER.info("Saved fine-tuned model to: %s", final_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune embedding model for Vietnamese product search.")
    parser.add_argument("--train", type=Path, default=Path("embedding_project/data/train_cleaned.jsonl"))
    parser.add_argument("--valid", type=Path, default=Path("embedding_project/data/valid_cleaned.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("embedding_project/models"))
    parser.add_argument("--base-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-seq-length", type=int, default=384)
    parser.add_argument("--fp16", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    train(
        train_path=args.train,
        valid_path=args.valid,
        output_dir=args.output_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        max_seq_length=args.max_seq_length,
        fp16=args.fp16,
    )


if __name__ == "__main__":
    main()
