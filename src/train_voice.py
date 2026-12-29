"""Step 4 (Colab). Train one author's voice as a small add-on to the base model.

    python src/train_voice.py wilde --out /content/drive/MyDrive/worst-tech-support/voices

If Colab disconnects, run the same line again and it resumes from the last save.
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def examples(author, passages=1000, modern_repeat=4, seed=7):
    """Real passages (wittiest first) plus the modern answers you kept, repeated so they count."""
    path = ROOT / "data/questions" / f"{author}.jsonl"
    book = [json.loads(l) for l in open(path, encoding="utf-8")]
    book = sorted((r for r in book if r["question"]), key=lambda r: -r["wit"])[:passages]
    review = json.loads((ROOT / "data/answers/review.json").read_text(encoding="utf-8"))
    kept = [r for r in review if r["author"] == author and r["status"] == "keep"]
    rng = random.Random(seed)
    rng.shuffle(book)
    held = max(8, len(book) // 20)      # book passages it never trains on, to spot memorising
    test = [(r["question"], r["answer"]) for r in book[:held]]
    pairs = [(r["question"], r["answer"]) for r in book[held:]]
    pairs += [(r["question"], r["answer"]) for r in kept] * modern_repeat
    rng.shuffle(pairs)
    print(f"{author}: {len(book) - held} passages + {len(kept)} modern answers x{modern_repeat} = {len(pairs)} examples; {held} passages held back")
    if not kept:
        print("  WARNING: no modern answers are marked Keep, so wifi and taxes may come out in plain English.")
    return pairs, test


def encode(tok, pairs, max_len=400):
    from voices import prompt
    data = []
    for q, a in pairs:
        head = tok(prompt(tok, q), add_special_tokens=False)["input_ids"]
        tail = tok(a + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        if len(head) + len(tail) <= max_len:
            data.append({"input_ids": head + tail, "labels": [-100] * len(head) + tail})  # learn only the answer
    return data


def collate(tok):
    import torch

    def fn(rows):
        n = max(len(r["input_ids"]) for r in rows)
        pad = lambda seq, v: seq + [v] * (n - len(seq))
        return {"input_ids": torch.tensor([pad(r["input_ids"], tok.pad_token_id) for r in rows]),
                "labels": torch.tensor([pad(r["labels"], -100) for r in rows]),
                "attention_mask": torch.tensor([pad([1] * len(r["input_ids"]), 0) for r in rows])}
    return fn


def train(author, out, epochs=2, base=None, four_bit=True, passages=1000):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint
    from voices import BASE, RANK, load_base

    model, tok = load_base(base or BASE, four_bit)
    if four_bit:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=RANK, lora_alpha=RANK, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    pairs, test = examples(author, passages)
    work = Path(out) / f"{author}-checkpoints"
    trainer = Trainer(
        model=model, train_dataset=encode(tok, pairs), eval_dataset=encode(tok, test), data_collator=collate(tok),
        args=TrainingArguments(
            output_dir=str(work), num_train_epochs=epochs, learning_rate=1e-4, per_device_train_batch_size=2,
            gradient_accumulation_steps=4, per_device_eval_batch_size=2, fp16=torch.cuda.is_available(),
            gradient_checkpointing=four_bit, logging_steps=10, eval_strategy="steps", eval_steps=50,
            save_steps=50, save_total_limit=1, report_to="none", seed=7, remove_unused_columns=False))
    last = get_last_checkpoint(str(work)) if work.exists() else None
    if last:
        print("Resuming from", last)
    trainer.train(resume_from_checkpoint=last)
    model.save_pretrained(str(Path(out) / author))
    log = [h for h in trainer.state.log_history if "eval_loss" in h]
    print(f"Saved {author}. Test loss: " + " > ".join(f"{h['eval_loss']:.2f}" for h in log))
    if len(log) > 2 and log[-1]["eval_loss"] > min(h["eval_loss"] for h in log) + 0.05:
        print("Test loss started climbing, which means it is memorising. Try --epochs 1.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("author")
    p.add_argument("--out", default=str(ROOT / "voices"))
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--passages", type=int, default=1000)
    a = p.parse_args()
    train(a.author, a.out, a.epochs, passages=a.passages)
