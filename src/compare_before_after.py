"""Before vs after: every model takes both authors' exams (the 50 hidden passages each).
Lower is better. Run it after training."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def exam(model, tok, rows, batch=2):
    import torch
    from train_voice import collate
    pack, total = collate(tok), 0.0
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        with torch.no_grad():
            b = {k: v.to(model.device) for k, v in pack(part).items()}
            total += model(**b).loss.item() * len(part)
    return total / len(rows)


def main(voices=ROOT / "voices", base=None, four_bit=True):
    from peft import PeftModel
    from train_voice import encode, examples
    from voices import BASE, load_base
    names = [a for a in ("wilde", "twain") if (Path(voices) / a / "adapter_config.json").exists()]
    model, tok = load_base(base or BASE, four_bit)
    exams = {a: encode(tok, examples(a)[1]) for a in names}
    model = PeftModel.from_pretrained(model, str(Path(voices) / names[0]), adapter_name=names[0])
    for a in names[1:]:
        model.load_adapter(str(Path(voices) / a), adapter_name=a)
    model.eval()
    table = []
    with model.disable_adapter():
        table.append(["plain Qwen"] + [exam(model, tok, exams[e]) for e in names])
    for a in names:
        model.set_adapter(a)
        table.append([f"trained {a}"] + [exam(model, tok, exams[e]) for e in names])
    print("\n" + " " * 16 + "".join(f"{e + ' exam':>14}" for e in names))
    for row in table:
        print(f"{row[0]:16}" + "".join(f"{x:14.2f}" for x in row[1:]))
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results/before_after.csv", "w", newline="") as f:
        csv.writer(f).writerows([["model"] + [f"{e}_exam_loss" for e in names]] + table)


if __name__ == "__main__":
    main()
