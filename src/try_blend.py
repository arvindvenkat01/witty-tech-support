"""Step 5 (Colab). Ask the same questions at five settings of the dial and save the results.

Out: results/blend.csv (for the chart) and results/witty-tech-support.html (open it and drag the slider).
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STOPS = [1.0, 0.75, 0.5, 0.25, 0.0]


def run(voices_dir, left="wilde", right="twain", base=None, four_bit=True, questions=None, max_new_tokens=220):
    from peft import PeftModel
    from voices import BASE, answer, blend, load_base, prompt
    questions = questions or [t["q"] for t in json.loads((ROOT / "data/20-exam-questions.json").read_text(encoding="utf-8"))]
    model, tok = load_base(base or BASE, four_bit)
    model = PeftModel.from_pretrained(model, str(Path(voices_dir) / left), adapter_name=left)
    model.load_adapter(str(Path(voices_dir) / right), adapter_name=right)
    model.eval()
    prompts, rows = [prompt(tok, q) for q in questions], []

    def ask(label):
        for i in range(0, len(prompts), 10):
            for q, a in zip(questions[i:], answer(model, tok, prompts[i:i + 10], max_new_tokens)):
                rows.append({"setting": label, "question": q, "answer": a})
        print("done:", label)

    for w in STOPS:
        blend(model, {left: w, right: round(1 - w, 2)})
        ask(f"{w:.0%} {left}")
    with model.disable_adapter():
        ask("plain")
    return rows


def save(rows, left, right):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    try:
        from voice_check import scores, train
        for r, s in zip(rows, scores(train(), [r["answer"] for r in rows])):
            r[f"sounds_{left}"] = s[left]
    except ImportError:
        print("scikit-learn not installed, skipping the voice check")
    with open(out / "blend.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["facts_ok"])
        w.writeheader()
        w.writerows(rows)
    data = {}
    for r in rows:
        data.setdefault(r["question"], {})[r["setting"]] = r["answer"]
    stops = [f"{w:.0%} {left}" for w in STOPS]
    page = (ROOT / "src/cartoon_template.html").read_text(encoding="utf-8")
    content = {"left": left.title(), "right": right.title(), "stops": stops, "data": data}
    if (out / "just_ask_it.csv").exists():  # written by just_ask_it.py
        asked = {}
        with open(out / "just_ask_it.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                asked.setdefault(r["question"], {})[r["author"]] = r["just_asked"]
        if set(asked) >= set(data):
            content["asked"] = asked
    blob = json.dumps(content, ensure_ascii=False).replace("</", "<\\/")
    (out / "witty-tech-support.html").write_text(page.replace("/*DATA*/null", blob), encoding="utf-8")
    print("Saved results/blend.csv and results/witty-tech-support.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--voices", default=str(ROOT / "voices"))
    p.add_argument("--left", default="wilde")
    p.add_argument("--right", default="twain")
    a = p.parse_args()
    save(run(a.voices, a.left, a.right), a.left, a.right)
