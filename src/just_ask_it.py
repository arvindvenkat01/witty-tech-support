"""The sceptic's test: is training any better than just asking?

Plain Qwen is told to answer like each author, on the same 20 unseen questions.
Out: results/just_ask_it.csv, next to the trained voices' answers from blend.csv.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
FULL = {"wilde": "Oscar Wilde", "twain": "Mark Twain"}
# A fair, strong prompt. The trained voices get no instructions at all.
ASK = ("You are {name}. Answer the question in {name}'s own voice and style. Be witty, but make sure the answer is "
       "correct and actually helps. Write one short paragraph of plain prose, under 80 words, with no lists or headings.")


def main(base=None, four_bit=True, max_new_tokens=220):
    from voices import BASE, answer, load_base, prompt
    trained = {}
    with open(ROOT / "results/blend.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            who = {"100% wilde": "wilde", "0% wilde": "twain"}.get(r["setting"])
            if who:
                trained[who, r["question"]] = r["answer"]
    questions = [t["q"] for p in ("20-exam-questions.json", "test_questions.json") if (ROOT / "data" / p).exists()
                 for t in json.loads((ROOT / "data" / p).read_text(encoding="utf-8"))]
    questions = list(dict.fromkeys(questions))
    model, tok = load_base(base or BASE, four_bit)
    model.eval()
    rows = []
    for who, name in FULL.items():
        for i in range(0, len(questions), 10):
            part = questions[i:i + 10]
            replies = answer(model, tok, [prompt(tok, q, ASK.format(name=name)) for q in part], max_new_tokens)
            rows += [{"author": who, "question": q, "just_asked": a, "trained": trained[who, q]}
                     for q, a in zip(part, replies)]
        print("done:", name)
    with open(ROOT / "results/just_ask_it.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    try:
        from voice_check import scores, train
        check = train()
        for who, name in FULL.items():
            mine = [r for r in rows if r["author"] == who]
            for kind in ("just_asked", "trained"):
                s = scores(check, [r[kind] for r in mine])
                print(f"  {name}, {kind.replace('_', ' '):10} sounds like him: {sum(x[who] for x in s) / len(s):.0%}")
    except ImportError:
        pass
    print("Saved results/just_ask_it.csv")


if __name__ == "__main__":
    main()
