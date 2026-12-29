"""Turn data/answers/100-practice-answers.txt (Q / W / T blocks) into the file the review page uses.

Never overwrites decisions already made on the review page.
"""
import json
import re
from pathlib import Path

ANSWERS = Path(__file__).resolve().parent.parent / "data" / "answers"
VOICE = {"W": "wilde", "T": "twain", "C": "carroll", "D": "dickens"}


def parse(text):
    rows = []
    for n, block in enumerate(re.split(r"\n\s*\n", text.strip()), 1):
        question = None
        for line in block.splitlines():
            tag, _, body = line.partition(": ")
            if tag == "Q":
                question = body.strip()
            elif tag in VOICE:
                rows.append({"id": f"{VOICE[tag]}-{n:03}", "author": VOICE[tag], "question": question,
                             "answer": body.strip(), "status": "todo"})
            else:
                raise ValueError(f"block {n}: can't read line starting {line[:30]!r}")
    return rows


def main():
    target = ANSWERS / "review.json"
    rows = parse((ANSWERS / "100-practice-answers.txt").read_text(encoding="utf-8"))
    if target.exists():
        have = {r["id"]: r for r in json.loads(target.read_text(encoding="utf-8"))}
        rows = [have.pop(r["id"], r) for r in rows] + list(have.values())
    target.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} answers ready to review")


if __name__ == "__main__":
    main()
