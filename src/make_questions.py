"""Step 3 (Colab). For each real passage, invent the question it could be answering,
and rate how witty it is. Safe to stop and restart: it carries on where it left off.

    python src/make_questions.py wilde twain
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASK = """Below is something a person once said. Imagine it was their reply to a question.

PASSAGE:
{text}

Write the short, natural question they were replying to (under 20 words, no names, don't quote the passage).
Then rate how witty or amusing the passage is, from 1 (dry) to 5 (very funny). Be strict: most passages are 2 or 3.
Reply in exactly this form:
QUESTION: ...
WIT: ..."""


def read(reply):
    q = re.search(r"QUESTION:\s*(.+?\?)", reply, re.S)
    w = re.search(r"WIT:\s*([1-5])", reply)
    if not q or not w:
        return None
    question = re.sub(r"\s+", " ", q.group(1)).strip(' "')
    return (question, int(w.group(1))) if 3 <= len(question.split()) <= 30 else None


def main(authors, batch=16, limit=None):
    from voices import answer, load_base, prompt
    model, tok = load_base()
    for author in authors:
        rows = [json.loads(l) for l in open(ROOT / "data/passages" / f"{author}.jsonl", encoding="utf-8")][:limit]
        target = ROOT / "data/questions" / f"{author}.jsonl"
        target.parent.mkdir(exist_ok=True)
        done = {json.loads(l)["n"] for l in open(target, encoding="utf-8")} if target.exists() else set()
        todo = [(n, r) for n, r in enumerate(rows) if n not in done]
        print(f"{author}: {len(done)} done, {len(todo)} to go")
        with open(target, "a", encoding="utf-8") as f:
            for i in range(0, len(todo), batch):
                part = todo[i:i + batch]
                replies = answer(model, tok, [prompt(tok, ASK.format(text=r["text"])) for _, r in part],
                                 max_new_tokens=60, temperature=0)
                for (n, r), reply in zip(part, replies):
                    got = read(reply)
                    f.write(json.dumps({"n": n, "question": got and got[0], "wit": got and got[1] or 0,
                                        "answer": r["text"], "book": r["book"]}, ensure_ascii=False) + "\n")
                f.flush()
                if i // batch % 10 == 0:
                    print(f"  {i + len(part)}/{len(todo)}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["wilde", "twain"])
