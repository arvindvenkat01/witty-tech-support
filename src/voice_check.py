"""Does an answer sound like the right author?

Learns from real passages, then gives any text a score for each author. To stop it
cheating by topic ("steamboat" = Twain), it only sees the common little words, word
endings and punctuation. Every other word is reduced to its last two letters.

    python3 src/voice_check.py            test it, and score the answers on the review page
    python3 src/voice_check.py "text"     score one piece of text
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
PASSAGES = ROOT / "data" / "passages"
LITTLE = set("""a about after again all always am an and any are as at away back be because been before being
but by came can could did do does done down each else enough even ever every for from get go good got had has
have he her here him his how i if in into is it its just know let like little made make man many may me merely
might mine more most much must my myself never no nobody nor not nothing now of off often on once one only or
other ought our out over own perhaps quite rather really said same say see seem shall she should simply so some
somebody something soon still such than that the their them then there these they thing think this those though
through till to too under until up upon us very was way we well were what when where which while who whom whose
why will with without would yes yet you your it's don't won't can't didn't isn't i'm i've you'll you've that's
there's he'd they'll they've i'd it'll wouldn't couldn't ain't""".split())


def disguise(text):
    text = text.lower().replace("\u2019", "'").replace("\u2014", " \u2014 ")
    out = []
    for tok in re.findall(r"[a-z]+(?:'[a-z]+)?|[.,;:!?\u2014\"]", text):
        out.append(tok if tok in LITTLE or not tok[0].isalpha() else "~" + tok[-2:])
    return " ".join(out)


def load(name):
    path = PASSAGES / f"{name}.jsonl"
    return [json.loads(l)["text"] for l in open(path, encoding="utf-8")] if path.exists() else []


def authors():
    return sorted(p.stem for p in PASSAGES.glob("*.jsonl") if not p.stem.endswith("-holdout"))


def short_pieces(text, size=55):
    """Train on answer-sized pieces, so long passages don't give the game away."""
    pieces, cur = [], []
    for s in re.split(r"(?<=[.!?]) ", text):
        cur += s.split()
        if len(cur) >= size:
            pieces.append(" ".join(cur))
            cur = []
    if len(cur) >= 20:
        pieces.append(" ".join(cur))
    return pieces


def train():
    X, y = [], []
    for a in authors():
        for t in load(a):
            for piece in short_pieces(t):
                X.append(piece)
                y.append(a)
    model = make_pipeline(
        TfidfVectorizer(preprocessor=disguise, token_pattern=r"\S+", ngram_range=(1, 2), min_df=3, sublinear_tf=True),
        LogisticRegression(C=1, max_iter=2000, class_weight="balanced"))
    return model.fit(X, y)


def scores(model, texts):
    P = model.predict_proba(texts)
    return [dict(zip(model.classes_, np.round(p, 3).tolist())) for p in P]


def main():
    model = train()
    if len(sys.argv) > 1:
        print(scores(model, [" ".join(sys.argv[1:])])[0])
        return
    print("On books it has never seen (coin-flip would be %.0f%%):" % (100 / len(model.classes_)))
    for a in model.classes_:
        pieces = [p for t in load(f"{a}-holdout") for p in short_pieces(t)]
        if pieces:
            right = np.mean(model.predict(pieces) == a)
            print(f"  {a:8} {right:.0%} right ({len(pieces)} pieces)")
    path = ROOT / "data" / "answers" / "review.json"
    if path.exists():
        rows = json.loads(path.read_text(encoding="utf-8"))
        got = scores(model, [r["answer"] for r in rows])
        print("On the modern answers (short how-to answers are harder than real prose):")
        by_q = {}
        for s, r in zip(got, rows):
            by_q.setdefault(r["question"], {})[r["author"]] = s
        for a in model.classes_:
            wins = [s[a][a] > max(s[b][a] for b in s if b != a) for s in by_q.values() if a in s and len(s) > 1]
            if wins:
                print(f"  given one answer by each author, {a}'s is picked out {np.mean(wins):.0%} of the time")
        for a in model.classes_:
            mine = [(s[a], r) for s, r in zip(got, rows) if r["author"] == a]
            if mine:
                print(f"  {a:8} {np.mean([s > 1 / len(model.classes_) for s, _ in mine]):.0%} land on the right author")
                for s, r in sorted(mine, key=lambda x: x[0])[:3]:
                    print(f"           weakest: {s:.2f}  {r['question']}")


if __name__ == "__main__":
    main()
