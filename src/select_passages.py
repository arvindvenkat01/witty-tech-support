"""Step 2. Cut the books into passages and keep the ones that suit a chatty, funny voice.

Out:  data/passages/<author>.jsonl          best passages, for training
      data/passages/<author>-holdout.jsonl  passages from one unseen book, for testing

The ranking is a rough rule of thumb (does it sound like someone talking to you?),
not a joke detector. The notebook asks the model to rate wit in a second pass.
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOOKS = ROOT / "data" / "books"
OUT = ROOT / "data" / "passages"
KEEP = 1500          # candidates per author; the notebook trims these to about 1,000
MIN_WORDS = {"play": 22, "novel": 25, "essay": 45, "memoir": 50}
MAX_WORDS = 170

# Passages about peoples and races are dropped whole, slurs included. Both authors were
# writing in the 1800s, and there is plenty of text left without them.
SENSITIVE = re.compile(
    r"\b(nigg\w*|negro\w*|dark(?:y|ey|ies|eys)|injuns?|indians?|squaws?|redsk\w+|half-?breeds?|"
    r"savages?|chinam[ae]n|coolies?|mulatto\w*|jews?|jewish|jewess\w*|hebrews?|arabs?|bedouins?|turks?|"
    r"moors?|kanakas?|heathens?|hindoos?|natives?|slaves?|slavery|lynch\w*|coloured|colored|mexicans?|"
    r"black(?:s| m[ae]n| wom[ae]n| boys?| fellows?)|gyps(?:y|ies)|race|races|blackfellows?|goshoots?|"
    r"scalp\w*|suicide|corpses?|rape\w*)\b", re.I)
JUNK = re.compile(r"\[(?:illustration|footnote|see )|\bchapter\b|copyright|gutenberg|\bvol\.|\bpp?\. ?\d|"
                  r"https?:|_{2,}|\*{2,}|\||\bibid\b", re.I)
SPEAKER = re.compile(r"^(?:[A-Z][A-Z .'\u2019]+|[A-Z][a-z]+(?: [A-Z][a-z]+)?)\. {1,3}(?=\S)")
TALKY = set("i you we me my your our us one always never every nobody everybody anybody people nothing "
            "everything quite perfectly merely simply really certainly course think believe know suppose "
            "ought must should would could why because except only".split())


def paragraphs(text):
    for block in re.split(r"\n\s*\n", text):
        lines = block.strip("\n").split("\n")
        if sum(l.startswith("    ") for l in lines) > len(lines) / 2:
            continue  # verse, tables, contents pages
        joined = re.sub(r"\s+", " ", " ".join(lines)).strip()
        joined = re.sub(r"(\w)- (?=[a-z])", r"\1-", joined)
        if joined:
            yield joined


def tidy(p):
    p = p.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    p = re.sub(r"\[[^\]]*\]", "", p)            # stage directions, footnote marks
    p = p.replace("_", "").replace("--", "\u2014")
    return re.sub(r"\s+", " ", p).strip()


def split_long(p):
    """Break long paragraphs at sentence ends so every passage is a usable length."""
    if len(p.split()) <= MAX_WORDS:
        return [p]
    chunks, cur = [], []
    for s in re.split(r"(?<=[.!?]) (?=[A-Z\"'])", p):
        if cur and len(" ".join(cur + [s]).split()) > 130:
            chunks.append(" ".join(cur))
            cur = []
        cur.append(s)
    chunks.append(" ".join(cur))
    return chunks


def cut(text, kind):
    for p in paragraphs(text):
        if kind == "play":
            m = SPEAKER.match(p)
            if m:
                yield tidy(p[m.end():])
        elif kind == "novel":
            # In fiction the wit is in the talk, so take what characters say.
            q = tidy(p)
            quotes = re.findall(r'"([^"]+)"', q) or re.findall(r"(?:^|(?<=\s))'((?:[^']|(?<=\w)'(?=\w))+)'", q)
            speech = " ".join(quotes)
            if speech:
                yield from split_long(speech)
        else:
            yield from split_long(tidy(p))


def usable(p, kind):
    words = p.split()
    if not MIN_WORDS[kind] <= len(words) <= MAX_WORDS:
        return False
    if SENSITIVE.search(p) or JUNK.search(p):
        return False
    if p[-1] not in ".!?\"'" or not p[0].isupper() and p[0] not in "\"'":
        return False
    if sum(c.isdigit() for c in p) > 6 or p.count('"') > 4:
        return False
    caps = sum(w[0].isupper() for w in words[1:]) / len(words)
    return caps < 0.13 and sum(w.isupper() and len(w) > 2 for w in words) < 4


def score(p):
    words = [w.strip(".,;:!?\"'()\u2014").lower() for w in p.split()]
    n = len(words)
    talky = sum(w in TALKY for w in words) / n
    names = sum(1 for a, b in zip(p.split(), p.split()[1:]) if b[0].isupper() and a[-1] not in ".!?\"'\u2014") / n
    you_i = min(3, sum(w in ("i", "you", "we", "one") for w in words)) / 3
    turn = bool(re.search(r"\b(but|except|only|unless|and yet|still)\b", p.lower())) * 0.05
    return talky + 0.10 * you_i + turn - 1.5 * names


def build(author, books):
    found = {True: [], False: []}
    seen = set()
    for book in books:
        path = BOOKS / f"{author}-{book['id']}.txt"
        if not path.exists():
            continue
        for p in cut(path.read_text(encoding="utf-8"), book["kind"]):
            key = re.sub(r"\W+", "", p.lower())[:80]
            if key in seen or not usable(p, book["kind"]):
                continue
            seen.add(key)
            found[bool(book.get("holdout"))].append(
                {"author": author, "book": book["title"], "score": round(score(p), 4), "text": p})
    caps = {b["title"]: b.get("cap", KEEP) for b in books}
    best, used = [], Counter()
    for r in sorted(found[False], key=lambda r: -r["score"]):
        if len(best) < KEEP and used[r["book"]] < caps[r["book"]]:
            used[r["book"]] += 1
            best.append(r)
    unseen = sorted(found[True], key=lambda r: -r["score"])[:200]
    return found, best, unseen


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    catalogue = json.loads((ROOT / "books.json").read_text(encoding="utf-8"))
    for author, books in catalogue.items():
        if author.startswith("_"):
            continue
        found, best, unseen = build(author, books)
        for name, rows in ((author, best), (f"{author}-holdout", unseen)):
            with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        words = sum(len(r["text"].split()) for r in best)
        print(f"{author}: {len(found[False])} usable passages, kept {len(best)} ({words:,} words); "
              f"{len(unseen)} held out for testing")
        for title, n in Counter(r["book"] for r in best).most_common():
            print(f"    {n:4}  {title}")


if __name__ == "__main__":
    main()
