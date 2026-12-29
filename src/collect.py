"""Step 1. Download the books listed in books.json into data/books/.

Uses only the Python standard library, so it runs on any Mac with python3.
Already-downloaded books are skipped, so it is safe to run again.
"""
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOOKS = ROOT / "data" / "books"
START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
END = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK", re.I)


def urls(book):
    i = book["id"]
    yield f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt"
    if book.get("mirror"):
        base = "https://raw.githubusercontent.com/GITenberg/" + urllib.parse.quote(book["mirror"])
        for name in (f"{i}-0.txt", f"{i}.txt", f"{i}-8.txt"):
            yield f"{base}/master/{name}"


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "worst-tech-support (personal project)"})
    raw = urllib.request.urlopen(req, timeout=30).read()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def strip_licence(text):
    """Keep only the author's text, between Gutenberg's START and END lines."""
    start, end = START.search(text), END.search(text)
    if not start or not end:
        raise ValueError("could not find Gutenberg's START/END lines")
    return text[start.end():end.start()]


def main():
    BOOKS.mkdir(parents=True, exist_ok=True)
    catalogue = json.loads((ROOT / "books.json").read_text(encoding="utf-8"))
    missing = []
    for author, books in catalogue.items():
        if author.startswith("_"):
            continue
        for book in books:
            target = BOOKS / f"{author}-{book['id']}.txt"
            if target.exists():
                print(f"  have  {author:6} {book['title']}")
                continue
            problem = "no source worked"
            for url in urls(book):
                try:
                    text = fetch(url).replace("\r\n", "\n")
                    header = re.sub(r"[\u2018\u2019]", "'", text[:3000]).lower()
                    if book["check"] not in header:
                        raise ValueError("title does not match")
                    target.write_text(strip_licence(text), encoding="utf-8")
                    print(f"  got   {author:6} {book['title']}")
                    time.sleep(1)  # be polite to a free library
                    break
                except Exception as err:  # try the next source
                    problem = str(err)
            else:
                missing.append(book["title"])
                print(f"  MISS  {author:6} {book['title']} ({problem})")
    if missing:
        print(f"\n{len(missing)} book(s) could not be fetched. The rest still work: " + ", ".join(missing))


if __name__ == "__main__":
    main()
