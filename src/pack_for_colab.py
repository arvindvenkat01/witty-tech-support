"""Zip what the Colab notebook needs into colab_bundle.zip."""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pack():
    review = json.loads((ROOT / "data/answers/review.json").read_text(encoding="utf-8"))
    kept = sum(r["status"] == "keep" for r in review)
    files = [*sorted((ROOT / "src").glob("*.py")), ROOT / "src/cartoon_template.html", ROOT / "data/20-exam-questions.json",
             ROOT / "data/answers/review.json", *sorted((ROOT / "data/passages").glob("*.jsonl"))]
    target = ROOT / "colab_bundle.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
    return target, kept


if __name__ == "__main__":
    target, kept = pack()
    print(f"Packed {target.name} with {kept} kept answers")
