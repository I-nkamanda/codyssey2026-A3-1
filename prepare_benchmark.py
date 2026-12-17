"""Prepare the same 20 photos from the public DocScanner test split."""
import argparse
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

ROWS_URL = (
    "https://datasets-server.huggingface.co/rows?"
    "dataset=Prj2-DocScanner%2FDocScanner&config=default&split=test&offset=0&length=100"
)
# Selected by visual condition before running the detector. Angle labels are qualitative.
GROUPS = {
    "front": [
        (0, "even", "near frontal", "uniform weave"), (8, "even", "near frontal", "uniform weave"),
        (24, "even", "near frontal", "plain"), (28, "even", "mild tilt", "plain"),
        (32, "even", "mild tilt", "plain"),
    ],
    "shadow": [
        (3, "cast shadow", "near frontal", "uniform weave"), (11, "cast shadow", "near frontal", "uniform weave"),
        (18, "cast shadow", "near frontal", "table edge"), (31, "low light", "mild tilt", "plain"),
        (35, "low light with shadow", "mild tilt", "plain"),
    ],
    "steep": [
        (1, "even", "strong perspective", "uniform weave"), (5, "even", "strong perspective", "uniform weave"),
        (9, "even", "strong perspective", "uniform weave"),
        (37, "reflections", "strong perspective", "other papers"),
        (45, "reflections", "strong perspective", "table edge"),
    ],
    "clutter": [
        (2, "even", "distant", "cables and rug"), (15, "even", "mild tilt", "household objects"),
        (19, "even", "mild tilt", "household objects"), (38, "reflections", "distant", "other papers"),
        (42, "reflections", "distant", "other papers"),
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--rows", type=Path, help="Use locally cached Hugging Face rows JSON.")
    parser.add_argument("--photo-cache", type=Path, help="Optional directory of files named by source row number.")
    args = parser.parse_args()
    if args.rows:
        records = json.loads(args.rows.read_text(encoding="utf-8"))
    else:
        with urlopen(ROWS_URL, timeout=45) as response:
            records = json.load(response)
    indexed = {item["row_idx"]: item["row"] for item in records["rows"]}
    target = args.output
    (target / "photos").mkdir(parents=True, exist_ok=True)
    examples = []
    for condition, rows in GROUPS.items():
        for index, lighting, angle, background in rows:
            row = indexed[index]
            name = f"{condition}-{index:02d}"
            destination = target / "photos" / f"{name}.jpg"
            cached = args.photo_cache / f"{index}.jpg" if args.photo_cache else None
            if cached is not None and cached.is_file():
                shutil.copyfile(cached, destination)
            elif not destination.exists():
                with urlopen(row["image"]["src"], timeout=45) as response:
                    destination.write_bytes(response.read())
            examples.append({"id": name, "file": f"photos/{name}.jpg", "corners": row["corners"],
                             "condition": condition, "lighting": lighting, "angle": angle,
                             "background": background, "source_row": index, "document": row["doc"]})
    (target / "benchmark.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
