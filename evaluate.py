"""Evaluate document corners and save the overlays, score table and pixel histograms."""
import argparse
import csv
from itertools import permutations
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scanner import ScanSettings, read_photo, save_image, scan_document


def corner_error(found, expected, diagonal):
    """Maximum paired distance, normalized by the full image diagonal."""
    if found is None:
        return None
    return min(np.linalg.norm(found - expected[list(order)], axis=1).max()
               for order in permutations(range(4))) / diagonal


def histogram(photo):
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    counts = np.bincount(gray.ravel(), minlength=256)
    return counts / counts.sum()


def run(manifest, output):
    examples = json.loads(manifest.read_text(encoding="utf-8"))
    if not examples:
        raise ValueError("The manifest must contain evaluation cases.")
    output.mkdir(parents=True, exist_ok=True)
    presets = {
        "default": ScanSettings(),
        "sensitive": ScanSettings(3, 20, 60),
        "strict": ScanSettings(11, 85, 210),
    }
    rows = []
    histograms = []
    for example in examples:
        photo = read_photo(manifest.parent / example["file"])
        reference = np.asarray(example["corners"], dtype=np.float32).reshape(4, 2)
        distribution = histogram(photo)
        histograms.append(distribution)
        row = {key: example.get(key, "") for key in
               ("id", "condition", "lighting", "angle", "background", "source_row")}
        row["gray_mean"] = round(float(distribution @ np.arange(256)), 2)
        row["dark_fraction"] = round(float(distribution[:64].sum()), 4)
        diagonal = np.hypot(*photo.shape[:2])
        for name, settings in presets.items():
            result = scan_document(photo, settings)
            error = corner_error(result.corners, reference, diagonal)
            row[name] = int(result.binary is not None and error is not None and error <= 0.035)
            row[f"{name}_error"] = round(error, 5) if error is not None else ""
            if name == "default":
                overlay = result.overlay.copy()
                cv2.polylines(overlay, [np.rint(reference).astype(np.int32)], True, (0, 200, 0), 3)
                save_image(output / "overlays" / f"{example['id']}.jpg", overlay)
                if result.binary is not None:
                    save_image(output / "scans" / f"{example['id']}.png", result.binary)
        rows.append(row)
    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(9, 4))
    for condition in dict.fromkeys(row["condition"] for row in rows):
        mask = [row["condition"] == condition for row in rows]
        ax.plot(np.mean(np.asarray(histograms)[mask], axis=0), label=condition)
    ax.set(xlabel="Grayscale level (0–255)", ylabel="Mean pixel fraction", title="Image brightness by condition")
    ax.legend()
    fig.savefig(output / "histograms.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots((len(rows) + 3) // 4, 4, squeeze=False,
                             figsize=(12, 2 * ((len(rows) + 3) // 4)), sharex=True, sharey=True)
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, row, distribution in zip(axes.flat, rows, histograms):
        ax.set_visible(True)
        ax.plot(distribution)
        ax.set_title(row["id"])
    fig.supxlabel("Grayscale level (0–255)")
    fig.supylabel("Pixel fraction")
    fig.tight_layout()
    fig.savefig(output / "histograms_per_photo.png", dpi=130)
    plt.close(fig)

    for condition in dict.fromkeys(row["condition"] for row in rows):
        group = [row for row in rows if row["condition"] == condition]
        print(f"{condition}: {len(group)} images", *(f"{key}={sum(row[key] for row in group)}" for key in presets))
    print("Total:", *(f"{key}={sum(row[key] for row in rows)}/{len(rows)}" for key in presets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    arguments = parser.parse_args()
    run(arguments.manifest, arguments.output)


if __name__ == "__main__":
    main()
