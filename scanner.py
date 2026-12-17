"""Detect, rectify and binarize a document in a photo."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class ScanSettings:
    blur: int = 7
    low: int = 50
    high: int = 150
    min_area: float = 0.04

    def __post_init__(self):
        if self.blur < 1 or self.blur % 2 == 0:
            raise ValueError("Blur must be a positive odd number.")
        if not 0 <= self.low < self.high <= 255:
            raise ValueError("Canny thresholds must satisfy 0 <= low < high <= 255.")
        if not 0 < self.min_area < 1:
            raise ValueError("Minimum area must be a fraction between 0 and 1.")


@dataclass
class ScanResult:
    preprocessed: np.ndarray
    edges: np.ndarray
    overlay: np.ndarray
    corners: np.ndarray | None
    rectified: np.ndarray | None
    binary: np.ndarray | None


def read_photo(path):
    # imdecode supports Unicode paths across OpenCV builds.
    photo = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        raise ValueError(f"Invalid image: {path}")
    return photo


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix.lower(), image)
    if not ok:
        raise OSError(f"Cannot encode {path}")
    data.tofile(path)


def order_corners(points):
    """Cycle clockwise about the centroid, then start with the upper-left point."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    x, y = (points - points.mean(axis=0)).T
    ordered = points[np.argsort(np.arctan2(y, x))]
    start = np.argmin(ordered.sum(axis=1))
    return np.roll(ordered, -start, axis=0)


def rectify(photo, corners):
    tl, tr, br, bl = corners
    width = max(2, round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = max(2, round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(photo, transform, (width, height))


def boundary_contrast(gray, corners):
    """Compare brightness just inside and outside each candidate edge."""
    next_points = np.roll(corners, -1, axis=0)
    fraction = np.linspace(0.15, 0.85, 9)[None, :, None]
    centers = corners[:, None, :] + fraction * (next_points - corners)[:, None, :]
    inward = corners.mean(axis=0) - centers
    offset = inward / np.maximum(np.linalg.norm(inward, axis=2, keepdims=True), 1) * 6
    bounds = np.array([gray.shape[1] - 1, gray.shape[0] - 1])
    inside = np.clip(np.rint(centers + offset), 0, bounds).astype(int)
    outside = np.clip(np.rint(centers - offset), 0, bounds).astype(int)
    difference = (gray[inside[..., 1], inside[..., 0]].astype(float)
                  - gray[outside[..., 1], outside[..., 0]])
    side_contrast = np.median(difference, axis=1)
    # Require support across several sides, so a shadow or a background line scores less.
    return np.median(side_contrast) + 0.45 * np.min(side_contrast)


def find_document(gray, edges, min_area):
    kernel = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    _, light = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, kernel)
    minimum = gray.size * min_area
    best_score = 0.0
    best = None
    for mask in (closed, light):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(contour)
            if area < minimum:
                break
            if area > gray.size * 0.97:
                continue
            perimeter = cv2.arcLength(contour, True)
            for precision in (0.015, 0.025, 0.04):
                vertices = cv2.approxPolyDP(contour, precision * perimeter, True)
                if len(vertices) != 4 or not cv2.isContourConvex(vertices):
                    continue
                corners = order_corners(vertices)
                sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
                if sides.min() < 12:
                    continue
                quad_area = cv2.contourArea(corners)
                contour_fit = min(area, quad_area) / max(area, quad_area)
                if contour_fit < 0.78:
                    continue
                score = boundary_contrast(gray, corners) * contour_fit + 8 * area / gray.size
                if score > best_score:
                    best_score, best = score, corners
    return best


def scan_document(photo, settings=ScanSettings()):
    height, width = photo.shape[:2]
    scale = min(1, 1000 / max(height, width))
    dimensions = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(photo, dimensions, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (settings.blur, settings.blur), 0)
    edges = cv2.Canny(blurred, settings.low, settings.high)
    overlay = photo.copy()
    corners = find_document(blurred, edges, settings.min_area)
    if corners is None:
        return ScanResult(blurred, edges, overlay, None, None, None)
    corners /= np.float32([dimensions[0] / width, dimensions[1] / height])
    cv2.polylines(overlay, [np.rint(corners).astype(np.int32)], True, (0, 0, 255), 3)
    warped = rectify(photo, corners)
    mono = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(mono, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 12)
    return ScanResult(blurred, edges, overlay, corners, warped, binary)


def show_interactive(photo, settings, output):
    controls = "Controls: S to save, Q to quit"
    cv2.namedWindow(controls)
    panel = np.zeros((65, 380), dtype=np.uint8)
    cv2.putText(panel, "S: save    Q / Esc: quit", (12, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, 255, 1)
    cv2.imshow(controls, panel)
    cv2.createTrackbar("Blur (2n+1)", controls, settings.blur // 2, max(15, settings.blur // 2), lambda _: None)
    cv2.createTrackbar("Canny low", controls, settings.low, 255, lambda _: None)
    cv2.createTrackbar("Canny high", controls, settings.high, 255, lambda _: None)
    panels = ("1 Original", "2 Preprocessed", "3 Edges", "4 Contours", "5 Result")
    previous = None
    try:
        while cv2.getWindowProperty(controls, cv2.WND_PROP_VISIBLE) >= 1:
            blur = cv2.getTrackbarPos("Blur (2n+1)", controls) * 2 + 1
            low = min(254, cv2.getTrackbarPos("Canny low", controls))
            high = max(low + 1, cv2.getTrackbarPos("Canny high", controls))
            current = ScanSettings(blur, low, high, settings.min_area)
            if current != previous:
                result = scan_document(photo, current)
                blank = np.zeros((80, 360), np.uint8)
                cv2.putText(blank, "No document detected", (10, 43), cv2.FONT_HERSHEY_SIMPLEX, .65, 255, 1)
                images = (photo, result.preprocessed, result.edges, result.overlay,
                          result.binary if result.binary is not None else blank)
                for title, image in zip(panels, images):
                    scale = min(1, 480 / max(image.shape[:2]))
                    cv2.imshow(title, cv2.resize(image, None, fx=scale, fy=scale,
                                                 interpolation=cv2.INTER_AREA))
                previous = current
            key = cv2.waitKey(30) & 255
            if key in (27, ord("q")):
                break
            if key == ord("s") and result.binary is not None:
                save_image(output, result.binary)
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("scanned.png"))
    parser.add_argument("--blur", type=int, default=7)
    parser.add_argument("--low", type=int, default=50)
    parser.add_argument("--high", type=int, default=150)
    parser.add_argument("--min-area", type=float, default=0.04)
    parser.add_argument("--stages", type=Path, help="Save intermediate images here.")
    parser.add_argument("--gui", action="store_true", help="Show the five stages with live controls.")
    arguments = parser.parse_args()
    try:
        settings = ScanSettings(arguments.blur, arguments.low, arguments.high, arguments.min_area)
        photo = read_photo(arguments.image)
        if arguments.gui:
            show_interactive(photo, settings, arguments.output)
            return 0
        result = scan_document(photo, settings)
        if arguments.stages:
            for name, image in (("original", photo), ("preprocessed", result.preprocessed),
                                ("edges", result.edges), ("contours", result.overlay),
                                ("rectified", result.rectified), ("binary", result.binary)):
                if image is not None:
                    save_image(arguments.stages / f"{name}.png", image)
        if result.binary is None:
            parser.exit(2, "No document detected. Try adjusting the Canny thresholds or minimum area.\n")
        save_image(arguments.output, result.binary)
        return 0
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
