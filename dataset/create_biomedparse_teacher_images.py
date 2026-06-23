# This code is designed for the BiomedParse dataset and may require appropriate modifications for other datasets.

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageFilter, ImageChops


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_color(s: str) -> Tuple[int, int, int]:
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("--color must be like 255,0,0")
    try:
        rgb = tuple(int(p) for p in parts)
    except ValueError as e:
        raise argparse.ArgumentTypeError("--color values must be integers") from e
    if any(v < 0 or v > 255 for v in rgb):
        raise argparse.ArgumentTypeError("--color values must be in 0-255")
    return rgb


def ensure_rgb(img: Image.Image) -> Image.Image:
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def load_mask_as_binary(mask_path: str, size: Tuple[int, int], threshold: int = 0) -> Image.Image:
    mask = Image.open(mask_path)
    if mask.size != size:
        mask = mask.resize(size, Image.NEAREST)
    if mask.mode not in ("L", "1"):
        mask = mask.convert("L")
    mask = mask.point(lambda p: 255 if p > threshold else 0)
    return mask.convert("L")


def create_overlay(
    image_path: str,
    mask_path: str,
    alpha: float,
    color: Tuple[int, int, int],
    contour_color: Tuple[int, int, int] = (255, 255, 0),
    mask_threshold: int = 0,
) -> Image.Image:
    base = ensure_rgb(Image.open(image_path))
    mask = load_mask_as_binary(mask_path, base.size, threshold=mask_threshold)

    color_layer = Image.new("RGB", base.size, color)
    mask_alpha = mask.point(lambda p: int(255 * alpha) if p > 0 else 0)
    overlaid = Image.composite(color_layer, base, mask_alpha)

    dilated = mask.filter(ImageFilter.MaxFilter(3))
    eroded = mask.filter(ImageFilter.MinFilter(3))
    contour = ImageChops.difference(dilated, eroded)

    contour_layer = Image.new("RGB", base.size, contour_color)
    outlined = Image.composite(contour_layer, overlaid, contour)
    return outlined


def safe_sample_id_from_relative_path(rel_path: Path) -> str:
    no_suffix = rel_path.with_suffix("")
    return "_".join(no_suffix.parts)


def find_mask_for_image(image_path: Path, img_dir: Path, mask_dir: Path) -> Optional[Path]:
    rel = image_path.relative_to(img_dir)
    rel_no_suffix = rel.with_suffix("")

    direct = mask_dir / rel
    if direct.exists():
        return direct

    for ext in IMAGE_EXTS:
        candidate = mask_dir / rel_no_suffix.with_suffix(ext)
        if candidate.exists():
            return candidate

    for ext in IMAGE_EXTS:
        candidate = mask_dir / rel_no_suffix.parent / f"{rel_no_suffix.name}_mask{ext}"
        if candidate.exists():
            return candidate

    return None


def iter_images(img_dir: Path, recursive: bool = True) -> List[Path]:
    pattern = "**/*" if recursive else "*"
    images = [
        p for p in img_dir.glob(pattern)
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    return sorted(images)


def load_json_samples(input_json: str) -> List[Dict[str, Any]]:
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("input_json must be a top-level list.")
    return data


def infer_mask_path_from_json_image(image_path: str, img_dir: Path, mask_dir: Path) -> Optional[Path]:
    p = Path(image_path)
    if p.exists():
        try:
            if img_dir in p.parents:
                return find_mask_for_image(p, img_dir, mask_dir)
        except Exception:
            pass

    stem = p.stem
    for ext in IMAGE_EXTS:
        for name in (f"{stem}{ext}", f"{stem}_mask{ext}"):
            candidate = mask_dir / name
            if candidate.exists():
                return candidate

    matches = list(mask_dir.rglob(f"{stem}.*")) + list(mask_dir.rglob(f"{stem}_mask.*"))
    matches = [m for m in matches if m.suffix.lower() in IMAGE_EXTS]
    return sorted(matches)[0] if matches else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create teacher overlay images by blending BiomedParse masks onto original images."
    )

    parser.add_argument(
        "--dataset_root",
        default="data/biomedparse",
        help="BiomedParse dataset root directory.",
    )
    parser.add_argument("--img_dir", default=None, help="Image directory. Default: <dataset_root>/img")
    parser.add_argument("--mask_dir", default=None, help="Mask directory. Default: <dataset_root>/img_mask")
    parser.add_argument("--output_dir", default=None, help="Output directory for teacher images.")
    parser.add_argument("--input_json", default=None, help="Optional JSON with image_path fields.")

    parser.add_argument("--alpha", type=float, default=0.4, help="Mask overlay transparency in [0,1].")
    parser.add_argument("--color", type=parse_color, default=(255, 0, 0), help="Overlay RGB color.")
    parser.add_argument("--contour_color", type=parse_color, default=(255, 255, 0), help="Contour RGB color.")
    parser.add_argument("--mask_threshold", type=int, default=0, help="Mask binarization threshold.")
    parser.add_argument("--limit", type=int, default=None, help="Only process first N images/samples.")
    parser.add_argument("--recursive", action="store_true", default=True, help="Recursively scan img_dir.")
    parser.add_argument("--no_recursive", dest="recursive", action="store_false", help="Do not recursively scan img_dir.")
    parser.add_argument("--skip_existing", action="store_true", default=True, help="Skip overlay if it already exists.")
    parser.add_argument("--overwrite", dest="skip_existing", action="store_false", help="Overwrite existing overlays.")
    parser.add_argument("--save_manifest", action="store_true", default=True, help="Save manifest.json.")
    parser.add_argument("--no_manifest", dest="save_manifest", action="store_false", help="Do not save manifest.")
    args = parser.parse_args()

    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError("--alpha must be between 0 and 1")
    if not (0 <= args.mask_threshold <= 255):
        raise ValueError("--mask_threshold must be in 0-255")

    dataset_root = Path(args.dataset_root)
    img_dir = Path(args.img_dir) if args.img_dir else dataset_root / "img"
    mask_dir = Path(args.mask_dir) if args.mask_dir else dataset_root / "img_mask"
    output_dir = Path(args.output_dir) if args.output_dir else dataset_root / "teacher_images"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not img_dir.exists():
        raise FileNotFoundError(f"img_dir not found: {img_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"mask_dir not found: {mask_dir}")

    manifest: List[Dict[str, Any]] = []
    ok = 0
    skipped = 0
    failed = 0

    if args.input_json:
        samples = load_json_samples(args.input_json)
        if args.limit is not None:
            samples = samples[:args.limit]

        items = []
        for idx, sample in enumerate(samples):
            image_path_raw = sample.get("image_path", "")
            if not image_path_raw:
                skipped += 1
                print(f"[SKIP] sample_{idx:06d}: missing image_path")
                continue

            image_path = Path(image_path_raw)
            if not image_path.exists():
                candidate = img_dir / image_path.name
                if candidate.exists():
                    image_path = candidate
                else:
                    failed += 1
                    print(f"[FAIL] sample_{idx:06d}: image not found -> {image_path_raw}")
                    continue

            sample_id = str(sample.get("id") or image_path.stem)
            mask_path = infer_mask_path_from_json_image(str(image_path), img_dir, mask_dir)
            items.append((sample_id, image_path, mask_path))
    else:
        images = iter_images(img_dir, recursive=args.recursive)
        if args.limit is not None:
            images = images[:args.limit]

        items = []
        for image_path in images:
            rel = image_path.relative_to(img_dir)
            sample_id = safe_sample_id_from_relative_path(rel)
            mask_path = find_mask_for_image(image_path, img_dir, mask_dir)
            items.append((sample_id, image_path, mask_path))

    total = len(items)
    print(f"Dataset root: {dataset_root}")
    print(f"Image dir:    {img_dir}")
    print(f"Mask dir:     {mask_dir}")
    print(f"Output dir:   {output_dir}")
    print(f"Total items:  {total}")

    for i, (sample_id, image_path, mask_path) in enumerate(items, start=1):
        if mask_path is None or not mask_path.exists():
            skipped += 1
            print(f"[{i}/{total}] [SKIP] {sample_id}: mask not found for {image_path}")
            continue

        out_path = output_dir / f"{sample_id}_overlay.png"
        if args.skip_existing and out_path.exists():
            ok += 1
            manifest.append({
                "id": sample_id,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "overlay_path": str(out_path),
            })
            print(f"[{i}/{total}] [EXIST] {sample_id} -> {out_path}")
            continue

        try:
            overlay = create_overlay(
                image_path=str(image_path),
                mask_path=str(mask_path),
                alpha=args.alpha,
                color=args.color,
                contour_color=args.contour_color,
                mask_threshold=args.mask_threshold,
            )
            overlay.save(out_path)
            ok += 1
            manifest.append({
                "id": sample_id,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "overlay_path": str(out_path),
            })
            print(f"[{i}/{total}] [OK] {sample_id} -> {out_path}")
        except Exception as e:
            failed += 1
            print(f"[{i}/{total}] [FAIL] {sample_id}: {e}")

    if args.save_manifest:
        manifest_path = output_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        print(f"[SAVE] manifest -> {manifest_path}")

    print(f"Done. success_or_existing={ok}, skipped={skipped}, failed={failed}, processed={total}")


if __name__ == "__main__":
    main()
