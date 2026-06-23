"""
Batch ROI feature extraction using a SigLIP-based vision encoder.

Extracts region-of-interest features from medical images guided by binary masks,
saves per-sample .pt files, and updates the dataset JSON with feature paths.

Supports two extraction strategies (adaptive selection):
  - Full Image: when lesion area >= threshold, use full-image patch features
  - Tight Crop: when lesion is small, crop around the ROI for higher resolution

Usage:
  python dataset/roi_feature.py \
      --model_path /path/to/vision_encoder \
      --data_json /path/to/train.json \
      --image_dir /path/to/images \
      --mask_dir /path/to/masks \
      --output_dir /path/to/roi_features \
      --gpu 0
"""

import os
import sys
import json
import time
import argparse

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm


IMAGE_SIZE = 448
PATCH_SIZE = 14
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE
HIDDEN_DIM = 1152
TOP_K = 5
CROP_AREA_THRESHOLD = 0.20
MARGIN_RATIO = 0.05


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to SigLIP/MedSigLIP vision encoder")
    parser.add_argument("--data_json", type=str, required=True,
                        help="Path to dataset JSON file")
    parser.add_argument("--image_dir", type=str, required=True,
                        help="Directory containing images")
    parser.add_argument("--mask_dir", type=str, required=True,
                        help="Directory containing binary masks")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for .pt feature files")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--threshold", type=float, default=CROP_AREA_THRESHOLD,
                        help="Area threshold for adaptive strategy")
    parser.add_argument("--skip_existing", action="store_true", default=True,
                        help="Skip samples with existing .pt files")
    return parser.parse_args()


def load_vision_encoder(model_path, device):
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path).to(device).eval()
    return model, processor


def find_last_vision_block(model):
    if hasattr(model, "vision_model"):
        vm = model.vision_model
        if hasattr(vm, "encoder") and hasattr(vm.encoder, "layers"):
            return vm.encoder.layers[-1]
    raise AttributeError("Cannot locate the last vision encoder layer")


def extract_patch_features(model, processor, device, image):
    hook_output = {}
    last_block = find_last_vision_block(model)

    def hook_fn(module, input, output):
        hook_output["features"] = output[0] if isinstance(output, tuple) else output

    handle = last_block.register_forward_hook(hook_fn)
    try:
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            model.get_image_features(pixel_values=inputs["pixel_values"])
        features = hook_output["features"]
        if features.dim() == 3:
            features = features.squeeze(0)
    finally:
        handle.remove()

    return features


def crop_roi_from_mask(image, mask, margin_ratio=0.15):
    mask_np = np.array(mask)
    binary = (mask_np > 127).astype(np.uint8)
    coords = np.argwhere(binary > 0)

    if coords.shape[0] == 0:
        w, h = image.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        cropped = image.crop((left, top, left + side, top + side))
        valid = np.ones((side, side), dtype=np.float32)
        return cropped, valid

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    bbox_h, bbox_w = y_max - y_min, x_max - x_min
    margin_y = int(bbox_h * margin_ratio)
    margin_x = int(bbox_w * margin_ratio)
    img_w, img_h = image.size

    x_min_exp = max(0, x_min - margin_x)
    y_min_exp = max(0, y_min - margin_y)
    x_max_exp = min(img_w, x_max + margin_x)
    y_max_exp = min(img_h, y_max + margin_y)

    cropped = image.crop((x_min_exp, y_min_exp, x_max_exp, y_max_exp))
    crop_w, crop_h = cropped.size
    side = max(crop_w, crop_h)
    paste_x = (side - crop_w) // 2
    paste_y = (side - crop_h) // 2

    padded = Image.new("RGB", (side, side), (0, 0, 0))
    padded.paste(cropped, (paste_x, paste_y))

    valid_mask = np.zeros((side, side), dtype=np.float32)
    valid_mask[paste_y : paste_y + crop_h, paste_x : paste_x + crop_w] = 1.0

    return padded, valid_mask


def select_top_k_patches(patch_features, roi_feature_raw, candidate_mask=None, k=TOP_K):
    patch_norm = F.normalize(patch_features, dim=-1)
    roi_norm = F.normalize(roi_feature_raw.unsqueeze(0), dim=-1)
    similarities = (patch_norm @ roi_norm.T).squeeze(-1)

    if candidate_mask is not None:
        similarities = similarities.clone()
        similarities[~candidate_mask] = float("-inf")

    available = candidate_mask.sum().item() if candidate_mask is not None else patch_features.shape[0]
    actual_k = min(k, available)

    if actual_k == 0:
        return {
            "features": torch.zeros(0, patch_features.shape[1]),
            "indices": torch.zeros(0, dtype=torch.long),
            "similarities": torch.zeros(0),
        }

    topk_sims, topk_indices = torch.topk(similarities, actual_k)
    topk_features = F.normalize(patch_features[topk_indices], dim=-1)

    return {
        "features": topk_features.cpu(),
        "indices": topk_indices.cpu(),
        "similarities": topk_sims.cpu(),
    }


def extract_fullimg(model, processor, device, image, mask):
    patch_features = extract_patch_features(model, processor, device, image)

    mask_np = np.array(mask)
    mask_binary = (mask_np > 127).astype(np.float32)
    mask_tensor = torch.from_numpy(mask_binary).unsqueeze(0).unsqueeze(0)
    mask_down = F.interpolate(mask_tensor, size=(GRID_SIZE, GRID_SIZE), mode="area").squeeze()
    flat_mask = (mask_down > 0.3).bool().view(-1)

    roi_count = flat_mask.sum().item()
    roi_feature_raw = patch_features[flat_mask].mean(dim=0) if roi_count > 0 else patch_features.mean(dim=0)
    roi_feature = F.normalize(roi_feature_raw.unsqueeze(0), dim=-1).squeeze(0)

    top_k = select_top_k_patches(patch_features, roi_feature_raw, candidate_mask=flat_mask)

    return {
        "roi_feature": roi_feature.cpu(),
        "top_k_features": top_k["features"],
        "top_k_indices": top_k["indices"],
        "top_k_similarities": top_k["similarities"],
        "method": "fullimg",
        "mask_ratio": float((mask_np > 127).sum() / mask_np.size),
    }


def extract_crop(model, processor, device, image, mask):
    cropped_image, valid_mask = crop_roi_from_mask(image, mask, margin_ratio=MARGIN_RATIO)
    patch_features = extract_patch_features(model, processor, device, cropped_image)

    valid_tensor = torch.from_numpy(valid_mask).unsqueeze(0).unsqueeze(0)
    valid_down = F.interpolate(valid_tensor, size=(GRID_SIZE, GRID_SIZE), mode="area").squeeze()
    valid_patch_mask = (valid_down > 0.5).bool().view(-1)

    valid_count = valid_patch_mask.sum().item()
    roi_feature_raw = patch_features[valid_patch_mask].mean(dim=0) if valid_count > 0 else patch_features.mean(dim=0)
    roi_feature = F.normalize(roi_feature_raw.unsqueeze(0), dim=-1).squeeze(0)

    mask_np = np.array(mask)
    top_k = select_top_k_patches(patch_features, roi_feature_raw, candidate_mask=valid_patch_mask)

    return {
        "roi_feature": roi_feature.cpu(),
        "top_k_features": top_k["features"],
        "top_k_indices": top_k["indices"],
        "top_k_similarities": top_k["similarities"],
        "method": "crop",
        "mask_ratio": float((mask_np > 127).sum() / mask_np.size),
    }


def extract_adaptive(model, processor, device, image, mask, threshold):
    mask_np = np.array(mask)
    mask_ratio = (mask_np > 127).sum() / mask_np.size

    if mask_ratio >= threshold:
        return extract_fullimg(model, processor, device, image, mask)
    else:
        return extract_crop(model, processor, device, image, mask)


def save_feature(result, save_path):
    torch.save({
        "roi_feature": result["roi_feature"],
        "top_k_features": result["top_k_features"],
        "top_k_indices": result["top_k_indices"],
        "top_k_similarities": result["top_k_similarities"],
        "method": result["method"],
        "mask_ratio": result["mask_ratio"],
    }, save_path)


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.data_json, "r", encoding="utf-8") as f:
        samples = json.load(f)

    model, processor = load_vision_encoder(args.model_path, device)

    success, skip, fail = 0, 0, 0
    start_time = time.time()

    for sample in tqdm(samples, desc="Extracting ROI features"):
        sample_id = sample["id"]
        pt_path = os.path.join(args.output_dir, f"{sample_id}.pt")

        if args.skip_existing and os.path.exists(pt_path):
            sample["visual_feature_path"] = pt_path
            skip += 1
            continue

        try:
            img_name = os.path.basename(sample.get("image_path", f"{sample_id}.png"))
            img_path = os.path.join(args.image_dir, img_name)
            mask_path = os.path.join(args.mask_dir, img_name)

            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Image not found: {img_path}")
            if not os.path.exists(mask_path):
                raise FileNotFoundError(f"Mask not found: {mask_path}")

            image = Image.open(img_path).convert("RGB")
            mask = Image.open(mask_path).convert("L")
            mask = mask.resize(image.size, Image.NEAREST)

            result = extract_adaptive(model, processor, device, image, mask, args.threshold)
            save_feature(result, pt_path)
            sample["visual_feature_path"] = pt_path
            success += 1

        except Exception as e:
            fail += 1
            tqdm.write(f"  [FAIL] {sample_id}: {e}")

    elapsed = time.time() - start_time

    with open(args.data_json, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(f"\nDone in {elapsed:.1f}s | Success: {success}, Skipped: {skip}, Failed: {fail}")
    print(f"Features saved to: {args.output_dir}")
    print(f"JSON updated: {args.data_json}")


if __name__ == "__main__":
    main()
