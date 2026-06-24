import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import List, Optional, Tuple

IMAGE_SIZE = 448
PATCH_SIZE = 14
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE


def decode_latent_to_heatmap(
    model,
    latent_hidden_states: torch.Tensor,
    image: Image.Image,
    vision_encoder_path: str,
    save_dir: Optional[str] = None,
    top_k: int = 50,
    device: Optional[str] = None,
) -> Tuple[List[np.ndarray], torch.Tensor]:
    """
    Decode latent hidden states into visual ROI heatmaps.

    Projects latent states through the Visual Projector, then computes
    cosine similarity with patch features from the vision encoder to
    produce spatial attention heatmaps.

    Args:
        model: VITALGenerator with loaded visual_projector.
        latent_hidden_states: [1, K, hidden_size] from the latent reasoning loop.
        image: Original PIL image.
        vision_encoder_path: Path to SigLIP/MedSigLIP vision encoder.
        save_dir: If provided, saves heatmap overlay images to this directory.
        top_k: Number of top patches to highlight in attention maps.
        device: Device for vision encoder (defaults to model device).

    Returns:
        heatmaps: List of [GRID_SIZE, GRID_SIZE] numpy arrays (one per step).
        projected_features: [K, vision_dim] projected feature vectors.
    """
    if device is None:
        device = str(next(model.parameters()).device)

    n_steps = latent_hidden_states.shape[1]

    with torch.no_grad():
        projected = model.visual_projector(latent_hidden_states)
    projected = projected.squeeze(0)

    patch_features = _extract_patch_features(vision_encoder_path, image, device)
    projected = projected.to(patch_features.device)

    heatmaps = []
    topk_heatmaps = []
    patch_norm = F.normalize(patch_features.float(), dim=-1)

    for step_idx in range(n_steps):
        proj_feat = projected[step_idx]
        proj_norm = F.normalize(proj_feat.unsqueeze(0).float(), dim=-1)
        similarities = (patch_norm @ proj_norm.T).squeeze(-1)
        heatmap = similarities.reshape(GRID_SIZE, GRID_SIZE).cpu().numpy()

        s_min, s_max = heatmap.min(), heatmap.max()
        if s_max - s_min > 1e-8:
            heatmap = (heatmap - s_min) / (s_max - s_min)
        else:
            heatmap = np.zeros_like(heatmap)
        heatmaps.append(heatmap)

        topk_map = _compute_topk_map(similarities, top_k)
        topk_heatmaps.append(topk_map)

    if save_dir:
        _save_heatmaps(image, heatmaps, topk_heatmaps, save_dir)

    return heatmaps, projected.cpu()


def _compute_topk_map(similarities: torch.Tensor, top_k: int) -> np.ndarray:
    _, topk_indices = torch.topk(similarities, min(top_k, similarities.shape[0]))
    mask = torch.zeros_like(similarities)
    mask[topk_indices] = similarities[topk_indices]
    heatmap = mask.reshape(GRID_SIZE, GRID_SIZE).cpu().numpy()

    s_min, s_max = heatmap.min(), heatmap.max()
    if s_max - s_min > 1e-8:
        heatmap = (heatmap - s_min) / (s_max - s_min)
    else:
        heatmap = np.zeros_like(heatmap)
    return heatmap


def _extract_patch_features(
    model_path: str, image: Image.Image, device: str
) -> torch.Tensor:
    from transformers import AutoModel, AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path).to(device).eval()

    last_block = _find_last_vision_block(model)
    hook_output = {}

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


def _find_last_vision_block(model):
    if hasattr(model, "vision_model"):
        vm = model.vision_model
        if hasattr(vm, "encoder") and hasattr(vm.encoder, "layers"):
            return vm.encoder.layers[-1]
    raise AttributeError("Cannot locate the last vision encoder layer")


def _resize_heatmap(heatmap: np.ndarray, size: int = 512) -> np.ndarray:
    return (
        np.array(
            Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
                (size, size), Image.BILINEAR
            )
        )
        / 255.0
    )


def _save_heatmaps(
    image: Image.Image,
    heatmaps: List[np.ndarray],
    topk_heatmaps: List[np.ndarray],
    save_dir: str,
):
    import matplotlib
    matplotlib.use("Agg")

    os.makedirs(save_dir, exist_ok=True)
    img_resized = image.resize((512, 512)).convert("RGB")
    cmap = matplotlib.colormaps["jet"]

    for step_idx, heatmap in enumerate(heatmaps):
        heatmap_resized = _resize_heatmap(heatmap)
        heatmap_rgb = (cmap(heatmap_resized)[:, :, :3] * 255).astype(np.uint8)
        overlay = Image.blend(img_resized, Image.fromarray(heatmap_rgb), alpha=0.5)
        overlay.save(os.path.join(save_dir, f"similarity_step{step_idx + 1}.png"))

    for step_idx, heatmap in enumerate(topk_heatmaps):
        heatmap_resized = _resize_heatmap(heatmap)
        cmap_hot = matplotlib.colormaps["hot"]
        heatmap_rgb = (cmap_hot(heatmap_resized)[:, :, :3] * 255).astype(np.uint8)
        overlay = Image.blend(img_resized, Image.fromarray(heatmap_rgb), alpha=0.5)
        overlay.save(os.path.join(save_dir, f"topk_step{step_idx + 1}.png"))

    if len(heatmaps) > 0:
        avg_heatmap = np.mean(heatmaps, axis=0)
        s_min, s_max = avg_heatmap.min(), avg_heatmap.max()
        if s_max - s_min > 1e-8:
            avg_heatmap = (avg_heatmap - s_min) / (s_max - s_min)
        avg_resized = _resize_heatmap(avg_heatmap)
        avg_rgb = (cmap(avg_resized)[:, :, :3] * 255).astype(np.uint8)
        avg_overlay = Image.blend(img_resized, Image.fromarray(avg_rgb), alpha=0.5)
        avg_overlay.save(os.path.join(save_dir, "similarity_average.png"))
