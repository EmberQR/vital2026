# VITAL: Visual-Implicit Thinking with Aligned Latents

Official implementation of *"VITAL: Visual-Semantic Dual Supervision for Enhanced and Interpretable Latent Reasoning in Medical VLMs"*.

## Overview

VITAL addresses the **visual disconnection** problem in medical Vision-Language Models (VLMs) by performing continuous reasoning in latent space with dual-decoder supervision. Instead of relying on explicit Chain-of-Thought (CoT) text that suffers from information-lossy compression, VITAL introduces:

- **Latent Reasoning**: CODI-style iterative forward pass generating K latent tokens with causal dependencies
- **Text Reconstruction Loss**: An auxiliary text decoder supervises latent tokens to encode valid reasoning logic
- **Visual Reconstruction Loss**: A visual projector maps latent tokens to ROI features, grounding reasoning in visual evidence

## Architecture
![Architecture](./assets/vital.png)

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure

```
├── model/
│   ├── vital_model.py          # Main model class (VITALGenerator)
│   └── visual_projector.py     # Visual Projector module
├── train/
│   ├── trainer.py              # Custom Trainer with per-component loss logging
│   ├── dataset.py              # Dataset and DataCollator
│   ├── curriculum.py           # Curriculum learning orchestrator
│   └── run_train.sh            # Training launch script
├── inference/
│   ├── generate.py             # Inference with latent reasoning
│   └── constrained_decode.py   # Constrained decoding utilities
├── configs/
│   └── default.yaml            # Default training/inference config
├── requirements.txt
└── README.md
```

## Training

### Data Format

Each training sample should be a JSON object:

```json
{
    "id": "sample_001",
    "image_path": "/path/to/image.png",
    "conversations": [
        {"from": "user", "value": "<image>\nIs there a lesion in the left lung?"},
        {"from": "assistant", "value": "<latent>Yes, there is a ..."}
    ],
    "latent_steps": 2,
    "text_reasoning_chain": ["Step 1 reasoning text", "Step 2 reasoning text"],
    "visual_feature_path": "/path/to/roi_feature.pt"
}
```

### Launch Training

```bash
# Single GPU debug
bash train/run_train.sh debug 0

# Multi-GPU curriculum training
bash train/run_train.sh multi 0,1,2,3
```

### Curriculum Learning

Training proceeds in three phases:
- **Phase 1**: Only K=1 samples (simple single-step reasoning)
- **Phase 2**: K≤2 samples (two-step reasoning)
- **Phase 3**: All samples (full complexity)

## Inference

```python
from inference.generate import VITALInference

engine = VITALInference(
    base_model_path="path/to/Qwen3-VL-8B",
    vital_checkpoint="path/to/vital_final",
)

answer = engine.generate(
    image_path="path/to/xray.png",
    question="Is there cardiomegaly?",
    latent_steps=2,
)
```

## Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `latent_steps` (K) | 1-4 | Number of latent reasoning steps |
| `lambda_text` | 1.0 | Weight for text reconstruction loss |
| `lambda_visual` | 0.1 | Weight for visual reconstruction loss |
| `lora_r` | 64 | LoRA rank |
| `lora_alpha` | 128 | LoRA alpha |
| `learning_rate` | 2e-5 | Peak learning rate |

## Citation

```bibtex
@inproceedings{vital2026,
    title={VITAL: Visual-Semantic Dual Supervision for Enhanced and Interpretable Latent Reasoning in Medical VLMs},
    author={Anonymous},
    booktitle={EMNLP},
    year={2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
