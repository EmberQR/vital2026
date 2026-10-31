# [EMNLP 2026 Oral] VITAL: Visual-Implicit Thinking with Aligned Latents

<p align="center">
  <a href="https://arxiv.org/abs/2605.28422"><img src="https://img.shields.io/badge/arXiv-2605.28422-b31b1b.svg" alt="arXiv"></a>
  <a href="https://aclanthology.org/2026.emnlp-main.97/"><img src="https://img.shields.io/badge/ACL%20Anthology-EMNLP%202026-005a9c.svg" alt="ACL Anthology"></a>
</p>

Official implementation of *"VITAL: Visual-Semantic Dual Supervision for Enhanced and Interpretable Latent Reasoning in Medical MLLMs"*.

- **Authors**: Qiaoru Li, Shaotian Liang, Jintao Chen, Haoran Sun, Yuxiang Cai, Jianwei Yin, Yankai Jiang
- **Institutions**: Zhejiang University; Shanghai AI Laboratory; Tencent

## News

- **2026-09-25:** 🎉 VITAL was accepted as an **Oral Presentation** of EMNLP 2026!
- **2026-08-21:** 🎉 VITAL was accepted to the **Main Conference of EMNLP 2026**!

## Overview

Latent reasoning enables models to reason over continuous hidden states rather than explicit tokens, avoiding the language bottleneck and inference overhead of chain-of-thought for medical VQA. However, existing methods suffer from modality collapse, insufficient visual supervision, and train/inference mismatch. Moreover, their opaque latent states offer no interpretability, which is critical in clinical applications.

**VITAL** is a latent-space reasoning framework for medical MLLMs with visual-semantic dual supervision:

- **Auxiliary Text Decoder**. Reconstructs reasoning chains from latent states, ensuring they encode valid diagnostic logic.
- **Visual Projector**. Regresses ROI features from a frozen, independent medical vision encoder, grounding latent states in visual evidence.
- **Zero-overhead Interpretability**. Both modules are discarded at inference with zero overhead, yet can be re-attached post-hoc for dual interpretability, providing textual and visual explanations of the reasoning process without sacrificing efficiency.

## Architecture
![Architecture](./assets/vital.png)

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure

```
├── model/
│   ├── vital_model.py                         # Main model class (VITALGenerator)
│   └── visual_projector.py                    # Visual Projector module
├── train/
│   ├── trainer.py                             # Custom Trainer with per-component loss logging
│   ├── dataset.py                             # Dataset and DataCollator
│   ├── curriculum.py                          # Curriculum learning orchestrator
│   └── run_train.sh                           # Training launch script
├── inference/
│   ├── generate.py                            # Inference with latent reasoning
│   └── constrained_decode.py                  # Constrained decoding utilities
├── decoder/
│   ├── decode_text.py                         # Decode latent → text reasoning
│   ├── decode_visual.py                       # Decode latent → ROI heatmaps
│   └── interpret.py                           # CLI tool for latent interpretation
├── dataset/
│   ├── prepare_biomedparse_questions.py       # BiomedParse question generation
│   ├── create_biomedparse_teacher_images.py   # Teacher-guided image generation
│   ├── generate_biomedparse_text_cot.py       # Text reasoning supervision generation
│   ├── roi_feature.py                         # ROI feature extraction script
│   └── example.json                           # Example data format
├── configs/
│   └── default.yaml                           # Default training/inference config
├── requirements.txt
└── README.md
```

## Data Preparation

### BiomedParse Question and Text-CoT Generation

> This code is designed for the BiomedParse dataset and may require appropriate modifications for other datasets.

The scripts in `dataset/` provide a three-stage pipeline for generating questions, teacher-guided images, and text reasoning supervision:

1. `prepare_biomedparse_questions.py` generates diverse medical visual questions from the original captions.
2. `create_biomedparse_teacher_images.py` combines the original images with their corresponding masks to create teacher-guided images.
3. `generate_biomedparse_text_cot.py` uses an OpenAI-compatible multimodal model to generate the final answers and text reasoning chains.

The expected BiomedParse directory structure is:

```text
/path/to/biomedparse/
├── img/
├── img_mask/
└── train.json
```

#### Step 1: Generate Questions

```bash
python dataset/prepare_biomedparse_questions.py \
    --input_json /path/to/biomedparse/train.json \
    --output_json /path/to/biomedparse/biomedparse_questions.json
```

The generated JSON includes the student-visible question, question type, target name, and target type for each sample.

#### Step 2: Create Teacher-Guided Images

```bash
python dataset/create_biomedparse_teacher_images.py \
    --dataset_root /path/to/biomedparse \
    --input_json /path/to/biomedparse/biomedparse_questions.json
```

By default, the generated images and manifest are saved to:

```text
/path/to/biomedparse/teacher_images/
├── *_overlay.png
└── manifest.json
```

These teacher-guided images are used only during text-reasoning supervision generation. The student model is still trained with the original unannotated images.

![Teacher Guided Image Example](./assets/teacher_stu.png)

#### Step 3: Generate Text Reasoning Supervision

Configure an OpenAI-compatible multimodal API:

```bash
export OPENAI_API_KEY=your_api_key
export OPENAI_BASE_URL=your_base_url
```

Then run:

```bash
python dataset/generate_biomedparse_text_cot.py \
    --input_json /path/to/biomedparse/biomedparse_questions.json \
    --overlay_dir /path/to/biomedparse/teacher_images \
    --manifest /path/to/biomedparse/teacher_images/manifest.json \
    --output_json /path/to/biomedparse/biomedparse_text_cot.json \
    --model your_model_name
```

The resulting JSON preserves the original sample information and fills the following fields:

* `conversations[1]["value"]`: latent-token placeholders followed by the final answer
* `latent_steps`: number of reasoning steps
* `text_reasoning_chain`: generated text supervision for the latent reasoning steps

The final `biomedparse_text_cot.json` can subsequently be used for ROI feature extraction and VITAL training.


### ROI Feature Extraction

Before training, extract visual ROI features from medical images using a SigLIP-based vision encoder:

```bash
python dataset/roi_feature.py \
    --model_path /path/to/MedSigLIP \
    --data_json dataset/example.json \
    --image_dir /path/to/images \
    --mask_dir /path/to/binary_masks \
    --output_dir /path/to/roi_features \
    --gpu 0
```

This script:
1. Loads a SigLIP vision encoder and processes each image
2. Uses an **adaptive strategy**: tight-crop for small lesions, full-image for large ones
3. Extracts L2-normalized ROI features (1152-dim) and top-K patch features
4. Saves per-sample `.pt` files and updates `visual_feature_path` in the JSON

The extraction supports **resumption**: existing `.pt` files are automatically skipped.

Each `.pt` file contains:
- `roi_feature`: [1152] L2-normalized ROI representation
- `top_k_features`: [K, 1152] top-K most relevant patch features
- `method`: "fullimg" or "crop" (which strategy was used)
- `mask_ratio`: fraction of image covered by the lesion mask

## Training

### Data Format

Each training sample should be a JSON object:

```json
{
    "id": "sample_001",
    "image_path": "/path/to/image.png",
    "conversations": [
        {"from": "user", "value": "<image>\nIs there a lesion in the left lung?"},
        {"from": "assistant", "value": "<latent><latent>Yes, there is a ..."}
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

## Interpreting Latent Reasoning

VITAL's latent tokens encode implicit reasoning that can be decoded back into human-interpretable forms through two channels.

![Interpretation Example](./assets/decode.png)

### Text Decoding

The auxiliary text decoder translates latent hidden states back into natural language reasoning:

```python
from decoder import decode_latent_to_text

texts = decode_latent_to_text(model, latent_hidden_states, tokenizer)
# texts = ["The cardiac silhouette appears enlarged...", "Measuring the ratio..."]
```

### Visual Decoding

The visual projector maps latent states to vision feature space, revealing which image regions the model attends to:

```python
from decoder import decode_latent_to_heatmap

heatmaps, features = decode_latent_to_heatmap(
    model, latent_hidden_states, image,
    vision_encoder_path="/path/to/MedSigLIP",
    save_dir="./heatmaps",
)
```

This produces per-step cosine similarity heatmaps and top-K attention maps overlaid on the original image.

### CLI Tool

A complete interpretation pipeline is available as a command-line tool:

```bash
python -m decoder.interpret \
    --base_model /path/to/Qwen3-VL-8B \
    --checkpoint /path/to/vital_final \
    --vision_encoder /path/to/MedSigLIP \
    --image /path/to/xray.png \
    --question "Is there cardiomegaly?" \
    --latent_steps 2 \
    --output_dir ./interpretation_output \
    --gpu 0
```

Output structure:
```
interpretation_output/
├── interpretation.json       # Decoded texts + metadata
└── heatmaps/
    ├── similarity_step1.png  # Cosine similarity overlay (step 1)
    ├── similarity_step2.png  # Cosine similarity overlay (step 2)
    ├── similarity_average.png
    ├── topk_step1.png        # Top-K attention overlay (step 1)
    └── topk_step2.png        # Top-K attention overlay (step 2)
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
@inproceedings{li-etal-2026-vital,
    title = "{VITAL}: Visual-Semantic Dual Supervision for Enhanced and Interpretable Latent Reasoning in Medical {MLLM}s",
    author = "Li, Qiaoru  and
      Liang, Shaotian  and
      Chen, Jintao  and
      Sun, Haoran  and
      Cai, Yuxiang  and
      Yin, Jianwei  and
      Jiang, Yankai",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.97/",
    doi = "10.18653/2026.emnlp-main.97",
    pages = "2267--2294",
    ISBN = "979-8-89176-459-0",
    abstract = "Latent reasoning enables reasoning over continuous hidden states rather than explicit tokens, avoiding the language bottleneck and inference overhead of chain-of-thought for medical VQA. However, existing methods suffer from modality collapse, insufficient visual supervision, and train-inference mismatch. Moreover, their opaque latent states offer no interpretability, which is critical in clinical applications. We propose VITAL, a latent-space reasoning framework for medical MLLMs with visual-semantic dual supervision: an auxiliary text decoder reconstructs reasoning chains from latent states, while a visual projector regresses ROI features from a frozen, independent medical vision encoder. Both modules are discarded at inference with zero overhead, yet can be re-attached post-hoc for dual interpretability, providing textual and visual explanations of the reasoning process without sacrificing efficiency. We construct a 61K dataset spanning 9 imaging modalities, exceeding prior medical visual latent reasoning datasets by an order of magnitude. Experiments on 7 benchmarks show that VITAL consistently and substantially outperforms the backbone, all latent reasoning baselines, and medical MLLMs trained on far larger data, achieving state-of-the-art results competitive with trillion-parameter proprietary models."
}
```

## License

This project is released under the [MIT License](LICENSE).
