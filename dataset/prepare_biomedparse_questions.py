# This code is designed for the BiomedParse dataset and may require appropriate modifications for other datasets.

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


FORBIDDEN_IN_QUESTION = [
    "highlight", "highlighted", "mask", "masked", "overlay", "overlaid",
    "annotation", "annotated", "segmentation", "roi", "region of interest",
    "ground truth", "teacher", "student", "label map", "colored region",
    "marked region", "marked area", "guidance"
]

QUESTION_TYPE_WEIGHTS = {
    "yesno": 0.14,
    "identify": 0.18,
    "location": 0.20,
    "describe": 0.24,
    "reasoning": 0.24,
}

TARGET_TYPE_RULES = {
    "lesion_or_finding": [
        "lesion", "tumor", "tumour", "mass", "nodule", "polyp", "cyst",
        "cancer", "neoplasm", "carcinoma", "adenoma", "melanoma", "sarcoma",
        "glioma", "lower-grade glioma", "kidney carcinoma", "malignancy",
        "malignant", "benign tumor", "infection", "infectious", "pneumonia",
        "metastasis", "metastatic", "hemorrhage", "haemorrhage", "edema",
        "oedema", "retinal edema", "infarct", "infarction", "abnormality",
        "finding", "opacity", "consolidation", "calcification", "plaque",
        "aneurysm", "effusion", "necrosis", "abscess", "scar", "fibrosis",
        "thrombus", "embolus", "ulcer", "stone", "calculi"
    ],
    "cell_or_microscopy": [
        "cell", "cells", "nucleus", "nuclei", "nuclear", "cytoplasm",
        "membrane", "mitochondria", "neuron", "neurons", "glia",
        "histology", "histologic", "pathology", "pathological",
        "microscopy", "microscopic", "acini", "acinar", "alveoli",
        "colony", "epithelium", "epithelial", "inflammatory cells"
    ],
    "retinal_structure": [
        "optic cup", "optic disc", "optic disk", "retina", "retinal",
        "macula", "fovea", "fundus vessel", "retinal vessel"
    ],
    "vessel": [
        "artery", "vein", "vessel", "vascular", "aorta", "vena cava",
        "portal vein", "carotid", "coronary", "iliac", "capillary",
        "venous", "arterial"
    ],
    "tissue": [
        "tissue", "parenchyma", "gray matter", "grey matter", "white matter",
        "myocardium", "heart muscle", "endometrium", "stroma", "mucosa",
        "submucosa", "cartilage", "fat", "adipose", "muscle",
        "connective tissue", "marrow", "glandular structure"
    ],
    "sub_anatomical_structure": [
        "ventricle", "atrium", "valve", "septum", "lobe", "lobule",
        "hippocampus", "amygdala", "thalamus", "appendage", "chamber",
        "pelvis", "calyx", "duct", "bronchus", "bronchi", "airway",
        "nerve", "head of", "tail of", "body of", "neck of",
        "hepatic region", "hepatic area", "renal cortex", "renal medulla",
        "fetal head", "pubic symphysis"
    ],
    "organ": [
        "liver", "kidney", "heart", "lung", "brain", "pancreas", "spleen",
        "stomach", "bladder", "uterus", "prostate", "thyroid", "adrenal",
        "esophagus", "oesophagus", "bowel", "colon", "gallbladder",
        "gall bladder", "appendix", "placenta", "ovary", "testis", "testicle",
        "breast"
    ],
}


QUESTION_TEMPLATES = {
    "generic_structure": {
        "yesno": [
            "Is the {target} visible in this {modality_context}?",
            "Does this {modality_context} contain the {target}?",
            "Can the {target} be seen in this image?",
            "Is the {target} present in this slice?",
            "Does the image show the {target}?"
        ],
        "identify": [
            "What anatomical structure is shown in this {modality_context}?",
            "Which anatomical structure is primarily visible in this image?",
            "Please identify the main visible structure in this {modality_context}.",
            "What is the main structure shown in this image?",
            "Please name the visible anatomical structure in this image."
        ],
        "location": [
            "Where is the {target} located in this image?",
            "Please describe the approximate location of the {target} in this {modality_context}.",
            "In which part of the image does the {target} mainly appear?",
            "Which part of the image contains the {target}?",
            "Please indicate the general position of the {target} in this slice."
        ],
        "describe": [
            "Please describe the visible {target} in this {modality_context}.",
            "How would you describe the appearance of the {target} in this slice?",
            "Provide a brief description of the {target} shown in this image.",
            "What does the {target} look like in this image?",
            "Please summarize the shape, position, and appearance of the {target}."
        ],
        "reasoning": [
            "Based on this {modality_context}, please analyze the {target} and provide your observations.",
            "Perform a step-by-step visual inspection of the {target} in this slice.",
            "Please analyze the appearance and location of the {target} in this slice.",
            "Please reason about the location, shape, and visual appearance of the {target}.",
            "Using only visible image evidence, describe the location and appearance of the {target}."
        ],
    },
    "organ": {
        "yesno": [
            "Is the {target} visible in this {modality_context}?",
            "Does this {modality_context} include the {target}?",
            "Can the {target} be seen in this image?",
            "Is the {target} present in this slice?",
            "Does the image show the {target}?"
        ],
        "identify": [
            "What organ is shown in this {modality_context}?",
            "Which organ is primarily visible in this image?",
            "Please identify the visible organ in this {modality_context}.",
            "What organ can be recognized in this image?",
            "Please name the organ shown in this image."
        ],
        "location": [
            "Where is the {target} located in this {modality_context}?",
            "In which part of the image does the {target} mainly appear?",
            "Please indicate the general position of the {target} in this image.",
            "Where can the {target} be found in this slice?",
            "Please describe the location of the {target} relative to nearby anatomy."
        ],
        "describe": [
            "Please describe the visible {target} in this {modality_context}.",
            "What does the {target} look like in this image?",
            "Describe the shape and general appearance of the {target}.",
            "Provide a brief visual description of the {target} in this image.",
            "Please summarize the position and appearance of the {target}."
        ],
        "reasoning": [
            "Please analyze the appearance and location of the {target} in this {modality_context}.",
            "Based on this image, describe the visible characteristics of the {target}.",
            "Please provide a brief reasoning-based description of the {target}.",
            "Using visible image evidence, analyze the {target} in this slice.",
            "Please evaluate the {target} and describe its notable visual features step by step."
        ],
    },
    "sub_anatomical_structure": {
        "yesno": [
            "Is the {target} visible in this {modality_context}?",
            "Does this image show the {target}?",
            "Can the {target} be identified in this slice?",
            "Is the {target} present in this {modality_context}?",
            "Can you confirm whether the {target} appears in this image?"
        ],
        "identify": [
            "Which anatomical structure is visible in this {modality_context}?",
            "Please identify the visible anatomical structure in this image.",
            "What structure is shown in this {modality_context}?",
            "Please name the visible structure in this image.",
            "Which relevant anatomical structure is visible in this slice?"
        ],
        "location": [
            "Where is the {target} located in this image?",
            "In which part of the image does the {target} mainly appear?",
            "Please describe the position of the {target} in this slice.",
            "Where can the {target} be found relative to the surrounding anatomy?",
            "Please indicate the general location of the {target}."
        ],
        "describe": [
            "Please describe the visible {target} in this {modality_context}.",
            "What does the {target} look like in this image?",
            "Describe the shape and visual appearance of the {target}.",
            "How is the {target} presented in this slice?",
            "Provide a brief description of the {target} and its visible boundaries."
        ],
        "reasoning": [
            "Please analyze the appearance and location of the {target} in this slice.",
            "Using visible image evidence, describe the {target} and its relation to nearby structures.",
            "Please provide a step-by-step visual analysis of the {target}.",
            "How can the {target} be distinguished from surrounding anatomy in this image?",
            "Please reason about the location, shape, and appearance of the {target}."
        ],
    },
    "vessel": {
        "yesno": [
            "Is the {target} visible in this {modality_context}?",
            "Does this image contain the {target}?",
            "Can the {target} be seen in this slice?",
            "Is the {target} present in this image?",
            "Can you confirm whether the {target} appears here?"
        ],
        "identify": [
            "Which vascular structure is shown in this {modality_context}?",
            "Please identify the visible vascular structure in this image.",
            "What vessel can be recognized in this slice?",
            "Which vessel is primarily visible in this image?",
            "Please name the visible vessel in this {modality_context}."
        ],
        "location": [
            "Where is the {target} located in this image?",
            "In which part of the image does the {target} mainly run?",
            "Please describe the position of the {target} in this slice.",
            "Where can the {target} be found relative to surrounding structures?",
            "Please localize the {target} in image-space terms."
        ],
        "describe": [
            "Please describe the visible {target} in this {modality_context}.",
            "What does the {target} look like in this image?",
            "Describe the shape, course, and appearance of the {target}.",
            "How is the {target} presented in this slice?",
            "Provide a brief description of the visible {target}."
        ],
        "reasoning": [
            "Please analyze the appearance and location of the {target} in this image.",
            "Using visible image evidence, describe the {target} and its course through the image.",
            "Please provide a reasoning-based description of the visible {target}.",
            "How can the {target} be distinguished from surrounding structures in this slice?",
            "Please reason about the position, shape, and visual appearance of the {target}."
        ],
    },
    "tissue": {
        "yesno": [
            "Is the {target} visible in this {modality_context}?",
            "Can the {target} region be seen in this image?",
            "Does this slice show the {target}?",
            "Is the {target} present in this image?",
            "Can you confirm whether the {target} appears in this slice?"
        ],
        "identify": [
            "Which tissue region is shown in this {modality_context}?",
            "Please identify the visible tissue region in this image.",
            "What tissue is visible in this slice?",
            "Which tissue structure can be recognized in this image?",
            "Please name the visible tissue region."
        ],
        "location": [
            "Where is the {target} located in this image?",
            "In which part of the image does the {target} mainly appear?",
            "Please describe the position of the {target} region in this slice.",
            "Where can the {target} be found relative to surrounding anatomy?",
            "Please indicate the general location of the {target}."
        ],
        "describe": [
            "Please describe the visible {target} region in this {modality_context}.",
            "What visual characteristics can be observed in the {target}?",
            "Describe the appearance of the {target} in this image.",
            "How is the {target} presented in this slice?",
            "Provide a brief visual description of the {target} region."
        ],
        "reasoning": [
            "Please analyze the appearance and location of the {target} in this image.",
            "Using visible image evidence, describe the {target} and its relation to nearby structures.",
            "Please provide a concise reasoning-based description of the {target}.",
            "How can the {target} be visually distinguished in this slice?",
            "Please reason about the location and appearance of the {target}."
        ],
    },
    "lesion_or_finding": {
        "yesno": [
            "Is the {target} visible in this {modality_context}?",
            "Can the {target} be seen in this image?",
            "Does this slice show the {target}?",
            "Is the {target} present in this image?",
            "Can you confirm whether the {target} appears in this slice?"
        ],
        "identify": [
            "What visible finding is shown in this {modality_context}?",
            "Which finding is visible in this image?",
            "Please identify the visible finding in this slice.",
            "What visible abnormal finding is shown in this image?",
            "Please name the visible lesion or finding in this image."
        ],
        "location": [
            "Where is the {target} located in this image?",
            "In which part of the image does the {target} mainly appear?",
            "Please describe the approximate position of the {target} in this slice.",
            "Where can the {target} be found relative to surrounding anatomy?",
            "Please indicate the general location of the {target}."
        ],
        "describe": [
            "Please describe the visible {target} in this {modality_context}.",
            "What does the {target} look like in this image?",
            "Describe the shape and appearance of the {target}.",
            "Provide a brief visual description of the {target}.",
            "Please summarize the position and appearance of the {target}."
        ],
        "reasoning": [
            "Please analyze the appearance and location of the {target} in this image.",
            "Using only visible image evidence, describe the {target} in this slice.",
            "Please provide a reasoning-based description of the visible {target}.",
            "How can the {target} be distinguished from surrounding structures in this image?",
            "Please reason about the location, shape, and visible characteristics of the {target}."
        ],
    },
    "cell_or_microscopy": {
        "yesno": [
            "Is the {target} visible in this {modality_context}?",
            "Can the {target} be seen in this image?",
            "Does this image show the {target}?",
            "Is the {target} present in this image?",
            "Can you confirm whether the {target} appears in this image?"
        ],
        "identify": [
            "What cellular structure is shown in this {modality_context}?",
            "Which microscopic structure is visible in this image?",
            "Please identify the visible cellular structure in this image.",
            "What structure can be recognized in this microscopy image?",
            "Please name the visible structure in this microscopic image."
        ],
        "location": [
            "Where is the {target} located in this image?",
            "In which part of the image does the {target} mainly appear?",
            "Please describe the position of the {target} in this microscopic image.",
            "Where can the {target} be found relative to nearby structures?",
            "Please indicate the general location of the {target}."
        ],
        "describe": [
            "Please describe the visible {target} in this {modality_context}.",
            "What does the {target} look like in this image?",
            "Describe the visible appearance of the {target}.",
            "Provide a brief visual description of the {target}.",
            "How is the {target} presented in this microscopic image?"
        ],
        "reasoning": [
            "Please analyze the appearance and location of the {target} in this image.",
            "Using visible image evidence, describe the {target} and nearby microscopic structures.",
            "Please provide a concise reasoning-based description of the {target}.",
            "How can the {target} be distinguished from surrounding structures in this image?",
            "Please reason about the appearance and position of the {target}."
        ],
    },
    "retinal_structure": {
        "yesno": [
            "Is the {target} visible in this {modality_context}?",
            "Can the {target} be seen in this retinal image?",
            "Does this {modality_context} show the {target}?",
            "Is the {target} present in this image?",
            "Can you confirm whether the {target} appears in this retinal fundus image?"
        ],
        "identify": [
            "Which retinal structure is shown in this {modality_context}?",
            "Please identify the visible retinal structure in this image.",
            "What structure can be recognized in this retinal fundus image?",
            "Which retinal region is primarily visible in this image?",
            "Please name the visible retinal structure."
        ],
        "location": [
            "Where is the {target} located in this retinal image?",
            "In which part of the image does the {target} mainly appear?",
            "Please describe the position of the {target} in this fundus image.",
            "Where can the {target} be found relative to the surrounding retinal structures?",
            "Please indicate the general location of the {target}."
        ],
        "describe": [
            "Please describe the visible {target} in this {modality_context}.",
            "What does the {target} look like in this retinal image?",
            "Describe the shape and appearance of the {target}.",
            "Provide a brief visual description of the {target}.",
            "Please summarize the position and appearance of the {target}."
        ],
        "reasoning": [
            "Please analyze the appearance and location of the {target} in this retinal image.",
            "Using visible image evidence, describe the {target} and nearby retinal structures.",
            "Please provide a reasoning-based description of the visible {target}.",
            "How can the {target} be distinguished from surrounding retinal structures in this image?",
            "Please reason about the location, shape, and visible characteristics of the {target}."
        ],
    },
}


def weighted_choice(weights: Dict[str, float]) -> str:
    return random.choices(list(weights.keys()), weights=list(weights.values()), k=1)[0]


def choose_caption(caption_value: Any) -> str:
    if isinstance(caption_value, list):
        candidates = [str(x).strip() for x in caption_value if str(x).strip()]
        if not candidates:
            return "anatomical structure"
        return sorted(candidates, key=lambda x: (len(x.split()), len(x)))[0]
    text = str(caption_value or "").strip()
    return text if text else "anatomical structure"


def normalize_modal(modal_value: Any, caption_text: str = "") -> str:
    text = str(modal_value or "").strip()
    cap = caption_text.lower()
    low = text.lower()

    if "transperineal ultrasound" in cap or "transperineal sonogram" in cap:
        return "transperineal ultrasound image"
    if "mri-flair" in cap or "flair" in cap:
        return "brain MRI-FLAIR image"
    if "brain mri" in cap:
        return "brain MRI image"
    if "abdominal mri" in cap:
        return "abdominal MRI image"
    if "abdominal ct" in cap or "abdomen ct" in cap:
        return "abdominal CT image"
    if "cardiac ultrasound" in cap or "cardiac sonogram" in cap or "echocardiography" in cap:
        return "cardiac ultrasound image"
    if "cardiac mri" in cap:
        return "cardiac MRI image"
    if low == "mri" or " magnetic resonance" in cap or " mri" in cap:
        return "MRI image"
    if low == "ct" or "computed tomography" in cap or " ct" in cap:
        return "CT image"
    if low in {"x-ray", "xray", "xr"} or "x-ray" in cap or "radiograph" in cap:
        return "X-ray image"
    if "retinal oct" in cap or "oct image" in cap or low in {"oct", "optical coherence tomography"} or "optical coherence tomography" in cap:
        return "retinal OCT image"
    if low in {"fundus", "fundus image"} or "fundus" in cap or "retinal fundus" in cap:
        return "retinal fundus image"
    if low in {"endoscope", "endoscopy", "endoscopic"} or "endoscope" in cap or "endoscopy" in cap:
        return "endoscopic image"
    if low in {"sonogram", "sonography"} or "sonogram" in cap:
        return "sonographic image"
    if "ultrasound" in cap or low in {"ultrasound", "us"}:
        return "ultrasound image"
    if "pathology" in cap or "histology" in cap or "histologic" in cap or low in {"pathology", "histology"}:
        return "pathology image"
    if "microscopy" in cap or "microscopic" in cap or low in {"microscopy"}:
        return "microscopy image"
    if text:
        return f"{text} image"
    return "medical image"


def clean_target_name(caption: str) -> str:
    text = caption.strip()
    text = re.sub(r"\s+", " ", text)
    low = text.lower()


    if "edema" in low and ("retinal oct" in low or "oct" in low):
        return "retinal edema"
    if "oedema" in low and ("retinal oct" in low or "oct" in low):
        return "retinal edema"
    if "infection" in low and "lung" in low:
        return "lung infection"

    if ("kidney carcinoma" in low or ("carcinoma" in low and "kidney" in low)):
        return "kidney carcinoma"
    if ("tumor" in low or "tumour" in low or "neoplasm" in low or "carcinoma" in low) and "breast" in low:
        return "breast tumor"
    if ("tumor" in low or "tumour" in low or "neoplasm" in low) and ("brain" in low or "mri-flair" in low):
        return "brain tumor"
    if "lower-grade glioma" in low or "low grade glioma" in low or "lower grade glioma" in low:
        return "lower-grade glioma"

    if "polyp" in low and "colon" in low:
        return "colon polyp"
    if "optic cup" in low:
        return "optic cup"
    if "optic disc" in low or "optic disk" in low:
        return "optic disc"
    if "hepatic area" in low or "hepatic region" in low:
        return "hepatic region"
    if "heart muscle" in low or "myocardium" in low:
        return "myocardium"
    if "connective tissue cells" in low:
        return "connective tissue cells"
    if "inflammatory cells" in low:
        return "inflammatory cells"
    if "glandular structure" in low:
        return "glandular structure"

    if "fetal head" in low:
        return "fetal head"
    if "public symphysis" in low or "pubic symphysis" in low:
        return "pubic symphysis"


    if "liver" in low and ("abdominal mri" in low or "liver ct" in low or "abdominal ct" in low):
        return "liver"
    if "spleen" in low and ("abdominal mri" in low or "abdominal ct" in low):
        return "spleen"
    if "right kidney" in low:
        return "right kidney"
    if "left kidney" in low:
        return "left kidney"
    if re.search(r"\bkidney\b", low) and ("abdominal mri" in low or "abdominal ct" in low):
        return "kidney"
    if "pancreas" in low and ("abdominal mri" in low or "abdominal ct" in low):
        return "pancreas"
    if "bladder" in low and ("abdominal mri" in low or "abdominal ct" in low):
        return "bladder"


    if "left heart ventricle" in low or "left ventricular" in low or "left ventricle" in low:
        return "left ventricle"
    if "right heart ventricle" in low or "right ventricular" in low or "right ventricle" in low:
        return "right ventricle"
    if "left heart atrium" in low or "left atrial" in low or "left atrium" in low:
        return "left atrium"
    if "right heart atrium" in low or "right atrial" in low or "right atrium" in low:
        return "right atrium"


    for pat in [
        r"\bsegmentation\b", r"\bmask\b", r"\bannotation\b", r"\boverlay\b",
        r"\bhighlighted\b", r"\bhighlight\b", r"\bfocusing on\b",
        r"\bregion of interest\b", r"\broi\b"
    ]:
        text = re.sub(pat, "", text, flags=re.IGNORECASE)


    context_tails = [
        r"\s+in\s+transperineal\s+ultrasound\s+image$",
        r"\s+in\s+transperineal\s+ultrasound$",
        r"\s+in\s+transperineal\s+sonogram$",
        r"\s+in\s+brain\s+mri-?flair$",
        r"\s+in\s+mri-?flair$",
        r"\s+in\s+brain\s+mri$",
        r"\s+in\s+abdominal\s+mri$",
        r"\s+in\s+cardiac\s+ultrasound\s+image$",
        r"\s+in\s+cardiac\s+ultrasound$",
        r"\s+in\s+cardiac\s+sonogram$",
        r"\s+in\s+echocardiography$",
        r"\s+in\s+cardiac\s+magnetic\s+resonance\s+imaging$",
        r"\s+in\s+cardiac\s+mri\s+scan$",
        r"\s+in\s+cardiac\s+mri$",
        r"\s+in\s+cardiac\s+mr$",
        r"\s+in\s+magnetic\s+resonance\s+imaging$",
        r"\s+in\s+mri\s+scan$",
        r"\s+in\s+mri$",
        r"\s+in\s+mr$",
        r"\s+in\s+computed\s+tomography$",
        r"\s+in\s+ct\s+scan$",
        r"\s+in\s+ct\s+imaging$",
        r"\s+in\s+ct$",
        r"\s+in\s+abdominal\s+ct\s+scan$",
        r"\s+in\s+abdominal\s+ct\s+imaging$",
        r"\s+in\s+abdominal\s+ct$",
        r"\s+in\s+abdomen\s+ct$",
        r"\s+in\s+liver\s+ct$",
        r"\s+in\s+lung\s+ct$",
        r"\s+in\s+chest\s+ct$",
        r"\s+in\s+breast\s+ultrasound$",
        r"\s+in\s+breast\s+sonogram$",
        r"\s+in\s+sonogram$",
        r"\s+in\s+ultrasound$",
        r"\s+in\s+chest\s+x-?ray$",
        r"\s+in\s+x-?ray$",
        r"\s+in\s+retinal\s+oct\s+image$",
        r"\s+in\s+retinal\s+oct$",
        r"\s+in\s+oct\s+image$",
        r"\s+in\s+oct$",
        r"\s+in\s+optical\s+coherence\s+tomography$",
        r"\s+in\s+fundus\s+image$",
        r"\s+in\s+retinal\s+fundus\s+image$",
        r"\s+in\s+retinal\s+fundus$",
        r"\s+in\s+fundus$",
        r"\s+in\s+colon\s+endoscope$",
        r"\s+in\s+endoscope$",
        r"\s+in\s+endoscopic\s+image$",
        r"\s+in\s+breast\s+pathology$",
        r"\s+in\s+colon\s+pathology$",
        r"\s+in\s+lung\s+pathology$",
        r"\s+in\s+kidney\s+pathology$",
        r"\s+in\s+pathology$",
        r"\s+in\s+pathology\s+image$",
        r"\s+in\s+microscopy$",
        r"\s+in\s+histology$",
        r"\s+in\s+microscopic\s+image$",
        r"\s+on\s+fundus\s+image$",
        r"\s+on\s+oct\s+image$",
    ]
    for pat in context_tails:
        text = re.sub(pat, "", text, flags=re.IGNORECASE)


    leading_phrases = [
        r"^transperineal\s+ultrasound\s+of\s+the\s+",
        r"^transperineal\s+sonogram\s+of\s+the\s+",
        r"^brain\s+mri-?flair\s+of\s+the\s+",
        r"^brain\s+mri\s+of\s+the\s+",
        r"^abdominal\s+mri\s+of\s+the\s+",
        r"^abdominal\s+ct\s+of\s+the\s+",
        r"^cardiac\s+ultrasound\s+of\s+the\s+",
        r"^cardiac\s+sonogram\s+of\s+the\s+",
        r"^echocardiography\s+of\s+the\s+",
        r"^cardiac\s+mri\s+of\s+the\s+",
        r"^mri\s+of\s+the\s+",
        r"^ct\s+of\s+the\s+",
        r"^x-?ray\s+of\s+the\s+",
        r"^ultrasound\s+of\s+the\s+",
        r"^sonogram\s+of\s+the\s+",
        r"^microscopy\s+of\s+the\s+",
        r"^histology\s+of\s+the\s+",
        r"^pathology\s+of\s+the\s+",
        r"^endoscopic\s+image\s+of\s+the\s+",
        r"^fundus\s+image\s+of\s+the\s+",
        r"^retinal\s+fundus\s+image\s+of\s+the\s+",
        r"^retinal\s+oct\s+image\s+of\s+the\s+",
    ]
    for pat in leading_phrases:
        text = re.sub(pat, "", text, flags=re.IGNORECASE)

    text = re.sub(r"^[Tt]he\s+", "", text)
    text = re.sub(r"^\s*(visible|shown|showing)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" ,.;:-_/")

    return text.lower() if text else "anatomical structure"


def infer_target_type(target: str, raw_caption: str, modality_context: str) -> str:
    text = f"{target} {raw_caption} {modality_context}".lower()

    for target_type in [
        "lesion_or_finding",
        "cell_or_microscopy",
        "retinal_structure",
        "vessel",
        "tissue",
        "sub_anatomical_structure",
        "organ",
    ]:
        for keyword in TARGET_TYPE_RULES[target_type]:
            if keyword in text:
                return target_type

    if "pathology" in text or "histology" in text or "microscopy" in text:
        return "cell_or_microscopy"
    if "fundus" in text or "retinal" in text:
        return "retinal_structure"
    return "generic_structure"


def sanitize_question(question: str) -> str:
    q = question
    for bad in FORBIDDEN_IN_QUESTION:
        q = re.sub(rf"\b{re.escape(bad)}\b", "", q, flags=re.IGNORECASE)

    q = re.sub(r"\s+", " ", q).strip()
    q = q.replace(" .", ".").replace(" ?", "?").replace(" ,", ",")
    return q


def ensure_conversations(sample: Dict[str, Any]) -> None:
    if "conversations" not in sample or not isinstance(sample["conversations"], list):
        sample["conversations"] = []

    while len(sample["conversations"]) < 2:
        role = "user" if len(sample["conversations"]) == 0 else "assistant"
        sample["conversations"].append({"from": role, "value": ""})

    sample["conversations"][0]["from"] = "user"
    sample["conversations"][1]["from"] = "assistant"


def build_question(sample: Dict[str, Any]) -> Tuple[str, str, str, str]:
    raw_caption = choose_caption(sample.get("caption"))
    target = clean_target_name(raw_caption)
    modality_context = normalize_modal(sample.get("modal"), raw_caption)
    target_type = infer_target_type(target, raw_caption, modality_context)

    qtype = weighted_choice(QUESTION_TYPE_WEIGHTS)
    template_pool = QUESTION_TEMPLATES.get(target_type, QUESTION_TEMPLATES["generic_structure"])
    templates = template_pool.get(qtype, QUESTION_TEMPLATES["generic_structure"][qtype])
    template = random.choice(templates)

    question = template.format(target=target, modality_context=modality_context)
    question = sanitize_question(question)
    return question, qtype, target, target_type


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fill diverse questions by inferring target types from captions."
    )
    parser.add_argument("--input_json", default="train.json", help="Input JSON path.")
    parser.add_argument("--output_json", default="biomedparse_questions.json", help="Output JSON path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--use_image_prefix", action="store_true", default=True, help="Prepend <image> to user question.")
    parser.add_argument("--no_image_prefix", dest="use_image_prefix", action="store_false")
    parser.add_argument("--store_question_meta", action="store_true", default=True, help="Save question_type / target_name / target_type.")
    parser.add_argument("--no_question_meta", dest="store_question_meta", action="store_false")
    args = parser.parse_args()

    random.seed(args.seed)

    input_path = Path(args.input_json)
    output_path = Path(args.output_json)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path.resolve()}")

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Input JSON top-level object must be a list.")

    qtype_stats = {k: 0 for k in QUESTION_TYPE_WEIGHTS.keys()}
    ttype_stats = {k: 0 for k in QUESTION_TEMPLATES.keys()}

    for sample in data:
        if not isinstance(sample, dict):
            continue

        ensure_conversations(sample)
        question, qtype, target, target_type = build_question(sample)

        sample["conversations"][0]["value"] = f"<image>\n{question}" if args.use_image_prefix else question
        sample["conversations"][1]["value"] = ""

        sample["latent_steps"] = 0
        sample["text_reasoning_chain"] = sample.get("text_reasoning_chain", [])
        if not isinstance(sample["text_reasoning_chain"], list):
            sample["text_reasoning_chain"] = []
        sample["visual_feature_path"] = sample.get("visual_feature_path", "")

        if args.store_question_meta:
            sample["question_type"] = qtype
            sample["target_name"] = target
            sample["target_type"] = target_type

        qtype_stats[qtype] = qtype_stats.get(qtype, 0) + 1
        ttype_stats[target_type] = ttype_stats.get(target_type, 0) + 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Done. Wrote {len(data)} samples to: {output_path.resolve()}")
    print("\nQuestion type distribution:")
    for k, v in qtype_stats.items():
        print(f"  {k}: {v}")

    print("\nTarget type distribution:")
    for k, v in ttype_stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
