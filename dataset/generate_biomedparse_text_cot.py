# This code is designed for the BiomedParse dataset and may require appropriate modifications for other datasets.

import argparse
import base64
import copy
import json
import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI


DEFAULT_MODEL = "gpt-5.4"

DEFAULT_INPUT_JSON = "biomedparse_questions.json"
DEFAULT_OVERLAY_DIR = "teacher_images"
DEFAULT_MANIFEST = "teacher_images/manifest.json"
DEFAULT_OUTPUT_JSON = "biomedparse_text_cot.json"




FORBIDDEN_TERMS = [
    "mask", "masked", "masking",
    "overlay", "overlaid",
    "highlight", "highlighted", "highlighting",
    "annotation", "annotated",
    "segmentation", "segmented",
    "roi", "region of interest",
    "ground truth",
    "teacher", "student",
    "hidden", "secret", "privileged", "metadata",
    "class label", "label map", "provided label", "given label", "target label",
    "provided target", "given target", "target_name",
    "marked region", "marked area", "marked structure", "visible mark",
    "guidance mark", "guidance region",
    "colored region", "color overlay", "color-coded",
    "boxed region", "boxed area",
    "arrow", "arrowed",
    "extra cue", "extra guidance",
]

LOCATION_MIXED_TERMS = [
    "patient's right", "patient's left",
    "anatomical right", "anatomical left",
    "radiological convention", "image orientation may be flipped", "flipped orientation",
]

SYSTEM_PROMPT = """You are a teacher model for medical visual reasoning data generation.

You receive:
1. a medical image that may contain teacher-only visual guidance indicating the target region,
2. the correct target identity as teacher-only hidden metadata,
3. the target type,
4. one student-visible user question from the training set.

The target may be an organ, anatomical sub-structure, vessel, tissue, visible finding,
lesion, cell-level structure, retinal structure, or another biomedical structure.

Your job:
- Use the teacher-only information internally to stay correct.
- Write the final answer and reasoning as if produced by a student model that can only see the original unannotated image.
- Produce concise, image-grounded supervision for latent reasoning training.

Rules:
1. Never mention or imply hidden guidance, special marking, annotation, mask, overlay, highlighted area, ROI, label, ground truth, or any extra visual cue.
2. Never say or imply that the correct target was provided beforehand.
3. Base the answer on visible image evidence: location, shape, boundary, extent, density/signal/intensity, texture, and relationship to nearby structures.
4. For lesion/finding targets, you may name the target if it is the given target identity, but do not add unsupported diagnosis, malignancy/benignity, severity, prognosis, or treatment.
5. For spatial questions, use image-space wording only, such as left/right/center/upper/lower part of the image. Do not use patient-left/patient-right or anatomical-left/anatomical-right.
6. Keep the reasoning chain compact and non-redundant. Each step should add useful visual evidence.
7. Return strict JSON only. No markdown, no code fences, no extra explanation.

Return exactly this schema:
{
  "final_answer": "...",
  "reasoning_chain": ["...", "..."]
}
"""

RETRY_APPEND = """
Your previous answer violated the rules or did not match the required format.
Regenerate from scratch.

Strict reminders:
- Do not mention hidden guidance, special marking, mask, overlay, highlight, annotation, segmentation, ROI, label, ground truth, or colored/marked regions.
- Do not add unsupported diagnosis, malignancy/benignity, severity, treatment, or prognosis.
- Use image-space wording only for spatial descriptions.
- Keep the reasoning chain within the requested number of steps.
- Return strict JSON only.
"""

QUESTION_TYPE_GUIDANCE = {
    "yesno": {
        "range_text": "Use exactly 1 reasoning step. This is a simple visual confirmation question.",
        "min_steps": 1,
        "max_steps": 1,
        "example_question": "Is the left ventricle visible in this cardiac MRI image?",
        "example_answer": {
            "final_answer": "Yes, the left ventricle is visible in this cardiac MRI image.",
            "reasoning_chain": [
                "A rounded cardiac chamber is visible within the heart region, matching the expected appearance of the left ventricle."
            ],
        },
    },
    "identify": {
        "range_text": "Use exactly 1 reasoning step. This is a simple identification question.",
        "min_steps": 1,
        "max_steps": 1,
        "example_question": "Which anatomical structure is visible in this image?",
        "example_answer": {
            "final_answer": "The visible structure is the left ventricle.",
            "reasoning_chain": [
                "The structure appears as a central cardiac chamber with a rounded contour, which is consistent with the left ventricle."
            ],
        },
    },
    "location_choice": {
        "range_text": "Use exactly 1 reasoning step. The final answer must be a full sentence, not a bare word.",
        "min_steps": 1,
        "max_steps": 1,
        "example_question": "Is the target located in the left, right, or center region of the image?",
        "example_answer": {
            "final_answer": "The target is mainly located in the central region of the image.",
            "reasoning_chain": [
                "The visible target lies closer to the middle of the image than to either lateral edge."
            ],
        },
    },
    "location": {
        "range_text": "Use exactly 2 reasoning steps. This is a moderate spatial localization question.",
        "min_steps": 2,
        "max_steps": 2,
        "example_question": "Where is the left ventricle located in this image?",
        "example_answer": {
            "final_answer": "The left ventricle is located near the central part of the cardiac region in the image.",
            "reasoning_chain": [
                "The visible cardiac structures occupy the central portion of the image.",
                "The left ventricle appears as a rounded chamber within this central cardiac region."
            ],
        },
    },
    "describe": {
        "range_text": "Use 2 to 3 reasoning steps. This is a moderate descriptive question.",
        "min_steps": 2,
        "max_steps": 3,
        "example_question": "Please describe the visible retinal edema in this OCT image.",
        "example_answer": {
            "final_answer": "The retinal edema appears as an abnormal retinal region with altered internal reflectivity and localized thickening on this OCT image.",
            "reasoning_chain": [
                "The retinal layers show a localized area with altered reflectivity compared with the surrounding tissue.",
                "The affected region appears thicker and less uniform than adjacent retinal structures."
            ],
        },
    },
    "reasoning": {
        "range_text": "Use 3 to 4 reasoning steps. This is a more difficult visual reasoning or interpretation question.",
        "min_steps": 3,
        "max_steps": 4,
        "example_question": "Please analyze the appearance and location of the breast tumor in this ultrasound image.",
        "example_answer": {
            "final_answer": "The breast tumor appears as a localized abnormal region within the breast ultrasound image, distinguishable from surrounding tissue by its shape, internal appearance, and boundary.",
            "reasoning_chain": [
                "The target is visible as a localized region within the breast tissue rather than a diffuse background pattern.",
                "Its internal echogenic appearance differs from the surrounding tissue.",
                "Its margin and compact extent help separate it from adjacent structures."
            ],
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_json", default=DEFAULT_INPUT_JSON)
    parser.add_argument("--overlay_dir", default=DEFAULT_OVERLAY_DIR)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--output_json", default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max_samples", type=int, default=0,
                        help="0 means process all unfinished samples. Positive integer means only first N unfinished samples.")
    parser.add_argument("--max_tokens", type=int, default=900)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max_retries", type=int, default=4)
    parser.add_argument("--checkpoint_every", type=int, default=5)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", dest="resume", action="store_false")
    parser.add_argument("--allow_step_clip", action="store_true", default=False,
                        help="If reasoning steps exceed max_steps, clip to max_steps instead of retrying.")
    return parser.parse_args()


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def encode_image_with_mime(image_path: str) -> str:
    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type or not mime_type.startswith("image"):
        mime_type = "image/png"
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime_type};base64,{b64}"


def normalize_question(question_raw: str) -> str:
    q = str(question_raw or "").strip()
    if q.startswith("<image>"):
        q = q[len("<image>"):].lstrip("\n ").strip()
    return q


def extract_target_name(sample: Dict[str, Any]) -> str:
    target = str(sample.get("target_name", "") or "").strip()
    if target:
        return target
    cap = sample.get("caption", "")
    if isinstance(cap, list):
        return str(cap[0]).strip() if cap else ""
    return str(cap).strip()


def extract_target_type(sample: Dict[str, Any]) -> str:
    return str(sample.get("target_type", "") or "biomedical_target").strip()


def extract_assistant_value(sample: Dict[str, Any]) -> str:
    conv = sample.get("conversations", [])
    if isinstance(conv, list) and len(conv) > 1 and isinstance(conv[1], dict):
        return str(conv[1].get("value", "")).strip()
    return ""


def is_completed_sample(sample: Dict[str, Any]) -> bool:
    assistant_value = extract_assistant_value(sample)
    latent_steps = int(sample.get("latent_steps", 0) or 0)
    chain = sample.get("text_reasoning_chain", [])
    return bool(assistant_value) and latent_steps > 0 and isinstance(chain, list) and len(chain) == latent_steps


def resolve_overlay_path(raw_path: str, overlay_dir: str, cwd: Path) -> str:
    if not raw_path:
        return ""
    p = Path(raw_path)

    if p.is_absolute() and p.exists():
        return str(p)

    candidate = (cwd / p).resolve()
    if candidate.exists():
        return str(candidate)

    candidate = (cwd / raw_path.lstrip("/")).resolve()
    if candidate.exists():
        return str(candidate)

    basename_candidate = (Path(overlay_dir).resolve() / p.name).resolve()
    if basename_candidate.exists():
        return str(basename_candidate)

    return ""


def build_overlay_map(samples: List[Dict[str, Any]], overlay_dir: str, manifest_path: Optional[str]) -> Dict[str, str]:
    overlay_map: Dict[str, str] = {}
    cwd = Path.cwd()
    overlay_dir_resolved = str(Path(overlay_dir).resolve())

    if manifest_path and Path(manifest_path).exists():
        manifest = load_json(manifest_path)
        entries = manifest.get("items") or manifest.get("entries") or manifest.get("samples") if isinstance(manifest, dict) else manifest
        if not isinstance(entries, list):
            entries = []
        for item in entries:
            if not isinstance(item, dict):
                continue
            sid = item.get("id")
            op = item.get("overlay_path") or item.get("overlay")
            if sid and op:
                rp = resolve_overlay_path(str(op), overlay_dir_resolved, cwd)
                if rp:
                    overlay_map[str(sid)] = rp

    overlay_dir_path = Path(overlay_dir_resolved)
    for s in samples:
        sid = str(s.get("id", "")).strip()
        image_path = str(s.get("image_path", "")).strip()
        if not sid or not image_path or sid in overlay_map:
            continue
        stem = Path(image_path).stem
        candidate = overlay_dir_path / f"{stem}_overlay.png"
        if candidate.exists():
            overlay_map[sid] = str(candidate.resolve())

    return overlay_map


def extract_first_json_object(text: str) -> Optional[str]:
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
    return None


def parse_model_json(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    obj_text = extract_first_json_object(text)
    if not obj_text:
        return None, "No valid JSON object found in model output."
    try:
        obj = json.loads(obj_text)
    except Exception as e:
        return None, f"Failed to parse extracted JSON: {e}"
    if not isinstance(obj, dict):
        return None, "Parsed JSON is not an object."
    if "final_answer" not in obj or "reasoning_chain" not in obj:
        return None, "JSON object missing required keys."
    if not isinstance(obj["final_answer"], str):
        return None, "final_answer is not a string."
    if not isinstance(obj["reasoning_chain"], list):
        return None, "reasoning_chain is not a list."
    return obj, None


def find_hits(text: str, terms: List[str]) -> List[str]:
    text_l = text.lower()
    return [t for t in terms if t.lower() in text_l]


def normalize_question_type_name(qtype: str) -> str:
    q = str(qtype or "").strip().lower()
    mapping = {
        "yes_no": "yesno",
        "yes/no": "yesno",
        "identification": "identify",
        "description": "describe",
        "descriptive": "describe",
        "reason": "reasoning",
        "analysis": "reasoning",
    }
    q = mapping.get(q, q)
    return q if q in QUESTION_TYPE_GUIDANCE else ""


def classify_question_type(question: str) -> str:
    q = question.strip().lower()

    if any(p in q for p in ["left, right, or center", "left right or center", "left, right or center"]):
        return "location_choice"

    if q.startswith(("is ", "are ", "do ", "does ", "can ", "could ", "has ", "have ", "was ", "were ")):
        return "yesno"

    reasoning_patterns = [
        "analyze", "evaluate", "examine", "interpretation", "visual findings",
        "what can you observe", "provide your observations", "step by step",
        "step-by-step", "visual inspection", "reasoning-based", "assess",
        "notable visual features", "distinguished from", "using visible image evidence",
        "reason about",
    ]
    describe_patterns = [
        "describe", "description", "brief description", "briefly describe",
        "visual appearance", "appearance", "look like", "what does the",
        "how is the", "how would you describe", "short visual description",
        "shape and extent", "visible boundaries",
    ]
    location_patterns = [
        "where ", "where is", "where does", "which part of the image",
        "in which part", "in which region", "in what area", "general position",
        "general location", "located", "position", "localize",
        "relative to nearby", "relative to surrounding", "mainly appear",
        "mainly located", "mainly lie",
    ]
    identify_patterns = [
        "what organ", "which organ", "please identify", "please name",
        "name the visible", "what anatomical structure", "what structure",
        "which anatomical structure", "which relevant anatomical structure",
        "what visible finding", "which finding", "which tissue",
        "which retinal structure", "which vascular structure",
        "what cellular structure", "what microscopic structure",
    ]

    if any(p in q for p in reasoning_patterns):
        return "reasoning"
    if any(p in q for p in describe_patterns):
        return "describe"
    if any(p in q for p in location_patterns):
        return "location"
    if any(p in q for p in identify_patterns):
        return "identify"
    if q.startswith("what is "):
        return "identify"
    return "identify"


def get_question_type(sample: Dict[str, Any], question: str) -> str:
    saved = normalize_question_type_name(str(sample.get("question_type", "") or ""))
    return saved if saved else classify_question_type(question)


def step_bounds_for_question_type(qtype: str) -> Tuple[int, int]:
    cfg = QUESTION_TYPE_GUIDANCE.get(qtype, QUESTION_TYPE_GUIDANCE["identify"])
    return int(cfg["min_steps"]), int(cfg["max_steps"])


def ensure_sentence(text: str) -> str:
    t = str(text or "").strip()
    if not t:
        return t
    return t if t.endswith((".", "!", "?")) else t + "."


def normalize_final_answer(final_answer: str, question_type: str, target: str) -> str:
    a = ensure_sentence(final_answer)
    target_l = target.lower().strip()

    if question_type != "yesno":
        a = re.sub(r"^(yes|no)\s*,?\s*", "", a, flags=re.I).strip()
        a = ensure_sentence(a)

    if question_type == "identify":
        bare = a.strip().strip(".")
        if len(bare.split()) <= 5 and target_l:
            return ensure_sentence(f"The visible target is the {target_l}")
        return a

    if question_type == "location_choice":
        bare = a.strip().strip(".").lower()
        if bare in {"left", "right", "center", "upper", "lower", "middle"} and target_l:
            return ensure_sentence(f"The {target_l} is mainly located in the {bare} region of the image")
        return a

    if question_type == "location":
        bare = a.strip().strip(".")
        if len(bare.split()) <= 6 and target_l:
            return ensure_sentence(f"The {target_l} is located in the {bare} part of the image")
        return a

    return a


def build_type_guidance_block(question_type: str) -> str:
    cfg = QUESTION_TYPE_GUIDANCE.get(question_type, QUESTION_TYPE_GUIDANCE["identify"])
    example_json = json.dumps(cfg["example_answer"], ensure_ascii=False, indent=2)
    return f"""Question type: {question_type}
Reasoning-step target: {cfg["range_text"]}

High-quality style example:
Question: {cfg["example_question"]}
Desired output style:
{example_json}
"""


def make_user_prompt(question: str, target: str, target_type: str, question_type: str, retry: bool = False) -> str:
    prompt = f"""Teacher-only target identity: {target}
Teacher-only target type: {target_type}

Student-visible user question:
{question}

{build_type_guidance_block(question_type)}

Generate the answer as if only the original unannotated medical image were visible.
Use the teacher-only target identity only to keep the answer correct internally.

Important:
- The target may be an organ, tissue, vessel, lesion/finding, cell-level structure, retinal structure, or general biomedical structure.
- If the target itself is a lesion/finding, it is allowed to name that target.
- Do not add unsupported diagnosis, malignancy/benignity, severity, treatment, or prognosis.
- Do not reveal or imply any hidden visual guidance or label.
- Return strict JSON only."""
    if retry:
        prompt += "\n" + RETRY_APPEND
    return prompt


def call_model(
    client: OpenAI,
    model: str,
    image_path: str,
    target: str,
    target_type: str,
    question: str,
    question_type: str,
    max_tokens: int,
    timeout: int,
    retry: bool = False,
) -> Tuple[str, float]:
    image_data_url = encode_image_with_mime(image_path)

    start = time.time()
    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        max_tokens=max_tokens,
        timeout=timeout,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": make_user_prompt(
                            question=question,
                            target=target,
                            target_type=target_type,
                            question_type=question_type,
                            retry=retry,
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": image_data_url, "detail": "high"}},
                ],
            },
        ],
    )
    elapsed = time.time() - start
    content = response.choices[0].message.content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                txt = item.get("text")
                if txt:
                    parts.append(txt)
            elif isinstance(item, str):
                parts.append(item)
        content = "\n".join(parts)

    return str(content), elapsed


def build_assistant_value(final_answer: str, reasoning_chain: List[str]) -> str:
    return "<latent>" * len(reasoning_chain) + final_answer


def load_resume_samples(input_samples: List[Dict[str, Any]], output_json: str, resume: bool) -> List[Dict[str, Any]]:
    if not resume:
        return copy.deepcopy(input_samples)

    output_path = Path(output_json)
    if not output_path.exists():
        return copy.deepcopy(input_samples)

    try:
        existing = load_json(str(output_path))
    except Exception:
        return copy.deepcopy(input_samples)

    if not isinstance(existing, list):
        return copy.deepcopy(input_samples)

    if len(existing) != len(input_samples):
        return copy.deepcopy(input_samples)

    return existing


def checkpoint_save(output_json: str, working_samples: List[Dict[str, Any]]) -> None:
    save_json(output_json, working_samples)


def main() -> None:
    args = parse_args()

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL")
    model = args.model or DEFAULT_MODEL

    if not api_key:
        raise SystemExit("Missing API key. Set OPENAI_API_KEY or pass --api_key.")
    if not base_url:
        raise SystemExit("Missing base URL. Set OPENAI_BASE_URL or pass --base_url.")

    client = OpenAI(api_key=api_key, base_url=base_url)

    input_samples = load_json(args.input_json)
    if not isinstance(input_samples, list):
        raise SystemExit("input_json must be a top-level list.")

    working_samples = load_resume_samples(input_samples, args.output_json, resume=args.resume)
    if not isinstance(working_samples, list):
        raise SystemExit("Failed to initialize working samples.")

    overlay_map = build_overlay_map(input_samples, args.overlay_dir, args.manifest)
    if not overlay_map:
        raise SystemExit("No overlay images found. Check overlay_dir/manifest.")

    tasks = []
    skipped_no_overlay = 0
    skipped_no_question_or_target = 0

    for idx, sample in enumerate(working_samples):
        sid = str(sample.get("id", "")).strip()
        if not sid:
            continue
        if sid not in overlay_map:
            skipped_no_overlay += 1
            continue

        question = ""
        conv = sample.get("conversations", [])
        if isinstance(conv, list) and conv and isinstance(conv[0], dict):
            question = normalize_question(conv[0].get("value", ""))

        target = extract_target_name(sample)

        if not question or not target:
            skipped_no_question_or_target += 1
            continue

        if is_completed_sample(sample):
            continue

        tasks.append((idx, sample))

    if args.max_samples and args.max_samples > 0:
        tasks = tasks[:args.max_samples]

    total = len(tasks)
    start_time = time.time()

    print(f"Starting generation with model={model} | unfinished_samples={total}", flush=True)
    print(f"Skipped without overlay: {skipped_no_overlay}", flush=True)
    print(f"Skipped without question/target: {skipped_no_question_or_target}", flush=True)

    if total == 0:
        print("No unfinished samples found. Nothing to do.", flush=True)
        checkpoint_save(args.output_json, working_samples)
        return

    success_count = 0
    failure_count = 0

    for task_i, (sample_idx, sample) in enumerate(tasks, start=1):
        sid = str(sample["id"])
        target = extract_target_name(sample)
        target_type = extract_target_type(sample)
        modal = str(sample.get("modal", "")).strip()
        overlay_path = overlay_map.get(sid, "")

        question_raw = str(sample["conversations"][0]["value"])
        question = normalize_question(question_raw)
        question_type = get_question_type(sample, question)
        min_steps, max_steps = step_bounds_for_question_type(question_type)

        print(f"\n[{task_i}/{total}] idx={sample_idx} id={sid} target={target} target_type={target_type} modal={modal}", flush=True)
        print(f"  question_type: {question_type}", flush=True)
        print(f"  target_steps: {min_steps}-{max_steps}", flush=True)
        print(f"  question: {question}", flush=True)
        print(f"  overlay: {overlay_path}", flush=True)

        success = False
        final_obj: Optional[Dict[str, Any]] = None

        for attempt in range(1, args.max_retries + 1):
            print(f"  attempt {attempt}/{args.max_retries} ...", flush=True)
            try:
                raw_output, elapsed = call_model(
                    client=client,
                    model=model,
                    image_path=overlay_path,
                    target=target,
                    target_type=target_type,
                    question=question,
                    question_type=question_type,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    retry=(attempt > 1),
                )

                parsed, parse_error = parse_model_json(raw_output)
                if parse_error:
                    print(f"    parse failed in {elapsed:.1f}s: {parse_error}", flush=True)
                    continue

                final_answer = normalize_final_answer(
                    str(parsed["final_answer"]).strip(),
                    question_type=question_type,
                    target=target,
                )
                reasoning_chain = [str(x).strip() for x in parsed["reasoning_chain"] if str(x).strip()]

                if args.allow_step_clip and len(reasoning_chain) > max_steps:
                    reasoning_chain = reasoning_chain[:max_steps]

                combined_text = final_answer + "\n" + "\n".join(reasoning_chain)
                forbidden_hits = find_hits(combined_text, FORBIDDEN_TERMS)
                location_mixed_hits = find_hits(combined_text, LOCATION_MIXED_TERMS)
                step_bad = not (min_steps <= len(reasoning_chain) <= max_steps)

                if forbidden_hits or location_mixed_hits or step_bad:
                    problems = []
                    if forbidden_hits:
                        problems.append(f"forbidden={forbidden_hits}")
                    if location_mixed_hits:
                        problems.append(f"location_mixed={location_mixed_hits}")
                    if step_bad:
                        problems.append(f"step_range={min_steps}-{max_steps}, got={len(reasoning_chain)}")
                    print(f"    regenerate because: {'; '.join(problems)}", flush=True)
                    continue

                parsed["final_answer"] = final_answer
                parsed["reasoning_chain"] = reasoning_chain
                final_obj = parsed
                success = True
                print(f"    success in {elapsed:.1f}s | latent_steps={len(reasoning_chain)}", flush=True)
                break

            except Exception as e:
                print(f"    exception: {e}", flush=True)

        if success and final_obj is not None:
            reasoning_chain = final_obj["reasoning_chain"]
            final_answer = final_obj["final_answer"]
            latent_steps = len(reasoning_chain)

            working_samples[sample_idx]["conversations"][1]["value"] = build_assistant_value(final_answer, reasoning_chain)
            working_samples[sample_idx]["latent_steps"] = latent_steps
            working_samples[sample_idx]["text_reasoning_chain"] = reasoning_chain

            success_count += 1
        else:
            failure_count += 1

        if task_i % args.checkpoint_every == 0 or task_i == total:
            checkpoint_save(args.output_json, working_samples)
            print(f"  checkpoint saved -> {args.output_json}", flush=True)

    elapsed = time.time() - start_time
    checkpoint_save(args.output_json, working_samples)

    print("\nDone.", flush=True)
    print(f"Newly completed this run: {success_count}", flush=True)
    print(f"Failed this run: {failure_count}", flush=True)
    print(f"Elapsed: {elapsed:.1f}s", flush=True)
    print(f"Saved JSON: {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
