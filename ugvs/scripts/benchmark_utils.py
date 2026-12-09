import os
import re
import json
import time
import math
import torch
from PIL import Image
from tqdm import tqdm
from ugvs.config import UGVSConfig
from ugvs.search.engine import UGVSEngine


BENCHMARK_PROMPTS = {
    "MMMU": (
        "You are an expert at answering university-level questions across multiple "
        "disciplines. Examine the image carefully. Read the question and all options. "
        "Think step by step about the visual evidence, then select the single best answer.\n\n"
        "Question: {question}\n\n{options}\n\n"
        "Answer with the letter of the correct option."
    ),
    "MMMU-Pro": (
        "You are given a challenging multiple-choice question that requires careful "
        "visual inspection. Many questions cannot be solved from text alone. "
        "Look closely at the image and reason step by step.\n\n"
        "Question: {question}\n\nOptions:\n{options}\n\n"
        "Your final answer should be a single letter corresponding to the correct choice."
    ),
    "MMStar": (
        "Study the given image and answer the following multi-choice question. "
        "Provide your reasoning and then give the final answer.\n\n"
        "Question: {question}\n\nChoices:\n{options}\n\n"
        "Answer:"
    ),
    "VStar": (
        "You need to find specific visual details in a high-resolution image. "
        "Look carefully at the entire image. The answer may depend on a small region "
        "that requires close inspection.\n\n"
        "Question: {question}\n\n"
        "Reason step by step, describing where in the image the relevant evidence is located."
    ),
    "MathVerse": (
        "Solve the following math problem. The image contains a diagram or equation "
        "that is essential for the solution. Analyze the visual information carefully, "
        "then solve step by step.\n\n"
        "Problem: {question}\n\n"
        "Show your work and provide the final answer."
    ),
    "MathVista": (
        "You are solving a mathematical reasoning task that requires visual understanding. "
        "The image contains charts, geometric figures, or mathematical notation. "
        "Read all visual elements, reason step by step, and produce the final answer.\n\n"
        "Question: {question}\n\n{options}\n\n"
        "Let's think step by step."
    ),
    "Video-MME": (
        "You are shown frames sampled from a video. Watch the visual sequence carefully "
        "and answer the question based on the temporal visual evidence.\n\n"
        "Question: {question}\n\nOptions:\n{options}\n\n"
        "Answer with the letter of the correct option."
    ),
    "MVBench": (
        "The following frames are sampled from a video clip. Observe the visual content "
        "across frames and answer the question.\n\n"
        "Question: {question}\n\nOptions:\n{options}\n\n"
        "Answer:"
    ),
}


def build_benchmark_prompt(question, options, benchmark_name):
    template = BENCHMARK_PROMPTS.get(benchmark_name, "{question}")
    options_text = ""
    if options:
        if benchmark_name in ("MMMU", "MMMU-Pro"):
            labels = [chr(65 + i) for i in range(len(options))]
            options_text = "\n".join(
                f"{labels[i]}. {opt}" for i, opt in enumerate(options)
            )
        elif benchmark_name in ("MMStar", "Video-MME", "MVBench"):
            labels = [chr(65 + i) for i in range(len(options))]
            options_text = "\n".join(
                f"({labels[i]}) {opt}" for i, opt in enumerate(options)
            )
        else:
            labels = [chr(65 + i) for i in range(len(options))]
            options_text = "\n".join(
                f"{labels[i]}. {opt}" for i, opt in enumerate(options)
            )
    return template.format(question=question, options=options_text)


def load_vlm_backend(model_name, model_path, device, torch_dtype):
    model_name_lower = model_name.lower()
    if "qwen2.5-vl" in model_name_lower or "qwen2.5vl" in model_name_lower:
        from ugvs.vlm.qwen25_vl import Qwen25VLBackend
        return Qwen25VLBackend(model_path, device=device, torch_dtype=torch_dtype)
    elif "qwen3-vl" in model_name_lower or "qwen3vl" in model_name_lower:
        from ugvs.vlm.qwen3_vl import Qwen3VLBackend
        return Qwen3VLBackend(model_path, device=device, torch_dtype=torch_dtype)
    else:
        raise ValueError(f"Unsupported model: {model_name}")


def build_engine(model_name, model_path, config, device, dtype_str):
    if dtype_str == "bfloat16":
        torch_dtype = torch.bfloat16
    elif dtype_str == "float16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32
    vlm = load_vlm_backend(model_name, model_path, device, torch_dtype)
    engine = UGVSEngine(vlm, config)
    return engine


def load_config_from_args(args):
    config = UGVSConfig()
    if getattr(args, "config", None):
        with open(args.config, "r") as f:
            config_dict = json.load(f)
        config = UGVSConfig.from_dict(config_dict)
    overrides = {}
    for key in [
        "branch_budget", "max_grounding_steps", "coordinate_type",
        "selection_method", "temperature",
    ]:
        val = getattr(args, key, None)
        if val is not None:
            overrides[key] = val
    config.merge_overrides(overrides)
    return config


def add_common_args(parser):
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--branch_budget", type=int, default=None)
    parser.add_argument("--max_grounding_steps", type=int, default=None)
    parser.add_argument("--coordinate_type", type=str, default=None)
    parser.add_argument("--selection_method", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_repeats", type=int, default=1)
    return parser


def resolve_image_path(image_path, data_path, json_dir):
    candidates = []
    if os.path.isabs(image_path):
        candidates.append(image_path)
    candidates.extend([
        os.path.join(json_dir, image_path),
        os.path.join(data_path, image_path),
    ])
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def load_image_safe(image_path, data_path, json_dir=""):
    resolved = resolve_image_path(image_path, data_path, json_dir)
    if resolved is None:
        return None
    try:
        return Image.open(resolved).convert("RGB")
    except Exception:
        return None


def sample_video_frames(frame_paths, num_frames, frame_root):
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    resolved = []
    for fp in frame_paths:
        full = fp if os.path.isabs(fp) else os.path.join(frame_root, fp)
        if os.path.exists(full):
            resolved.append(full)
    if not resolved:
        return []
    if len(resolved) <= num_frames:
        return [Image.open(p).convert("RGB") for p in resolved]
    if num_frames == 1:
        return [Image.open(resolved[len(resolved) // 2]).convert("RGB")]
    indices = [int(i * (len(resolved) - 1) / (num_frames - 1)) for i in range(num_frames)]
    return [Image.open(resolved[i]).convert("RGB") for i in indices]


def merge_frames_to_grid(frames, max_cols=4):
    if not frames:
        return None
    if len(frames) == 1:
        return frames[0]
    n = len(frames)
    cols = min(n, max_cols)
    rows = math.ceil(n / cols)
    w, h = frames[0].size
    grid = Image.new("RGB", (w * cols, h * rows))
    for i, frame in enumerate(frames):
        r, c = i // cols, i % cols
        grid.paste(frame.resize((w, h)), (c * w, r * h))
    return grid


def run_benchmark(engine, samples, output_path, benchmark_name):
    all_results = []
    correct = 0
    total = 0
    total_time = 0.0
    total_paths = 0

    for item in tqdm(samples, desc=benchmark_name):
        image = item.get("image")
        question = item.get("question", "")
        ground_truth = item.get("answer", "")
        answer_type = item.get("answer_type", "exact")
        original_index = item.get("index", total)

        if image is None:
            all_results.append({
                "index": original_index,
                "question": question,
                "predicted": "",
                "ground_truth": ground_truth,
                "correct": False,
                "num_paths": 0,
                "elapsed": 0.0,
                "error": "image_not_found",
            })
            total += 1
            continue

        start_time = time.time()
        answer, _paths, stats = _run_single(engine, image, question)
        elapsed = time.time() - start_time

        is_correct = _check_answer(answer, ground_truth, answer_type)
        if is_correct:
            correct += 1
        total += 1
        total_time += elapsed
        total_paths += stats.get("num_paths", 0)

        all_results.append({
            "index": original_index,
            "question": question,
            "predicted": answer,
            "ground_truth": ground_truth,
            "correct": is_correct,
            "num_paths": stats.get("num_paths", 0),
            "elapsed": elapsed,
        })

    accuracy = correct / total if total > 0 else 0.0
    summary = {
        "benchmark": benchmark_name,
        "accuracy": round(accuracy, 6),
        "correct": correct,
        "total": total,
        "avg_time_sec": round(total_time / total, 3) if total > 0 else 0.0,
        "avg_paths": round(total_paths / total, 2) if total > 0 else 0.0,
        "results": all_results,
    }

    if output_path:
        output_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(output_dir, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(summary, f, indent=2)

    return summary


def _run_single(engine, image, question):
    if image is None:
        return "", [], {"num_paths": 0, "budget_used": 0}
    answer, paths, stats = engine.search(image, question)
    return answer, paths, stats


def _check_answer(predicted, ground_truth, answer_type):
    if not predicted or not ground_truth:
        return False

    pred = str(predicted).strip()
    gt = str(ground_truth).strip()

    if answer_type == "multiple_choice":
        pred_letter = _extract_choice(pred)
        gt_letter = _extract_choice(gt)
        if pred_letter and gt_letter:
            return pred_letter == gt_letter
        pred_lower = pred.lower().rstrip(".")
        gt_lower = gt.lower().rstrip(".")
        return pred_lower == gt_lower

    if answer_type == "numeric":
        return _match_numeric(pred, gt)

    pred_lower = pred.lower().rstrip(".")
    gt_lower = gt.lower().rstrip(".")
    if pred_lower == gt_lower:
        return True
    return False


def _extract_choice(text):
    patterns = [
        r"(?:answer\s*(?:is|:)?\s*)([A-J])",
        r"(?:option\s*)([A-J])",
        r"\b([A-J])\b(?=\s*(?:\)|\.|$|\n))",
        r"\(([A-J])\)",
        r"^([A-J])[\.\)\s]",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return matches[-1].upper()
    single = re.findall(r"\b([A-J])\b", text)
    if len(single) == 1:
        return single[0].upper()
    return None


def _match_numeric(pred, gt):
    pred_nums = re.findall(r"-?[\d,]+(?:\.[\d]+)?(?:e[+-]?\d+)?", pred)
    gt_nums = re.findall(r"-?[\d,]+(?:\.[\d]+)?(?:e[+-]?\d+)?", gt)
    if not pred_nums or not gt_nums:
        return False
    try:
        p = float(pred_nums[-1].replace(",", ""))
        g = float(gt_nums[-1].replace(",", ""))
        if abs(g) < 1e-8:
            return abs(p - g) < 1e-6
        return abs(p - g) / max(abs(g), 1.0) < 1e-4
    except (ValueError, OverflowError):
        return False
