import argparse
import json
import os
import re
import time
import torch
from PIL import Image
from tqdm import tqdm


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


def run_single_inference(engine, image, question):
    start_time = time.time()
    answer, paths, stats = engine.search(image, question)
    elapsed = time.time() - start_time
    return answer, paths, stats, elapsed


def run_batch_evaluation(engine, benchmark_data, output_path=None):
    results = []
    correct = 0
    total = 0
    for item in tqdm(benchmark_data, desc="Evaluating"):
        image = item["image"]
        question = item["question"]
        ground_truth = item.get("answer") or item.get("ground_truth", "")
        if image is None:
            answer, _paths, stats, elapsed = (
                "",
                [],
                {"num_paths": 0, "budget_used": 0},
                0.0,
            )
        else:
            answer, _paths, stats, elapsed = run_single_inference(
                engine, image, question
            )
        is_correct = _judge_correctness(answer, ground_truth)
        if is_correct:
            correct += 1
        total += 1
        results.append(
            {
                "index": item.get("index", total - 1),
                "question": question,
                "predicted_answer": answer,
                "ground_truth": ground_truth,
                "correct": is_correct,
                "num_paths": stats.get("num_paths", 0),
                "budget_used": stats.get("budget_used", 0),
                "elapsed_time": elapsed,
            }
        )
    accuracy = correct / total if total > 0 else 0.0
    summary = {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "results": results,
    }
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary


def _judge_correctness(predicted, ground_truth):
    if not predicted or not ground_truth:
        return False
    predicted = str(predicted).strip().casefold()
    ground_truth = str(ground_truth).strip().casefold()
    predicted = predicted.rstrip(" \t\r\n.,;:!?")
    ground_truth = ground_truth.rstrip(" \t\r\n.,;:!?")
    if predicted == ground_truth:
        return True
    choice_pattern = r"(?:answer\s*(?:is|:)?\s*)?\(?([a-j])\)?$"
    pred_choice = re.search(choice_pattern, predicted)
    gt_choice = re.search(choice_pattern, ground_truth)
    if pred_choice and gt_choice:
        return pred_choice.group(1) == gt_choice.group(1)
    numeric_pattern = r"-?[\d,]+(?:\.\d+)?(?:e[+-]?\d+)?"
    pred_numbers = re.findall(numeric_pattern, predicted)
    gt_numbers = re.findall(numeric_pattern, ground_truth)
    if pred_numbers and gt_numbers:
        try:
            pred_value = float(pred_numbers[-1].replace(",", ""))
            gt_value = float(gt_numbers[-1].replace(",", ""))
            return abs(pred_value - gt_value) <= 1e-6 * max(1.0, abs(gt_value))
        except ValueError:
            return False
    return False


def load_benchmark_data(benchmark_path, benchmark_name):
    _ = benchmark_name
    if benchmark_path.endswith(".json"):
        with open(benchmark_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    elif benchmark_path.endswith(".jsonl"):
        raw_data = []
        with open(benchmark_path, "r", encoding="utf-8") as f:
            for line in f:
                raw_data.append(json.loads(line.strip()))
    else:
        raise ValueError(f"Unsupported format: {benchmark_path}")
    processed = []
    benchmark_dir = os.path.dirname(os.path.abspath(benchmark_path))
    for i, item in enumerate(raw_data):
        image_path = item.get("image") or item.get("image_path", "")
        if image_path and not os.path.isabs(image_path):
            image_path = os.path.join(benchmark_dir, image_path)
        if image_path and os.path.exists(image_path):
            image = Image.open(image_path).convert("RGB")
        else:
            image = None
        question = item.get("question") or item.get("text") or item.get("prompt", "")
        answer = item.get("answer") or item.get("ground_truth", "")
        processed.append(
            {
                "index": i,
                "image": image,
                "question": question,
                "answer": answer,
            }
        )
    return processed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--question", type=str, default=None)
    parser.add_argument("--benchmark", type=str, default=None)
    parser.add_argument("--benchmark_name", type=str, default="custom")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--branch_budget", type=int, default=None)
    parser.add_argument("--max_grounding_steps", type=int, default=None)
    parser.add_argument("--coordinate_type", type=str, default=None)
    parser.add_argument("--selection_method", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    args = parser.parse_args()

    from ugvs.config import UGVSConfig

    config = UGVSConfig()
    if args.config:
        with open(args.config, "r") as f:
            config_dict = json.load(f)
        config = UGVSConfig.from_dict(config_dict)
    overrides = {
        "branch_budget": args.branch_budget,
        "max_grounding_steps": args.max_grounding_steps,
        "coordinate_type": args.coordinate_type,
        "selection_method": args.selection_method,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": args.seed,
    }
    config.merge_overrides(overrides)

    if args.dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif args.dtype == "float16":
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    vlm = load_vlm_backend(args.model_name, args.model_path, args.device, torch_dtype)

    from ugvs.search.engine import UGVSEngine

    engine = UGVSEngine(vlm, config)

    if args.benchmark:
        benchmark_data = load_benchmark_data(args.benchmark, args.benchmark_name)
        output_path = args.output or f"results_{args.benchmark_name}.json"
        summary = run_batch_evaluation(engine, benchmark_data, output_path)
        print(f"Accuracy: {summary['accuracy']:.4f} ({summary['correct']}/{summary['total']})")
    elif args.image and args.question:
        image = Image.open(args.image).convert("RGB")
        answer, _paths, stats, elapsed = run_single_inference(
            engine, image, args.question
        )
        print(f"Question: {args.question}")
        print(f"Answer: {answer}")
        print(f"Paths: {stats.get('num_paths', 0)}")
        print(f"Budget used: {stats.get('budget_used', 0)}")
        print(f"Time: {elapsed:.2f}s")
        if args.output:
            result = {
                "question": args.question,
                "answer": answer,
                "statistics": stats,
                "elapsed_time": elapsed,
            }
            os.makedirs(
                os.path.dirname(os.path.abspath(args.output)),
                exist_ok=True,
            )
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
    else:
        parser.error("provide either --image and --question, or --benchmark")


if __name__ == "__main__":
    main()
