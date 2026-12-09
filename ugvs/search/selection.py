import math
import re
from collections import defaultdict


def extract_answer(text):
    text = re.sub(r"<\|[^|\n]+\|>", "", text)
    patterns = [
        r"<answer>\s*(.*?)\s*</answer>",
        r"(?:Final\s+)?Answer\s*:\s*(.+?)(?:\n|$)",
        r"The answer is\s*(.*?)(?:\.|\n|$)",
    ]
    for pattern in patterns:
        matches = list(re.finditer(pattern, text, re.IGNORECASE | re.DOTALL))
        for match in reversed(matches):
            answer = match.group(1).strip()
            if answer:
                return answer
    last_line = text.strip().split("\n")[-1].strip()
    terminal = re.fullmatch(
        r"(?:\(?([A-J])\)?|((?:Yes|No)))\.?",
        last_line,
        re.IGNORECASE,
    )
    if terminal:
        return terminal.group(1) or terminal.group(2)
    return ""


def normalize_answer(answer):
    normalized = re.sub(r"\s+", " ", str(answer)).strip().casefold()
    normalized = normalized.strip(" \t\n\r.,;:!?\"'")
    choice = re.fullmatch(r"(?:option\s+)?\(?([a-j])\)?", normalized)
    if choice:
        return choice.group(1)
    return normalized


def marginalized_selection(paths):
    groups = defaultdict(list)
    representatives = {}
    for p in paths:
        answer = p.answer or ""
        key = normalize_answer(answer)
        if key:
            groups[key].append(p)
            representatives.setdefault(key, answer.strip())
    if not groups:
        return "", 0.0
    scores = {}
    for key, group in groups.items():
        log_sum_exp = _log_sum_exp([p.length_norm_logprob for p in group])
        scores[key] = log_sum_exp
    best_key = max(scores, key=scores.get)
    return representatives[best_key], scores[best_key]


def majority_vote(paths):
    counts = defaultdict(int)
    representatives = {}
    for p in paths:
        answer = p.answer or ""
        key = normalize_answer(answer)
        if key:
            counts[key] += 1
            representatives.setdefault(key, answer.strip())
    if not counts:
        return ""
    max_count = max(counts.values())
    candidates = {a for a, c in counts.items() if c == max_count}
    for p in paths:
        key = normalize_answer(p.answer or "")
        if key in candidates:
            return representatives[key]
    return representatives[next(iter(candidates))]


def best_logprob_path(paths):
    best = None
    best_score = float("-inf")
    for p in paths:
        if p.answer and p.length_norm_logprob > best_score:
            best_score = p.length_norm_logprob
            best = p.answer
    return best or ""


def _log_sum_exp(values):
    if not values:
        return float("-inf")
    max_val = max(values)
    if max_val == float("-inf"):
        return float("-inf")
    return max_val + math.log(sum(math.exp(v - max_val) for v in values))
