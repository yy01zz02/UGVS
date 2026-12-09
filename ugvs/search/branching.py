import math
import numpy as np


def _to_numpy(logits):
    try:
        import torch
        if isinstance(logits, torch.Tensor):
            return logits.detach().to(device="cpu", dtype=torch.float32).numpy()
    except ImportError:
        pass
    if isinstance(logits, np.ndarray):
        return logits
    return np.array(logits)


def _candidate_distribution(logits, candidate_token_ids=None):
    arr = np.asarray(_to_numpy(logits), dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Cannot branch over an empty logit vector")

    if candidate_token_ids is None:
        token_ids = np.arange(arr.size, dtype=np.int64)
    else:
        token_ids = np.asarray(
            sorted({int(token_id) for token_id in candidate_token_ids}),
            dtype=np.int64,
        )
        token_ids = token_ids[(token_ids >= 0) & (token_ids < arr.size)]
        if token_ids.size == 0:
            raise ValueError("No coordinate tokens are present in the model vocabulary")

    candidate_logits = arr[token_ids]
    if not np.all(np.isfinite(candidate_logits)):
        raise ValueError("Candidate logits must be finite")
    max_logit = np.max(candidate_logits)
    shifted = candidate_logits - max_logit
    log_probs = shifted - np.log(np.exp(shifted).sum())
    return token_ids, log_probs


def shannon_entropy(logits, candidate_token_ids=None):
    _, log_probs = _candidate_distribution(logits, candidate_token_ids)
    probs = np.exp(log_probs)
    return float(-np.sum(probs * log_probs))


def compute_branch_width(entropy, remaining_budget):
    if not math.isfinite(entropy) or entropy < 0:
        raise ValueError("entropy must be finite and non-negative")
    if remaining_budget < 0:
        raise ValueError("remaining_budget must be non-negative")
    k0 = max(1, math.ceil(math.exp(entropy)) - 1)
    while k0 > 1 and entropy <= math.log(k0):
        k0 -= 1
    while entropy > math.log(k0 + 1):
        k0 += 1
    k = min(remaining_budget + 1, k0)
    return k, k0


def top_k_tokens(logits, k, candidate_token_ids=None):
    if k < 1:
        raise ValueError("k must be at least 1")
    arr = np.asarray(_to_numpy(logits), dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Model logits must be finite for path scoring")
    token_ids, candidate_log_probs = _candidate_distribution(
        arr, candidate_token_ids
    )
    k = min(k, token_ids.size)
    order = np.argsort(-candidate_log_probs, kind="stable")[:k]
    selected_ids = token_ids[order]

    max_logit = np.max(arr)
    full_log_normalizer = max_logit + np.log(np.exp(arr - max_logit).sum())
    full_log_probs = arr[selected_ids] - full_log_normalizer
    return selected_ids.tolist(), full_log_probs.tolist()
