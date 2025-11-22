from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch

VOCAB: Tuple[str, ...] = ("A", "T", "G", "C")
TOKEN_TO_IDX = {ch: idx for idx, ch in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)
EPS = 1e-9


def get_device() -> torch.device:
    """
    Prefer MPS on Apple Silicon, fall back to CUDA if available, then CPU.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class WatermarkConfig:
    key: str
    prefix_length: int = 6
    alternate: bool = False
    plain_warmup: int = 0

    def watermark_active(self, step: int) -> bool:
        """
        Decide whether watermarking is applied at a given step (1-indexed over new tokens).
        """
        if step < self.plain_warmup:
            return False
        if self.alternate:
            return ((step - self.plain_warmup) % 2) == 0
        return True


def markov_transition_probs(curr_idx: int, device: torch.device) -> torch.Tensor:
    probs = torch.full((VOCAB_SIZE,), 0.6 / VOCAB_SIZE, device=device, dtype=torch.float32)
    probs[curr_idx] += 0.4
    return probs


def gumbel_from_prefix(prefix_indices: List[int], config: WatermarkConfig, device: torch.device) -> torch.Tensor:
    """
    Deterministic pseudo-random Gumbel noises keyed by the prefix and secret key.
    """
    tail = prefix_indices[-config.prefix_length :]
    prefix_tokens = "".join(VOCAB[idx] for idx in tail)
    material = f"{config.key}|{prefix_tokens}".encode()
    digest = hashlib.sha256(material).digest()
    seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
    rng = np.random.default_rng(seed)
    u = rng.random(VOCAB_SIZE)
    gumbel = -np.log(-np.log(u + EPS))
    return torch.tensor(gumbel, device=device, dtype=torch.float32)


def sample_markov_plain(
    length: int, generator: Optional[torch.Generator] = None, device: Optional[torch.device] = None
) -> str:
    if device is None:
        device = get_device()
    idxs: List[int] = []
    curr = torch.randint(low=0, high=VOCAB_SIZE, size=(1,), generator=generator, device=device).item()
    idxs.append(curr)
    for _ in range(1, length):
        probs = markov_transition_probs(curr, device)
        curr = torch.multinomial(probs, 1, generator=generator).item()
        idxs.append(curr)
    return "".join(VOCAB[i] for i in idxs)


def sample_markov_watermarked(
    length: int,
    config: WatermarkConfig,
    generator: Optional[torch.Generator] = None,
    device: Optional[torch.device] = None,
) -> str:
    if device is None:
        device = get_device()
    idxs: List[int] = []
    curr = torch.randint(low=0, high=VOCAB_SIZE, size=(1,), generator=generator, device=device).item()
    idxs.append(curr)
    for step in range(1, length):
        probs = markov_transition_probs(curr, device)
        if config.watermark_active(step):
            gumbels = gumbel_from_prefix(idxs, config, device)
            logits = torch.log(probs + EPS) + gumbels
            wm_probs = torch.softmax(logits, dim=0)
            curr = torch.multinomial(wm_probs, 1, generator=generator).item()
        else:
            curr = torch.multinomial(probs, 1, generator=generator).item()
        idxs.append(curr)
    return "".join(VOCAB[i] for i in idxs)


def log_likelihood_under_markov(seq: str, device: Optional[torch.device] = None) -> float:
    if device is None:
        device = torch.device("cpu")
    idxs = [TOKEN_TO_IDX[ch] for ch in seq]
    if not idxs:
        return 0.0
    ll = math.log(1.0 / VOCAB_SIZE)
    for t in range(1, len(idxs)):
        prev_idx = idxs[t - 1]
        curr_idx = idxs[t]
        probs = markov_transition_probs(prev_idx, device)
        ll += math.log((probs[curr_idx] + EPS).item())
    return ll


def detection_score(
    seq: str, config: WatermarkConfig, device: Optional[torch.device] = None
) -> Tuple[float, float]:
    """
    Return (raw log-likelihood ratio, normalized z-score approximation).
    """
    if device is None:
        device = torch.device("cpu")
    idxs = [TOKEN_TO_IDX[ch] for ch in seq]
    if len(idxs) < 2:
        return 0.0, 0.0
    raw = 0.0
    used = 0
    for step in range(1, len(idxs)):
        prev_idx = idxs[step - 1]
        curr_idx = idxs[step]
        base_probs = markov_transition_probs(prev_idx, device)
        base_prob = (base_probs[curr_idx] + EPS).item()
        if config.watermark_active(step):
            gumbels = gumbel_from_prefix(idxs[:step], config, device)
            wm_logits = torch.log(base_probs + EPS) + gumbels
            wm_log_probs = torch.log_softmax(wm_logits, dim=0)
            wm_prob = torch.exp(wm_log_probs[curr_idx]).item()
            raw += math.log(wm_prob + EPS) - math.log(base_prob)
            used += 1
    z_score = raw / math.sqrt(max(used, 1))
    return raw, z_score
