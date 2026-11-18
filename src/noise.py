"""Label noise for the preference pairs: flip some "chosen" labels before training.

Only the training labels are noised; eval never sees any of this. Three noise types:

    random       flip exactly round(rate * N) labels, chosen uniformly at random.
    hard_pair    a Bradley-Terry-style labeler: flip each pair with probability
                     P(flip) = sigmoid(-gap / T),   gap = |score_a - score_b|  (judge log-odds)
                 so pairs the judge finds close are flipped more often. T is found by
                 bisection so that the mean P(flip) over the pairs equals `rate`.
    length_bias  the labeler prefers the longer reply on some pairs. Only pairs where the
                 judge chose the shorter reply can be flipped by this; exactly round(rate * N)
                 of them are flipped, so the measured flip rate is `rate`. This equals a
                 labeler that prefers the longer reply on a fraction f = rate / q of all
                 pairs, where q is the share of pairs whose longer reply the judge rejected.

Every call returns the measured flip rate, which each run saves next to its results.
"""

import math
import random

NOISE_TYPES = ["none", "random", "hard_pair", "length_bias"]
BISECTION_STEPS = 60  # halves the bracket for T 60 times: far below any precision that matters


def flip_label(pair: dict) -> dict:
    """A copy of the pair with its "chosen" label flipped ("a" <-> "b") and "flipped" set to True."""
    flipped = dict(pair)
    flipped["chosen"] = "b" if pair["chosen"] == "a" else "a"
    flipped["flipped"] = True
    return flipped


def apply_flips(pairs: list[dict], flip_indices: set[int]) -> list[dict]:
    """Copies of the pairs, with the labels at flip_indices flipped. Every pair gets a "flipped" field.

    Inputs: N pairs, the indices to flip. Output: N new pair dicts (the inputs are not changed).
    """
    noisy = []
    for i, pair in enumerate(pairs):
        if i in flip_indices:
            noisy.append(flip_label(pair))
        else:
            noisy.append({**pair, "flipped": False})
    return noisy


def random_flips(n_pairs: int, rate: float, rng: random.Random) -> set[int]:
    """Indices of exactly round(rate * n_pairs) pairs, picked uniformly at random."""
    return set(rng.sample(range(n_pairs), round(rate * n_pairs)))


def sigmoid(x: float) -> float:
    """The logistic function 1 / (1 + e^-x), in a form that cannot overflow.

    For x < 0 it uses the equal form e^x / (1 + e^x), so exp never sees a large
    positive number (that happens when T is tiny and -gap / T is very negative).
    """
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    return math.exp(x) / (1.0 + math.exp(x))


def mean_flip_probability(gaps: list[float], temperature: float) -> float:
    """Mean over pairs of P(flip) = sigmoid(-gap / T). Grows from 0 (T -> 0) towards 0.5 (T -> infinity)."""
    return sum(sigmoid(-gap / temperature) for gap in gaps) / len(gaps)


def find_temperature(gaps: list[float], target_rate: float) -> float:
    """The T at which the mean flip probability sigmoid(-gap / T) equals target_rate, by bisection.

    The mean flip probability only grows with T, so we first double an upper bound
    until it overshoots the target, then halve the bracket [low, high] around it.
    Inputs: the N score gaps (>= 0), a target rate in (0, 0.5). Output: T.
    """
    if not 0 < target_rate < 0.5:
        raise ValueError(f"hard_pair needs a flip rate in (0, 0.5), got {target_rate}")
    low, high = 0.0, 1.0
    while mean_flip_probability(gaps, high) < target_rate:
        low, high = high, 2 * high
    for _ in range(BISECTION_STEPS):
        mid = (low + high) / 2
        if mean_flip_probability(gaps, mid) < target_rate:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def hard_pair_flips(pairs: list[dict], rate: float, rng: random.Random) -> tuple[set[int], float]:
    """Flip each pair with probability sigmoid(-gap / T), with T set so the mean probability is `rate`.

    Inputs: N pairs (with judge scores score_a, score_b), the target rate, the RNG.
    Outputs: the indices to flip, and T.
    """
    gaps = [abs(pair["score_a"] - pair["score_b"]) for pair in pairs]
    temperature = find_temperature(gaps, rate)
    flips = {i for i, gap in enumerate(gaps) if rng.random() < sigmoid(-gap / temperature)}
    return flips, temperature


def longer_reply_rejected(pair: dict) -> bool:
    """True if the two replies differ in length and the judge chose the shorter one."""
    if pair["len_a"] == pair["len_b"]:
        return False
    longer = "a" if pair["len_a"] > pair["len_b"] else "b"
    return pair["chosen"] != longer


def length_bias_flips(pairs: list[dict], rate: float, rng: random.Random) -> tuple[set[int], float]:
    """Flip exactly round(rate * N) of the pairs where the judge rejected the longer reply.

    After the flip, the longer reply is the chosen one. Pairs of equal length are never flipped.
    Inputs: N pairs (with token lengths len_a, len_b), the target rate, the RNG.
    Outputs: the indices to flip, and f = the share of all pairs on which the labeler
    goes by length (rate / q, q = share of pairs where the longer reply was rejected).
    """
    # Flipping k random candidates is the same as "the labeler goes by length on a random
    # fraction f of all pairs" (only pairs whose longer reply lost change), with k fixed
    # so the measured flip rate is exactly `rate`. f is computed for the log only.
    candidates = [i for i, pair in enumerate(pairs) if longer_reply_rejected(pair)]
    n_flips = round(rate * len(pairs))
    if n_flips > len(candidates):
        raise ValueError(f"length_bias can flip at most {len(candidates) / len(pairs):.3f} of the labels")
    length_fraction = rate * len(pairs) / len(candidates)  # f = rate / q
    return set(rng.sample(candidates, n_flips)), length_fraction


def apply_noise(pairs: list[dict], noise_type: str, rate: float, seed: int) -> tuple[list[dict], dict]:
    """Flip some "chosen" labels according to the noise type.

    Inputs: N clean pairs (from data/train_pairs.jsonl), the noise type (see NOISE_TYPES),
    the rate (random: fraction flipped; hard_pair and length_bias: target flip rate),
    the seed (the run seed: each seed flips different pairs).
    Outputs: N new pairs, each with a "flipped" field, and stats: the measured flip rate,
    plus T for hard_pair and f for length_bias.
    """
    rng = random.Random(seed)
    stats = {"noise_type": noise_type, "noise_rate": rate}
    if noise_type == "none":
        if rate != 0:
            raise ValueError("noise_type none needs noise_rate 0")
        flips = set()
    elif noise_type == "random":
        flips = random_flips(len(pairs), rate, rng)
    elif noise_type == "hard_pair":
        flips, stats["temperature"] = hard_pair_flips(pairs, rate, rng)
    elif noise_type == "length_bias":
        flips, stats["length_fraction"] = length_bias_flips(pairs, rate, rng)
    else:
        raise ValueError(f"Unknown noise_type {noise_type!r}; expected one of {NOISE_TYPES}")
    stats["measured_flip_rate"] = len(flips) / len(pairs)
    return apply_flips(pairs, flips), stats
