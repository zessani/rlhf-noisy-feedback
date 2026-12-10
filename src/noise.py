import math
import random

NOISE_TYPES = ["none", "random", "hard_pair", "length_bias"]
BISECTION_STEPS = 60


def flip_label(pair: dict) -> dict:
    flipped = dict(pair)
    flipped["chosen"] = "b" if pair["chosen"] == "a" else "a"
    flipped["flipped"] = True
    return flipped


def apply_flips(pairs: list[dict], flip_indices: set[int]) -> list[dict]:
    noisy = []
    for i, pair in enumerate(pairs):
        if i in flip_indices:
            noisy.append(flip_label(pair))
        else:
            noisy.append({**pair, "flipped": False})
    return noisy


def random_flips(n_pairs: int, rate: float, rng: random.Random) -> set[int]:
    return set(rng.sample(range(n_pairs), round(rate * n_pairs)))


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    return math.exp(x) / (1.0 + math.exp(x))


def mean_flip_probability(gaps: list[float], temperature: float) -> float:
    """Mean of sigmoid(-gap / T); grows with T."""
    return sum(sigmoid(-gap / temperature) for gap in gaps) / len(gaps)


def find_temperature(gaps: list[float], target_rate: float) -> float:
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
    gaps = [abs(pair["score_a"] - pair["score_b"]) for pair in pairs]
    temperature = find_temperature(gaps, rate)
    flips = {i for i, gap in enumerate(gaps) if rng.random() < sigmoid(-gap / temperature)}
    return flips, temperature


def longer_reply_rejected(pair: dict) -> bool:
    if pair["len_a"] == pair["len_b"]:
        return False
    longer = "a" if pair["len_a"] > pair["len_b"] else "b"
    return pair["chosen"] != longer


def length_bias_flips(pairs: list[dict], rate: float, rng: random.Random) -> tuple[set[int], float]:
    # Flipping k random candidates equals a labeler that goes by length on a random fraction f of
    # all pairs, with k fixed so the measured flip rate is exactly `rate`. f is for the log only.
    candidates = [i for i, pair in enumerate(pairs) if longer_reply_rejected(pair)]
    n_flips = round(rate * len(pairs))
    if n_flips > len(candidates):
        raise ValueError(f"length_bias can flip at most {len(candidates) / len(pairs):.3f} of the labels")
    length_fraction = rate * len(pairs) / len(candidates)
    return set(rng.sample(candidates, n_flips)), length_fraction


def apply_noise(pairs: list[dict], noise_type: str, rate: float, seed: int) -> tuple[list[dict], dict]:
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
