"""Phrases for things that are not in the picture: what fine-tuned SAM 3 must learn to refuse.

Two pools, each split so that nothing a test asks was trained on or used to pick the checkpoint:

- generic: everyday objects on no table here. A fixed hash sends each word to train (60%), val
  (20%) or test (20%); EVAL_GENERIC words are always test, FIRST_FT words always train.
- hard: the benchmarks' own object names, asked of a family whose tables do not hold them.
  EVAL_HARD (family, word) pairs are never trained.

A name is never asked of a scene that holds it or a lookalike: the LOOKALIKE groups, the plate
every ManiSkill table has, and the ALLOW lists for LIBERO and SimplerEnv. The real SO101 table is
only ever a test family.
"""

from __future__ import annotations

import hashlib

EVAL_GENERIC = [
    "umbrella",
    "guitar",
    "pineapple",
    "sneaker",
    "hammer",
    "candle",
    "bicycle",
    "tennis racket",
]
# none resembles a scene object: round, flat black, cream elongated, stuffed, utensil, bottle
GENERIC = EVAL_GENERIC + [
    "violin",
    "trumpet",
    "piano",
    "accordion",
    "saxophone",
    "harp",
    "surfboard",
    "skis",
    "kite",
    "baseball glove",
    "dumbbell",
    "trophy",
    "tent",
    "boot",
    "sandal",
    "high heels",
    "necktie",
    "scarf",
    "hat",
    "backpack",
    "handbag",
    "suitcase",
    "desk lamp",
    "ceiling fan",
    "chair",
    "sofa",
    "bed",
    "mirror",
    "picture frame",
    "toilet",
    "bathtub",
    "broom",
    "ladder",
    "saw",
    "axe",
    "drill",
    "wrench",
    "pliers",
    "watermelon",
    "strawberry",
    "grapes",
    "broccoli",
    "bird",
    "fish",
    "butterfly",
    "elephant",
    "giraffe",
    "zebra",
    "horse",
    "cow",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "airplane",
    "helicopter",
    "boat",
    "train",
    "tractor",
    "fire hydrant",
    "traffic light",
    "stop sign",
    "mailbox",
    "bench",
    "key",
    "necklace",
    "crown",
    "flag",
]
FIRST_FT = [  # always in the training split; analysis.seg_eval_finetuned's absent check asks these
    "scissors",
    "stapler",
    "toothbrush",
    "wallet",
    "headphones",
    "smartphone",
    "sunglasses",
    "wristwatch",
    "hairbrush",
    "light bulb",
    "tape measure",
    "padlock",
]

MANISKILL = [
    "7up can",
    "banana",
    "bbq sauce",
    "bread",
    "carrot",
    "fast food cup",
    "golf ball",
    "hamburger",
    "ketchup bottle",
    "kitchen shovel",
    "pipe",
    "plant",
    "plastic bottle",
    "toy bear",
    "watering can",
    "zucchini",
]
LIBERO = [
    "alphabet soup",
    "basket",
    "bbq sauce",
    "black bowl",
    "butter",
    "chocolate pudding",
    "cream cheese",
    "ketchup",
    "microwave",
    "milk",
    "moka pot",
    "orange juice",
    "salad dressing",
    "stove",
    "tomato sauce",
    "wine bottle",
    "wine rack",
    "wooden cabinet",
    "yellow and white mug",
]
SIMPLER = [
    "carrot",
    "eggplant",
    "green block",
    "plate",
    "spoon",
    "towel",
    "yellow block",
]
LOOKALIKE = [
    {
        "ketchup bottle",
        "plastic bottle",
        "bbq sauce",
        "salad dressing",
        "wine bottle",
        "ketchup",
    },
    {"7up can", "alphabet soup", "tomato sauce"},
    {"milk", "orange juice", "butter", "cream cheese", "chocolate pudding"},
    {"fast food cup", "yellow and white mug"},
    {"plate", "black bowl"},
    {"green block", "yellow block", "butter"},
    {"spoon", "kitchen shovel"},
    {"basket", "wine rack"},
    {"microwave", "wooden cabinet", "stove"},
]
# held out of training (hard_pool drops them), so an evaluation can ask them as words the model never saw
EVAL_HARD = {
    "ManiSkill": ["eggplant", "moka pot", "towel"],
    "LIBERO": ["eggplant", "hamburger", "watering can"],
    "SimplerEnv": ["moka pot", "hamburger", "watering can"],
    "real": [
        "eggplant",
        "bbq sauce",
        "moka pot",
        "wine bottle",
        "watering can",
        "alphabet soup",
    ],
}
# words only these families' tables can be asked: none of them is on such a table
ALLOW = {
    "LIBERO": [
        "carrot",
        "banana",
        "toy bear",
        "zucchini",
        "golf ball",
        "bread",
        "eggplant",
        "hamburger",
        "watering can",
    ],
    "SimplerEnv": [
        "7up can",
        "banana",
        "bbq sauce",
        "bread",
        "fast food cup",
        "golf ball",
        "ketchup bottle",
        "plastic bottle",
        "toy bear",
        "zucchini",
        "alphabet soup",
        "chocolate pudding",
        "cream cheese",
        "milk",
        "orange juice",
        "tomato sauce",
        "wine bottle",
        "yellow and white mug",
        "ketchup",
        "salad dressing",
        "moka pot",
        "hamburger",
        "watering can",
    ],
}


def family(bank_key: str) -> str:
    if bank_key.startswith("maniskill"):
        return "ManiSkill"
    return "SimplerEnv" if bank_key.startswith("simpler") else "LIBERO"


def generic_split(word: str) -> str:
    if word in EVAL_GENERIC:
        return "test"
    if word in FIRST_FT:
        return "train"
    u = int(hashlib.md5(("neg:" + word).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if u < 0.6 else ("val" if u < 0.8 else "test")


def generic(split: str) -> list[str]:
    return [w for w in GENERIC + FIRST_FT if generic_split(w) == split]


def _blocked(present) -> set[str]:
    out = set(present)
    for group in LOOKALIKE:
        if out & group:
            out |= group
    return out


def hard_pool(fam: str, present, held_out: bool = False) -> list[str]:
    """In-vocabulary names absent from a `fam` table whose prompts are `present`.

    held_out=False: the training pool (EVAL_HARD removed); True: only the EVAL_HARD words.
    """
    if fam == "ManiSkill":  # one object and a plate per table
        cands = sorted(set(MANISKILL) | set(LIBERO) | set(SIMPLER))
        blocked = _blocked(set(present) | {"plate"})
    elif fam in ALLOW:
        cands, blocked = ALLOW[fam], _blocked(present)
    else:
        cands, blocked = EVAL_HARD[fam], set()
    pool = [w for w in cands if w not in blocked]
    evals = set(EVAL_HARD[fam])
    return [w for w in pool if (w in evals) == held_out]


assert not set(EVAL_GENERIC) & set(FIRST_FT)
assert all(generic_split(w) == "test" for w in EVAL_GENERIC)
