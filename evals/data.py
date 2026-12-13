"""Evaluation data: the pinned public dataset (SMS only) plus the hand-built SG and adversarial slices."""

import csv
import random
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Literal

DATASET = "rasheq/scam-shield-sms"
REVISION = "596ea9aab799041e8629e77b22e43909c008bc36"
DATA_DIR = Path(__file__).parent / "data"
SAMPLES = {"test_1000": ("test", 1000), "test_300": ("test", 300), "test_50": ("test", 50),
           "train_2000": ("train", 2000)}
SETS = ("test", "test_1000", "test_300", "test_50", "train_2000", "val", "sg", "adversarial")


@dataclass(frozen=True)
class Message:
    id: str
    text: str
    sender: str
    label: str
    family: str
    origin: str

    @property
    def is_scam(self) -> bool:
        return self.label == "scam"


def load_public(split: Literal["train", "val", "test"]) -> list[Message]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, f"{split}.csv", repo_type="dataset", revision=REVISION)
    with open(path, encoding="utf-8", newline="") as f:
        # Ids use the row index in the unfiltered file so they stay stable.
        return [Message(f"{split}-{i}", r["text"], "Unknown", r["label"], r["family"], r["origin"])
                for i, r in enumerate(csv.DictReader(f)) if r["channel"] == "sms"]


def load_slice(name: Literal["sg", "adversarial"]) -> list[Message]:
    path = DATA_DIR / ("sg_slice.csv" if name == "sg" else "adversarial.csv")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    unverified = [r["id"] for r in rows if r["verified"].strip().lower() != "yes"]
    if unverified:
        raise ValueError(f"{name} slice has unverified rows: {', '.join(unverified)}")
    return [Message(r["id"], r["text"], r["sender"] or "Unknown", r["label"], r["scam_type"], name) for r in rows]


def stratified_sample(msgs: list[Message], n: int, seed: int = 42) -> list[Message]:
    rng = random.Random(seed)
    keyed = sorted(msgs, key=lambda m: (m.label, rng.random()))  # one fixed random key per message
    out = []
    for _, group in groupby(keyed, key=lambda m: m.label):
        group = list(group)
        out += group[: round(n * len(group) / len(msgs))]  # monotone in n, so smaller samples nest
    return out


def load_set(name: str) -> list[Message]:
    if name in ("sg", "adversarial"):
        return load_slice(name)
    if name not in SAMPLES:
        return load_public(name)
    split, n = SAMPLES[name]
    msgs = load_public(split)
    ids_file = DATA_DIR / "samples" / f"{name}.txt"
    if ids_file.exists():
        by_id = {m.id: m for m in msgs}
        return [by_id[i] for i in ids_file.read_text().split()]
    sample = stratified_sample(msgs, n)
    ids_file.parent.mkdir(exist_ok=True)
    ids_file.write_text("\n".join(m.id for m in sample) + "\n")
    return sample
