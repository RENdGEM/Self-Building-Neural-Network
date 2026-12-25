"""Run one network through the stream and write down everything needed to check a claim."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import PRESETS, RigidConfig
from .network import SenetP
from .rigid import RigidNetwork
from .stream import BLOCK, ChangingInputs


def build(preset: str, seed: int, **changes):
    config = PRESETS[preset]
    if isinstance(config, RigidConfig):
        return RigidNetwork(config, seed)
    return SenetP(config.but(**changes) if changes else config, seed)


def run(net, stream: ChangingInputs, never_seen: bool = True) -> dict:
    """Accuracy is measured on every batch before the network learns from it."""
    start, hits, cost, sizes, stored, sets = time.time(), [], [], [], [], []

    def block(situation, meaning):
        n = 0
        for _ in range(BLOCK):
            x, y = stream.batch(situation, meaning)
            n += int((net.learn(x, y) == y).sum())
        return n

    for situation, meaning in stream.blocks():
        hits.append(block(situation, meaning))
        cost.append(net.multiply_adds)
        sizes.append(list(net.neurons))
        stored.append(net.weights_stored)
        sets.append(int(net.selector.current))
    result = dict(hits_per_block=hits, multiply_adds=cost, neurons=sizes, weights_stored=stored, recognised_set=sets,
                  events=[list(e) for e in net.events])
    if never_seen:
        result["never_seen_hits"] = [block(s, m) for s, m in stream.never_seen()]
    result["seconds"] = round(time.time() - start, 1)
    return result


def scores(r: dict) -> dict:
    """The five numbers every comparison reports, in percent, and the cost."""
    a = np.array(r["hits_per_block"]) / 16.0
    return dict(whole=a.mean(), first_3000=a[:30].mean(), last_12000=a[-120:].mean(), after_return=a[-120::10].mean(),
                never_seen=float(np.mean(r["never_seen_hits"])) / 16.0, giga_multiply_adds=r["multiply_adds"][-1] / 1e9,
                weights_at_end=r["weights_stored"][-1], weights_at_peak=max(r["weights_stored"]))


def run_and_save(preset: str, data: str, seed: int, images, labels, out: Path, **changes) -> dict:
    path = Path(out) / data / preset / f"{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    result = run(build(preset, seed, **changes), ChangingInputs(images, labels, seed))
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(result))
    part.replace(path)
    return result
