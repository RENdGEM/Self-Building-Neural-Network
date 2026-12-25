"""MNIST (digits) and Fashion-MNIST (clothing), downloaded with pinned checksums and shrunk to 14 x 14 pixels."""
from __future__ import annotations

import gzip
import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np

IMAGES, LABELS = "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"
SOURCES = {
    "digits": ("https://ossci-datasets.s3.amazonaws.com/mnist/", {
        IMAGES: "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
        LABELS: "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"}),
    "clothing": ("https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/", {
        IMAGES: "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
        LABELS: "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845"}),
}


def home() -> Path:
    return Path(os.environ.get("SENET_P_DATA", Path.home() / ".cache" / "senet_p")).expanduser()


def download(name: str) -> Path:
    base, files = SOURCES[name]
    folder = home() / name
    folder.mkdir(parents=True, exist_ok=True)
    for file, digest in files.items():
        path = folder / file
        if not path.exists():
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(base + file, part)
            part.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"{path} does not match its checksum. Delete it and try again.")
    return folder


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    """60,000 images as rows of 196 standardised numbers, and their labels."""
    folder = download(name)
    x = np.frombuffer(gzip.decompress((folder / IMAGES).read_bytes()), np.uint8, offset=16)
    y = np.frombuffer(gzip.decompress((folder / LABELS).read_bytes()), np.uint8, offset=8).astype(np.int64)
    x = x.reshape(-1, 28, 28).astype(np.float32) / 255.0
    x = x.reshape(-1, 14, 2, 14, 2).mean((2, 4)).reshape(-1, 196)
    return (x - x.mean()) / x.std(), y


def synthetic(n: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Ten blurry random patterns with noise. For tests and for trying the code without a download."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 10, n)
    patterns = rng.normal(0, 1, (10, 196)) * rng.uniform(0.2, 1.5, 196)
    x = (patterns[y] + rng.normal(0, 1, (n, 196))).astype(np.float32)
    return (x - x.mean()) / x.std(), y
