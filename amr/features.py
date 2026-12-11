"""Frozen BEATs features: (N, 8, 768) per clip, max pooled over time."""
from __future__ import annotations

import sys
from pathlib import Path

import librosa
import numpy as np
import torch
from tqdm.auto import tqdm

from .constants import CLIP_SECONDS, COMPONENT_DIM, N_COMPONENTS, SR

BEATS_DIR = Path(__file__).resolve().parent.parent / "beats"


def load_audio(path: Path) -> np.ndarray:
    """Mono 16 kHz waveform, cropped or zero padded to CLIP_SECONDS."""
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    n = SR * CLIP_SECONDS
    return (y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))).astype(np.float32)


def load_beats(checkpoint: Path, device: torch.device):
    sys.path.insert(0, str(BEATS_DIR))
    from BEATs import BEATs, BEATsConfig  # noqa: PLC0415

    ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    model = BEATs(BEATsConfig(ckpt["cfg"]))
    model.load_state_dict(ckpt["model"])
    model.requires_grad_(False)
    return model.to(device).eval()


@torch.no_grad()
def extract(model, paths: list[Path], device: torch.device, batch: int = 8) -> np.ndarray:
    out = []
    for i in tqdm(range(0, len(paths), batch), leave=False, unit="batch"):
        wav = torch.from_numpy(np.stack([load_audio(p) for p in paths[i:i + batch]])).to(device)
        tokens = model.extract_features(wav, padding_mask=torch.zeros_like(wav, dtype=torch.bool))[0]
        n, length, d = tokens.shape
        t = length // N_COMPONENTS
        grid = tokens[:, : t * N_COMPONENTS].reshape(n, t, N_COMPONENTS, COMPONENT_DIM)
        out.append(grid.amax(dim=1).float().cpu().numpy())
    return np.concatenate(out)
