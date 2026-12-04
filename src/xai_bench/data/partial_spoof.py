import math
from pathlib import Path

import numpy as np
import torch

from xai_bench.config import AudioConfig

SPLIT_TO_RAW = {"train": "train", "val": "dev", "test": "eval"}


def load_cm_protocol(protocol_path: Path) -> tuple[list[str], list[str]]:
    """Parse PartialSpoof CM protocol into (bonafide_ids, spoof_ids)."""
    bonafide_ids, spoof_ids = [], []
    with open(protocol_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            if parts[4] == "bonafide":
                bonafide_ids.append(parts[1])
            elif parts[4] == "spoof":
                spoof_ids.append(parts[1])
    return bonafide_ids, spoof_ids


def load_segment_labels(segment_labels_dir: Path, raw_split: str, resolution_sec: float) -> dict[str, np.ndarray]:
    """Load PartialSpoof segment-level labels (.npy dict: clip_id -> array where '0'=spoof, '1'=bonafide)."""
    path = segment_labels_dir / f"{raw_split}_seglab_{resolution_sec:g}.npy"
    return np.load(path, allow_pickle=True).item()


def segment_labels_to_gt_mask(
    seg_labels: np.ndarray,
    resolution_sec: float,
    audio_cfg: AudioConfig,
) -> torch.Tensor:
    """Convert 1D segment labels ('0'=spoof, '1'=bonafide) into a 2D (n_mels, n_frames) GT mask."""
    num_samples = int(audio_cfg.clip_duration_sec * audio_cfg.sample_rate)
    n_frames = num_samples // audio_cfg.hop_length + 1
    gt_mask = torch.zeros((audio_cfg.n_mels, n_frames), dtype=torch.float32)

    labels_int = np.asarray(seg_labels, dtype=np.int64)
    frame_times = np.arange(n_frames, dtype=np.float64) * (audio_cfg.hop_length / audio_cfg.sample_rate)
    seg_indices = np.floor(frame_times / resolution_sec).astype(np.int64)
    in_bounds = seg_indices < len(labels_int)

    # PartialSpoof convention: 0 = spoofed, 1 = bonafide -> GT mask: 1.0 = spoofed, 0.0 = bonafide
    is_spoof = np.zeros(n_frames, dtype=bool)
    is_spoof[in_bounds] = labels_int[seg_indices[in_bounds]] == 0
    gt_mask[:, torch.from_numpy(is_spoof)] = 1.0
    return gt_mask


def splice_real_into_real(
    base_wav: torch.Tensor,
    donor_wav: torch.Tensor,
    audio_cfg: AudioConfig,
    min_dur_sec: float,
    max_dur_sec: float,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Splice a random segment from donor bonafide audio into base bonafide audio (boundary control)."""
    num_samples = base_wav.shape[-1]
    margin = int(0.2 * audio_cfg.sample_rate)
    splice_samples = int(float(rng.uniform(min_dur_sec, max_dur_sec)) * audio_cfg.sample_rate)

    max_start = num_samples - splice_samples - margin
    start_dst = int(rng.integers(margin, max_start))
    start_src = int(rng.integers(margin, max_start))

    spliced = base_wav.clone()
    spliced[start_dst : start_dst + splice_samples] = donor_wav[start_src : start_src + splice_samples]

    n_frames = num_samples // audio_cfg.hop_length + 1
    gt_mask = torch.zeros((audio_cfg.n_mels, n_frames), dtype=torch.float32)
    frame_start = start_dst // audio_cfg.hop_length
    frame_end = min(n_frames, math.ceil((start_dst + splice_samples) / audio_cfg.hop_length))
    gt_mask[:, frame_start:frame_end] = 1.0
    return spliced, gt_mask
