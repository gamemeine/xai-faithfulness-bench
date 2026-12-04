import argparse
import json
from pathlib import Path

import numpy as np
import torch

from xai_bench.config import PreparePartialSpoofConfig
from xai_bench.data.artifacts import LogMelExtractor, load_fixed_waveform
from xai_bench.data.dataset import save_split_parquet
from xai_bench.data.partial_spoof import (
    SPLIT_TO_RAW,
    load_cm_protocol,
    load_segment_labels,
    segment_labels_to_gt_mask,
    splice_real_into_real,
)


def _wav_path(raw_dir: Path, raw_split: str, clip_id: str) -> Path:
    return raw_dir / raw_split / "con_wav" / f"{clip_id}.wav"


def build_standard_split(
    raw_split: str,
    max_clips: int,
    cfg: PreparePartialSpoofConfig,
    extractor: LogMelExtractor,
    rng: np.random.Generator,
) -> dict[str, torch.Tensor | list[str]]:
    protocol_path = (
        cfg.paths.raw_audio_dir
        / "protocols"
        / "PartialSpoof_LA_cm_protocols"
        / (f"PartialSpoof.LA.cm.{raw_split}.trl.txt")
    )
    bonafide_ids, spoof_ids = load_cm_protocol(protocol_path)
    seg_labels_map = load_segment_labels(
        cfg.partial_spoof.segment_labels_dir,
        raw_split,
        cfg.partial_spoof.segment_resolution_sec,
    )

    n_per_class = max_clips // 2
    target_len = int(cfg.audio.clip_duration_sec * cfg.audio.sample_rate)

    # Select balanced bonafide clips
    bf_perm = rng.permutation(len(bonafide_ids))
    selected_bf = [bonafide_ids[i] for i in bf_perm[:n_per_class]]

    # Select spoof clips whose synthetic segment appears within clip_duration_sec
    sp_perm = rng.permutation(len(spoof_ids))
    selected_sp: list[tuple[str, torch.Tensor]] = []
    for idx in sp_perm:
        clip_id = spoof_ids[idx]
        gt_mask = segment_labels_to_gt_mask(
            seg_labels_map[clip_id],
            cfg.partial_spoof.segment_resolution_sec,
            cfg.audio,
        )
        if gt_mask.sum().item() > 0:
            selected_sp.append((clip_id, gt_mask))
            if len(selected_sp) == n_per_class:
                break

    specs, clean_specs, labels, gt_masks, clip_ids = [], [], [], [], []
    for i in range(n_per_class):
        # Class 0: bonafide
        bf_id = selected_bf[i]
        bf_wav = load_fixed_waveform(_wav_path(cfg.paths.raw_audio_dir, raw_split, bf_id), target_len)
        bf_spec = extractor(bf_wav)
        specs.append(bf_spec)
        clean_specs.append(bf_spec.clone())
        labels.append(0)
        gt_masks.append(torch.zeros_like(bf_spec))
        clip_ids.append(bf_id)

        # Class 1: partially spoofed
        sp_id, sp_mask = selected_sp[i]
        sp_wav = load_fixed_waveform(_wav_path(cfg.paths.raw_audio_dir, raw_split, sp_id), target_len)
        sp_spec = extractor(sp_wav)
        specs.append(sp_spec)
        clean_specs.append(sp_spec.clone())
        labels.append(1)
        gt_masks.append(sp_mask)
        clip_ids.append(sp_id)

    return {
        "specs": torch.stack(specs),
        "clean_specs": torch.stack(clean_specs),
        "labels": torch.tensor(labels, dtype=torch.long),
        "gt_masks": torch.stack(gt_masks),
        "clip_ids": clip_ids,
    }


def build_real_into_real_split(
    raw_split: str,
    max_clips: int,
    cfg: PreparePartialSpoofConfig,
    extractor: LogMelExtractor,
    split_rng: np.random.Generator,
    splice_rng: np.random.Generator,
) -> dict[str, torch.Tensor | list[str]]:
    protocol_path = (
        cfg.paths.raw_audio_dir
        / "protocols"
        / "PartialSpoof_LA_cm_protocols"
        / (f"PartialSpoof.LA.cm.{raw_split}.trl.txt")
    )
    bonafide_ids, _ = load_cm_protocol(protocol_path)
    chosen_indices = split_rng.permutation(len(bonafide_ids))[:max_clips]
    selected_ids = [bonafide_ids[i] for i in chosen_indices]

    target_len = int(cfg.audio.clip_duration_sec * cfg.audio.sample_rate)
    specs, clean_specs, labels, gt_masks, clip_ids = [], [], [], [], []

    for i, clip_id in enumerate(selected_ids):
        base_wav = load_fixed_waveform(_wav_path(cfg.paths.raw_audio_dir, raw_split, clip_id), target_len)
        clean_spec = extractor(base_wav)
        label = int(i % 2)

        if label == 1:
            donor_idx = int(splice_rng.integers(0, len(bonafide_ids) - 1))
            donor_id = bonafide_ids[donor_idx]
            if donor_id == clip_id:
                donor_id = bonafide_ids[-1]
            donor_wav = load_fixed_waveform(_wav_path(cfg.paths.raw_audio_dir, raw_split, donor_id), target_len)
            spliced_wav, gt_mask = splice_real_into_real(
                base_wav,
                donor_wav,
                cfg.audio,
                cfg.partial_spoof.splice_min_sec,
                cfg.partial_spoof.splice_max_sec,
                splice_rng,
            )
            spec = extractor(spliced_wav)
        else:
            spec = clean_spec.clone()
            gt_mask = torch.zeros_like(clean_spec)

        specs.append(spec)
        clean_specs.append(clean_spec)
        labels.append(label)
        gt_masks.append(gt_mask)
        clip_ids.append(clip_id)

    return {
        "specs": torch.stack(specs),
        "clean_specs": torch.stack(clean_specs),
        "labels": torch.tensor(labels, dtype=torch.long),
        "gt_masks": torch.stack(gt_masks),
        "clip_ids": clip_ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PartialSpoof dataset (standard or real-into-real control).")
    parser.add_argument("--config", type=str, default="configs/prepare_partial_spoof.yaml")
    args = parser.parse_args()

    cfg = PreparePartialSpoofConfig.from_yaml(args.config)
    split_rng = np.random.default_rng(cfg.seed)
    splice_rng = np.random.default_rng(cfg.seed)
    extractor = LogMelExtractor(cfg.audio)

    split_limits = {
        "train": cfg.splits.max_train_clips,
        "val": cfg.splits.max_val_clips,
        "test": cfg.splits.max_test_clips,
    }

    mode = cfg.partial_spoof.mode
    raw_splits = {}
    for split_name, max_clips in split_limits.items():
        raw_split = SPLIT_TO_RAW[split_name]
        if mode == "standard":
            raw_splits[split_name] = build_standard_split(raw_split, max_clips, cfg, extractor, split_rng)
        elif mode == "real_into_real":
            raw_splits[split_name] = build_real_into_real_split(
                raw_split, max_clips, cfg, extractor, split_rng, splice_rng
            )
        else:
            raise ValueError(f"Unsupported PartialSpoof mode: {mode}")

    # Compute normalization statistics strictly on the training set
    train_mean = float(raw_splits["train"]["specs"].mean().item())
    train_std = float(raw_splits["train"]["specs"].std().item()) + 1e-8
    silence_norm_val = (extractor.raw_silence_value - train_mean) / train_std

    out_dir = cfg.paths.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, data in raw_splits.items():
        data["specs"] = (data["specs"] - train_mean) / train_std
        data["clean_specs"] = (data["clean_specs"] - train_mean) / train_std
        save_split_parquet(data, out_dir / f"{split_name}.parquet")

    metadata = {
        "dataset": "partial_spoof",
        "mode": mode,
        "segment_resolution_sec": cfg.partial_spoof.segment_resolution_sec if mode == "standard" else None,
        "splice_min_sec": cfg.partial_spoof.splice_min_sec if mode == "real_into_real" else None,
        "splice_max_sec": cfg.partial_spoof.splice_max_sec if mode == "real_into_real" else None,
        "seed": cfg.seed,
        "train_mean": train_mean,
        "train_std": train_std,
        "raw_silence_value": extractor.raw_silence_value,
        "normalized_silence_value": silence_norm_val,
        "normalized_mean_value": 0.0,
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Generated PartialSpoof ({mode}) dataset in: {out_dir}")
    print(f"Calculated normalized silence value: {silence_norm_val:.4f}")


if __name__ == "__main__":
    main()
