from pathlib import Path

import lightning as L
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset


def save_split_parquet(data: dict[str, torch.Tensor | list[str]], path: Path) -> None:
    specs = data["specs"].detach().cpu().numpy().astype(np.float32, copy=False)
    clean_specs = data["clean_specs"].detach().cpu().numpy().astype(np.float32, copy=False)
    gt_masks = (data["gt_masks"].detach().cpu().numpy() > 0.5).astype(np.uint8)
    n, n_mels, n_frames = specs.shape
    table = pa.table(
        {
            "clip_id": list(data["clip_ids"]),
            "label": data["labels"].detach().cpu().tolist(),
            "n_mels": [n_mels] * n,
            "n_frames": [n_frames] * n,
            "spec": [a.tobytes() for a in specs],
            "clean_spec": [a.tobytes() for a in clean_specs],
            "gt_mask": [a.tobytes() for a in gt_masks],
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")


def load_split_parquet(path: Path) -> dict[str, torch.Tensor | list[str]]:
    table = pq.read_table(path)
    shape = (table.num_rows, table["n_mels"][0].as_py(), table["n_frames"][0].as_py())

    def _unpack(col: str, dtype: np.dtype) -> torch.Tensor:
        return torch.from_numpy(np.frombuffer(b"".join(table[col].to_pylist()), dtype=dtype).reshape(shape).copy())

    return {
        "specs": _unpack("spec", np.float32),
        "clean_specs": _unpack("clean_spec", np.float32),
        "gt_masks": _unpack("gt_mask", np.uint8).to(torch.float32),
        "labels": torch.tensor(table["label"].to_pylist(), dtype=torch.long),
        "clip_ids": table["clip_id"].to_pylist(),
    }


class PlantedAudioDataset(Dataset):
    def __init__(self, parquet_path: Path) -> None:
        payload = load_split_parquet(parquet_path)
        self.specs: torch.Tensor = payload["specs"]
        self.clean_specs: torch.Tensor = payload["clean_specs"]
        self.labels: torch.Tensor = payload["labels"]
        self.gt_masks: torch.Tensor = payload["gt_masks"]
        self.clip_ids: list[str] = payload["clip_ids"]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        return {
            "spec": self.specs[idx].unsqueeze(0),  # (1, n_mels, n_frames)
            "clean_spec": self.clean_specs[idx].unsqueeze(0),
            "label": self.labels[idx],
            "gt_mask": self.gt_masks[idx].unsqueeze(0),
            "clip_id": self.clip_ids[idx],
        }


class PlantedAudioDataModule(L.LightningDataModule):
    def __init__(self, processed_dir: Path, batch_size: int = 32, num_workers: int = 4) -> None:
        super().__init__()
        self.processed_dir = Path(processed_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage: str | None = None) -> None:
        if stage in ("fit", None):
            self.train_ds = PlantedAudioDataset(self.processed_dir / "train.parquet")
            self.val_ds = PlantedAudioDataset(self.processed_dir / "val.parquet")
        if stage in ("test", None):
            self.test_ds = PlantedAudioDataset(self.processed_dir / "test.parquet")

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
