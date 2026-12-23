"""Kolmogorov-flow velocity data at 128 x 128 exported by kolmogorov_flow_156_export.m (Code 156)."""
import h5py
import numpy as np
import torch


def load_runs(path, runs):
    """Return {run: (fields float32 [n, 2, 128, 128], fe float64 [n])} read from an export file."""
    out = {}
    with h5py.File(path, "r") as f:
        for r in runs:
            out[r] = (np.asarray(f[f"run_{r}/V"], dtype=np.float32), np.asarray(f[f"run_{r}/FE"], dtype=np.float64).ravel())
    return out


def load_stats(path):
    with h5py.File(path, "r") as f:
        return {k: np.asarray(f[f"stats/{k}"], dtype=np.float32).ravel() for k in ("mean", "std", "dmean", "dstd")}


class PairDataset(torch.utils.data.Dataset):
    """Samples (x_{k-1}, x_k) -> x_{k+1} from the training runs, standardized; the target is the increment
    d = (x_{k+1} - x_k - dmean) / dstd."""

    def __init__(self, runs, stats):
        self.runs = runs
        self.m = torch.tensor(stats["mean"]).view(2, 1, 1)
        self.s = torch.tensor(stats["std"]).view(2, 1, 1)
        self.dm = torch.tensor(stats["dmean"]).view(2, 1, 1)
        self.ds = torch.tensor(stats["dstd"]).view(2, 1, 1)
        self.index = [(r, k) for r, (v, _) in runs.items() for k in range(1, v.shape[0] - 1)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        r, k = self.index[i]
        v = self.runs[r][0]
        a, b, c = (torch.from_numpy(v[j]) for j in (k - 1, k, k + 1))
        cond = torch.cat([(a - self.m) / self.s, (b - self.m) / self.s], 0)
        target = (c - b - self.dm) / self.ds
        return cond, target
