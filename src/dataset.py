import os
import torch
from torch.utils.data import Dataset
from .features import make_logmel, pad_or_truncate

# Adapted wrapper around recovered file enumeration.
def collect_files(DATA_DIR):
    real_dir = os.path.join(DATA_DIR, "processed_balanced", "real")
    fake_dir = os.path.join(DATA_DIR, "processed_balanced", "fake")
    real_files = [os.path.join(real_dir, f) for f in os.listdir(real_dir) if f.endswith(".flac")]
    fake_files = [os.path.join(fake_dir, f) for f in os.listdir(fake_dir) if f.endswith(".flac")]
    X = real_files + fake_files
    y = [0] * len(real_files) + [1] * len(fake_files)
    return X, y

class DeepfakeDataset(Dataset):
    def __init__(self, files, labels):
        self.files = files
        self.labels = labels
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        path = self.files[idx]
        label = self.labels[idx]
        logmel = make_logmel(path)
        logmel = pad_or_truncate(logmel)
        return logmel, torch.tensor(label, dtype=torch.long)
