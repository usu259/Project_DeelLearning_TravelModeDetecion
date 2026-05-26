import numpy as np
import pandas as pd
import pickle
import torch
from pathlib import Path
import json
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

def load_data(data_dir):
    """Loading data from path"""
    d = Path(data_dir)
    with open(d / "X_all.pkl", "rb") as f:
        X_all = pickle.load(f)
    y_all   = np.load(d / "y_all.npy")
    ids_all = np.load(d / "ids_all.npy")
    traj_df = pd.read_csv(d / "traj_df.csv")
    with open(d / "config.json") as f:
        cfg = json.load(f)
    return X_all, y_all, ids_all, traj_df, cfg

def build_user_traj_map(traj_df):
    """Map UserID -> set of trajectory IDs."""
    return traj_df.groupby("UserID")["traj_id"].apply(set).to_dict()

# Split trajectory windows per user
def get_split_data(users, X_all, y_all, ids_all, user_traj_map):
    """Filters pre-built sequences for a set of users."""
    allowed = set()
    for u in users:
        allowed |= user_traj_map.get(u, set())
    X, y, ids = [], [], []
    for xi, yi, tid in zip(X_all, y_all, ids_all):
        if int(tid) in allowed:
            X.append(xi); y.append(int(yi)); ids.append(int(tid))
    return X, y, ids


def fit_scaler(X_tr):
    """Mean/std calculated ONLY on training points (no leakage)."""
    pts  = np.concatenate(X_tr, axis=0)
    mean = pts.mean(0).astype(np.float32)
    std  = pts.std(0).astype(np.float32)
    std  = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std

def apply_scaler(X, mean, std):
    return [(s - mean) / std for s in X]