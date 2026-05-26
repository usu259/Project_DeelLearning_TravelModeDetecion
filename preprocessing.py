import numpy as np
import pickle
import json
import pandas as pd 
from sklearn.model_selection import StratifiedGroupKFold
from pathlib import Path

MODES        = ["walk", "bike", "bus", "car"]
FEATURE_COLS = ["dt", "speed", "acceleration","bearing_rate"]
MAX_LEN      = 256
MIN_LEN      = 8
STRIDE       = 128
SEED         = 42
N_SPLITS     = 5

MODE_TO_IDX  = {m: i for i, m in enumerate(MODES)}
N_CLASSES    = len(MODES)
N_FEATURES   = len(FEATURE_COLS)

df = pd.read_csv("data_raw/labeled_data_feature.csv")
df = df.drop(columns=["DateTime", "Latitude", "Longitude"])

df = df[df["Mode"].isin(MODES)].reset_index(drop=True)

#Statistics
pts_per_traj = df.groupby("traj_id").size()

print(pts_per_traj.describe(percentiles=[.5, .75, .9, .95, .99]))

# Trajectories distribution per mode

traj_mode = df.groupby("traj_id")["Mode"].first()
print(traj_mode.value_counts())

# Kinematic statistics
cols_kin = ["speed", "acceleration", "bearing_rate"]
print(df.groupby("Mode")[cols_kin].describe().round(3))


# Trajectories information for data split
traj_df = (df.groupby("traj_id").agg(Mode=("Mode","first"),UserID = ("UserID","first")).reset_index())
traj_df["y"] = traj_df["Mode"].map(MODE_TO_IDX)



# Since the dataset is small, we will use cross-validation techniques.
# StratifiedGroupKfold allow to keep class proportion and guarantee no data leakage between train and validation.


idx = np.arange(len(traj_df))

# Arrays of modes and users
y_traj = traj_df["y"].to_numpy()
groups = traj_df["UserID"].to_numpy()

sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


# Split in train/al set and test set. 
for fold, (trainval_i, test_i) in enumerate(sgkf.split(idx, y_traj, groups), 1):
    tv    = traj_df.iloc[trainval_i]
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    in_tr, in_va = next(iter(inner.split(np.arange(len(tv)),
                                         tv["y"].to_numpy(),
                                         tv["UserID"].to_numpy())))

def windowize(feats, label, out_X, out_y):
    """ 
    T <= MAX_LEN: full window
    T > MAX_LEN: sliding windows.
    If MAX_LEN = STRIDE: No overlapping, contiguous windows.
    """
    T = len(feats)
    if T < MIN_LEN:
        return #Discard trajectories shorter than T
    if T <= MAX_LEN: 
        out_X.append(feats)
        out_y.append(label) 
        return #Keep trajectoreis bigger or equal to T
    for s in range(0, T, STRIDE):
        chunk = feats[s:s + MAX_LEN] #
        if len(chunk) >= MIN_LEN:
            out_X.append(chunk)
            out_y.append(label) #Keep long trajectories 

def build_split(users):
    """
    Build 

    """
    X, y, ids = [], [], []
    sub = df[df["UserID"].isin(users)]
    for tid, g in sub.groupby("traj_id", sort=False):
        label = MODE_TO_IDX[g["Mode"].iloc[0]]
        feats = g[FEATURE_COLS].to_numpy(dtype=np.float32)
        before = len(X)
        windowize(feats, label, X, y)
        ids.extend([tid] * (len(X) - before))
    return X, y, ids

X_all, y_all, ids_all = build_split(set(traj_df["UserID"]))

SAVE_DIR = Path("data_raw/data.csv")
SAVE_DIR.mkdir(exist_ok=True)

with open(SAVE_DIR / "X_all.pkl", "wb") as f:
    pickle.dump(X_all, f)

np.save(SAVE_DIR / "y_all.npy",   np.array(y_all,   dtype=np.int64))
np.save(SAVE_DIR / "ids_all.npy", np.array(ids_all, dtype=np.int64))
traj_df.to_csv(SAVE_DIR / "traj_df.csv", index=False)

config = {
    "MODES"       : MODES,
    "FEATURE_COLS": FEATURE_COLS,
    "MODE_TO_IDX" : MODE_TO_IDX,
    "MAX_LEN"     : MAX_LEN,
    "MIN_LEN"     : MIN_LEN,
    "SEED"        : SEED,
    "N_SPLITS"    : N_SPLITS,
}
with open(SAVE_DIR/"config.json", "w") as f:
    json.dump(config, f, indent=2)