import numpy as np
import torch
import torch.nn as nn
from collections import Counter, defaultdict
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (f1_score, classification_report,
                              confusion_matrix, cohen_kappa_score)
from data_loader import get_split_data, fit_scaler, apply_scaler, load_data
from torch.nn.utils.rnn import pad_sequence
from pathlib import Path
import matplotlib.pyplot as plt
import json
import pandas as pd


# ════════════════════════════════════════════════════════════════
# TRAINING
# ════════════════════════════════════════════════════════════════

def run_epoch(model, loader, criterion, device, optimizer=None):
    """
    One epoch of training (optimizer != None) or evaluation.
    Returns: (loss, accuracy, macro_f1, y_true, y_pred)
    """
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, all_y, all_p = 0.0, [], []

    with torch.set_grad_enabled(training):
        for xb, lengths, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb, lengths)
            loss   = criterion(logits, yb)

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            # accumulate weighted sum → divide by n at the end for per-sample mean
            total_loss += loss.item() * xb.size(0)
            all_y.append(yb.cpu().numpy())
            all_p.append(logits.argmax(1).cpu().numpy())

    y, p = np.concatenate(all_y), np.concatenate(all_p)
    return (
        total_loss / len(y),
        float((y == p).mean()),
        f1_score(y, p, average="macro", zero_division=0),
        y, p
    )


def traj_level_eval(y_pred_windows, ids, traj_label_dict):
    """Majority vote of windows → 1 prediction per trajectory."""
    votes = defaultdict(list)
    for pred, tid in zip(y_pred_windows, ids):
        votes[tid].append(pred)
    y_true, y_pred = [], []
    for tid, v in votes.items():
        if tid in traj_label_dict:
            y_true.append(traj_label_dict[tid])
            y_pred.append(Counter(v).most_common(1)[0][0])
    return np.array(y_true), np.array(y_pred)


# ════════════════════════════════════════════════════════════════
# DATASET / DATALOADER
# ════════════════════════════════════════════════════════════════

class TrajDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i])
        # returns (sequence, real_length, label)
        # length needed for masking after padding
        return x, x.shape[0], torch.tensor(self.y[i], dtype=torch.long)


def collate_pad(batch):
    """Pads sequences to the maximum length in the batch."""
    xs, lengths, ys = zip(*batch)
    padded = pad_sequence(xs, batch_first=True, padding_value=0.0)
    return padded, torch.tensor(lengths, dtype=torch.long), torch.stack(ys)


# ════════════════════════════════════════════════════════════════
# CROSS-VALIDATION
# ════════════════════════════════════════════════════════════════

def run_cv(model_class, model_name, device,
           X_all, y_all, ids_all, traj_df, user_traj_map,
           sgkf, idx, y_traj, groups, TRAJ_LABEL,
           MODES, N_CLASSES, N_FEATURES,
           epochs=50, batch_size=64, lr=1e-3,
           patience=8, seed=42, model_kwargs=None):

    print(f"\n{'='*60}\nModel: {model_name}\n{'='*60}", flush=True)

    model_kwargs = model_kwargs or {}

    fold_metrics, fold_kappa_traj = [], []
    all_y,  all_p                 = [], []
    all_y_traj, all_p_traj        = [], []
    histories                     = []   # training curves per fold

    for fold, (trainval_i, test_i) in enumerate(sgkf.split(idx, y_traj, groups), 1):
        print(f"\n--- FOLD {fold} ---", flush=True)

        # ── inner split train / val (nested CV, no leakage onto test) ──
        tv    = traj_df.iloc[trainval_i]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        in_tr, in_va = next(iter(inner.split(
            np.arange(len(tv)), tv["y"].to_numpy(), tv["UserID"].to_numpy()
        )))
        train_users = set(tv.iloc[in_tr]["UserID"])
        val_users   = set(tv.iloc[in_va]["UserID"])
        test_users  = set(traj_df.iloc[test_i]["UserID"])

        X_tr, y_tr, _      = get_split_data(train_users, X_all, y_all, ids_all, user_traj_map)
        X_va, y_va, _      = get_split_data(val_users,   X_all, y_all, ids_all, user_traj_map)
        X_te, y_te, ids_te = get_split_data(test_users,  X_all, y_all, ids_all, user_traj_map)
        print(f"  windows: tr={len(y_tr)}  va={len(y_va)}  te={len(y_te)}", flush=True)

        # ── normalisation: fit on train only ──
        mean, std = fit_scaler(X_tr)
        X_tr = apply_scaler(X_tr, mean, std)
        X_va = apply_scaler(X_va, mean, std)
        X_te = apply_scaler(X_te, mean, std)

        tr_ld = DataLoader(TrajDataset(X_tr, y_tr), batch_size,
                           shuffle=True,  collate_fn=collate_pad)
        va_ld = DataLoader(TrajDataset(X_va, y_va), batch_size,
                           shuffle=False, collate_fn=collate_pad)
        te_ld = DataLoader(TrajDataset(X_te, y_te), batch_size,
                           shuffle=False, collate_fn=collate_pad)

        # ── class weights computed at trajectory level on train set ──
        traj_tr = traj_df[traj_df["UserID"].isin(train_users)]
        cnt  = traj_tr["y"].value_counts().to_dict()
        freq = np.array([cnt.get(i, 1) for i in range(N_CLASSES)], dtype=np.float32)
        w    = torch.tensor(freq.sum() / (N_CLASSES * freq),
                            dtype=torch.float32, device=device)

        # ── model, loss, optimiser, scheduler ──
        model     = model_class(N_FEATURES, N_CLASSES, **model_kwargs).to(device)
        criterion = nn.CrossEntropyLoss(weight=w)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3
        )

        best_f1, best_state, no_improve = -1.0, None, 0
        fold_hist = {"tr_f1": [], "va_f1": [], "tr_loss": [], "va_loss": []}

        for ep in range(1, epochs + 1):
            tr_loss, _, tr_f1, *_ = run_epoch(model, tr_ld, criterion, device, optimizer)
            va_loss, _, va_f1, *_ = run_epoch(model, va_ld, criterion, device)
            scheduler.step(va_f1)

            fold_hist["tr_f1"].append(float(tr_f1))
            fold_hist["va_f1"].append(float(va_f1))
            fold_hist["tr_loss"].append(float(tr_loss))
            fold_hist["va_loss"].append(float(va_loss))

            if va_f1 > best_f1:
                best_f1    = va_f1
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"  early stop ep {ep}  best va_f1={best_f1:.3f}", flush=True)
                    break

            if ep % 10 == 0 or ep == 1:
                print(f"  ep{ep:02d}  tr_loss={tr_loss:.3f}  va_loss={va_loss:.3f}"
                      f"  tr_f1={tr_f1:.3f}  va_f1={va_f1:.3f}", flush=True)

        histories.append(fold_hist)
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        # ── test evaluation: window-level + trajectory-level ──
        _, te_acc, te_f1, y_true, y_pred = run_epoch(model, te_ld, criterion, device)
        yt, yp   = traj_level_eval(y_pred, ids_te, TRAJ_LABEL)
        traj_f1  = f1_score(yt, yp, average="macro", zero_division=0)
        traj_kap = cohen_kappa_score(yt, yp)

        print(f"  window  acc={te_acc:.3f}  macro-F1={te_f1:.3f}", flush=True)
        print(f"  traj    macro-F1={traj_f1:.3f}  kappa={traj_kap:.3f}", flush=True)

        fold_metrics.append((te_acc, te_f1))
        fold_kappa_traj.append(traj_kap)
        all_y.append(y_true);      all_p.append(y_pred)
        all_y_traj.append(yt);     all_p_traj.append(yp)

    # ── aggregate across folds ──
    fm  = np.array(fold_metrics)
    Y   = np.concatenate(all_y);       P  = np.concatenate(all_p)
    Yt  = np.concatenate(all_y_traj);  Pt = np.concatenate(all_p_traj)
    kap = np.array(fold_kappa_traj)

    print(f"\n{'='*60}\n5-Fold Results  [{model_name}]")
    print(f"  macro-F1   : {fm[:,1].mean():.3f} ± {fm[:,1].std():.3f}")
    print(f"  kappa-traj : {kap.mean():.3f} ± {kap.std():.3f}")
    print("\nWindow-level report (pooled):")
    print(classification_report(Y,  P,  target_names=MODES, digits=3, zero_division=0))
    print("Trajectory-level report (pooled):")
    print(classification_report(Yt, Pt, target_names=MODES, digits=3, zero_division=0))
    print(f"Kappa pooled: {cohen_kappa_score(Yt, Pt):.3f}")
    print("Confusion matrix (traj-level):")
    print(confusion_matrix(Yt, Pt))

    return {
        "name"      : model_name,
        "accuracy"  : fm[:, 0],
        "macro_f1"  : fm[:, 1],
        "kappa_traj": kap,
        "Y"  : Y,  "P"  : P,
        "Yt" : Yt, "Pt" : Pt,
        "histories" : histories,
        "MODES"     : MODES,
    }


# ════════════════════════════════════════════════════════════════
# SAVE RESULTS
# ════════════════════════════════════════════════════════════════

def save_results(res, out_dir):
    out  = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    name      = res["name"]
    acc, f1   = res["accuracy"], res["macro_f1"]
    kap       = res["kappa_traj"]
    Y,  P     = res["Y"],  res["P"]
    Yt, Pt    = res["Yt"], res["Pt"]
    MODES     = res["MODES"]

    summary = {
        "model"       : name,
        "macro_f1"    : {"mean": float(f1.mean()),  "std": float(f1.std())},
        "kappa_traj"  : {"mean": float(kap.mean()), "std": float(kap.std())},
        "kappa_pooled": float(cohen_kappa_score(Yt, Pt)),
        "per_fold"    : [
            {"fold": i+1, "accuracy": float(a), "macro_f1": float(f), "kappa": float(k)}
            for i, (a, f, k) in enumerate(zip(acc, f1, kap))
        ],
    }
    with open(out / "results.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    pd.DataFrame(summary["per_fold"]).to_csv(out / "fold_metrics.csv", index=False)

    cm = confusion_matrix(Yt, Pt)
    pd.DataFrame(cm, index=MODES, columns=MODES).to_csv(out / "confusion_matrix.csv")

    rep_win  = classification_report(Y,  P,  target_names=MODES, digits=3, zero_division=0)
    rep_traj = classification_report(Yt, Pt, target_names=MODES, digits=3, zero_division=0)
    (out / "report_window.txt").write_text("Window-level\n\n"     + rep_win)
    (out / "report_traj.txt").write_text("Trajectory-level\n\n"   + rep_traj)

    print(f"\n{'='*60}\nRESULTS — {name}")
    print(f"  macro-F1   : {f1.mean():.3f} ± {f1.std():.3f}")
    print(f"  kappa-traj : {kap.mean():.3f} ± {kap.std():.3f}")
    print(f"  kappa pooled: {cohen_kappa_score(Yt, Pt):.3f}")
    print("\nWindow-level:\n"     + rep_win)
    print("Trajectory-level:\n"  + rep_traj)
    print("Confusion matrix:\n", cm, flush=True)

    return cm


# ════════════════════════════════════════════════════════════════
# PLOTS
# ════════════════════════════════════════════════════════════════

def plot_confusion_matrix(cm, labels, out_path, model_name):
    """Heatmap of the trajectory-level confusion matrix."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{model_name} — Confusion matrix (trajectory level)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


def plot_training_curves(histories, out_path, model_name):
    """
    Two rows × n_folds columns.
    Top row: macro-F1 (train / val).
    Bottom row: loss (train / val).
    """
    n   = len(histories)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 7), sharex="col")
    # axes shape: (2, n) — axes[0] = F1 row, axes[1] = loss row

    for i, hist in enumerate(histories):
        ep = range(1, len(hist["tr_f1"]) + 1)

        # ── F1 row ──
        ax_f1 = axes[0, i] if n > 1 else axes[0]
        ax_f1.plot(ep, hist["tr_f1"],   label="train", color="steelblue")
        ax_f1.plot(ep, hist["va_f1"],   label="val",   color="orange")
        ax_f1.set_title(f"Fold {i+1}")
        ax_f1.set_ylim(0, 1)
        if i == 0:
            ax_f1.set_ylabel("Macro-F1")
            ax_f1.legend(fontsize=7)

        # ── Loss row ──
        ax_lo = axes[1, i] if n > 1 else axes[1]
        ax_lo.plot(ep, hist["tr_loss"], label="train", color="steelblue")
        ax_lo.plot(ep, hist["va_loss"], label="val",   color="orange")
        ax_lo.set_xlabel("Epoch")
        if i == 0:
            ax_lo.set_ylabel("Loss")

    fig.suptitle(f"{model_name} — Training curves")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


def plot_fold_metrics(kappa_per_fold, f1_per_fold, out_path, model_name):
    """
    Side-by-side bar charts: kappa per fold and macro-F1 per fold.
    No RF baseline line — dataset is not directly comparable (Train excluded).
    """
    folds    = list(range(1, len(kappa_per_fold) + 1))
    mean_kap = np.mean(kappa_per_fold)
    mean_f1  = np.mean(f1_per_fold)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # ── kappa ──
    bars1 = ax1.bar(folds, kappa_per_fold, color="steelblue", alpha=0.8)
    ax1.axhline(mean_kap, color="steelblue", linestyle="--",
                label=f"mean = {mean_kap:.3f}")
    for bar, k in zip(bars1, kappa_per_fold):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{k:.3f}", ha="center", fontsize=9)
    ax1.set_xlabel("Fold"); ax1.set_ylabel("Cohen's Kappa")
    ax1.set_ylim(0, 1.05); ax1.legend()
    ax1.set_title(f"{model_name} — Kappa per fold")

    # ── macro-F1 ──
    bars2 = ax2.bar(folds, f1_per_fold, color="orange", alpha=0.8)
    ax2.axhline(mean_f1, color="orange", linestyle="--",
                label=f"mean = {mean_f1:.3f}")
    for bar, f in zip(bars2, f1_per_fold):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{f:.3f}", ha="center", fontsize=9)
    ax2.set_xlabel("Fold"); ax2.set_ylabel("Macro-F1")
    ax2.set_ylim(0, 1.05); ax2.legend()
    ax2.set_title(f"{model_name} — Macro-F1 per fold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


def plot_per_class_f1(Y, P, Yt, Pt, labels, out_path, model_name):
    """F1 per class: window-level vs trajectory-level."""
    rep_w = classification_report(Y,  P,  target_names=labels,
                                   output_dict=True, zero_division=0)
    rep_t = classification_report(Yt, Pt, target_names=labels,
                                   output_dict=True, zero_division=0)
    f1_w = [rep_w[l]["f1-score"] for l in labels]
    f1_t = [rep_t[l]["f1-score"] for l in labels]

    x = np.arange(len(labels)); w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w/2, f1_w, w, label="window-level", color="steelblue", alpha=0.8)
    ax.bar(x + w/2, f1_t, w, label="traj-level",   color="orange",    alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("F1-score"); ax.set_ylim(0, 1.05)
    ax.set_title(f"{model_name} — F1 per class")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


def plot_model_comparison(results_list, out_path):
    """
    Side-by-side bar charts comparing N models: kappa and macro-F1.
    No RF baseline — Train class excluded, datasets not directly comparable.
    """
    names  = [r["name"]                    for r in results_list]
    kappas = [float(r["kappa_traj"].mean()) for r in results_list]
    k_err  = [float(r["kappa_traj"].std())  for r in results_list]
    f1s    = [float(r["macro_f1"].mean())   for r in results_list]
    f1_err = [float(r["macro_f1"].std())    for r in results_list]

    base_colors = ["steelblue", "orange", "mediumpurple"]
    colors = [base_colors[i % len(base_colors)] for i in range(len(names))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(10, 2.5 * len(names)), 4))

    # ── kappa ──
    bars1 = ax1.bar(names, kappas, yerr=k_err, capsize=5,
                    color=colors, alpha=0.8)
    for bar, k in zip(bars1, kappas):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{k:.3f}", ha="center", fontsize=10)
    ax1.set_ylabel("Cohen's Kappa (trajectory level)")
    ax1.set_title("Model comparison — Kappa ± std")
    ax1.set_ylim(0, 1.05)
    plt.setp(ax1.get_xticklabels(), rotation=15, ha="right")

    # ── macro-F1 ──
    bars2 = ax2.bar(names, f1s, yerr=f1_err, capsize=5,
                    color=colors, alpha=0.8)
    for bar, f in zip(bars2, f1s):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{f:.3f}", ha="center", fontsize=10)
    ax2.set_ylabel("Macro-F1 (trajectory level)")
    ax2.set_title("Model comparison — Macro-F1 ± std")
    ax2.set_ylim(0, 1.05)
    plt.setp(ax2.get_xticklabels(), rotation=15, ha="right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()


# ════════════════════════════════════════════════════════════════
# SAVE ALL PLOTS (single model)
# ════════════════════════════════════════════════════════════════

def save_all_plots(res, cm, out_dir):
    """Generate and save all plots for a single model."""
    out   = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name  = res["name"]
    MODES = res["MODES"]

    print(f"\nGenerating plots for {name}...", flush=True)

    plot_confusion_matrix(
        cm, MODES, out / "confusion_matrix.png", name)

    plot_training_curves(
        res["histories"], out / "training_curves.png", name)

    plot_fold_metrics(
        res["kappa_traj"].tolist(), res["macro_f1"].tolist(),
        out / "fold_metrics.png", name)

    plot_per_class_f1(
        res["Y"], res["P"], res["Yt"], res["Pt"],
        MODES, out / "per_class_f1.png", name)

    print("Plots saved:")
    for fname in ["confusion_matrix.png", "training_curves.png",
                  "fold_metrics.png", "per_class_f1.png"]:
        print(f"  {fname}", flush=True)


# ════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ════════════════════════════════════════════════════════════════

def main(model_class, model_name, model_kwargs=None,
         data_dir="outputs/processed",
         out_dir="outputs/runs",
         epochs=50, batch_size=64, lr=1e-3,
         patience=8, seed=42):
    """
    Run 5-fold CV, save results and plots for a single model.

    Example usage:
        if __name__ == "__main__":
            main(LSTMMultiHeadAttention, "LSTM-MHA", model_kwargs={"n_heads": 4})
    """
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}  model: {model_name}", flush=True)

    out_dir = Path(out_dir) / model_name.replace(" ", "_").replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── load preprocessed artifacts ──
    X_all, y_all, ids_all, traj_df, cfg = load_data(data_dir)
    MODES      = cfg["MODES"]
    N_CLASSES  = len(MODES)
    N_FEATURES = len(cfg["FEATURE_COLS"])
    N_SPLITS   = cfg["N_SPLITS"]

    user_traj_map = defaultdict(set)
    for row in traj_df.itertuples():
        user_traj_map[row.UserID].add(row.traj_id)
    TRAJ_LABEL = traj_df.set_index("traj_id")["y"].to_dict()

    idx    = np.arange(len(traj_df))
    y_traj = traj_df["y"].to_numpy()
    groups = traj_df["UserID"].to_numpy()
    sgkf   = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)

    # ── cross-validation ──
    res = run_cv(
        model_class=model_class, model_name=model_name,
        device=device,
        X_all=X_all, y_all=y_all, ids_all=ids_all,
        traj_df=traj_df, user_traj_map=user_traj_map,
        sgkf=sgkf, idx=idx, y_traj=y_traj, groups=groups,
        TRAJ_LABEL=TRAJ_LABEL, MODES=MODES,
        N_CLASSES=N_CLASSES, N_FEATURES=N_FEATURES,
        epochs=epochs, batch_size=batch_size, lr=lr,
        patience=patience, seed=seed, model_kwargs=model_kwargs,
    )

    # ── save results and plots ──
    cm = save_results(res, out_dir)
    save_all_plots(res, cm, out_dir)

    print(f"\nDone. Everything saved in: {out_dir}/", flush=True)
    return res