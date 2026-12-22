"""Reproducing and Improving CHI-REV (Tripathi et al., IEEE Access 2024) on CICIDS-2017.

Usage examples:
  # Progress I smoke test (5% stratified sample, 1 seed, fast end-to-end check)
  python src/run_experiment.py --data-dir ./data --mode smoke

  # Progress II full reproduction (100% data, 3 seeds: 0, 1, 2, Before vs After CHI-REV)
  python src/run_experiment.py --data-dir ./data --mode repro

  # Progress III improvement (adds Random Forest class_weight='balanced' on exact same split/seeds)
  python src/run_experiment.py --data-dir ./data --mode improve
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier


# Paper Table 4: 7-class mapping (drops rare Heartbleed, Infiltration, SQL Injection)
MULTICLASS_ORDER = [
    "Benign",
    "DoS",
    "Probe",
    "DDoS",
    "Brute force",
    "Botnet",
    "Web attack",
]


def map_multiclass_label(raw_label: str) -> str | None:
    """Map raw CICIDS-2017 attack labels to the 7 multi-class categories in Table 4."""
    s = str(raw_label).strip().lower()
    if s == "benign":
        return "Benign"
    if s in {"dos goldeneye", "dos slowloris", "dos slowhttptest", "dos hulk"}:
        return "DoS"
    if s == "portscan":
        return "Probe"
    if s == "ddos":
        return "DDoS"
    if s in {"ssh-patator", "ftp-patator"}:
        return "Brute force"
    if s == "bot":
        return "Botnet"
    if "web attack" in s and ("xss" in s or "brute force" in s):
        return "Web attack"
    # Excluded in Paper Table 4: Heartbleed, Infiltration, Web Attack - Sql Injection
    return None


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def get_environment_info() -> dict:
    git_hash = "not_a_git_repo"
    try:
        git_hash = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
    except Exception:
        pass

    cpu_model = platform.processor() or "Unknown"
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if "model name" in line:
                        cpu_model = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass

    ram_gb = None
    if os.path.exists("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        ram_gb = round(kb / (1024 * 1024), 2)
                        break
        except Exception:
            pass

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "os": platform.platform(),
        "cpu": cpu_model,
        "cpu_count": os.cpu_count(),
        "ram_gb": ram_gb,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "git_commit": git_hash,
    }


def load_cicids2017(data_dir: str, sample_frac: float = 1.0, sample_seed: int = 42):
    """Load and clean all CICIDS-2017 CSV files inside data_dir."""
    csv_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {data_dir}")

    print(f"[Data] Found {len(csv_files)} CSV files.")
    frames = []
    for path in csv_files:
        df_part = pd.read_csv(path, low_memory=False)
        df_part.columns = [c.strip() for c in df_part.columns]
        # Drop duplicate column name if present (e.g., 'Fwd Header Length.1')
        df_part = df_part.loc[:, ~df_part.columns.duplicated()]
        if "Fwd Header Length.1" in df_part.columns:
            df_part = df_part.drop(columns=["Fwd Header Length.1"])
        frames.append(df_part)

    df = pd.concat(frames, ignore_index=True)
    raw_rows = len(df)
    print(f"[Data] Combined raw rows: {raw_rows:,}, columns: {df.shape[1]}")

    if "Label" not in df.columns:
        raise ValueError("Expected a 'Label' column in CICIDS-2017 CSV files.")

    # Replace inf/-inf with NaN and drop missing rows (matches paper's 2,827,876 rows)
    feature_cols = [c for c in df.columns if c != "Label"]
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    cleaned_rows = len(df)
    print(f"[Data] After dropping NaN/Inf rows: {cleaned_rows:,}")

    # Map to 7 multi-class labels (Paper Table 4)
    df["Target"] = df["Label"].map(map_multiclass_label)
    dropped_rare = int(df["Target"].isna().sum())
    df = df.dropna(subset=["Target"]).copy()
    print(
        f"[Data] After mapping to 7 classes (dropped {dropped_rare} rare-class rows): {len(df):,}"
    )

    # Drop constant (zero-variance) features (8 columns in CICIDS-2017 -> 70 features)
    constant_cols = [c for c in feature_cols if df[c].nunique(dropna=False) <= 1]
    feature_cols = [c for c in feature_cols if c not in constant_cols]
    print(
        f"[Data] Dropped {len(constant_cols)} constant features -> {len(feature_cols)} remaining features."
    )

    # Optional stratified subsampling for quick smoke testing (Progress I)
    if sample_frac < 1.0:
        df, _ = train_test_split(
            df,
            train_size=sample_frac,
            stratify=df["Target"],
            random_state=sample_seed,
        )
        print(f"[Data] Stratified smoke-test subset ({sample_frac*100:.1f}%): {len(df):,} rows")

    X = df[feature_cols].astype(np.float32).to_numpy()
    label_to_id = {name: idx for idx, name in enumerate(MULTICLASS_ORDER)}
    y = df["Target"].map(label_to_id).astype(np.int32).to_numpy()

    meta = {
        "raw_rows": raw_rows,
        "cleaned_rows": cleaned_rows,
        "dropped_rare_rows": dropped_rare,
        "used_rows": int(len(df)),
        "dropped_constant_features": constant_cols,
        "remaining_features": len(feature_cols),
        "class_counts": df["Target"].value_counts().to_dict(),
    }
    del df, frames
    gc.collect()
    return X, y, feature_cols, meta


def compute_chi_rev_scores(
    X_scaled: np.ndarray,
    y: np.ndarray,
    beta: float = 0.75,
    n_bins: int = 10,
) -> np.ndarray:
    """Vectorized implementation of Algorithm 1 (CHI-REV) from Tripathi et al. (2024).

    Deviation note:
      Algorithm 1 line 16 returns 0 immediately if (O_ij - E_ij) == 0 for a single cell.
      We treat (O_ij - E_ij) == 0 as contributing 0 to the sum (continue), rather than
      aborting the entire feature score.
    """
    n_samples, n_features = X_scaled.shape
    classes = np.unique(y)
    n_classes = len(classes)
    # Map y to 0..n_classes-1
    y_idx = np.searchsorted(classes, y)
    col_sums = np.bincount(y_idx, minlength=n_classes).astype(np.float64)

    # Bin normalized [0, 1] features into discrete integer bins 0..(n_bins-1)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    scores = np.zeros(n_features, dtype=np.float64)

    for f in range(n_features):
        bins = np.digitize(X_scaled[:, f], bin_edges, right=False)  # 0 .. n_bins-1
        flat_idx = bins * n_classes + y_idx
        O = np.bincount(flat_idx, minlength=n_bins * n_classes).reshape(n_bins, n_classes).astype(np.float64)
        row_sums = O.sum(axis=1, keepdims=True)
        E = (row_sums * col_sums[None, :]) / float(n_samples)

        valid = E > 0
        diff = O - E
        contrib = np.zeros_like(O)
        contrib[valid] = (diff[valid] ** 2) / E[valid]

        chi_pos = contrib[(diff > 0) & valid].sum()
        chi_neg = contrib[(diff < 0) & valid].sum()
        scores[f] = beta * chi_pos + (1.0 - beta) * chi_neg

    return scores


def evaluate_model(clf, X_train, y_train, X_test, y_test):
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = clf.predict(X_test)
    test_time = time.perf_counter() - t1

    acc = accuracy_score(y_test, y_pred) * 100.0
    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0) * 100.0
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0) * 100.0
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0) * 100.0
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100.0

    per_class = classification_report(
        y_test,
        y_pred,
        target_names=MULTICLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(MULTICLASS_ORDER))))

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "train_time_sec": round(train_time, 3),
        "test_time_sec": round(test_time, 3),
        "per_class_recall": {
            cls: round(per_class[cls]["recall"] * 100.0, 2) for cls in MULTICLASS_ORDER
        },
        "confusion_matrix": cm.tolist(),
    }


def save_cumulative_plot(scores: np.ndarray, k: int, out_path: Path) -> None:
    sorted_scores = np.sort(scores)[::-1]
    cum_ratio = np.cumsum(sorted_scores) / np.sum(sorted_scores) * 100.0
    x = np.arange(1, len(sorted_scores) + 1)

    plt.figure(figsize=(6.2, 3.6))
    plt.plot(x, cum_ratio, linewidth=2.0, color="#1f4e79", label="Cumulative CHI-REV Score")
    plt.axvline(k, color="#c0392b", linestyle="--", linewidth=1.3, label=f"Selected k={k} ({cum_ratio[k-1]:.2f}%)")
    plt.xlabel("Number of Ranked Features")
    plt.ylabel("Cumulative Feature Score (%)")
    plt.title("Cumulative Feature Importance via CHI-REV (beta=0.75)")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, format="pdf")
    plt.close()


def save_confusion_matrix_plot(cm: np.ndarray, title: str, out_path: Path) -> None:
    plt.figure(figsize=(6.4, 5.2))
    # Log-scale color for readability under heavy class imbalance
    cm_log = np.log1p(cm)
    plt.imshow(cm_log, interpolation="nearest", cmap="Blues")
    plt.title(title)
    plt.colorbar(label="log(1 + count)")
    ticks = np.arange(len(MULTICLASS_ORDER))
    plt.xticks(ticks, MULTICLASS_ORDER, rotation=35, ha="right", fontsize=8)
    plt.yticks(ticks, MULTICLASS_ORDER, fontsize=8)

    thresh = cm_log.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if cm_log[i, j] > thresh else "black",
            )

    plt.ylabel("Actual Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    plt.savefig(out_path, format="pdf")
    plt.close()


def aggregate_runs(runs: list[dict]) -> dict:
    metrics = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "train_time_sec",
        "test_time_sec",
    ]
    summary = {}
    for m in metrics:
        vals = [r[m] for r in runs]
        summary[m] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="CHI-REV Reproduction & Improvement on CICIDS-2017")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing CICIDS-2017 CSVs")
    parser.add_argument("--out-dir", type=str, default="outputs", help="Directory for logs and PDF figures")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["smoke", "repro", "improve", "improve_only"],
        default="smoke",
        help="smoke=5% 1 seed; repro=100% 3 seeds baseline; improve=repro+improvement; improve_only=100% 3 seeds improvement only",
    )
    parser.add_argument("--sample-frac", type=float, default=None, help="Override dataset fraction (0 < f <= 1)")
    parser.add_argument("--k-features", type=int, default=40, help="Number of features selected by CHI-REV")
    parser.add_argument("--beta", type=float, default=0.75, help="CHI-REV positive-difference scaling factor")
    parser.add_argument("--n-bins", type=int, default=10, help="Number of bins for CHI-REV discretization")
    parser.add_argument("--rf-trees", type=int, default=100, help="RandomForest n_estimators")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Random seeds (e.g. 0 1 2)")
    args = parser.parse_args()

    if args.sample_frac is None:
        sample_frac = 0.05 if args.mode == "smoke" else 1.0
    else:
        sample_frac = args.sample_frac

    if args.seeds is None:
        seeds = [0] if args.mode == "smoke" else [0, 1, 2]
    else:
        seeds = args.seeds

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    env_info = get_environment_info()
    print("=== Environment Info ===")
    print(json.dumps(env_info, indent=2, ensure_ascii=False))

    X, y, feature_cols, data_meta = load_cicids2017(args.data_dir, sample_frac=sample_frac)

    results = {
        "mode": args.mode,
        "config": {
            "sample_frac": sample_frac,
            "k_features": args.k_features,
            "beta": args.beta,
            "n_bins": args.n_bins,
            "rf_trees": args.rf_trees,
            "seeds": seeds,
            "test_size": 0.3,
        },
        "environment": env_info,
        "data_meta": data_meta,
        "runs": {},
        "summary": {},
    }

    experiments_to_run = []
    if args.mode in {"smoke", "repro", "improve"}:
        experiments_to_run.extend([
            "DT_before_chirev",
            "DT_after_chirev",
            "RF_before_chirev",
            "RF_after_chirev",
        ])
    if args.mode in {"improve", "improve_only"}:
        experiments_to_run.extend([
            "RF_after_chirev_balanced",
            "RF_after_std_chi2_beta05",
        ])

    for exp_name in experiments_to_run:
        results["runs"][exp_name] = []

    selected_feature_names_seed0 = None
    log_path = out_dir / f"results_{args.mode}.json"

    for seed in seeds:
        print(f"\n================ Seed {seed} ================", flush=True)
        set_global_seed(seed)

        # 7:3 stratified train-test split (Paper Sec. IV & VI-A)
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=seed
        )

        # Fit MinMaxScaler on training split ONLY (prevents data leakage)
        scaler = MinMaxScaler(feature_range=(0, 1))
        X_train = np.clip(scaler.fit_transform(X_train_raw), 0.0, 1.0)
        X_test = np.clip(scaler.transform(X_test_raw), 0.0, 1.0)
        del X_train_raw, X_test_raw
        gc.collect()

        # Compute CHI-REV feature scores on training split ONLY
        t_fs = time.perf_counter()
        scores_chirev = compute_chi_rev_scores(X_train, y_train, beta=args.beta, n_bins=args.n_bins)
        fs_time = time.perf_counter() - t_fs
        top_idx = np.argsort(scores_chirev)[::-1][: args.k_features]
        print(f"[CHI-REV] Selected top {args.k_features} features in {fs_time:.2f}s", flush=True)

        if seed == seeds[0]:
            selected_feature_names_seed0 = [feature_cols[i] for i in top_idx]
            save_cumulative_plot(scores_chirev, args.k_features, fig_dir / "chirev_cumulative.pdf")

        X_train_sel = X_train[:, top_idx]
        X_test_sel = X_test[:, top_idx]

        if args.mode in {"smoke", "repro", "improve"}:
            # 1) Decision Tree (Before & After CHI-REV)
            dt_before = evaluate_model(
                DecisionTreeClassifier(random_state=seed),
                X_train, y_train, X_test, y_test,
            )
            results["runs"]["DT_before_chirev"].append({"seed": seed, **dt_before})
            print(f"  DT (Before, {X_train.shape[1]}f): Acc={dt_before['accuracy']:.2f}%, Macro-F1={dt_before['f1_macro']:.2f}%, Time={dt_before['train_time_sec']:.2f}s", flush=True)
            gc.collect()

            dt_after = evaluate_model(
                DecisionTreeClassifier(random_state=seed),
                X_train_sel, y_train, X_test_sel, y_test,
            )
            results["runs"]["DT_after_chirev"].append({"seed": seed, **dt_after})
            print(f"  DT (After,  {args.k_features}f): Acc={dt_after['accuracy']:.2f}%, Macro-F1={dt_after['f1_macro']:.2f}%, Time={dt_after['train_time_sec']:.2f}s", flush=True)
            gc.collect()

            # 2) Random Forest (Before & After CHI-REV)
            rf_before = evaluate_model(
                RandomForestClassifier(n_estimators=args.rf_trees, random_state=seed, n_jobs=-1),
                X_train, y_train, X_test, y_test,
            )
            results["runs"]["RF_before_chirev"].append({"seed": seed, **rf_before})
            print(f"  RF (Before, {X_train.shape[1]}f): Acc={rf_before['accuracy']:.2f}%, Macro-F1={rf_before['f1_macro']:.2f}%, Time={rf_before['train_time_sec']:.2f}s", flush=True)
            gc.collect()

            rf_after = evaluate_model(
                RandomForestClassifier(n_estimators=args.rf_trees, random_state=seed, n_jobs=-1),
                X_train_sel, y_train, X_test_sel, y_test,
            )
            results["runs"]["RF_after_chirev"].append({"seed": seed, **rf_after})
            print(f"  RF (After,  {args.k_features}f): Acc={rf_after['accuracy']:.2f}%, Macro-F1={rf_after['f1_macro']:.2f}%, Time={rf_after['train_time_sec']:.2f}s", flush=True)
            print(f"     Per-class recall (%): {rf_after['per_class_recall']}", flush=True)
            gc.collect()

            if seed == seeds[0]:
                save_confusion_matrix_plot(
                    np.array(rf_after["confusion_matrix"]),
                    f"Random Forest + CHI-REV (Seed {seed})",
                    fig_dir / "cm_rf_baseline.pdf",
                )

        # 3) Improvement & Ablation (Progress III)
        if args.mode in {"improve", "improve_only"}:
            rf_bal = evaluate_model(
                RandomForestClassifier(
                    n_estimators=args.rf_trees,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
                X_train_sel, y_train, X_test_sel, y_test,
            )
            results["runs"]["RF_after_chirev_balanced"].append({"seed": seed, **rf_bal})
            print(f"  RF + class_weight='balanced': Acc={rf_bal['accuracy']:.2f}%, Macro-F1={rf_bal['f1_macro']:.2f}%, Time={rf_bal['train_time_sec']:.2f}s", flush=True)
            print(f"     Per-class recall (%): {rf_bal['per_class_recall']}", flush=True)
            gc.collect()

            if seed == seeds[0]:
                save_confusion_matrix_plot(
                    np.array(rf_bal["confusion_matrix"]),
                    f"Random Forest + CHI-REV + Balanced Weights (Seed {seed})",
                    fig_dir / "cm_rf_balanced.pdf",
                )

            # Ablation: beta=0.5 (standard Chi-square weighting)
            scores_std = compute_chi_rev_scores(X_train, y_train, beta=0.5, n_bins=args.n_bins)
            top_idx_std = np.argsort(scores_std)[::-1][: args.k_features]
            rf_std = evaluate_model(
                RandomForestClassifier(n_estimators=args.rf_trees, random_state=seed, n_jobs=-1),
                X_train[:, top_idx_std], y_train, X_test[:, top_idx_std], y_test,
            )
            results["runs"]["RF_after_std_chi2_beta05"].append({"seed": seed, **rf_std})
            print(f"  Ablation RF (beta=0.50): Acc={rf_std['accuracy']:.2f}%, Macro-F1={rf_std['f1_macro']:.2f}%, Time={rf_std['train_time_sec']:.2f}s", flush=True)
            gc.collect()

        # Save incremental checkpoint after every seed so nothing is lost on Colab disconnect
        results["selected_features_seed0"] = selected_feature_names_seed0
        for exp_name, run_list in results["runs"].items():
            if run_list:
                results["summary"][exp_name] = aggregate_runs(run_list)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        del X_train, X_test, X_train_sel, X_test_sel, y_train, y_test
        gc.collect()

    print("\n================ Summary (mean +/- std) ================")
    for exp_name, s in results["summary"].items():
        print(
            f"{exp_name:26s} | "
            f"Acc: {s['accuracy']['mean']:.2f} +/- {s['accuracy']['std']:.2f} | "
            f"Macro-P: {s['precision_macro']['mean']:.2f} +/- {s['precision_macro']['std']:.2f} | "
            f"Macro-R: {s['recall_macro']['mean']:.2f} +/- {s['recall_macro']['std']:.2f} | "
            f"Macro-F1: {s['f1_macro']['mean']:.2f} +/- {s['f1_macro']['std']:.2f} | "
            f"Time: {s['train_time_sec']['mean']:.1f}s"
        )
    print(f"\nSaved full traceable log to: {log_path}")
    print(f"Saved PDF vector figures to: {fig_dir}")


if __name__ == "__main__":
    main()
