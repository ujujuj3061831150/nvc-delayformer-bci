"""
Unified Canonical Benchmark Part 1 (MEP-101264 Route A):
Single-Codebase, Single-Protocol 3-Seed Benchmark for Table I (TU Berlin MA, 29 Subjects).

Strict Invariants Enforced Across ALL Models:
  1. Architecture: Canonical src/models/nvc_net.py::NVCDelayFormer (63,932 params, Eq. 8 with lambda_recon=0.1)
     and canonical src/models/baselines.py baselines (matching Table IV parameter counts to the integer).
  2. Preprocessing & EA: ALL EEG models (deep AND handcrafted!) use identical offline_euclidean_alignment
     (np.cov with temporal mean centering, denominator T-1, reg 1e-5*I, matching Eq. 9).
  3. Optical Scale: ALL deep multimodal and optical models receive identical (fnirs * 1e4).
  4. Training Schedule: ALL 9 deep models share the exact same 20-epoch, batch-size-64,
     AdamW (lr=1.5e-3, wd=0.01), 2-epoch warmup + cosine annealing, grad clip 1.0,
     and cyclic 5-subject validation split across Seeds 42, 100, and 2024.
  5. Statistics: Paired two-sided Wilcoxon signed-rank p and global 12-test BH-FDR q
     computed strictly on unified 3-seed per-participant accuracy means (df=28).

Outputs:
  - checkpoints/unified_ma_seed42_folds.pt (all 29 Seed-42 fold state_dicts of NVC-DelayFormer)
  - checkpoints/best_nvc_delayformer_sub05.pt (updated Sub-05 Seed-42 checkpoint)
  - reports/unified_ma_table1_results.json
  - reports/multiseed_grand_benchmark_summary.json (synced for Figure 2a regeneration)
"""

import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import scipy.signal as spsig
import scipy.stats as stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data.preprocessing import offline_euclidean_alignment
from src.models.baselines import (
    AuthenticEEGNet2D,
    ConcatFusionClassifier,
    EEGNetClassifier,
    EFMLNetClassifier,
    FGANetClassifier,
    FNIRSClassifier,
    MBCATTClassifier,
    StandardCrossAttentionClassifier,
)
from src.models.nvc_net import NVCDelayFormer
from src.train import get_warmup_cosine_scheduler
from src.utils.seed import set_seed


def compute_ci95(data: List[float]) -> List[float]:
    arr = np.asarray(data, dtype=np.float64)
    m = float(arr.mean())
    se = float(stats.sem(arr))
    h = se * float(stats.t.ppf(0.975, df=len(arr) - 1))
    return [round(m - h, 2), round(m + h, 2)]


def bh_fdr(p_vals: List[float]) -> List[float]:
    arr = np.asarray(p_vals, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr)
    q = np.zeros(n)
    curr_min = 1.0
    for r in range(n - 1, -1, -1):
        curr_min = min(curr_min, arr[order[r]] * n / (r + 1))
        q[order[r]] = min(curr_min, 1.0)
    return [float(x) for x in q]


def exact_wilcoxon(a_pct, b_pct, scale: float) -> float:
    ac = np.round(np.asarray(a_pct, dtype=np.float64) * scale).astype(np.int64)
    bc = np.round(np.asarray(b_pct, dtype=np.float64) * scale).astype(np.int64)
    if np.all(ac == bc):
        return 1.0
    return float(stats.wilcoxon(ac, bc, alternative="two-sided")[1])


def run_deep_model_seed(
    model_name: str,
    master_seed: int,
    cache_eeg: Dict[int, torch.Tensor],
    cache_fnirs: Dict[int, torch.Tensor],
    cache_labels: Dict[int, torch.Tensor],
    all_subs: List[int],
    device: torch.device,
    save_fold_states: bool = False,
):
    epochs = 20
    bs = 64
    lr = 1.5e-3
    wd = 0.01
    criterion = nn.CrossEntropyLoss()

    fold_accs, fold_f1s = [], []
    saved_states = {}
    t0 = time.time()

    for test_sub in all_subs:
        set_seed(master_seed + test_sub)
        pool = [s for s in all_subs if s != test_sub]
        start_idx = (test_sub - 1) % len(pool)
        val_ids = [pool[(start_idx + i) % len(pool)] for i in range(5)]
        train_ids = [s for s in pool if s not in val_ids]

        tr_e = torch.cat([cache_eeg[s] for s in train_ids], dim=0)
        tr_f = torch.cat([cache_fnirs[s] for s in train_ids], dim=0)
        tr_l = torch.cat([cache_labels[s] for s in train_ids], dim=0)
        va_e = torch.cat([cache_eeg[s] for s in val_ids], dim=0)
        va_f = torch.cat([cache_fnirs[s] for s in val_ids], dim=0)
        va_l = torch.cat([cache_labels[s] for s in val_ids], dim=0)
        te_e, te_f, te_l = cache_eeg[test_sub], cache_fnirs[test_sub], cache_labels[test_sub]

        if model_name == "NVC-DelayFormer":
            model = NVCDelayFormer(num_classes=2, eeg_channels=30, fnirs_channels=72, feature_dim=64, num_heads=4, learnable_delay=False).to(device)
        elif model_name == "Feature-Concat":
            model = ConcatFusionClassifier(eeg_channels=30, fnirs_channels=72, num_classes=2, feature_dim=64, dropout=0.25).to(device)
        elif model_name == "Standard-Attention":
            model = StandardCrossAttentionClassifier(eeg_channels=30, fnirs_channels=72, num_classes=2, feature_dim=64, num_heads=4, dropout=0.25).to(device)
        elif model_name == "FGANet":
            model = FGANetClassifier(eeg_channels=30, fnirs_channels=72, num_classes=2, feature_dim=64, dropout=0.25).to(device)
        elif model_name == "EFMLNet":
            model = EFMLNetClassifier(eeg_channels=30, fnirs_channels=72, num_classes=2, feature_dim=64, dropout=0.25).to(device)
        elif model_name == "MBC-ATT":
            model = MBCATTClassifier(eeg_channels=30, fnirs_channels=72, num_classes=2, feature_dim=64, num_heads=4, dropout=0.25).to(device)
        elif model_name == "Standard 2D-EEGNet":
            model = AuthenticEEGNet2D(in_channels=30, num_classes=2, kernel_len=64, dropout=0.25).to(device)
        elif model_name == "EEG-CNN":
            model = EEGNetClassifier(in_channels=30, num_classes=2, feature_dim=64, dropout=0.25).to(device)
        elif model_name == "fNIRS-CNN":
            model = FNIRSClassifier(in_channels=72, num_classes=2, feature_dim=64, dropout=0.25).to(device)
        else:
            raise ValueError(f"Unknown model_name: {model_name}")

        opt = AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = get_warmup_cosine_scheduler(opt, warmup_epochs=2, total_epochs=epochs)
        best_va, best_vl, best_st = -1.0, float("inf"), None
        n_tr = tr_e.size(0)

        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, bs):
                b = perm[i:i + bs]
                opt.zero_grad()
                if model_name == "NVC-DelayFormer":
                    logits, _, recon, (dl, sl) = model(
                        tr_e[b], tr_f[b], use_delay_prior=True, use_causal_mask=True,
                        return_recon=True, return_branch_logits=True
                    )
                    loss, _ = NVCDelayFormer.compute_composite_loss(
                        logits, dl, sl, tr_l[b],
                        recon_pred=recon, recon_target=tr_f[b][:, :36, :],
                        shallow_weight=model.direct_readout.weight,
                        aux_weight=0.2, recon_weight=0.1, margin_weight=0.08, criterion=criterion
                    )
                elif model_name in ("Standard 2D-EEGNet", "EEG-CNN"):
                    logits = model(tr_e[b])
                    loss = criterion(logits, tr_l[b])
                elif model_name == "fNIRS-CNN":
                    logits = model(tr_f[b])
                    loss = criterion(logits, tr_l[b])
                else:
                    logits = model(tr_e[b], tr_f[b])
                    loss = criterion(logits, tr_l[b])

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                if model_name == "NVC-DelayFormer":
                    vl, _ = model(va_e, va_f, use_delay_prior=True, use_causal_mask=True)
                elif model_name in ("Standard 2D-EEGNet", "EEG-CNN"):
                    vl = model(va_e)
                elif model_name == "fNIRS-CNN":
                    vl = model(va_f)
                else:
                    vl = model(va_e, va_f)
                vloss = criterion(vl, va_l).item()
                vacc = (vl.argmax(-1) == va_l).float().mean().item() * 100.0
                if vacc > best_va or (abs(vacc - best_va) < 1e-4 and vloss < best_vl):
                    best_va, best_vl = vacc, vloss
                    best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        if save_fold_states:
            saved_states[test_sub] = best_st

        model.eval()
        with torch.no_grad():
            if model_name == "NVC-DelayFormer":
                tl, _ = model(te_e, te_f, use_delay_prior=True, use_causal_mask=True)
            elif model_name in ("Standard 2D-EEGNet", "EEG-CNN"):
                tl = model(te_e)
            elif model_name == "fNIRS-CNN":
                tl = model(te_f)
            else:
                tl = model(te_e, te_f)
            preds = tl.argmax(-1).cpu().numpy()
            y_true = te_l.cpu().numpy()
            fold_accs.append(float(accuracy_score(y_true, preds) * 100.0))
            fold_f1s.append(float(f1_score(y_true, preds, average="macro") * 100.0))

    arr = np.array(fold_accs)
    f1a = np.array(fold_f1s)
    print(f"  [{model_name:<22} | Seed {master_seed:4d}] Acc={arr.mean():.2f}+/-{arr.std(ddof=1):.2f}% "
          f"| F1={f1a.mean():.2f}% ({time.time()-t0:.1f}s)", flush=True)
    return {
        "mean_acc": float(arr.mean()),
        "std_acc": float(arr.std(ddof=1)),
        "macro_f1": float(f1a.mean()),
        "std_f1": float(f1a.std(ddof=1)),
        "fold_accs": fold_accs,
        "fold_f1s": fold_f1s,
    }, saved_states


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Running Unified Canonical MA Table I Suite on {device}", flush=True)

    proc_dir = project_root / "data/processed"
    all_subs = list(range(1, 30))

    cache_eeg, cache_fnirs, cache_labels = {}, {}, {}
    hc_eeg_f, hc_fnirs_f, hc_comb_f, hc_lbl = {}, {}, {}, {}

    for sid in all_subs:
        d = torch.load(proc_dir / f"sub-{sid:02d}" / "ma_epochs.pt", weights_only=True)
        eeg_ea_np = offline_euclidean_alignment(d["eeg"].numpy())
        fnirs_np = d["fnirs"].numpy()
        lbl_np = d["labels"].numpy()

        cache_eeg[sid] = torch.from_numpy(eeg_ea_np).float().to(device)
        cache_fnirs[sid] = (d["fnirs"] * 1e4).to(device)
        cache_labels[sid] = d["labels"].to(device)

        # Handcrafted features strictly computed from EA-aligned EEG + fNIRS
        freqs, psd = spsig.welch(eeg_ea_np, fs=100.0, nperseg=200, noverlap=100, axis=-1)
        th = np.log10(np.mean(psd[..., (freqs >= 4.0) & (freqs <= 8.0)], axis=-1) + 1e-8)
        al = np.log10(np.mean(psd[..., (freqs >= 8.0) & (freqs <= 13.0)], axis=-1) + 1e-8)
        be = np.log10(np.mean(psd[..., (freqs >= 13.0) & (freqs <= 30.0)], axis=-1) + 1e-8)
        ef = np.concatenate([th, al, be], axis=-1)
        fm = np.mean(fnirs_np, axis=-1)
        fp = np.max(fnirs_np, axis=-1)
        t_vec = np.linspace(0.0, 12.0, fnirs_np.shape[-1])
        t_c = t_vec - np.mean(t_vec)
        fs = np.sum((fnirs_np - np.mean(fnirs_np, axis=-1, keepdims=True)) * t_c, axis=-1) / np.sum(t_c ** 2)
        ff = np.concatenate([fm, fp, fs], axis=-1)
        hc_eeg_f[sid], hc_fnirs_f[sid], hc_comb_f[sid], hc_lbl[sid] = ef, ff, np.concatenate([ef, ff], axis=-1), lbl_np

    deep_models = [
        "NVC-DelayFormer",
        "Feature-Concat",
        "Standard-Attention",
        "FGANet",
        "MBC-ATT",
        "EFMLNet",
        "Standard 2D-EEGNet",
        "EEG-CNN",
        "fNIRS-CNN",
    ]
    seeds = [42, 100, 2024]

    cache_file = project_root / "reports/unified_ma_table1_cache.json"
    runs_cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    folds_ckpt_path = project_root / "checkpoints/unified_ma_seed42_folds.pt"

    for mname in deep_models:
        if mname not in runs_cache:
            runs_cache[mname] = {}
        for s_val in seeds:
            need_ckpt = (mname == "NVC-DelayFormer" and s_val == 42 and not folds_ckpt_path.exists())
            if str(s_val) not in runs_cache[mname] or need_ckpt:
                res, fstates = run_deep_model_seed(
                    mname, s_val, cache_eeg, cache_fnirs, cache_labels, all_subs, device,
                    save_fold_states=(mname == "NVC-DelayFormer" and s_val == 42)
                )
                runs_cache[mname][str(s_val)] = res
                cache_file.write_text(json.dumps(runs_cache, indent=2), encoding="utf-8")
                if mname == "NVC-DelayFormer" and s_val == 42 and fstates:
                    folds_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(fstates, folds_ckpt_path)
                    torch.save({"model_state": fstates[5], "subject": 5, "seed": 42},
                               project_root / "checkpoints/best_nvc_delayformer_sub05.pt")
                    print("  [+] Saved all 29 Seed-42 NVC-DelayFormer fold checkpoints!", flush=True)

    # Deterministic handcrafted baselines (with EA-aligned EEG!)
    hc_results = {k: {"fold_accs": [], "fold_f1s": []} for k in [
        "Handcrafted Shrinkage-LDA", "Handcrafted Multimodal RBF-SVM",
        "Handcrafted fNIRS-LDA", "Handcrafted EEG-LDA"
    ]}
    for test_sub in all_subs:
        pool = [s for s in all_subs if s != test_sub]
        start_idx = (test_sub - 1) % len(pool)
        val_ids = [pool[(start_idx + i) % len(pool)] for i in range(5)]
        train_ids = [s for s in pool if s not in val_ids]
        y_tr = np.concatenate([hc_lbl[s] for s in train_ids])
        y_va = np.concatenate([hc_lbl[s] for s in val_ids])
        y_te = hc_lbl[test_sub]

        # Multimodal Shrinkage-LDA & RBF-SVM
        sc = StandardScaler()
        x_tr = sc.fit_transform(np.concatenate([hc_comb_f[s] for s in train_ids]))
        x_va = sc.transform(np.concatenate([hc_comb_f[s] for s in val_ids]))
        x_te = sc.transform(hc_comb_f[test_sub])

        lda_m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(x_tr, y_tr)
        pm = lda_m.predict(x_te)
        hc_results["Handcrafted Shrinkage-LDA"]["fold_accs"].append(float(accuracy_score(y_te, pm) * 100.0))
        hc_results["Handcrafted Shrinkage-LDA"]["fold_f1s"].append(float(f1_score(y_te, pm, average="macro") * 100.0))

        best_svm, best_v = None, -1.0
        for C_val in [0.01, 0.1, 1.0, 10.0]:
            clf = SVC(C=C_val, kernel="rbf", gamma="scale", random_state=42 + test_sub).fit(x_tr, y_tr)
            va_s = accuracy_score(y_va, clf.predict(x_va))
            if va_s > best_v:
                best_v, best_svm = va_s, clf
        ps = best_svm.predict(x_te)
        hc_results["Handcrafted Multimodal RBF-SVM"]["fold_accs"].append(float(accuracy_score(y_te, ps) * 100.0))
        hc_results["Handcrafted Multimodal RBF-SVM"]["fold_f1s"].append(float(f1_score(y_te, ps, average="macro") * 100.0))

        # fNIRS-LDA
        sc_f = StandardScaler()
        lda_f = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
            sc_f.fit_transform(np.concatenate([hc_fnirs_f[s] for s in train_ids])), y_tr)
        pf = lda_f.predict(sc_f.transform(hc_fnirs_f[test_sub]))
        hc_results["Handcrafted fNIRS-LDA"]["fold_accs"].append(float(accuracy_score(y_te, pf) * 100.0))
        hc_results["Handcrafted fNIRS-LDA"]["fold_f1s"].append(float(f1_score(y_te, pf, average="macro") * 100.0))

        # EEG-LDA
        sc_e = StandardScaler()
        lda_e = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
            sc_e.fit_transform(np.concatenate([hc_eeg_f[s] for s in train_ids])), y_tr)
        pe = lda_e.predict(sc_e.transform(hc_eeg_f[test_sub]))
        hc_results["Handcrafted EEG-LDA"]["fold_accs"].append(float(accuracy_score(y_te, pe) * 100.0))
        hc_results["Handcrafted EEG-LDA"]["fold_f1s"].append(float(f1_score(y_te, pe, average="macro") * 100.0))

    # Assemble unified Table I summary
    table1 = {}
    for mname in deep_models:
        s42 = np.array(runs_cache[mname]["42"]["fold_accs"], dtype=np.float64)
        s100 = np.array(runs_cache[mname]["100"]["fold_accs"], dtype=np.float64)
        s2024 = np.array(runs_cache[mname]["2024"]["fold_accs"], dtype=np.float64)
        sub3 = (s42 + s100 + s2024) / 3.0
        seed_means = [float(s42.mean()), float(s100.mean()), float(s2024.mean())]
        f1_s42 = float(np.mean(runs_cache[mname]["42"]["fold_f1s"]))
        f1_3s = float(np.mean([runs_cache[mname][str(s)]["macro_f1"] for s in seeds]))
        table1[mname] = {
            "grand_mean_3seed": round(float(np.mean(seed_means)), 2),
            "run_std_3seed": round(float(np.std(seed_means, ddof=1)), 2),
            "sub_std_3seed": round(float(sub3.std(ddof=1)), 2),
            "ci95_3seed": compute_ci95(sub3),
            "macro_f1_3seed": round(f1_3s, 2),
            "seed_42": round(float(s42.mean()), 2),
            "seed_42_std": round(float(s42.std(ddof=1)), 2),
            "seed_42_ci95": compute_ci95(s42),
            "seed_42_f1": round(f1_s42, 2),
            "seeds": {"42": round(seed_means[0], 2), "100": round(seed_means[1], 2), "2024": round(seed_means[2], 2)},
            "sub_means_3seed": sub3.tolist(),
            "sub_s42": s42.tolist(),
        }

    for hname, hd in hc_results.items():
        arr = np.array(hd["fold_accs"], dtype=np.float64)
        f1a = np.array(hd["fold_f1s"], dtype=np.float64)
        table1[hname] = {
            "grand_mean_3seed": round(float(arr.mean()), 2),
            "run_std_3seed": 0.0,
            "sub_std_3seed": round(float(arr.std(ddof=1)), 2),
            "ci95_3seed": compute_ci95(arr),
            "macro_f1_3seed": round(float(f1a.mean()), 2),
            "seed_42": round(float(arr.mean()), 2),
            "seed_42_std": round(float(arr.std(ddof=1)), 2),
            "seed_42_ci95": compute_ci95(arr),
            "seed_42_f1": round(float(f1a.mean()), 2),
            "sub_means_3seed": arr.tolist(),
            "sub_s42": arr.tolist(),
        }

    nvc_sub3 = np.array(table1["NVC-DelayFormer"]["sub_means_3seed"], dtype=np.float64)
    nvc_s42 = np.array(table1["NVC-DelayFormer"]["sub_s42"], dtype=np.float64)
    baselines = [k for k in table1.keys() if k != "NVC-DelayFormer"]
    p3_list, p42_list = [], []
    for b in baselines:
        p3 = exact_wilcoxon(nvc_sub3, table1[b]["sub_means_3seed"], scale=1.8)
        p42 = exact_wilcoxon(nvc_s42, table1[b]["sub_s42"], scale=0.6)
        table1[b]["wilcoxon_p_3seed"] = float(p3)
        table1[b]["wilcoxon_p_s42"] = float(p42)
        table1[b]["wins_3seed_out_of_29"] = int(np.sum(nvc_sub3 > np.array(table1[b]["sub_means_3seed"])))
        p3_list.append(float(p3))
        p42_list.append(float(p42))

    for b, q3, q42 in zip(baselines, bh_fdr(p3_list), bh_fdr(p42_list)):
        table1[b]["bh_q_3seed_global12"] = q3
        table1[b]["bh_q_s42_global12"] = q42

    out_path = project_root / "reports/unified_ma_table1_results.json"
    out_path.write_text(json.dumps(table1, indent=2), encoding="utf-8")

    # Sync multiseed_grand_benchmark_summary.json for Figure 2a script
    multi_sync = {
        "NVC-DelayFormer": {
            "seed_42": table1["NVC-DelayFormer"]["seeds"]["42"],
            "seed_100": table1["NVC-DelayFormer"]["seeds"]["100"],
            "seed_2024": table1["NVC-DelayFormer"]["seeds"]["2024"],
            "grand_mean": table1["NVC-DelayFormer"]["grand_mean_3seed"],
            "run_std": table1["NVC-DelayFormer"]["run_std_3seed"],
            "sub_std": table1["NVC-DelayFormer"]["sub_std_3seed"],
            "sub_means": table1["NVC-DelayFormer"]["sub_means_3seed"],
        },
        "baselines": {
            "Authentic 2D-EEGNet": {
                "seed_42": table1["Standard 2D-EEGNet"]["seeds"]["42"],
                "seed_100": table1["Standard 2D-EEGNet"]["seeds"]["100"],
                "seed_2024": table1["Standard 2D-EEGNet"]["seeds"]["2024"],
                "grand_mean": table1["Standard 2D-EEGNet"]["grand_mean_3seed"],
                "run_std": table1["Standard 2D-EEGNet"]["run_std_3seed"],
                "sub_std": table1["Standard 2D-EEGNet"]["sub_std_3seed"],
                "p_val": table1["Standard 2D-EEGNet"]["wilcoxon_p_3seed"],
                "delta": round(table1["NVC-DelayFormer"]["grand_mean_3seed"] - table1["Standard 2D-EEGNet"]["grand_mean_3seed"], 4),
                "sub_means": table1["Standard 2D-EEGNet"]["sub_means_3seed"],
            },
            "Multi-View Hybrid CNN": {
                "seed_42": table1["Feature-Concat"]["seeds"]["42"],
                "seed_100": table1["Feature-Concat"]["seeds"]["100"],
                "seed_2024": table1["Feature-Concat"]["seeds"]["2024"],
                "grand_mean": table1["Feature-Concat"]["grand_mean_3seed"],
                "run_std": table1["Feature-Concat"]["run_std_3seed"],
                "sub_std": table1["Feature-Concat"]["sub_std_3seed"],
                "p_val": table1["Feature-Concat"]["wilcoxon_p_3seed"],
                "delta": round(table1["NVC-DelayFormer"]["grand_mean_3seed"] - table1["Feature-Concat"]["grand_mean_3seed"], 4),
                "sub_means": table1["Feature-Concat"]["sub_means_3seed"],
            },
            "Cross-Modal Transformer": {
                "seed_42": table1["Standard-Attention"]["seeds"]["42"],
                "seed_100": table1["Standard-Attention"]["seeds"]["100"],
                "seed_2024": table1["Standard-Attention"]["seeds"]["2024"],
                "grand_mean": table1["Standard-Attention"]["grand_mean_3seed"],
                "run_std": table1["Standard-Attention"]["run_std_3seed"],
                "sub_std": table1["Standard-Attention"]["sub_std_3seed"],
                "p_val": table1["Standard-Attention"]["wilcoxon_p_3seed"],
                "delta": round(table1["NVC-DelayFormer"]["grand_mean_3seed"] - table1["Standard-Attention"]["grand_mean_3seed"], 4),
                "sub_means": table1["Standard-Attention"]["sub_means_3seed"],
            },
        },
    }
    (project_root / "reports/multiseed_grand_benchmark_summary.json").write_text(json.dumps(multi_sync, indent=2), encoding="utf-8")

    print("\n=== UNIFIED CANONICAL TABLE I SUMMARY ===", flush=True)
    for k, d in table1.items():
        if k == "NVC-DelayFormer":
            print(f"  {k:<32} | 3S={d['grand_mean_3seed']:.2f}+/-{d['run_std_3seed']:.2f} {d['ci95_3seed']} | S42={d['seed_42']:.2f}+/-{d['seed_42_std']:.2f} (F1={d['seed_42_f1']:.2f})", flush=True)
        else:
            print(f"  {k:<32} | 3S={d['grand_mean_3seed']:.2f}+/-{d['run_std_3seed']:.2f} {d['ci95_3seed']} | S42={d['seed_42']:.2f}+/-{d['seed_42_std']:.2f} "
                  f"| p3={d['wilcoxon_p_3seed']:.4e} | q3={d['bh_q_3seed_global12']:.4e} | wins={d['wins_3seed_out_of_29']}/29", flush=True)


if __name__ == "__main__":
    main()
