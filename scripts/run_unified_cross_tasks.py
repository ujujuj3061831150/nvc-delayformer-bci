"""
Unified Cross-Task Evaluation Suite (MEP-101264 Route A):
Single-Codebase, Single-Protocol Evaluation Across All Three External Benchmarks:
  (a) Shin et al. (2018) n-back Working Memory (26 subjects, 1,872 trials):
      - Primary: Strictly 28 scalp EEG channels (HEOG/VEOG excluded before CAR)
      - Control: 30 channels (28 EEG + 2 EOG) to quantify ocular contamination
  (b) Shin et al. (2017) Motor Imagery (29 subjects, 1,740 trials):
      - Unified for Main Table V(b), Supplementary Table S1 (2x2 factorial), AND Fig S1 (delay scan)
  (c) Buccino et al. (2016) Cross-Hardware Movement Execution (15 subjects, 3,000 trials):
      - Unified for Supplementary Section S.V & Table S3

Strict Route A Invariants Enforced Throughout:
  - Canonical src/models/nvc_net.py::NVCDelayFormer (Eq. 8, lambda_recon=0.1) & src/models/baselines.py.
  - Identical offline_euclidean_alignment(eeg_raw) applied to ALL EEG models (deep AND handcrafted!).
  - Matched optical target amplitude order (~0.4-0.6 std): * 1e4 on MBLL mol/L (MI, Buccino); * 500 on pre-converted Shin-2018 n-back.
  - Identical training schedule across all deep models & tasks: 20 epochs, bs=64, AdamW (lr=1.5e-3, wd=0.01),
    2-epoch warmup + cosine annealing, grad clip 1.0, Seed 42 + test_sub.
  - Paired two-sided Wilcoxon signed-rank p and BH-FDR q within each task table.
"""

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
from torch.optim import AdamW

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data.preprocessing import offline_euclidean_alignment
from src.models.baselines import (
    AuthenticEEGNet2D,
    EFMLNetClassifier,
    FGANetClassifier,
    MBCATTClassifier,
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


def extract_hc_features(eeg_ea: np.ndarray, fnirs: np.ndarray, fs_eeg: float = 100.0, fs_fnirs: float = 10.3333) -> np.ndarray:
    """Welch EEG log bandpower on EA-aligned EEG + fNIRS mean/peak/slope."""
    freqs, psd = spsig.welch(eeg_ea, fs=fs_eeg, nperseg=min(200, eeg_ea.shape[-1]), noverlap=min(100, eeg_ea.shape[-1] // 2), axis=-1)
    th = np.log10(np.mean(psd[..., (freqs >= 4.0) & (freqs <= 8.0)], axis=-1) + 1e-8)
    al = np.log10(np.mean(psd[..., (freqs >= 8.0) & (freqs <= 13.0)], axis=-1) + 1e-8)
    be = np.log10(np.mean(psd[..., (freqs >= 13.0) & (freqs <= 30.0)], axis=-1) + 1e-8)
    ef = np.concatenate([th, al, be], axis=-1)

    fm = np.mean(fnirs, axis=-1)
    fp = np.max(fnirs, axis=-1)
    t_vec = np.arange(fnirs.shape[-1], dtype=np.float64) / fs_fnirs
    t_c = t_vec - np.mean(t_vec)
    fs = np.sum((fnirs - np.mean(fnirs, axis=-1, keepdims=True)) * t_c, axis=-1) / (np.sum(t_c ** 2) + 1e-8)
    ff = np.concatenate([fm, fp, fs], axis=-1)
    return np.concatenate([ef, ff], axis=-1).astype(np.float32)


def train_eval_deep(
    model_key: str,
    eeg_bank: Dict[int, torch.Tensor],
    fnirs_bank: Dict[int, torch.Tensor],
    label_bank: Dict[int, torch.Tensor],
    all_subs: List[int],
    n_val: int,
    eeg_ch: int,
    fnirs_ch: int,
    fnirs_fs: float,
    eeg_time: int,
    device: torch.device,
    readout_mode: str = "joint",
    use_prior: bool = True,
    use_mask: bool = True,
    save_states: bool = False,
):
    epochs = 20
    bs = 64
    lr = 1.5e-3
    wd = 0.01
    criterion = nn.CrossEntropyLoss()
    hbo_ch = fnirs_ch // 2

    fold_accs, fold_f1s = [], []
    saved_states = {}
    t0 = time.time()

    for fold_idx, test_sub in enumerate(all_subs):
        set_seed(42 + test_sub)
        pool = [s for s in all_subs if s != test_sub]
        val_subs = [pool[(fold_idx + i) % len(pool)] for i in range(n_val)]
        train_subs = [s for s in pool if s not in val_subs]

        tr_e = torch.cat([eeg_bank[s] for s in train_subs], dim=0)
        tr_f = torch.cat([fnirs_bank[s] for s in train_subs], dim=0)
        tr_l = torch.cat([label_bank[s] for s in train_subs], dim=0)
        va_e = torch.cat([eeg_bank[s] for s in val_subs], dim=0)
        va_f = torch.cat([fnirs_bank[s] for s in val_subs], dim=0)
        va_l = torch.cat([label_bank[s] for s in val_subs], dim=0)
        te_e, te_f, te_l = eeg_bank[test_sub], fnirs_bank[test_sub], label_bank[test_sub]

        if model_key.startswith("NVC"):
            model = NVCDelayFormer(
                num_classes=2, eeg_channels=eeg_ch, fnirs_channels=fnirs_ch, hbo_channels=hbo_ch,
                feature_dim=64, num_heads=4, fnirs_sample_rate=fnirs_fs,
                learnable_delay=False, readout_mode=readout_mode,
            ).to(device)
        elif model_key == "FGANet":
            model = FGANetClassifier(eeg_channels=eeg_ch, fnirs_channels=fnirs_ch, num_classes=2, feature_dim=64, dropout=0.25).to(device)
        elif model_key == "EFMLNet":
            model = EFMLNetClassifier(eeg_channels=eeg_ch, fnirs_channels=fnirs_ch, num_classes=2, feature_dim=64, dropout=0.25).to(device)
        elif model_key == "MBC-ATT":
            model = MBCATTClassifier(eeg_channels=eeg_ch, fnirs_channels=fnirs_ch, num_classes=2, feature_dim=64, num_heads=4, dropout=0.25).to(device)
        elif model_key == "Standard 2D-EEGNet":
            model = AuthenticEEGNet2D(in_channels=eeg_ch, num_classes=2, kernel_len=64, dropout=0.25, time_points=eeg_time).to(device)
        else:
            raise ValueError(f"Unknown model_key: {model_key}")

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
                if model_key.startswith("NVC"):
                    logits, _, recon, (dl, sl) = model(
                        tr_e[b], tr_f[b], use_delay_prior=use_prior, use_causal_mask=use_mask,
                        return_recon=True, return_branch_logits=True,
                    )
                    use_margin = (readout_mode != "latent_only")
                    loss, _ = NVCDelayFormer.compute_composite_loss(
                        joint_logits=logits, deep_logits=dl, shallow_logits=sl, targets=tr_l[b],
                        recon_pred=recon, recon_target=tr_f[b][:, :hbo_ch, :],
                        shallow_weight=model.direct_readout.weight if use_margin else None,
                        aux_weight=0.2, recon_weight=0.1, margin_weight=0.08 if use_margin else 0.0,
                        criterion=criterion,
                    )
                elif model_key == "Standard 2D-EEGNet":
                    loss = criterion(model(tr_e[b]), tr_l[b])
                else:
                    loss = criterion(model(tr_e[b], tr_f[b]), tr_l[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                if model_key.startswith("NVC"):
                    vl, _ = model(va_e, va_f, use_delay_prior=use_prior, use_causal_mask=use_mask)
                elif model_key == "Standard 2D-EEGNet":
                    vl = model(va_e)
                else:
                    vl = model(va_e, va_f)
                vloss = criterion(vl, va_l).item()
                vacc = (vl.argmax(-1) == va_l).float().mean().item() * 100.0
                if vacc > best_va or (abs(vacc - best_va) < 1e-4 and vloss < best_vl):
                    best_va, best_vl = vacc, vloss
                    best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        if save_states:
            saved_states[test_sub] = best_st

        model.eval()
        with torch.no_grad():
            if model_key.startswith("NVC"):
                tl, _ = model(te_e, te_f, use_delay_prior=use_prior, use_causal_mask=use_mask)
            elif model_key == "Standard 2D-EEGNet":
                tl = model(te_e)
            else:
                tl = model(te_e, te_f)
            preds = tl.argmax(-1).cpu().numpy()
            y_true = te_l.cpu().numpy()
            fold_accs.append(float(accuracy_score(y_true, preds) * 100.0))
            fold_f1s.append(float(f1_score(y_true, preds, average="macro") * 100.0))

    arr = np.asarray(fold_accs, dtype=np.float64)
    f1a = np.asarray(fold_f1s, dtype=np.float64)
    elapsed = round(time.time() - t0, 1)
    print(f"    [{model_key:<32}] Acc={arr.mean():.2f}+/-{arr.std(ddof=1):.2f}% | F1={f1a.mean():.2f}% ({elapsed:.1f}s)", flush=True)
    return {
        "mean_acc": round(float(arr.mean()), 2),
        "std_acc": round(float(arr.std(ddof=1)), 2),
        "ci_95": compute_ci95(fold_accs),
        "mean_f1": round(float(f1a.mean()), 2),
        "std_f1": round(float(f1a.std(ddof=1)), 2),
        "per_subject_acc": [round(float(x), 4) for x in fold_accs],
        "per_subject_f1": [round(float(x), 4) for x in fold_f1s],
        "elapsed_sec": elapsed,
    }, saved_states


def eval_handcrafted(hc_feats, label_bank, all_subs, n_val):
    lda_accs, lda_f1s, svm_accs, svm_f1s = [], [], [], []
    for fold_idx, test_sub in enumerate(all_subs):
        pool = [s for s in all_subs if s != test_sub]
        val_subs = [pool[(fold_idx + i) % len(pool)] for i in range(n_val)]
        train_subs = [s for s in pool if s not in val_subs]

        sc = StandardScaler()
        x_tr = sc.fit_transform(np.concatenate([hc_feats[s] for s in train_subs], axis=0))
        x_va = sc.transform(np.concatenate([hc_feats[s] for s in val_subs], axis=0))
        x_te = sc.transform(hc_feats[test_sub])

        y_tr = np.concatenate([label_bank[s].cpu().numpy() for s in train_subs], axis=0)
        y_va = np.concatenate([label_bank[s].cpu().numpy() for s in val_subs], axis=0)
        y_te = label_bank[test_sub].cpu().numpy()

        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(x_tr, y_tr)
        pl = lda.predict(x_te)
        lda_accs.append(float(accuracy_score(y_te, pl) * 100.0))
        lda_f1s.append(float(f1_score(y_te, pl, average="macro") * 100.0))

        best_svm, best_v = None, -1.0
        for C_val in [0.01, 0.1, 1.0, 10.0]:
            clf = SVC(C=C_val, kernel="rbf", gamma="scale", random_state=42 + test_sub).fit(x_tr, y_tr)
            vs = accuracy_score(y_va, clf.predict(x_va))
            if vs > best_v:
                best_v, best_svm = vs, clf
        ps = best_svm.predict(x_te)
        svm_accs.append(float(accuracy_score(y_te, ps) * 100.0))
        svm_f1s.append(float(f1_score(y_te, ps, average="macro") * 100.0))

    res = {}
    for name, accs, f1s in [
        ("Handcrafted Shrinkage-LDA", lda_accs, lda_f1s),
        ("Handcrafted Multimodal RBF-SVM", svm_accs, svm_f1s),
    ]:
        arr = np.asarray(accs, dtype=np.float64)
        f1a = np.asarray(f1s, dtype=np.float64)
        res[name] = {
            "mean_acc": round(float(arr.mean()), 2),
            "std_acc": round(float(arr.std(ddof=1)), 2),
            "ci_95": compute_ci95(accs),
            "mean_f1": round(float(f1a.mean()), 2),
            "std_f1": round(float(f1a.std(ddof=1)), 2),
            "per_subject_acc": [round(float(x), 4) for x in accs],
            "per_subject_f1": [round(float(x), 4) for x in f1s],
        }
        print(f"    [{name:<32}] Acc={arr.mean():.2f}+/-{arr.std(ddof=1):.2f}% | F1={f1a.mean():.2f}%", flush=True)
    return res


def finalize_task_stats(task_models: Dict, ref_key: str, test_keys: List[str], scale: float) -> Dict:
    ref_accs = np.asarray(task_models[ref_key]["per_subject_acc"], dtype=np.float64)
    p_vals = []
    for k in test_keys:
        arr = np.asarray(task_models[k]["per_subject_acc"], dtype=np.float64)
        p_val = exact_wilcoxon(ref_accs, arr, scale=scale)
        task_models[k]["diff_vs_full_pp"] = round(float(arr.mean() - ref_accs.mean()), 2)
        task_models[k]["wilcoxon_p"] = p_val
        p_vals.append(p_val)
    for k, qv in zip(test_keys, bh_fdr(p_vals)):
        task_models[k]["bh_q"] = qv
    return task_models


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Running Unified Route A Cross-Task Evaluation Suite on {device}", flush=True)

    cache_file = project_root / "reports/unified_cross_tasks_cache.json"
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}

    def load_task_data(data_dir: Path, fname: str, subs: List[int], fnirs_scale: float, fs_fnirs: float):
        eeg_bank, fnirs_bank, label_bank, hc_feats = {}, {}, {}, {}
        for sid in subs:
            d = torch.load(data_dir / f"sub-{sid:02d}" / fname, map_location="cpu", weights_only=True)
            e_ea = offline_euclidean_alignment(d["eeg"].numpy())
            f_sc = d["fnirs"].numpy() * fnirs_scale
            eeg_bank[sid] = torch.from_numpy(e_ea).float().to(device)
            fnirs_bank[sid] = torch.from_numpy(f_sc).float().to(device)
            label_bank[sid] = d["labels"].long().to(device)
            hc_feats[sid] = extract_hc_features(e_ea, f_sc, fs_eeg=100.0, fs_fnirs=fs_fnirs)
        return eeg_bank, fnirs_bank, label_bank, hc_feats

    # ------------------------------------------------------------------
    # TASK 1A: Shin 2018 n-back Pure 28-ch Scalp EEG
    # ------------------------------------------------------------------
    tname = "nback_28ch"
    print(f"\n=== TASK 1A: n-back Working Memory (Pure 28-ch Scalp EEG, EOG Excluded Prior to CAR) ===", flush=True)
    subs_nb = list(range(1, 27))
    eb, fb, lb, hc = load_task_data(project_root / "data/processed_shin2018_nback_eeg28", "nback_eeg28_epochs.pt", subs_nb, fnirs_scale=500.0, fs_fnirs=124.0 / 12.0)
    if tname not in cache:
        cache[tname] = {}
    specs_nb28 = [
        ("NVC-DelayFormer (Full Model)", "NVC", dict(readout_mode="joint", use_prior=True, use_mask=True)),
        ("Latent-Only (Deep)", "NVC", dict(readout_mode="latent_only", use_prior=True, use_mask=True)),
        ("Direct-Only (Shallow)", "NVC", dict(readout_mode="direct_only", use_prior=True, use_mask=True)),
        ("FGANet", "FGANet", {}),
        ("EFMLNet", "EFMLNet", {}),
        ("MBC-ATT", "MBC-ATT", {}),
        ("Standard 2D-EEGNet", "Standard 2D-EEGNet", {}),
    ]
    for label, mkey, kw in specs_nb28:
        if label not in cache[tname]:
            res, _ = train_eval_deep(mkey, eb, fb, lb, subs_nb, 4, 28, 72, 124.0 / 12.0, 1000, device, **kw)
            cache[tname][label] = res
            cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    if "Handcrafted Shrinkage-LDA" not in cache[tname]:
        cache[tname].update(eval_handcrafted(hc, lb, subs_nb, 4))
        cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    finalize_task_stats(cache[tname], "NVC-DelayFormer (Full Model)", [k for k in cache[tname] if k != "NVC-DelayFormer (Full Model)"], scale=0.72)

    # ------------------------------------------------------------------
    # TASK 1B: Shin 2018 n-back 30-ch (28 EEG + 2 EOG) Control
    # ------------------------------------------------------------------
    tname = "nback_30ch"
    print(f"\n=== TASK 1B: n-back Working Memory (30-ch EEG+EOG Control Under Identical Protocol) ===", flush=True)
    eb, fb, lb, hc = load_task_data(project_root / "data/processed_shin2018_nback", "nback_epochs.pt", subs_nb, fnirs_scale=500.0, fs_fnirs=124.0 / 12.0)
    if tname not in cache:
        cache[tname] = {}
    for label, mkey, kw in [
        ("NVC-DelayFormer (Full Model)", "NVC", dict(readout_mode="joint", use_prior=True, use_mask=True)),
        ("FGANet", "FGANet", {}),
        ("EFMLNet", "EFMLNet", {}),
        ("MBC-ATT", "MBC-ATT", {}),
        ("Standard 2D-EEGNet", "Standard 2D-EEGNet", {}),
    ]:
        if label not in cache[tname]:
            res, _ = train_eval_deep(mkey, eb, fb, lb, subs_nb, 4, 30, 72, 124.0 / 12.0, 1000, device, **kw)
            cache[tname][label] = res
            cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    if "Handcrafted Shrinkage-LDA" not in cache[tname]:
        cache[tname].update(eval_handcrafted(hc, lb, subs_nb, 4))
        cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # TASK 2: Shin 2017 Motor Imagery (Unified Main Table Vb + Supp Table S1 + Supp Fig S1)
    # ------------------------------------------------------------------
    tname = "motor_imagery"
    print(f"\n=== TASK 2: Shin 2017 Motor Imagery (Unified Main Vb + Supp S1 + Fig S1) ===", flush=True)
    subs_mi = list(range(1, 30))
    eb, fb, lb, hc = load_task_data(project_root / "data/processed_shin2017_mi", "mi_epochs.pt", subs_mi, fnirs_scale=1e4, fs_fnirs=124.0 / 12.0)
    if tname not in cache:
        cache[tname] = {}
    mi_ckpt_path = project_root / "checkpoints/unified_mi_seed42_folds.pt"
    specs_mi = [
        ("NVC-DelayFormer (Full Model)", "NVC", dict(readout_mode="joint", use_prior=True, use_mask=True, save_states=True)),
        ("Latent-Only (Deep)", "NVC", dict(readout_mode="latent_only", use_prior=True, use_mask=True)),
        ("Direct-Only (Shallow)", "NVC", dict(readout_mode="direct_only", use_prior=True, use_mask=True)),
        ("Delay Prior Only (P_on, M_off)", "NVC", dict(readout_mode="joint", use_prior=True, use_mask=False)),
        ("Causal Mask Only (P_off, M_on)", "NVC", dict(readout_mode="joint", use_prior=False, use_mask=True)),
        ("Both Priors Off (P_off, M_off)", "NVC", dict(readout_mode="joint", use_prior=False, use_mask=False)),
        ("FGANet", "FGANet", {}),
        ("EFMLNet", "EFMLNet", {}),
        ("MBC-ATT", "MBC-ATT", {}),
        ("Standard 2D-EEGNet", "Standard 2D-EEGNet", {}),
    ]
    for label, mkey, kw in specs_mi:
        need_ckpt = (label == "NVC-DelayFormer (Full Model)" and not mi_ckpt_path.exists())
        if label not in cache[tname] or need_ckpt:
            res, st = train_eval_deep(mkey, eb, fb, lb, subs_mi, 5, 30, 72, 124.0 / 12.0, 1000, device, **kw)
            cache[tname][label] = res
            cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")
            if st:
                mi_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(st, mi_ckpt_path)
    if "Handcrafted Shrinkage-LDA" not in cache[tname]:
        cache[tname].update(eval_handcrafted(hc, lb, subs_mi, 5))
        cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    main_mi_comps = ["Latent-Only (Deep)", "Direct-Only (Shallow)", "FGANet", "EFMLNet", "MBC-ATT", "Standard 2D-EEGNet", "Handcrafted Shrinkage-LDA", "Handcrafted Multimodal RBF-SVM"]
    finalize_task_stats(cache[tname], "NVC-DelayFormer (Full Model)", main_mi_comps, scale=0.6)
    # Also compute Supp S1 factorial p/q within 2x2 factorial
    fact_mi_keys = ["Delay Prior Only (P_on, M_off)", "Causal Mask Only (P_off, M_on)", "Both Priors Off (P_off, M_off)"]
    ref_mi = np.asarray(cache[tname]["NVC-DelayFormer (Full Model)"]["per_subject_acc"], dtype=np.float64)
    p_fact = [exact_wilcoxon(ref_mi, cache[tname][k]["per_subject_acc"], scale=0.6) for k in fact_mi_keys]
    for k, pv, qv in zip(fact_mi_keys, p_fact, bh_fdr(p_fact)):
        cache[tname][k]["wilcoxon_p"] = pv
        cache[tname][k]["bh_q"] = qv
        cache[tname][k]["diff_vs_full_pp"] = round(float(np.mean(cache[tname][k]["per_subject_acc"]) - ref_mi.mean()), 2)

    # MI Delay Sensitivity Scan (Fig S1a)
    print("  Running MI candidate delay sensitivity scan...", flush=True)
    mi_states = torch.load(mi_ckpt_path, map_location="cpu", weights_only=False)
    mi_models = {}
    for sid in subs_mi:
        m = NVCDelayFormer(num_classes=2, eeg_channels=30, fnirs_channels=72, feature_dim=64, num_heads=4, learnable_delay=False).to(device)
        m.load_state_dict({k: v.to(device) for k, v in mi_states[sid].items()})
        m.eval()
        mi_models[sid] = m
    base_offsets = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=device, dtype=torch.float32)
    mi_sweep = {}
    for bar_tau in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
        accs_t = []
        for sid in subs_mi:
            m = mi_models[sid]
            orig_tau = m.cross_attention.tau.clone()
            m.cross_attention.tau.copy_(base_offsets + bar_tau)
            with torch.no_grad():
                preds = m(eb[sid], fb[sid])[0].argmax(-1).cpu().numpy()
                accs_t.append(float(accuracy_score(lb[sid].cpu().numpy(), preds) * 100.0))
            m.cross_attention.tau.copy_(orig_tau)
        arr = np.asarray(accs_t, dtype=np.float64)
        se = arr.std(ddof=1) / np.sqrt(29)
        mi_sweep[f"{bar_tau:.1f}"] = {
            "mean": round(float(arr.mean()), 2),
            "std": round(float(arr.std(ddof=1)), 2),
            "ci95": round(float(stats.t.ppf(0.975, df=28) * se), 2),
            "raw_accs": [round(float(x), 4) for x in arr],
        }
    p_mi_8_vs_0 = exact_wilcoxon(mi_sweep["8.0"]["raw_accs"], mi_sweep["0.0"]["raw_accs"], scale=0.6)

    # ------------------------------------------------------------------
    # TASK 3: Buccino et al. (2016) Cross-Hardware Movement Execution (15 subjects)
    # ------------------------------------------------------------------
    tname = "buccino"
    print(f"\n=== TASK 3: Buccino et al. (2016) Cross-Hardware SMR Cohort (15 Subjects, 6.0 s) ===", flush=True)
    subs_buc = list(range(1, 16))
    eb, fb, lb, hc = load_task_data(project_root / "data/processed_buccino", "smr_epochs.pt", subs_buc, fnirs_scale=1e4, fs_fnirs=10.42)
    if tname not in cache:
        cache[tname] = {}
    specs_buc = [
        ("NVC-DelayFormer (Full Model)", "NVC", dict(readout_mode="joint", use_prior=True, use_mask=True)),
        ("Both Priors Off (P_off, M_off)", "NVC", dict(readout_mode="joint", use_prior=False, use_mask=False)),
        ("Direct-Only (Shallow)", "NVC", dict(readout_mode="direct_only", use_prior=True, use_mask=True)),
        ("Latent-Only (Deep)", "NVC", dict(readout_mode="latent_only", use_prior=True, use_mask=True)),
        ("Standard 2D-EEGNet", "Standard 2D-EEGNet", {}),
    ]
    for label, mkey, kw in specs_buc:
        if label not in cache[tname]:
            res, _ = train_eval_deep(mkey, eb, fb, lb, subs_buc, 2, 21, 68, 10.42, 600, device, **kw)
            cache[tname][label] = res
            cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    if "Handcrafted Shrinkage-LDA" not in cache[tname]:
        cache[tname].update(eval_handcrafted(hc, lb, subs_buc, 2))
        cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    finalize_task_stats(cache[tname], "NVC-DelayFormer (Full Model)", [k for k in cache[tname] if k != "NVC-DelayFormer (Full Model)"], scale=2.0)

    # Write final consolidated files & sync dependent JSONs
    out_main = {
        "nback_28ch": cache["nback_28ch"],
        "nback_30ch": cache["nback_30ch"],
        "motor_imagery": cache["motor_imagery"],
        "mi_delay_sweep": {"sweep": mi_sweep, "p_8s_vs_0s": p_mi_8_vs_0},
        "buccino": cache["buccino"],
    }
    (project_root / "reports/unified_cross_tasks_results.json").write_text(json.dumps(out_main, indent=2), encoding="utf-8")
    (project_root / "reports/mep_nback_28ch_eeg_only_results.json").write_text(
        json.dumps({"models": cache["nback_28ch"], "control_30ch": cache["nback_30ch"]}, indent=2), encoding="utf-8"
    )
    (project_root / "reports/mep_mi_unified_benchmark_results.json").write_text(
        json.dumps({"models": cache["motor_imagery"]}, indent=2), encoding="utf-8"
    )
    (project_root / "reports/mi_delay_and_priors_investigation_results.json").write_text(
        json.dumps({
            "experiment1_delay_sweep": mi_sweep,
            "p_8s_vs_0s": p_mi_8_vs_0,
            "experiment2_factorial_priors": {
                "Full Model (P_on, M_on)": cache["motor_imagery"]["NVC-DelayFormer (Full Model)"],
                "Delay Only (P_on, M_off)": cache["motor_imagery"]["Delay Prior Only (P_on, M_off)"],
                "Mask Only (P_off, M_on)": cache["motor_imagery"]["Causal Mask Only (P_off, M_on)"],
                "Both Priors Off (P_off, M_off)": cache["motor_imagery"]["Both Priors Off (P_off, M_off)"],
            },
        }, indent=2),
        encoding="utf-8",
    )
    (project_root / "reports/phase6_external_dataset_buccino_results.json").write_text(
        json.dumps({"models": cache["buccino"]}, indent=2), encoding="utf-8"
    )
    print("\n[+] Unified Cross-Task Suite Complete! Saved reports/unified_cross_tasks_results.json", flush=True)


if __name__ == "__main__":
    main()
