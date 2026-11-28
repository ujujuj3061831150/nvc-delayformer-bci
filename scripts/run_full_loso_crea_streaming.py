"""
Strict 29-Fold Leave-One-Subject-Out (LOSO) Cross-Validation
with Offline Simulation of Sequential Causal Recursive Euclidean Alignment (CrEA).

Unified Route A Protocol (MEP-101264 R1):
1. Uses the exact cyclic 5-subject validation split (val_subs = cyclic 5 of remaining 28),
   20 epochs, batch size 64, AdamW (lr=1.5e-3, weight_decay=0.01), recon_weight=0.1,
   matching Table I Seed-42 fold checkpoints (`checkpoints/unified_ma_seed42_folds.pt`).
   Pass `--retrain` to retrain all 29 fold models from scratch instead of loading cached checkpoints.
2. Evaluates trace-matched sequential CrEA (gamma = tr(C_1) / tr(R_src) fixed at k=1,
   R_k = (kappa_0 * R_0 + sum_{m=1..k} C_m) / (kappa_0 + k) with kappa_0 = 5.0,
   zero future target trials m > k) alongside unscaled CrEA and offline batch EA.
3. Archives full per-subject metrics to `reports/crea_streaming_evaluation_results.json`.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import scipy.stats as stats
import torch
import torch.nn as nn
from torch.optim import AdamW

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessing import offline_euclidean_alignment
from src.models.nvc_net import NVCDelayFormer
from src.train import get_warmup_cosine_scheduler
from src.utils.seed import set_seed


def align_crea_sequence(
    X_raw: np.ndarray,
    R_src: np.ndarray,
    trace_matched: bool = True,
    kappa0: float = 5.0,
    reg_eps: float = 1e-5,
):
    N, C, _ = X_raw.shape
    covs = np.array([np.cov(X_raw[i]) + reg_eps * np.eye(C) for i in range(N)], dtype=np.float64)
    R_off = np.mean(covs, axis=0)
    norm_off = float(np.linalg.norm(R_off, "fro"))

    if trace_matched:
        gamma = float(np.trace(covs[0]) / np.trace(R_src))
        R_prior = R_src * gamma
    else:
        R_prior = R_src.copy()

    R_acc = kappa0 * R_prior.copy()
    total_w = float(kappa0)
    X_out = np.zeros_like(X_raw, dtype=np.float32)
    rel_errors = np.zeros(N, dtype=np.float64)

    for i in range(N):
        R_acc += covs[i]
        total_w += 1.0
        R_k = R_acc / total_w
        rel_errors[i] = float(np.linalg.norm(R_k - R_off, "fro") / norm_off)
        vals, vecs = scipy.linalg.eigh(R_k)
        vals = np.maximum(vals, 1e-8)
        inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
        X_out[i] = (inv_sqrt @ X_raw[i]).astype(np.float32)

    return X_out, rel_errors


def run_29fold_loso_streaming(retrain: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing 29-fold LOSO CrEA simulation on compute device: {device}")

    sub_data = {}
    sub_raw_covs = {}
    sub_ea_eeg = {}
    total_subs = 29

    for s in range(1, total_subs + 1):
        p = project_root / f"data/processed/sub-{s:02d}/ma_epochs.pt"
        d = torch.load(p, map_location="cpu", weights_only=True)
        sub_data[s] = d
        eeg_np = d["eeg"].numpy()
        sub_raw_covs[s] = [np.cov(eeg_np[t]) + 1e-5 * np.eye(30) for t in range(len(eeg_np))]
        sub_ea_eeg[s] = offline_euclidean_alignment(eeg_np)

    folds_ckpt_path = project_root / "checkpoints/unified_ma_seed42_folds.pt"
    cached_states = None
    if not retrain and folds_ckpt_path.exists():
        cached_states = torch.load(folds_ckpt_path, map_location="cpu", weights_only=False)
        print(f"Loaded canonical Seed-42 fold checkpoints from: {folds_ckpt_path}")

    offline_accs = []
    streaming_tm_accs = []
    streaming_unscaled_accs = []
    subject_details = {}
    t_start = time.time()

    for test_sub in range(1, total_subs + 1):
        t0 = time.time()
        rem = [s for s in range(1, total_subs + 1) if s != test_sub]
        start_idx = (test_sub - 1) % len(rem)
        val_subs = [rem[(start_idx + i) % len(rem)] for i in range(5)]
        train_subs = [s for s in rem if s not in val_subs]

        model = NVCDelayFormer(
            num_classes=2,
            eeg_channels=30,
            fnirs_channels=72,
            feature_dim=64,
            num_heads=4,
            learnable_delay=False,
        ).to(device)

        if cached_states is not None and test_sub in cached_states:
            model.load_state_dict({k: v.to(device) for k, v in cached_states[test_sub].items()})
        else:
            set_seed(42 + test_sub)
            tr_e = torch.cat([torch.from_numpy(sub_ea_eeg[s]).float() for s in train_subs], dim=0).to(device)
            tr_f = torch.cat([sub_data[s]["fnirs"] * 1e4 for s in train_subs], dim=0).to(device)
            tr_l = torch.cat([sub_data[s]["labels"] for s in train_subs], dim=0).to(device)
            val_e = torch.cat([torch.from_numpy(sub_ea_eeg[s]).float() for s in val_subs], dim=0).to(device)
            val_f = torch.cat([sub_data[s]["fnirs"] * 1e4 for s in val_subs], dim=0).to(device)
            val_l = torch.cat([sub_data[s]["labels"] for s in val_subs], dim=0).to(device)

            opt = AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
            epochs = 20
            bs = 64
            sched = get_warmup_cosine_scheduler(opt, warmup_epochs=2, total_epochs=epochs)
            criterion = nn.CrossEntropyLoss()
            n_tr = tr_e.size(0)
            best_va, best_vl, best_st = -1.0, float("inf"), None

            for _ in range(epochs):
                model.train()
                perm = torch.randperm(n_tr, device=device)
                for idx in range(0, n_tr, bs):
                    b = perm[idx:idx + bs]
                    opt.zero_grad()
                    logits, _, recon_pred, (dl, sl) = model(
                        tr_e[b], tr_f[b], use_delay_prior=True, use_causal_mask=True,
                        return_recon=True, return_branch_logits=True
                    )
                    loss, _ = NVCDelayFormer.compute_composite_loss(
                        joint_logits=logits, deep_logits=dl, shallow_logits=sl, targets=tr_l[b],
                        recon_pred=recon_pred, recon_target=tr_f[b][:, :36, :],
                        shallow_weight=model.direct_readout.weight,
                        aux_weight=0.2, recon_weight=0.1, margin_weight=0.08, criterion=criterion
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    vl, _ = model(val_e, val_f, use_delay_prior=True, use_causal_mask=True)
                    v_loss = criterion(vl, val_l).item()
                    v_acc = (vl.argmax(-1) == val_l).float().mean().item() * 100.0
                    if v_acc > best_va or (abs(v_acc - best_va) < 1e-4 and v_loss < best_vl):
                        best_va, best_vl = v_acc, v_loss
                        best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict({k: v.to(device) for k, v in best_st.items()})

        model.eval()
        d_test = sub_data[test_sub]
        te_raw_eeg = d_test["eeg"].numpy()
        te_fnirs = (d_test["fnirs"] * 1e4).to(device)
        te_labels = d_test["labels"].to(device)

        te_eeg_off = torch.from_numpy(sub_ea_eeg[test_sub]).float().to(device)
        with torch.no_grad():
            off_preds = model(te_eeg_off, te_fnirs, use_delay_prior=True, use_causal_mask=True)[0].argmax(-1)
            off_acc = float((off_preds == te_labels).float().mean().item() * 100.0)
        offline_accs.append(off_acc)

        R_src = np.mean([c for tid in train_subs for c in sub_raw_covs[tid]], axis=0)
        te_tm, err_tm = align_crea_sequence(te_raw_eeg, R_src, trace_matched=True, kappa0=5.0)
        te_un, err_un = align_crea_sequence(te_raw_eeg, R_src, trace_matched=False, kappa0=5.0)

        with torch.no_grad():
            tm_preds = model(torch.from_numpy(te_tm).float().to(device), te_fnirs, use_delay_prior=True, use_causal_mask=True)[0].argmax(-1)
            un_preds = model(torch.from_numpy(te_un).float().to(device), te_fnirs, use_delay_prior=True, use_causal_mask=True)[0].argmax(-1)
            tm_acc = float((tm_preds == te_labels).float().mean().item() * 100.0)
            un_acc = float((un_preds == te_labels).float().mean().item() * 100.0)
        streaming_tm_accs.append(tm_acc)
        streaming_unscaled_accs.append(un_acc)

        elapsed = time.time() - t0
        print(f"Fold {test_sub:02d}/29: Offline={off_acc:.2f}% | CrEA(TM)={tm_acc:.2f}% | CrEA(Unscaled)={un_acc:.2f}% ({elapsed:.1f}s)")

        subject_details[f"sub-{test_sub:02d}"] = {
            "offline_acc": round(off_acc, 2),
            "streaming_acc": round(tm_acc, 2),
            "unscaled_streaming_acc": round(un_acc, 2),
            "cov_error_t1": round(float(err_tm[0] * 100.0), 2),
            "cov_error_t8": round(float(err_tm[7] * 100.0), 2),
            "cov_error_t60": round(float(err_tm[-1] * 100.0), 2),
            "unscaled_cov_error_t8": round(float(err_un[7] * 100.0), 2),
            "labels": te_labels.cpu().numpy().tolist(),
            "streaming_preds": tm_preds.cpu().numpy().tolist(),
            "offline_preds": off_preds.cpu().numpy().tolist(),
        }

    total_elapsed = time.time() - t_start
    off_arr = np.asarray(offline_accs, dtype=np.float64)
    tm_arr = np.asarray(streaming_tm_accs, dtype=np.float64)
    un_arr = np.asarray(streaming_unscaled_accs, dtype=np.float64)
    h_tm = float(stats.t.ppf(0.975, df=28) * stats.sem(tm_arr))

    off_c = np.round(off_arr * 0.6).astype(np.int64)
    tm_c = np.round(tm_arr * 0.6).astype(np.int64)
    p_tm_off = float(stats.wilcoxon(off_c, tm_c, alternative="two-sided")[1])

    print("\n" + "=" * 72)
    print("UNIFIED 29-FOLD LOSO SEQUENTIAL CrEA SIMULATION SUMMARY")
    print("=" * 72)
    print(f"Total Runtime:           {total_elapsed:.1f} s")
    print(f"Offline Batch EA (Ref):  {off_arr.mean():.2f}% +/- {off_arr.std(ddof=1):.2f}%")
    print(f"Trace-Matched CrEA:      {tm_arr.mean():.2f}% +/- {tm_arr.std(ddof=1):.2f}% (95% CI: [{tm_arr.mean()-h_tm:.2f}%, {tm_arr.mean()+h_tm:.2f}%], ret={tm_arr.mean()/off_arr.mean()*100:.1f}%, p={p_tm_off:.4f})")
    print(f"Unscaled CrEA:           {un_arr.mean():.2f}% +/- {un_arr.std(ddof=1):.2f}% (ret={un_arr.mean()/off_arr.mean()*100:.1f}%)")
    print("=" * 72)

    results = {
        "evaluation": "Unified 29-Fold LOSO Offline Simulation of Sequential CrEA",
        "cohort": "TU Berlin Mental Arithmetic (29 participants, 1,740 trials)",
        "protocol": "20 epochs, bs=64, AdamW lr=1.5e-3, wd=0.01, recon_w=0.1, Seed 42, zero future target trials m>k",
        "offline_mean_acc": round(float(off_arr.mean()), 2),
        "offline_std_acc": round(float(off_arr.std(ddof=1)), 2),
        "mean_streaming_acc": round(float(tm_arr.mean()), 2),
        "std_streaming_acc": round(float(tm_arr.std(ddof=1)), 2),
        "unscaled_streaming_acc": round(float(un_arr.mean()), 2),
        "unscaled_streaming_std": round(float(un_arr.std(ddof=1)), 2),
        "ci95_streaming": [round(float(tm_arr.mean() - h_tm), 2), round(float(tm_arr.mean() + h_tm), 2)],
        "retention_pct": round(float(tm_arr.mean() / off_arr.mean() * 100.0), 1),
        "wilcoxon_p_vs_offline": p_tm_off,
        "subjects": subject_details,
    }
    out_file = project_root / "reports/crea_streaming_evaluation_results.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved 29-fold sequential CrEA evaluation record to: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified 29-fold LOSO Sequential CrEA Simulation")
    parser.add_argument("--retrain", action="store_true", help="Retrain all 29 Seed-42 fold models from scratch")
    args = parser.parse_args()
    run_29fold_loso_streaming(retrain=args.retrain)
