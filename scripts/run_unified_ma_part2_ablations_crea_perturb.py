"""
Unified Canonical Benchmark Part 2 (MEP-101264 Route A):
Single-Codebase, Single-Protocol Ablations, Perturbations, Delay Scan, & CrEA Simulation
anchored strictly to the Seed-42 Canonical Full Model from Part 1 (20 ep, bs=64, lr=1.5e-3, wd=0.01, recon_w=0.1).

Computes and archives:
  1. Stream & Preprocessing Ablations (Without EA, Latent-Only, Direct-Only) [Table IIa]
  2. 2x2 Factorial Temporal Mechanism Ablations (Delay Prior Only, Causal Mask Only, Both Off) [Table IIb]
  3. Component-Level Regularization & Gating Isolation (6 removals, ZERO dual-Full conflict!) [Table III]
  4. Controlled Test-Input Perturbations on unified_ma_seed42_folds.pt (EEG & fNIRS explicitly labeled) [Table IV]
  5. Inference Candidate Delay Sensitivity Scan (tau_bar in [0.0..8.0]s preserving dispersion) [Fig S1a]
  6. Matched-Protocol Sequential CrEA Simulation on unified_ma_seed42_folds.pt [Sec V-C & Fig S2]
  7. Empirical Diagnostics Export (reports/real_diagnostics_data.json) + Sub-05 training curve history

Requires Part 1 outputs:
  - reports/unified_ma_table1_results.json
  - checkpoints/unified_ma_seed42_folds.pt
  - checkpoints/best_nvc_delayformer_sub05.pt

Outputs:
  - reports/unified_ma_part2_results.json
  - reports/mep_component_ablations_results.json (synced)
  - reports/real_29sub_benchmark_and_ablation_summary.json (synced for Fig S1)
  - reports/factorial_and_attention_results.json (synced for Fig S1)
  - reports/negative_controls_rigorous_results.json (synced)
  - reports/real_diagnostics_data.json (synced for Fig 2 & Fig S2)
"""

import json
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import scipy.linalg
import scipy.signal as spsig
import scipy.stats as stats
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data.preprocessing import offline_euclidean_alignment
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


def patch_gate_mode(model: NVCDelayFormer, gate_mode: str, p_droppath: float) -> None:
    model.gate.p_droppath = p_droppath
    if gate_mode == "full":
        return
    elif gate_mode == "no_entropy":
        def fwd_no_entropy(self, z_deep, z_shallow, logits_deep, logits_shallow):
            zeros_h = torch.zeros((z_deep.size(0), 1), device=z_deep.device, dtype=z_deep.dtype)
            gate_in = torch.cat([z_deep, z_shallow, zeros_h, zeros_h], dim=-1)
            gate = self.gate_net(gate_in)
            if self.training and self.p_droppath > 0.0:
                rand_val = torch.rand(1, device=z_deep.device).item()
                if rand_val < self.p_droppath / 2.0:
                    gate = torch.ones_like(gate)
                elif rand_val < self.p_droppath:
                    gate = torch.zeros_like(gate)
            z_fused = gate * z_deep + (1.0 - gate) * z_shallow
            return z_fused, gate
        model.gate.forward = types.MethodType(fwd_no_entropy, model.gate)
    elif gate_mode == "fixed_equal":
        def fwd_fixed(self, z_deep, z_shallow, logits_deep, logits_shallow):
            gate = torch.full_like(z_deep, 0.5)
            z_fused = 0.5 * z_deep + 0.5 * z_shallow
            return z_fused, gate
        model.gate.forward = types.MethodType(fwd_fixed, model.gate)
    else:
        raise ValueError(f"Unknown gate_mode: {gate_mode}")


def run_ablation_condition(
    name: str,
    eeg_bank: Dict[int, torch.Tensor],
    fnirs_bank: Dict[int, torch.Tensor],
    label_bank: Dict[int, torch.Tensor],
    all_subs: List[int],
    device: torch.device,
    master_seed: int = 42,
    readout_mode: str = "joint",
    use_delay_prior: bool = True,
    use_causal_mask: bool = True,
    gate_mode: str = "full",
    p_droppath: float = 0.15,
    aux_w: float = 0.2,
    recon_w: float = 0.1,
    margin_w: float = 0.08,
) -> Dict:
    epochs = 20
    bs = 64
    lr = 1.5e-3
    wd = 0.01
    criterion = nn.CrossEntropyLoss()

    fold_accs, fold_f1s = [], []
    t0 = time.time()

    for test_sub in all_subs:
        set_seed(master_seed + test_sub)
        pool = [s for s in all_subs if s != test_sub]
        start_idx = (test_sub - 1) % len(pool)
        val_ids = [pool[(start_idx + i) % len(pool)] for i in range(5)]
        train_ids = [s for s in pool if s not in val_ids]

        tr_e = torch.cat([eeg_bank[s] for s in train_ids], dim=0)
        tr_f = torch.cat([fnirs_bank[s] for s in train_ids], dim=0)
        tr_l = torch.cat([label_bank[s] for s in train_ids], dim=0)
        va_e = torch.cat([eeg_bank[s] for s in val_ids], dim=0)
        va_f = torch.cat([fnirs_bank[s] for s in val_ids], dim=0)
        va_l = torch.cat([label_bank[s] for s in val_ids], dim=0)
        te_e, te_f, te_l = eeg_bank[test_sub], fnirs_bank[test_sub], label_bank[test_sub]

        model = NVCDelayFormer(
            num_classes=2, eeg_channels=30, fnirs_channels=72,
            feature_dim=64, num_heads=4, learnable_delay=False,
            readout_mode=readout_mode,
        ).to(device)
        patch_gate_mode(model, gate_mode, p_droppath)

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
                logits, _, recon, (dl, sl) = model(
                    tr_e[b], tr_f[b],
                    use_delay_prior=use_delay_prior,
                    use_causal_mask=use_causal_mask,
                    return_recon=True,
                    return_branch_logits=True,
                )
                use_margin = (margin_w > 0.0) and (readout_mode != "latent_only")
                loss, _ = NVCDelayFormer.compute_composite_loss(
                    joint_logits=logits,
                    deep_logits=dl,
                    shallow_logits=sl,
                    targets=tr_l[b],
                    recon_pred=recon if recon_w > 0.0 else None,
                    recon_target=tr_f[b][:, :36, :] if recon_w > 0.0 else None,
                    shallow_weight=model.direct_readout.weight if use_margin else None,
                    aux_weight=aux_w,
                    recon_weight=recon_w,
                    margin_weight=margin_w if use_margin else 0.0,
                    criterion=criterion,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                vl, _ = model(va_e, va_f, use_delay_prior=use_delay_prior, use_causal_mask=use_causal_mask)
                vloss = criterion(vl, va_l).item()
                vacc = (vl.argmax(-1) == va_l).float().mean().item() * 100.0
                if vacc > best_va or (abs(vacc - best_va) < 1e-4 and vloss < best_vl):
                    best_va, best_vl = vacc, vloss
                    best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        model.eval()
        with torch.no_grad():
            tl, _ = model(te_e, te_f, use_delay_prior=use_delay_prior, use_causal_mask=use_causal_mask)
            preds = tl.argmax(-1).cpu().numpy()
            y_true = te_l.cpu().numpy()
            fold_accs.append(float(accuracy_score(y_true, preds) * 100.0))
            fold_f1s.append(float(f1_score(y_true, preds, average="macro") * 100.0))

    arr = np.asarray(fold_accs, dtype=np.float64)
    f1a = np.asarray(fold_f1s, dtype=np.float64)
    elapsed = round(time.time() - t0, 1)
    print(f"  [{name:<32}] Acc={arr.mean():.2f}+/-{arr.std(ddof=1):.2f}% | F1={f1a.mean():.2f}% ({elapsed:.1f}s)", flush=True)
    return {
        "mean_acc": round(float(arr.mean()), 2),
        "std_acc": round(float(arr.std(ddof=1)), 2),
        "ci_95": compute_ci95(fold_accs),
        "mean_f1": round(float(f1a.mean()), 2),
        "std_f1": round(float(f1a.std(ddof=1)), 2),
        "fold_accs": [round(float(x), 4) for x in fold_accs],
        "fold_f1s": [round(float(x), 4) for x in fold_f1s],
        "elapsed_sec": elapsed,
    }


def record_sub05_history(
    eeg_bank: Dict[int, torch.Tensor],
    fnirs_bank: Dict[int, torch.Tensor],
    label_bank: Dict[int, torch.Tensor],
    all_subs: List[int],
    device: torch.device,
) -> Dict:
    test_sub = 5
    epochs = 20
    bs = 64
    lr = 1.5e-3
    wd = 0.01
    set_seed(42 + test_sub)
    pool = [s for s in all_subs if s != test_sub]
    start_idx = (test_sub - 1) % len(pool)
    val_ids = [pool[(start_idx + i) % len(pool)] for i in range(5)]
    train_ids = [s for s in pool if s not in val_ids]

    tr_e = torch.cat([eeg_bank[s] for s in train_ids], dim=0)
    tr_f = torch.cat([fnirs_bank[s] for s in train_ids], dim=0)
    tr_l = torch.cat([label_bank[s] for s in train_ids], dim=0)
    va_e = torch.cat([eeg_bank[s] for s in val_ids], dim=0)
    va_f = torch.cat([fnirs_bank[s] for s in val_ids], dim=0)
    va_l = torch.cat([label_bank[s] for s in val_ids], dim=0)

    model = NVCDelayFormer(
        num_classes=2, eeg_channels=30, fnirs_channels=72,
        feature_dim=64, num_heads=4, learnable_delay=False
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    opt = AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = get_warmup_cosine_scheduler(opt, warmup_epochs=2, total_epochs=epochs)

    hist = {"epoch": [], "train_loss_total": [], "train_loss_ce": [], "train_loss_recon": [], "val_loss_ce": [], "val_acc": []}
    n_tr = tr_e.size(0)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        s_tot = s_ce = s_rec = 0.0
        nb = 0
        for i in range(0, n_tr, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            logits, _, recon, (dl, sl) = model(
                tr_e[b], tr_f[b], use_delay_prior=True, use_causal_mask=True,
                return_recon=True, return_branch_logits=True
            )
            loss, comp = NVCDelayFormer.compute_composite_loss(
                logits, dl, sl, tr_l[b], recon_pred=recon, recon_target=tr_f[b][:, :36, :],
                shallow_weight=model.direct_readout.weight,
                aux_weight=0.2, recon_weight=0.1, margin_weight=0.08, criterion=criterion
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            s_tot += float(loss.item())
            s_ce += float(comp["loss_joint"].item())
            s_rec += float(comp["loss_recon"].item())
            nb += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            vl, _ = model(va_e, va_f)
            vce = float(criterion(vl, va_l).item())
            vacc = float((vl.argmax(-1) == va_l).float().mean().item() * 100.0)
        hist["epoch"].append(ep)
        hist["train_loss_total"].append(round(s_tot / nb, 6))
        hist["train_loss_ce"].append(round(s_ce / nb, 6))
        hist["train_loss_recon"].append(round(s_rec / nb, 6))
        hist["val_loss_ce"].append(round(vce, 6))
        hist["val_acc"].append(round(vacc, 4))
    return hist


def align_crea_sequence(
    X_raw: np.ndarray,
    R_src: np.ndarray,
    mode: str = "trace_matched",
    kappa0: float = 5.0,
    reg_eps: float = 1e-5,
):
    N, C, T = X_raw.shape
    covs = np.array([np.cov(X_raw[i]) + reg_eps * np.eye(C) for i in range(N)], dtype=np.float64)
    R_off = np.mean(covs, axis=0)
    norm_off = float(np.linalg.norm(R_off, "fro"))

    if mode == "trace_matched":
        gamma = float(np.trace(covs[0]) / np.trace(R_src))
        R_prior = R_src * gamma
    elif mode == "unscaled":
        R_prior = R_src.copy()
    elif mode == "identity_trace_matched":
        R_prior = np.eye(C, dtype=np.float64) * float(np.trace(covs[0]) / C)
    else:
        raise ValueError(f"Unknown CrEA mode: {mode}")

    R_acc = kappa0 * R_prior.copy()
    total_w = float(kappa0)
    X_out = np.zeros_like(X_raw, dtype=np.float32)
    rel_errors = np.zeros(N, dtype=np.float64)

    for i in range(N):
        R_acc += covs[i]
        total_w += 1.0
        R_k = R_acc / total_w
        rel_errors[i] = float(np.linalg.norm(R_k - R_off, "fro") / norm_off * 100.0)
        vals, vecs = scipy.linalg.eigh(R_k)
        vals = np.maximum(vals, 1e-8)
        inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T
        X_out[i] = (inv_sqrt @ X_raw[i]).astype(np.float32)

    return X_out, rel_errors


def add_stats_vs_full(variants_dict: Dict, full_accs: np.ndarray, ordered_keys: List[str], bh_groups: List[List[str]]) -> None:
    full_mean = float(full_accs.mean())
    for k in ordered_keys:
        arr = np.asarray(variants_dict[k]["fold_accs"], dtype=np.float64)
        p_val = exact_wilcoxon(full_accs, arr, scale=0.6)
        variants_dict[k]["delta_pp"] = round(float(arr.mean() - full_mean), 2)
        variants_dict[k]["wilcoxon_p"] = p_val
    for grp in bh_groups:
        p_list = [variants_dict[k]["wilcoxon_p"] for k in grp]
        for k, qv in zip(grp, bh_fdr(p_list)):
            variants_dict[k]["bh_q"] = qv


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Running Unified Canonical MA Part 2 Suite on {device}", flush=True)

    table1_path = project_root / "reports/unified_ma_table1_results.json"
    folds_ckpt_path = project_root / "checkpoints/unified_ma_seed42_folds.pt"
    assert table1_path.exists() and folds_ckpt_path.exists(), "Part 1 outputs must exist before running Part 2!"

    table1 = json.loads(table1_path.read_text(encoding="utf-8"))
    fold_states = torch.load(folds_ckpt_path, map_location="cpu", weights_only=False)
    full_s42_accs = np.asarray(table1["NVC-DelayFormer"]["sub_s42"], dtype=np.float64)
    full_s42_entry = {
        "mean_acc": table1["NVC-DelayFormer"]["seed_42"],
        "std_acc": table1["NVC-DelayFormer"]["seed_42_std"],
        "ci_95": table1["NVC-DelayFormer"]["seed_42_ci95"],
        "mean_f1": table1["NVC-DelayFormer"]["seed_42_f1"],
        "fold_accs": [round(float(x), 4) for x in full_s42_accs],
        "delta_pp": 0.0,
        "wilcoxon_p": None,
        "bh_q": None,
    }
    print(f"    Anchored Seed-42 Full Model: {full_s42_entry['mean_acc']:.2f} +/- {full_s42_entry['std_acc']:.2f}% (F1={full_s42_entry['mean_f1']:.2f}%)", flush=True)

    proc_dir = project_root / "data/processed"
    all_subs = list(range(1, 30))
    raw_eeg_np, ea_eeg_np = {}, {}
    cache_eeg_ea, cache_eeg_raw, cache_fnirs, cache_labels, sub_covs = {}, {}, {}, {}, {}

    for sid in all_subs:
        d = torch.load(proc_dir / f"sub-{sid:02d}" / "ma_epochs.pt", map_location="cpu", weights_only=True)
        e_raw = d["eeg"].numpy()
        e_ea = offline_euclidean_alignment(e_raw)
        raw_eeg_np[sid] = e_raw
        ea_eeg_np[sid] = e_ea
        cache_eeg_raw[sid] = torch.from_numpy(e_raw).float().to(device)
        cache_eeg_ea[sid] = torch.from_numpy(e_ea).float().to(device)
        cache_fnirs[sid] = (d["fnirs"] * 1e4).to(device)
        cache_labels[sid] = d["labels"].to(device)
        sub_covs[sid] = [np.cov(e_raw[t]) + 1e-5 * np.eye(30) for t in range(len(e_raw))]

    cache_path = project_root / "reports/unified_ma_part2_cache.json"
    part2_cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    # 1. Stream & Preprocessing + 2x2 Factorial Ablations (Table II)
    table2_specs = [
        ("Without EA", dict(use_ea=False, readout_mode="joint", use_delay_prior=True, use_causal_mask=True)),
        ("Latent-Only (Deep Stream)", dict(use_ea=True, readout_mode="latent_only", use_delay_prior=True, use_causal_mask=True)),
        ("Direct-Only (Shallow Stream)", dict(use_ea=True, readout_mode="direct_only", use_delay_prior=True, use_causal_mask=True)),
        ("Delay Prior Only (P_on, M_off)", dict(use_ea=True, readout_mode="joint", use_delay_prior=True, use_causal_mask=False)),
        ("Causal Mask Only (P_off, M_on)", dict(use_ea=True, readout_mode="joint", use_delay_prior=False, use_causal_mask=True)),
        ("Both Priors Off (P_off, M_off)", dict(use_ea=True, readout_mode="joint", use_delay_prior=False, use_causal_mask=False)),
    ]
    # 2. Component-Level Isolation (Table III)
    table3_specs = [
        ("w/o Stream DropPath (p=0)", dict(use_ea=True, gate_mode="full", p_droppath=0.0, aux_w=0.2, recon_w=0.1, margin_w=0.08)),
        ("w/o Branch Aux CE (lambda_aux=0)", dict(use_ea=True, gate_mode="full", p_droppath=0.15, aux_w=0.0, recon_w=0.1, margin_w=0.08)),
        ("w/o Aux HbO Recon (lambda_recon=0)", dict(use_ea=True, gate_mode="full", p_droppath=0.15, aux_w=0.2, recon_w=0.0, margin_w=0.08)),
        ("Fixed Equal Fusion (g=0.5)", dict(use_ea=True, gate_mode="fixed_equal", p_droppath=0.0, aux_w=0.2, recon_w=0.1, margin_w=0.08)),
        ("w/o Shallow L2 Margin (lambda_margin=0)", dict(use_ea=True, gate_mode="full", p_droppath=0.15, aux_w=0.2, recon_w=0.1, margin_w=0.0)),
        ("w/o Entropy Input in Gate (H=0)", dict(use_ea=True, gate_mode="no_entropy", p_droppath=0.15, aux_w=0.2, recon_w=0.1, margin_w=0.08)),
    ]

    print("\n--- Step 1: Running Unified Table II & Table III Retraining Ablations ---", flush=True)
    for cname, kw in table2_specs + table3_specs:
        if cname not in part2_cache:
            kw_run = dict(kw)
            use_ea = kw_run.pop("use_ea", True)
            part2_cache[cname] = run_ablation_condition(
                cname,
                cache_eeg_ea if use_ea else cache_eeg_raw,
                cache_fnirs,
                cache_labels,
                all_subs,
                device,
                master_seed=42,
                **kw_run,
            )
            cache_path.write_text(json.dumps(part2_cache, indent=2), encoding="utf-8")

    # Compute Table II stats (within-tier BH q AND 6-test joint BH q)
    table2_dict = {"Full Architecture (P_on, M_on)": full_s42_entry}
    t2_keys = [k for k, _ in table2_specs]
    for k in t2_keys:
        table2_dict[k] = dict(part2_cache[k])
    add_stats_vs_full(
        table2_dict,
        full_s42_accs,
        t2_keys,
        bh_groups=[t2_keys[:3], t2_keys[3:]],
    )
    # Also store joint 6-test BH q for Table II
    for k, qj in zip(t2_keys, bh_fdr([table2_dict[k]["wilcoxon_p"] for k in t2_keys])):
        table2_dict[k]["bh_q_joint6"] = qj

    # 2x2 factorial marginal effects
    acc_11 = float(full_s42_accs.mean())
    acc_10 = float(np.mean(table2_dict["Delay Prior Only (P_on, M_off)"]["fold_accs"]))
    acc_01 = float(np.mean(table2_dict["Causal Mask Only (P_off, M_on)"]["fold_accs"]))
    acc_00 = float(np.mean(table2_dict["Both Priors Off (P_off, M_off)"]["fold_accs"]))
    factorial_marginal = {
        "P_marginal_pp": round(0.5 * ((acc_11 - acc_01) + (acc_10 - acc_00)), 2),
        "M_marginal_pp": round(0.5 * ((acc_11 - acc_10) + (acc_01 - acc_00)), 2),
        "joint_gain_pp": round(acc_11 - acc_00, 2),
    }

    # Compute Table III stats (6-test BH q)
    table3_dict = {"Full Model (Eq. 8)": full_s42_entry}
    t3_keys = [k for k, _ in table3_specs]
    for k in t3_keys:
        table3_dict[k] = dict(part2_cache[k])
    add_stats_vs_full(table3_dict, full_s42_accs, t3_keys, bh_groups=[t3_keys])

    # Verify / record Sub-05 training history
    print("\n--- Step 2: Recording Canonical Sub-05 Training Curves ---", flush=True)
    sub05_history = record_sub05_history(cache_eeg_ea, cache_fnirs, cache_labels, all_subs, device)

    # Load Seed-42 fold models once into GPU/memory for Step 3, 4, 5
    fold_models: Dict[int, NVCDelayFormer] = {}
    verify_s42 = []
    for sid in all_subs:
        m = NVCDelayFormer(num_classes=2, eeg_channels=30, fnirs_channels=72, feature_dim=64, num_heads=4, learnable_delay=False).to(device)
        m.load_state_dict({k: v.to(device) for k, v in fold_states[sid].items()})
        m.eval()
        fold_models[sid] = m
        with torch.no_grad():
            preds = m(cache_eeg_ea[sid], cache_fnirs[sid])[0].argmax(-1).cpu().numpy()
            verify_s42.append(float(accuracy_score(cache_labels[sid].cpu().numpy(), preds) * 100.0))
    assert np.allclose(verify_s42, full_s42_accs, atol=1e-3), "Loaded checkpoints do not match Seed-42 Table I!"

    # Step 3: Controlled Input Perturbations (NO retraining!)
    print("\n--- Step 3: Running Controlled Input Perturbations on Seed-42 Checkpoints ---", flush=True)
    # Exact -3dB cutoff of causal exponential smoother y[t] = 0.85 y[t-1] + 0.15 x[t] at fs=100 Hz
    w_freq, h_resp = spsig.freqz([0.15], [1.0, -0.85], fs=100.0)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h_resp), 1e-12))
    idx_3db = int(np.argmin(np.abs(mag_db - (-3.0))))
    causal_fc_hz = round(float(w_freq[idx_3db]), 2)

    num_mc = 10
    pert_accs = {
        "Within-class EEG permutation": [],
        "Across-class EEG permutation": [],
        "Circular EEG temporal shift (5.0 s)": [],
        "Circular fNIRS temporal shift (5.0 s)": [],
        f"Causal low-pass EEG smoothing (fc={causal_fc_hz:.2f} Hz)": [],
    }
    smooth_key = f"Causal low-pass EEG smoothing (fc={causal_fc_hz:.2f} Hz)"

    for sid in all_subs:
        m = fold_models[sid]
        te_e, te_f, te_l = cache_eeg_ea[sid], cache_fnirs[sid], cache_labels[sid]
        y_true = te_l.cpu().numpy()
        idx0 = (te_l == 0).nonzero(as_tuple=True)[0]
        idx1 = (te_l == 1).nonzero(as_tuple=True)[0]

        w_mc, a_mc = [], []
        for rep in range(num_mc):
            torch.manual_seed(1000 + sid * 100 + rep)
            pe_w = te_e.clone()
            pe_w[idx0] = te_e[idx0[torch.randperm(len(idx0), device=device)]]
            pe_w[idx1] = te_e[idx1[torch.randperm(len(idx1), device=device)]]
            torch.manual_seed(2000 + sid * 100 + rep)
            pe_a = te_e[torch.randperm(te_e.size(0), device=device)]
            with torch.no_grad():
                pw = m(pe_w, te_f)[0].argmax(-1).cpu().numpy()
                pa = m(pe_a, te_f)[0].argmax(-1).cpu().numpy()
                w_mc.append(float(accuracy_score(y_true, pw) * 100.0))
                a_mc.append(float(accuracy_score(y_true, pa) * 100.0))
        pert_accs["Within-class EEG permutation"].append(float(np.mean(w_mc)))
        pert_accs["Across-class EEG permutation"].append(float(np.mean(a_mc)))

        # 5.0 s circular shifts: EEG = 500 samples @ 100 Hz; fNIRS = 52 samples @ 124/12 Hz (5.03 s)
        with torch.no_grad():
            e_shift = torch.roll(te_e, shifts=500, dims=-1)
            f_shift = torch.roll(te_f, shifts=52, dims=-1)
            p_es = m(e_shift, te_f)[0].argmax(-1).cpu().numpy()
            p_fs = m(te_e, f_shift)[0].argmax(-1).cpu().numpy()
            pert_accs["Circular EEG temporal shift (5.0 s)"].append(float(accuracy_score(y_true, p_es) * 100.0))
            pert_accs["Circular fNIRS temporal shift (5.0 s)"].append(float(accuracy_score(y_true, p_fs) * 100.0))

            # Causal exponential smoother on EEG (alpha=0.85, single-pass causal)
            e_sm = te_e.clone()
            for t in range(1, e_sm.size(-1)):
                e_sm[..., t] = 0.85 * e_sm[..., t - 1] + 0.15 * te_e[..., t]
            p_sm = m(e_sm, te_f)[0].argmax(-1).cpu().numpy()
            pert_accs[smooth_key].append(float(accuracy_score(y_true, p_sm) * 100.0))

    perturb_summary = {}
    p_names = list(pert_accs.keys())
    p_vals_list = []
    for pname in p_names:
        arr = np.asarray(pert_accs[pname], dtype=np.float64)
        diff = full_s42_accs - arr
        t_stat, p_t = stats.ttest_1samp(diff, 0.0, alternative="two-sided")
        pert_scale = 6.0 if "permutation" in pname else 0.6
        p_w = exact_wilcoxon(full_s42_accs, arr, scale=pert_scale)
        p_vals_list.append(float(p_w))
        perturb_summary[pname] = {
            "mean_acc": round(float(arr.mean()), 2),
            "std_acc": round(float(arr.std(ddof=1)), 2),
            "ci_95": compute_ci95(pert_accs[pname]),
            "delta_pp": round(float(arr.mean() - full_s42_accs.mean()), 2),
            "t_stat": float(t_stat),
            "t_p": float(p_t),
            "wilcoxon_p": float(p_w),
            "fold_accs": [round(float(x), 4) for x in arr],
        }
    for pname, qv in zip(p_names, bh_fdr(p_vals_list)):
        perturb_summary[pname]["bh_q"] = qv
        d = perturb_summary[pname]
        print(f"  [{pname:<44}] Acc={d['mean_acc']:.2f}+/-{d['std_acc']:.2f}% | Delta={d['delta_pp']:+.2f}pp | p={d['wilcoxon_p']:.4e} | q={qv:.4e}", flush=True)

    # Step 4: Inference Candidate Delay Sensitivity Scan (preserving [3.5, 4.5, 5.5, 6.5] offsets around bar_tau)
    print("\n--- Step 4: Running Candidate Delay Sensitivity Scan (tau_bar in 0.0..8.0 s) ---", flush=True)
    tau_sweep = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    base_offsets = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=device, dtype=torch.float32)
    delay_sweep = {}
    for bar_tau in tau_sweep:
        accs_t = []
        for sid in all_subs:
            m = fold_models[sid]
            orig_tau = m.cross_attention.tau.clone()
            m.cross_attention.tau.copy_(base_offsets + bar_tau)
            with torch.no_grad():
                preds = m(cache_eeg_ea[sid], cache_fnirs[sid])[0].argmax(-1).cpu().numpy()
                accs_t.append(float(accuracy_score(cache_labels[sid].cpu().numpy(), preds) * 100.0))
            m.cross_attention.tau.copy_(orig_tau)
        arr = np.asarray(accs_t, dtype=np.float64)
        delay_sweep[f"{bar_tau:.1f}"] = {
            "mean_acc": round(float(arr.mean()), 2),
            "std_acc": round(float(arr.std(ddof=1)), 2),
            "ci_95": compute_ci95(accs_t),
            "fold_accs": [round(float(x), 4) for x in arr],
        }
        print(f"  tau_bar={bar_tau:.1f}s -> {arr.mean():.2f}+/-{arr.std(ddof=1):.2f}%", flush=True)
    p_tau_8_vs_0 = exact_wilcoxon(delay_sweep["8.0"]["fold_accs"], delay_sweep["0.0"]["fold_accs"], scale=0.6)
    p_tau_8_vs_5 = exact_wilcoxon(delay_sweep["8.0"]["fold_accs"], delay_sweep["5.0"]["fold_accs"], scale=0.6)

    # Step 5: Matched-Protocol Sequential CrEA Simulation on Seed-42 Checkpoints
    print("\n--- Step 5: Running Matched-Protocol Sequential CrEA Simulation ---", flush=True)
    crea_modes = [
        "Offline Batch EA",
        "CrEA Trace-Matched",
        "CrEA Unscaled",
        "CrEA Identity Trace-Matched",
        "No Alignment (Raw)",
    ]
    crea_accs = {m: [] for m in crea_modes}
    crea_f1s = {m: [] for m in crea_modes}
    err_curves = {m: [] for m in ["CrEA Trace-Matched", "CrEA Unscaled", "CrEA Identity Trace-Matched"]}

    for sid in all_subs:
        m = fold_models[sid]
        pool = [s for s in all_subs if s != sid]
        start_idx = (sid - 1) % len(pool)
        val_ids = [pool[(start_idx + i) % len(pool)] for i in range(5)]
        train_ids = [s for s in pool if s not in val_ids]
        R_src = np.mean([c for tid in train_ids for c in sub_covs[tid]], axis=0)

        te_raw = raw_eeg_np[sid]
        te_tm, e_tm = align_crea_sequence(te_raw, R_src, mode="trace_matched", kappa0=5.0)
        te_un, e_un = align_crea_sequence(te_raw, R_src, mode="unscaled", kappa0=5.0)
        te_id, e_id = align_crea_sequence(te_raw, R_src, mode="identity_trace_matched", kappa0=5.0)
        err_curves["CrEA Trace-Matched"].append(e_tm)
        err_curves["CrEA Unscaled"].append(e_un)
        err_curves["CrEA Identity Trace-Matched"].append(e_id)

        y_true = cache_labels[sid].cpu().numpy()
        te_f = cache_fnirs[sid]
        inputs_map = {
            "Offline Batch EA": cache_eeg_ea[sid],
            "CrEA Trace-Matched": torch.from_numpy(te_tm).float().to(device),
            "CrEA Unscaled": torch.from_numpy(te_un).float().to(device),
            "CrEA Identity Trace-Matched": torch.from_numpy(te_id).float().to(device),
            "No Alignment (Raw)": cache_eeg_raw[sid],
        }
        with torch.no_grad():
            for cmode, x_e in inputs_map.items():
                preds = m(x_e, te_f)[0].argmax(-1).cpu().numpy()
                crea_accs[cmode].append(float(accuracy_score(y_true, preds) * 100.0))
                crea_f1s[cmode].append(float(f1_score(y_true, preds, average="macro") * 100.0))

    crea_summary = {"alignment_modes": {}, "covariance_error_pct": {}}
    off_arr = np.asarray(crea_accs["Offline Batch EA"], dtype=np.float64)
    tm_arr = np.asarray(crea_accs["CrEA Trace-Matched"], dtype=np.float64)
    for cmode in crea_modes:
        arr = np.asarray(crea_accs[cmode], dtype=np.float64)
        f1a = np.asarray(crea_f1s[cmode], dtype=np.float64)
        p_off = None if cmode == "Offline Batch EA" else exact_wilcoxon(off_arr, arr, scale=0.6)
        p_tm = None if cmode == "CrEA Trace-Matched" else exact_wilcoxon(tm_arr, arr, scale=0.6)
        crea_summary["alignment_modes"][cmode] = {
            "mean_acc": round(float(arr.mean()), 2),
            "std_acc": round(float(arr.std(ddof=1)), 2),
            "ci_95": compute_ci95(crea_accs[cmode]),
            "mean_f1": round(float(f1a.mean()), 2),
            "retention_vs_offline_pct": round(float(arr.mean() / off_arr.mean() * 100.0), 2),
            "wilcoxon_p_vs_offline": p_off,
            "wilcoxon_p_vs_trace_matched": p_tm,
            "fold_accs": [round(float(x), 4) for x in arr],
        }
        print(f"  [{cmode:<28}] Acc={arr.mean():.2f}+/-{arr.std(ddof=1):.2f}% | Ret={crea_summary['alignment_modes'][cmode]['retention_vs_offline_pct']:.1f}% | p_off={p_off}", flush=True)

    mean_err_tm = np.asarray(err_curves["CrEA Trace-Matched"]).mean(axis=0)
    mean_err_un = np.asarray(err_curves["CrEA Unscaled"]).mean(axis=0)
    mean_err_id = np.asarray(err_curves["CrEA Identity Trace-Matched"]).mean(axis=0)
    for cname, curve in [
        ("CrEA Trace-Matched", mean_err_tm),
        ("CrEA Unscaled", mean_err_un),
        ("CrEA Identity Trace-Matched", mean_err_id),
    ]:
        crea_summary["covariance_error_pct"][cname] = {
            "trial_1": round(float(curve[0]), 2),
            "trial_5": round(float(curve[4]), 2),
            "trial_8": round(float(curve[7]), 2),
            "trial_60": round(float(curve[59]), 2),
        }
    print("  Covariance errors (%):", crea_summary["covariance_error_pct"], flush=True)

    # Step 6: Export real_diagnostics_data.json using updated best_nvc_delayformer_sub05.pt
    print("\n--- Step 6: Exporting Empirical Attention & Gate Diagnostics ---", flush=True)
    sub05_ckpt = torch.load(project_root / "checkpoints/best_nvc_delayformer_sub05.pt", map_location=device, weights_only=False)
    m05 = NVCDelayFormer(num_classes=2, eeg_channels=30, fnirs_channels=72, feature_dim=64, num_heads=4, learnable_delay=False).to(device)
    m05.load_state_dict({k: v.to(device) for k, v in sub05_ckpt["model_state"].items()})
    m05.eval()

    def get_gates(pt_path: Path, scale_fnirs: float = 1e4):
        d = torch.load(pt_path, map_location="cpu", weights_only=True)
        e_t = torch.from_numpy(offline_euclidean_alignment(d["eeg"].numpy())).float().to(device)
        f_t = (d["fnirs"] * scale_fnirs).to(device)
        with torch.no_grad():
            _, _, g = m05(e_t, f_t, return_gate=True)
        return g.mean(dim=-1).cpu().numpy().tolist(), g.cpu().numpy().flatten().tolist()

    ma_tm, ma_ch = get_gates(project_root / "data/processed/sub-05/ma_epochs.pt", scale_fnirs=1e4)
    mi_tm, mi_ch = get_gates(project_root / "data/processed_shin2017_mi/sub-05/mi_epochs.pt", scale_fnirs=1e4)
    nb_tm, nb_ch = get_gates(project_root / "data/processed_shin2018_nback/sub-05/nback_epochs.pt", scale_fnirs=500.0)

    with torch.no_grad():
        _, attn5 = m05(cache_eeg_ea[5], cache_fnirs[5])
    mean_attn = attn5.mean(dim=(0, 1)).cpu().numpy()

    diag_out = {
        "crea_trials": list(range(1, 61)),
        "crea_error_shrinkage": [round(float(x), 4) for x in mean_err_tm],
        "crea_error_unscaled": [round(float(x), 4) for x in mean_err_un],
        "crea_error_naive": [round(float(x), 4) for x in mean_err_id],
        "crea_error_summary": crea_summary["covariance_error_pct"],
        "ma_gate_trial_means": [round(float(x), 4) for x in ma_tm],
        "mi_gate_trial_means": [round(float(x), 4) for x in mi_tm],
        "nback_gate_trial_means": [round(float(x), 4) for x in nb_tm],
        "ma_gate_channels": [round(float(x), 4) for x in ma_ch[:256]],
        "mi_gate_channels": [round(float(x), 4) for x in mi_ch[:256]],
        "nback_gate_channels": [round(float(x), 4) for x in nb_ch[:256]],
        "attention_matrix": [[round(float(v), 6) for v in row] for row in mean_attn],
    }
    (project_root / "reports/real_diagnostics_data.json").write_text(json.dumps(diag_out, indent=2), encoding="utf-8")

    # Assemble & write unified Part 2 JSON + synced legacy filenames
    part2_out = {
        "metadata": {
            "protocol": "Canonical 29-fold LOSO, NVCDelayFormer (63,932 params), 20 epochs, bs=64, AdamW lr=1.5e-3, wd=0.01, recon_w=0.1, Seed 42",
            "anchored_full_s42_mean": full_s42_entry["mean_acc"],
            "anchored_full_s42_std": full_s42_entry["std_acc"],
            "causal_smoother_fc_hz": causal_fc_hz,
        },
        "table2_stream_and_factorial": table2_dict,
        "table2_factorial_marginal": factorial_marginal,
        "table3_component_ablations": table3_dict,
        "table4_perturbations": perturb_summary,
        "delay_sensitivity_scan": {
            "tau_grid": delay_sweep,
            "p_8s_vs_0s": p_tau_8_vs_0,
            "p_8s_vs_5s": p_tau_8_vs_5,
        },
        "crea_simulation": crea_summary,
        "sub05_training_history": sub05_history,
    }
    (project_root / "reports/unified_ma_part2_results.json").write_text(json.dumps(part2_out, indent=2), encoding="utf-8")

    # Sync Fig S1 & other dependent JSONs
    (project_root / "reports/mep_component_ablations_results.json").write_text(
        json.dumps({"metadata": part2_out["metadata"], "variants": table3_dict}, indent=2),
        encoding="utf-8",
    )
    (project_root / "reports/real_29sub_benchmark_and_ablation_summary.json").write_text(
        json.dumps({"delay_sweep": delay_sweep, "p_8s_vs_0s": p_tau_8_vs_0, "p_8s_vs_5s": p_tau_8_vs_5}, indent=2),
        encoding="utf-8",
    )
    (project_root / "reports/factorial_and_attention_results.json").write_text(
        json.dumps({
            "factorial_ablation": {
                "P_on_M_on (Full Architecture)": {"mean": table2_dict["Full Architecture (P_on, M_on)"]["mean_acc"], "std": table2_dict["Full Architecture (P_on, M_on)"]["std_acc"], "fold_accs": table2_dict["Full Architecture (P_on, M_on)"]["fold_accs"]},
                "P_on_M_off (Delay Prior Only)": {"mean": table2_dict["Delay Prior Only (P_on, M_off)"]["mean_acc"], "std": table2_dict["Delay Prior Only (P_on, M_off)"]["std_acc"], "fold_accs": table2_dict["Delay Prior Only (P_on, M_off)"]["fold_accs"]},
                "P_off_M_on (Causal Mask Only)": {"mean": table2_dict["Causal Mask Only (P_off, M_on)"]["mean_acc"], "std": table2_dict["Causal Mask Only (P_off, M_on)"]["std_acc"], "fold_accs": table2_dict["Causal Mask Only (P_off, M_on)"]["fold_accs"]},
                "P_off_M_off (Uniform / Standard)": {"mean": table2_dict["Both Priors Off (P_off, M_off)"]["mean_acc"], "std": table2_dict["Both Priors Off (P_off, M_off)"]["std_acc"], "fold_accs": table2_dict["Both Priors Off (P_off, M_off)"]["fold_accs"]},
            },
            "marginal_effects": factorial_marginal,
        }, indent=2),
        encoding="utf-8",
    )
    (project_root / "reports/negative_controls_rigorous_results.json").write_text(
        json.dumps({
            "full_model": {"mean_acc": full_s42_entry["mean_acc"], "std_acc": full_s42_entry["std_acc"], "fold_accs": full_s42_entry["fold_accs"]},
            "controls": perturb_summary,
            "sub05_training_history": sub05_history,
        }, indent=2),
        encoding="utf-8",
    )
    print("\n[+] Part 2 complete! Saved reports/unified_ma_part2_results.json and synced dependent artifacts.", flush=True)


if __name__ == "__main__":
    main()
