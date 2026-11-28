"""
Unified Canonical Engineering Profiling & Physical Window Sweep (MEP-101264 Route A):
1. Profiles ALL Table I & EEG comparator architectures in ONE clean idle-GPU/CPU session:
   EEG-CNN, fNIRS-CNN, Feature-Concat, Standard-Attention, FGANet, EFMLNet, MBC-ATT,
   Standard 2D-EEGNet, ATCNet (braindecode), EEG Conformer (braindecode), and NVC-DelayFormer.
2. Profiles CPU single-trial causal preprocessing + CrEA whitening (500 runs).
3. Runs canonical 20-epoch physical window truncation sweep (T_win in 10.0, 7.5, 5.0, 3.0 s)
   with matched offline EA on truncated EEG and (fnirs * 1e4), reporting Accuracy, Macro F1,
   Wolpaw ITR (bits/min), MACs, GPU & CPU batch-1 latency.
"""

import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import scipy.signal as signal
import scipy.stats as stats
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.flop_counter import FlopCounterMode

from braindecode.models import ATCNet, EEGConformer

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data.mbll import compute_mbll_inversion_matrix
from src.data.preprocessing import CausalRecursiveEA, offline_euclidean_alignment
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


def wolpaw_itr_bits_per_min(acc_pct: float, n_classes: int, trial_sec: float) -> float:
    p = min(max(acc_pct / 100.0, 1e-6), 1.0 - 1e-6)
    if p <= 1.0 / n_classes:
        bpt = 0.0
    else:
        bpt = math.log2(n_classes) + p * math.log2(p) + (1.0 - p) * math.log2((1.0 - p) / (n_classes - 1))
    return round(float(bpt * (60.0 / trial_sec)), 2)


def exact_wilcoxon(a_pct, b_pct, scale: float) -> float:
    ac = np.round(np.asarray(a_pct, dtype=np.float64) * scale).astype(np.int64)
    bc = np.round(np.asarray(b_pct, dtype=np.float64) * scale).astype(np.int64)
    if np.all(ac == bc):
        return 1.0
    return float(stats.wilcoxon(ac, bc, alternative="two-sided")[1])


def profile_model(model: nn.Module, kind: str, x_e: torch.Tensor, x_n: torch.Tensor, device: torch.device, warmup: int, runs: int) -> Dict:
    model = model.to(device).eval()
    xe = x_e.to(device)
    xn = x_n.to(device)
    is_cuda = (device.type == "cuda")

    def call():
        if kind == "eeg":
            return model(xe)
        elif kind == "fnirs":
            return model(xn)
        return model(xe, xn)

    with torch.no_grad():
        for _ in range(warmup):
            _ = call()
        if is_cuda:
            torch.cuda.synchronize()
        lat = []
        for _ in range(runs):
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = call()
            if is_cuda:
                torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(lat, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def count_macs(model: nn.Module, kind: str, x_e: torch.Tensor, x_n: torch.Tensor) -> Dict:
    model_cpu = model.cpu().eval()
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            if kind == "eeg":
                _ = model_cpu(x_e)
            elif kind == "fnirs":
                _ = model_cpu(x_n)
            else:
                _ = model_cpu(x_e, x_n)
    flops = int(fc.get_total_flops())
    macs = flops // 2
    return {"flops": flops, "macs": macs, "m_flops": round(flops / 1e6, 2), "m_macs": round(macs / 1e6, 2)}


def profile_causal_preprocessing() -> Dict:
    rng = np.random.default_rng(42)
    eeg_trial = rng.standard_normal((30, 1000)).astype(np.float64)
    od_trial = rng.standard_normal((36, 2, 124)).astype(np.float64)

    sos_eeg = signal.butter(4, [0.5 / 50.0, 45.0 / 50.0], btype="band", output="sos")
    sos_nirs = signal.butter(4, [0.01 / (10.3333 / 2.0), 0.10 / (10.3333 / 2.0)], btype="band", output="sos")
    inv_mat = compute_mbll_inversion_matrix(760, 850, dpf_1=6.51, dpf_2=5.86, optode_distance_mm=30.0)
    crea = CausalRecursiveEA(channels=30, shrinkage_alpha=5.0, R_source=np.eye(30))

    t_fc, t_mbll, t_crea, t_tot = [], [], [], []
    for _ in range(500):
        t0 = time.perf_counter()
        ef = signal.sosfilt(sos_eeg, eeg_trial, axis=-1)
        ec = ef - ef.mean(axis=0, keepdims=True)
        t1 = time.perf_counter()
        od_f = signal.sosfilt(sos_nirs, od_trial, axis=-1)
        _ = np.matmul(od_f.transpose(0, 2, 1), inv_mat.T)
        t2 = time.perf_counter()
        _ = crea.update_and_align_trial(ec)
        t3 = time.perf_counter()
        t_fc.append((t1 - t0) * 1000.0)
        t_mbll.append((t2 - t1) * 1000.0)
        t_crea.append((t3 - t2) * 1000.0)
        t_tot.append((t3 - t0) * 1000.0)

    def sm(x):
        a = np.asarray(x)
        return {"median_ms": round(float(np.median(a)), 3), "mean_ms": round(float(a.mean()), 3), "p99_ms": round(float(np.percentile(a, 99)), 3)}

    return {
        "causal_eeg_iir_car_cpu": sm(t_fc),
        "causal_fnirs_iir_mbll_cpu": sm(t_mbll),
        "crea_whitening_cpu": sm(t_crea),
        "total_preprocessing_cpu": sm(t_tot),
    }


def main():
    gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu = torch.device("cpu")
    print(f"[*] Running Unified Engineering Profiling & Window Sweep on {gpu}", flush=True)

    xe_cpu = torch.randn(1, 30, 1000)
    xn_cpu = torch.randn(1, 72, 124)

    factories = {
        "EEG-CNN": ("eeg", lambda: EEGNetClassifier(in_channels=30, num_classes=2, feature_dim=64, dropout=0.25)),
        "fNIRS-CNN": ("fnirs", lambda: FNIRSClassifier(in_channels=72, num_classes=2, feature_dim=64, dropout=0.25)),
        "Feature-Concat": ("mm", lambda: ConcatFusionClassifier(eeg_channels=30, fnirs_channels=72, num_classes=2, feature_dim=64, dropout=0.25)),
        "Standard-Attention": ("mm", lambda: StandardCrossAttentionClassifier(eeg_channels=30, fnirs_channels=72, num_classes=2, feature_dim=64, num_heads=4, dropout=0.25)),
        "FGANet": ("mm", lambda: FGANetClassifier(eeg_channels=30, fnirs_channels=72, num_classes=2, feature_dim=64, dropout=0.25)),
        "EFMLNet": ("mm", lambda: EFMLNetClassifier(eeg_channels=30, fnirs_channels=72, num_classes=2, feature_dim=64, dropout=0.25)),
        "MBC-ATT": ("mm", lambda: MBCATTClassifier(eeg_channels=30, fnirs_channels=72, num_classes=2, feature_dim=64, num_heads=4, dropout=0.25)),
        "Standard 2D-EEGNet": ("eeg", lambda: AuthenticEEGNet2D(in_channels=30, num_classes=2, kernel_len=64, dropout=0.25)),
        "ATCNet": ("eeg", lambda: ATCNet(n_chans=30, n_outputs=2, n_times=1000, sfreq=100)),
        "EEG Conformer": ("eeg", lambda: EEGConformer(n_chans=30, n_outputs=2, n_times=1000, sfreq=100)),
        "NVC-DelayFormer": ("mm", lambda: NVCDelayFormer(num_classes=2, eeg_channels=30, fnirs_channels=72, feature_dim=64, num_heads=4, learnable_delay=False)),
    }

    eng_round3 = {}
    eng_full = {
        "hardware_info": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "torch_version": torch.__version__,
            "gpu_name": torch.cuda.get_device_name(0) if gpu.type == "cuda" else "None",
        },
        "causal_preprocessing_cpu": profile_causal_preprocessing(),
        "models": {},
    }

    print("\n--- Step 1: Single-Session Computational Profiling (11 Architectures) ---", flush=True)
    for name, (kind, fn) in factories.items():
        m = fn()
        params = int(sum(p.numel() for p in m.parameters() if p.requires_grad))
        mac_info = count_macs(m, kind, xe_cpu, xn_cpu)
        cpu_lat = profile_model(fn(), kind, xe_cpu, xn_cpu, cpu, warmup=200, runs=1000)
        gpu_lat = profile_model(fn(), kind, xe_cpu, xn_cpu, gpu, warmup=1000, runs=5000) if gpu.type == "cuda" else cpu_lat

        eng_full["models"][name] = {
            "params": params,
            **mac_info,
            "cpu_latency": cpu_lat,
            "gpu_latency": gpu_lat,
        }
        eng_round3[name] = {
            "params": params,
            "macs": mac_info["m_macs"],
            "median_ms": gpu_lat["median_ms"],
            "p99_ms": gpu_lat["p99_ms"],
            "cpu_median_ms": cpu_lat["median_ms"],
            "cpu_p99_ms": cpu_lat["p99_ms"],
        }
        print(f"  {name:<20} | Params={params:>8,} | MACs={mac_info['m_macs']:>6.2f}M | GPU={gpu_lat['median_ms']:.3f} (P99 {gpu_lat['p99_ms']:.3f}) ms | CPU={cpu_lat['median_ms']:.3f} ms", flush=True)

    (project_root / "reports/engineering_benchmarks_round3.json").write_text(json.dumps(eng_round3, indent=2), encoding="utf-8")
    (project_root / "reports/engineering_benchmarks.json").write_text(json.dumps(eng_full, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Step 2: Canonical 20-epoch Physical Window Sweep (10.0, 7.5, 5.0, 3.0 s)
    # ------------------------------------------------------------------
    print("\n--- Step 2: Canonical 20-Epoch Physical Window Truncation Sweep ---", flush=True)
    proc_dir = project_root / "data/processed"
    all_subs = list(range(1, 30))
    raw_cache = {}
    for sid in all_subs:
        d = torch.load(proc_dir / f"sub-{sid:02d}" / "ma_epochs.pt", map_location="cpu", weights_only=True)
        raw_cache[sid] = (d["eeg"].numpy(), (d["fnirs"].numpy() * 1e4), d["labels"].long().to(gpu))

    windows = [
        {"win_sec": 10.0, "n_eeg": 1000, "n_fnirs": 103},
        {"win_sec": 7.5,  "n_eeg": 750,  "n_fnirs": 78},
        {"win_sec": 5.0,  "n_eeg": 500,  "n_fnirs": 52},
        {"win_sec": 3.0,  "n_eeg": 300,  "n_fnirs": 31},
    ]

    sweep_out = {"windows_summary": {}}
    criterion = nn.CrossEntropyLoss()

    for wcfg in windows:
        w_sec, n_e, n_f = wcfg["win_sec"], wcfg["n_eeg"], wcfg["n_fnirs"]
        w_key = f"{w_sec:.1f}s"

        # EA strictly computed on truncated [0, T_win] EEG window!
        w_eeg, w_fnirs, w_lbl = {}, {}, {}
        for sid in all_subs:
            e_sub = raw_cache[sid][0][:, :, :n_e]
            f_sub = raw_cache[sid][1][:, :, :n_f]
            w_eeg[sid] = torch.from_numpy(offline_euclidean_alignment(e_sub)).float().to(gpu)
            w_fnirs[sid] = torch.from_numpy(f_sub).float().to(gpu)
            w_lbl[sid] = raw_cache[sid][2]

        # Profile window MACs/latency
        m_prof = NVCDelayFormer(num_classes=2, eeg_channels=30, fnirs_channels=72, feature_dim=64, num_heads=4, learnable_delay=False)
        de_c = torch.randn(1, 30, n_e)
        df_c = torch.randn(1, 72, n_f)
        w_macs = count_macs(m_prof, "mm", de_c, df_c)
        w_cpu = profile_model(m_prof, "mm", de_c, df_c, cpu, warmup=100, runs=500)
        w_gpu = profile_model(m_prof, "mm", de_c, df_c, gpu, warmup=500, runs=2000)

        w_models_res = {}
        for mname, use_prior, use_mask in [
            ("Full Model [On, Kernel]", True, True),
            ("Both Off [Off, Off]", False, False),
        ]:
            fold_accs, fold_f1s = [], []
            for test_sub in all_subs:
                set_seed(42 + test_sub)
                pool = [s for s in all_subs if s != test_sub]
                start_idx = (test_sub - 1) % len(pool)
                val_ids = [pool[(start_idx + i) % len(pool)] for i in range(5)]
                train_ids = [s for s in pool if s not in val_ids]

                tr_e = torch.cat([w_eeg[s] for s in train_ids], dim=0)
                tr_f = torch.cat([w_fnirs[s] for s in train_ids], dim=0)
                tr_l = torch.cat([w_lbl[s] for s in train_ids], dim=0)
                va_e = torch.cat([w_eeg[s] for s in val_ids], dim=0)
                va_f = torch.cat([w_fnirs[s] for s in val_ids], dim=0)
                va_l = torch.cat([w_lbl[s] for s in val_ids], dim=0)
                te_e, te_f, te_l = w_eeg[test_sub], w_fnirs[test_sub], w_lbl[test_sub]

                model = NVCDelayFormer(num_classes=2, eeg_channels=30, fnirs_channels=72, feature_dim=64, num_heads=4, learnable_delay=False).to(gpu)
                opt = AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
                sched = get_warmup_cosine_scheduler(opt, warmup_epochs=2, total_epochs=20)
                best_va, best_vl, best_st = -1.0, float("inf"), None
                n_tr = tr_e.size(0)
                for _ in range(20):
                    model.train()
                    perm = torch.randperm(n_tr, device=gpu)
                    for i in range(0, n_tr, 64):
                        b = perm[i:i + 64]
                        opt.zero_grad()
                        logits, _, recon, (dl, sl) = model(tr_e[b], tr_f[b], use_delay_prior=use_prior, use_causal_mask=use_mask, return_recon=True, return_branch_logits=True)
                        loss, _ = NVCDelayFormer.compute_composite_loss(
                            logits, dl, sl, tr_l[b], recon_pred=recon, recon_target=tr_f[b][:, :36, :],
                            shallow_weight=model.direct_readout.weight, aux_weight=0.2, recon_weight=0.1, margin_weight=0.08, criterion=criterion
                        )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()
                    model.eval()
                    with torch.no_grad():
                        vl, _ = model(va_e, va_f, use_delay_prior=use_prior, use_causal_mask=use_mask)
                        vloss = criterion(vl, va_l).item()
                        vacc = (vl.argmax(-1) == va_l).float().mean().item() * 100.0
                        if vacc > best_va or (abs(vacc - best_va) < 1e-4 and vloss < best_vl):
                            best_va, best_vl = vacc, vloss
                            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

                model.load_state_dict({k: v.to(gpu) for k, v in best_st.items()})
                model.eval()
                with torch.no_grad():
                    tl, _ = model(te_e, te_f, use_delay_prior=use_prior, use_causal_mask=use_mask)
                    preds = tl.argmax(-1).cpu().numpy()
                    y_true = te_l.cpu().numpy()
                    fold_accs.append(float(accuracy_score(y_true, preds) * 100.0))
                    fold_f1s.append(float(f1_score(y_true, preds, average="macro") * 100.0))

            arr = np.asarray(fold_accs, dtype=np.float64)
            f1a = np.asarray(fold_f1s, dtype=np.float64)
            m_acc = round(float(arr.mean()), 2)
            se = arr.std(ddof=1) / np.sqrt(29)
            h = float(stats.t.ppf(0.975, df=28) * se)
            w_models_res[mname] = {
                "mean_accuracy": m_acc,
                "std_accuracy": round(float(arr.std(ddof=1)), 2),
                "ci_95_accuracy": [round(m_acc - h, 2), round(m_acc + h, 2)],
                "mean_macro_f1": round(float(f1a.mean()), 2),
                "itr_bits_per_min": wolpaw_itr_bits_per_min(m_acc, 2, w_sec),
                "subject_accuracies": [round(float(x), 4) for x in arr],
            }

        full_a = np.asarray(w_models_res["Full Model [On, Kernel]"]["subject_accuracies"])
        off_a = np.asarray(w_models_res["Both Off [Off, Off]"]["subject_accuracies"])
        w_p = exact_wilcoxon(full_a, off_a, scale=0.6)
        sweep_out["windows_summary"][w_key] = {
            "window_sec": w_sec,
            "n_eeg_pts": n_e,
            "n_fnirs_pts": n_f,
            "models": w_models_res,
            "paired_comparison": {"mean_delta_pp": round(float(full_a.mean() - off_a.mean()), 2), "wilcoxon_p_value": float(w_p)},
            "engineering_profile": {"computation": w_macs, "gpu_latency": w_gpu, "cpu_latency": w_cpu},
        }
        print(f"  Window {w_key:<5} | Full={w_models_res['Full Model [On, Kernel]']['mean_accuracy']:.2f}% (ITR={w_models_res['Full Model [On, Kernel]']['itr_bits_per_min']:.2f}) "
              f"| Off={w_models_res['Both Off [Off, Off]']['mean_accuracy']:.2f}% (p={w_p:.4f}) | MACs={w_macs['m_macs']:.2f}M", flush=True)

    (project_root / "reports/window_sweep_round3.json").write_text(json.dumps(sweep_out, indent=2), encoding="utf-8")
    (project_root / "reports/phase4_window_sweep_results.json").write_text(json.dumps(sweep_out, indent=2), encoding="utf-8")
    print("\n[+] Profiling & Window Sweep Complete!", flush=True)


if __name__ == "__main__":
    main()
