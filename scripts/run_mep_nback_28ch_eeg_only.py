"""
MEP-101264 Revision Experiment 3 (Referee 1, Point 5):
Pure 28-Channel Scalp EEG Control on Shin et al. (2018) n-back Working Memory.

Re-parses the 26-subject Shin et al. (2018) raw MATLAB archives strictly EXCLUDING
the two bipolar EOG channels (HEOG, VEOG) BEFORE Common Average Referencing (CAR).
Evaluates NVC-DelayFormer (Full / Latent-Only / Direct-Only), FGANet, EFMLNet,
MBC-ATT, Authentic 2D-EEGNet, Shrinkage-LDA, and Multimodal RBF-SVM under identical
26-fold participant-isolated LOSO cross-validation with per-subject EA.

Output:
  - data/processed_shin2018_nback_eeg28/sub-XX/nback_eeg28_epochs.pt
  - reports/mep_nback_28ch_eeg_only_results.json
"""

import copy
import io
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.io as sio
import scipy.linalg
import scipy.signal as signal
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

from src.data.preprocessing import butter_bandpass_filter
from src.models.nvc_net import NVCDelayFormer
from src.models.baselines import (
    AuthenticEEGNet2D,
    FGANetClassifier,
    EFMLNetClassifier,
    MBCATTClassifier,
)
from src.run_phase6_shin2018_benchmark import (
    set_seed,
    euclidean_alignment,
    extract_handcrafted_features,
    get_warmup_cosine_scheduler,
    train_nvc_variant,
    train_eegnet,
)

# Strictly 28 scalp EEG electrodes (HEOG and VEOG excluded prior to CAR)
EEG_SCALP_28 = [
    "Fp1", "AFF5h", "AFz", "F1", "FC5", "FC1", "T7", "C3", "Cz", "CP5",
    "CP1", "P7", "P3", "Pz", "POz", "O1", "Fp2", "AFF6h", "F2", "FC2",
    "FC6", "C4", "T8", "CP2", "CP6", "P4", "P8", "O2",
]


def common_average_reference(data: np.ndarray) -> np.ndarray:
    return data - data.mean(axis=0, keepdims=True)


def parse_28ch_nback_dataset(output_dir: Path) -> None:
    eeg_zip_path = project_root / "data/downloads_shin2018/EEG_01-26_MATLAB.zip"
    nirs_zip_path = project_root / "data/downloads_shin2018/NIRS_01-26_MATLAB.zip"
    assert eeg_zip_path.exists() and nirs_zip_path.exists(), "Raw Shin 2018 zip archives missing."

    existing = list(output_dir.glob("sub-*/nback_eeg28_epochs.pt"))
    if len(existing) == 26:
        print(f"[*] Found all 26 pre-parsed 28-channel EEG-only n-back files in {output_dir}.", flush=True)
        return

    print(f"[*] Parsing 26 subjects strictly with 28 scalp EEG channels (no EOG in input or CAR)...", flush=True)
    with zipfile.ZipFile(eeg_zip_path, "r") as z_eeg, zipfile.ZipFile(nirs_zip_path, "r") as z_nirs:
        for sub_id in range(1, 27):
            sub_str = f"VP{sub_id:03d}"
            out_pt = output_dir / f"sub-{sub_id:02d}" / "nback_eeg28_epochs.pt"
            if out_pt.exists():
                continue
            out_pt.parent.mkdir(parents=True, exist_ok=True)

            e_cnt = sio.loadmat(io.BytesIO(z_eeg.read(f"{sub_str}-EEG/cnt_nback.mat")),
                                struct_as_record=False, squeeze_me=True)["cnt_nback"]
            e_mrk = sio.loadmat(io.BytesIO(z_eeg.read(f"{sub_str}-EEG/mrk_nback.mat")),
                                struct_as_record=False, squeeze_me=True)["mrk_nback"]

            eeg_x = e_cnt.x
            eeg_fs = float(e_cnt.fs)
            eeg_clab = list(e_cnt.clab)

            ch_indices = []
            for target in EEG_SCALP_28:
                matches = [i for i, c in enumerate(eeg_clab) if str(c).strip().lower() == target.lower()]
                if not matches:
                    raise ValueError(f"Scalp EEG channel {target} not found in {sub_str}")
                ch_indices.append(matches[0])

            eeg_28 = eeg_x[:, ch_indices].T  # (28, T)
            eeg_filt = butter_bandpass_filter(eeg_28, lowcut=0.5, highcut=45.0, fs=eeg_fs)
            eeg_car = common_average_reference(eeg_filt)

            n_cnt = sio.loadmat(io.BytesIO(z_nirs.read(f"{sub_str}-NIRS/cnt_nback.mat")),
                                struct_as_record=False, squeeze_me=True)["cnt_nback"]
            n_mrk = sio.loadmat(io.BytesIO(z_nirs.read(f"{sub_str}-NIRS/mrk_nback.mat")),
                                struct_as_record=False, squeeze_me=True)["mrk_nback"]

            hbo_raw = n_cnt.oxy.x.T
            hbr_raw = n_cnt.deoxy.x.T
            nirs_fs = float(n_cnt.oxy.fs)
            hbo_filt = butter_bandpass_filter(hbo_raw, lowcut=0.01, highcut=0.10, fs=nirs_fs)
            hbr_filt = butter_bandpass_filter(hbr_raw, lowcut=0.01, highcut=0.10, fs=nirs_fs)

            e_sess_idx = np.where((e_mrk.y[5] == 1) | (e_mrk.y[6] == 1) | (e_mrk.y[7] == 1))[0]
            assert len(e_sess_idx) == 27 and n_mrk.y.shape[1] == 27

            offsets = [2.0, 12.0, 22.0, 32.0]
            all_eeg, all_fnirs, all_labels = [], [], []
            for k in range(27):
                e_label = e_mrk.className[np.where(e_mrk.y[:, e_sess_idx[k]] == 1)[0][0]]
                if "0-back" in e_label:
                    lbl = 0
                elif "2-back" in e_label:
                    lbl = 1
                else:
                    continue

                t_e_start = e_mrk.time[e_sess_idx[k]] / 1000.0
                t_n_start = n_mrk.time[k] / 1000.0

                for off in offsets:
                    s_e = int((t_e_start + off) * eeg_fs)
                    e_e = s_e + int(10.0 * eeg_fs)
                    base_s_e = max(0, s_e - int(2.0 * eeg_fs))
                    if e_e > eeg_car.shape[1]:
                        continue
                    e_chunk = eeg_car[:, s_e:e_e] - eeg_car[:, base_s_e:s_e].mean(axis=-1, keepdims=True)
                    e_res = signal.resample(e_chunk, 1000, axis=-1)

                    s_n = int((t_n_start + off) * nirs_fs)
                    e_n = s_n + int(12.0 * nirs_fs)
                    base_s_n = max(0, s_n - int(2.0 * nirs_fs))
                    if e_n > hbo_filt.shape[1]:
                        continue
                    hbo_chunk = hbo_filt[:, s_n:e_n] - hbo_filt[:, base_s_n:s_n].mean(axis=-1, keepdims=True)
                    hbr_chunk = hbr_filt[:, s_n:e_n] - hbr_filt[:, base_s_n:s_n].mean(axis=-1, keepdims=True)
                    fnirs_72 = np.concatenate([hbo_chunk, hbr_chunk], axis=0)
                    n_res = signal.resample(fnirs_72, 124, axis=-1)

                    all_eeg.append(e_res)
                    all_fnirs.append(n_res)
                    all_labels.append(lbl)

            assert len(all_labels) == 72
            torch.save({
                "eeg": torch.from_numpy(np.stack(all_eeg)).float(),
                "fnirs": torch.from_numpy(np.stack(all_fnirs)).float(),
                "labels": torch.tensor(all_labels, dtype=torch.long),
                "eeg_fs": 100.0,
                "fnirs_fs": 124.0 / 12.0,
                "metadata": {
                    "eeg_channels": EEG_SCALP_28,
                    "eog_excluded_before_car": True,
                },
            }, out_pt)
            print(f"  Parsed {sub_str} (28 scalp EEG ch, 72 trials)", flush=True)


def train_sota_28ch(model, tr_e, tr_f, tr_y, va_e, va_f, va_y, te_e, te_f, te_y, device, epochs=15, batch_size=64):
    opt = AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
    sched = get_warmup_cosine_scheduler(opt, warmup_epochs=2, total_epochs=epochs)
    criterion = nn.CrossEntropyLoss()
    n_tr = tr_e.size(0)
    best_va, best_vl, best_st = -1.0, float("inf"), None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            loss = criterion(model(tr_e[b], tr_f[b]), tr_y[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = model(va_e, va_f)
            vloss = criterion(vl, va_y).item()
            vacc = (vl.argmax(-1) == va_y).float().mean().item() * 100.0
            if vacc > best_va or (abs(vacc - best_va) < 1e-4 and vloss < best_vl):
                best_va, best_vl = vacc, vloss
                best_st = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        preds = model(te_e, te_f).argmax(-1).cpu().numpy()
        y_true = te_y.cpu().numpy()
    return float(accuracy_score(y_true, preds) * 100.0), float(f1_score(y_true, preds, average="macro") * 100.0)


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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = project_root / "data/processed_shin2018_nback_eeg28"
    parse_28ch_nback_dataset(data_dir)

    all_subs = list(range(1, 27))
    cache_eeg, cache_fnirs, cache_labels, cache_feats = {}, {}, {}, {}
    for sid in all_subs:
        d = torch.load(data_dir / f"sub-{sid:02d}" / "nback_eeg28_epochs.pt", map_location="cpu", weights_only=True)
        eeg_raw = d["eeg"].numpy()      # (72, 28, 1000)
        fnirs_raw = d["fnirs"].numpy()  # (72, 72, 124)
        labels = d["labels"].numpy()
        eeg_ea = euclidean_alignment(eeg_raw)
        feats = extract_handcrafted_features(eeg_raw, fnirs_raw)
        cache_eeg[sid] = torch.from_numpy(eeg_ea).float().to(device)
        cache_fnirs[sid] = torch.from_numpy(fnirs_raw).float().to(device)
        cache_labels[sid] = torch.from_numpy(labels).long().to(device)
        cache_feats[sid] = feats

    model_names = [
        "NVC-DelayFormer (Full Model)",
        "Latent-Only (Deep)",
        "Direct-Only (Shallow)",
        "FGANet",
        "EFMLNet",
        "MBC-ATT",
        "Authentic EEGNet-2D",
        "Handcrafted Shrinkage-LDA",
        "Handcrafted Multimodal SVM",
    ]
    fold_accs = {m: [] for m in model_names}
    fold_f1s = {m: [] for m in model_names}

    t0 = time.time()
    for fold_idx, test_sub in enumerate(all_subs):
        other = [s for s in all_subs if s != test_sub]
        val_subs = [other[(fold_idx + i) % len(other)] for i in range(4)]
        train_subs = [s for s in other if s not in val_subs]

        tr_e = torch.cat([cache_eeg[s] for s in train_subs], dim=0)
        tr_f = torch.cat([cache_fnirs[s] for s in train_subs], dim=0)
        tr_y = torch.cat([cache_labels[s] for s in train_subs], dim=0)
        va_e = torch.cat([cache_eeg[s] for s in val_subs], dim=0)
        va_f = torch.cat([cache_fnirs[s] for s in val_subs], dim=0)
        va_y = torch.cat([cache_labels[s] for s in val_subs], dim=0)
        te_e, te_f, te_y = cache_eeg[test_sub], cache_fnirs[test_sub], cache_labels[test_sub]

        # Handcrafted
        scaler = StandardScaler()
        tr_sc = scaler.fit_transform(np.concatenate([cache_feats[s] for s in train_subs], axis=0))
        va_sc = scaler.transform(np.concatenate([cache_feats[s] for s in val_subs], axis=0))
        te_sc = scaler.transform(cache_feats[test_sub])
        tr_ny, va_ny, te_ny = tr_y.cpu().numpy(), va_y.cpu().numpy(), te_y.cpu().numpy()

        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(tr_sc, tr_ny)
        p_lda = lda.predict(te_sc)
        fold_accs["Handcrafted Shrinkage-LDA"].append(float(accuracy_score(te_ny, p_lda) * 100.0))
        fold_f1s["Handcrafted Shrinkage-LDA"].append(float(f1_score(te_ny, p_lda, average="macro") * 100.0))

        best_svm, best_va_s = None, -1.0
        for C_val in [0.01, 0.1, 1.0, 10.0]:
            svm = SVC(C=C_val, kernel="rbf", gamma="scale", random_state=42 + test_sub)
            svm.fit(tr_sc, tr_ny)
            va_s = accuracy_score(va_ny, svm.predict(va_sc))
            if va_s > best_va_s:
                best_va_s, best_svm = va_s, svm
        p_svm = best_svm.predict(te_sc)
        fold_accs["Handcrafted Multimodal SVM"].append(float(accuracy_score(te_ny, p_svm) * 100.0))
        fold_f1s["Handcrafted Multimodal SVM"].append(float(f1_score(te_ny, p_svm, average="macro") * 100.0))

        # NVC variants (28 scalp EEG channels)
        for mname, rmode, cgl in [
            ("NVC-DelayFormer (Full Model)", "joint", False),
            ("Latent-Only (Deep)", "latent_only", False),
            ("Direct-Only (Shallow)", "direct_only", True),
        ]:
            set_seed(42 + test_sub)
            net = NVCDelayFormer(
                num_classes=2, eeg_channels=28, fnirs_channels=72, hbo_channels=36,
                feature_dim=64, num_heads=4, nvc_delay_mean_sec=5.0,
                learnable_delay=False, readout_mode=rmode, direct_weight_mode="kernel", cut_gate_latent=cgl
            ).to(device)
            a, f1 = train_nvc_variant(net, True, rmode, tr_e, tr_f, tr_y, va_e, va_f, va_y, te_e, te_f, te_y,
                                      device=device, epochs=15, batch_size=128)
            fold_accs[mname].append(a)
            fold_f1s[mname].append(f1)

        # SOTA baselines (28 scalp EEG channels)
        for mname, fn in [
            ("FGANet", lambda: FGANetClassifier(eeg_channels=28, fnirs_channels=72, num_classes=2, feature_dim=64, dropout=0.25)),
            ("EFMLNet", lambda: EFMLNetClassifier(eeg_channels=28, fnirs_channels=72, num_classes=2, feature_dim=64, dropout=0.25)),
            ("MBC-ATT", lambda: MBCATTClassifier(eeg_channels=28, fnirs_channels=72, num_classes=2, feature_dim=64, num_heads=4, dropout=0.25)),
        ]:
            set_seed(42 + test_sub)
            a, f1 = train_sota_28ch(fn().to(device), tr_e, tr_f, tr_y, va_e, va_f, va_y, te_e, te_f, te_y, device)
            fold_accs[mname].append(a)
            fold_f1s[mname].append(f1)

        # Authentic 2D-EEGNet (28 scalp EEG channels)
        set_seed(42 + test_sub)
        eegnet = AuthenticEEGNet2D(in_channels=28, num_classes=2, kernel_len=64, dropout=0.25).to(device)
        a_e, f1_e = train_eegnet(eegnet, tr_e, tr_y, va_e, va_y, te_e, te_y, device=device, epochs=15, batch_size=128)
        fold_accs["Authentic EEGNet-2D"].append(a_e)
        fold_f1s["Authentic EEGNet-2D"].append(f1_e)

        print(f"Fold {fold_idx+1:02d}/26 (VP{test_sub:03d}) | Full={fold_accs['NVC-DelayFormer (Full Model)'][-1]:.2f}% | "
              f"FGANet={fold_accs['FGANet'][-1]:.2f}% | EEGNet={a_e:.2f}% | LDA={fold_accs['Handcrafted Shrinkage-LDA'][-1]:.2f}%",
              flush=True)

    full_arr = np.array(fold_accs["NVC-DelayFormer (Full Model)"])
    summary = {"metadata": {"dataset": "Shin et al. (2018) n-back (Pure 28 Scalp EEG, EOG Excluded Prior to CAR)",
                            "num_subjects": 26, "total_trials": 1872, "elapsed_sec": round(time.time() - t0, 1)},
               "models": {}}

    comp_names = [m for m in model_names if m != "NVC-DelayFormer (Full Model)"]
    p_list = []
    for m in model_names:
        arr = np.array(fold_accs[m])
        f1a = np.array(fold_f1s[m])
        p_val = None
        if m != "NVC-DelayFormer (Full Model)":
            _, p_val = stats.wilcoxon(full_arr, arr, alternative="two-sided")
            p_val = float(p_val)
            p_list.append(p_val)
        t_crit = stats.t.ppf(0.975, df=25)
        se = arr.std(ddof=1) / np.sqrt(26)
        summary["models"][m] = {
            "mean_acc": round(float(arr.mean()), 2),
            "std_acc": round(float(arr.std(ddof=1)), 2),
            "ci_95": [round(float(arr.mean() - t_crit * se), 2), round(float(arr.mean() + t_crit * se), 2)],
            "mean_f1": round(float(f1a.mean()), 2),
            "std_f1": round(float(f1a.std(ddof=1)), 2),
            "wilcoxon_p": p_val,
            "per_subject_acc": [round(float(x), 4) for x in arr],
            "per_subject_f1": [round(float(x), 4) for x in f1a],
        }
    q_list = bh_fdr(p_list)
    for m, qv in zip(comp_names, q_list):
        summary["models"][m]["bh_q"] = qv

    out_path = project_root / "reports/mep_nback_28ch_eeg_only_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY: PURE 28-CH SCALP EEG N-BACK (26-FOLD LOSO) ===", flush=True)
    for m, d in summary["models"].items():
        print(f"  {m:<32}: Acc={d['mean_acc']:.2f} +/- {d['std_acc']:.2f}% | F1={d['mean_f1']:.2f}% | p={d['wilcoxon_p']} | q={d.get('bh_q')}", flush=True)


if __name__ == "__main__":
    main()
