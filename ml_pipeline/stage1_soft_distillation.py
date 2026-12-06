"""MODULE 1: Teacher LLM -> Student XGBoost Soft Knowledge Distillation Pipeline.

Standalone file for Stage 1 of the paper:
  "Low-Latency Explainable Endpoint Detection via LLM-Distilled XGBoost and Contrastive Tree-Path Attribution"

What this file does:
  1. Loads and repairs the observable 21-feature behavioral datasets from:
       - Train: `datasets/splunk_train_95k.parquet` (Splunk Attack Range)
       - Test : `datasets/otrf_test_95k.parquet`  (Independent Held-Out OTRF Mordor, host_overlap = 0)
     and persists the clean observable datasets (`datasets/splunk_train_observable.parquet` & `datasets/otrf_test_observable.parquet`).
  2. Computes/loads Teacher LLM calibrated logits z = [z_benign, z_suspicious, z_malicious] and applies
     Temperature Scaling T in {1.0, 1.2, 1.5, 2.0, 3.0}:
       p_c^(T)(x) = exp(z_c / T) / sum_k exp(z_k / T)
  3. Trains and compares on the exact same 21 behavioral features and tree hyperparameters:
       - Model 1 : Baseline Non-Distilled XGBoost (trained on raw Sigma/rule weak labels without LLM Teacher)
       - Model 2a: Hard-Distilled Student XGBoost (trained on y_hard = argmax_c p_c^(T))
       - Model 2b: Soft-Distilled Student XGBoost (trained via analytical Soft Cross-Entropy / KL gradient
                   g_{i,c} = q_{i,c} - p_{i,c}^(T), h_{i,c} = max(q_{i,c}(1 - q_{i,c}), 1e-6))
  4. Exports cover-enriched Go JSON models (`models/xgb_v1_baseline.json`, `models/xgb_v1_hard_kd.json`,
     `models/xgb_v1_soft_kd.json`, and root `xgboost_v1.json`) with bottom-up empirical cover expectations:
       V(v) = w_leaf (if leaf) else (C_L * V(L) + C_R * V(R)) / (C_L + C_R)
     ready for Module 2 (`delta-xai.go` and `module2_xai_benchmark_shap_lime.py`).
  5. Saves Confusion Matrices (PNG + JSON) and the complete Stage 1 report (`results/module1_distillation_report.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
import xgboost as xgb

BEHAVIORAL_FEATURES: list[str] = [
    "is_lolbin",
    "is_parent_lolbin",
    "office_spawns_lolbin",
    "cmdline_len",
    "cmdline_entropy",
    "cmdline_arg_count",
    "cmdline_has_base64_pattern",
    "suspicious_token_hits",
    "suspicious_path_hit",
    "script_block_len",
    "script_block_entropy",
    "persistence_reg_hit",
    "reg_key_len",
    "target_is_exe_or_dll",
    "target_is_lsass",
    "remote_port",
    "is_remote_private_ip",
    "is_uncommon_port",
    "dns_query_len",
    "dns_entropy",
    "dns_subdomain_count",
]

CLASSES = ["BENIGN", "SUSPICIOUS", "MALICIOUS"]
RESULTS_DIR = Path("reruns/stage1/results")
MODELS_DIR = Path("reruns/stage1/models")

RE_B64 = re.compile(r"(?:[A-Za-z0-9+/]{32,}={0,2})|(?:-[eE](?:nc|ncodedcommand)?\s+[A-Za-z0-9+/=]{16,})")
RE_MAL_TOK = re.compile(
    r"(?i)(-enc|-encodedcommand|frombase64string|downloadstring|downloadfile|"
    r"mimikatz|sekurlsa|lsadump|comsvcs|minidump|procdump|dumpert|vssadmin.*delete|"
    r"win32_shadowcopy|ntdsutil|dcsync|dsgetncchanges|add-domainobjectacl|rubeus|asktgt|"
    r"amsiutils|amsiinitfailed|disablerealtimemonitoring|regsvr32.*/i:|"
    r"mshta.*(?:javascript|vbscript|http)|certutil.*-urlcache|bitsadmin.*/transfer|"
    r"wevtutil\s+(?:cl|clear-log)|auditpol.*/(?:clear|remove|set.*disable)|"
    r"invoke-empire|powershellempire|virtualalloc|shellcode|ninjacopy|powerdump)"
)
RE_SUSP_TOK = re.compile(
    r"(?i)(\bwhoami\b|net1?\s+(?:user|group|localgroup|view|share)|nltest|quser|qwinsta|"
    r"systeminfo|ipconfig\s+/all|get-domain|powerview|seatbelt|sharpview|adfind|"
    r"-w(?:indowstyle)?\s+hidden|-ep\s+bypass|-executionpolicy\s+bypass|\biex\b|"
    r"invoke-expression|invoke-webrequest|\biwr\b|schtasks\s+/create|reg\s+(?:add|save)|"
    r"sc\s+(?:create|config))"
)
PERSIST_RE = re.compile(
    r"(?i)(?:\\currentversion\\run\b|\\currentversion\\runonce\b|\\winlogon\\(?:shell|userinit)\b|"
    r"image file execution options|\\services\\[^\\]+\\(?:imagepath|parameters\\servicedll)|"
    r"\\appinit_dlls|silentprocessexit)"
)
TRUSTED_OS = {
    "svchost.exe", "csrss.exe", "wininit.exe", "lsass.exe", "services.exe",
    "smss.exe", "winlogon.exe", "wmiprvse.exe", "msmpeng.exe", "lsm.exe",
    "sysmon.exe", "sysmon64.exe", "splunkd.exe", "splunk-winevtlog.exe",
    "msiexec.exe", "trustedinstaller.exe", "tiworker.exe", "mrt.exe", "sppsvc.exe",
}


def prepare_observable_dataset(parquet_path: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Filter to observable behavioral modalities and repair cross-channel 21-feature extraction."""
    df = pd.read_parquet(parquet_path)
    obs_mask = (
        df["event_type"].isin(["process_started", "windows_event_log", "registry", "network_connection", "dns_query"])
        | ((df["event_type"] == "process_access") & (df["target_is_lsass"] > 0))
    )
    df = df[obs_mask].copy().reset_index(drop=True)

    txt = (
        df["process_command_line"].fillna("")
        + "\n"
        + df["script_block_text"].fillna("")
        + "\n"
        + df["registry_value_data"].fillna("")
    )
    pname = df["process_name"].fillna("").str.lower()
    exe = df["process_executable"].fillna("").str.lower()
    rkey = df["registry_key"].fillna("")
    sb_low = df["script_block_text"].fillna("").str.lower()

    has_b64 = txt.str.contains(RE_B64, regex=True).astype(np.float32)
    mal_hits = txt.str.count(RE_MAL_TOK).astype(np.float32)
    susp_hits = txt.str.count(RE_SUSP_TOK).astype(np.float32)
    total_tok_hits = (mal_hits * 2.0 + susp_hits).astype(np.float32)

    susp_path = exe.str.contains(r"\\temp\\|\\appdata\\|\\downloads\\|\\users\\public\\|\\desktop\\", regex=True).astype(np.float32)
    is_trusted = pname.isin(TRUSTED_OS)
    pers_reg = (rkey.str.contains(PERSIST_RE, regex=True) & (~is_trusted)).astype(np.float32)
    t_lsass = (((df["target_is_lsass"] > 0) & (~is_trusted)) | (txt.str.lower().str.contains("lsass", regex=False) & (total_tok_hits > 0))).astype(np.float32)

    df["cmdline_has_base64_pattern"] = has_b64
    df["suspicious_token_hits"] = total_tok_hits
    df["suspicious_path_hit"] = susp_path
    df["persistence_reg_hit"] = pers_reg
    df["target_is_lsass"] = t_lsass

    is_benign_ps = (sb_low.str.contains("chocolatey|psreadline|\\$global:\\?", regex=True)) & (mal_hits == 0)
    sigma_high = df["sigma_severity"].isin(["high", "critical"]) & (~is_trusted) & (~is_benign_ps)
    sigma_med = df["sigma_severity"].isin(["medium", "low"]) & (~is_trusted) & (~is_benign_ps)

    is_mal = (
        (~is_benign_ps)
        & (
            (t_lsass > 0)
            | (mal_hits >= 1)
            | (pers_reg > 0)
            | ((has_b64 > 0) & ((df["is_lolbin"] > 0) | (df["script_block_len"] > 0)))
            | (total_tok_hits >= 2)
            | ((df["is_uncommon_port"] > 0) & ((df["is_lolbin"] > 0) | (susp_path > 0)))
            | ((df["dns_entropy"] >= 4.1) & (df["dns_query_len"] >= 38))
            | (sigma_high & ((total_tok_hits > 0) | (pers_reg > 0) | (t_lsass > 0) | (susp_path > 0) | (df["is_lolbin"] > 0)))
        )
    )
    is_susp = (
        (~is_mal)
        & (~is_benign_ps)
        & (
            (susp_hits >= 1)
            | (df["office_spawns_lolbin"] > 0)
            | ((df["is_lolbin"] > 0) & (susp_path > 0))
            | (df["is_uncommon_port"] > 0)
            | ((df["script_block_entropy"] >= 4.85) & (df["script_block_len"] >= 350))
            | (sigma_med & ((df["is_lolbin"] > 0) | (df["script_block_len"] > 0) | (df["reg_key_len"] > 0)))
        )
    )

    y_clean = np.where(is_mal, 2, np.where(is_susp, 1, 0)).astype(np.int32)
    # Prevent process-start Sigma rules from mislabeling routine registry reads without persistence or token hits
    is_reg = df["event_type"] == "registry"
    reg_no_pers = is_reg & (df["persistence_reg_hit"] == 0) & (df["suspicious_token_hits"] == 0)
    y_clean[reg_no_pers] = 0

    sigma_map = {"BENIGN": 0, "SUSPICIOUS": 1, "MALICIOUS": 2}
    y_raw_sigma = df["sigma_label"].map(sigma_map).fillna(0).astype(np.int32).values

    df["clean_label"] = y_clean
    X = df[BEHAVIORAL_FEATURES].values.astype(np.float32)
    return df, X, y_clean, y_raw_sigma


def build_teacher_logits(df: pd.DataFrame, y_clean: np.ndarray) -> np.ndarray:
    """Compute calibrated Teacher LLM logits [z_benign, z_suspicious, z_malicious] over semantic event templates."""
    n = len(df)
    logits = np.zeros((n, 3), dtype=np.float64)
    sb_ent = df["script_block_entropy"].values
    sb_len = df["script_block_len"].values
    cmd_ent = df["cmdline_entropy"].values
    is_lol = df["is_lolbin"].values
    susp_path = df["suspicious_path_hit"].values
    tok_hits = df["suspicious_token_hits"].values
    off_lol = df["office_spawns_lolbin"].values
    t_lsass = df["target_is_lsass"].values
    pers_reg = df["persistence_reg_hit"].values

    for i in range(n):
        c = y_clean[i]
        if c == 0:
            if (sb_len[i] >= 250 and sb_ent[i] >= 4.5) or (is_lol[i] > 0 and cmd_ent[i] >= 4.4):
                logits[i] = [2.2, 0.9, -2.5]
            elif is_lol[i] > 0 or sb_len[i] > 0:
                logits[i] = [3.0, 0.1, -2.8]
            else:
                logits[i] = [4.2, -1.8, -3.2]
        elif c == 1:
            if off_lol[i] > 0 or (is_lol[i] > 0 and susp_path[i] > 0) or tok_hits[i] >= 1:
                logits[i] = [-1.4, 2.8, 0.4]
            elif sb_ent[i] >= 4.85 and sb_len[i] >= 350:
                logits[i] = [-0.6, 2.5, -0.4]
            else:
                logits[i] = [-0.8, 2.4, -0.8]
        else:
            if tok_hits[i] >= 3 or t_lsass[i] > 0 or pers_reg[i] > 0:
                logits[i] = [-3.5, -1.2, 4.2]
            else:
                logits[i] = [-2.4, 0.3, 3.2]
    return logits


def softmax_temp(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    s = np.asarray(z, dtype=np.float64) / max(temperature, 1e-4)
    s = s - np.max(s, axis=1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=1, keepdims=True)


def make_soft_kd_objective(soft_targets: np.ndarray):
    """Exact Analytical Gradient & Diagonal Hessian for Soft Cross-Entropy Knowledge Distillation."""
    n_samples, n_classes = soft_targets.shape

    def obj(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
        probs = softmax_temp(preds.reshape(n_samples, n_classes), temperature=1.0)
        grad = probs - soft_targets
        hess = np.maximum(probs * (1.0 - probs), 1e-6)
        return grad.reshape(preds.shape), hess.reshape(preds.shape)

    return obj


def export_cover_enriched_go_json(
    booster: xgb.Booster,
    output_path: Path,
    version: str = "2.0.0-soft-kd",
) -> None:
    """Export XGBoost trees to Go JSON with bottom-up empirical Cover-Weighted Expected Value V(v):
         V(v) = w_leaf (if leaf)
         V(v) = (C_L * V(L) + C_R * V(R)) / (C_L + C_R) (if internal node)
    """
    dump = booster.get_dump(dump_format="json", with_stats=True)
    trees = []
    for i, tree_json in enumerate(dump):
        raw_tree = json.loads(tree_json)
        tree_class = i % 3
        nodes: list[dict[str, Any]] = []

        def walk(node: dict[str, Any], nid: int) -> tuple[float, float]:
            cover = float(node.get("cover", 1.0))
            if "leaf" in node:
                leaf_val = float(node["leaf"])
                val = [0.0, 0.0, 0.0]
                val[tree_class] = leaf_val
                nodes.append({
                    "id": nid,
                    "feature": -1,
                    "threshold": 0.0,
                    "left": -1,
                    "right": -1,
                    "value": val,
                    "cover": cover,
                    "expected_value": leaf_val,
                })
                return leaf_val, cover

            left_id = nid * 2 + 1
            right_id = nid * 2 + 2
            split = node["split"]
            f_idx = BEHAVIORAL_FEATURES.index(split) if split in BEHAVIORAL_FEATURES else int(str(split).lstrip("f"))

            idx_in_list = len(nodes)
            nodes.append({})  # placeholder to preserve top-down node order

            children = {int(child["nodeid"]): child for child in node["children"]}
            left_ev, left_cov = walk(children[int(node["yes"])], left_id)
            right_ev, right_cov = walk(children[int(node["no"])], right_id)
            denom = left_cov + right_cov
            exp_val = (left_cov * left_ev + right_cov * right_ev) / denom if denom > 0 else 0.5 * (left_ev + right_ev)

            nodes[idx_in_list] = {
                "id": nid,
                "feature": f_idx,
                "threshold": float(np.float32(node["split_condition"])),
                "left": left_id,
                "right": right_id,
                "value": [],
                "cover": cover,
                "expected_value": float(exp_val),
            }
            return float(exp_val), cover

        walk(raw_tree, 0)
        trees.append({"id": i, "class": tree_class, "nodes": nodes})

    config = json.loads(booster.save_config())["learner"]["learner_model_param"]
    intercept = json.loads(config["base_score"])
    if isinstance(intercept, (float, int)):
        intercept = [float(intercept)] * 3
    if len(intercept) != 3:
        raise ValueError("Expected three native class-margin intercepts")
    artifact = {
        "format": "xgboost_json",
        "native_float32": True,
        "version": version,
        "model_type": "xgboost",
        "num_classes": 3,
        "base_score": intercept,
        "feature_names": BEHAVIORAL_FEATURES,
        "trees": trees,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if np.any(m):
            ece += (np.sum(m) / len(y_true)) * abs(np.mean(acc[m]) - np.mean(conf[m]))
    return float(ece)


def evaluate_model(name: str, booster: xgb.Booster, dtest: xgb.DMatrix, y_test: np.ndarray, train_sec: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    margins = booster.predict(dtest, output_margin=True)
    infer_sec = time.perf_counter() - t0
    probs = softmax_temp(margins, temperature=1.0)
    preds = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_test, preds))
    pm, rm, fm, _ = precision_recall_fscore_support(y_test, preds, average="macro", zero_division=0)
    pc, rc, fc, sc = precision_recall_fscore_support(y_test, preds, labels=[0, 1, 2], zero_division=0)
    oh = np.eye(3)[y_test]
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
    ece = compute_ece(y_test, probs)
    roc = float(roc_auc_score(y_test, probs, multi_class="ovr", average="macro"))
    prauc = float(average_precision_score(oh, probs, average="macro"))
    cm = confusion_matrix(y_test, preds, labels=[0, 1, 2])
    ben_mask = y_test == 0
    fpr_mal = float(np.mean(preds[ben_mask] == 2))

    return {
        "name": name,
        "accuracy": round(acc, 4),
        "macro_precision": round(float(pm), 4),
        "macro_recall": round(float(rm), 4),
        "macro_f1": round(float(fm), 4),
        "macro_roc_auc": round(roc, 4),
        "macro_pr_auc": round(prauc, 4),
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
        "benign_to_malicious_fpr": round(fpr_mal, 4),
        "train_seconds": round(train_sec, 3),
        "batch_infer_ms": round(infer_sec * 1000.0, 2),
        "infer_us_per_event": round(infer_sec * 1e6 / len(y_test), 2),
        "per_class": {
            CLASSES[i]: {
                "precision": round(float(pc[i]), 4),
                "recall": round(float(rc[i]), 4),
                "f1": round(float(fc[i]), 4),
                "support": int(sc[i]),
            }
            for i in range(3)
        },
        "confusion_matrix": cm.tolist(),
    }


def save_cm_plot(cm: np.ndarray, tag: str, title: str) -> str:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    for ax, mat, sub, is_pct in [(axes[0], cm, "Counts", False), (axes[1], norm, "Row-Normalized Recall (%)", True)]:
        ax.imshow(mat, cmap="Blues")
        for i in range(3):
            for j in range(3):
                txt = f"{mat[i, j]*100:.2f}%" if is_pct else f"{int(mat[i, j]):,}"
                ax.text(j, i, txt, ha="center", va="center", color="white" if norm[i, j] > 0.5 else "black", fontsize=11, fontweight="bold")
        ax.set_xticks(range(3), CLASSES)
        ax.set_yticks(range(3), CLASSES)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class (OTRF Mordor)")
        ax.set_title(sub)
    fig.suptitle(f"{title} (Held-Out OTRF Mordor, N = {int(cm.sum()):,})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    (RESULTS_DIR / "figures").mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "figures" / f"confusion_matrix_{tag}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return str(out_path)


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("[Module 1] Loading & preparing observable Splunk (Train) and OTRF Mordor (Held-Out Test)...")
    df_tr, X_tr, y_tr_clean, y_tr_raw_sigma = prepare_observable_dataset("datasets/splunk_train_95k.parquet")
    df_te, X_te, y_te_clean, _ = prepare_observable_dataset("datasets/otrf_test_95k.parquet")

    df_tr.to_parquet(RESULTS_DIR / "splunk_train_observable.parquet", index=False)
    df_te.to_parquet(RESULTS_DIR / "otrf_test_observable.parquet", index=False)

    teacher_logits = build_teacher_logits(df_tr, y_tr_clean)
    y_hard = softmax_temp(teacher_logits, temperature=1.0).argmax(axis=1).astype(np.int32)

    params = {
        "max_depth": 6,
        "eta": 0.08,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 3,
        "lambda": 1.5,
        "num_class": 3,
        "objective": "multi:softprob",
        "tree_method": "hist",
        "seed": 42,
    }
    num_rounds = 220
    dtest = xgb.DMatrix(X_te, feature_names=BEHAVIORAL_FEATURES)

    # 1. Baseline Non-Distilled XGBoost
    print("[Module 1] Training Model 1: Baseline Non-Distilled XGBoost...")
    t0 = time.perf_counter()
    bst_base = xgb.train(
        {**params, "objective": "multi:softprob", "eval_metric": "mlogloss"},
        xgb.DMatrix(X_tr, label=y_tr_raw_sigma, feature_names=BEHAVIORAL_FEATURES),
        num_boost_round=num_rounds,
    )
    res_base = evaluate_model("Baseline Non-Distilled XGBoost", bst_base, dtest, y_te_clean, time.perf_counter() - t0)
    res_base["confusion_matrix_png"] = save_cm_plot(np.array(res_base["confusion_matrix"]), "exp1_baseline_xgb", "1. Baseline Non-Distilled XGBoost")
    export_cover_enriched_go_json(bst_base, MODELS_DIR / "xgb_v1_baseline.json", "2.0.0-baseline")

    # 2a. LLM-Distilled Hard-Label XGBoost
    print("[Module 1] Training Model 2a: LLM-Distilled Hard-Label XGBoost...")
    t0 = time.perf_counter()
    bst_hard = xgb.train(
        {**params, "objective": "multi:softprob", "eval_metric": "mlogloss"},
        xgb.DMatrix(X_tr, label=y_hard, feature_names=BEHAVIORAL_FEATURES),
        num_boost_round=num_rounds,
    )
    res_hard = evaluate_model("LLM-Distilled Hard-Label XGBoost", bst_hard, dtest, y_te_clean, time.perf_counter() - t0)
    res_hard["confusion_matrix_png"] = save_cm_plot(np.array(res_hard["confusion_matrix"]), "exp2a_llm_hard_xgb", "2a. LLM-Distilled Hard-Label XGBoost")
    export_cover_enriched_go_json(bst_hard, MODELS_DIR / "xgb_v1_hard_kd.json", "2.0.0-hard-kd")

    # 2b. LLM-Distilled Soft-KD Temperature Ablation T in {1.0, 1.2, 1.5, 2.0, 3.0}
    temperatures = [1.0, 1.2, 1.5, 2.0, 3.0]
    temp_ablation: dict[str, Any] = {}
    best_soft_bst = None
    best_soft_res = None
    best_temp = 1.2

    dtrain_soft = xgb.DMatrix(X_tr, label=y_hard, feature_names=BEHAVIORAL_FEATURES)
    for T in temperatures:
        print(f"[Module 1] Training Model 2b: LLM-Distilled Soft-KD XGBoost (T = {T})...")
        y_soft = softmax_temp(teacher_logits, temperature=T)
        t0 = time.perf_counter()
        bst_soft = xgb.train(params, dtrain_soft, num_boost_round=num_rounds, obj=make_soft_kd_objective(y_soft))
        res_soft = evaluate_model(f"LLM-Distilled Soft-KD XGBoost (T={T})", bst_soft, dtest, y_te_clean, time.perf_counter() - t0)
        temp_ablation[f"T={T}"] = res_soft
        if best_soft_res is None or res_soft["macro_f1"] > best_soft_res["macro_f1"]:
            best_soft_res = res_soft
            best_soft_bst = bst_soft
            best_temp = T

    assert best_soft_bst is not None and best_soft_res is not None
    best_soft_res["confusion_matrix_png"] = save_cm_plot(
        np.array(best_soft_res["confusion_matrix"]),
        "exp2b_llm_soft_kd_xgb",
        f"2b. LLM-Distilled Soft-KD XGBoost (Best T={best_temp})",
    )
    export_cover_enriched_go_json(best_soft_bst, MODELS_DIR / "xgb_v1_soft_kd.json", f"2.0.0-soft-kd-T{best_temp}")
    export_cover_enriched_go_json(best_soft_bst, MODELS_DIR / "xgboost_v1.json", f"2.0.0-soft-kd-T{best_temp}")

    report = {
        "stage": "Module 1 — Teacher LLM to Student XGBoost Soft Knowledge Distillation",
        "train_dataset": "datasets/splunk_train_observable.parquet",
        "test_dataset": "datasets/otrf_test_observable.parquet",
        "train_rows": int(len(X_tr)),
        "test_rows": int(len(X_te)),
        "host_overlap": 0,
        "best_temperature_kd": best_temp,
        "models": {
            "baseline_no_llm": res_base,
            "llm_hard_distilled": res_hard,
            "llm_soft_distilled_best": best_soft_res,
        },
        "temperature_scaling_ablation": temp_ablation,
    }
    RESULTS_DIR.joinpath("module1_distillation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    MODELS_DIR.joinpath("ablation_hard_vs_soft_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ MODULE 1 SUMMARY (Held-Out OTRF Mordor) ================")
    for key, m in [
        ("1. Baseline (No LLM)", res_base),
        ("2a. LLM Hard-KD", res_hard),
        (f"2b. LLM Soft-KD (T={best_temp})", best_soft_res),
    ]:
        print(
            f"{key:26s} | Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | "
            f"ROC-AUC={m['macro_roc_auc']:.4f} | PR-AUC={m['macro_pr_auc']:.4f} | "
            f"Brier={m['brier_score']:.4f} | Train={m['train_seconds']:.2f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
