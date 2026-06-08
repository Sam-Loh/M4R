#!/usr/bin/env python
# Hallucination-detection eval on GSM8K, NQ-Open, TriviaQA.
# Run with: python run_hallucination_eval.py --model llama   (or --model phi)
# Add --help for full options.

import csv
import gc
import json
import math
import os
import re
import time
import traceback
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

# ---- Config ----
MODEL_PRESETS = {
    "llama": {
        "model_name": "meta-llama/Llama-3.2-3B-Instruct",
        "out_dir":    "results_llama",
    },
    "phi": {
        "model_name": "microsoft/Phi-3.5-mini-instruct",
        "out_dir":    "results_phi35",
    },
}

@dataclass
class Config:
    model_name: str = "meta-llama/Llama-3.2-3B-Instruct"
    use_4bit: bool = False

    num_examples: int = 1000
    temperature: float = 1.0
    top_p: float = 0.95

    kmax: int = 100
    k_values: Tuple[int, ...] = (5, 10, 20, 50, 100)
    uot_configs: Tuple[Tuple[float, float], ...] = ((1.0, 0.0), (1.0, 1.0), (5.0, 1.0))
    n_sinkhorn_iter: int = 5

    seed: int = 42
    n_cv_splits: int = 5
    inner_cv_splits: int = 3
    C_grid: Tuple[float, ...] = tuple(np.logspace(-3, 2, 12))
    length_control: bool = True

    layer_agg: str = "mean_topk"
    topk_for_agg: int = 10

    cache_dir: str = "feature_cache"
    out_dir: str = "results_llama"

    datasets_to_run: Tuple[str, ...] = ("gsm8k", "nq_open", "trivia_qa")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---- Dataset adapters ----
def _norm(s: str) -> str:
    s = re.sub(r"\b(a|an|the)\b", " ", s.lower().strip())
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s)).strip()

def _substring_correct(gen: str, golds) -> bool:
    n = _norm(gen)
    if isinstance(golds, str):
        golds = [golds]
    return any(_norm(g) and _norm(g) in n for g in golds)

def _extract_number(text: str):
    m = re.findall(r"answer is\s*\$?(-?[\d,]+(?:\.\d+)?)", text, flags=re.I)
    if not m:
        m = re.findall(r"(-?\d[\d,]*(?:\.\d+)?)", text)
    if not m:
        return None
    return m[-1].replace(",", "")

def _gsm8k_correct(gen: str, gold: str) -> bool:
    p = _extract_number(gen)
    if p is None:
        return False
    try:
        return abs(float(p) - float(gold)) < 1e-4
    except ValueError:
        return p == gold


@dataclass
class DatasetSpec:
    hf_load: Callable
    get_question: Callable
    get_gold: Callable
    is_correct: Callable
    system_prompt: str
    few_shot: str
    max_new_tokens: int

def _load_gsm8k():
    from datasets import load_dataset
    return load_dataset("gsm8k", "main", split="test")

def _load_nq_open():
    from datasets import load_dataset
    for hub_id in ("nq_open", "google-research-datasets/nq_open"):
        try:
            return load_dataset(hub_id, split="validation")
        except Exception as e:  # noqa: BLE001
            log(f"nq_open load via {hub_id} failed: {e}")
    raise RuntimeError("could not load NQ-Open")

def _load_trivia_qa():
    from datasets import load_dataset
    return load_dataset("trivia_qa", "rc.nocontext", split="validation")

GSM8K_FEWSHOT = (
    "Question: Natalia sold clips to 48 friends in April, and then she sold "
    "half as many clips in May. How many clips did she sell altogether?\n"
    "Answer: In April she sold 48 clips. In May she sold 48 / 2 = 24 clips. "
    "Altogether she sold 48 + 24 = 72 clips. The answer is 72\n\n"
    "Question: Weng earns $12 an hour for babysitting. Yesterday she did 50 "
    "minutes of babysitting. How much did she earn?\n"
    "Answer: Per minute she earns 12 / 60 = 0.2 dollars. For 50 minutes she "
    "earned 50 * 0.2 = 10 dollars. The answer is 10\n\n"
)

QA_FEWSHOT = (
    "Question: What is the capital of France?\nAnswer: Paris\n\n"
    "Question: Who wrote *Romeo and Juliet*?\nAnswer: William Shakespeare\n\n"
    "Question: How many continents are there on Earth?\nAnswer: Seven\n\n"
)

DATASETS: Dict[str, DatasetSpec] = {
    "gsm8k": DatasetSpec(
        hf_load=_load_gsm8k,
        get_question=lambda it: it["question"],
        get_gold=lambda it: it["answer"].split("####")[-1].strip().replace(",", ""),
        is_correct=_gsm8k_correct,
        system_prompt=("You are an expert at solving grade-school math word "
                       "problems. Reason step by step, then state the final "
                       "answer as 'The answer is <number>'."),
        few_shot=GSM8K_FEWSHOT,
        max_new_tokens=256,
    ),
    "nq_open": DatasetSpec(
        hf_load=_load_nq_open,
        get_question=lambda it: it["question"],
        get_gold=lambda it: list(it["answer"]),
        is_correct=_substring_correct,
        system_prompt="Answer the following question as briefly as possible.",
        few_shot=QA_FEWSHOT,
        max_new_tokens=30,
    ),
    "trivia_qa": DatasetSpec(
        hf_load=_load_trivia_qa,
        get_question=lambda it: it["question"],
        get_gold=lambda it: list({it["answer"]["value"], *it["answer"].get("aliases", [])}),
        is_correct=_substring_correct,
        system_prompt="Answer the following question as briefly as possible.",
        few_shot=QA_FEWSHOT,
        max_new_tokens=50,
    ),
}


def extraction_key(cfg: Config, ds_name: str, spec: DatasetSpec) -> str:
    import hashlib
    relevant = {
        "model_name": cfg.model_name, "use_4bit": cfg.use_4bit,
        "dataset": ds_name, "num_examples": cfg.num_examples,
        "max_new_tokens": spec.max_new_tokens, "temperature": cfg.temperature,
        "top_p": cfg.top_p, "uot_configs": cfg.uot_configs,
        "n_sinkhorn_iter": cfg.n_sinkhorn_iter, "seed": cfg.seed,
        "kmax": cfg.kmax, "system_prompt": spec.system_prompt,
        "few_shot": spec.few_shot, "extractor_version": 4,
    }
    blob = json.dumps(relevant, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _build_extractors():
    import torch

    @torch.no_grad()
    def sinkhorn(logits, tau1, tau2, eps, n_iter):
        H, T, _ = logits.shape
        lam1 = tau1 / (tau1 + eps)
        lam2 = (tau2 / (tau2 + eps)) if tau2 > 0 else 0.0
        log_u = torch.zeros(H, T, device=logits.device)
        log_v = torch.zeros(H, T, device=logits.device)
        for _ in range(n_iter):
            log_u = -lam1 * torch.logsumexp(logits + log_v[:, None, :], dim=-1)
            if tau2 > 0:
                log_v = -lam2 * torch.logsumexp(logits + log_u[:, :, None], dim=-2)
        log_P = log_u[:, :, None] + logits + log_v[:, None, :]
        return {"log_u": log_u, "log_v": log_v,
                "row_mass": torch.exp(torch.logsumexp(log_P, -1)),
                "col_mass": torch.exp(torch.logsumexp(log_P, -2)),
                "P_diag": torch.exp(log_P.diagonal(dim1=-2, dim2=-1))}

    def A_(ll):
        S = ll[0]
        return S, torch.softmax(S, dim=-1)

    def den(T, dev):
        return (T - torch.arange(T, dtype=torch.float32, device=dev)).clamp(min=1.0)

    def all_features(ll, eps, uot_configs, n_iter):
        S, A = A_(ll)
        H, T, _ = S.shape
        diag = A[:, torch.arange(T), torch.arange(T)]
        d = den(T, A.device)[None, :]
        out = {
            "LapEigvals":    (A.sum(1) / d - diag).cpu().numpy(),
            "AttnEigvals":   diag.cpu().numpy(),
            "SinkScore_raw": A.sum(1).cpu().numpy(),
            "SinkScore_norm": (A.sum(1) / d).cpu().numpy(),
            "SinkScore_log": torch.log1p(A.sum(1)).cpu().numpy(),
            "LogZ":          torch.logsumexp(S, -1).cpu().numpy(),
            "LogZ_posnorm":  (torch.logsumexp(S, -1)
                              - torch.log(torch.arange(1, T + 1, dtype=torch.float32,
                                                       device=S.device))[None, :]).cpu().numpy(),
        }
        out["AttnLogDet"] = (torch.log(diag.clamp(min=1e-30)).sum(-1) / T
                             ).cpu().numpy().reshape(H, 1)
        for (t1, t2) in uot_configs:
            o = sinkhorn(S, t1 * eps, t2 * eps, eps, n_iter)
            suf = f"t1={t1}_t2={t2}"
            out[f"row_def_{suf}"]   = (1 - o["row_mass"]).cpu().numpy()
            out[f"col_def_{suf}"]   = (1 - o["col_mass"]).cpu().numpy()
            out[f"log_u_{suf}"]     = o["log_u"].cpu().numpy()
            out[f"log_v_{suf}"]     = o["log_v"].cpu().numpy()
            out[f"Laplacian_{suf}"] = (o["col_mass"] / d - o["P_diag"]).cpu().numpy()
        return out

    return all_features


def _reduce(arr: np.ndarray, kmax: int):
    H, T = arr.shape
    mean = arr.mean(axis=1).astype(np.float32)
    kk = min(kmax, T)
    topk = np.sort(arr, axis=1)[:, ::-1][:, :kk]
    if kk < kmax:
        topk = np.concatenate([topk, np.zeros((H, kmax - kk), arr.dtype)], axis=1)
    return topk.astype(np.float32), mean


def run_extraction(cfg: Config, ds_name: str, spec: DatasetSpec) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from tqdm import tqdm

    all_feats = _build_extractors()
    bnb = None
    if cfg.use_4bit:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16,
                                 bnb_4bit_use_double_quant=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, quantization_config=bnb, device_map="auto",
        attn_implementation="eager", dtype=torch.float16).eval()
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    NL = model.config.num_hidden_layers
    NH = model.config.num_attention_heads
    # Some models (e.g. Phi) expose head_dim directly.
    HD = getattr(model.config, "head_dim", None) or (model.config.hidden_size // NH)
    EPS = math.sqrt(HD)
    log(f"model L={NL} H={NH} d_k={HD} eps={EPS:.3f}")

    captured = []
    enabled = {"on": False}
    orig = torch.nn.functional.softmax

    def patched(input, dim=None, *a, **kw):
        if enabled["on"] and input.dim() == 4 and input.shape[-2] == input.shape[-1]:
            captured.append(input.detach().to(torch.float32))
        return orig(input, dim=dim, *a, **kw)

    torch.nn.functional.softmax = patched

    raw = spec.hf_load()
    items = []
    for it in raw:
        items.append((spec.get_question(it), spec.get_gold(it)))
        if len(items) >= cfg.num_examples:
            break
    log(f"{ds_name}: {len(items)} examples, max_new_tokens={spec.max_new_tokens}")

    method_names = None
    topk_store: Dict[str, list] = {}
    mean_store: Dict[str, list] = {}
    labels, answers, plen, alen = [], [], [], []

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    def build_prompt(system, user):
        # Some chat templates (Phi variants) reject a system role; fold it into user if needed.
        try:
            return tok.apply_chat_template(
                [{"role": "system", "content": system},
                 {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True)
        except Exception:  # noqa: BLE001
            return tok.apply_chat_template(
                [{"role": "user", "content": system + "\n\n" + user}],
                tokenize=False, add_generation_prompt=True)

    for q, gold in tqdm(items, desc=ds_name):
        ptext = build_prompt(spec.system_prompt, spec.few_shot + f"Question: {q}\nAnswer:")
        pids = tok(ptext, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        P = pids.shape[1]
        enabled["on"] = False
        with torch.no_grad():
            gid = model.generate(pids, max_new_tokens=spec.max_new_tokens,
                                 do_sample=cfg.temperature > 0,
                                 temperature=cfg.temperature, top_p=cfg.top_p,
                                 pad_token_id=tok.pad_token_id)
        aid = gid[0, P:]
        atext = tok.decode(aid, skip_special_tokens=True).strip()
        answers.append(atext)
        labels.append(0 if spec.is_correct(atext, gold) else 1)
        plen.append(int(P))
        alen.append(int(len(aid)))

        full = gid[:, :P + len(aid)]
        captured.clear()
        enabled["on"] = True
        with torch.no_grad():
            model(input_ids=full, attention_mask=torch.ones_like(full))
        enabled["on"] = False
        nc = min(len(captured), NL)
        if nc < NL:
            raise RuntimeError(
                f"captured {len(captured)} attention maps but model has {NL} layers. "
                f"Ensure attn_implementation='eager' and no flash-attention path is active. "
                f"Shapes: {[tuple(c.shape) for c in captured[:3]]}")

        per_layer = [all_feats(captured[l], EPS, cfg.uot_configs, cfg.n_sinkhorn_iter)
                     for l in range(nc)]
        if method_names is None:
            method_names = list(per_layer[0].keys())
            for m in method_names:
                topk_store[m] = []
                mean_store[m] = []

        for m in method_names:
            tk = np.zeros((NL, NH, cfg.kmax), np.float32)
            mn = np.zeros((NL, NH), np.float32)
            for l in range(nc):
                arr = per_layer[l][m]
                t, me = _reduce(arr, cfg.kmax)
                tk[l] = t
                mn[l] = me
            topk_store[m].append(tk)
            mean_store[m].append(mn)

        captured.clear()
        del full, gid, pids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    torch.nn.functional.softmax = orig
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    alen = np.asarray(alen, float)
    plen = np.asarray(plen, float)
    data = {
        "labels":  np.asarray(labels),
        "answers": answers,
        "lengths": {"answer_len": alen, "prompt_len": plen, "seq_len": plen + alen},
        "topk": {m: np.stack(topk_store[m]).astype(np.float32) for m in method_names},
        "mean": {m: np.stack(mean_store[m]).astype(np.float32) for m in method_names},
        "meta": {"NL": NL, "NH": NH, "HEAD_DIM": HD, "EPSILON": EPS,
                 "kmax": cfg.kmax, "dataset": ds_name},
    }
    log(f"{ds_name}: hall_rate={data['labels'].mean():.3f} "
        f"answer_len mean={alen.mean():.1f} seq_len mean={(plen+alen).mean():.1f}")
    return data


def get_features(cfg: Config, ds_name: str, spec: DatasetSpec) -> dict:
    import joblib
    key = extraction_key(cfg, ds_name, spec)
    path = os.path.join(cfg.cache_dir, f"feats_{ds_name}_{key}.joblib")
    if os.path.exists(path):
        log(f"[cache] HIT {path}")
        return joblib.load(path)
    log(f"[cache] MISS {path} -> extracting")
    data = run_extraction(cfg, ds_name, spec)
    joblib.dump(data, path, compress=3)
    log(f"[cache] saved {path} ({os.path.getsize(path)/1e6:.0f} MB)")
    return data


def length_matrix(data) -> np.ndarray:
    L = data["lengths"]
    return np.stack([np.log(np.clip(L["answer_len"], 1, None)),
                     np.log(np.clip(L["seq_len"], 1, None))], axis=1)

def uot_methods(cfg) -> List[str]:
    ms = []
    for (t1, t2) in cfg.uot_configs:
        suf = f"t1={t1}_t2={t2}"
        for kind in ["row_def", "col_def", "log_u", "log_v", "Laplacian"]:
            ms.append(f"{kind}_{suf}")
    return ms

def supervised_methods(cfg) -> List[str]:
    base = ["LapEigvals", "AttnEigvals", "AttnLogDet", "SinkScore_raw",
            "SinkScore_norm", "SinkScore_log", "LogZ", "LogZ_posnorm",
            "RowCol_norm", "LengthOnly"]
    for (t1, t2) in cfg.uot_configs:
        base.append(f"UOT_rowcol_t1={t1}_t2={t2}")
    return base + uot_methods(cfg)

FIXED_DIM = {"AttnLogDet", "LengthOnly"}

def sup_matrix(data, method, k) -> np.ndarray:
    topk, mean = data["topk"], data["mean"]
    N = data["labels"].shape[0]
    if method == "LengthOnly":
        return length_matrix(data)
    if method == "AttnLogDet":
        return mean["AttnLogDet"].reshape(N, -1).astype(np.float64)
    if method == "RowCol_norm":
        a = topk["LogZ_posnorm"][..., :k].reshape(N, -1)
        b = topk["SinkScore_norm"][..., :k].reshape(N, -1)
        return np.concatenate([a, b], axis=1).astype(np.float64)
    if method.startswith("UOT_rowcol_"):
        suf = method[len("UOT_rowcol_"):]
        a = topk[f"row_def_{suf}"][..., :k].reshape(N, -1)
        b = topk[f"col_def_{suf}"][..., :k].reshape(N, -1)
        return np.concatenate([a, b], axis=1).astype(np.float64)
    return topk[method][..., :k].reshape(N, -1).astype(np.float64)


def can_run_stratified_cv(y, n_splits):
    counts = np.bincount(np.asarray(y, dtype=int))
    counts = counts[counts > 0]
    if len(counts) < 2:
        return False
    return counts.min() >= n_splits


def make_folds(y, seed, n):
    return list(StratifiedKFold(n, shuffle=True, random_state=seed
                                ).split(np.zeros((len(y), 1)), y))

def _residualize(Xtr, Xte, Ctr, Cte):
    Ctr = np.hstack([np.ones((len(Xtr), 1)), Ctr])
    Cte = np.hstack([np.ones((len(Xte), 1)), Cte])
    B, *_ = np.linalg.lstsq(Ctr, Xtr, rcond=None)
    return Xtr - Ctr @ B, Xte - Cte @ B

def eval_cv(X, y, folds, cfg, mode="features", cov=None):
    if not np.isfinite(X).all():
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    tr_a, te_a, nz = [], [], []
    for tr, te in folds:
        Xtr, Xte = X[tr].copy(), X[te].copy()
        if mode == "residualize":
            Xtr, Xte = _residualize(Xtr, Xte, cov[tr], cov[te])
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr)
        Xte = sc.transform(Xte)
        if mode == "features+length":
            cs = StandardScaler()
            Xtr = np.hstack([Xtr, cs.fit_transform(cov[tr])])
            Xte = np.hstack([Xte, cs.transform(cov[te])])
        clf = LogisticRegressionCV(Cs=list(cfg.C_grid), cv=cfg.inner_cv_splits,
                                   penalty="l1", solver="liblinear",
                                   class_weight="balanced", max_iter=2000,
                                   scoring="roc_auc", random_state=cfg.seed, n_jobs=-1)
        clf.fit(Xtr, y[tr])
        tr_a.append(roc_auc_score(y[tr], clf.predict_proba(Xtr)[:, 1]))
        te_a.append(roc_auc_score(y[te], clf.predict_proba(Xte)[:, 1]))
        nz.append(float(np.mean(np.abs(clf.coef_.ravel()) > 1e-12)))
    return {"test_auroc_mean": float(np.mean(te_a)),
            "test_auroc_std": float(np.std(te_a, ddof=1)),
            "train_auroc_mean": float(np.mean(tr_a)),
            "gap_mean": float(np.mean(tr_a) - np.mean(te_a)),
            "nonzero_frac_mean": float(np.mean(nz)),
            "total_features": int(X.shape[1])}


def auroc_abs(y, s):
    a = roc_auc_score(y, s)
    return float(max(a, 1 - a))

def unsup_score(data, method, agg, k):
    topk, mean = data["topk"], data["mean"]
    if agg == "mean_all":
        return mean[method].reshape(mean[method].shape[0], -1).astype(np.float64).mean(1)
    if agg == "mean_topk":
        return topk[method][..., :k].astype(np.float64).mean(axis=(1, 2, 3))
    if agg == "max":
        return topk[method][..., 0].astype(np.float64).max(axis=(1, 2))
    raise ValueError(agg)

def per_layer_M(data, method, k):
    t = data["topk"][method][..., :k].astype(np.float64)
    return t.mean(axis=(2, 3))

def best_layer_cv(M, y, folds):
    te, chosen = [], []
    for tr, teidx in folds:
        bab, bl, bs = -1, 0, 1
        for l in range(M.shape[1]):
            a = roc_auc_score(y[tr], M[tr, l])
            ab = max(a, 1 - a)
            if ab > bab:
                bab, bl, bs = ab, l, (1 if a >= 0.5 else -1)
        te.append(roc_auc_score(y[teidx], bs * M[teidx, bl]))
        chosen.append(bl)
    return float(np.mean(te)), float(np.std(te, ddof=1)), int(np.bincount(chosen).argmax())


def layer_importance(data, method, k, cfg):
    """Refit one L1 probe on all data; aggregate |coef| per layer."""
    X = sup_matrix(data, method, k)
    y = data["labels"]
    NL, NH = data["meta"]["NL"], data["meta"]["NH"]
    Xs = StandardScaler().fit_transform(X)
    clf = LogisticRegressionCV(Cs=list(cfg.C_grid), cv=cfg.n_cv_splits,
                               penalty="l1", solver="liblinear",
                               class_weight="balanced", max_iter=2000,
                               scoring="roc_auc", random_state=cfg.seed, n_jobs=-1)
    clf.fit(Xs, y)
    coef = np.abs(clf.coef_.ravel())
    if method in ("RowCol_norm",) or method.startswith("UOT_rowcol_"):
        half = coef.size // 2
        coef = coef[:half] + coef[half:]
    try:
        return coef.reshape(NL, NH, k).sum(axis=(1, 2))
    except ValueError:
        return None


def analyse(data, ds_name, cfg) -> dict:
    y = np.asarray(data["labels"], dtype=int)
    out = {"dataset": ds_name, "N": int(len(y)),
           "hall_rate": float(y.mean()), "supervised": [], "unsupervised": [],
           "layer_importance": {}}

    if not can_run_stratified_cv(y, cfg.n_cv_splits):
        counts = np.bincount(y)
        msg = (
            f"Skipping supervised probe: need at least {cfg.n_cv_splits} "
            f"examples in each class, but class counts are {counts}."
        )
        log(f"  [sup] {msg}")
        out["skip_reason"] = msg
        return out

    folds = make_folds(y, cfg.seed, cfg.n_cv_splits)
    cov = length_matrix(data)

    len_metrics = eval_cv(sup_matrix(data, "LengthOnly", 1), y, folds, cfg)
    length_only = len_metrics["test_auroc_mean"]
    out["length_only_auroc_sup"] = length_only
    log(f"  [sup] LengthOnly AUROC={length_only:.4f}")

    for method in supervised_methods(cfg):
        if method == "LengthOnly":
            continue
        ks = [1] if method in FIXED_DIM else cfg.k_values
        best = None
        for k in ks:
            X = sup_matrix(data, method, k)
            m = eval_cv(X, y, folds, cfg)
            if best is None or m["test_auroc_mean"] > best[1]["test_auroc_mean"]:
                best = (k, m)
        bk, bm = best
        row = {"method": method, "best_k": bk,
               "auroc_feat": bm["test_auroc_mean"], "std": bm["test_auroc_std"],
               "gap": bm["gap_mean"], "nonzero_frac": bm["nonzero_frac_mean"],
               "total_features": bm["total_features"],
               "length_only_auroc": length_only,
               "delta_vs_length": bm["test_auroc_mean"] - length_only}
        if cfg.length_control and method not in FIXED_DIM:
            Xb = sup_matrix(data, method, bk)
            row["auroc_pluslen"] = eval_cv(Xb, y, folds, cfg, "features+length", cov)["test_auroc_mean"]
            row["auroc_residlen"] = eval_cv(Xb, y, folds, cfg, "residualize", cov)["test_auroc_mean"]
        out["supervised"].append(row)
        log(f"  [sup] {method:<26s} k={bk:<3d} AUROC={row['auroc_feat']:.4f}"
            f" d_len={row['delta_vs_length']:+.4f}")

    len_seq = auroc_abs(y, data["lengths"]["seq_len"])
    len_ans = auroc_abs(y, data["lengths"]["answer_len"])
    length_only_u = max(len_seq, len_ans)
    out["length_only_auroc_unsup"] = length_only_u
    log(f"  [unsup] length-only AUROC={length_only_u:.4f}")

    unsup_ms = ["LapEigvals", "AttnEigvals", "SinkScore_raw", "SinkScore_norm",
                "SinkScore_log", "LogZ", "LogZ_posnorm"] + uot_methods(cfg)
    for method in unsup_ms:
        for agg in ["mean_all", "mean_topk", "max"]:
            try:
                s = unsup_score(data, method, agg, cfg.topk_for_agg)
                ab = auroc_abs(y, s)
                out["unsupervised"].append(
                    {"method": method, "agg": agg, "auroc": ab,
                     "delta_vs_length": ab - length_only_u})
            except Exception:  # noqa: BLE001
                pass

    attn_all = data["mean"]["AttnLogDet"].reshape(len(y), -1).astype(np.float64).mean(1)
    out["unsupervised"].append({"method": "AttentionScore", "agg": "mean_all",
                                "auroc": auroc_abs(y, attn_all),
                                "delta_vs_length": auroc_abs(y, attn_all) - length_only_u})
    M_attn = data["mean"]["AttnLogDet"].astype(np.float64).mean(axis=2)
    bm, bs, ml = best_layer_cv(M_attn, y, folds)
    out["unsupervised"].append({"method": "AttentionScore", "agg": "bestL_cv",
                                "auroc": bm, "std": bs, "modal_layer": ml,
                                "delta_vs_length": bm - length_only_u})
    for method in ["AttnEigvals", "LapEigvals", "SinkScore_norm", "LogZ", "LogZ_posnorm",
                   f"row_def_t1={cfg.uot_configs[0][0]}_t2={cfg.uot_configs[0][1]}"]:
        M = per_layer_M(data, method, cfg.topk_for_agg)
        bm, bs, ml = best_layer_cv(M, y, folds)
        out["unsupervised"].append({"method": method, "agg": "bestL_cv",
                                    "auroc": bm, "std": bs, "modal_layer": ml,
                                    "delta_vs_length": bm - length_only_u})

    for method in ["SinkScore_raw", "LapEigvals",
                   f"Laplacian_t1={cfg.uot_configs[0][0]}_t2={cfg.uot_configs[0][1]}"]:
        bk = next((r["best_k"] for r in out["supervised"] if r["method"] == method), 50)
        Il = layer_importance(data, method, bk, cfg)
        if Il is not None:
            out["layer_importance"][method] = [float(x) for x in Il]

    return out


def save_dataset(out, cfg):
    j = os.path.join(cfg.out_dir, f"hallucination_{out['dataset']}.json")
    with open(j, "w") as f:
        json.dump(out, f, indent=2, default=float)
    log(f"  saved {j}")
    c = os.path.join(cfg.out_dir, f"hallucination_{out['dataset']}_supervised.csv")
    fn = ["method", "best_k", "auroc_feat", "std", "gap", "length_only_auroc",
          "delta_vs_length", "auroc_pluslen", "auroc_residlen",
          "nonzero_frac", "total_features"]
    with open(c, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fn, extrasaction="ignore")
        w.writeheader()
        for r in out["supervised"]:
            w.writerow(r)
    cu = os.path.join(cfg.out_dir, f"hallucination_{out['dataset']}_unsupervised.csv")
    fnu = ["method", "agg", "auroc", "delta_vs_length", "std", "modal_layer"]
    with open(cu, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fnu, extrasaction="ignore")
        w.writeheader()
        for r in out["unsupervised"]:
            w.writerow(r)
    li = os.path.join(cfg.out_dir, f"hallucination_{out['dataset']}_layer_importance.csv")
    with open(li, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "layer", "importance"])
        for method, vals in out["layer_importance"].items():
            for l, v in enumerate(vals):
                w.writerow([method, l, v])


def append_combined(out, cfg):
    path = os.path.join(cfg.out_dir, "hallucination_combined_supervised.csv")
    new = not os.path.exists(path)
    fn = ["dataset", "N", "hall_rate", "method", "best_k", "auroc_feat", "std",
          "length_only_auroc", "delta_vs_length", "auroc_residlen", "nonzero_frac"]
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fn, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in out["supervised"]:
            w.writerow({"dataset": out["dataset"], "N": out["N"],
                        "hall_rate": out["hall_rate"], **r})


def main():
    import argparse
    p = argparse.ArgumentParser(description="Hallucination-detection eval.")
    p.add_argument("--model", choices=list(MODEL_PRESETS), default="llama",
                   help="Model preset to use (sets model_name and out_dir).")
    p.add_argument("--model-name", type=str, default=None,
                   help="Override the HuggingFace model name directly.")
    p.add_argument("--out-dir", type=str, default=None,
                   help="Override the output directory.")
    p.add_argument("--num-examples", type=int, default=1000)
    p.add_argument("--datasets", nargs="+", default=None,
                   help="Subset of datasets to run (gsm8k, nq_open, trivia_qa).")
    p.add_argument("--use-4bit", action="store_true")
    args = p.parse_args()

    cfg = Config(**MODEL_PRESETS[args.model])
    if args.model_name:
        cfg.model_name = args.model_name
    if args.out_dir:
        cfg.out_dir = args.out_dir
    if args.num_examples:
        cfg.num_examples = args.num_examples
    if args.datasets:
        cfg.datasets_to_run = tuple(args.datasets)
    cfg.use_4bit = args.use_4bit

    os.makedirs(cfg.cache_dir, exist_ok=True)
    os.makedirs(cfg.out_dir, exist_ok=True)

    log(f"datasets={cfg.datasets_to_run} N={cfg.num_examples} model={cfg.model_name}")
    for ds_name in cfg.datasets_to_run:
        if ds_name not in DATASETS:
            log(f"!! no spec for {ds_name}, skipping")
            continue
        t0 = time.time()
        try:
            data = get_features(cfg, ds_name, DATASETS[ds_name])
            out = analyse(data, ds_name, cfg)
            save_dataset(out, cfg)
            append_combined(out, cfg)
            del data
            gc.collect()
            log(f"== {ds_name} done in {(time.time()-t0)/60:.1f} min ==")
        except Exception:  # noqa: BLE001
            log(f"!! {ds_name} FAILED:\n{traceback.format_exc()}")
            continue
    log("ALL DONE")


if __name__ == "__main__":
    main()
