# Grid search over (tau1, tau2) for the UOT attention sensor toy problem.
# Run with: python sensor_grid_search.py [--workers N] [--out_path PATH] [--seed S] [--steps N] [--qk_norm] [--mass_penalty]

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model import (
    ToyProblemModel, data_generator, adjusted_uot_max_iter,
    AMPLITUDE, LENGTHSCALE, THETA_RANGE, NUM_SENSORS, NOISE_VALUES,
)

# ---- Default Config (Can be overridden via CLI) ----
TRAIN_STEPS      = 200000
TRAIN_BATCH      = 64
EVAL_BATCHES     = 100
EVAL_BATCH       = 64
EVAL_INTERVAL    = 500
N_LAYERS         = 1
UOT_MAX_ITER     = 20

QK_SCALE           = 1.0
QK_LEARNABLE_SCALE = True
QK_NORM_EPS        = 1e-6

# ---- Mass Penalty Config ----
MASS_TARGET_PER_SAMPLE   = float(NUM_SENSORS)  # typically n = 64
MASS_PENALTY_USE_SQUARED = True 
MASS_PENALTY_LAMBDA       = 1e-4

SEED             = 42

GRID_TAU1 = [0.0, 0.1, 0.5, 1.0, 5.0, float("inf")]
GRID_TAU2 = [0.0, 0.1, 0.5, 1.0, 5.0, float("inf")]

SKIP_IF_EXISTS   = True
SAVE_HISTORY     = True
SAVE_MODEL       = True
SAVE_CHECKPOINTS = True
RESUME_IF_CHECKPOINT_EXISTS = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def noise_label(noise: float) -> str:
    return f"{noise:.1f}"

MASS_METRIC_KEYS = [
    f"{kind}_{noise_label(noise)}"
    for kind in ("row_raw", "row_norm", "col_raw", "col_norm")
    for noise in NOISE_VALUES
]
FLOW_METRIC_KEYS = [
    f"flow_{noise_label(src)}_to_{noise_label(dst)}"
    for src in NOISE_VALUES
    for dst in NOISE_VALUES
]
GLOBAL_MASS_KEYS = ["total_attention_mass", "mean_row_mass_all", "mean_col_mass_all"]
REQUIRED_HISTORY_KEYS = MASS_METRIC_KEYS + GLOBAL_MASS_KEYS + ["cross_noise_flow"]


def to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def make_eval_set(n_batches, batch_size, seed=999):
    torch.manual_seed(seed)
    return [
        tuple(t.to(DEVICE) for t in data_generator(batch_size=batch_size)[:2])
        for _ in range(n_batches)
    ]


def evaluate(model, eval_set):
    model.eval()
    crit_sum = nn.MSELoss(reduction="sum")
    noises = NOISE_VALUES

    sums = {f"{k}_{kind}": {n: 0.0 for n in noises}
            for k in ("row", "col") for kind in ("raw", "norm")}
    counts = {n: 0 for n in noises}
    flow_sums = {src: {dst: 0.0 for dst in noises} for src in noises}

    total_loss, total_n = 0.0, 0
    total_attention_mass_sum = 0.0
    row_mass_sum, col_mass_sum = 0.0, 0.0
    row_count, col_count = 0, 0
    n_attention_mats = 0

    with torch.no_grad():
        for features, targets in eval_set:
            preds, attn_weights = model(features)
            total_loss += crit_sum(preds, targets).item()
            total_n    += features.shape[0]

            attn = attn_weights[-1].mean(dim=1).cpu().numpy()
            noises_all = features[:, :, 2].cpu().numpy()

            for b in range(features.shape[0]):
                a = attn[b]
                rs, cs = a.sum(axis=1), a.sum(axis=0)
                rs_n, cs_n = rs / (rs.max() + 1e-9), cs / (cs.max() + 1e-9)
                sensor_noises = noises_all[b]

                total_attention_mass_sum += float(a.sum())
                row_mass_sum += float(rs.sum())
                col_mass_sum += float(cs.sum())
                row_count += int(rs.size)
                col_count += int(cs.size)
                n_attention_mats += 1

                for n in noises:
                    mask = np.isclose(sensor_noises, n)
                    if mask.any():
                        sums["row_raw"][n]  += float(rs[mask].sum())
                        sums["row_norm"][n] += float(rs_n[mask].sum())
                        sums["col_raw"][n]  += float(cs[mask].sum())
                        sums["col_norm"][n] += float(cs_n[mask].sum())
                        counts[n]           += int(mask.sum())

                masks = {n: np.isclose(sensor_noises, n) for n in noises}
                for src in noises:
                    src_mask = masks[src]
                    if not src_mask.any():
                        continue
                    for dst in noises:
                        dst_mask = masks[dst]
                        if dst_mask.any():
                            flow_sums[src][dst] += float(a[np.ix_(src_mask, dst_mask)].sum())

    metrics = {"mse": total_loss / max(total_n, 1)}
    for key, by_n in sums.items():
        for n in noises:
            metrics[f"{key}_{noise_label(n)}"] = by_n[n] / max(counts[n], 1)

    metrics["row_ratio"] = metrics["row_raw_1.0"] / (metrics["row_raw_0.1"] + 1e-9)
    metrics["col_ratio"] = metrics["col_raw_1.0"] / (metrics["col_raw_0.1"] + 1e-9)
    metrics["total_attention_mass"] = total_attention_mass_sum / max(n_attention_mats, 1)
    metrics["mean_row_mass_all"] = row_mass_sum / max(row_count, 1)
    metrics["mean_col_mass_all"] = col_mass_sum / max(col_count, 1)

    cross_noise_flow = []
    for src in noises:
        row = []
        for dst in noises:
            value = flow_sums[src][dst] / max(n_attention_mats, 1)
            row.append(value)
            metrics[f"flow_{noise_label(src)}_to_{noise_label(dst)}"] = value
        cross_noise_flow.append(row)

    metrics["cross_noise_flow"] = cross_noise_flow
    metrics["cross_noise_flow_labels"] = [noise_label(n) for n in noises]
    return metrics


def tau_str(tau: float) -> str:
    if tau == float("inf"):
        return "inf"
    return f"{tau:g}".replace(".", "p")

def tau_label(tau: float) -> str:
    return "∞" if tau == float("inf") else f"{tau:g}"

def tau_to_serialisable(tau: float):
    return "inf" if tau == float("inf") else float(tau)

def tau_from_serialisable(tau):
    return float("inf") if tau == "inf" else float(tau)


def history_has_required_schema(data: dict) -> bool:
    return all(key in data for key in REQUIRED_HISTORY_KEYS)

def current_history_has_required_schema(json_path: Path) -> bool:
    if not json_path.exists():
        return False
    try:
        data = json.loads(json_path.read_text())
    except Exception:
        return False
    return history_has_required_schema(data)


def model_config_for_run(tau1: float, tau2: float, uot_max_iter: int, qk_norm: bool) -> dict:
    return {
        "input_dim": 3, "d_model": 32, "n_heads": 4, "n_layers": N_LAYERS,
        "uot_max_iter": int(uot_max_iter),
        "tau1": tau_to_serialisable(tau1), "tau2": tau_to_serialisable(tau2),
        "qk_normalize": bool(qk_norm), "qk_scale": float(QK_SCALE),
        "qk_norm_eps": float(QK_NORM_EPS), "qk_learnable_scale": bool(QK_LEARNABLE_SCALE),
    }

def training_config_for_run(steps: int, eval_interval: int, seed: int, qk_norm: bool, mass_penalty_lambda: float) -> dict:
    return {
        "train_steps": int(steps), "train_batch": int(TRAIN_BATCH),
        "eval_batches": int(EVAL_BATCHES), "eval_batch": int(EVAL_BATCH),
        "eval_interval": int(eval_interval), "seed": int(seed),
        "amplitude": float(AMPLITUDE), "lengthscale": float(LENGTHSCALE),
        "theta_range": [float(THETA_RANGE[0]), float(THETA_RANGE[1])],
        "num_sensors": int(NUM_SENSORS), "noise_values": [float(n) for n in NOISE_VALUES],
        "uot_base_max_iter": int(UOT_MAX_ITER),
        "qk_normalize": bool(qk_norm), "qk_scale": float(QK_SCALE),
        "qk_norm_eps": float(QK_NORM_EPS), "qk_learnable_scale": bool(QK_LEARNABLE_SCALE),
        "mass_penalty_lambda": float(mass_penalty_lambda),
        "mass_target_per_sample": float(MASS_TARGET_PER_SAMPLE),
        "mass_penalty_use_squared": bool(MASS_PENALTY_USE_SQUARED),
    }


def capture_rng_state() -> dict:
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state

def restore_rng_state(state: dict | None) -> None:
    if not state:
        return
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)

def torch_load_checkpoint(path: Path, map_location=DEVICE) -> dict:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)

def optimizer_to_device(optimizer: optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def build_training_artifact(model, optimizer, history: dict, *, tau1: float, tau2: float,
                            uot_max_iter: int, step: int, steps: int,
                            eval_interval: int, seed: int, running_loss: float,
                            final: bool, qk_norm: bool, mass_penalty_lambda: float) -> dict:
    return {
        "artifact_type": "final_model" if final else "training_checkpoint",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "complete": bool(final and step >= steps),
        "step": int(step),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": to_builtin(history),
        "running_loss": float(running_loss),
        "model_config": model_config_for_run(tau1, tau2, uot_max_iter, qk_norm),
        "training_config": training_config_for_run(steps, eval_interval, seed, qk_norm, mass_penalty_lambda),
        "rng_state": capture_rng_state(),
    }

def save_training_artifact(path: Path, model, optimizer, history: dict, *, tau1: float,
                           tau2: float, uot_max_iter: int, step: int, steps: int,
                           eval_interval: int, seed: int, running_loss: float,
                           final: bool, qk_norm: bool, mass_penalty_lambda: float) -> None:
    payload = build_training_artifact(
        model, optimizer, history, tau1=tau1, tau2=tau2, uot_max_iter=uot_max_iter,
        step=step, steps=steps, eval_interval=eval_interval, seed=seed,
        running_loss=running_loss, final=final, qk_norm=qk_norm, mass_penalty_lambda=mass_penalty_lambda
    )
    atomic_torch_save(payload, path)


def load_trained_model(model_path: Path, map_location=DEVICE):
    artifact = torch_load_checkpoint(model_path, map_location=map_location)
    cfg = artifact["model_config"]
    device = torch.device(map_location) if not isinstance(map_location, torch.device) else map_location
    model = ToyProblemModel(
        input_dim=int(cfg["input_dim"]), d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]), n_layers=int(cfg["n_layers"]),
        UOT_max_iter=int(cfg["uot_max_iter"]),
        tau1=tau_from_serialisable(cfg["tau1"]), tau2=tau_from_serialisable(cfg["tau2"]),
        qk_normalize=bool(cfg.get("qk_normalize", True)),
        qk_scale=float(cfg.get("qk_scale", 1.0)),
        qk_norm_eps=float(cfg.get("qk_norm_eps", 1e-6)),
        qk_learnable_scale=bool(cfg.get("qk_learnable_scale", True)),
    ).to(device)
    model.load_state_dict(artifact["model_state_dict"])
    model.eval()
    return model, artifact


def save_training_plot(history: dict, tau1: float, tau2: float, plot_path: Path) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    scale_hist = history.get("qk_scale_mean", [])
    has_scale = len(scale_hist) > 0 and any(np.isfinite(s) for s in scale_hist)
    mass_hist = history.get("mass_per_sample", [])
    has_mass = len(mass_hist) > 0 and any(np.isfinite(x) for x in mass_hist)
    
    ncols = 3 + int(has_scale) + int(has_mass)
    fig, axes = plt.subplots(1, ncols, figsize=(6.7 * ncols, 5))
    fig.suptitle(f"Training Dynamics (τ₁={tau_label(tau1)}, τ₂={tau_label(tau2)})", fontsize=16)

    axes[0].plot(history["step"], history["train_loss"], label="Train Loss (task+penalty)")
    if "train_task_loss" in history and history["train_task_loss"]:
        axes[0].plot(history["step"], history["train_task_loss"], label="Task Loss only", ls="--")
    axes[0].plot(history["step"], history["val_loss"],   label="Val Loss")
    axes[0].set(xlabel="Training Steps", ylabel="MSE Loss", title="Loss Curve", yscale="log")
    axes[0].legend(); axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(history["step"], history["norm_ratio"], color="purple",
                 label="Avg Normalised Row Sums (σ=1.0 / σ=0.1)")
    axes[1].plot(history["step"], history["raw_ratio"],  color="orange",
                 label="Mean Row Sums (σ=1.0 / σ=0.1)")
    axes[1].set(xlabel="Training Steps", ylabel="Ratio", title="Row Sum Ratios over Time")
    axes[1].legend(); axes[1].grid(True, linestyle="--", alpha=0.6)

    axes[2].plot(history["step"], history["col_norm_ratio"], color="blue",
                 label="Avg Normalised Col Sums (σ=1.0 / σ=0.1)")
    axes[2].plot(history["step"], history["col_raw_ratio"],  color="green",
                 label="Mean Col Sums (σ=1.0 / σ=0.1)")
    axes[2].set(xlabel="Training Steps", ylabel="Ratio", title="Column Sum Ratios over Time")
    axes[2].legend(); axes[2].grid(True, linestyle="--", alpha=0.6)

    idx = 3
    if has_scale:
        axes[idx].plot(history["step"], scale_hist, color="crimson",
                       label="Mean learned QK scale g")
        axes[idx].set(xlabel="Training Steps", ylabel="g  (cosine logits in [-g, g])",
                      title="Learned Scale / Inverse Temperature")
        axes[idx].legend(); axes[idx].grid(True, linestyle="--", alpha=0.6)
        idx += 1

    if has_mass:
        axes[idx].plot(history["step"], mass_hist, color="crimson",
                       label="Total attention mass (eval)")
        axes[idx].axhline(MASS_TARGET_PER_SAMPLE, ls=":", color="gray",
                          label=f"target = {MASS_TARGET_PER_SAMPLE:g}")
        axes[idx].set(xlabel="Training Steps", ylabel="Total mass / sample",
                      title="Total Mass vs Penalty Target", yscale="log")
        axes[idx].legend(); axes[idx].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    fig.savefig(plot_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_history_json(json_path: Path, tau1: float, tau2: float,
                      uot_max_iter: int, history: dict) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "tau1": tau_to_serialisable(tau1), "tau2": tau_to_serialisable(tau2),
        "uot_max_iter": int(uot_max_iter),
        "noise_levels": [noise_label(n) for n in NOISE_VALUES],
        **history,
    }
    json_path.write_text(json.dumps(to_builtin(payload), indent=2))


def restore_plot_and_history_from_final_model(model_path: Path, plot_path: Path,
                                              json_path: Path, tau1: float,
                                              tau2: float) -> bool:
    if not model_path.exists():
        return False
    try:
        artifact = torch_load_checkpoint(model_path, map_location="cpu")
        history = artifact.get("history", {})
        if not history_has_required_schema(history) or "step" not in history:
            return False
        uot_max_iter = int(artifact.get("model_config", {}).get("uot_max_iter", UOT_MAX_ITER))
        if not plot_path.exists():
            save_training_plot(history, tau1, tau2, plot_path)
        if SAVE_HISTORY and not current_history_has_required_schema(json_path):
            save_history_json(json_path, tau1, tau2, uot_max_iter, history)
        return True
    except Exception as exc:
        print(f"  [warn] could not restore outputs from {model_path.name}: {exc}")
        return False


def load_checkpoint_if_available(checkpoint_path: Path, model, optimizer, history: dict,
                                 *, tau1: float, tau2: float, steps: int) -> tuple[int, dict, float]:
    if not RESUME_IF_CHECKPOINT_EXISTS or not checkpoint_path.exists():
        return 1, history, 0.0

    try:
        artifact = torch_load_checkpoint(checkpoint_path, map_location=DEVICE)
        cfg = artifact.get("model_config", {})
        same_tau = (
            tau_from_serialisable(cfg.get("tau1", tau_to_serialisable(tau1))) == tau1
            and tau_from_serialisable(cfg.get("tau2", tau_to_serialisable(tau2))) == tau2
        )
        if not same_tau:
            print(f"  [warn] ignoring checkpoint with mismatched tau values: {checkpoint_path.name}")
            return 1, history, 0.0

        ckpt_keys = set(artifact["model_state_dict"].keys())
        model_keys = set(model.state_dict().keys())
        if model_keys - ckpt_keys or ckpt_keys - model_keys:
            print(f"  [warn] checkpoint architecture differs; starting fresh: {checkpoint_path.name}")
            return 1, history, 0.0

        model.load_state_dict(artifact["model_state_dict"])
        if "optimizer_state_dict" in artifact:
            optimizer.load_state_dict(artifact["optimizer_state_dict"])
            optimizer_to_device(optimizer, DEVICE)

        loaded_history = artifact.get("history", history)
        for key in history:
            loaded_history.setdefault(key, [])
        loaded_history.setdefault("cross_noise_flow", [])
        
        n_evals = len(loaded_history.get("step", []))
        if len(loaded_history.get("qk_scale_mean", [])) < n_evals:
            pad = n_evals - len(loaded_history["qk_scale_mean"])
            loaded_history["qk_scale_mean"].extend([float("nan")] * pad)
            
        for new_key in ("train_task_loss", "train_mass_penalty", "mass_per_sample"):
            cur = loaded_history.get(new_key, [])
            if len(cur) < n_evals:
                loaded_history[new_key] = cur + [float("nan")] * (n_evals - len(cur))
                
        loaded_history.setdefault("cross_noise_flow_labels", [noise_label(n) for n in NOISE_VALUES])

        restore_rng_state(artifact.get("rng_state"))
        ckpt_step = int(artifact.get("step", 0))
        start_step = min(ckpt_step + 1, steps + 1)
        running_loss = float(artifact.get("running_loss", 0.0))
        print(f"  [resume] {checkpoint_path.name} from step {ckpt_step}")
        return start_step, loaded_history, running_loss
    except Exception as exc:
        print(f"  [warn] could not load checkpoint {checkpoint_path.name}; starting fresh: {exc}")
        return 1, history, 0.0


def train_and_plot(tau1: float, tau2: float, eval_set,
                   plots_dir: Path, data_dir: Path, models_dir: Path,
                   checkpoints_dir: Path, steps: int = TRAIN_STEPS,
                   eval_interval: int = EVAL_INTERVAL, seed: int = SEED, 
                   qk_norm: bool = False, mass_penalty: bool = False):
    
    stem = f"tau1_{tau_str(tau1)}__tau2_{tau_str(tau2)}"
    plot_path = plots_dir / f"{stem}.png"
    json_path = data_dir  / f"{stem}.json"
    model_path = models_dir / f"{stem}_final.pt"
    checkpoint_path = checkpoints_dir / f"{stem}_latest.pt"

    mass_penalty_lambda = MASS_PENALTY_LAMBDA if mass_penalty else 0.0

    if SAVE_MODEL and model_path.exists():
        restore_plot_and_history_from_final_model(model_path, plot_path, json_path, tau1, tau2)

    if (
        SKIP_IF_EXISTS
        and plot_path.exists()
        and current_history_has_required_schema(json_path)
        and (not SAVE_MODEL or model_path.exists())
    ):
        print(f"  [skip] {stem} already complete")
        return plot_path

    torch.manual_seed(seed)
    np.random.seed(seed)
    uot_max_iter = adjusted_uot_max_iter(UOT_MAX_ITER, tau1, tau2)
    model = ToyProblemModel(
        input_dim=3, d_model=32, n_heads=4, n_layers=N_LAYERS,
        tau1=tau1, tau2=tau2, UOT_max_iter=uot_max_iter,
        qk_normalize=qk_norm, qk_scale=QK_SCALE, qk_norm_eps=QK_NORM_EPS,
        qk_learnable_scale=QK_LEARNABLE_SCALE,
    ).to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.MSELoss()

    scalar_history_keys = (
        "step", "train_loss", "val_loss",
        "train_task_loss", "train_mass_penalty", "mass_per_sample",
        "norm_ratio", "raw_ratio", "col_norm_ratio", "col_raw_ratio",
        "qk_scale_mean",
        *MASS_METRIC_KEYS, *GLOBAL_MASS_KEYS, *FLOW_METRIC_KEYS,
    )
    history = {k: [] for k in scalar_history_keys}
    history["cross_noise_flow"] = []
    history["cross_noise_flow_labels"] = [noise_label(n) for n in NOISE_VALUES]

    start_step, history, running_loss = load_checkpoint_if_available(
        checkpoint_path, model, opt, history, tau1=tau1, tau2=tau2, steps=steps,
    )
    running_task_loss = 0.0
    running_mass_penalty = 0.0
    model.train()

    for step in range(start_step, steps + 1):
        opt.zero_grad()
        features, targets, _ = data_generator(batch_size=TRAIN_BATCH)
        features, targets = features.to(DEVICE), targets.to(DEVICE)
        preds, all_attn = model(features)
        task_loss = crit(preds, targets)
        
        if mass_penalty_lambda > 0.0:
            plan = all_attn[-1] 
            mass_per_sample_head = plan.sum(dim=(-2, -1))
            mean_mass_per_sample = mass_per_sample_head.mean(dim=1).mean() 
            dev = mean_mass_per_sample - MASS_TARGET_PER_SAMPLE
            mass_penalty_val = dev.pow(2) if MASS_PENALTY_USE_SQUARED else dev.abs()
            mass_penalty_val = mass_penalty_lambda * mass_penalty_val
        else:
            mass_penalty_val = torch.zeros((), device=preds.device)
            mean_mass_per_sample = torch.tensor(float("nan"))

        loss = task_loss + mass_penalty_val
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        
        running_loss += loss.item()
        running_task_loss += task_loss.item()
        running_mass_penalty += float(mass_penalty_val.item())

        if step % eval_interval == 0:
            m = evaluate(model, eval_set)
            history["step"].append(step)
            history["train_loss"].append(running_loss / eval_interval)
            history["val_loss"].append(m["mse"])
            history["train_task_loss"].append(running_task_loss / eval_interval)
            history["train_mass_penalty"].append(running_mass_penalty / eval_interval)
            history["mass_per_sample"].append(m["total_attention_mass"])
            
            history["norm_ratio"].append(m["row_norm_1.0"] / (m["row_norm_0.1"] + 1e-9))
            history["raw_ratio"].append(m["row_ratio"])
            history["col_norm_ratio"].append(m["col_norm_1.0"] / (m["col_norm_0.1"] + 1e-9))
            history["col_raw_ratio"].append(m["col_ratio"])

            scales = model.qk_scales()
            history["qk_scale_mean"].append(float(np.mean(scales)) if scales else float("nan"))

            for key in MASS_METRIC_KEYS + GLOBAL_MASS_KEYS + FLOW_METRIC_KEYS:
                history[key].append(m[key])
            history["cross_noise_flow"].append(m["cross_noise_flow"])
            
            running_loss = 0.0
            running_task_loss = 0.0
            running_mass_penalty = 0.0

            if SAVE_CHECKPOINTS:
                save_training_artifact(
                    checkpoint_path, model, opt, history, tau1=tau1, tau2=tau2,
                    uot_max_iter=uot_max_iter, step=step, steps=steps,
                    eval_interval=eval_interval, seed=seed, running_loss=running_loss,
                    final=False, qk_norm=qk_norm, mass_penalty_lambda=mass_penalty_lambda
                )
            model.train()

    save_training_plot(history, tau1, tau2, plot_path)

    if SAVE_HISTORY:
        save_history_json(json_path, tau1, tau2, uot_max_iter, history)

    if SAVE_MODEL:
        save_training_artifact(
            model_path, model, opt, history, tau1=tau1, tau2=tau2,
            uot_max_iter=uot_max_iter, step=steps, steps=steps,
            eval_interval=eval_interval, seed=seed, running_loss=running_loss,
            final=True, qk_norm=qk_norm, mass_penalty_lambda=mass_penalty_lambda
        )

    return plot_path


def _run_one(args):
    tau1, tau2, plots_dir, data_dir, models_dir, checkpoints_dir, steps, eval_interval, seed, qk_norm, mass_penalty = args
    torch.set_num_threads(1)
    eval_set = make_eval_set(EVAL_BATCHES, EVAL_BATCH) # Fixed evaluation set
    return train_and_plot(tau1, tau2, eval_set, plots_dir, data_dir, models_dir, checkpoints_dir, steps=steps, eval_interval=eval_interval, seed=seed, qk_norm=qk_norm, mass_penalty=mass_penalty)

def main(workers: int = 1, out_path: str = "long_horizon_results", seed: int = 42, steps: int = 200000, eval_interval: int = EVAL_INTERVAL, qk_norm: bool = False, mass_penalty: bool = False):
    output_dir = Path(out_path)
    plots_dir = output_dir / "plots"
    data_dir = output_dir / "data"
    models_dir = output_dir / "models"
    checkpoints_dir = output_dir / "checkpoints"

    for d in (plots_dir, data_dir, models_dir, checkpoints_dir):
        d.mkdir(parents=True, exist_ok=True)
        
    combos = [(t1, t2) for t1 in GRID_TAU1 for t2 in GRID_TAU2]
    print(f"Device:  {DEVICE}")
    print(f"Grid:    {len(GRID_TAU1)} x {len(GRID_TAU2)} = {len(combos)} combinations")
    print(f"Workers: {workers}")

    t0 = time.time()

    if workers == 1:
        eval_set = make_eval_set(EVAL_BATCHES, EVAL_BATCH)
        for idx, (t1, t2) in enumerate(combos, 1):
            print(f"[{idx}/{len(combos)}] tau1={tau_label(t1)}, tau2={tau_label(t2)}")
            train_and_plot(t1, t2, eval_set, plots_dir, data_dir, models_dir, checkpoints_dir, steps=steps, eval_interval=eval_interval, seed=seed, qk_norm=qk_norm, mass_penalty=mass_penalty)
    else:
        args_list = [(t1, t2, plots_dir, data_dir, models_dir, checkpoints_dir, steps, eval_interval, seed, qk_norm, mass_penalty) for t1, t2 in combos]
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futures = {ex.submit(_run_one, c): c for c in args_list}
            for i, fut in enumerate(as_completed(futures), 1):
                # We added eval_interval, so there are 11 elements to unpack now
                t1, t2, _, _, _, _, _, _, _, _, _ = futures[fut] 
                try:
                    fut.result()
                    print(f"[{i}/{len(combos)}] done: tau1={tau_label(t1)}, tau2={tau_label(t2)}")
                except Exception as e:
                    print(f"[{i}/{len(combos)}] FAILED tau1={tau_label(t1)}, tau2={tau_label(t2)}: {e}")

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s. Results in {output_dir.resolve()}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=1,
                   help="Number of parallel worker processes (1 = sequential).")
    p.add_argument("--out_path", type=str, default="long_horizon_results",
                   help="Root directory for storing outputs.")
    p.add_argument("--seed", type=int, default=SEED,
                   help="Random seed for data generation and training.")
    p.add_argument("--steps", type=int, default=TRAIN_STEPS,
                   help="Total number of training steps.")
    p.add_argument("--eval_interval", type=int, default=EVAL_INTERVAL,
                   help="Number of training steps between evaluations.")
    p.add_argument("--qk_norm", action="store_true",
                   help="Enable QK normalisation.")
    p.add_argument("--mass_penalty", action="store_true",
                   help="Enable total mass penalty.")
    args = p.parse_args()
    
    main(workers=args.workers, out_path=args.out_path, seed=args.seed, steps=args.steps, eval_interval=args.eval_interval, qk_norm=args.qk_norm, mass_penalty=args.mass_penalty)
