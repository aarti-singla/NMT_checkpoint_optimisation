"""Experiment tracking: Weights & Biases (optional, never fatal) plus a local JSON copy of every run's settings."""
import json
import os
from importlib import import_module as _m

C = _m("13_config")

WB = None


def finish_run():
    """Close the current W&B run, if any."""
    global WB
    if WB is not None:
        try:
            WB.finish()
        except Exception:
            pass
    WB = None


def log_parameters(name, config, job_type="seed"):
    """Start a run and record its hyper-parameters (W&B if a key exists, and always a local JSON file)."""
    global WB
    finish_run()
    try:
        with open(os.path.join(C.WORK, f"run_config_{name}.json"), "w") as f:
            json.dump(config, f, indent=1, default=str)
    except Exception as e:
        print("[track] could not write the local config copy:", repr(e)[:100])
    if not C.USE_WANDB or (C.SMOKE and not os.environ.get("WANDB_API_KEY")):
        return
    try:
        import wandb
        key = os.environ.get("WANDB_API_KEY")
        if not key:
            try:
                from kaggle_secrets import UserSecretsClient
                key = UserSecretsClient().get_secret("WANDB_API_KEY")
            except Exception:
                key = None
        if not key:
            if not getattr(log_parameters, "warned", False):
                print("[wandb] no WANDB_API_KEY found: W&B logging disabled (Kaggle: Add-ons > Secrets > WANDB_API_KEY)")
                log_parameters.warned = True
            return
        wandb.login(key=key, relogin=True)
        WB = wandb.init(project=C.WANDB_PROJECT, entity=C.WANDB_ENTITY, group=C.LABEL, job_type=job_type, name=name,
                        config=config, reinit=True)
    except Exception as e:
        print("[wandb] disabled:", repr(e)[:150])
        WB = None


def log_metrics(d, step=None):
    """Log a dict of numbers (or W&B objects) to the current run."""
    if WB is not None:
        try:
            WB.log(d, step=step) if step is not None else WB.log(d)
        except Exception as e:
            print("[wandb] log failed:", repr(e)[:100])


def to_wandb_table(df):
    import wandb
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str)
    return wandb.Table(dataframe=df)


def compare_experiments(label, rep, figure_paths=()):
    """Log the cross-seed result tables (and figures) of one regime to the current run."""
    if WB is None:
        return
    import wandb
    log_metrics({f"{label}/all_methods": to_wandb_table(rep["agg"].reset_index()),
                 f"{label}/factorial": to_wandb_table(rep["fac"].reset_index())})
    for p in figure_paths:
        log_metrics({f"{label}/{os.path.basename(p)}": wandb.Image(p)})


def current_run():
    return WB
