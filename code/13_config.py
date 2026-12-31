"""Central settings: hyper-parameters, paths, run mode, device and the time budget.

Everything is read from environment variables once, when this module is first imported,
so main.py sets the variables (from its command line options) before importing anything else.
"""
import glob
import hashlib
import os
import time

import torch

T_START = time.time()                                   # wall-clock start (for the time budget)
SMOKE = os.environ.get("SMOKE", "0") == "1"             # SMOKE=1: tiny model and synthetic data, runs on a CPU in about a minute

PAD, UNK, BOS, EOS = 0, 1, 2, 3
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEV.type == "cuda"

SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",") if x.strip() != ""]

CFG = dict(
    steps=30000, K=30, bank_every=700, snap_every=50, warmup=4000, lr=5e-4, batch=128,
    d_model=512, heads=4, ff=1024, layers=6, dropout=0.3, ls=0.1, wd=1e-4, clip=1.0, ema_decay=0.999,
    # "const" | "cool" (constant, then linear cooldown from step tcool) | "cos" (cosine decay) | "sf" (Schedule-Free AdamW)
    sched=os.environ.get("SCHED", "const"), tcool=24000,
    ema_extra=[float(x) for x in os.environ.get("EMA_EXTRA", "0.9995,0.9999").split(",") if x.strip() != ""],
    vocab=10000, train_pairs=200000, maxlen=100,
    kmax=8, guard_n=300, probe_n=128, eps_guard=0.002, beta=3.0, gamma=3.0, kappa=0.5, mu=0.3,
    n_boot=1000, beam=5, decode_bs=64, eval_bs=200,
    n_marg=70,                       # random (S, k) draws per |S| in {2, 4, 8}
    opt_steps=40, fisher_batches=16, fisher_delta=0.1,
    auto_bleu_top=4,                 # extra BLEU decodes: best non-baseline methods by dev loss
)
BLEU_METHODS = ["final", "ema", "topk|uni", "topk|q", "soup|uni", "topk|sm", "paper|qt",
                "topk|qd:ens", "div_ens_l1|uni", "div_syn_l1|uni", "traj_vel|uni", "topk|opt", "topk|fisher"]
BLEU_METHODS += [f"ema{d}" for d in CFG["ema_extra"]]
SWEEP = os.environ.get("SWEEP", "1") == "1"
SWEEP_BLEU = ["win4|uni", "win16|uni", "win16|lin", "win30|lin", "win30|exp0.9", "win30|exp0.8", "off8|uni", "off16|uni", "pow4|bank", "pow16|bank"]
if SWEEP:
    BLEU_METHODS += SWEEP_BLEU
SHORT_SELECTORS = ["topk", "qguard", "div_ens_l1", "div_syn_l1", "div_kl_l1", "div_func_l1", "div_err_l1", "traj_vel", "paper"]

RUN_TAG = os.environ.get("RUN_TAG", "")                 # label for a different regime; keeps its outputs and banks separate
LOWRES = os.environ.get("LOWRES", "1") == "1"           # 1 = small-data regime (40k pairs, 15k steps)
DO_BLEU = os.environ.get("DO_BLEU", "0") == "1"         # beam-decode BLEU / chrF for the shortlist
if LOWRES and not RUN_TAG:
    RUN_TAG = "lowres"
if CFG["sched"] != "const" and not RUN_TAG:
    RUN_TAG = CFG["sched"]
LABEL = RUN_TAG or "full"
ENS_BLEU_SEEDS = [int(x) for x in os.environ.get("ENS_BLEU_SEEDS", "0,1,2" if LOWRES else "0").split(",") if x.strip() != ""]

USE_WANDB = os.environ.get("USE_WANDB", "1") == "1"
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "checkpoint-diversity-nmt")
WANDB_ENTITY = os.environ.get("WANDB_ENTITY") or None

BUDGET_S = float(os.environ.get("BUDGET_H", "10.0")) * 3600     # no new seed starts unless it can finish
HARD_S = float(os.environ.get("HARD_H", "11.2")) * 3600         # hard stop
REPORT_RESERVE = 1500                                           # seconds kept free for the report at the end
OPT_TIME = {}                                                   # seconds spent in the optional ensemble BLEU stage, per seed

if LOWRES:
    CFG.update(train_pairs=40000, steps=15000, bank_every=350)
elif CFG["sched"] == "cos":
    CFG.update(bank_every=600)                                  # cosine bank: steps 12,600 ... 30,000 every 600

if SMOKE:
    SEEDS = [int(x) for x in os.environ.get("SMOKE_SEEDS", "0,1").split(",")]
    CFG.update(steps=300, bank_every=10, snap_every=10, warmup=30, batch=32, d_model=32, heads=2, ff=64, layers=2,
               dropout=0.1, vocab=64, kmax=8, guard_n=40, probe_n=16, n_boot=50, decode_bs=32, eval_bs=64,
               n_marg=8, opt_steps=5, fisher_batches=3, auto_bleu_top=1, maxlen=30)

IN_KAGGLE = os.path.exists("/kaggle/working")
WORK = os.environ.get("WORK") or (("/kaggle/working/nmt_diversity" if IN_KAGGLE else "./work") + (f"_{RUN_TAG}" if RUN_TAG else ""))
BANKROOT = os.environ.get("BANKROOT") or (
    ("/kaggle/temp/banks" if os.path.exists("/kaggle/temp") else ("/tmp/banks" if IN_KAGGLE else os.path.join(WORK, "banks")))
    + (f"_{RUN_TAG}" if RUN_TAG else ""))
# MODE: "both" = train then analyse; "train" = only train and keep the bank; "analyse" = read banks from attached
# outputs; "report" = no GPU, only reads finished results and makes the figures and summary.
MODE = os.environ.get("MODE", "both")
BUCKET = os.environ.get("BUCKET", "0") == "1"                   # group similar-length sentences in a batch (faster, changes batching)
if IN_KAGGLE and not os.environ.get("BANKROOT") and MODE == "train":
    BANKROOT = "/kaggle/working/banks" + (f"_{RUN_TAG}" if RUN_TAG else "")
os.makedirs(WORK, exist_ok=True)
try:
    os.makedirs(BANKROOT, exist_ok=True)
except Exception:
    pass


def bank_dir(seed):
    """Folder of the checkpoint bank of one seed (also looks in attached Kaggle inputs)."""
    p = os.path.join(BANKROOT, f"seed{seed}")
    if os.path.exists(os.path.join(p, "done.flag")):
        return p
    hits = glob.glob(f"/kaggle/input/**/seed{seed}/done.flag", recursive=True)
    return os.path.dirname(sorted(hits)[0]) if hits else p


def spm_md5():
    """Fingerprint of the tokenizer, stored with each bank so a mismatch is caught at analysis time."""
    p = os.path.join(WORK, "bpe.model")
    return hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else "synthetic"


def describe():
    return (f"device {DEV} | work {WORK} | banks {BANKROOT} | mode {MODE} | bucket {BUCKET} | label {LABEL} "
            f"| ens-BLEU seeds {ENS_BLEU_SEEDS} | smoke {SMOKE}")
