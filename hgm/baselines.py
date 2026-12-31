import os, subprocess, sys
from hgm import paths as HP


def run(data, H=24, seed=1, threads=4):
    """PROCEED with the official OnlineTSF code. Our seed s uses OnlineTSF seed 2022 + s, the seeds of its own repeated runs."""
    T = HP.ONLINETSF; out = HP.proceed(data, H, seed)
    if os.path.exists(out): print(f"{data} H{H} seed {seed}: PROCEED predictions exist, skipped"); return True
    if not os.path.exists(f"{T}/run.py"): print("OnlineTSF is not set up: run  python main.py setup"); return False
    if os.environ.get("HGM_PROCEED_NO_TEST_ROWS") and "HGM_PROCEED_NO_TEST_ROWS" not in open(f"{T}/exp/exp_proceed.py").read():
        print("this copy of OnlineTSF lacks patch 0006: delete third_party/OnlineTSF and run  python main.py setup"); return False
    os.makedirs(f"{T}/logs/online", exist_ok=True); os.makedirs(f"{T}/preds", exist_ok=True)
    import torch
    pin = "True" if torch.cuda.is_available() else "False"
    base = [sys.executable, "-u", "run.py", "--dataset", data, "--border_type", "online", "--model", "RLinear",
            "--seq_len", "336", "--pred_len", str(H), "--itr", "1", "--des", f"seed{2022 + seed}"]
    jobs = [("pre", None, ["--only_test", "--pin_gpu", "False", "--reduce_bs", "False", "--save_opt", "--learning_rate", "0.003"]),
            ("Proceed", out,
             ["--batch_size", "16", "--tune_mode", "down_up", "--val_online_lr", "--diff_online_lr", "--pretrain", "--save_opt",
              "--online_method", "Proceed", "--bottleneck_dim", "32", "--concept_dim", "50", "--online_learning_rate", "0.00003",
              "--learning_rate", "0.003", "--lradj", "type3", "--pin_gpu", pin])]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), PYTHONUNBUFFERED="1", PROCEED_SEED=str(2022 + seed))
    alt = "_notestrows" if env.get("HGM_PROCEED_NO_TEST_ROWS") else ""
    for tag, pred, extra in jobs:
        e = dict(env, SAVE_PRED=pred) if pred else env
        with open(f"{T}/logs/online/RLinear_{data}_{H}_s{seed}_{tag}{alt}.log", "w") as f:
            subprocess.run(base + extra, cwd=T, env=e, stdout=f, stderr=subprocess.STDOUT)
    ok = os.path.exists(out)
    print(f"{data} H{H} seed {seed}: PROCEED predictions {'saved' if ok else 'MISSING (see ' + T + '/logs/online)'}")
    return ok


if __name__ == "__main__":
    run(sys.argv[1], *(int(x) for x in sys.argv[2:4]))
