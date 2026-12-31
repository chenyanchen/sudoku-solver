"""Train the Digit CNN, the Grid CNN or the Cage CNN on a Colab GPU runtime created by the Colab CLI.

One command: create a runtime, clone HEAD (commits that are not on GitHub go
along as a git bundle, so nothing has to be pushed), pull training images from
the data lake (scripts/sync_data.py), train N random seeds, export each, download everything to
data/assets/runs/<tag>/ and stop the runtime (always, even on failure or
Ctrl-C, unless --keep). Then, on this machine, run the strict release gate on
each seed and import the runs into the local mlruns/. The gate stays off the
VM: a gate that hung there once took three trained models down with it.

The runtime is the CLI's own (`colab new`), never a browser notebook's. Colab takes
one back when nobody polls it (this machine asleep or offline), and sometimes
without a reason. So every ten minutes the state of the training is copied to
data/assets/runs/<tag>/state.tgz, and a lost runtime is replaced by a new one that
goes on from there; --resume <tag> does the same after this script has ended.

Needs:
    - Colab CLI (`uv tool install google-colab-cli`), authenticated.
    - HEAD committed, and its images and synthetic data pushed to the data lake.
    - HF_TOKEN from the environment, else from the macOS keychain (sync_data.py).
      It reaches the VM as an uploaded 0600 file, never as code: `colab exec`
      writes the code it runs (and `--env` values) to its local history log.

Usage:
    uv run python scripts/colab_train.py --version 5.6.2
    uv run python scripts/colab_train.py --version 5.6.2 --gpu L4 --seeds 3 --epochs 60
    uv run python scripts/colab_train.py --model grid-cnn --version 4.3.0
    uv run python scripts/colab_train.py --resume colab-20261230-081713-T4-digit-cnn-v7.2.0

Then release one run that passed the gate:
    uv run --extra ml python scripts/release_model.py {digit-cnn,grid-cnn} --version <YYYYMMDD.N> --run-id <id>
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.sync_data import hf_token  # noqa: E402

REPO_URL = "https://github.com/chenyanchen/sudoku-solver.git"
REMOTE_REPO = "/content/sudoku-solver"
REMOTE_OUT = "/content/out"
# Colab images ship torch with CUDA; these are the rest of the `ml` extra that
# training needs (ultralytics/optuna/lightning are not used by train_digit_cnn.py).
REMOTE_DEPS = "huggingface_hub>=1.0 timm mlflow onnx onnxslim onnxscript onnxruntime opencv-python-headless"
RC_SENTINEL = "__COLAB_TRAIN_RC__="
# Polling is what keeps the VM: with the Mac asleep, Colab took one back within
# 38 minutes. Until then a lost connection may return, so the VM is not stopped.
LOST_MIN = 45
SAVE_MIN = 10  # between copies of the training's state to this machine
RUNTIMES = 8  # at most, one after the other: some never start, some are taken back
REFUSED = ("Allocation refused", "Service Unavailable")  # no runtime to be had now: ask again, for hours if need be
REFUSED_MAX_H = 12
STATE = "state.tgz"
SYNTH_16 = "assets/synth_16x16"
SYNTH_CAGE = "assets/synth_cage_v2"  # scripts/synth_cage_cnn_data.py output
SOURCES = "assets/sources_v1"  # images from public datasets (data/sources/README.md)
SYNTH_GRID = "assets/synth_grid_v6"  # scripts/synth_grid_cnn_data.py output, under data/ and in the data lake


@dataclass(frozen=True)
class Kind:
    experiment: str
    train: str  # command; --version, --epochs, --patience, --val-ratio and --seed are appended
    export: str
    model_env: str  # what makes the gate read with the candidate
    release: str
    epochs: int
    patience: int
    val_ratio: float
    splits: tuple[str, ...]
    evaluate: str = "scripts/eval_recognition.py"  # what scores each seed on this machine


KINDS = {
    # At a val ratio of 0.2 nearly every gate failure was a held-out puzzle: the gate reads them too.
    # It learns from real 9x9 grids, and the letters from synthetic 16x16 ones (scripts/synth_16x16_grids.py).
    "digit-cnn": Kind("sudoku-digit-cnn",
                      f"scripts/train_digit_cnn.py --extra data/{SYNTH_16}/labels.json data/{SYNTH_16}/corners.csv"
                      " --source lexski-train --arch grid_gray_32-p-64-64-p-128-128-p-256-256",
                      "scripts/export_digit_cnn_onnx.py", "DIGIT_CNN_MODEL_PATH", "digit-cnn", 60, 60, 0.05,
                      ("train", SYNTH_16, SOURCES)),
    "grid-cnn": Kind("sudoku-grid-cnn",
                       f"scripts/train_grid_cnn.py --arch tiny_32-64-128-256_ctx --input-size 384 --synth data/{SYNTH_GRID} --source lexski-train",
                       "scripts/export_grid_cnn_onnx.py", "GRID_CNN_MODEL_PATH", "grid-cnn", 80, 80, 0.1,
                       ("train", SYNTH_GRID, SOURCES)),
    "cage-cnn": Kind("sudoku-cage-cnn", f"scripts/train_cage_cnn.py --synth data/{SYNTH_CAGE} --source lexski-train --workers 3",
                     "scripts/export_cage_cnn_onnx.py", "CAGE_CNN_MODEL_PATH", "cage-cnn", 40, 40, 0.1,
                     ("train", SYNTH_CAGE, SOURCES), "scripts/eval_cage_cnn.py"),
}


def log(msg: str) -> None:
    print(f"[colab_train] {msg}", flush=True)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout.strip()


def colab_bin() -> str:
    found = shutil.which("colab") or str(Path.home() / ".local/bin/colab")
    if not Path(found).exists():
        raise SystemExit("Colab CLI not found: uv tool install google-colab-cli")
    return found


def wait_online() -> None:
    while True:
        try:
            socket.create_connection(("colab.research.google.com", 443), timeout=10).close()
            return
        except OSError:
            time.sleep(30)


class Runtime:
    """A Colab CLI session; `sh` runs bash on the VM and fails on a nonzero exit."""

    def __init__(self, name: str, gpu: str, high_mem: bool):
        self.colab = colab_bin()
        self.high_mem = high_mem
        self.name = name
        self.gpu = gpu

    def cli(
        self, *args: str, stdin: str | None = None, check: bool = True, timeout: float | None = None
    ) -> subprocess.CompletedProcess:
        try:
            proc = subprocess.run([self.colab, *args], input=stdin, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"colab {args[0]} timed out after {timeout:.0f}s") from None
        if check and proc.returncode != 0:
            raise RuntimeError(f"colab {args[0]} failed ({proc.returncode}): {proc.stdout[-2000:]}{proc.stderr[-2000:]}")
        return proc

    def create(self) -> None:
        log(f"creating runtime {self.name} ({self.gpu})")
        accel = [] if self.gpu.upper() == "CPU" else ["--gpu", self.gpu]
        since = time.time()
        while True:
            try:
                self.cli("new", "-s", self.name, *accel, *(["--high-mem"] if self.high_mem else []), timeout=300)
                break
            except RuntimeError as e:
                if not any(reason in str(e) for reason in REFUSED) or time.time() - since > REFUSED_MAX_H * 3600:
                    raise
                log(f"{datetime.now():%H:%M} no runtime to be had, asking again in 3 min")
                time.sleep(180)
                wait_online()
        # Colab CLI 0.8.0: the first exec on a fresh runtime can hang forever when
        # its kernel start times out and retries (the retry's websocket is never
        # read). Warm the kernel with short, watched execs until one returns.
        for attempt in range(1, 6):
            try:
                self.cli("exec", "-s", self.name, "--timeout", "0", stdin="print(1)", timeout=90)
                return
            except RuntimeError as e:
                log(f"warm-up exec {attempt}/5: {e}")
        raise RuntimeError("runtime never answered an exec")

    def stop(self) -> None:
        log(f"stopping runtime {self.name}")
        try:
            self.cli("stop", "-s", self.name, check=False, timeout=120)
        except RuntimeError as e:
            log(f"stop failed: {e}; check `colab sessions` and stop it by hand")

    def sh_again(self, script: str, *, tries: int = 3, **options) -> str:
        """sh() for what may run twice: with Colab CLI 0.8.0 an exec can hang, or its reply get lost."""
        for attempt in range(1, tries):
            try:
                return self.sh(script, **options)
            except RuntimeError as e:
                log(f"try {attempt}/{tries}: {str(e)[-200:].strip()}")
        return self.sh(script, **options)

    def sh(self, script: str, *, quiet: bool = False, timeout: float = 1800) -> str:
        """Run a bash script in REMOTE_REPO (or /content before the clone).

        `colab exec` exits 0 even when the remote code raises, so the exit
        status comes back as a sentinel line.
        """
        code = (
            "import os, subprocess\n"
            f"cwd = {REMOTE_REPO!r} if os.path.isdir({REMOTE_REPO!r}) else '/content'\n"
            f"p = subprocess.run({script!r}, shell=True, executable='/bin/bash', cwd=cwd,"
            " stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
            "print(p.stdout[-20000:])\n"
            f"print({RC_SENTINEL!r} + str(p.returncode))\n"
        )
        proc = self.cli("exec", "-s", self.name, "--timeout", "0", stdin=code, timeout=timeout)
        out = proc.stdout
        match = re.search(re.escape(RC_SENTINEL) + r"(-?\d+)", out)
        body = out[: match.start()] if match else out
        if not match or match.group(1) != "0":
            raise RuntimeError(f"remote command failed (rc={match.group(1) if match else '?'}):\n{body[-4000:]}")
        # Drop the CLI's own chatter (update banners) so only the remote output shows.
        body = "\n".join(l for l in body.splitlines() if not l.startswith("[colab] "))
        if not quiet and body.strip():
            print(body.strip(), flush=True)
        return body

    def upload(self, local: Path, remote: str) -> None:
        self.cli("upload", "-s", self.name, str(local), remote, timeout=300)

    def download(self, remote: str, local: Path) -> None:
        self.cli("download", "-s", self.name, remote, str(local), timeout=900)


def bundle_unpushed(path: Path) -> bool:
    """Write the commits of HEAD that no branch on origin has to `path`; False if there are none."""
    if git("rev-list", "--count", "HEAD", "--not", "--remotes=origin") == "0":
        return False
    git("bundle", "create", "-q", str(path), "HEAD", "--not", "--remotes=origin")
    return True


def setup(rt: Runtime, sha: str, token: str, kind: Kind) -> None:
    log(f"cloning {sha[:7]} and installing deps")
    fetch = ""
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "head.bundle"
        if bundle_unpushed(bundle):
            log("sending the commits that are not on GitHub")
            rt.upload(bundle, "/content/head.bundle")
            fetch = " git fetch -q /content/head.bundle HEAD;"
    rt.sh(
        "set -e; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true; nproc;"
        f" git clone -q {REPO_URL} {REMOTE_REPO}; cd {REMOTE_REPO};{fetch} git checkout -q {sha};"
        f" pip -q install uv && uv pip install --system -q {REMOTE_DEPS}; git log --oneline -1",
        timeout=600,
    )
    with tempfile.NamedTemporaryFile("w", delete=False, prefix="hfenv-") as f:
        os.chmod(f.name, 0o600)
        f.write(f"export HF_TOKEN={shlex.quote(token)}\n")
    try:
        rt.upload(Path(f.name), "/root/.hfenv")
    finally:
        os.unlink(f.name)
    log("pulling training images from the data lake")
    rt.sh(
        "set -eo pipefail; chmod 600 /root/.hfenv; . /root/.hfenv;"
        + "".join(f" python scripts/sync_data.py pull --workers 16 --split {split} | tail -3;" for split in kind.splits)
        + " rm -f /root/.hfenv",
        timeout=900,
    )


def download_archive(rt: Runtime, remote: str, local: Path) -> None:
    """Replace `local` only by an archive that arrived whole."""
    part = local.with_suffix(".part")
    rt.download(remote, part)
    try:
        with tarfile.open(part) as tar:
            tar.getnames()
    except (OSError, EOFError, zlib.error, tarfile.TarError) as e:
        raise RuntimeError(f"{remote} did not arrive whole: {e}") from None
    part.replace(local)


def save_state(rt: Runtime, state: Path) -> None:
    """Copy to this machine what the seeds need to go on: their state files and MLflow runs."""
    rt.sh(
        f"tar -czf /content/{STATE} --exclude='*.new' -C /content state -C {REMOTE_REPO} mlruns"
        " || [ $? -eq 1 ]",  # 1: a file grew meanwhile
        quiet=True, timeout=180,
    )
    download_archive(rt, f"/content/{STATE}", state)


def restore_state(rt: Runtime, state: Path) -> None:
    log(f"going on from the state of {datetime.fromtimestamp(state.stat().st_mtime):%H:%M}")
    rt.upload(state, f"/content/{STATE}")
    rt.sh_again(f"set -e; tar -xzf /content/{STATE} -C /content state; tar -xzf /content/{STATE} mlruns; ls -l /content/state",
                timeout=90)


def train(rt: Runtime, seeds: list[int], args: argparse.Namespace, kind: Kind, state: Path) -> None:
    runner = "\n".join([
        "#!/bin/bash",
        f"cd {REMOTE_REPO}",
        "mkdir -p /content/logs",
        "nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 > /content/logs/gpu.csv 2>&1 &",
        "GPUMON=$!",
        # Seeds starting at once would each create the experiment.
        f"python -c 'from scripts._tracking import use_repo_mlruns; use_repo_mlruns(\"{kind.experiment}\")'",
        "disown",  # so that `wait` waits for the seeds only
        "run_seed() {",
        "  local SEED=$1 T0=$(date +%s)",
        '  echo "START seed=$SEED $(date -u +%FT%TZ)" >> /content/logs/progress.txt',
        f"  PYTHONUNBUFFERED=1 python {kind.train}"
        f" --version {shlex.quote(args.version)} --epochs {args.epochs} --patience {args.patience}"
        f" --val-ratio {args.val_ratio} --seed $SEED --state /content/state/$SEED.pt{f' --arch {shlex.quote(args.arch)}' if args.arch else ''}"
        " > /content/logs/train_$SEED.log 2>&1",
        "  local RC=$?",
        '  echo "END seed=$SEED rc=$RC wall_s=$(( $(date +%s) - T0 )) $(date -u +%FT%TZ)" >> /content/logs/progress.txt',
        "}",
        f"for SEED in {' '.join(map(str, seeds))}; do",
        f"  while [ $(jobs -rp | wc -l) -ge {args.parallel} ]; do wait -n; done",
        "  run_seed $SEED &",
        "done",
        "wait",
        "kill $GPUMON",
        "echo ALLDONE >> /content/logs/progress.txt",
    ])
    log(f"training seeds {seeds} in the background on the VM")
    launch = (
        "[ -e /content/logs/train.sh ] && exit 0;"  # a retry: the exec got there, its reply did not
        f" set -e; mkdir -p /content/logs; cat > /content/logs/train.sh <<'SH'\n{runner}\nSH\n"
        "chmod +x /content/logs/train.sh;"
        " setsid nohup /content/logs/train.sh > /content/logs/train.out 2>&1 < /dev/null & sleep 2"
    )
    rt.sh_again(launch, quiet=True, timeout=90)
    seen: set[str] = set()
    last_seen = last_saved = time.time()
    while True:
        time.sleep(args.poll)
        try:
            status = rt.sh(
                "cat /content/logs/progress.txt;"
                " for f in /content/logs/train_*.log; do"
                ' grep -E "^epoch=" "$f" 2>/dev/null | tail -1 | cut -c1-240; done; true',
                quiet=True,
                timeout=180,
            )
            last_seen = time.time()
        except RuntimeError as e:
            lost = (time.time() - last_seen) / 60
            log(f"no answer for {lost:.0f} min: {str(e)[-200:].strip()}")
            if lost > LOST_MIN or "not found" in str(e):
                raise
            wait_online()
            continue
        for line in status.splitlines():
            line = line.strip()
            if line.startswith(("START", "END")) and line not in seen:
                seen.add(line)
                log(line)
        epoch = [l for l in status.splitlines() if l.startswith("epoch=")]
        for line in epoch:
            print(f"    {line}", flush=True)
        if "ALLDONE" in status:
            break
        if time.time() - last_saved > SAVE_MIN * 60:
            try:
                save_state(rt, state)
                last_saved = time.time()
            except RuntimeError as e:
                log(f"state not copied: {str(e)[-200:].strip()}")


def export(rt: Runtime, seeds: list[int], kind: Kind) -> None:
    log("exporting ONNX")
    rt.sh_again(
        f"mkdir -p {REMOTE_OUT}; for SEED in {' '.join(map(str, seeds))}; do"
        " RUN=$(grep -lx \"$SEED\" mlruns/*/*/params/seed | head -1 | cut -d/ -f1-3);"
        ' [ -z "$RUN" ] && { echo "seed $SEED: no run"; continue; };'
        " CK=$(ls $RUN/artifacts/*.pt | head -1);"
        f' python {kind.export} --checkpoint "$CK" --output {REMOTE_OUT}/seed$SEED.onnx > /dev/null 2>&1'
        ' || echo "seed $SEED: export failed";'
        f" done; cp /content/logs/* {REMOTE_OUT}/;"
        f" tar -czf /content/colab_out.tgz -C /content out -C {REMOTE_REPO} mlruns",
        timeout=600,
    )


def gate(out_dir: Path, seeds: list[int], kind: Kind) -> None:
    """The strict release gate on every exported seed, all at once."""
    log("running the strict release gate on each seed")
    running = {}
    released = REPO_ROOT / "models" / "releases" / "sudoku_digit_cnn.onnx"
    for seed in seeds:
        model = out_dir / f"seed{seed}.onnx"
        if model.exists():
            with (out_dir / f"seed{seed}_gate.log").open("w") as f:
                options = (["--model", str(model)] if kind.release == "cage-cnn" else
                           ["--strict", "--digit-cnn", str(released if kind.release == "grid-cnn" else model)])
                running[seed] = subprocess.Popen(
                    [sys.executable, kind.evaluate, *options, "--output-json", str(out_dir / f"seed{seed}_gate.json")],
                    cwd=REPO_ROOT, env={**os.environ, "DIGIT_CNN_MODEL_PATH": str(released), kind.model_env: str(model)},
                    stdout=f, stderr=subprocess.STDOUT,
                )
    for seed, process in running.items():
        log(f"seed {seed}: gate rc={process.wait()}")


def import_runs(src_mlruns: Path, experiment: str) -> dict[str, Path]:
    """Copy the VM's runs into the local experiment of the same name; return seed -> run dir."""
    local = REPO_ROOT / "mlruns"
    local_exp = None
    for meta in local.glob("*/meta.yaml"):
        if re.search(rf"^name: {re.escape(experiment)}$", meta.read_text(), re.M):
            local_exp = meta.parent.name
    runs: dict[str, Path] = {}
    for exp_meta in src_mlruns.glob("*/meta.yaml"):
        if not re.search(rf"^name: {re.escape(experiment)}$", exp_meta.read_text(), re.M):
            continue
        remote_exp = exp_meta.parent.name
        target_exp = local_exp or remote_exp
        if local_exp is None:
            shutil.copytree(exp_meta.parent, local / remote_exp, dirs_exist_ok=True)
        for run in exp_meta.parent.iterdir():
            if not (run / "meta.yaml").exists():
                continue
            dest = local / target_exp / run.name
            if not dest.exists():
                shutil.copytree(run, dest)
                meta = dest / "meta.yaml"
                meta.write_text(meta.read_text().replace(remote_exp, target_exp))
                (dest / "tags").mkdir(exist_ok=True)
                (dest / "tags" / "training_host").write_text("colab")
            runs[(dest / "params" / "seed").read_text().strip()] = dest
    return runs


def metric_series(run: Path, name: str) -> list[float]:
    path = run / "metrics" / name
    return [float(line.split()[1]) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def report(out_dir: Path, runs: dict[str, Path], seeds: list[int], kind: Kind) -> None:
    progress = (out_dir / "progress.txt").read_text() if (out_dir / "progress.txt").exists() else ""
    wall = dict(re.findall(r"END seed=(\d+) rc=\d+ wall_s=(\d+)", progress))
    print()
    print(f"{'seed':>7} {'run_id':32} {'epochs':>6} {'best':>9} {'epoch_s':>7} {'wall_s':>6}  gate (images read exactly / digits in blanks / missed givens)")
    for seed in map(str, seeds):
        run = runs.get(seed)
        gate_path = out_dir / f"seed{seed}_gate.json"
        result = "no result"
        if gate_path.exists():
            scores = json.loads(gate_path.read_text())
            g = scores["aggregate"]
            ok = g.get("grid_exact") == g.get("images")
            result = scores.get("summary") or (f"{'PASS' if ok else 'FAIL'} {g['grid_exact']}/{g['images']}"
                      f" fp {g['false_positive_blank']} miss {g['givens_total'] - g['givens_hit']}")
        if run is None:
            print(f"{seed:>7} {'(no run)':32} {'':>6} {'':>9} {'':>7} {wall.get(seed, ''):>6}  {result}")
            continue
        score = metric_series(run, "score")
        epoch_s = metric_series(run, "epoch_duration_sec")
        median = sorted(epoch_s)[len(epoch_s) // 2] if epoch_s else 0.0
        print(f"{seed:>7} {run.name:32} {len(score):>6} {max(score, default=0):>9.6f} {median:>7.1f}"
              f" {wall.get(seed, ''):>6}  {result}")
    print()
    print("Release a run that passed (pick without looking at the test set):")
    print(f"  uv run --extra ml python scripts/release_model.py {kind.release} --version <YYYYMMDD.N> --run-id <run_id>")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a model on a Colab runtime created by the Colab CLI.")
    parser.add_argument("--model", choices=KINDS, default="digit-cnn")
    parser.add_argument("--version", help="Training version MAJOR.MINOR.PATCH")
    parser.add_argument("--resume", metavar="TAG", help="Go on with this unfinished run of data/assets/runs/, as it was started")
    parser.add_argument("--gpu", default="T4", help="T4, L4, G4, H100, A100, or CPU (default T4)")
    parser.add_argument("--seeds", type=int, default=3, help="Number of random seeds (default 3)")
    parser.add_argument("--high-mem", action=argparse.BooleanOptionalAction, default=True,
                        help="8 vCPUs and 50 GB: loading the images is the bottleneck, and two Grid CNN seeds"
                        " do not fit in the 12 GB of a standard T4 VM (2 vCPUs)")
    parser.add_argument("--parallel", type=int, default=3,
                        help="Seeds trained at once; use 1 or 2 with --no-high-mem")
    parser.add_argument("--epochs", type=int, help="Default: 60 (digit-cnn), 80 (grid-cnn), 40 (cage-cnn)")
    parser.add_argument("--patience", type=int, help="Default: as many as --epochs' default")
    parser.add_argument("--val-ratio", type=float,
                        help="Puzzles held out to pick the checkpoint. Default: 0.05 (digit-cnn), 0.1 (the others)")
    parser.add_argument("--arch", help="Another architecture than the training script's default (see backend/cv/*_cnn_arch.py)")
    parser.add_argument("--poll", type=int, default=120, help="Seconds between progress polls")
    parser.add_argument("--keep", action="store_true", help="Leave the runtime running (it keeps billing)")
    args = parser.parse_args()
    runs_dir = REPO_ROOT / "data" / "assets" / "runs"
    if args.resume:
        vars(args).update(json.loads((runs_dir / args.resume / "run.json").read_text()))
    elif not args.version:
        parser.error("--version is required")
    kind = KINDS[args.model]
    for name in ("epochs", "patience", "val_ratio"):
        if getattr(args, name) is None:
            setattr(args, name, getattr(kind, name))

    if Path.cwd().resolve() != REPO_ROOT:
        raise SystemExit(f"Run from the repo root ({REPO_ROOT}).")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Uncommitted changes: the VM trains HEAD, so commit first.")
    if sys.platform == "darwin":
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    git("fetch", "-q", "origin")
    token = hf_token()
    if args.resume:
        tag, sha, seeds = args.resume, args.sha, args.random_seeds
    else:
        sha = git("rev-parse", "HEAD")
        seeds = random.SystemRandom().sample(range(10**6), args.seeds)
        tag = datetime.now(UTC).strftime(f"colab-%Y%m%d-%H%M%S-{args.gpu}-{args.model}-v{args.version}")
    out_dir = runs_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run.json").write_text(json.dumps({"sha": sha, "random_seeds": seeds} | {
        name: getattr(args, name) for name in ("model", "version", "epochs", "patience", "val_ratio", "arch")}))
    log(f"seeds {seeds}; artifacts -> {out_dir.relative_to(REPO_ROOT)}")

    archive, state = out_dir / "colab_out.tgz", out_dir / STATE
    started = time.time()
    for number in range(1, RUNTIMES + 1):
        rt = Runtime(f"train-{datetime.now(UTC):%m%d%H%M%S}", args.gpu, args.high_mem)
        try:
            rt.create()
            setup(rt, sha, token, kind)
            if state.exists():
                restore_state(rt, state)
            train(rt, seeds, args, kind, state)
            export(rt, seeds, kind)
            download_archive(rt, "/content/colab_out.tgz", archive)
            break
        except RuntimeError as e:
            log(f"runtime {number}/{RUNTIMES} failed: {str(e)[-500:].strip()}")
            if number == RUNTIMES:
                raise
        finally:
            if args.keep:
                log(f"--keep: runtime {rt.name} is still running; stop it with: colab stop -s {rt.name}")
            else:
                rt.stop()
            log(f"{(time.time() - started) / 60:.1f} min since the start")
        time.sleep(120)
        wait_online()

    with tarfile.open(archive) as tar:
        tar.extractall(out_dir, filter="data")
    for item in (out_dir / "out").iterdir():
        item.replace(out_dir / item.name)
    (out_dir / "out").rmdir()
    state.unlink(missing_ok=True)
    runs = import_runs(out_dir / "mlruns", kind.experiment)
    gate(out_dir, seeds, kind)
    report(out_dir, runs, seeds, kind)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
