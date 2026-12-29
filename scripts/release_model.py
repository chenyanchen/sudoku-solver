"""Release a trained model from MLflow to models/releases/.

Usage:
    uv run python scripts/release_model.py digit-cnn --run-id <id> --version <YYYYMMDD.N>
    uv run python scripts/release_model.py {grid-cnn,cage-cnn} --run-id <id> --version <YYYYMMDD.N>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from mlflow.entities import Run
from mlflow.tracking import MlflowClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._paths import GATE_LABELS  # noqa: E402
from scripts._provenance import git_state  # noqa: E402
from scripts._tracking import use_repo_mlruns  # noqa: E402

RELEASES_DIR = REPO_ROOT / "models" / "releases"


def _validate_release_version(value: str) -> str:
    if not value or not value.strip():
        raise argparse.ArgumentTypeError("release version must be non-empty")
    value = value.strip()
    if not all(ch.isdigit() or ch == "." for ch in value):
        raise argparse.ArgumentTypeError(
            "release version must use the unified numeric format YYYYMMDD.N"
        )
    parts = value.split(".")
    if len(parts) != 2 or len(parts[0]) != 8 or not all(part.isdigit() for part in parts):
        raise argparse.ArgumentTypeError(
            "release version must use the unified numeric format YYYYMMDD.N"
        )
    return value


def _replace_release(canonical: Path, artifact: Path) -> None:
    """Point the canonical symlink at artifact and delete the release it replaces (git history keeps it)."""
    old = canonical.resolve() if canonical.is_symlink() else None
    canonical.unlink(missing_ok=True)
    canonical.symlink_to(artifact.name)
    if old and old != artifact.resolve():
        for path in (old, old.with_name(old.name + ".data"), old.with_suffix(".meta.json")):
            path.unlink(missing_ok=True)


def _write_release_metadata(
    *,
    artifact_path: Path,
    model_type: str,
    model_version: str,
    run: Run,
    metric_name: str,
    metric_value: float,
    release_git: dict[str, str],
    extra: dict[str, object] | None = None,
) -> None:
    """Write a sidecar that explains the release without access to mlruns/."""
    tags = run.data.tags
    meta_path = artifact_path.with_suffix(".meta.json")
    # Preserve exporter metadata: class order, input size and training version.
    payload: dict[str, object] = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    payload.update({
        "model_type": model_type,
        "model_version": model_version,
        "source_run_id": run.info.run_id,
        "source_experiment_id": run.info.experiment_id,
        "source_metric_name": metric_name,
        "source_metric_value": metric_value,
        "source_git_commit": tags.get("git_commit"),
        "source_git_dirty": tags.get("git_dirty"),
        "source_git_diff_sha256": tags.get("git_diff_sha256"),
        "training_data_sha256": {
            key.removesuffix("_sha256"): value
            for key, value in tags.items()
            if key.endswith("_sha256") and key != "git_diff_sha256"
        },
        "training_params": dict(run.data.params),
        "release_git_commit": release_git.get("git_commit"),
        "release_git_dirty": release_git.get("git_dirty"),
        "released_at_utc": datetime.now(UTC).isoformat(),
    })
    if extra:
        payload.update(extra)
    artifact_path.with_suffix(".meta.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _gate(candidate: dict[str, str], tmpdir: Path) -> dict[str, object]:
    """Fail unless the web path reads every labeled image exactly, as the classic Sudoku it is, in Python and in the browser.

    So each image added to the labels is protected from then on. The test set
    stays out: deciding releases on it would tune the models to it.
    """
    env = {"DIGIT_CNN_MODEL_PATH": str(RELEASES_DIR / "sudoku_digit_cnn.onnx"), **os.environ, **candidate}
    result = tmpdir / "gate.json"
    subprocess.run([
        sys.executable, str(REPO_ROOT / "scripts" / "eval_recognition.py"), "--strict",
        "--digit-cnn", env["DIGIT_CNN_MODEL_PATH"], "--output-json", str(result),
    ], cwd=REPO_ROOT, check=True, env=env)
    # The site reads in the browser (recognizer/): it must read every gate image as Python does.
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "compare_recognizer.py")], cwd=REPO_ROOT, check=True, env=env)
    gate = json.loads(result.read_text())["aggregate"]
    return {
        "labels": [str(labels.relative_to(REPO_ROOT)) for labels in GATE_LABELS],
        **{key: gate[key] for key in ("grid_exact", "false_positive_blank")},
        "total": gate["images"],
    }


def _release(
    name: str, run: Run, release_version: str, release_git: dict[str, str], metric_name: str, metric_value: float,
    extra: Callable[[MlflowClient, Path, Path], dict[str, object]] = lambda client, model, tmpdir: {},
) -> int:
    """Export the checkpoint of `run` as models/releases/sudoku_<name>_<version>.onnx, and make it current if it passes the gate."""
    run_id = run.info.run_id
    print(f"{name} release")
    print(f"  Run ID:  {run_id}")
    print(f"  {metric_name}: {metric_value:.4f}")
    print(f"  Version: {release_version}")
    client = MlflowClient()
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        checkpoints = [a.path for a in client.list_artifacts(run_id) if a.path.endswith(".pt")]
        if not checkpoints:
            raise SystemExit(f"No .pt artifact found in run {run_id}")
        checkpoint = client.download_artifacts(run_id, checkpoints[0], tmp)
        output_path = RELEASES_DIR / f"sudoku_{name}_{release_version}.onnx"
        if output_path.exists():
            raise SystemExit(f"Release already exists: {output_path}")
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / f"export_{name}_onnx.py"),
             "--checkpoint", str(checkpoint), "--output", str(output_path)],
            cwd=str(REPO_ROOT),
        )
        if result.returncode != 0:
            raise SystemExit(f"ONNX export failed with code {result.returncode}")

        gate = _gate({f"{name.upper()}_MODEL_PATH": str(output_path)}, tmpdir)
        _write_release_metadata(
            artifact_path=output_path, model_type=name, model_version=release_version, run=run,
            metric_name=metric_name, metric_value=metric_value, release_git=release_git,
            extra={"training_version": run.data.params.get("version"), "release_gate": gate,
                   **extra(client, output_path, tmpdir)},
        )
        _replace_release(RELEASES_DIR / f"sudoku_{name}.onnx", output_path)
    print(f"  Output:  {output_path}")
    return 0


def release_digit_cnn(run_id: str, release_version: str, release_git: dict[str, str]) -> int:
    client = MlflowClient()
    score = max((metric.value for metric in client.get_metric_history(run_id, "score")), default=0.0)

    def val_images(client: MlflowClient, model: Path, tmpdir: Path) -> dict[str, object]:
        split = Path(client.download_artifacts(run_id, "split.json", str(tmpdir)))
        return {"val_images": json.loads(split.read_text())["val"]}

    return _release("digit_cnn", client.get_run(run_id), release_version, release_git, "score", score, val_images)


def release_grid_cnn(run_id: str, release_version: str, release_git: dict[str, str]) -> int:
    run = MlflowClient().get_run(run_id)
    return _release("grid_cnn", run, release_version, release_git, "warp_iou", run.data.metrics.get("warp_iou", 0.0))


def release_cage_cnn(run_id: str, release_version: str, release_git: dict[str, str]) -> int:
    run = MlflowClient().get_run(run_id)

    def variants(client: MlflowClient, model: Path, tmpdir: Path) -> dict[str, object]:
        """How it reads real variants. They are too few for a gate: the labeled images show no cages, and it must see none."""
        result = tmpdir / "variants.json"
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "eval_cage_cnn.py"), "--model", str(model),
                        "--output-json", str(result)], cwd=REPO_ROOT, check=True)
        return {"variants": json.loads(result.read_text())["aggregate"]}

    return _release("cage_cnn", run, release_version, release_git, "best_score", run.data.metrics.get("best_score", 0.0), variants)


def main() -> int:
    parser = argparse.ArgumentParser(description="Release model from MLflow")
    parser.add_argument("model", choices=["digit-cnn", "grid-cnn", "cage-cnn"], help="Model type to release")
    parser.add_argument(
        "--version",
        required=True,
        type=_validate_release_version,
        help="Unified release version in YYYYMMDD.N format",
    )
    parser.add_argument("--run-id", required=True, help="MLflow run ID to release")
    parser.add_argument(
        "--allow-dirty", action="store_true",
        help="Release with uncommitted changes (the gate then ran on uncommitted code)",
    )
    args = parser.parse_args()

    use_repo_mlruns()
    release_git, _ = git_state(args.allow_dirty)
    release = {"digit-cnn": release_digit_cnn, "grid-cnn": release_grid_cnn, "cage-cnn": release_cage_cnn}[args.model]
    return release(args.run_id, args.version, release_git)


if __name__ == "__main__":
    raise SystemExit(main())
