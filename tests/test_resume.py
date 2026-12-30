"""Training that was cut off goes on from its state file (scripts/_resume.py)."""

import random
import tarfile

import pytest

torch = pytest.importorskip("torch")

from scripts._resume import Progress  # noqa: E402


def parts():
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    return {"model": model, "optimizer": optimizer,
            "scheduler": torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.1, total_steps=10)}


def step(p, x):
    p["optimizer"].zero_grad()
    p["model"](x).square().sum().backward()
    p["optimizer"].step()
    p["scheduler"].step()


def test_goes_on_as_if_never_stopped(tmp_path):
    x, state = torch.ones(4, 3), tmp_path / "state" / "7.pt"
    first = parts()
    for _ in range(4):
        step(first, x)
    Progress(state, 7, **first).save(2, "run", best_score=0.5)

    second = parts()
    progress = Progress(state, 7, **second)
    assert (progress.epoch, progress.run_id, progress.kept) == (2, "run", {"best_score": 0.5})
    for _ in range(3):
        step(first, x)
        step(second, x)
    assert torch.equal(first["model"].weight, second["model"].weight)
    assert first["scheduler"].get_last_lr() == second["scheduler"].get_last_lr()
    assert [f.name for f in state.parent.iterdir()] == ["7.pt"]


def test_starts_anew_without_a_state_and_draws_other_images_after_it(tmp_path):
    assert Progress(None, 7, **parts()).epoch == 0
    state = tmp_path / "7.pt"
    assert Progress(state, 7, **parts()).run_id is None
    drawn = []
    for epoch in (3, 3, 4):
        Progress(None, 7, **parts())
        fresh = Progress(state, 7, **parts())
        fresh.save(epoch, "run")
        Progress(state, 7, **parts())
        drawn.append((random.random(), float(torch.rand(()))))
    assert drawn[0] == drawn[1] != drawn[2]


def test_state_of_a_runtime_replaces_the_last_only_when_it_arrived_whole(tmp_path):
    from scripts import colab_train

    class FakeRuntime:
        whole = True

        def sh(self, script, **_):
            assert "state" in script and "mlruns" in script

        def download(self, remote, local):
            source = tmp_path / "x.pt"
            source.write_bytes(random.randbytes(5000))
            with tarfile.open(local, "w:gz") as tar:
                tar.add(source, "state/7.pt")
            if not self.whole:
                local.write_bytes(local.read_bytes()[:2000])

    rt, state = FakeRuntime(), tmp_path / "state.tgz"
    colab_train.save_state(rt, state)
    kept = state.read_bytes()
    rt.whole = False
    with pytest.raises(RuntimeError, match="whole"):
        colab_train.save_state(rt, state)
    assert state.read_bytes() == kept


def test_asks_again_while_colab_refuses_a_runtime(monkeypatch):
    from scripts import colab_train

    answers = ["Allocation refused (precondition failed)", "503 Service Unavailable", None]
    asked = []

    def cli(self, *args, **_):
        asked.append(args[0])
        if args[0] == "new" and (answer := answers.pop(0)):
            raise RuntimeError(answer)

    monkeypatch.setattr(colab_train.Runtime, "cli", cli)
    monkeypatch.setattr(colab_train, "colab_bin", lambda: "colab")
    monkeypatch.setattr(colab_train, "wait_online", lambda: None)
    monkeypatch.setattr(colab_train.time, "sleep", lambda s: None)
    colab_train.Runtime("t", "T4", True).create()
    assert asked == ["new", "new", "new", "exec"]

    answers[:] = ["no such accelerator"]
    with pytest.raises(RuntimeError, match="accelerator"):
        colab_train.Runtime("t", "T4", True).create()


def test_a_hanging_exec_is_tried_again(monkeypatch):
    from scripts import colab_train

    monkeypatch.setattr(colab_train, "colab_bin", lambda: "colab")
    rt, answers = colab_train.Runtime("t", "T4", True), [RuntimeError("timed out"), "done"]

    def sh(script, **_):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(rt, "sh", sh)
    assert rt.sh_again("true", timeout=1) == "done"
    answers[:] = [RuntimeError("timed out")] * 3
    with pytest.raises(RuntimeError, match="timed out"):
        rt.sh_again("true", timeout=1)
    assert not answers
