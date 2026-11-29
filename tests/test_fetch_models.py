"""predictor/fetch_models.py puts the models where the runtime looks and builds only missing gold
tables; the OpenHands runner ships the chosen model folder and the gold tables it lists."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "predictor"))

import fetch_models


def fake_hub(tmp_path: Path) -> Path:
    """A local copy of the Hugging Face repo's layout."""
    hub = tmp_path / "hub"
    for name, tables in [("all", ["data/meta/swebench_verified.parquet"]),
                         ("openhands", ["data/meta/swebench_verified.parquet", "data/meta/swerebench_gold.parquet"])]:
        (hub / "runtime" / name).mkdir(parents=True)
        (hub / "runtime" / name / "meta.json").write_text(json.dumps({"gold_meta": tables, "kappa": 0.2}))
        (hub / "runtime" / name / "success.txt").write_text("model")
    (hub / "README.md").write_text("card")
    return hub


def test_download_puts_the_model_folders_where_the_runtime_looks(tmp_path, monkeypatch):
    import huggingface_hub

    hub = fake_hub(tmp_path)
    calls = []

    def snapshot_download(repo_id, repo_type, revision, local_dir, allow_patterns):
        calls.append((repo_id, repo_type, allow_patterns))
        for pattern in allow_patterns:
            src = hub / pattern.removesuffix("/*")
            shutil.copytree(src, Path(local_dir) / pattern.removesuffix("/*"), dirs_exist_ok=True)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    folders = fetch_models.download(["openhands"], "someone/shortstop-predictor", root=tmp_path / "data" / "predictor")
    assert folders == [tmp_path / "data" / "predictor" / "runtime" / "openhands"]
    assert (folders[0] / "success.txt").read_text() == "model"
    assert calls == [("someone/shortstop-predictor", "model", ["runtime/openhands/*"])]
    assert not (tmp_path / "data" / "predictor" / "runtime" / "all").exists()  # only what was asked for


def test_only_missing_gold_tables_are_built(tmp_path):
    hub = fake_hub(tmp_path)
    (tmp_path / "data" / "meta").mkdir(parents=True)
    (tmp_path / "data" / "meta" / "swebench_verified.parquet").write_text("already here")
    built = []
    builders = {t: (lambda path, t=t: (built.append(t), path.write_text("built"))) for t in fetch_models.BUILDERS}
    assert fetch_models.ensure_gold(hub / "runtime" / "openhands", tmp_path, builders) == ["data/meta/swerebench_gold.parquet"]
    assert built == ["data/meta/swerebench_gold.parquet"]
    assert (tmp_path / "data" / "meta" / "swebench_verified.parquet").read_text() == "already here"
    assert fetch_models.ensure_gold(hub / "runtime" / "all", tmp_path, builders) == []  # nothing left to build


def test_the_gold_recipes_are_the_tables_the_models_list():
    assert set(fetch_models.BUILDERS) == {"data/meta/swebench_verified.parquet", "data/meta/swerebench_gold.parquet"}


def load_runner():
    spec = importlib.util.spec_from_file_location("run_modal", ROOT / "openhands_plugin" / "swebench" / "run_modal.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # the module imports modal only inside its functions
    return module


def test_the_runner_ships_the_chosen_model_folder_and_its_gold_tables(tmp_path, monkeypatch):
    runner = load_runner()
    hub = fake_hub(tmp_path)
    monkeypatch.setattr(runner, "REPO", hub)
    with pytest.raises(SystemExit, match="gold tables missing"):
        runner.runtime_files("runtime/openhands")
    for table in ["data/meta/swebench_verified.parquet", "data/meta/swerebench_gold.parquet"]:
        (hub / table).parent.mkdir(parents=True, exist_ok=True)
        (hub / table).write_text("table")
    assert runner.runtime_files("runtime/openhands") == [
        "runtime/openhands", "data/meta/swebench_verified.parquet", "data/meta/swerebench_gold.parquet"]
    assert runner.runtime_files("runtime/all") == ["runtime/all", "data/meta/swebench_verified.parquet"]
    with pytest.raises(SystemExit, match="fetch_models"):
        runner.runtime_files("runtime/none")
    assert runner.RUNTIME == "data/predictor/runtime/all"  # the default is unchanged
