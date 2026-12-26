"""The scripts of ``scenarios/``, read without running them, and the ids that keep training and test apart."""

import ast
import importlib
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
SCRIPTS = sorted((ROOT / "scenarios").glob("*.py"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scenarios" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.stem)
def test_script_is_documented_and_its_library_imports_exist(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert ast.get_docstring(tree)
    # worker processes import the script again: its work must wait behind the guard
    assert any(isinstance(node, ast.If) and "__main__" in ast.unparse(node.test) for node in tree.body)
    # imports inside functions too, which only fail once the job runs
    imports = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module.split(".")[0] == "geneticwing"]
    for node in sorted(imports, key=lambda n: n.module == "geneticwing.nmpc"):
        if node.module == "geneticwing.nmpc":  # checked last: it needs CasADi, an optional extra
            pytest.importorskip("casadi")
        module = importlib.import_module(node.module)
        missing = [a.name for a in node.names if not hasattr(module, a.name)]
        assert not missing, f"line {node.lineno}: {node.module} has no {missing}"


def test_dataset_split_shares_no_instance(tmp_path, monkeypatch):
    """The command of the script's documentation: 600 training situations, then 80 test ones."""
    dataset = _load("phase3_dataset")
    np.save(tmp_path / "theta.npy", np.zeros(3))
    calls = []
    monkeypatch.setattr(dataset, "generate", lambda instances, splits, *rest: calls.append((instances, splits)))
    argv = ["phase3_dataset.py", "--train", "600", "--test", "80"]
    monkeypatch.setattr(sys, "argv", [*argv, "--theta", str(tmp_path / "theta.npy"), "--out", str(tmp_path)])
    dataset.main()
    ((instances, splits),) = calls
    train, test = ({i for i, s in zip(instances, splits) if s == split} for split in ("train", "test"))
    assert len(instances) == len(splits) == 680
    assert train == set(range(600)) and test == set(range(600, 680))


def test_cluster_ids_keep_the_test_set_apart():
    """slurm/config.sh: training shards, test situations and the law's tuning situations are three disjoint sets."""
    text = (ROOT / "slurm" / "config.sh").read_text(encoding="utf-8")
    c = {k: int(v) for k, v in re.findall(r"^([A-Z_]+)=(\d+)\b", text, flags=re.MULTILINE)}
    train = set(range(c["TRAIN_FIRST"], c["TRAIN_FIRST"] + c["N_SHARDS"] * c["SHARD_SIZE"]))
    test = set(range(c["TEST_FIRST"], c["TEST_FIRST"] + c["TEST_COUNT"]))
    law = set(_load("phase3_dataset").LAW_TRAINING)
    assert train and test and law
    assert not train & test and not train & law and not test & law
    # DAgger flies tasks WEATHER_COLLECT_FIRST.. of each day, the test tasks 0 .. WEATHER_TEST_TASKS - 1
    assert c["WEATHER_COLLECT_FIRST"] >= c["WEATHER_TEST_TASKS"]


def test_merge_refuses_a_situation_in_two_shards(tmp_path, monkeypatch):
    merge = _load("phase3_merge")

    def shard(name, ids, split):
        ids = np.array(ids)
        np.savez(
            tmp_path / f"{name}.npz",
            theta=np.zeros(3),
            platform=np.array("sbxc"),
            rec_instance=ids,
            rec_split=np.full(len(ids), split),
            teacher_instance=ids,
        )
        return str(tmp_path / f"{name}.npz")

    train, test, leak = shard("a", [1, 2], "train"), shard("b", [3], "test"), shard("c", [2, 4], "test")
    out = tmp_path / "out" / "dataset.npz"
    monkeypatch.setattr(sys, "argv", ["phase3_merge.py", train, test, "--out", str(out)])
    merge.main()
    merged = np.load(out)
    assert merged["rec_instance"].tolist() == [1, 2, 3] and merged["rec_split"].tolist() == ["train", "train", "test"]

    monkeypatch.setattr(sys, "argv", ["phase3_merge.py", train, leak, "--out", str(tmp_path / "leak.npz")])
    with pytest.raises(SystemExit, match="two shards"):
        merge.main()
    assert not (tmp_path / "leak.npz").exists()
