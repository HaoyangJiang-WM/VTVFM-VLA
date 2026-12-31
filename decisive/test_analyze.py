import numpy as np
import pytest

from decisive import analyze as A
from decisive.protocol import PROTOCOL as P, head_seed_for, protocol_hash


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setitem(P["analysis"], "bootstrap", 300)


def fake(rates, seed=0):
    rng, table = np.random.default_rng(seed), {}
    for s in P["suites"]:
        for t in range(P["n_tasks"]):
            for i in range(P["n_init"]):
                z = rng.random()  # shared difficulty: paired arms
                for a in P["arms"]:
                    table[a, s, t, i] = {"success": int(z < rates.get(a, 0.7)), "d2": 1.0}
    return table


def test_clear_win_is_supported():
    r = A.analyze(fake({"eb2_guide": 0.8}))
    assert r["verdict"] == "SUPPORTED"
    assert r["co_primary"]["seqguide"]["losses"] == 0


def test_must_beat_both_comparators():
    r = A.analyze(fake({"eb2_guide": 0.8, "readout_guide": 0.8}))
    assert r["verdict"] == "NOT SUPPORTED" and r["co_primary_pass"] == {"seqguide": True, "readout_guide": False}


def test_worse_is_not_supported():
    assert A.analyze(fake({"eb2_guide": 0.6}))["verdict"] == "NOT SUPPORTED"


def test_no_peeking():
    t = fake({})
    t.popitem()
    assert set(A.analyze(t)) == {"verdict", "episodes", "planned"}


def test_head_seeds_balanced():
    n = [sum(head_seed_for(t, i) == s for t in range(10) for i in range(50)) for s in P["train_seeds"]]
    assert sum(n) == 500 and max(n) - min(n) <= 1


def test_load_rejects_duplicates_and_foreign_protocol(tmp_path):
    import json
    d = tmp_path / "episodes"
    d.mkdir()
    r = {"arm": "euler", "suite": "libero_goal", "task": 0, "init": 0, "head_seed": 0, "protocol": protocol_hash()}
    (d / "a.jsonl").write_text(json.dumps(r) + "\n")
    assert len(A.load(tmp_path)) == 1
    (d / "b.jsonl").write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        A.load(tmp_path)
    (d / "b.jsonl").write_text(json.dumps({**r, "init": 3, "protocol": "x"}) + "\n")
    with pytest.raises(ValueError, match="protocol"):
        A.load(tmp_path)
