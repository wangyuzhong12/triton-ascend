"""Regress each MemoryEntry owner and offline validation without loading an NPU backend."""
from types import SimpleNamespace as NS

import pytest

from third_party.ascend.costmodel.demo import run_ub_demo as demo
from third_party.ascend.costmodel.ub import entry_cv, entry_multibuffer, entry_vf
from third_party.ascend.costmodel.ub.model_types import LifeInterval, MemoryEntry, UnsupportedModelError

pytestmark = pytest.mark.backend("none")


def bank(name, start, end, size=128, count=1, group=None):
    return MemoryEntry(name, size, (LifeInterval(start, end), ), fixed_count=count, alias_group=group)


def test_selector_owns_union_and_replaces_other_bank():
    first, last = bank("a", 1, 5), bank("b", 4, 9)
    keys = {"a", "b"}
    scope = NS(entries=(first, last), selects=dict.fromkeys(keys, keys), banks=keys, groups=[keys])
    old, new = (True, 2, 1, 1, False), (True, 3, 1, 1, False)
    changes = entry_cv.changes(scope, old, new, True, None)
    result = entry_cv.project(scope, first, old, new, changes, None)
    assert (result.fixed_count, result.lifetimes) == (3, (LifeInterval(1, 9), ))
    assert entry_cv.project(scope, last, old, new, changes, None) is None
    assert first.fixed_count == 1
    del scope.selects["b"]
    with pytest.raises(UnsupportedModelError, match="vector_slot_mapping"):
        entry_cv.changes(scope, old, new, True, None)


def test_materialized_cv_bank_is_not_doubled_by_automatic_dma():
    entry = bank("x", 1, 5, count=3)
    facts = NS(coupled=False, loop=None)
    scope = NS(access={"x": facts}, banks={"x"}, cross=False, to_l1=set())
    old = ((True, 3, 1, 1, False), 1, False, "max-parallel")
    new = (old[0], 2, True, old[3])
    result, preload = entry_multibuffer.project(scope, entry, old, new, True, None, False)
    assert result.fixed_count == 3 and not preload


@pytest.mark.parametrize("reader_end,share", [(5, True), (6, False)])
def test_narrow_write_requires_last_reader(reader_end, share):
    entries = (bank("old", 1, 5, group="old"), bank("read", 2, reader_end, group="old"), bank("new", 5, 8, 64))
    out = entry_vf.narrow_stores(entries, [("old", "new")])
    assert (out[-1].alias_group == "old") is share
    assert out[-1].size_bytes == (128 if share else 64)
    assert entries[-1].alias_group is None


def test_no_implicit_all_op_savings():
    scope = NS(has_vf=True, hidden={"temp"}, unresolved_vf=False)
    with pytest.raises(UnsupportedModelError, match="vf_partition_unknown"):
        entry_vf.partition(scope, "max-parallel", "all-op", None)
    assert entry_vf.partition(scope, "max-parallel", "ub-aware-op", None) == ({"temp"}, False)


@pytest.mark.parametrize("action,pred,actual,rescued,decision", [
    ("trial", 80, 100, True, "TN"),
    ("trial", 100, 101, False, "FN"),
    ("over", 110, 95, False, "FP"),
    ("over", 110, 102, False, "TP"),
    ("unknown", None, 90, False, None),
])
def test_demo_only_credits_accepted_compilations(action, pred, actual, rescued, decision):
    row = dict(action=action, pred_B=pred, capacity_B=100)
    ref = NS(size=actual, ms=1, capacity=100 if actual > 100 else None, evidence="test", meta={demo.ub.DYNAMIC: False})
    demo.compare(row, ref)
    assert row["rescued"] is rescued
    assert row.get("decision") == decision
    if pred == 80:
        assert row["APE_pct"] == 20 and not row["lt20"]


def test_demo_never_samples_original_or_shared_as_a_new_trial():
    rows = [
        dict(id=i, action=action, cv="off", same_as_original=i == 0)
        for i, action in enumerate(["trial", "shared", "over", "trial", "unknown"])
    ]
    assert [r["id"] for r in demo.select(rows, 3)] == [3, 2, 4]
