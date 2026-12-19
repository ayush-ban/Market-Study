"""Tests for the number store. Run with:  python -m pytest"""

import pytest

from pipeline.store.db import NumberStore, StoreError
from pipeline.store.models import Kind, NumberRecord, Scope

from test_models import a_record


@pytest.fixture
def store(tmp_path):
    # tmp_path is a fresh empty folder pytest makes for each test
    with NumberStore(tmp_path / "study" / "store.sqlite") as s:
        yield s


def test_save_and_read_back(store):
    r = store.save(a_record())
    back = store.get(r.record_id)
    assert back == r                      # every field survives the round trip
    assert store.count() == 1


def test_file_is_created(tmp_path):
    path = tmp_path / "new-study" / "store.sqlite"
    with NumberStore(path):
        pass
    assert path.exists()


def test_second_answer_to_same_question_is_refused(store):
    store.save(a_record(value=4_200_000))
    with pytest.raises(StoreError, match="already exists"):
        store.save(a_record(value=4_500_000))


def test_replace_keeps_history(store):
    old = store.save(a_record(value=4_200_000))
    new = store.save(a_record(value=4_500_000), replace=True)

    assert store.count() == 1                                   # one current answer
    assert store.current_answer(new).value == 4_500_000
    assert [r.value for r in store.history(new.record_id)] == [4_200_000, 4_500_000]
    assert store.get(old.record_id) is not None                 # old one still kept


def test_different_scope_is_a_different_question(store):
    store.save(a_record(scope=Scope(country="India")))
    store.save(a_record(scope=Scope(country="India", tier="entry"), value=1_100_000))
    store.save(a_record(year=2025, value=3_900_000))
    assert store.count() == 3


def test_estimate_must_use_inputs_in_the_store(store):
    with pytest.raises(StoreError, match="not in the store"):
        store.save(a_record(kind=Kind.ESTIMATE, sources=[], calculation="a × b",
                            inputs=["does-not-exist"], metric="market_value_units"))


def test_estimate_with_real_inputs_is_saved(store):
    base = store.save(a_record(metric="installed_base"))
    est = store.save(a_record(kind=Kind.ESTIMATE, sources=[], calculation="installed base × 0.2",
                              inputs=[base.record_id], metric="replacement_units", value=840_000))
    assert store.get(est.record_id).inputs == [base.record_id]


def test_find_filters(store):
    store.save(a_record())
    store.save(a_record(step=3, sub_step="3.5", metric="units_listed", value=120))
    store.save(a_record(scope=Scope(country="USA"), value=9_000_000))

    assert len(store.find(step=5)) == 2
    assert len(store.find(country="India")) == 2
    assert len(store.find(step=5, country="USA")) == 1
    assert store.find(metric="nothing") == []


def test_same_record_cannot_be_saved_twice(store):
    r = store.save(a_record())
    with pytest.raises(StoreError):
        store.save(r, replace=True)


def test_bad_record_never_reaches_the_store(store):
    r = a_record()
    with pytest.raises(Exception):
        r.value = None          # breaks rule 5; refused at the moment of change
    assert store.count() == 0