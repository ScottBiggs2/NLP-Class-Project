from datetime import date

from outdated_checker.data.dedupe import exact_dedupe
from outdated_checker.data.splits import hash_split, leakage_split
from outdated_checker.schemas import ApiMapping, CodeSample


def S(id, code="x = 1", apis=()):
    return CodeSample(id=id, source="t", code=code, outdated_apis=list(apis))


def test_exact_dedupe_ignores_formatting_and_comments():
    out = exact_dedupe([S("a", "x=1  # hi"), S("b", "x = 1"), S("c", "y = 2")])
    assert [s.id for s in out] == ["a", "c"]


def test_hash_split_is_deterministic_and_partitions():
    samples = [S(str(i)) for i in range(200)]
    a = hash_split(samples)
    b = hash_split(samples)
    assert [[s.id for s in p] for p in a] == [[s.id for s in p] for p in b]
    assert sum(len(p) for p in a) == 200


def test_leakage_split():
    maps = [
        ApiMapping(old_api="a.old", library="a", deprecated_on=date(2025, 1, 1)),
        ApiMapping(old_api="b.old", library="b", deprecated_on=date(2020, 1, 1)),
    ]
    seen, unseen = leakage_split(
        [S("1", apis=["a.old"]), S("2", apis=["b.old"]), S("3")], maps, date(2023, 1, 1)
    )
    assert [s.id for s in unseen] == ["1"]
    assert [s.id for s in seen] == ["2", "3"]
