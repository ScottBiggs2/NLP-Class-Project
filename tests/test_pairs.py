from outdated_checker.data.build import make_pairs, split_pairs, to_samples
from outdated_checker.data.generate import done_keys, pending
from outdated_checker.schemas import CodeSample, Generation, Label, PromptRecord


def P(qid, variant):
    return PromptRecord(
        prompt_id=f"{qid}:{variant}",
        question_id=qid,
        variant=variant,
        messages=[{"role": "user", "content": f"{qid}-{variant}"}],
    )


PROMPTS = {p.prompt_id: p for q in ("q1", "q2", "q3") for p in (P(q, "plain"), P(q, "nudged"))}


def S(qid, idx, label, variant="nudged"):
    return CodeSample(
        id=f"{qid}:{variant}:{idx}",
        source="harvested",
        prompt=f"{qid}:{variant}",
        code=f"x = {idx}",
        label=label,
        question_id=qid,
        variant=variant,
    )


def test_pairs_need_both_labels_and_ignore_broken():
    samples = [
        S("q1", 0, Label.CURRENT),
        S("q1", 1, Label.OUTDATED),
        S("q2", 0, Label.CURRENT),  # no outdated -> dropped
        S("q3", 0, Label.OUTDATED),
        S("q3", 1, Label.BROKEN),  # broken never pairs
    ]
    pairs = make_pairs(samples, PROMPTS)
    assert [p.question_id for p in pairs] == ["q1"]
    p = pairs[0]
    assert p.prompt[0]["content"] == "q1-plain"  # trained on the neutral prompt
    assert p.chosen[0]["role"] == "assistant" and "```python" in p.chosen[0]["content"]
    assert p.chosen_id != p.rejected_id


def test_pairs_cap_per_question_and_deterministic():
    samples = [S("q1", i, Label.CURRENT) for i in range(4)] + [
        S("q1", i + 10, Label.OUTDATED) for i in range(4)
    ]
    a = make_pairs(samples, PROMPTS, max_pairs_per_question=2, seed=1)
    assert len(a) == 2
    assert a == make_pairs(samples, PROMPTS, max_pairs_per_question=2, seed=1)


def test_split_keeps_question_together():
    labels = (Label.CURRENT, Label.OUTDATED)
    samples = [S(f"q{i}", j, lab) for i in range(30) for j, lab in enumerate(labels)]
    prompts = {f"q{i}:plain": P(f"q{i}", "plain") for i in range(30)}
    pairs = make_pairs(samples, prompts, max_pairs_per_question=1)
    parts = split_pairs(pairs)
    assert sum(map(len, parts)) == len(pairs)
    ids = [{p.question_id for p in part} for part in parts]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2])


def test_to_samples_takes_first_python_block_and_drops_blockless():
    gens = [
        Generation(prompt_id="q1:plain", sample_idx=0, text="hi\n```python\nx=1\n```\n"),
        Generation(prompt_id="q1:plain", sample_idx=1, text="no code here"),
        Generation(prompt_id="unknown:plain", sample_idx=0, text="```python\nx=1\n```"),
    ]
    out = to_samples(gens, PROMPTS)
    assert [s.id for s in out] == ["q1:plain:0"] and out[0].question_id == "q1"


def test_resume_skips_done_and_torn_lines(tmp_path):
    f = tmp_path / "g.jsonl"
    g = Generation(prompt_id="q1:plain", sample_idx=0, text="t")
    f.write_text(g.model_dump_json() + '\n{"prompt_id": "q1:pl')  # torn last line
    assert done_keys(f) == {("q1:plain", 0)}
    todo = pending([P("q1", "plain")], 2, done_keys(f))
    assert [(p.prompt_id, i) for p, i in todo] == [("q1:plain", 1)]


def test_dedupe_is_per_question():
    from outdated_checker.data.build import label_samples
    from outdated_checker.schemas import Question

    class Fake:
        def run(self, code, timeout=30.0):
            from outdated_checker.verifier.runner import RawRun

            return RawRun(0, "", "")

    qs = {q: Question(id=q, source="t", text="t", tests=["assert True"]) for q in ("a", "b")}
    same = [S("a", 0, None), S("b", 0, None), S("a", 1, None)]  # all code "x = 0"/"x = 1"
    same[1] = same[1].model_copy(update={"code": same[0].code})
    out = label_samples(same, qs, Fake())
    assert sorted(s.id for s in out) == ["a:nudged:0", "a:nudged:1", "b:nudged:0"]
