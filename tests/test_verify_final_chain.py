"""scripts/verify_final_chain.py: the --proba expected-score decoding and the report of the final changes by reason."""
import hashlib
import sys

import numpy as np

import verify_final_chain as chain
from aicup.metric import LEVELS, expected_score_decision


def test_decode_matches_the_pipeline_decision():
    rng = np.random.default_rng(0)
    assert chain.LEVELS == LEVELS
    for p in rng.dirichlet(np.full(10, 0.6), size=5000):
        assert chain.expected_score_decode(p.tolist()) == expected_score_decision(p)


def test_decode_is_the_argmax_of_probs_times_the_score_matrix():
    from aicup.metric_loss import score_matrix  # imports torch; kept local so the other tests run without it

    rng = np.random.default_rng(1)
    S = score_matrix()  # S[k, y]: predicting k when the truth is y (symmetric)
    for p in rng.dirichlet(np.full(10, 2.0), size=2000):
        assert chain.expected_score_decode(p.tolist()) == int(np.argmax(S @ p))


def test_decode_prefers_the_level_between_two_likely_neighbours():
    p = [0.0, 0.25, 0.35, 0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # C 0.25, B 0.35, A 0.40: the argmax is A
    assert LEVELS[chain.expected_score_decode(p)] == "B"


def test_decode_tie_takes_the_lower_level():
    assert chain.expected_score_decode([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]) == 0


def test_read_proba_and_report(tmp_path, capsys):
    rows = {"pub_q_0001": [0, 0.25, 0.35, 0.40, 0, 0, 0, 0, 0, 0], "priv_q_0001": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]}
    path = tmp_path / "x_proba.csv"
    path.write_text(",".join(f"p_{lv}" for lv in LEVELS) + ",question_id\n"
                    + "".join(",".join(str(v) for v in p) + f",{q}\n" for q, p in rows.items()))
    assert chain.read_proba(path)["pub_q_0001"][3] == 0.40
    final = [("pub_q_0001", "A"), ("priv_q_0001", "D"), ("priv_q_0002", "C")]
    ct112 = [("pub_q_0001", "B"), ("priv_q_0001", "D"), ("priv_q_0002", "C")]
    chain.compare_with_decode(path, final, ct112)
    out = capsys.readouterr().out
    assert "2 of the 3 questions" in out
    assert "ct112 (the output the chain starts from): 0 answers differ" in out
    assert "the final file: 1 answers differ from the decoding (Public 1, Private 0)" in out
    assert "pub_q_0001: decoding B, final file A (already so in ct112)" in out


def _chain_files(steps):
    """Synthetic ct112 and every later file of the chain, built by applying `steps` in order (800 questions)."""
    ids = [f"pub_q_{i:04d}" for i in range(400)] + [f"priv_q_{i:04d}" for i in range(400)]
    first_before = {}
    for _, _, _, _, edits in steps:
        for q, before, _ in edits:
            first_before.setdefault(q, before)
    answers = {q: first_before.get(q, "3D") for q in ids}
    files = {"ct112": chain.render([(q, answers[q]) for q in ids])}
    for name, _, _, _, edits in steps:
        for q, _, after in edits:
            answers[q] = after
        files[name] = chain.render([(q, answers[q]) for q in ids])
    return files


def _run_chain(monkeypatch, tmp_path, steps):
    """Run main() on a synthetic final file whose registered md5 values are those of the synthetic chain."""
    files = _chain_files(steps)
    monkeypatch.setattr(chain, "STEPS", steps)
    monkeypatch.setattr(chain, "MD5", {name: hashlib.md5(raw).hexdigest() for name, raw in files.items()})
    monkeypatch.setattr(chain, "FAILED", [])
    final = tmp_path / "final.csv"
    final.write_bytes(files["ct118e_a2b4"])
    monkeypatch.setattr(sys, "argv", ["verify_final_chain.py", str(final)])
    return chain.main()


def test_every_listed_private_change_undoes_one_of_the_two_rules():
    private = [(q, b, a) for step in chain.STEPS for q, b, a in step[4] if q.startswith("priv_q_")]
    assert len(private) == 12
    kinds = [chain.reason_of(*change) for change in private]
    assert kinds.count(chain.RULE_REVERSALS[("5D", "4D")]) == 6
    assert kinds.count(chain.RULE_REVERSALS[("A", "B")]) == 6
    public = [(q, b, a) for step in chain.STEPS for q, b, a in step[4] if q.startswith("pub_q_")]
    assert {chain.reason_of(*change) for change in public} == {chain.PUBLIC_REASON}


def test_chain_report_groups_the_final_changes_by_reason(monkeypatch, tmp_path, capsys):
    assert _run_chain(monkeypatch, tmp_path, chain.STEPS) == 0
    out = capsys.readouterr().out
    assert "every check passed" in out
    assert f"{chain.RULE_REVERSALS[('5D', '4D')]}: 6 answers" in out
    assert f"{chain.RULE_REVERSALS[('A', 'B')]}: 6 answers" in out
    assert f"{chain.PUBLIC_REASON}: 22 answers" in out  # 24 Public questions edited, two of them back to ct112
    assert "priv_q_0062 A->B (ct118e_a2b4)" in out and "pub_q_0157 A->4D (ct117)" in out


def test_chain_flags_a_private_change_outside_the_two_rules(monkeypatch, tmp_path, capsys):
    steps = [list(step) for step in chain.STEPS]
    steps[-1][4] = [("priv_q_0062", "A", "C")] + steps[-1][4][1:]
    assert _run_chain(monkeypatch, tmp_path, [tuple(step) for step in steps]) == 1
    assert "Private, NOT one of the two merge-layer rules: 1 answers" in capsys.readouterr().out
    assert chain.FAILED == ["Private: every change undoes one of the two merge-layer rules (4D -> 5D push, 'never leave A')"]
