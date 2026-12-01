"""scripts/verify_final_chain.py --proba: the standard-library expected-score decoding and its report."""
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
