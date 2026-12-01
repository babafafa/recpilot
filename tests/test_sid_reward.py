# tests/test_sid_reward.py
from env.sid_reward import (
    compute_sid_ndcg_reward,
    extract_strategy_prompt,
    prefix_match_score,
)


def test_prefix_match():
    tgt = "<a_12><b_45><c_08><d_0>"
    assert prefix_match_score("<a_12><b_45><c_08><d_0>", tgt) == 1.0
    assert prefix_match_score("<a_12><b_45><c_08><d_3>", tgt) == 0.5
    assert prefix_match_score("<a_12><b_45><c_99><d_0>", tgt) == 0.2
    assert prefix_match_score("<a_12><b_01><c_08><d_0>", tgt) == 0.05
    assert prefix_match_score("<a_00><b_45><c_08><d_0>", tgt) == 0.0


def test_ndcg_reward():
    tgt = "<a_12><b_45><c_08><d_0>"
    preds = ["<a_01><b_02><c_03><d_0>", "<a_12><b_45><c_08><d_0>"]
    res = compute_sid_ndcg_reward(preds, tgt, k=10)
    assert res["hit@k"] == 1.0
    assert abs(res["dense_reward"] - (1.0 / 1.5849625)) < 1e-4


def test_strategy_parser():
    ok_text = "<cheatsheet><final_strategy_prompt>Focus on <a_12><b_45></final_strategy_prompt></cheatsheet>"
    content, valid = extract_strategy_prompt(ok_text)
    assert valid and content == "Focus on <a_12><b_45>"
    _, bad = extract_strategy_prompt("missing tags")
    assert not bad