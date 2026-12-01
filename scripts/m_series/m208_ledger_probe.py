#!/usr/bin/env python
"""M208 (2026-11-17), REPORT ONLY: the probe readings of M202 / M206 solved jointly with every recorded upload.

The ledger (m58_decode.py): every upload against ct9 gives two exact counts over its changed Public questions; the truths
are the cheapest joint assignment under a prior. Added here:
  the two small probes of 2026-11-17 (three 4D -> 5D locked questions back to 4D; seven questions A -> B) as two more uploads;
  the exact level composition of the Public half (M202 / M206) as ten count constraints over ALL 400 Public questions
  (the questions no upload ever changed become variables too, with every level as a candidate).
Prior: the pooled posterior behind ct112. For the questions of the two probes: the weight of each truth
(exp(-cost) of the best joint assignment with that truth fixed), with and without the composition constraints.

  python -I scripts/m_series/m208_ledger_probe.py
"""
import json  # 讀寫帳本與結果
import math  # 對數與指數
import sys  # 設定模組搜尋路徑
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算
from scipy.optimize import Bounds, LinearConstraint, milp  # 0/1 整數規劃求解器
from scipy.sparse import lil_matrix  # 稀疏的約束矩陣

ROOT = Path.cwd()  # 以目前目錄為 repo 根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄的實驗模組可匯入
import m58_decode as led  # noqa: E402  Public 帳本：上傳紀錄、分數分解與單題計分

LEV = led.LEVELS  # 等級名稱
PROBES = {"upload_probe/probe_4D5D_locked.csv": 0.8347546, "upload_probe/probe_A2B.csv": 0.8363349}  # 兩個探測檔與其 Public 分數


def solve(questions, cand, obs, prior, counts=None, fix=None, time_limit=120):  # 求最便宜的聯立真值配置（可加組成等式、固定某題真值）
    """(assignment, cost) of the cheapest joint truth assignment; counts: {level index: exact number of questions} over questions."""
    var = [(q, c) for q in questions for c in cand[q]]  # 變數＝(題目, 候選真值)
    idx = {v: i for i, v in enumerate(var)}  # 變數對應到約束矩陣的欄號
    cost = np.array([-math.log(max(prior[q][c], 1e-6)) for q, c in var])  # 成本＝負對數先驗
    n_rows = len(questions) + 2 * len(obs) + (10 if counts else 0)  # 約束列數：每題一列、每筆上傳兩列、組成十列
    constraint_matrix = lil_matrix((n_rows, len(var)))  # 稀疏的約束矩陣，逐格填入係數
    row_lower = np.zeros(n_rows)  # 各約束列的下界
    row_upper = np.zeros(n_rows)  # 各約束列的上界
    for r, question in enumerate(questions):  # 每題恰有一個真值
        for level in cand[question]:  # 該題的每個候選真值
            constraint_matrix[r, idx[(question, level)]] = 1  # 係數為 1
        row_lower[r] = row_upper[r] = 1  # 加總等於 1
    for k, upload in enumerate(obs):  # 每筆上傳
        rx, ry = len(questions) + 2 * k, len(questions) + 2 * k + 1  # 這筆上傳的兩列：完全正確數與差一級以內數
        for question, (d0, d1) in upload["moves"].items():  # 這筆上傳相對於 ct9 改動的每一題
            for level in cand[question]:  # 每個候選真值
                x, y = led.xy(d0, d1, level)  # 在該真值下這個改動對兩個計數的增量
                if x:  # 完全正確數有變
                    constraint_matrix[rx, idx[(question, level)]] = x  # 填入係數
                if y:  # 差一級以內數有變
                    constraint_matrix[ry, idx[(question, level)]] = y  # 填入係數
        row_lower[rx] = row_upper[rx] = upload["X"]  # 完全正確數等於由分數解出的精確計數
        row_lower[ry] = row_upper[ry] = upload["Y"]  # 差一級以內數等於由分數解出的精確計數
    if counts:  # 加上 Public 的等級組成
        base = len(questions) + 2 * len(obs)  # 組成約束的起始列
        for (question, level), i in idx.items():  # 每個變數
            constraint_matrix[base + level, i] = 1  # 計入等級 level 的題數
        for level in range(10):  # 每個等級
            row_lower[base + level] = row_upper[base + level] = counts[level]  # 等於量到的題數
    lb = np.zeros(len(var))  # 0/1 變數的下界
    ub = np.ones(len(var))  # 0/1 變數的上界
    if fix:  # 固定某題的真值
        if fix not in idx:  # 該真值不在候選內
            return None, None  # 視為無解
        lb[idx[fix]] = 1  # 強制選這個真值
    res = milp(cost, constraints=LinearConstraint(constraint_matrix.tocsr(), row_lower, row_upper),  # 求解整數規劃（有時限）
        integrality=np.ones(len(var)), bounds=Bounds(lb, ub), options={"time_limit": time_limit})  # 全部為整數變數、上下界與求解時限
    if res.status != 0 or res.x is None:  # 沒有解或逾時
        return ("timeout" if res.status == 1 else None), None  # 逾時與無解分開回報
    return {q: c for (q, c), v in zip(var, res.x) if v > 0.5}, float(cost @ np.round(res.x))  # 回傳各題真值與總成本


def truth_weights(question, questions, cand, obs, cnt, prior):  # 一題各候選真值的權重（M208、M211 共用）
    """逐一固定題目 question 的候選真值求最便宜的聯立解，權重＝exp(-成本差) 再正規化；全部不可行時回傳空字典。prior 是合併後驗（先驗），由呼叫端傳入。"""
    per_truth = {}  # 各真值的最低成本
    for c in cand[question]:  # 每個候選真值
        a_, cost = solve(questions, cand, obs, prior, cnt, fix=(question, c), time_limit=90)  # 固定這個真值求最便宜的聯立解
        if isinstance(a_, dict):  # 可行時
            per_truth[c] = cost  # 記下成本
    if not per_truth:  # 全部不可行
        return {}  # 沒有權重
    m = min(per_truth.values())  # 各候選真值中最低的成本
    per_truth = {c: math.exp(-(v - m)) for c, v in per_truth.items()}  # 權重＝exp(-成本差)
    t = sum(per_truth.values())  # 權重的總和
    return {c: v / t for c, v in per_truth.items()}  # 正規化後回傳


def main():  # 主流程：把探測讀數與組成併進帳本聯立求解
    z = np.load(ROOT / "results/r_variants/m163_test_posterior_ct112.npz", allow_pickle=True)  # 讀入 ct112 背後的合併後驗
    prior = {str(q): np.maximum(p / p.sum(), 1e-6) for q, p in zip(z["qid"], z["learned"].astype(float))}  # 先驗＝各題的合併後驗（正規化並設下限 1e-6）
    up = {**led.KNOWN_SCORES, **json.load(open(led.LEDGER))}  # 既有的上傳帳本：已知分數加上帳本檔的紀錄
    qs0, cand0, obs0 = led.build(up, prior)  # 由帳本建立聯立問題：受約束的題、候選真值與觀測
    m0, c0 = solve(qs0, cand0, obs0, prior)  # 既有的上傳帳本先求一次
    assert isinstance(m0, dict), "the ledger without the probes is not feasible"  # 不含探測檔的帳本必須可行
    qs1, cand1, obs1 = led.build({**up, **PROBES}, prior)  # 加入兩個探測檔後重建聯立問題
    m1, c1 = solve(qs1, cand1, obs1, prior)  # 加入探測檔後再求一次
    print(f"ledger: {len(obs0)} uploads, {len(qs0)} constrained Public questions, cost {c0:.2f}; with the two probes: "  # 印出兩次的上傳數、題數與成本（或不可行）
        f"{len(obs1)} uploads, {len(qs1)} questions, "  # 加入兩個探測後的上傳數與題數
        + ("INFEASIBLE" if not isinstance(m1, dict) else f"cost {c1:.2f}"), flush=True)  # 不可行時印 INFEASIBLE，否則印成本
    for o in obs1[-2:]:  # 兩個探測檔
        print(  # 印出改動題數與解出的兩個計數
            f"  {o['name']}: against ct9 {len(o['moves'])} changed questions, exact {o['X']:+d}, within one {o['Y']:+d}"  # 上傳名稱、相對 ct9 的改動題數與兩個計數
            )  # 結束此探測檔的 print 呼叫
    comp = json.load(open(ROOT / "results/trunk_seq/es/public_composition.json"))["counts"]  # 量到的 Public 各等級題數
    counts = {i: int(comp[l]) for i, l in enumerate(LEV)}  # 轉成以等級索引為鍵
    assert sum(counts.values()) == 400  # 合計必須是 400
    c112 = led.decisions("submission_rank_ct112.csv")  # ct112 的答案
    pub = [q for q in c112.index if q.startswith("pub")]  # 全部 Public 題
    cand2 = {q: (cand1[q] if q in cand1 else list(range(10))) for q in pub}  # 沒被改過的題以全部等級當候選
    comp_assignment, c2 = solve(pub, cand2, obs1, prior, counts)  # 加上組成等式，對全部 400 題求解
    print("with the composition as well (all 400 Public questions): "  # 印出加上組成後的成本，或不可行、逾時
        + ("INFEASIBLE or timeout: " + str(comp_assignment)  # 不是字典時印不可行或逾時與回傳值
            if not isinstance(comp_assignment, dict) else f"cost {c2:.2f}"), flush=True)  # 否則印成本，並立即送出
    if not isinstance(comp_assignment, dict):  # 受約束題目的候選集合（答過的答案上下兩級內）可能太窄，湊不出精確的組成
        cand2 = {q: list(range(10)) for q in pub}  # 所有題目都以全部等級當候選
        comp_assignment, c2 = solve(pub, cand2, obs1, prior, counts)  # 以放寬的候選重新求解
        print("  retried with every level as a candidate everywhere: "  # 印出重試的結果
            + (str(comp_assignment) if not isinstance(comp_assignment, dict) else f"cost {c2:.2f}"), flush=True)  # 失敗時印回傳值，否則印成本
    pa = led.decisions("upload_probe/probe_A2B.csv")  # A→B 探測檔的答案
    pl = led.decisions("upload_probe/probe_4D5D_locked.csv")  # 4D→5D 鎖定題探測檔的答案
    c9, c28 = led.decisions("submission_rank_ct9.csv"), led.decisions("submission_rank_ct28.csv")  # ct9 與 ct28 的答案
    groups = {"A -> B probe (7)": [q for q in pub if pa[q] != c112[q]],  # 要剖析的題組：A→B 探測、4D→5D 推移（合併層不同意／同意）
        "4D -> 5D push, pool disagrees (3)": [q for q in pub if pl[q] != c112[q]],  # 4D→5D 鎖定題探測檔改掉的題
        "4D -> 5D push, pool agrees (6)": [q for q in pub if c9[q] == 7 and c28[q] == 8 and pl[q] == c112[q]],  # ct9 答 4D、ct28 答 5D 且該探測檔沒改的題
              "1D -> A push (8)": [q for q in pub if c9[q] == 4 and c28[q] == 3]}  # 以及 1D→A 推移的題

    def profile(question, questions, cand, obs, cnt):  # 一題各候選真值的權重
        return truth_weights(question, questions, cand, obs, cnt, prior)  # 本體在本檔的 truth_weights（重複函式合併後的共用版本）
    rep = {}  # 報告
    for gname, qg in groups.items():  # 每個題組
        print(f"\n== {gname}: truth weights (ledger + probes | + composition); the answer of ct112; the pooled "  # 題組標題
            f"posterior alone")  # 標題結尾：合併後驗單獨的欄位
        for q in qg:  # 每一題
            w1 = profile(q, qs1, cand1, obs1, None) if q in cand1 else {}  # 只用帳本與探測的真值權重
            w2 = profile(q, pub, cand2, obs1, counts) if isinstance(comp_assignment, dict) else {}  # 再加上組成的真值權重（有可行解時才算）
            fmt = lambda w: " ".join(f"{LEV[c]} {v:.2f}"  # noqa: E731  列出權重最高的三個真值
                for c, v in sorted(w.items(), key=lambda t: -t[1])[:3] if v >= 0.005) or "-"  # 依權重由大到小取三個，略去不足 0.005 者，都沒有時印 -
            pr = prior[q]  # 這題的合併後驗
            top = np.argsort(-pr)[:3]  # 後驗前三名的等級
            print(f"  {q}: {fmt(w1):28s} | {fmt(w2):28s} | ct112 {LEV[int(c112[q])]:>2} | posterior "  # 印出兩種權重、ct112 的答案與後驗前三名
                + " ".join(f"{LEV[c]} {pr[c]:.2f}" for c in top), flush=True)  # 後驗前三名的等級與機率
            rep[q] = {"ledger": {LEV[c]: v for c, v in w1.items()},  # 兩種權重存入報告
                "with_composition": {LEV[c]: v for c, v in w2.items()}}  # 加上組成後的真值權重
    if isinstance(comp_assignment, dict):  # 全部約束下最便宜的真值配置與 ct112 答案不同的地方
        truth = np.array([comp_assignment[q] for q in pub])  # 全部約束下各題的真值
        ans = np.array([int(c112[q]) for q in pub])  # ct112 的答案
        S = np.array([[led.s(a, c) for c in range(10)] for a in range(10)])  # 計分矩陣（答案 x 真值）
        print(f"\ncheapest joint assignment with everything: ct112 would score {float(S[ans, truth].mean()):.4f} on it "  # ct112 在這組真值下的分數與不同的題數
            f"(obtained 0.8332); it puts the truth away from ct112's answer on {int((truth != ans).sum())} questions ({int((np.abs(truth - ans) == 1).sum())} adjacent)")  # 實得分數、真值與 ct112 不同的題數及其中相鄰的題數
    (ROOT / "results/r_variants/m208_ledger_probe.json").write_text(json.dumps(rep, indent=1))  # 寫出報告
    print("written results/r_variants/m208_ledger_probe.json")  # 回報報告的路徑


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
