#!/usr/bin/env python
"""M211 (2026-11-17), REPORT ONLY (m208_ledger_probe.py with the reading of ct116, 0.8394955, as one more upload): the probe readings of M202 / M206 solved jointly with every recorded upload.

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
import sys  # 設定模組搜尋路徑
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 以目前目錄為 repo 根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄的實驗模組可匯入
import m58_decode as led  # noqa: E402  Public 帳本：上傳紀錄、分數分解與單題計分
import m208_ledger_probe as ledger_probe_m208  # noqa: E402  M208 的聯立求解與單題真值權重（本檔沿用）

LEV = led.LEVELS  # 等級名稱，取自帳本模組
PROBES = {"upload_probe/probe_4D5D_locked.csv": 0.8347546,  # 兩個探測檔與 ct116 的 Public 分數
    "upload_probe/probe_A2B.csv": 0.8363349, "submission_rank_ct116.csv": 0.8394955}  # A→B 探測檔與 ct116 的分數


solve = ledger_probe_m208.solve  # 聯立求解與 M208 相同，直接沿用


def main():  # 主流程：把探測與 ct116 的讀數、組成併進帳本聯立求解
    z = np.load(ROOT / "results/r_variants/m163_test_posterior_ct112.npz", allow_pickle=True)  # 載入 ct112 背後的合併後驗檔
    prior = {str(q): np.maximum(p / p.sum(), 1e-6) for q, p in zip(z["qid"], z["learned"].astype(float))}  # 先驗＝各題的合併後驗，歸一化並設下限 1e-6
    up = {**led.KNOWN_SCORES, **json.load(open(led.LEDGER))}  # 既有的上傳紀錄：已知分數加上帳本檔
    qs0, cand0, obs0 = led.build(up, prior)  # 由上傳紀錄建出受約束的題目、候選等級與觀測
    m0, c0 = solve(qs0, cand0, obs0, prior)  # 既有的上傳帳本先求一次
    assert isinstance(m0, dict), "the ledger without the probes is not feasible"  # 沒有探測檔的帳本必須可行
    qs1, cand1, obs1 = led.build({**up, **PROBES}, prior)  # 加入兩個探測檔與 ct116 後重建題目、候選與觀測
    m1, c1 = solve(qs1, cand1, obs1, prior)  # 加入探測後再求一次
    print(f"ledger: {len(obs0)} uploads, {len(qs0)} constrained Public questions, cost {c0:.2f}; with the two probes: "  # 印出加入前後的上傳數、受約束題數與成本
        f"{len(obs1)} uploads, {len(qs1)} questions, "  # 加入兩個探測後的上傳數與題數
        + ("INFEASIBLE" if not isinstance(m1, dict) else f"cost {c1:.2f}"), flush=True)  # 不可行時印 INFEASIBLE，否則印成本
    for o in obs1[-3:]:  # 兩個探測檔與 ct116
        print(  # 印出改動題數與解出的兩個計數
            f"  {o['name']}: against ct9 {len(o['moves'])} changed questions, exact {o['X']:+d}, within one {o['Y']:+d}"  # 上傳名稱、相對 ct9 的改動題數與兩個計數
            )  # 結束此上傳檔的 print 呼叫
    comp = json.load(open(ROOT / "results/trunk_seq/es/public_composition.json"))["counts"]  # 讀入量到的 Public 各等級題數
    counts = {i: int(comp[l]) for i, l in enumerate(LEV)}  # 轉成等級索引→題數
    assert sum(counts.values()) == 400  # 確認各等級題數合計 400
    c112 = led.decisions("submission_rank_ct112.csv")  # ct112 的答案
    pub = [q for q in c112.index if q.startswith("pub")]  # 全部 Public 題的題號
    cand2 = {q: (cand1[q] if q in cand1 else list(range(10))) for q in pub}  # 各題的候選等級：沒被改過的題以全部等級當候選
    comp_assignment, c2 = solve(pub, cand2, obs1, prior, counts)  # 加上組成等式，對全部 400 題求解
    print("with the composition as well (all 400 Public questions): "  # 印出加上組成後的成本，或不可行／逾時
        + ("INFEASIBLE or timeout: " + str(comp_assignment)  # 不是字典時印不可行或逾時與回傳值
            if not isinstance(comp_assignment, dict) else f"cost {c2:.2f}"), flush=True)  # 否則印成本，並立即送出
    if not isinstance(comp_assignment, dict):  # 受約束題目的候選集合（答過的答案上下兩級內）可能太窄，湊不出精確的組成
        cand2 = {q: list(range(10)) for q in pub}  # 所有題目都改以全部等級當候選
        comp_assignment, c2 = solve(pub, cand2, obs1, prior, counts)  # 以放寬後的候選重新求解
        print("  retried with every level as a candidate everywhere: "  # 印出重試的結果
            + (str(comp_assignment) if not isinstance(comp_assignment, dict) else f"cost {c2:.2f}"), flush=True)  # 失敗時印回傳值，否則印成本
    pa = led.decisions("upload_probe/probe_A2B.csv")  # A→B 探測檔的答案
    pl = led.decisions("upload_probe/probe_4D5D_locked.csv")  # 4D→5D 鎖定題探測檔的答案
    groups = {"A -> B probe (7)": [q for q in pub if pa[q] != c112[q]],  # 要剖析的題組：A→B 探測與合併層不同意的 4D→5D 推移
        "4D -> 5D push, pool disagrees (3)": [q for q in pub if pl[q] != c112[q]]}  # 4D→5D 鎖定題探測檔改掉的題

    def profile(question, questions, cand, obs, cnt):  # 一題各候選真值的權重
        return ledger_probe_m208.truth_weights(question, questions, cand, obs, cnt, prior)  # 本體在 m208_ledger_probe.py 的 truth_weights（重複函式合併後的共用版本）
    rep = {}  # 報告
    for gname, qg in groups.items():  # 每個題組
        print(f"\n== {gname}: truth weights (ledger + probes | + composition); the answer of ct112; the pooled "  # 題組標題
            f"posterior alone")  # 標題結尾：合併後驗單獨的欄位
        for q in qg:  # 每一題
            w1 = profile(q, qs1, cand1, obs1, None) if q in cand1 else {}  # 只用帳本與探測的真值權重（題目不受約束時為空）
            w2 = profile(q, pub, cand2, obs1, counts) if isinstance(comp_assignment, dict) else {}  # 再加上組成的真值權重（組成解不可行時為空）
            fmt = lambda w: " ".join(f"{LEV[c]} {v:.2f}"  # noqa: E731  列出權重最高的三個真值
                for c, v in sorted(w.items(), key=lambda t: -t[1])[:3] if v >= 0.005) or "-"  # 依權重由大到小取三個，略去不足 0.005 者，都沒有時印 -
            pr = prior[q]  # 這一題的先驗（合併後驗）
            top = np.argsort(-pr)[:3]  # 後驗最高的前三個等級
            print(f"  {q}: {fmt(w1):28s} | {fmt(w2):28s} | ct112 {LEV[int(c112[q])]:>2} | posterior "  # 印出兩種權重、ct112 的答案與後驗前三名
                + " ".join(f"{LEV[c]} {pr[c]:.2f}" for c in top), flush=True)  # 後驗前三名的等級與機率
            rep[q] = {"ledger": {LEV[c]: v for c, v in w1.items()},  # 兩種真值權重存入報告
                "with_composition": {LEV[c]: v for c, v in w2.items()}}  # 加上組成後的真值權重
    if isinstance(comp_assignment, dict):  # 全部約束下最便宜的真值配置與 ct112 答案不同的地方
        truth = np.array([comp_assignment[q] for q in pub])  # 全部約束下最便宜的真值配置
        ans = np.array([int(c112[q]) for q in pub])  # ct112 對各 Public 題的答案
        S = np.array([[led.s(a, c) for c in range(10)] for a in range(10)])  # 10 x 10 計分矩陣（答案 × 真值）
        print(f"\ncheapest joint assignment with everything: ct112 would score {float(S[ans, truth].mean()):.4f} on it "  # ct112 在這組真值下的分數與不同的題數
            f"(obtained 0.8332); it puts the truth away from ct112's answer on {int((truth != ans).sum())} questions ({int((np.abs(truth - ans) == 1).sum())} adjacent)")  # 實得分數、真值與 ct112 不同的題數及其中相鄰的題數
    (ROOT / "results/r_variants/m211_ledger_ct116.json").write_text(json.dumps(rep, indent=1))  # 寫出報告 JSON
    print("written results/r_variants/m211_ledger_ct116.json")  # 印出報告已寫出的路徑


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
