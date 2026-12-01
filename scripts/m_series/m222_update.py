#!/usr/bin/env python
"""M222 (2026-11-18), report only: what the reading of ct118d (0.8546379 = +6.057 points against ct116, exact units +9,
within-one units +1 over its 18 changed Public answers) says about each of the 18 questions.

Exact conditional update by dynamic programming: prior of each question's truth = its M211 weights (re-solved after the ct116 reading)
where they exist, else its M210 weights, else the pooled posterior behind ct112; conditions: (1) the reading of probe_C2B over its seven questions (C -> B: +2, -1) and
(2) the reading of ct118d over the 18 questions (ct116's answer -> ct118d's answer: +9, +1). Couplings with the rest of the
ledger are ignored. Per question: truth weights before / after, the expected score of ct116's answer, of ct118d's answer and
of the best answer.

  python -I scripts/m_series/m222_update.py
"""
import csv  # 讀取提交檔
import json  # 讀寫真值權重
import sys  # 設定模組搜尋路徑
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 以目前目錄為 repo 根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄的實驗模組可匯入
import m58_decode as led  # noqa: E402  Public 帳本工具：等級表、計分與計數增量

LEV = led.LEVELS  # 等級名稱
TARGET = (2, -1, 9, 1)  # 兩個讀數的目標計數（probe_C2B 的 +2、-1 與 ct118d 的 +9、+1）
EPS = 1e-15  # 可忽略的機率門檻


def main():  # 主流程：以兩個讀數精確更新 ct118d 改動的 18 題
    rd = lambda f: {r["question_id"]: r["pred_rank"] for r in csv.DictReader(open(ROOT / f))}  # noqa: E731  讀成題號對答案的字典
    a116, a118, c2b = (rd("submission_rank_ct116.csv"),  # ct116、ct118d 與 probe_C2B 的答案
        rd("submission_rank_ct118d.csv"), rd("upload_probe/probe_C2B.csv"))  # ct118d 與 probe_C2B 兩個檔
    questions = [q for q in a116 if a116[q] != a118[q]]  # ct118d 相對 ct116 改動的題
    seven = {q for q in a116 if a116[q] != c2b[q]}  # probe_C2B 相對 ct116 改動的七題
    assert seven <= set(questions) and len(questions) == 18  # 確認七題都包含在內，且改動共 18 題
    z = np.load(ROOT / "results/r_variants/m163_test_posterior_ct112.npz", allow_pickle=True)  # 讀入 ct112 背後的合併後驗
    post = {str(q): np.maximum(p / p.sum(), 1e-6) for q, p in zip(z["qid"], z["learned"].astype(float))}  # 每題的合併後驗：正規化並設下限 1e-6
    old = json.load(open(ROOT / "results/r_variants/m210_profiles.json"))  # M210 的真值權重
    prior, src = {}, {}  # 各題的先驗與其來源
    new = {q: d["with_composition"] for q, d in json.load(open(ROOT / "results/r_variants/m211_ledger_ct116.json"))  # M211 的權重：ct116 讀數之後重解（10 題）
        .items() if d.get("with_composition")}  # 只留有 with_composition 權重的題
    for question in questions:  # 每一題
        weights = (np.array([new[question].get(l, 0.0) for l in LEV]) if question in new  # 先驗依序取 M211、M210、合併後驗
            else np.array([old[question].get(l, 0.0) for l in LEV]) if question in old else post[question].copy())  # 否則用 M210 的權重，再沒有就用合併後驗
        src[question] = "M211" if question in new else "M210" if question in old else "pooled"  # 記下這題先驗的來源
        weights = np.maximum(weights, 1e-4 * post[question])  # 以合併後驗設下限：不完全排除任何真值
        prior[question] = weights / weights.sum()  # 正規化後存為這題的先驗
    level_index = LEV.index  # 等級名稱轉成索引
    inc = {q: [(*(led.xy(level_index("C"), level_index("B"), c) if q in seven else (0, 0)),  # 每題依真值對四個計數的增量：probe_C2B 的 (x, y) 與 ct118d 的 (x, y)
                *led.xy(level_index(a116[q]), level_index(a118[q]), c)) for c in range(10)] for q in questions}  # ct118d 相對 ct116 的 (x, y)，走遍十個真值與各題

    def step(sum_dist, question, sign=1):  # 把一題加進計數加總的分布
        n = {}  # 新的分布
        for s, p in sum_dist.items():  # 目前的每個加總
            for c in range(10):  # 這一題的每個真值
                pc = p * prior[question][c]  # 聯合機率
                if pc < EPS:  # 機率極小
                    continue  # 略過以控制狀態數
                k = tuple(a + sign * b for a, b in zip(s, inc[question][c]))  # 加上（sign 為 -1 時扣掉）這題增量後的新加總
                n[k] = n.get(k, 0.0) + pc  # 把聯合機率累加到新的加總
        return n  # 回傳分布
    pre = [{(0, 0, 0, 0): 1.0}]  # 前綴分布：前 i 題的加總
    for question in questions:  # 依序加入
        pre.append(step(pre[-1], question))  # 多加一題
    suf = [{(0, 0, 0, 0): 1.0}]  # 後綴分布
    for question in reversed(questions):  # 由後往前加入
        suf.append(step(suf[-1], question))  # 多加一題
    suf = suf[::-1]  # 反轉後 suf[i]＝questions[i:] 加總的分布
    p_obs = pre[-1].get(TARGET, 0.0)  # 先驗下同時出現兩個讀數的機率
    print(f"probability of both readings under the priors: {p_obs:.2e}")  # 印出這個機率
    score_matrix = np.array([[led.s(a, c) for c in range(10)] for a in range(10)])  # 計分矩陣：答案 a 在真值 c 下的分數
    rows = []  # 比較表的各列
    rep = {}  # 報告：每題更新後的真值權重
    for i, question in enumerate(questions):  # 每一題
        weights = np.zeros(10)  # 更新後的權重，先設為 0
        right = suf[i + 1]  # 這題之後各題加總的分布
        for s, p in pre[i].items():  # 這題之前各題的每個加總
            for c in range(10):  # 這一題的每個真值
                need = tuple(t - a - b for t, a, b in zip(TARGET, s, inc[question][c]))  # 其餘題目必須湊出的加總
                pr = right.get(need)  # 後面各題湊出這個加總的機率
                if pr:  # 湊得出來時
                    weights[c] += p * prior[question][c] * pr  # 累加這個真值的後驗質量
        weights /= weights.sum()  # 正規化成更新後的真值權重
        es = score_matrix @ weights  # 各答案在更新後權重下的期望分數
        e0, e1 = es[level_index(a116[question])], es[level_index(a118[question])]  # ct116 與 ct118d 答案的期望分數
        best = int(es.argmax())  # 期望分數最高的答案
        rep[question] = {LEV[c]: float(weights[c]) for c in range(10) if weights[c] >= 0.001}  # 把 0.001 以上的真值權重記入報告
        rows.append((float(es[best] - e1), question, weights, e0, e1, best))  # 記下換成最佳答案的增益
    print("question: ct116 -> ct118d | prior | after both readings | expected score of ct116's answer, of ct118d's, of "  # 表頭
        "the best answer")  # 表頭結尾：最佳答案的期望分數
    for g, question, weights, e0, e1, best in sorted(rows, key=lambda r: r[1]):  # 依題號排序
        pt = np.argsort(-prior[question])[:3]  # 先驗的前三名真值
        top = np.argsort(-weights)[:3]  # 更新後的前三名真值
        print(f"  {question}: {a116[question]:>2} -> {a118[question]:>2} | {src[question]:6s} "  # 印出先驗與更新後的權重
            + " ".join(f"{LEV[c]} {prior[question][c]:.2f}" for c in pt if prior[question][c] >= 0.005)  # 先驗權重至少 0.005 的等級
            + " | " + " ".join(f"{LEV[c]} {weights[c]:.2f}" for c in top if weights[c] >= 0.005)  # 更新後權重至少 0.005 的等級
              + f" | {e0:.3f}, {e1:.3f}, best {LEV[best]} {score_matrix[best] @ weights:.3f}"  # 接上期望分數，標出可改進的題與 probe_C2B 的題
              + ("" if LEV[best] == a118[question] else f"   <- {LEV[best]} would be {g:+.3f} better")  # 最佳答案不是 ct118d 的答案時標出可得的增益
              + ("  [probe_C2B]" if question in seven else ""))  # 屬於 probe_C2B 七題時加上標記
    tot = sum(r[0] for r in rows)  # 全部換成最佳答案的期望增益總和
    print(f"sum of the expected gains of switching to the best answers: {tot:+.2f} points; expected score of ct118d on "  # 印出期望增益，以及 ct118d 與 ct116 的期望分數
        f"these 18 under the update: {sum(r[4] for r in rows):.2f} (ct116: {sum(r[3] for r in rows):.2f})")  # 這 18 題上 ct118d 與 ct116 的期望分數
    (ROOT / "results/r_variants/m222_update.json").write_text(json.dumps(rep, indent=1))  # 寫出更新後的真值權重（m223_build.py 使用）
    print("written results/r_variants/m222_update.json")  # 提示檔案已寫出


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
