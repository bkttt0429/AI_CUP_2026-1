#!/usr/bin/env python
"""M210 (2026-11-17), Public only: truth weights of every Public question that some upload has constrained, under the ledger
+ the two probes of M206 + the exact Public composition (the joint problem of m208_ledger_probe.py), in parallel.

For each such question and each candidate truth: the cost of the cheapest joint assignment with that truth fixed; weights =
exp(-(cost - min)), normalised. Output: results/r_variants/m210_profiles.json {question: {level: weight}} and a table of the
questions where an answer other than the reference file's has a larger expected score.

  python -I scripts/m_series/m210_profile_all.py [--ref submission_rank_ct116.csv] [--workers 44]
"""
import json  # 讀寫帳本與結果
import math  # 計算指數
import multiprocessing as mp  # 平行求解
import sys  # 命令列參數與模組搜尋路徑
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 以目前目錄為 repo 根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄的實驗模組可匯入
import m58_decode as led  # noqa: E402  Public 帳本工具
import m208_ledger_probe as ledger_probe_m208  # noqa: E402  M208 的聯立求解與兩個探測檔的讀數

LEV = led.LEVELS  # 等級名稱，沿用帳本工具的定義
ST = {}  # 分叉前放好、子程序共用的問題資料


def one(task):  # 子程序：固定一題的一個真值後求解
    q, c = task  # 拆出要固定的題目與真值
    a_, cost = ledger_probe_m208.solve(ST["pub"], ST["cand"], ST["obs"],  # 固定（題目, 真值）求最便宜的聯立解，限時 150 秒
        ST["prior"], ST["counts"], fix=(q, c), time_limit=150)  # 先驗、計數、固定的（題目, 真值）與時限
    return q, c, (cost if isinstance(a_, dict) else None), (a_ == "timeout")  # 回傳成本（無解為 None）與是否逾時


def main():  # 主流程：平行剖析每一個受約束的 Public 題
    opt = dict(zip(sys.argv[1:], sys.argv[2:]))  # 各 --選項 的值
    ref_file = opt.get("--ref", "submission_rank_ct116.csv")  # 參考檔，預設 ct116
    workers = int(opt.get("--workers", "44"))  # 平行數，預設 44
    z = np.load(ROOT / "results/r_variants/m163_test_posterior_ct112.npz", allow_pickle=True)  # 讀入 ct112 背後的合併後驗
    prior = {str(q): np.maximum(p / p.sum(), 1e-6) for q, p in zip(z["qid"], z["learned"].astype(float))}  # 先驗＝各題正規化後的合併後驗，下限 1e-6
    up = {**led.KNOWN_SCORES, **json.load(open(led.LEDGER)), **ledger_probe_m208.PROBES}  # 帳本的已知分數加上兩個探測檔的讀數
    qs, cand, obs = led.build(up, prior)  # 由帳本建出受約束的題目、候選真值與觀測
    comp = json.load(open(ROOT / "results/trunk_seq/es/public_composition.json"))["counts"]  # 讀入 Public 的等級組成
    counts = {i: int(comp[l]) for i, l in enumerate(LEV)}  # 各等級索引對應的 Public 題數
    ref = led.decisions(ref_file)  # 參考檔的答案
    pub = [q for q in ref.index if q.startswith("pub")]  # 全部 Public 題
    cand2 = {q: (cand[q] if q in cand else list(range(10))) for q in pub}  # 各題的候選真值，沒受約束的題十個等級都可
    ST.update(pub=pub, cand=cand2, obs=obs, prior=prior, counts=counts)  # 放進子程序共用的資料
    tasks = [(q, c) for q in qs for c in cand2[q]]  # 每個（題目, 候選真值）求解一次的工作清單
    print(f"{len(qs)} constrained Public questions, {len(tasks)} solves, {workers} workers", flush=True)  # 印出受約束題數、求解次數與平行數
    with mp.get_context("fork").Pool(workers) as pool:  # 以 fork 建立工作程序池（共用 ST）
        res = pool.map(one, tasks, chunksize=1)  # 平行求解
    cost = {}  # 各題各真值的成本
    late = 0  # 逾時次數
    for question, truth, value, to in res:  # 每個結果
        late += bool(to)  # 計入逾時
        if value is not None:  # 有解時
            cost.setdefault(question, {})[truth] = value  # 記下成本
    prof = {}  # 各題的真值權重
    for question, d in cost.items():  # 每一題
        m = min(d.values())  # 這一題各真值成本的最小值
        w = {c: math.exp(-(v - m)) for c, v in d.items()}  # 權重＝exp(-(成本 - 最小值))
        t = sum(w.values())  # 權重總和
        prof[question] = {c: v / t for c, v in w.items()}  # 正規化後存成這一題的真值權重
    (ROOT / "results/r_variants/m210_profiles.json").write_text(  # 寫出各題的真值權重（等級索引換成名稱）
        json.dumps({q: {LEV[c]: v for c, v in w.items()} for q, w in prof.items()}, indent=1))  # 等級索引換成名稱後轉成 JSON
    print(f"profiles of {len(prof)} questions written to results/r_variants/m210_profiles.json; solves that hit the "  # 回報寫出的題數與逾時的求解次數
        f"time limit: {late}", flush=True)  # 訊息結尾：逾時的求解次數
    S = np.array([[led.s(a, c) for c in range(10)] for a in range(10)])  # 計分矩陣：答案 a、真值 c 的得分
    rows = []  # 比較表的各列
    for question, w in prof.items():  # 每一題
        wv = np.zeros(10)  # 十個等級的權重向量
        for truth, value in w.items():  # 每個有權重的真值
            wv[truth] = value  # 填入權重
        es = S @ wv  # 各答案的期望分數
        cur = int(ref[question])  # 參考檔目前的答案
        best = int(es.argmax())  # 期望分數最高的答案
        rows.append((float(es[best] - es[cur]), question, cur, best, float(wv[best]), float(wv[cur])))  # 記下期望增益、題號、兩個答案與各自的真值權重
    rows.sort(reverse=True)  # 依期望增益由大到小排序
    print(f"questions where another answer has a larger expected score than {ref_file} (gain, question, answer -> "  # 印出比較表的表頭
        f"better answer, weight of the better answer as the truth, weight of the current answer):")  # 表頭後半：較佳答案與現答案的真值權重
    tot = 0.0  # 列出項目的期望增益合計
    for g, question, cur, best, wb, wc in rows:  # 每一題
        if best != cur and g > 0.02:  # 換答案的期望增益超過 0.02 才列出
            tot += g  # 累計列出項目的期望增益
            print(f"  {g:+.3f}  {question}: {LEV[cur]} -> {LEV[best]}   truth {LEV[best]} {wb:.2f}, {LEV[cur]} "  # 印出增益、答案變化、真值權重與合併後驗前三名
                f"{wc:.2f}; pooled posterior " + " ".join(f"{LEV[c]} {prior[question][c]:.2f}"  # 現答案的權重與合併後驗的標題
                    for c in np.argsort(-prior[question])[:3]))  # 取後驗最高的三個等級
    print(f"sum of the expected gains listed: {tot:+.2f} points")  # 印出合計


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
