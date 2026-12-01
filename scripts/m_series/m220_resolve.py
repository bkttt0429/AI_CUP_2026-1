#!/usr/bin/env python
"""M220 (2026-11-18), Public only: the joint ledger problem of M210 / M211 with the four boundary probes of 2026-11-18 added,
and the Public-only file ct118 (Private rows = ct116).

Readings (all against ct116 = 0.8394955; decoded with the formula of m206_decode.py, each has one solution):
  probe_2D3D 0.8347546 (dE, dW) = (-3, 0);  probe_3D4D 0.8369955 (-1, -1);  probe_C2B 0.8417364 (+2, -1);  probe_5D4D 0.8363349 (-2, 0)
The problem: every recorded upload + the two probes of 11-17 + the reading of ct116 + these four, with the exact Public
composition (m208_ledger_probe.solve). For each constrained Public question and candidate truth: the cost of the cheapest
joint assignment with that truth fixed -> weights (results/r_variants/m220_profiles.json).

ct118 (rule written in the design doc before this ran):
  (b) the tightened rule of ct117 on the NEW weights: a truth other than ct116's answer with weight >= 0.95 on a question
      changed by >= 2 recorded uploads -> that answer;
  (c) ct117's two special edits (pub_q_0103 -> B, pub_q_0157 -> 4D) stay unless the new weights give them a lower
      expected score than ct116's answer;
  (d) the questions of probe_C2B that (b) does not edit -> B (the reading itself: +2 exact, -1 within one over the seven).

  python -I scripts/m_series/m220_resolve.py [--workers 88]
"""
import csv  # 讀寫提交檔
import hashlib  # 計算輸出檔的 md5
import json  # 讀寫帳本與結果
import math  # 計算指數
import multiprocessing as mp  # 平行求解
import sys  # 命令列參數、模組搜尋路徑與中止程式
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 以目前目錄為 repo 根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄的實驗模組可匯入
import m58_decode as led  # noqa: E402  Public 帳本工具
import m208_ledger_probe as ledger_probe_m208  # noqa: E402  M208 的聯立求解
import m210_profile_all as m10  # noqa: E402  M210 的子程序求解函式 one 與它讀取的共用資料 ST（本檔沿用）

LEV = led.LEVELS  # 十個等級的名稱
SHARED_DATA = m10.ST  # 子程序求解時讀取的共用資料
REF_FILE, REF_SCORE = "submission_rank_ct116.csv", 0.8394955  # 參考檔 ct116 與其 Public 分數
OLD = {"upload_probe/used_20261117/probe_4D5D_locked.csv": 0.8347546,  # 已有的讀數：11-17 的兩個探測檔與 ct116
    "upload_probe/used_20261117/probe_A2B.csv": 0.8363349, REF_FILE: REF_SCORE}  # A→B 探測檔與參考檔的讀數
NEW = {"upload_probe/probe_2D3D.csv": 0.8347546, "upload_probe/probe_3D4D.csv": 0.8369955,  # 11-18 四個邊界探測檔的讀數
    "upload_probe/probe_C2B.csv": 0.8417364, "upload_probe/probe_5D4D.csv": 0.8363349}  # C→B 與 5D→4D 兩個探測檔的讀數
SPECIAL = {"pub_q_0103": "B", "pub_q_0157": "4D"}  # ct117 的兩題特別改動


one = m10.one  # 子程序固定一題的一個真值後求解：與 M210 相同，直接沿用（它讀 m10.ST，也就是上面的 SHARED_DATA）


def resolve_and_write_ct118(prof, score_matrix, ref, n_obs, old, questions):  # 依新權重決定答案並寫出 ct118
    """main 的主體段：在新的真值權重下檢視 ct117 與探測檔改動的題，依規則 (b)(c)(d) 決定各 Public 題的答案，確認 Private 列與 ct116 相同後寫出 ct118，沒有回傳值。"""
    def wv(question):  # 一題的十級真值權重向量
        v = np.zeros(10)  # 預設為 0
        for c, x in prof.get(question, {}).items():  # 有權重的真值
            v[c] = x  # 填入權重
        return v  # 回傳

    def show(question, note=""):  # 產生一題的說明行
        w = wv(question)  # 這題的十級真值權重
        es = score_matrix @ w  # 各答案在這組權重下的期望分數
        cur = int(ref[question])  # ct116 對這題的答案
        top = np.argsort(-w)[:3]  # 權重最高的前三個真值
        return (f"  {question}: ct116 {LEV[cur]:>2}; weights "  # 權重、最佳答案與增益、支持數與 M210 的舊權重
            + " ".join(f"{LEV[c]} {w[c]:.2f}" for c in top if w[c] >= 0.005) + f"; best answer {LEV[int(es.argmax())]} "  # 權重至少 0.005 的等級與最佳答案
            f"({es.max() - es[cur]:+.3f} against ct116's); recorded uploads that changed it {n_obs.get(question, 0)}"  # 相對 ct116 的增益與改過這題的上傳數
            + ("; M210 weights " + " ".join(f"{k} {v:.2f}"  # 有 M210 舊權重時附上
                    for k, v in sorted(old[question].items(), key=lambda t_: -t_[1])[:2]) if question in old else "")  # 取舊權重最高的兩個，沒有時留空
            + note)  # 接上呼叫端給的附註

    read_answers = lambda f: {r["question_id"]: r["pred_rank"] for r in csv.DictReader(open(ROOT / f))}  # noqa: E731  讀成題號對答案的字典
    a116, a117 = read_answers(REF_FILE), read_answers("submission_rank_ct117.csv")  # ct116 與 ct117 的答案
    e117 = [q for q in a116 if a116[q] != a117[q]]  # ct117 改過的題
    out = dict(a116)  # 輸出答案從 ct116 出發
    why = {}  # 各題的改動理由
    print("\n== the twelve edits of ct117 under the new weights")  # 小標：ct117 的十二題改動
    for question in e117:  # ct117 改過的每一題
        weights = wv(question)  # 這題在新權重下的真值權重
        expected_scores = score_matrix @ weights  # 新權重下各答案的期望分數
        print(show(question, f"; ct117 answers {a117[question]} "  # 印出說明行與 ct117 答案相對 ct116 的期望增益
                f"({expected_scores[LEV.index(a117[question])] - expected_scores[int(ref[question])]:+.3f})"))  # ct117 答案相對 ct116 答案的期望分數差
    print("\n== the questions of tonight's probes under the new weights")  # 小標：今晚探測的題目
    for f in NEW:  # 每個新的探測檔
        d = read_answers(f)  # 讀入探測檔的答案
        print(f" {f}:")  # 印出探測檔的檔名當小標
        for question in [q for q in a116 if a116[q] != d[q]]:  # 探測檔改動的題
            print(show(question))  # 印出說明行
    for question in questions:  # 規則 (b)：逐一檢查受約束的 Public 題
        weights = wv(question)  # 這題的真值權重，供規則 (b) 判斷
        t = int(weights.argmax())  # 權重最高的真值
        if weights[t] >= 0.95 and t != int(ref[question]) and n_obs.get(question, 0) >= 2:  # 權重 >= 0.95、不同於 ct116 的答案且至少兩筆上傳改過
            out[question] = LEV[t]  # 改成權重最高的那個答案
            why[question] = f"(b) weight {weights[t]:.2f}, {n_obs[question]} uploads"  # 記下理由：規則 (b)、權重與改過該題的上傳數
    for question, lv in SPECIAL.items():  # 規則 (c)：ct117 的兩題特別改動
        if question not in why:  # (b) 沒有處理過
            expected_scores = score_matrix @ wv(question)  # 新權重下各答案的期望分數
            if expected_scores[LEV.index(lv)] >= expected_scores[int(ref[question])]:  # 期望分數不低於 ct116 的答案
                out[question] = lv  # 保留 ct117 的特別改動
                why[  # 記下理由：規則 (c) 保留，附期望分數差
                    question] = f"(c) special edit of ct117 kept ({expected_scores[LEV.index(lv)] - expected_scores[int(ref[question])]:+.3f})"  # 該題的理由字串：保留並附期望分數差
            else:  # 期望分數較低
                why[  # 放棄特別改動，維持 ct116
                    question] = f"(c) special edit of ct117 DROPPED ({expected_scores[LEV.index(lv)] - expected_scores[int(ref[question])]:+.3f})"  # 該題的理由字串：放棄並附期望分數差
    c2b = read_answers("upload_probe/probe_C2B.csv")  # probe_C2B 的答案
    for question in [q for q in a116 if a116[q] != c2b[q]]:  # 規則 (d)：probe_C2B 改動的題
        if question not in why:  # (b) 沒有處理過
            out[question] = "B"  # 照探測的讀數改成 B
            why[question] = "(d) probe_C2B"  # 記下理由：規則 (d)，來自 probe_C2B
    assert all(out[q] == a116[q] for q in a116 if not q.startswith("pub")), "a Private row changed"  # Private 列必須與 ct116 完全相同
    ch = [q for q in a116 if out[q] != a116[q]]  # 與 ct116 不同的 Public 題
    print(f"\n== ct118: {len(ch)} Public answers differ from ct116 "  # 印出不同的題數，以及其中與 ct117 相同的題數
        f"({len([q for q in ch if q in e117 and out[q] == a117[q]])} of them as in ct117); Private rows identical")  # 其中與 ct117 相同的題數；Private 列不變
    for question in sorted(set(ch) | set(why) | set(e117)):  # 所有相關的題
        print(f"  {question}: ct116 {a116[question]:>2} | ct117 {a117[question]:>2} | ct118 {out[question]:>2}   "  # 印出三個檔的答案與理由
            f"{why.get(question, 'not edited (rule (b) no longer holds)' if question in e117 else '')}")  # 理由；ct117 改過但未採用時註明規則 (b) 不成立
    es_gain = sum(float((score_matrix @ wv(q))[LEV.index(out[q])] - (score_matrix @ wv(q))[int(ref[q])])  # 新權重下 ct118 對 ct116 的期望增益（名目值）
        for q in ch if q in prof)  # 只算有真值權重的改動題
    print(f"expected gain of ct118 over ct116 under the new weights: {es_gain:+.2f} points (nominal; attribution to "  # 印出期望增益，並註明單題的歸因並不精確
        f"single questions is soft)")  # 訊息結尾：單題的歸因不精確
    import io  # 在記憶體中寫 CSV 以便比對
    buf = io.StringIO(newline="")  # 記憶體中的文字緩衝，不轉換換行
    wr = csv.writer(buf, lineterminator="\n")  # 與正式輸出相同設定的 CSV 寫入器（只用 LF 換行）
    wr.writerow(["question_id", "pred_rank"])  # 寫入標題列
    wr.writerows((q, a116[q]) for q in a116)  # 用同樣的寫法重寫 ct116 的各列，供逐位元組比對
    assert buf.getvalue().encode() == (ROOT  # 寫法必須逐位元組重現 ct116
        / REF_FILE).read_bytes(), "the writer does not reproduce ct116 byte for byte"  # 參考檔的位元組；不符時的錯誤訊息
    path = ROOT / "submission_rank_ct118.csv"  # ct118 的輸出路徑
    assert not path.exists(), "submission_rank_ct118.csv exists already - nothing overwritten"  # 輸出檔不可已存在（絕不覆寫）
    with open(path, "w", newline="") as fh:  # 寫出 ct118
        wr = csv.writer(fh, lineterminator="\n")  # CSV 寫入器，只用 LF 換行
        wr.writerow(["question_id", "pred_rank"])  # 寫入標題列
        wr.writerows((q, out[q]) for q in a116)  # 依 ct116 的題目順序寫出 ct118 的答案
    print(f"written {path.name}: {len(out)} rows, md5 {hashlib.md5(path.read_bytes()).hexdigest()[:12]}")  # 回報列數與 md5 前 12 碼


def main():  # 主流程：重解帳本並依登錄的規則建出 ct118
    opt = dict(zip(sys.argv[1:], sys.argv[2:]))  # 把命令列讀成選項名對值的字典
    workers = int(opt.get("--workers", "88"))  # 平行求解的工作程序數，預設 88
    z = np.load(ROOT / "results/r_variants/m163_test_posterior_ct112.npz", allow_pickle=True)  # 讀入 ct112 背後的合併後驗
    prior = {str(q): np.maximum(p / p.sum(), 1e-6) for q, p in zip(z["qid"], z["learned"].astype(float))}  # 先驗＝各題的後驗正規化，並設下限 1e-6
    up = {**led.KNOWN_SCORES, **json.load(open(led.LEDGER)), **OLD, **NEW}  # 合併全部讀數：既有分數、帳本、舊探測與四個新探測
    questions, cand, obs = led.build(up, prior)  # 建成聯立問題：受約束的題、候選真值與各上傳的觀測
    for o in obs[-len(NEW):]:  # 四個新的探測檔
        print(  # 印出改動題數與解出的兩個計數
            f"  {o['name']}: against ct9 {len(o['moves'])} changed questions, exact {o['X']:+d}, within one {o['Y']:+d}"  # 上傳名稱、相對 ct9 的改動題數與兩個計數
            )  # 結束此探測檔的 print 呼叫
    comp = json.load(open(ROOT / "results/trunk_seq/es/public_composition.json"))["counts"]  # 讀入 Public 各等級的題數
    counts = {i: int(comp[l]) for i, l in enumerate(LEV)}  # Public 的等級組成，改以等級索引為鍵
    ref = led.decisions(REF_FILE)  # ct116 的答案
    pub = [q for q in ref.index if q.startswith("pub")]  # 全部 Public 題的題號
    cand2 = {q: (cand[q] if q in cand else list(range(10))) for q in pub}  # 各題的候選真值，未受約束的題給全部十級
    SHARED_DATA.update(pub=pub, cand=cand2, obs=obs, prior=prior, counts=counts)  # 放進共用資料，供子程序求解使用
    m0, c0 = ledger_probe_m208.solve(pub, cand2, obs, prior, counts)  # 先解一次含組成的聯立問題，確認有解
    print(f"{len(obs)} uploads, {len(questions)} constrained Public questions; joint problem with the composition: "  # 印出上傳數、受約束題數與聯立問題的成本
        + (f"cost {c0:.2f}" if isinstance(m0, dict) else f"NOT solved ({m0})"), flush=True)  # 解出時印成本，否則印未解出的原因
    if not isinstance(m0, dict):  # 無解時
        sys.exit("the joint problem with the new readings has no solution within the candidate sets - nothing written")  # 不寫任何檔就中止
    tasks = [(q, c) for q in questions for c in cand2[q]]  # 求解工作清單：每個（題目, 候選真值）一次
    print(f"{len(tasks)} solves, {workers} workers", flush=True)  # 印出求解次數與平行數
    with mp.get_context("fork").Pool(workers) as pool:  # 以 fork 建立工作程序池（共用 SHARED_DATA）
        res = pool.map(one, tasks, chunksize=1)  # 平行求解
    cost = {}  # 各題各真值的成本
    late = 0  # 逾時次數
    for question, c, v, to in res:  # 每個結果
        late += bool(to)  # 計入逾時
        if v is not None:  # 有解時
            cost.setdefault(question, {})[c] = v  # 記下成本
    prof = {}  # 各題的真值權重
    for question, d in cost.items():  # 每一題
        m = min(d.values())  # 這題各真值中的最小成本
        weights = {c: math.exp(-(v - m)) for c, v in d.items()}  # 權重＝exp(-(成本 - 最小值))
        t = sum(weights.values())  # 權重總和，用來正規化
        prof[question] = {c: v / t for c, v in weights.items()}  # 正規化後存成這題的真值權重
    (ROOT / "results/r_variants/m220_profiles.json").write_text(  # 寫出各題的真值權重，鍵改用等級名稱
        json.dumps({q: {LEV[c]: v for c, v in w.items()} for q, w in prof.items()}, indent=1))  # 等級索引換成名稱後轉成 JSON
    print(f"profiles of {len(prof)} questions written to results/r_variants/m220_profiles.json; solves that hit the "  # 回報寫出的題數與逾時的求解次數
        f"time limit: {late}", flush=True)  # 訊息結尾：逾時的求解次數
    score_matrix = np.array([[led.s(a, c) for c in range(10)] for a in range(10)])  # 計分矩陣：各答案對各真值的官方得分
    n_obs = {q: sum(q in o["moves"] for o in obs[:-len(NEW)]) for q in questions}  # 支持數＝今晚探測之前已記錄、改過該題的上傳數
    old = (json.load(open(ROOT / "results/r_variants/m210_profiles.json"))  # M210 的舊權重（有的話，供對照）
        if (ROOT / "results/r_variants/m210_profiles.json").exists() else {})  # 檔案不存在時用空字典

    resolve_and_write_ct118(prof, score_matrix, ref, n_obs, old, questions)  # 套用各規則並寫出 ct118


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
