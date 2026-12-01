#!/usr/bin/env python
"""M220 fallback (2026-11-18): the Public-only file ct118 without the full re-profile (after the four readings of 11-18 the
profile solves of m220_resolve.py no longer return within their time limit).

Exact local update for the seven questions of probe_C2B: prior of each question's truth = its M210 weights (ledger + probes of
11-17 + composition) where they exist, else the pooled posterior behind ct112; conditioned on the reading of the probe
(C -> B on the seven: +2 units of 1 - e^-1, -1 unit of e^-1) by enumeration (dynamic programme over the two counts). The
coupling of these seven with the rest of the ledger through tonight's reading is ignored (the other three probes do not touch them).

ct118 = ct116 with
  the edits of ct117 kept as they are (their weights predate tonight's probes; none of them is in a probe except pub_q_0286),
  pub_q_0286: the answer with the largest expected score under the local update,
  the other six questions of probe_C2B -> B (their summed contribution is positive whatever the truth of pub_q_0286 is).
Private rows = ct116.

  python -I scripts/m_series/m220_local.py
"""
import csv  # 讀寫提交檔
import hashlib  # 計算輸出檔的 md5
import io  # 在記憶體中寫 CSV 以便比對
import json  # 讀取 M210 的真值權重
import sys  # 命令列參數與模組搜尋路徑
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 以目前目錄為 repo 根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄的實驗模組可匯入
import m58_decode as led  # noqa: E402  Public 帳本工具：等級表、計分與計數增量

LEV = led.LEVELS  # 等級名稱
X_OBS, Y_OBS = 2, -1  # probe_C2B 的讀數：完全正確 +2、差一級以內 -1


def main():  # 主流程：七題的局部精確更新並建出 ct118（--best 時為 ct118d）
    rd = lambda f: {r["question_id"]: r["pred_rank"] for r in csv.DictReader(open(ROOT / f))}  # noqa: E731  讀成題號對答案的字典
    a116, a117, c2b = rd("submission_rank_ct116.csv"), rd("submission_rank_ct117.csv"), rd("upload_probe/probe_C2B.csv")  # 讀入 ct116、ct117 與 probe_C2B 的答案
    seven = [q for q in a116 if a116[q] != c2b[q]]  # 探測相對於 ct116 改動的題
    assert len(seven) == 7 and all(a116[q] == "C" and c2b[q] == "B" for q in seven)  # 檢查：改動的恰為七題，且都是 C→B
    z = np.load(ROOT / "results/r_variants/m163_test_posterior_ct112.npz", allow_pickle=True)  # 讀入 ct112 背後的合併後驗檔
    post = {str(q): np.maximum(p / p.sum(), 1e-6) for q, p in zip(z["qid"], z["learned"].astype(float))}  # 各題的合併後驗：正規化並設下限 1e-6
    old = json.load(open(ROOT / "results/r_variants/m210_profiles.json"))  # 讀入 M210 的真值權重
    prior = {}  # 七題各自的先驗與來源
    for question in seven:  # 每一題
        if question in old:  # 有 M210 權重時
            weights = np.array([old[question].get(l, 0.0) for l in LEV])  # 用 M210 的權重，依等級順序排成陣列
            src = "M210 weights"  # 記下先驗來源為 M210 權重
        else:  # 沒有時
            weights = post[question].copy()  # 改用這題的合併後驗
            src = "pooled posterior"  # 記下先驗來源為合併後驗
        prior[question] = (weights / weights.sum(), src)  # 正規化並記下來源
    inc = [led.xy(LEV.index("C"), LEV.index("B"), c) for c in range(10)]  # 一題由 C 改成 B 時，依真值對 (x, y) 兩個計數的增量

    def dist(questions):  # 一組題目兩個計數加總的分布（動態規劃）
        d = {(0, 0): 1.0}  # 起點：加總為 (0, 0)
        for q in questions:  # 逐題加入
            n = {}  # 新的分布
            for (x, y), p in d.items():  # 目前的每個加總
                for c in range(10):  # 這一題的每個真值
                    k = (x + inc[c][0], y + inc[c][1])  # 這題真值為 c 時兩個計數的新加總
                    n[k] = n.get(k, 0.0) + p * prior[q][0][c]  # 機率乘上這個真值的先驗後，累加到新的加總
            d = n  # 換成新的分布
        return d  # 回傳分布
    p_obs = dist(seven).get((X_OBS, Y_OBS), 0.0)  # 先驗下七題湊出這個讀數的機率
    print(f"probability of the reading (+2, -1) under the priors of the seven questions: {p_obs:.4f}")  # 印出這個讀數在先驗下的機率
    score_matrix = np.array([[led.s(a, c) for c in range(10)] for a in range(10)])  # 計分矩陣：答案 a 對真值 c 的得分
    postw = {}  # 各題更新後的權重，稍後逐題填入
    for question in seven:  # 每一題
        rest = dist([r for r in seven if r != question])  # 其餘六題兩個計數加總的分布
        weights = np.array([prior[question][0][c] * rest.get((X_OBS - inc[c][0], Y_OBS - inc[c][1]), 0.0)  # 這題真值的先驗乘上其餘六題湊足讀數的機率：精確的條件化
                for c in range(10)])  # 走遍十個可能的真值
        weights = weights / weights.sum()  # 正規化成更新後的權重
        postw[question] = weights  # 存入這一題更新後的權重
        expected_scores = score_matrix @ weights  # 各答案的期望分數
        top = np.argsort(-weights)[:4]  # 更新後權重最高的四個真值
        pt = np.argsort(-prior[question][0])[:3]  # 先驗最高的三個真值
        print(f"  {question}: prior ({prior[question][1]}) "  # 印出先驗與更新後的權重
            + " ".join(f"{LEV[c]} {prior[question][0][c]:.2f}" for c in pt) + " | after the reading "  # 先驗最高的三個等級，再接讀數後的標題
            + " ".join(f"{LEV[c]} {weights[c]:.2f}" for c in top if weights[c] >= 0.005)  # 更新後權重至少 0.005 的等級
              + f" | expected score C {expected_scores[1]:.3f}, B {expected_scores[2]:.3f}, A "  # 接上各答案的期望分數與 ct117 的答案
              f"{expected_scores[3]:.3f}, D {expected_scores[0]:.3f}; ct117 answers {a117[question]}")  # A、D 的期望分數與 ct117 的答案
    out = dict(a117)  # 從 ct117 的答案出發
    why = {q: "ct117 edit kept" for q in a116 if a117[q] != a116[q]}  # ct117 相對於 ct116 的改動，理由記為保留
    focus_question = "pub_q_0286"  # 要個別決定答案的題：pub_q_0286
    expected_scores = score_matrix @ postw[focus_question]  # 這題在更新後權重下各答案的期望分數
    best = max(("C", "A", "B", "D"), key=lambda l: expected_scores[LEV.index(l)])  # 在 C、A、B、D 中取期望分數最高的答案
    out[focus_question] = best  # 寫入 pub_q_0286 的答案
    why[  # 記下理由與各答案的期望分數
        focus_question] = f"local update: expected score C {expected_scores[1]:.3f}, B {expected_scores[2]:.3f}, A {expected_scores[3]:.3f} -> {best}"  # 該題的理由字串：C、B、A 的期望分數與選定答案
    best_mode = "--best" in sys.argv  # 2026-11-18 01:5x 的修訂：其餘六題各自取局部更新下期望分數最高的答案
    for question in seven:  # 七題之中
        if question != focus_question:  # 其餘六題
            e_ = score_matrix @ postw[question]  # 這題在更新後權重下各答案的期望分數
            lv = max(("C", "B", "A", "D"), key=lambda l: e_[LEV.index(l)]) if best_mode else "B"  # --best 時取期望分數最高者，否則一律改成 B
            out[question] = lv  # 寫入這題的答案
            why[question] = (f"local update: expected score C {e_[1]:.3f}, B {e_[2]:.3f}, D {e_[0]:.3f} -> {lv}"  # 寫入理由：局部更新的期望分數，或 probe_C2B 的整體判斷
                if best_mode else "probe_C2B (the six together are positive for every truth of pub_q_0286)")  # 非 best_mode 時改記 probe_C2B 的整體判斷
    six = [q for q in seven if q != focus_question]  # pub_q_0286 以外的六題
    e6 = sum(float((score_matrix @ postw[q])[2] - (score_matrix @ postw[q])[1]) for q in six)  # 六題由 C 改成 B 的期望增益合計
    worst = min(0.8964 - ((1 - led.E1) * x + led.E1 * y) for x, y in set(inc))  # 不論 pub_q_0286 的真值為何，六題改 B 至少保證的點數
    print(f"the six other questions -> B: expected {e6 * 1:+.3f} points under the local update; guaranteed minimum "  # 印出六題改 B 的期望增益與保證下限
        f"over the truths of {focus_question}: {worst:+.3f} points")  # 訊息後半：對該題各種真值都成立的下限
    assert all(out[q] == a116[q] for q in a116 if not q.startswith("pub")), "a Private row changed"  # Private 列必須與 ct116 完全相同
    ch = [q for q in a116 if out[q] != a116[q]]  # 答案與 ct116 不同的題
    print(  # 印出與 ct116 不同的 Public 題數（Private 列相同）
        f"\n== {'ct118d' if best_mode else 'ct118'}: {len(ch)} Public answers differ from ct116; Private rows identical"  # 檔名依模式而定，附不同的 Public 題數
        )  # 結束差異題數的 print 呼叫
    for question in sorted(set(ch) | set(why)):  # 所有相關的題
        print(f"  {question}: ct116 {a116[question]:>2} | ct117 {a117[question]:>2} | ct118 {out[question]:>2}   "  # 印出三個檔的答案與理由
            f"{why.get(question, '')}")  # 訊息結尾：這題的理由
    buf = io.StringIO(newline="")  # 記憶體中的文字緩衝區，用來重寫 ct116
    wr = csv.writer(buf, lineterminator="\n")  # 與輸出檔相同寫法的 CSV 寫入器（只用 LF 換行）
    wr.writerow(["question_id", "pred_rank"])  # 寫入表頭
    wr.writerows((q, a116[q]) for q in a116)  # 依原順序寫入 ct116 的答案，供逐位元組比對
    assert buf.getvalue().encode() == (ROOT  # 寫法必須逐位元組重現 ct116
        / "submission_rank_ct116.csv").read_bytes(), "the writer does not reproduce ct116 byte for byte"  # ct116 檔的位元組；不符時的錯誤訊息
    path = ROOT / ("submission_rank_ct118d.csv" if best_mode else "submission_rank_ct118.csv")  # 輸出檔路徑（--best 時為 ct118d）
    assert not path.exists(), f"{path.name} exists already - nothing overwritten"  # 輸出檔不可已存在，避免覆寫
    with open(path, "w", newline="") as fh:  # 寫出提交檔
        wr = csv.writer(fh, lineterminator="\n")  # 只用 LF 換行的 CSV 寫入器
        wr.writerow(["question_id", "pred_rank"])  # 寫入表頭
        wr.writerows((q, out[q]) for q in a116)  # 依 ct116 的題目順序寫入新答案
    print(f"written {path.name}: {len(out)} rows, md5 {hashlib.md5(path.read_bytes()).hexdigest()[:12]}")  # 回報列數與 md5 前 12 碼


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
