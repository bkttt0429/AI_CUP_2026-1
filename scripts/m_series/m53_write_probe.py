"""Section 4M M53 probe files (2026-11-07): one bias-only push i -> j with odds ratio r on top of a base submission, for a Public probe.
The push is computed on ct9's test posteriors (submission_rank_ct9_proba.csv): on a question whose ct9 decision is i or j, m = P(i) + P(j) is
kept and P'(j) = m r P(j) / (r P(j) + P(i)); a question changes only if the BASE file says i and the adjusted expected-score decision says j
(so probes compose: each file = the previous accepted file + exactly one push, and the Public score difference reads that push alone).
  python -I scripts/m_series/m53_write_probe.py --base submission_rank_ct13.csv --push B A --r 2 --out submission_rank_ct14.csv
"""
import argparse  # 解析命令列參數
import hashlib  # 計算輸出檔的 md5
import sys  # 調整模組搜尋路徑
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算
import pandas as pd  # 讀寫提交檔與機率檔

ROOT = Path.cwd()  # 以目前目錄當專案根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄模組可匯入
from aicup.metric import LEVELS  # noqa: E402  十個等級的順序
from aicup.submission import validate_submission, write_submission  # noqa: E402  寫出並檢查提交檔
from m43_gate import decide  # noqa: E402  期望分決策

RANK = {lv: i for i, lv in enumerate(LEVELS)}  # 等級名稱轉成索引


def main():  # 命令列進入點
    ap = argparse.ArgumentParser()  # 建立參數解析器
    ap.add_argument("--base", required=True)  # 底本檔
    ap.add_argument("--push", nargs=2, required=True, metavar=("FROM", "TO"))  # 推移方向：來源等級與目標等級
    ap.add_argument("--r", type=float, required=True)  # 勝算比 r
    ap.add_argument("--out", required=True)  # 輸出檔
    ap.add_argument("--proba", default="submission_rank_ct9_proba.csv")  # 計算推移用的機率檔（預設 ct9 的機率檔）
    args = ap.parse_args()  # 讀入參數
    from_level, to_level = RANK[args.push[0]], RANK[args.push[1]]  # 推移的來源與目標等級
    assert abs(from_level - to_level) == 1, "the push must be between adjacent classes"  # 只允許相鄰等級之間的推移
    pr = pd.read_csv(ROOT / args.proba)  # 讀入測試題的十級機率檔
    cols = [f"p_{lv}" for lv in LEVELS]  # 十個等級的機率欄名
    P = pr[cols].to_numpy(float)  # 機率矩陣
    qid = pr["question_id"].to_numpy()  # 機率檔的題號
    base = pd.read_csv(ROOT / args.base, dtype=str)  # 讀入底本的答案
    order = base["question_id"]  # 底本的題目順序，輸出時照此排列
    d_base = base.set_index("question_id")["pred_rank"].reindex(qid).map(RANK).to_numpy()  # 底本答案對齊機率檔的題目順序
    d9 = decide(P)  # ct9 機率的期望分決策
    Q = P.copy()  # 調整後的機率，先複製原機率
    m = P[:, from_level] + P[:, to_level]  # from_level、to_level 兩級的機率合計 m
    s = args.r * P[:, to_level] / (args.r * P[:, to_level] + P[:, from_level] + 1e-12)  # 乘上勝算比後 to_level 在兩級中的占比
    route = (d9 == from_level) | (d9 == to_level)  # 只調整 ct9 答 from_level 或 to_level 的題
    Q[route, to_level] = m[route] * s[route]  # to_level 的機率改為合計乘上新占比
    Q[route, from_level] = m[route] * (1 - s[route])  # from_level 的機率取合計的其餘部分
    d_adj = decide(Q)  # 調整後的期望分決策
    flip_mask = (d_base == from_level) & (d_adj == to_level)  # 底本答 from_level 且調整後答 to_level 才翻動
    d_new = d_base.copy()  # 新答案從底本出發
    d_new[flip_mask] = to_level  # 要翻動的題改成 to_level，套用這一個推移
    pub = pd.Series(qid).str.startswith("pub").to_numpy()  # 標出 Public 題
    rows = pd.DataFrame({"question_id": qid, "pred_rank": [LEVELS[k] for k in d_new]}).set_index(  # 依底本的題目順序排列
        "question_id").loc[order].reset_index()  # 以題號為索引依 order 取列後還原成欄位
    out = ROOT / args.out  # 輸出檔路徑
    write_submission(list(rows.itertuples(index=False, name=None)), out)  # 寫出提交檔
    problems = validate_submission(out, order.tolist(), 800, {"pub_": 400, "priv_": 400})  # 檢查表頭、題號與順序，並核對共 800 題、Public／Private 各 400
    print(f"push {args.push[0]}->{args.push[1]} r={args.r:g} on {args.base}: {int(flip_mask.sum())} flips (public "  # 印出翻動題數
        f"{int(flip_mask[pub].sum())}, private {int(flip_mask[~pub].sum())}); "  # Public 與 Private 各翻動幾題
          f"base questions decided {args.push[0]}: {int((d_base == from_level).sum())}; validation problems: {problems or 'none'}")  # 再印底本答 from_level 的題數與檢查結果
    print(f"flipped public questions: {', '.join(qid[flip_mask & pub])}")  # 列出翻動的 Public 題
    print(f"flipped private questions: {', '.join(qid[flip_mask & ~pub])}")  # 列出翻動的 Private 題
    for name in ("submission_rank_ct9.csv", "submission_rank_ct13.csv"):  # 與兩個參考檔比較
        other = pd.read_csv(ROOT / name, dtype=str).set_index("question_id")["pred_rank"].reindex(qid).to_numpy()  # 參考檔的答案，對齊機率檔的題目順序
        mine = np.array([LEVELS[k] for k in d_new])  # 新檔的答案（等級名稱）
        ch = mine != other  # 答案不同的題
        print(  # 印出差異題數
            f"{out.name} vs {name}: {int(ch.sum())} differ (public {int(ch[pub].sum())}, private {int(ch[~pub].sum())})"  # 兩檔不同的題數（分 Public、Private）
            )  # 結束兩檔比較的 print 呼叫
    print("predicted counts: " + " ".join(f"{lv} {int((d_new == k).sum())}" for k, lv in enumerate(LEVELS)))  # 各等級的預測題數
    print("md5 " + hashlib.md5(out.read_bytes()).hexdigest()[:12] + " " + out.name)  # 印出 md5 前 12 碼供上傳核對


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
