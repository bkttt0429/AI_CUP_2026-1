#!/usr/bin/env python
"""提交檔的格式與機率解碼檢查（2026-12-05）。

這個程式不含任何測試答案，只驗：表頭、800 列（Public 400／Private 400）、題號不重複、答案合法、順序、
指定時核對 md5，以及用機率檔算出的期望分數與提交答案的差距。

  python -I scripts/verify_submission.py submission_rank_ct118e_a2b4.csv
  python -I scripts/verify_submission.py submission_rank_ct9.csv --proba submission_rank_ct9_proba.csv
"""
import argparse  # 解析命令列參數
import csv  # 讀取提交檔與機率檔
import hashlib  # 計算檔案 md5
import math  # 計算 e^-1
import sys  # 以檢查結果決定結束碼
from pathlib import Path  # 處理檔案路徑

LEVELS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]  # 十個等級，順序同 aicup.metric
RANK = {lv: i for i, lv in enumerate(LEVELS)}  # 等級名稱轉成索引
E1 = math.exp(-1.0)  # 差一級時的單題得分
PUBLIC = 400  # Public 題數
PRIVATE = 400  # Private 題數
HEADER = ["question_id", "pred_rank"]  # 官方表頭


def read_rows(path):  # 讀入整個 CSV
    with open(path, newline="", encoding="utf-8") as fh:  # 以 UTF-8 開啟
        return list(csv.reader(fh))  # 回傳每一列


def check_table(rows):  # 檢查表頭、列數、題號與答案
    if not rows:  # 空檔
        return ["檔案是空的"]  # 直接回報
    problems = []  # 收集問題
    if rows[0] != HEADER:  # 表頭不符
        problems.append(f"表頭是 {rows[0]}，應為 {HEADER}")  # 記下實際表頭
    body = [r for r in rows[1:] if r]  # 去掉空列
    if len(body) != PUBLIC + PRIVATE:  # 列數不符
        problems.append(f"共 {len(body)} 列，應為 {PUBLIC + PRIVATE}")  # 記下實際列數
    ids, ranks = [], []  # 題號與答案
    for r in body:  # 逐列檢查
        if len(r) != 2:  # 欄數不符
            problems.append(f"欄數不是 2：{r}")  # 記下這一列
            continue  # 換下一列
        ids.append(r[0])  # 收集題號
        ranks.append(r[1])  # 收集答案
    if len(set(ids)) != len(ids):  # 題號重複
        problems.append("題號有重複")  # 記下
    pub = [q for q in ids if q.startswith("pub_q_")]  # Public 題
    priv = [q for q in ids if q.startswith("priv_q_")]  # Private 題
    if len(pub) != PUBLIC or len(priv) != PRIVATE:  # 兩半題數不符
        problems.append(f"Public {len(pub)} 題、Private {len(priv)} 題")  # 記下
    bad = sorted({a for a in ranks if a not in RANK})  # 不合法的答案
    if bad:  # 有不合法的答案
        problems.append(f"不合法的答案：{bad[:5]}")  # 列出前五種
    return problems  # 回傳問題清單


def check_order(ids):  # 檢查 Public 在前、Private 在後，各自依題號遞增
    problems = []  # 收集問題
    seen_priv = False  # 是否已進入 Private
    last = {"pub_q_": -1, "priv_q_": -1}  # 兩半各自的上一題編號
    for q in ids:  # 逐題看順序
        if q.startswith("priv_q_"):  # Private 題
            prefix = "priv_q_"  # 前綴
        elif q.startswith("pub_q_"):  # Public 題
            prefix = "pub_q_"  # 前綴
        else:  # 不認識的題號
            problems.append(f"題號前綴不是 pub_q_ 或 priv_q_：{q}")  # 記下
            continue  # 換下一題
        if prefix == "priv_q_":  # 進入 Private 區段
            seen_priv = True  # 標記
        elif seen_priv:  # Private 之後又出現 Public
            problems.append(f"Private 之後出現 Public 題：{q}")  # 記下
        num = int(q[len(prefix):])  # 題號的數字部分
        if num <= last[prefix]:  # 沒有遞增
            problems.append(f"題號未遞增：{q}")  # 記下
        last[prefix] = num  # 更新上一題編號
    return problems  # 回傳問題清單


def check_md5(path, want):  # 核對檔案 md5
    if not want:  # 沒有指定就不檢查
        return []  # 回傳空清單
    got = hashlib.md5(Path(path).read_bytes()).hexdigest()  # 實際的 md5
    if got.startswith(want):  # 前綴相同就算符合
        return []  # 回傳空清單
    return [f"md5 是 {got}，不是 {want}"]  # 回報不符


def score_of(answer, truth):  # 單題的官方得分
    gap = abs(answer - truth)  # 答案與真值差幾級
    return 1.0 if gap == 0 else E1 if gap == 1 else 0.0  # 答對 1、差一級 e^-1、其餘 0


def read_proba(path):  # 讀入機率檔
    cols = [f"p_{lv}" for lv in LEVELS]  # 十個等級的欄名
    table = {}  # 題號對十個機率
    with open(path, newline="", encoding="utf-8") as fh:  # 以 UTF-8 開啟
        for row in csv.DictReader(fh):  # 逐列讀取
            table[row["question_id"]] = [float(row[c]) for c in cols]  # 存成浮點陣列
    return table  # 回傳題號對機率的字典


def check_proba(path, ids, ranks):  # 用機率檔算期望分數並與提交答案比較
    table = read_proba(path)  # 讀入機率檔
    missing = [q for q in ids if q not in table]  # 機率檔缺少的題目
    if missing:  # 有缺就無法比較
        return [f"機率檔缺 {len(missing)} 題（例如 {missing[0]}）"]  # 回報缺題
    total, best_total, worse = 0.0, 0.0, []  # 合計、最佳合計與較差的題
    for q, a in zip(ids, ranks):  # 逐題計算
        p = table[q]  # 這一題的十個機率
        cur = sum(p[c] * score_of(RANK[a], c) for c in range(len(LEVELS)))  # 提交答案的期望分數
        best = max(sum(p[c] * score_of(k, c) for c in range(len(LEVELS))) for k in range(len(LEVELS)))  # 最佳期望分數
        total += cur  # 累加提交答案
        best_total += best  # 累加最佳答案
        if best - cur > 1e-9:  # 明顯低於最佳
            worse.append(q)  # 記下這一題
    if worse:  # 有較差的題才印
        print(f"  機率解碼：{len(worse)} 題低於最佳期望分數，合計 {best_total - total:.3f} 分")  # 印出差額
        print(f"  例如 {'、'.join(worse[:5])}")  # 列出前五題
    return []  # 期望分數只是參考，不算錯誤


def main(argv=None):  # 命令列進入點
    ap = argparse.ArgumentParser(description="提交檔格式與機率解碼檢查")  # 建立參數解析器
    ap.add_argument("submission", help="提交檔路徑")  # 位置參數：提交檔
    ap.add_argument("--md5", default="", help="預期的 md5（前綴即可）")  # 選項：md5
    ap.add_argument("--proba", default="", help="機率檔路徑（可選）")  # 選項：機率檔
    args = ap.parse_args(argv)  # 讀入參數
    rows = read_rows(args.submission)  # 讀入提交檔
    problems = check_table(rows)  # 檢查表格
    body = [r for r in rows[1:] if len(r) == 2]  # 只取兩欄的列
    ids = [r[0] for r in body]  # 題號
    ranks = [r[1] for r in body]  # 答案
    problems += check_order(ids)  # 檢查順序
    problems += check_md5(args.submission, args.md5)  # 檢查 md5
    if args.proba and not problems:  # 有機率檔且格式沒問題
        problems += check_proba(args.proba, ids, ranks)  # 用機率檔算期望分數
    for p in problems:  # 逐一印出問題
        print("  - " + p)  # 問題前加符號
    print(f"{Path(args.submission).name}: {len(ids)} 列，{len(problems)} 個問題")  # 印出總結
    return 1 if problems else 0  # 有問題時回傳 1


if __name__ == "__main__":  # 直接執行時
    sys.exit(main())  # 以檢查結果當結束碼
