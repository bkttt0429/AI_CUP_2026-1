#!/usr/bin/env python
"""Section 4M M164 (2026-11-15): the label-free choice among identifier compositions (design doc M161q, registered rule).

For the tags given (in order of simplicity, simplest first; each built by m164_ident.py): the share of TEST opponents recognised
with a clear margin (largest excess of the opponent side's m15 over the target side's, from m84_<tag>_eval.json). Chosen = the
first tag in the given order whose value is within --tol (0.003) of the best one. No level label is involved.
The table goes to stderr and results/r_variants/m164_selected.json; stdout carries the chosen tag only.

  best=$(python -I scripts/m_series/m164_select.py SQ1 SQ2 SQ3)
"""
import argparse  # 解析命令列參數
import json  # 讀寫評估報告
import sys  # 標準錯誤輸出與中止程式
from pathlib import Path  # 處理檔案路徑

RV = Path.cwd() / "results/r_variants"  # 識別器評估報告所在的資料夾


def main():  # 依登錄的規則選出一個識別器
    ap = argparse.ArgumentParser()  # 建立參數解析器
    ap.add_argument("tags", nargs="+")  # 由簡到繁排列的識別器名稱
    ap.add_argument("--tol", type=float, default=0.003)  # 容許差（預設 0.003）
    args = ap.parse_args()  # 解析命令列參數
    rows = []  # 各識別器的評估數值，稍後逐列加入
    for tag in args.tags:  # 每個識別器
        f = RV / f"m84_{tag}_eval.json"  # m164_ident.py 寫出的評估報告
        if not f.exists():  # 沒有報告
            print(f"{tag}: no evaluation file, skipped", file=sys.stderr)  # 在標準錯誤提示這個識別器沒有評估報告
            continue  # 略過這個識別器
        d = json.loads(f.read_text())  # 讀入這個識別器的評估報告
        rows.append((tag, d["test opponent side"]["largest_excess"], d["validation opponent side"]["largest_excess"],  # 取出測試端與驗證端的最大超額、留出局 top-1、beta 與來源
                d["heldout"]["fused with the prior"]["top1_rows"], d["beta"], d["sources"]))  # 留出局列數加權 top-1、beta 與來源
    if not rows:  # 沒有可選的識別器
        sys.exit("no identifier to choose from")  # 中止
    best = max(r[1] for r in rows)  # 各識別器中最高的測試端最大超額
    chosen = next(r for r in rows if r[1] >= best - args.tol)  # 容許差內依給定順序取第一個，即最簡單的
    for tag, te, va, h, beta, src in rows:  # 每個識別器印一列
        print(f"{tag:6s} test-side largest excess {te:.4f} | validation side {va:.4f} | held-out top-1 by rows (with "  # 表格印到標準錯誤並標出選中者
            f"the prior) {h:.3f} | beta {beta:.2f} | block + {'+'.join(src)}"  # 留出局 top-1、beta 與來源組成
            + ("   <- chosen" if tag == chosen[0] else ""), file=sys.stderr)  # 選中者加上標記，輸出到標準錯誤
    (RV / "m164_selected.json").write_text(json.dumps(  # 寫出選擇紀錄
            {"chosen": chosen[0], "tol": args.tol,  # 選中的標籤與容許差
                "rows": [{"tag": r[0], "test": r[1], "validation": r[2], "heldout_rows": r[3],  # 每個候選的標籤、兩側超額與留出局 top-1
                        "beta": r[4], "sources": r[5]} for r in rows]}, indent=1))  # beta 與來源，走遍各候選；JSON 縮排 1 格
    print(chosen[0])  # 標準輸出只印選中的名稱，供 shell 接收


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
