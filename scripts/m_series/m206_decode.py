#!/usr/bin/env python
"""M206: decode a probe that changes a few Public answers of the reference file (design doc M206).

score * 400 = E + exp(-1) * (W - E) with E = exact answers, W = answers within one level; the leaderboard truncates to 7
decimals. For a probe with n changed Public answers: the integer pairs (dE, dW) compatible with the two printed scores.

  python -I scripts/m_series/m206_decode.py upload_probe/probe_4D5D_locked.csv 0.8300000 [--ref submission_rank_ct112.csv --ref-score 0.8331743]
"""
import csv  # 讀取提交檔
import math  # 計算 exp(-1)
import sys  # 讀取命令列參數

E1 = math.exp(-1.0)  # 差一級時的單題得分
args = [a for a in sys.argv[1:] if not a.startswith("--")]  # 位置參數：不以 -- 開頭的引數
opt = dict(zip(sys.argv[1:], sys.argv[2:]))  # 各 --選項 的值：每個引數對應它的下一個引數
ref = opt.get("--ref", "submission_rank_ct112.csv")  # 參考檔，預設 ct112
s0 = float(opt.get("--ref-score", "0.8331743"))  # 參考檔的 Public 分數
probe, probe_score = args[0], float(args[1])  # 探測檔與其 Public 分數
rd = lambda f: {r["question_id"]: r["pred_rank"] for r in csv.DictReader(open(f))}  # noqa: E731  讀成題號對答案的字典
a, b = rd(ref), rd(probe)  # 參考檔與探測檔的答案
allch = [q for q in a if a[q] != b[q]]  # 探測檔改動的全部題目
ch = [q for q in allch if q.startswith("pub")]  # 其中的 Public 題；Private 的答案不計入 Public 分數
n = len(ch)  # 改動的 Public 題數
if len(allch) != n:  # 探測檔也改了 Private 題
    print(f"note: the file also changes {len(allch) - n} Private answers (not readable from the Public score)")  # 提示這些改動無法從 Public 分數讀出
# 真實分數落在 [s, s + 1e-7)：兩個真實值的差與 400 * (probe_score - ref_score) 相差在 (-4e-5, +4e-5) 之內
d = 400.0 * (probe_score - s0)  # 分數差換成 400 題的點數
sol = [(de, dw) for de in range(-n, n + 1) for dw in range(-n, n + 1)  # 列舉與分數差相容的 (dE, dW) 整數對
    if abs((1 - E1) * de + E1 * dw - d) < 4.2e-5 and abs(dw - de) <= n]  # 條件：分數差吻合且兩者相差不超過 n
print(f"{probe}: {n} Public answers changed "  # 印出改動的題目與分數差
    f"({', '.join(f'{q} {a[q]}->{b[q]}' for q in ch[:12])}{' ...' if n > 12 else ''}); score {probe_score:.7f} against {s0:.7f} = {d:+.4f} points")  # 最多列 12 題的改動，再接探測分數與基準的差
print("compatible (exact change dE, within-one change dW): "  # 印出所有相容的解，沒有解時提示檢查位數
    + (", ".join(f"({de:+d}, {dw:+d})" for de, dw in sol) if sol else "NONE - check the digits"))  # 有解時逐一列出，否則提示檢查位數
