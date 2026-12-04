"""計分用的純函式（2026-12-05 精簡版）。

原 M58 是 Public 帳本的聯合解碼器（LEDGER／KNOWN_SCORES／build／solve 以歷次上傳分數回推逐題真值）；
那一部分已移出本儲存庫，原因見根目錄 REMOVAL_NOTE.md。此檔只留等級表與單題計分，供其餘程式匯入。
"""
import math  # 計算 e^-1
from pathlib import Path  # 處理檔案路徑

import pandas as pd  # 讀取提交檔

ROOT = Path.cwd()  # 以目前目錄當專案根目錄
LEVELS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]  # 十個等級，順序同 aicup.metric
RANK = {lv: i for i, lv in enumerate(LEVELS)}  # 等級名稱轉成索引
E1 = math.exp(-1.0)  # 差一級時的官方得分 e^-1


def s(decision, true_level):  # 單題的官方得分
    k = abs(decision - true_level)  # 決策與真值差幾級
    return 1.0 if k == 0 else E1 if k == 1 else 0.0  # 答對 1、差一級 e^-1、其餘 0


def xy(old_decision, new_decision, true_level):  # 單題改答案時對 (X, Y) 的貢獻
    """(x, y) increments of one question whose decision moves old -> new when its truth is true_level."""
    dd = round(s(new_decision, true_level) - s(old_decision, true_level), 6)  # 這題得分的變化量
    return {1.0: (1, 1), -1.0: (-1, -1), round(1 - E1, 6): (1, 0), round(E1 - 1, 6): (-1, 0),  # 查表換成 (x, y)
        round(E1, 6): (0, 1), round(-E1, 6): (0, -1), 0.0: (0, 0)}[dd]  # 只動差一級內計數與沒有變化的情形


def decompose(delta400, nmax):  # 把 400 倍的分數差拆成 (X, Y)
    sols = [(X, Y) for X in range(-nmax, nmax + 1) for Y in range(-nmax, nmax + 1)  # 枚舉所有吻合的整數解
        if abs((1 - E1) * X + E1 * Y - delta400) < 3e-4]  # 條件：加權和與 400 題的分數差吻合
    return sols  # 回傳全部解（應只有一個）


def decisions(path):  # 讀入提交檔的決策
    return pd.read_csv(ROOT / path, dtype=str).set_index("question_id")["pred_rank"].map(RANK)  # 題號對應等級索引
