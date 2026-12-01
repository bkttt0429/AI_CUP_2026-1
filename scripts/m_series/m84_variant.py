"""Section 4M M84 (2026-11-11): matcher variants with more games per candidate, fused through the cache of the five-component block
score (m84_cache.py), evaluated against the current identifier (M82's five + matcher, "5e") and turned into candidate files without
anyone attending. Network, loss and cross-fit as M82 (aicup_pid.embed.EmbedNet; fold v's queries use the network trained without fold
v's players); per episode one query game and up to 64 support games per player; a candidate's prototype = the sum over ALL his games.
  --stage embed --var ref|A|ALL    ref = M82's stored embeddings (cache check); A = base + x40 + x80 rows (up to 80 games per player);
                                   ALL = every training row (results/m84_rows from m84_rows_extract.py), seeds 0, 1, 2
  --stage eval --tag ref|A|B|B3    A: var A; B: var ALL member 0; B3: var ALL, the three members' standardised scores averaged
  --stage finalize                 upload_next/README.md + candidate files from the eval JSONs (also run at the end of every eval)
"""
import argparse  # 解析命令列參數
import hashlib  # 計算候選檔的 md5
import json  # 讀寫評估結果與報告
import multiprocessing as mp  # 平行處理主幹向量的分段檔
import shutil  # 複製候選檔到 upload_next/
import subprocess  # 呼叫 m78_build_candidate.py 建檔
import sys  # 設定匯入路徑、取得目前的直譯器
import time  # 計時與 README 的時間戳記
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series"), str(Path.home() / "BK_AICUP_2026-2/src")]  # 加入本專案 src、實驗腳本與競賽一（aicup_pid）的 src
import ident_pool as ident_pool_mod  # noqa: E402  五成分辨識與融合權重擬合
import m71_step2 as s2  # noqa: E402  錨點證據的校正與融合
import m81_tactic_id as m81  # noqa: E402  讀取全部訓練對局
import m82_cond_id as m82  # noqa: E402  由主幹向量分段檔算每局列（M82 的定義）
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  類別平衡分數與配對差檢定
from ens_compare import ES, FOLDS, load_fold  # noqa: E402  驗證折的成員機率與題目

CACHE, M82, RV, UPLOAD_DIR = (ROOT / "results/m84_cache",  # 快取、M82 輸出、識別器輸出與上傳指示的資料夾
    ROOT / "results/m82", ROOT / "results/r_variants", ROOT / "upload_next")  # M82 輸出、識別器輸出與上傳指示資料夾
NETS = (1, 2, 3, 4, -1)  # 交叉擬合的五個網路：v＝排除折 v 的玩家，-1＝看過全體玩家
TAGS = {"ref": ("ref", [0], None), "A": ("A", [0], ("46", "47")),  # 評估標記：ref 快取檢查與 A、B、B3
    "B": ("ALL", [0], ("48", "49")), "B3": ("ALL", [0, 1, 2], ("50", "51")),  # B（全部對局）與 B3（三個種子）的標記
        "P": ("P", [0], ("52", "53")), "P3": ("P", [0, 1, 2], ("54", "55")), "W": ("ref", [0], ("58", "59")),  # 分階段描述、權重、同等級回合、合併版與 M88／M90 逐手模型的標記
        "R": ("R", [0], ("60", "61")), "C": ("PR", [0, 1, 2], ("62", "63")), "S": ("S", [0], ("66", "67")),  # R（同等級回合）、C（合併版）與 S（逐手模型）
        "SP": ("S", [0], ("68", "69")), "S2": ("S2", [0], ("76", "77")), "SP2": ("S2", [0], ("78", "79")),  # SP、S2、SP2：逐手模型及加分階段描述的版本
        "S2e": ("S2e", [0, 1, 2], ("80", "81")), "SP2e": ("S2e", [0, 1, 2], ("82", "83")),  # S2e、SP2e：三個種子的逐手模型
        "S3": ("S3", [0], ("86", "87")), "SP3": ("S3", [0], ("88", "89")), "S2x": ("S2x", [0, 1, 2, 3], ("90", "91")),  # M101：S3＝M90 的配方加入外部玩家一起訓練（1 個種子）；S2x＝S2e 的三個種子加上 S3
        "SP2x": ("S2x", [0, 1, 2, 3], ("92", "93")), "S3c": ("S3c", [0], ("94", "95")), "S2b": ("S2e", [1], None),  # SP2x、S3c（對照）與只用種子 1 的 S2b
        "S2c": ("S2e", [2], None), "S2y": ("S2y", [0, 1, 2, 3, 4], ("96", "97")),  # 只用種子 2 的 S2c 與五成員的 S2y
        "SP2y": ("S2y", [0, 1, 2, 3, 4], ("98", "99")),  # 五成員加分階段描述的 SP2y
        "S4": ("S4", [0], None), "SP4": ("S4", [0], None), "S4e": ("S4e", [0, 1, 2], None),  # M120／M122（S4f＝四個種子，第四個以遮手訓練）：對稱擴增的網路（沒有候選檔編號、不在 PRIORITY：正式檢定在 scripts/m_series/m121_sym_anchor_test.py）
        "SP4e": ("S4e", [0, 1, 2], None), "S2y4": ("S2y", [0, 1, 2, 3, 4], None),  # SP4e 與 S2y4（舊成員加對稱擴增）
        "SP2y4": ("S2y", [0, 1, 2, 3, 4], None), "SP2e4": ("S2e", [0, 1, 2], None), "SP4f": ("S4f", [0, 1, 2, 3], None),  # SP2y4、SP2e4 與四個種子的 SP4f
        "SP2y4f": ("S2y", [0, 1, 2, 3, 4], None), "SP4et": ("S4et", [0, 1, 2], None),  # SP2y4f 與方向平均三個種子的 SP4et
        "SP2y4t1": ("S2y", [0, 1, 2, 3, 4], None), "SP2y4t2": ("S2y", [0, 1, 2, 3, 4], None),  # 方向平均種子加 1／2 個的 SP2y4t1、SP2y4t2
        "SP2y4et": ("S2y", [0, 1, 2, 3, 4], None), "SP4ft": ("S4ft", [0, 1, 2, 3], None), "S4t": ("S4t", [0], None),  # SP2y4et、四種子方向平均的 SP4ft 與 S4t
        "SP4t": ("S4t", [0], None), "SP2y4ft": ("S2y", [0, 1, 2, 3, 4], None),  # SP4t 與 SP2y4ft
        "S4s1": ("S4e", [1], None), "S4s2": ("S4e", [2], None), "S4s3": ("S4f", [3], None),  # S4s1、S4s2、S4s3：單一種子的對稱擴增成員
        "Pp": ("P", [0], None), "Pp3": ("P", [0, 1, 2], None), "Cp": ("P", [0, 1, 2], None)}  # 標記 -> (var 檔、成員、ct 編號)；Pp／Pp3＝以目前已補算的列預覽 P（不建候選檔、不在 PRIORITY）
PRIORITY = ("SP2y", "S2y", "SP2x", "S2x", "SP2e", "S2e", "SP3", "S3", "S3c",  # 事先固定的採用順序：通過者中取最前面的一個
    "SP2", "S2", "SP", "S", "C", "P3", "P", "B3", "B", "R", "A", "W")  # 後段順位：較早的逐手模型到基本變體
MULTI = {"S": [("S", [0])], "SP": [("P", [0, 1, 2]), ("S", [0])],  # 多來源融合：標記 -> [(var 檔、成員), ...]
    "S2": [("S2", [0])], "SP2": [("P", [0, 1, 2]), ("S2", [0])],  # S2、SP2 的來源（後者加分階段描述）
         "S2e": [("S2e", [0, 1, 2])], "SP2e": [("P", [0, 1, 2]), ("S2e", [0, 1, 2])],  # M90 三個種子平均，單獨或加分階段比對
         "S3": [("S3", [0])], "SP3": [("P", [0, 1, 2]), ("S3", [0])],  # M101 的外部玩家版與四成員平均
         "S2x": [("S2x", [0, 1, 2, 3])], "SP2x": [("P", [0, 1, 2]), ("S2x", [0, 1, 2, 3])],  # S2x、SP2x：四成員平均的來源
         "S3c": [("S3c", [0])], "S2b": [("S2e", [1])], "S2c": [("S2e", [2])],  # M105：M90 的種子 1、2 各自當單一的投票來源（不在 PRIORITY：沒有候選檔）
         "S2y": [("S2y", [0, 1, 2, 3, 4])], "SP2y": [("P", [0, 1, 2]), ("S2y", [0, 1, 2, 3, 4])],  # 五成員平均（三個種子＋外部玩家版＋對照版）
         "S4": [("S4", [0])], "SP4": [("P", [0, 1, 2]), ("S4", [0])],  # M120：對稱擴增的網路，種子 0／三個種子
         "S4e": [("S4e", [0, 1, 2])], "SP4e": [("P", [0, 1, 2]), ("S4e", [0, 1, 2])],  # S4e、SP4e：三個種子的來源
         "S2y4": [("S2y", [0, 1, 2, 3, 4]), ("S4e", [0, 1, 2])],  # 舊逐手成員再加對稱擴增的三個種子
         "SP2y4": [("P", [0, 1, 2]), ("S2y", [0, 1, 2, 3, 4]), ("S4e", [0, 1, 2])],  # SP2y4：再加分階段描述 P
         "SP2e4": [("P", [0, 1, 2]), ("S2e", [0, 1, 2]), ("S4e", [0, 1, 2])],  # SP2e4：改以 S2e 三個種子搭配
         "SP4et": [("P", [0, 1, 2]), ("S4et", [0, 1, 2])],  # 方向平均的新種子逐一加入（1／2 個）
         "SP2y4t1": [("P", [0, 1, 2]), ("S2y", [0, 1, 2, 3, 4]), ("S4et", [0])],  # SP2y4t1：舊成員加 1 個方向平均種子
         "SP2y4t2": [("P", [0, 1, 2]), ("S2y", [0, 1, 2, 3, 4]), ("S4et", [0, 1])],  # SP2y4t2：舊成員加 2 個方向平均種子
         "SP2y4et": [("P", [0, 1, 2]), ("S2y", [0, 1, 2, 3, 4]), ("S4et", [0, 1, 2])],  # S4et／S4ft＝查詢向量做方向平均的三個／四個新種子（M124）
         "SP4ft": [("P", [0, 1, 2]), ("S4ft", [0, 1, 2, 3])],  # SP4ft：分階段描述加四個方向平均種子
         "S4t": [("S4t", [0])], "SP4t": [("P", [0, 1, 2]), ("S4t", [0])],  # M124：查詢向量對棋盤的八個方向取平均
         "SP2y4ft": [("P", [0, 1, 2]), ("S2y", [0, 1, 2, 3, 4]), ("S4ft", [0, 1, 2, 3])],  # SP2y4ft：再加舊逐手成員與四個方向平均種子
         "S4s1": [("S4e", [1])], "S4s2": [("S4e", [2])], "S4s3": [("S4f", [3])],  # 新網路的單一種子（只報告：純對稱／＋藏開局／＋遮手）
         "SP4f": [("P", [0, 1, 2]), ("S4f", [0, 1, 2, 3])],  # M88 起：快取的區塊分數與一到三個配對來源融合，每個來源一個權重
         "SP2y4f": [("P", [0, 1, 2]), ("S2y", [0, 1, 2, 3, 4]), ("S4f", [0, 1, 2, 3])]}  # SP2y4f：再加舊逐手五成員；結束 MULTI
CGRID = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)  # 階 C 的配對器權重候選值
WGRID = (1.0, 1.5, 2.0, None, 3.0, 4.0, 6.0)  # None＝M82 的權重（2.53），作為對照
DESC = {"A": "每位候選用到 80 局", "B": "每位候選用全部對局", "B3": "全部對局＋3 個 seed 平均", "P": "全部對局＋分階段（序盤／中盤／後半）的描述",  # README 用的各變體中文說明
    "P3": "全部對局＋分階段的描述＋3 個 seed 平均", "W": "比對成分的融合權重改以錨點分數（交叉擬合）選定",  # P3 與 W 的說明
    "R": "比對網路一半的訓練回合只拿同等級的玩家互相區分（至多 80 局）", "C": "合併版：全部對局＋分階段的描述＋同等級回合＋3 個 seed 平均＋權重以錨點分數選定",  # R 與 C（合併版）的說明
        "S": "逐手的認人模型取代原本的比對", "SP": "逐手的認人模型＋分階段描述的比對，兩者並用",  # S、SP 的說明
        "S2": "用全部對局訓練的逐手認人模型取代原本的比對", "SP2": "用全部對局訓練的逐手認人模型＋分階段描述的比對",  # S2、SP2 的說明
        "S2e": "全部對局的逐手認人模型（3 個 seed 平均）取代原本的比對", "SP2e": "全部對局的逐手認人模型（3 個 seed 平均）＋分階段描述的比對",  # S2e、SP2e 的說明
        "S3": "加入外部公開棋譜玩家一起訓練的逐手認人模型（1 個 seed）取代原本的比對", "SP3": "加入外部玩家訓練的逐手認人模型（1 個 seed）＋分階段描述的比對",  # S3、SP3 的說明
        "S2x": "逐手認人模型 4 個成員平均（3 個 seed＋外部玩家版）取代原本的比對", "SP2x": "逐手認人模型 4 個成員平均（3 個 seed＋外部玩家版）＋分階段描述的比對",  # S2x、SP2x 的說明
        "S3c": "2 萬步排程的逐手認人模型（對照，不加外部玩家，1 個 seed）取代原本的比對", "S2y": "逐手認人模型 5 個成員平均（3 個 seed＋外部玩家版＋對照版）取代原本的比對",  # S3c、S2y、SP2y 的說明
        "SP2y": "逐手認人模型 5 個成員平均（3 個 seed＋外部玩家版＋對照版）＋分階段描述的比對"}  # SP2y 的說明；結束 DESC
STEPS, EPISODE, S_EP, W_MAX, MIN_GAMES = 6000, 512, 64, 256, 8  # 訓練步數、每回合玩家數、支撐局數上限、每人抽樣表寬度上限、參與訓練的最少局數
SM = np.zeros((10, 10))  # 10 x 10 的計分矩陣，先全部填 0
_i = np.arange(10)  # 0 到 9 的等級索引，用來填對角線與相鄰格
SM[_i, _i] = 1.0  # 完全正確得 1 分
SM[_i[:-1], _i[:-1] + 1] = SM[_i[:-1] + 1, _i[:-1]] = np.exp(-1.0)  # 差一級（上下相鄰的格）得 1/e 分


def load_rows(var, log):  # 讀取配對器訓練用的每局列
    """key, pid, fold, target_rows of every game side with a trunk row, for the support set of `var` (base + x40 [+ x80 [+ the rest]])."""
    B = np.load(M82 / "rows_train.npz")  # M82 的基礎列（base＋x40）
    key, pid, fold, target_rows = [B["key"]], [B["pid"]], [B["fold"]], [B["T"]]  # 局鍵、玩家、折與本人方列各放進清單，之後再併入其他來源
    pfold = dict(zip(B["pid"], B["fold"]))  # 玩家→折的對照
    if var in ("A", "R", "ALL"):  # 這些變體再加上第 41–80 局（x80）
        with mp.get_context("fork").Pool(12) as pool:  # 12 個行程平行讀取
            res = pool.map(m82.part_rows,  # 每個 x80 分段檔的每局列
                sorted((ROOT / "results/trunk_vec_x80").glob("fold*/games_s*_p*.csv")), chunksize=4)  # 依序走訪各折的分段檔，每批 4 個
        extra_keys = np.concatenate([t["game_key"].to_numpy() for t, _, _ in res]).astype(str)  # 各 x80 分段檔的局鍵，接成一個字串陣列
        extra_pids = np.concatenate([t["player_id"].to_numpy() for t, _, _ in res]).astype(str)  # 各 x80 分段檔的玩家編號
        key.append(extra_keys)  # 併入 x80 的局鍵
        pid.append(extra_pids)  # 併入 x80 的玩家編號
        fold.append(np.array([pfold.get(x, -9) for x in extra_pids], np.int8))  # x80 各局的折；查不到折的玩家記為 -9
        target_rows.append(np.concatenate([o[0] for _, o, _ in res]))  # 併入 x80 的本人方列
        log(f"x80 rows: {len(extra_keys)} games")  # 記錄 x80 的局數
    if var == "ALL":  # ALL 再加上其餘補算的對局
        rows = m81.load_rows()  # 讀取全部訓練對局的原表
        owner = dict(zip(rows.game_key, rows.player_id))  # 局鍵→玩家的對照
        del rows  # 對照建好後隨即釋放原表
        ks, target_chunks = [], []  # 收集補算檔的局鍵與本人方列的清單
        for f in sorted((ROOT / "results/m84_rowsp").glob("rows_*.npz")):  # 逐一讀 m84_rows_extract.py 補算的列檔
            if f.name.endswith(".tmp.npz"):  # 尚未寫完的暫存檔
                continue  # 略過
            z = np.load(f)  # 讀入一個補算的列檔
            ks.append(z["key"].astype(str))  # 收集該檔的局鍵
            target_chunks.append(z["T"])  # 收集該檔本人方的列
        extra_keys = np.concatenate(ks)  # 補算列的全部局鍵
        extra_pids = np.array([owner[x] for x in extra_keys])  # 由局鍵查出各局的玩家
        key.append(extra_keys)  # 併入補算列的局鍵
        pid.append(extra_pids)  # 併入補算列的玩家編號
        fold.append(np.array([pfold.get(x, -9) for x in extra_pids], np.int8))  # 補算列的折；查不到折的玩家記為 -9
        target_rows.append(np.concatenate(target_chunks))  # 併入補算的本人方列
        log(f"extracted rows: {len(extra_keys)} games")  # 記錄補算列的局數
    key, pid, fold, target_rows = (np.concatenate(key), np.concatenate(pid),  # 各來源的清單合併成單一陣列
        np.concatenate(fold), np.concatenate(target_rows))  # 折與本人列同樣串接成單一陣列
    _, first = np.unique(key, return_index=True)  # 依局鍵去重，取每個局鍵第一次出現的位置
    first.sort()  # 位置由小到大排，維持原順序
    return key[first], pid[first], fold[first], target_rows[first]  # 回傳去重後的列


def part_phase(csv_path):  # 一個主幹向量分段檔的分階段平均
    """(game keys or test task numbers, phase means [2 sides, G, 384]) of one trunk-vector part: the mean 128-dim vector over a side's
    plies with t < 60, 60 <= t < 150, t >= 150 (zeros when a phase has no ply) -- m84_rows_extract.side_rows' definition."""
    import pandas as pd  # 讀分段檔的對局表
    csv_path = Path(csv_path)  # 轉成 Path，方便換出對應的逐手向量檔名
    tab = pd.read_csv(csv_path, dtype=str, keep_default_na=False)  # 分段檔的對局表，欄位一律以字串讀入
    with np.load(csv_path.with_name(csv_path.name.replace("games_", "moves_").replace(".csv", ".npz"))) as z:  # 對應的逐手向量檔
        ply_vecs = np.hstack([z["g"], z["l"]]).astype(np.float64)  # 每手 128 維（盤面 64＋落點 64）
        target, row, t = z["target"], z["game_row"], z["t"]  # 每手是否本人、所屬局、手數
    n_g = len(tab)  # 分段檔的局數
    phase_means = np.zeros((2, n_g, 384), np.float16)  # 階段平均：兩方 × 局數 × 三階段各 128 維
    for side, m in enumerate((target, ~target)):  # 0＝本人方、1＝對手方
        for k, pm in enumerate((t < 60, (t >= 60) & (t < 150), t >= 150)):  # 三個階段：序盤、中盤、後半
            mm = m & pm  # 該方在該階段的著手
            r = row[mm]  # 這些著手所屬的局
            n = np.bincount(r, minlength=n_g)  # 每局在該階段的手數
            nz = n > 0  # 該階段有著手的局
            if nz.any():  # 有任何著手才計算
                order = np.argsort(r, kind="stable")  # 把著手依局排好（穩定排序）
                phase_means[side][nz, 128 * k:128 * (k + 1)] = np.add.reduceat(ply_vecs[mm][order],  # 依局分段加總再除以手數，填入該階段的 128 維
                    (np.cumsum(n) - n)[nz], axis=0) / n[nz][:, None]  # 各局起點分段加總，再除以該局手數
    return (tab["game_key"].to_numpy().astype(str) if "player_id" in tab.columns  # 訓練分段檔回傳局鍵，測試分段檔回傳測試棋局編號
        else tab["task"].to_numpy().astype(int)), phase_means  # 否則回傳測試棋局編號；另附階段平均


def stage_embed(var):  # 訓練配對器變體並寫出原型與查詢向量
    import torch  # 需要 GPU 的階段才匯入
    from aicup_pid.embed import EmbedNet  # 競賽一的嵌入網路（與 M82 相同）
    t0 = time.time()  # 起始時間，用來算經過秒數
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附經過秒數的記錄函式
    dev = "cuda"  # 在 GPU 上計算
    queries = np.load(CACHE / "queries.npz")  # 讀入查詢表
    players = queries["players"]  # 候選人名單
    pidx = {p: i for i, p in enumerate(players)}  # 候選人→索引的對照
    n_candidates = len(players)  # 候選人數
    n_queries = len(queries["qkey"])  # 查詢數
    side, qnet, qtest = queries["side"], queries["net"], queries["qtest"]  # 每個查詢的對局方、負責的網路、測試編號
    m82_train_rows = np.load(M82 / "rows_train.npz")  # M82 的訓練列
    bkey = {k: i for i, k in enumerate(m82_train_rows["key"])}  # 局鍵→M82 訓練列位置的對照
    m82_test_rows = np.load(M82 / "rows_test.npz")  # M82 的測試列
    held = set(json.load(open(M82 / "held_keys.json")))  # 留出局的局鍵集合
    nontest_idx = np.flatnonzero(qtest < 0)  # 非測試查詢（驗證與留出局）
    src = np.array([bkey[k] for k in queries["qkey"][nontest_idx]])  # 非測試查詢在 M82 訓練列的位置
    test_idx = np.flatnonzero(qtest >= 0)  # 測試查詢
    query_rows = np.zeros((n_queries, 256), np.float32)  # 查詢輸入列，每個查詢 256 維
    query_rows[nontest_idx] = np.where(side[nontest_idx][:, None] == 1,  # 非測試查詢：依查詢的一方取訓練的對手列或本人列
        m82_train_rows["O"][src], m82_train_rows["T"][src])  # 對手側取 O 列，否則取 T 列
    query_rows[test_idx] = np.where(side[test_idx][:, None] == 1,  # 測試查詢：依查詢的一方取測試的對手列或本人列
        m82_test_rows["O"][qtest[test_idx]], m82_test_rows["T"][qtest[test_idx]])  # 依測試局索引取 O 列或 T 列
    if var == "ref":  # M82 自己的嵌入，用來檢查快取能否重現 M82 的融合
        protos = np.zeros((1, 5, n_candidates, 128), np.float32)  # 原型：1 個成員 × 五個網路 × 候選人 × 128 維
        qvec = np.zeros((1, n_queries, 128), np.float16)  # 查詢向量：1 個成員 × 查詢數 × 128 維
        keep = np.array([k not in held for k in m82_train_rows["key"]])  # 原型排除留出局
        cand = np.array([pidx[p] for p in m82_train_rows["pid"]])  # M82 訓練列各局所屬的候選人索引
        for net_idx, net_fold in enumerate(NETS):  # 五個交叉擬合網路
            target_emb = np.load(M82 / f"emb_T_{net_fold}.npy")  # 網路 net_fold 的本人方嵌入
            proto_sum = np.zeros((n_candidates, 128))  # 候選人原型的累加器
            np.add.at(proto_sum, cand[keep], target_emb[keep])  # 把候選人各局（不含留出局）的嵌入相加
            protos[0, net_idx] = proto_sum / np.maximum(np.linalg.norm(proto_sum, axis=1, keepdims=True), 1e-12)  # 單位化後存為網路 net_idx 的原型
            if net_fold > 0:  # 交叉擬合網路負責驗證查詢
                eO = np.load(M82 / f"emb_O_{net_fold}.npy")  # 網路 net_fold 的對手方嵌入
                net_queries = nontest_idx[qnet[nontest_idx] == net_idx]  # 由網路 net_idx 負責的非測試查詢
                g = np.array([bkey[k] for k in queries["qkey"][net_queries]])  # 這些查詢在 M82 訓練列的位置
                qvec[0, net_queries] = np.where(side[net_queries][:, None] == 1, eO[g], target_emb[g])  # 依查詢的一方取對手或本人的嵌入
            else:  # 全體網路（-1）
                net_queries = nontest_idx[qnet[nontest_idx] == net_idx]  # 由全體網路負責的非測試查詢，即留出局
                qvec[0, net_queries] = target_emb[[bkey[k] for k in queries["qkey"][net_queries]]]  # 留出局查詢取本人方的嵌入
                eo, et = np.load(M82 / "emb_test_O.npy"), np.load(M82 / "emb_test_T.npy")  # 測試棋局的對手方與本人方嵌入
                qvec[0, test_idx] = np.where(side[test_idx][:, None] == 1, eo[qtest[test_idx]], et[qtest[test_idx]])  # 測試查詢依一方取對應的嵌入
        np.savez(CACHE / "var_ref.npz", protos=protos, qvec=qvec)  # 寫出 var_ref.npz（原型與查詢向量）
        log("var ref written from M82's embeddings")  # 記錄 var_ref 已由 M82 的嵌入寫出
        return  # ref 不必訓練，到此結束
    key, pid, fold, target_rows = load_rows("ALL" if var in ("P", "PR") else var, log)  # 載入支撐列；P、PR 用全部對局（ALL）的列
    is_held = np.array([k in held for k in key])  # 各列是否屬於留出局
    owner = np.array([pidx[p] for p in pid])  # 各列所屬候選人的索引
    seeds = (0,) if var in ("A", "R") else (0, 1, 2)  # A、R 只訓練種子 0，其餘三個種子
    if var in ("P", "PR"):  # 分階段平均接到列後面：256 → 640 維，對局與查詢都接
        kidx = {k: i for i, k in enumerate(key)}  # 局鍵→支撐列位置的對照
        target_phase = np.zeros((len(key), 384), np.float16)  # 支撐列的本人方階段平均
        PTB = np.zeros((len(m82_train_rows["key"]), 384), np.float16)  # M82 訓練列的本人方階段平均
        POB = np.zeros_like(PTB)  # M82 訓練列的對手方階段平均
        PTt = np.zeros((len(m82_test_rows["qid"]), 384), np.float16)  # 測試列的本人方階段平均
        POt = np.zeros_like(PTt)  # 測試列的對手方階段平均
        csvs = [f for d_ in ("trunk_vec", "trunk_vec_x40", "trunk_vec_x80")  # 已有逐手向量的訓練分段檔
            for f in sorted((ROOT / "results" / d_).glob("fold*/games_s*_p*.csv"))]  # 各資料夾內依檔名排序的各折分段檔
        with mp.get_context("fork").Pool(12) as pool:  # 平行計算階段平均
            res = pool.map(part_phase, csvs, chunksize=4)  # 訓練分段檔的階段平均
            rest = pool.map(part_phase,  # 測試分段檔的階段平均
                sorted((ROOT / "results/ct_submission/vec").glob("games_s*_p*.csv")), chunksize=4)  # 測試向量資料夾的分段檔，每批 4 個
        for ident, phase_means in res:  # 逐一訓練分段檔
            row_pos = np.array([kidx.get(k, -1) for k in ident])  # 分段檔各局在支撐列的位置（-1＝不在）
            found = row_pos >= 0  # 在支撐列中找得到的局
            target_phase[row_pos[found]] = phase_means[0][found]  # 填入支撐列的本人方階段平均
            jb = np.array([bkey.get(k, -1) for k in ident])  # 分段檔各局在 M82 訓練列的位置（-1＝不在）
            found = jb >= 0  # 在 M82 訓練列中找得到的局
            PTB[jb[found]] = phase_means[0][found]  # 填入 M82 列的本人方階段平均
            POB[jb[found]] = phase_means[1][found]  # 填入 M82 列的對手方階段平均
        for ident, phase_means in rest:  # 逐一測試分段檔
            PTt[ident] = phase_means[0]  # 依測試棋局編號填入本人方階段平均
            POt[ident] = phase_means[1]  # 依測試棋局編號填入對手方階段平均
        n_ex = 0  # 由補算檔取得的局數
        for f in sorted((ROOT / "results/m84_rowsp").glob("rows_*.npz")):  # 沒有逐手向量的對局：用補算時存下的階段平均
            if f.name.endswith(".tmp.npz"):  # 尚未寫完的暫存檔
                continue  # 略過
            z = np.load(f)  # 讀入一個補算的列檔
            row_pos = np.array([kidx.get(k, -1) for k in z["key"].astype(str)])  # 該檔各局在支撐列的位置（-1＝不在）
            found = row_pos >= 0  # 在支撐列中找得到的局
            target_phase[row_pos[found]] = z["PT"][found]  # 填入補算時存下的階段平均
            n_ex += int(found.sum())  # 累計由補算檔取得的局數
        log(f"phase means: {sum(len(i_) for i_, _ in res)} games from stored parts, {n_ex} extracted, {len(PTt)} test; "  # 記錄各來源局數與仍缺階段平均的局數
            f"games with no phase mean at all: {int((np.abs(target_phase).sum(1) == 0).sum())}")  # 訊息後半：完全沒有階段平均的局數
        target_rows = np.hstack([target_rows, target_phase.astype(np.float32)])  # 支撐列接上階段平均（256 → 640 維）
        del target_phase  # 釋放已接上的階段平均表
        QP = np.zeros((n_queries, 384), np.float32)  # 查詢的階段平均，每個查詢 384 維
        QP[nontest_idx] = np.where(side[nontest_idx][:, None] == 1, POB[src], PTB[src])  # 非測試查詢取對應一方的階段平均
        QP[test_idx] = np.where(side[test_idx][:, None] == 1, POt[qtest[test_idx]], PTt[qtest[test_idx]])  # 測試查詢取對應一方的階段平均
        query_rows = np.hstack([query_rows, QP])  # 查詢列也接上階段平均
    D_IN = target_rows.shape[1]  # 網路輸入維度（256 或 640）
    log(f"var {var}: {len(key)} games of {len(np.unique(owner))} players; games per player: median "  # 記錄局數、玩家數與每人局數
        f"{int(np.median(np.bincount(owner, minlength=n_candidates)))}, max {int(np.bincount(owner, minlength=n_candidates).max())}")  # 訊息後半：每人局數的中位數與最大值
    protos = np.zeros((len(seeds), 5, n_candidates, 128), np.float32)  # 各種子 × 五個網路的原型
    qvec = np.zeros((len(seeds), n_queries, 128), np.float16)  # 各種子的查詢向量
    owner_t = torch.as_tensor(owner, device=dev)  # 各列所屬候選人的索引，放上 GPU
    rep = {}  # 各種子在留出局上的命中摘要
    for seed_idx, seed in enumerate(seeds):  # 逐一種子
        for net_idx, net_fold in enumerate(NETS):  # 逐一交叉擬合網路
            torch.manual_seed(1000 * seed + net_idx)  # 依種子與網路編號固定 torch 的亂數
            rng = np.random.default_rng(1000 * seed + net_idx)  # 同一組編號的 numpy 亂數產生器
            use = ~is_held & (fold != net_fold)  # 可用的列：排除留出局與折 net_fold 的玩家
            n_rows = np.bincount(owner[use], minlength=n_candidates)  # 每位候選人可用的局數
            train_players = np.flatnonzero(n_rows >= MIN_GAMES)  # 局數夠（≥ MIN_GAMES）的玩家才參與訓練
            table_width = int(min(n_rows.max(), W_MAX))  # 抽樣表寬度：最多的局數，上限 W_MAX
            idx = rng.permutation(np.flatnonzero(use))  # 可用的列先打亂
            o = owner[idx]  # 打亂後各列所屬的玩家
            order = np.argsort(o, kind="stable")  # 依玩家穩定排序的順序
            idx, o = idx[order], o[order]  # 列與玩家都排成同一玩家相鄰
            pos = np.arange(len(o)) - np.searchsorted(o, o, side="left")  # 每局在該玩家內的位置
            k_ = pos < table_width  # 只留每位玩家的前 table_width 局
            tab = np.full((n_candidates, table_width), -1, np.int64)  # 玩家 × 局的索引表，先全部填 -1（空）
            tab[o[k_], pos[k_]] = idx[k_]  # 把各局的列索引填入所屬玩家的位置
            cnt = np.minimum(n_rows, table_width)  # 每人可用局數，不超過表寬 table_width
            mu = target_rows[use].mean(0)  # 訓練列的各維平均
            sd = target_rows[use].std(0) + 1e-6  # 訓練列的各維標準差，加小值避免除以 0
            std = lambda A: torch.as_tensor((A - mu) / sd, dtype=torch.float32, device=dev)  # noqa: E731  以訓練列的平均與標準差標準化並放上 GPU 的函式
            std_rows = std(target_rows)  # 全部支撐列標準化後放上 GPU
            tab_t = torch.as_tensor(tab[train_players], device=dev)  # 訓練玩家的索引表
            cnt_t = torch.as_tensor(cnt[train_players], device=dev)  # 訓練玩家的可用局數
            episode_size = min(EPISODE, len(train_players))  # 每回合 episode_size 位玩家，不超過訓練玩家數
            games_per_player = min(S_EP + 1, table_width)  # 每人取 games_per_player 局：1 局查詢＋至多 64 局支撐
            net = EmbedNet(D_IN, 512, 128, 0.1).to(dev)  # 嵌入網路（同 M82），輸出 128 維
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)  # AdamW 最佳化器
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=STEPS, pct_start=0.1)  # OneCycle 學習率排程，共 STEPS 步
            table_pos = torch.arange(table_width, device=dev)  # 抽樣表的位置索引
            tgt_all = torch.arange(episode_size, device=dev)  # 每回合的正解標籤：第 i 個查詢對第 i 位玩家
            net.train()  # 切換到訓練模式
            rk_ = torch.as_tensor(queries["plab"][train_players], device=dev)  # 訓練玩家的等級
            by_rank = [torch.nonzero(rk_ == r_)[:, 0] for r_ in range(10)] if var in ("R", "PR") else None  # 階 R、C：各等級的玩家名單，供同等級回合抽人
            for step in range(STEPS):  # 訓練迴圈
                if by_rank is not None and step % 2 == 1:  # 奇數步：同等級回合
                    pool_ = by_rank[(step // 2) % 10]  # 各等級輪流，取出該等級的玩家名單
                    b = pool_[torch.randperm(len(pool_), device=dev)[:episode_size]]  # 從該等級隨機抽至多 episode_size 位玩家
                else:  # 偶數步或其他變體
                    b = torch.randperm(len(train_players), device=dev)[:episode_size]  # 跨等級隨機抽玩家
                Pn = len(b)  # 本回合實際抽到的玩家數
                tgt = tgt_all[:Pn]  # 本回合的正解標籤
                c = cnt_t[b]  # 抽到的玩家各有幾局可用
                u = torch.rand(Pn, table_width, device=dev).masked_fill(table_pos[None] >= c[:, None], 2.0)  # 隨機排序鍵，空位設為 2 排到最後
                rows = tab_t[b].gather(1, u.argsort(dim=1)[:, :games_per_player])  # 每人隨機取 games_per_player 局的列索引
                zq = net(std_rows[rows[:, 0]])  # 第一局當查詢，編碼成查詢向量
                sm = table_pos[None, 1:games_per_player] < c[:, None]  # 其餘當支撐：標出哪些支撐位置真的有局
                zs = net(std_rows[rows[:, 1:].clamp(min=0)].reshape(-1, D_IN)).reshape(Pn,  # 支撐局的向量，空位歸零
                    games_per_player - 1, -1) * sm[..., None]  # 重排成 [玩家, 支撐局, 維度] 並乘遮罩 sm
                logits = net.log_scale.exp() * zq @ torch.nn.functional.normalize(zs.sum(1), dim=-1).T  # 查詢對各原型（支撐之和單位化）的相似度
                loss = 0.5 * (torch.nn.functional.cross_entropy(logits, tgt)  # 雙向交叉熵
                    + torch.nn.functional.cross_entropy(logits.T, tgt))  # 加上反方向（轉置 logits）的交叉熵
                opt.zero_grad()  # 清除上一步的梯度
                loss.backward()  # 反向傳播算梯度
                opt.step()  # 更新參數
                sched.step()  # 更新學習率
            net.eval()  # 切換到推論模式
            with torch.no_grad():  # 推論不需梯度
                enc = lambda A: torch.cat([net(std(A[i:i + 65536])) for i in range(0, len(A), 65536)])  # noqa: E731  分批編碼，每批 65,536 列
                target_emb = enc(target_rows)  # 全部支撐列的向量
                keep = torch.as_tensor(~is_held, device=dev)  # 非留出局的遮罩
                proto_sum = torch.zeros(n_candidates, 128, device=dev).index_add_(0, owner_t[keep], target_emb[keep])  # 候選人全部非留出局的向量之和
                protos[seed_idx, net_idx] = torch.nn.functional.normalize(proto_sum, dim=-1).cpu().numpy()  # 單位化後存為這個種子、這個網路的原型
                net_queries = np.flatnonzero(qnet == net_idx)  # 由這個網路負責的查詢
                qvec[seed_idx, net_queries] = enc(query_rows[net_queries]).cpu().numpy()  # 編碼這些查詢，存成查詢向量
            log(f"  seed {seed} net {net_fold}: {len(train_players)} players, {int(use.sum())} rows, final loss "  # 記錄訓練玩家數、列數、最後的損失與命中
                f"{float(loss.detach()):.4f}, last episode top-1 {float((logits.argmax(1) == tgt).float().mean()):.3f}")  # 訊息後半：最後的損失與最後一回合的 top-1
        Q, H = int(queries["Q"]), int(queries["H"])  # 查詢表中驗證與留出局兩段的大小
        hq = np.arange(2 * Q, 2 * Q + H)  # 留出本人局在查詢表中的位置
        S_ = qvec[seed_idx, hq].astype(np.float32) @ protos[seed_idx, 4].T  # 留出局查詢對全體網路原型的相似度
        truth = queries["held_truth"]  # 留出局的正解候選人
        r = (S_ > S_[np.arange(H), truth][:, None]).sum(1)  # 正解的名次：分數高於正解的候選人數
        rep[f"seed{seed}"] = {"top1": float((r == 0).mean()),  # 配對器單獨的 top-1／5／20 命中率
            "top5": float((r < 5).mean()), "top20": float((r < 20).mean())}  # top-5 與 top-20 的命中率
        log(f"seed {seed}: matcher alone on the held-out own games, top-1 / top-5 / top-20 "  # 記錄這個種子的命中率，與 M82 對照
            f"{rep[f'seed{seed}']['top1']:.3f} / {rep[f'seed{seed}']['top5']:.3f} / {rep[f'seed{seed}']['top20']:.3f} (M82: 0.074 / 0.181 / 0.309)")  # 三項命中率，括號附 M82 的對照值
    np.savez(CACHE / f"var_{var}.npz", protos=protos, qvec=qvec)  # 寫出變體的向量檔（原型與查詢向量）
    (CACHE / f"var_{var}.json").write_text(json.dumps({"games": int(len(key)), "heldout": rep}, indent=1))  # 寫出摘要：局數與各種子的留出局命中
    log("written")  # 記錄已寫出


def anchors(ident_out, seeds):  # 各折的錨點分數
    """Per fold: scores of the ensemble posterior with the anchor evidence of identifier ident_out (vectorised expected-score decision), and of the base."""
    out = []  # 每折一組結果
    for v in FOLDS:  # 驗證折 1–4
        true_levels, n_games, pid, q = load_fold(v)  # 該折的題目：正解、題目局數、玩家與題目表
        P = np.mean([np.load(ES / f"val{v}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 基礎集成各成員 × 種子的平均機率
                for arm in s2.STD for s in seeds], axis=0)  # 走訪標準結構與指定種子，沿成員軸平均
        te, logE, _ = s2.evidence_per_query(ident_out, v)  # 以其餘三折校正的每局對數證據與其所在的列
        key_row = {k: i for i, k in enumerate(ident_out["key"][te])}  # 局鍵→證據列的對照
        L = np.zeros_like(P)  # 每題的對數證據，先全部填 0
        for i, gk in enumerate(q["game_keys"]):  # 逐題
            rows = [key_row[k] for k in gk if k in key_row]  # 該題有證據的對局
            if rows:  # 有證據時
                L[i] = logE[rows].sum(axis=0)  # 整題的對數證據＝各局相加
        Pf = P * np.exp(L - L.max(axis=1, keepdims=True))  # 基礎機率乘上證據（先減每題最大值以免溢位）
        out.append((SM[(Pf @ SM).argmax(1), true_levels], SM[(P @ SM).argmax(1), true_levels],  # 融合後與基礎的期望分數決策得分，連同正解、局數、玩家
                np.asarray(true_levels), np.asarray(n_games), np.asarray(pid)))  # 正解、局數與玩家，皆轉成陣列
    return out  # 回傳各折結果


def make_matcher_scorer(players, var, dev, members, excl, net):  # 建立查詢的配對器計分函式
    """stage_eval 的準備段：載入該變體所選成員的原型與查詢向量，建立計算查詢配對器分數的 zm 函式；回傳這個 zm 函式。"""
    import torch  # 需要 GPU 的階段才匯入
    n_candidates = len(players)  # 候選人數
    V = np.load(CACHE / f"var_{var}.npz")  # 該變體的向量檔
    protos = torch.as_tensor(V["protos"][members], device=dev)  # 所選成員的原型，放上 GPU
    qvec = V["qvec"][members]  # 所選成員的查詢向量

    def zm(ids):  # 查詢的配對器分數
        """Matcher score of queries `ids` [n, n_candidates]: per member standardised over the valid candidates, averaged over the members."""
        ex = torch.as_tensor(excl[ids], device=dev)  # 要排除的候選人（驗證查詢的本人）
        valid = torch.ones(len(ids), n_candidates, device=dev, dtype=torch.bool)  # 有效候選人遮罩，先全部設為有效
        if (ex >= 0).any():  # 有需要排除的查詢
            r = torch.nonzero(ex >= 0)[:, 0]  # 需要排除本人的查詢
            valid[r, ex[r]] = False  # 把這些查詢的本人標成無效
        out = torch.zeros(len(ids), n_candidates, device=dev)  # 各成員累加的分數
        nj = torch.as_tensor(net[ids], device=dev).long()  # 每個查詢負責的網路
        for m in range(len(members)):  # 逐一成員
            S = torch.zeros(len(ids), n_candidates, device=dev)  # 該成員對各候選人的相似度，先填 0
            qv = torch.as_tensor(qvec[m, ids].astype(np.float32), device=dev)  # 該成員的查詢向量
            for j in range(5):  # 五個交叉擬合網路
                s = nj == j  # 由網路 j 負責的查詢
                if s.any():  # 有才計算
                    S[s] = qv[s] @ protos[m, j].T  # 與網路 j 原型的餘弦相似度
            cnt = valid.sum(1, keepdim=True)  # 每個查詢的有效候選人數
            mu = (S * valid).sum(1, keepdim=True) / cnt  # 有效候選人上的平均
            sd = (((S - mu) ** 2 * valid).sum(1, keepdim=True) / cnt).sqrt().clamp(min=1e-12)  # 有效候選人上的標準差，設下限避免除以 0
            out += (S - mu) / sd  # 標準化後累加到成員總分
        return out / len(members), valid  # 成員平均與有效遮罩
    return zm  # 交回建好的 zm 計分函式


def run_anchor_tests_and_decide(base, val, d82, log, rep, tag):  # 執行錨點檢定並決定是否採用
    """stage_eval 的檢定段：用兩組種子比較新識別器、5e 與基礎集成的錨點分數，依事先登錄的條件與快取檢查決定是否採用，寫出評估結果並在有候選檔時更新上傳指示，沒有回傳值。"""
    ZN = {**base, "opp_lab": val["f_opp_lab"], "opp_m": val["f_opp_m"],  # 新識別器的錨點輸入
        "imp_m": val["f_imp_m"], "imp_lab": val["f_imp_lab"]}  # 冒充者的 margin 與等級
    ZO = {**base, "opp_lab": d82["f5e_opp_lab"], "opp_m": d82["f5e_opp_m"],  # 5e 的錨點輸入
        "imp_m": d82["f5e_imp_m"], "imp_lab": d82["f5e_imp_lab"]}  # 5e 冒充者的 margin 與等級
    seed_pass = []  # 收集兩組種子的主檢定是否通過
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子（主檢定與重複驗證）
        A, B_ = anchors(ZN, seeds), anchors(ZO, seeds)  # 新識別器與 5e 的各折錨點分數
        y, n, pid = (np.concatenate([x[k] for x in A]) for k in (2, 3, 4))  # 四折合併的正解、題目局數與玩家
        res = {}  # 這組種子的三組比較結果
        for label, a, c in (("new_vs_base", [x[0] for x in A], [x[1] for x in A]),  # 三組比較：新對基礎、5e 對基礎、新對 5e
                ("5e_vs_base", [x[0] for x in B_], [x[1] for x in B_]),  # 第二組：5e 識別器對基礎集成
                ("new_vs_5e", [x[0] for x in A], [x[0] for x in B_])):  # 第三組：新識別器對 5e 識別器
            dd = paired_diff(np.concatenate(a), np.concatenate(c), y, pid, n, sizes=SIZES, n=5000)  # 玩家層 bootstrap 的配對差（5,000 次）
            pf = [balanced_mean_over_n(u, x[2], x[3], sizes=SIZES) - balanced_mean_over_n(v_, x[2], x[3], sizes=SIZES)  # 各折的類別平衡分數差
                for u, v_, x in zip(a, c, A)]  # 逐折配對兩邊得分與該折的正解、局數
            good = (dd["ci95"][0] > 0) and (sum(e > 0 for e in pf) >= 3) and (dd["diff"] >= 0.0025)  # M37：CI 下界 > 0、≥ 3/4 折為正、差 ≥ 0.0025
            res[label] = {**dd, "per_fold": pf, "pass": bool(good)}  # 記下這組比較的配對差、各折差與是否通過
            log(f"  seeds {seeds} {label:12s} {dd['diff']:+.4f} [{dd['ci95'][0]:+.4f}, {dd['ci95'][1]:+.4f}]  folds "  # 記錄差、信賴區間與各折
                + " ".join(f"{e:+.4f}" for e in pf) + f"  -> {'PASS' if good else 'no'}")  # 各折的差與是否通過
        rep[f"seeds_{seeds[0]}"] = res  # 以這組種子的第一個編號為鍵存入報告
        seed_pass.append(res["new_vs_5e"]["pass"])  # 主檢定看新識別器對 5e 是否通過
    ref = RV / "m84_ref_eval.json"  # 快取檢查結果檔的路徑
    cache_ok = bool(json.loads(ref.read_text())["cache_ok"]) if ref.exists() else False  # 讀快取檢查的結果；沒有檔案視為未通過
    rep["cache_ok"] = cache_ok  # 把快取檢查的結果記入報告
    rep["adopt"] = bool(all(seed_pass) and cache_ok)  # 兩組種子都過且快取檢查通過才採用
    log(f"PRE-REGISTERED: variant {tag} passes against the 5e identifier: {'YES' if rep['adopt'] else 'NO'}"  # 記錄事先登錄的判定；快取檢查沒過時加註
        + ("" if cache_ok else " (cache check missing or failed)"))  # 快取檢查缺少或失敗時的附註
    (RV / f"m84_{tag}_eval.json").write_text(json.dumps(rep, indent=1, default=float))  # 寫出評估結果
    if TAGS[tag][2] is not None:  # 有候選檔編號的變體
        finalize()  # 更新上傳指示與候選檔


def stage_eval(tag):  # 單一配對來源的評估（取代 5e 的配對器）
    import torch  # 需要 GPU 的階段才匯入
    t0 = time.time()  # 起始時間，用來算經過秒數
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附經過秒數的記錄函式
    var, members, _ = TAGS[tag]  # 標記對應的 var 檔與成員
    dev = "cuda"  # 在 GPU 上計算
    queries = np.load(CACHE / "queries.npz")  # 讀入查詢表
    players, plab, excl, net = queries["players"], queries["plab"], queries["excl"], queries["net"]  # 候選人、其等級、各查詢要排除的本人與負責的網路
    n_val, n_held, n_test = int(queries["Q"]), int(queries["H"]), int(queries["T"])  # 查詢表中驗證、留出局與測試三段的大小
    zm = make_matcher_scorer(players, var, dev, members, excl, net)  # 載入向量並取得配對器計分函式
    hq = np.arange(2 * n_val, 2 * n_val + n_held)  # 留出本人局在查詢表中的位置
    hb = np.load(CACHE / "block_held.npy").astype(np.float32)  # 留出本人局的區塊分數（快取）
    zh = torch.cat([zm(hq[i:i + 4096])[0] for i in range(0, n_held, 4096)]).cpu().numpy()  # 留出本人局的配對器分數，每批 4,096 個查詢
    truth = queries["held_truth"]  # 留出局的正解候選人
    w5e = json.loads((M82 / "report.json").read_text())["weights"]["5e"]["matcher"]  # M82 報告中 5e 的配對器權重
    fusion_weights = np.array([1.0, w5e]) if tag == "ref" else ident_pool_mod.fit_weights([hb, zh], truth)  # ref 沿用 M82 的權重，其餘在留出局上重新擬合
    r = lambda F: (F > F[np.arange(n_held), truth][:, None]).sum(1)  # noqa: E731  正解候選人的名次
    rk = r(fusion_weights[0] * hb + fusion_weights[1] * zh)  # 融合分數下正解候選人的名次
    acc = {"top1": float((rk == 0).mean()), "top5": float((rk < 5).mean()), "top20": float((rk < 20).mean())}  # 融合後的 top-1／5／20 命中率
    log(f"tag {tag}: weights block {fusion_weights[0]:.2f}, matcher {fusion_weights[1]:.2f}; held-out own games, fused "  # 記錄權重與留出局命中
        f"top-1 / top-5 / top-20 {acc['top1']:.3f} / {acc['top5']:.3f} / {acc['top20']:.3f} (M82 5e: 0.268 / 0.437 / 0.588)")  # 訊息後半：融合的三項命中，附 M82 5e 對照值
    idx = np.concatenate([np.load(CACHE / f"idx_{k}of4.npy") for k in range(4)])  # 四個分片的查詢編號
    blk = np.concatenate([np.load(CACHE / f"block_{k}of4.npy") for k in range(4)])  # 四個分片的區塊分數
    order = np.argsort(idx)  # 依查詢編號排序的順序
    idx = idx[order]  # 查詢編號排成由小到大
    assert np.array_equal(idx, np.concatenate([np.arange(2 * n_val),  # 確認涵蓋留出局以外的所有查詢
                np.arange(2 * n_val + n_held, 2 * n_val + n_held + 2 * n_test)]))  # 以及跳過留出局之後的測試查詢索引
    best_cand = np.zeros(len(idx), np.int64)  # 每個查詢的最佳候選人，先填 0
    margins = np.zeros(len(idx))  # 每個查詢的 margin，先填 0
    for i in range(0, len(idx), 2048):  # 每批 2,048 個查詢
        ids = idx[i:i + 2048]  # 這一批的查詢編號
        z, valid = zm(ids)  # 這一批的配對器分數與有效遮罩
        F = fusion_weights[0] * torch.as_tensor(blk[order[i:i + 2048]].astype(np.float32),  # 區塊分數與配對器分數依權重融合
            device=dev) + fusion_weights[1] * z  # 指定裝置，再加上配對器分數乘其權重
        F = F.masked_fill(~valid, -float("inf"))  # 無效候選人設為負無限大，不會被選到
        top = F.topk(2, dim=1)  # 取融合分數的前兩名
        best_cand[i:i + 2048] = top.indices[:, 0].cpu().numpy()  # 記下第一名的候選人
        margins[i:i + 2048] = (top.values[:, 0] - top.values[:, 1]).cpu().numpy()  # 第一、二名分數之差（margin）
    del blk  # 釋放區塊分數
    log("all queries fused")  # 記錄全部查詢已融合
    o, t_, to, tt = slice(0, n_val), slice(n_val, 2 * n_val), slice(2 * n_val,  # 各段的切片：驗證對手側、驗證本人側、測試對手側、測試本人側
        2 * n_val + n_test), slice(2 * n_val + n_test, 2 * n_val + 2 * n_test)  # 測試對手側的終點與測試本人側的範圍
    d82 = dict(np.load(RV / "m82_val.npz"))  # M82 的驗證端輸出
    t82 = dict(np.load(RV / "m82_test.npz"))  # M82 的測試端輸出
    base = {k: d82[k] for k in ("key", "pid", "fold", "y", "hd", "target_black")}  # 沿用 M82 驗證端的基本欄位（局鍵、玩家、折等）
    val = {**base, "f_opp_lab": plab[best_cand[o]], "f_opp_m": margins[o],  # 驗證端：對手與冒充者的等級與 margin
        "f_opp_best": players[best_cand[o]], "f_imp_lab": plab[best_cand[t_]], "f_imp_m": margins[t_]}  # 對手側最佳候選人、冒充者的等級與 margin
    np.savez_compressed(RV / f"m84_{tag}_val.npz", **val)  # 寫出驗證端的識別器輸出
    np.savez_compressed(RV / f"m84_{tag}_test.npz", qid=t82["qid"], hd=t82["hd"], target_black=t82["target_black"],  # 寫出測試端的識別器輸出（對手側與本人側）
        f_opp_lab=plab[best_cand[to]], f_opp_m=margins[to], f_opp_best=players[best_cand[to]],  # 對手側的等級、margin 與最佳候選人
        f_tgt_lab=plab[best_cand[tt]], f_tgt_m=margins[tt], f_tgt_best=players[best_cand[tt]])  # 本人側的等級、margin 與最佳候選人
    same = float((val["f_opp_best"] == d82["f5e_opp_best"]).mean())  # 驗證對手側與 5e 頂尖候選人相同的比例
    same_t = float((players[best_cand[to]] == t82["f5e_opp_best"]).mean())  # 測試對手側與 5e 頂尖候選人相同的比例
    rep = {"weights": fusion_weights.tolist(), "heldout_fused": acc,  # 摘要：權重、留出局命中、與 5e 的一致率
        "same_top_candidate_as_5e": {"validation": same, "test": same_t}}  # 驗證與測試端與 5e 最佳候選人的一致率
    log(f"same top candidate as M82's 5e identifier: validation opponent side {same:.4f}, test opponent side "  # ref 時一併判定快取檢查
        f"{same_t:.4f}" + (f" -> cache check {'OK' if min(same, same_t) >= 0.98 else 'FAILED'}"  # 測試端一致率；兩者皆達 0.98 才算快取檢查通過
            if tag == "ref" else ""))  # 只有 ref 標記才附上快取檢查結果
    if tag == "ref":  # 快取檢查的分支
        rep["cache_ok"] = bool(min(same, same_t) >= 0.98)  # 一致率 ≥ 0.98 才算通過快取檢查
        (RV / "m84_ref_eval.json").write_text(json.dumps(rep, indent=1))  # 寫出 m84_ref_eval.json
        return  # ref 只做快取檢查，到此結束
    run_anchor_tests_and_decide(base, val, d82, log, rep, tag)  # 做兩組種子的檢定並寫出判定


def source_scores(ids, n_candidates, dev, excl, net, src):  # 各配對來源的標準化分數（M84 的多來源評估與 M127 的融合讀出共用）
    """回傳查詢 ids 在每個來源上的配對分數 [n, n_candidates]（在有效候選人上標準化、對成員取平均）與有效候選人遮罩。n_candidates 是候選人數，dev、excl、net、src 是呼叫端函式內的同名變數。"""
    import torch  # 延後匯入：本模組在匯入時不載入 torch
    ex = torch.as_tensor(excl[ids], device=dev)  # 各查詢要排除的候選人（本人），負值＝不排除
    valid = torch.ones(len(ids), n_candidates, device=dev, dtype=torch.bool)  # 有效候選人遮罩，先全部設為有效
    r = torch.nonzero(ex >= 0)[:, 0]  # 需要排除本人的查詢
    valid[r, ex[r]] = False  # 把這些查詢的本人標成無效
    nj = torch.as_tensor(net[ids], device=dev).long()  # 每個查詢負責的網路
    cnt = valid.sum(1, keepdim=True)  # 每個查詢的有效人數
    out = []  # 收集各來源的分數
    for protos, qvec in src:  # 逐一來源
        matcher_score = torch.zeros(len(ids), n_candidates, device=dev)  # 該來源的累加分數
        for m in range(protos.shape[0]):  # 逐一成員
            S = torch.zeros(len(ids), n_candidates, device=dev)  # 該成員對各候選人的相似度，先填 0
            qv = torch.as_tensor(qvec[m, ids].astype(np.float32), device=dev)  # 該成員的查詢向量
            for j in range(5):  # 五個交叉擬合網路
                s = nj == j  # 由網路 j 負責的查詢
                if s.any():  # 有才計算
                    S[s] = qv[s] @ protos[m, j].T  # 與原型的相似度
            mu = (S * valid).sum(1, keepdim=True) / cnt  # 有效候選人上的平均
            matcher_score += (S - mu) / (((S - mu) ** 2 * valid).sum(1, keepdim=True) / cnt).sqrt().clamp(min=1e-12)  # 在有效候選人上標準化後累加到該來源的分數
        out.append(matcher_score / protos.shape[0])  # 成員平均
    return out, valid  # 各來源分數與有效遮罩


def stage_eval_multi(tag):  # 多個配對來源的融合評估（M88 起）
    """M88: as stage_eval, for a fusion of the cached block with several matcher sources (MULTI[tag]); one weight per source, fitted on the
    held-out own games together with the block's."""
    import torch  # 需要 GPU 的階段才匯入
    t0 = time.time()  # 起始時間，用來算經過秒數
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附經過秒數的記錄函式
    dev = "cuda"  # 在 GPU 上計算
    queries = np.load(CACHE / "queries.npz")  # 讀入查詢表
    players, plab, excl, net = queries["players"], queries["plab"], queries["excl"], queries["net"]  # 候選人、其等級、各查詢要排除的本人與負責的網路
    n_val, n_held, n_test = int(queries["Q"]), int(queries["H"]), int(queries["T"])  # 查詢表中驗證、留出局與測試三段的大小
    C = len(players)  # 候選人數
    src = []  # src 收集各來源的原型與查詢向量
    for var, members in MULTI[tag]:  # 逐一配對來源
        V = np.load(CACHE / f"var_{var}.npz")  # 該來源的變體向量檔
        members = [m_ for m_ in members if m_ < len(V["protos"])]  # 只取實際存在的成員（少了種子時自動退回）
        src.append((torch.as_tensor(V["protos"][members], device=dev), V["qvec"][members]))  # 加入該來源的原型與查詢向量

    def zs(ids):  # 各來源的配對器分數
        """Per source the matcher score of queries `ids` [n, C] (standardised over the valid candidates, averaged over the members) and the valid mask."""
        return source_scores(ids, C, dev, excl, net, src)  # 本體在本檔的 source_scores（重複函式合併後的共用版本）
    hq = np.arange(2 * n_val, 2 * n_val + n_held)  # 留出本人局在查詢表中的位置
    hb = np.load(CACHE / "block_held.npy").astype(np.float32)  # 留出本人局的區塊分數（快取）
    zh = [x.cpu().numpy() for x in zs(hq)[0]]  # 各來源在留出本人局上的配對器分數
    truth = queries["held_truth"]  # 留出局的正解候選人
    fusion_weights = ident_pool_mod.fit_weights([hb, *zh], truth)  # 在留出本人局上擬合區塊與各來源的權重
    rnk = lambda F: (F > F[np.arange(n_held), truth][:, None]).sum(1)  # noqa: E731  算正解候選人名次的函式
    acc = {}  # 留出局的命中
    for name, cand_scores in ([(f"source{k} ({MULTI[tag][k][0]}) alone", zh[k]) for k in range(len(zh))]  # 各來源單獨與融合後
            + [("fused", fusion_weights[0] * hb + sum(fusion_weights[k + 1] * zh[k] for k in range(len(zh))))]):  # 融合：區塊分數加各來源分數，各乘其權重
        r_ = rnk(cand_scores)  # 該組分數下正解候選人的名次
        acc[name] = {"top1": float((r_ == 0).mean()), "top5": float((r_ < 5).mean()), "top20": float((r_ < 20).mean())}  # 計算 top-1／5／20 命中率
    log(f"tag {tag}: weights block {fusion_weights[0]:.2f}, "  # 記錄權重與命中
        + ", ".join(f"{MULTI[tag][k][0]} {fusion_weights[k + 1]:.2f}" for k in range(len(zh)))  # 各配對來源的名稱與權重
        + " | held-out own games top-1 / top-5 / top-20: "  # 分隔後接留出局命中的標題
        + "; ".join(f"{k} {x['top1']:.3f}/{x['top5']:.3f}/{x['top20']:.3f}" for k, x in acc.items())  # 各來源與融合的三項命中，以分號串接
        + " (M82 5e fused: 0.268/0.437/0.588)")  # 附 M82 5e 融合的對照值
    idx = np.concatenate([np.load(CACHE / f"idx_{k}of4.npy") for k in range(4)])  # 四個分片的查詢編號
    blk = np.concatenate([np.load(CACHE / f"block_{k}of4.npy") for k in range(4)])  # 四個分片的區塊分數
    order = np.argsort(idx)  # 依查詢編號排序的順序
    idx = idx[order]  # 查詢編號排成由小到大
    best_cand = np.zeros(len(idx), np.int64)  # 每個查詢的最佳候選人，先填 0
    margins = np.zeros(len(idx))  # 每個查詢的 margin，先填 0
    for i in range(0, len(idx), 2048):  # 每批 2,048 個查詢
        z, valid = zs(idx[i:i + 2048])  # 這一批各來源的分數與有效遮罩
        cand_scores = fusion_weights[0] * torch.as_tensor(blk[order[i:i + 2048]].astype(np.float32), device=dev)  # 區塊分數乘上權重，作為融合的起點
        for k in range(len(z)):  # 逐一加上各來源
            cand_scores = cand_scores + fusion_weights[k + 1] * z[k]  # 加權相加
        top = cand_scores.masked_fill(~valid, -float("inf")).topk(2, dim=1)  # 排除無效候選人後取融合分數的前兩名
        best_cand[i:i + 2048] = top.indices[:, 0].cpu().numpy()  # 記下最佳候選人
        margins[i:i + 2048] = (top.values[:, 0] - top.values[:, 1]).cpu().numpy()  # 第一、二名分數之差（margin）
    del blk  # 釋放區塊分數
    o, t_, to, tt = slice(0, n_val), slice(n_val, 2 * n_val), slice(2 * n_val,  # 各段的切片：驗證對手側、驗證本人側、測試對手側、測試本人側
        2 * n_val + n_test), slice(2 * n_val + n_test, 2 * n_val + 2 * n_test)  # 測試對手側的終點與測試本人側的範圍
    d82 = dict(np.load(RV / "m82_val.npz"))  # M82 的驗證端輸出
    t82 = dict(np.load(RV / "m82_test.npz"))  # M82 的測試端輸出
    base = {k: d82[k] for k in ("key", "pid", "fold", "y", "hd", "target_black")}  # 沿用 M82 驗證端的基本欄位（局鍵、玩家、折等）
    val = {**base, "f_opp_lab": plab[best_cand[o]], "f_opp_m": margins[o],  # 驗證端輸出
        "f_opp_best": players[best_cand[o]], "f_imp_lab": plab[best_cand[t_]], "f_imp_m": margins[t_]}  # 對手側最佳候選人、冒充者的等級與 margin
    np.savez_compressed(RV / f"m84_{tag}_val.npz", **val)  # 寫出驗證端的識別器輸出
    np.savez_compressed(RV / f"m84_{tag}_test.npz", qid=t82["qid"], hd=t82["hd"], target_black=t82["target_black"],  # 寫出測試端的識別器輸出（對手側與本人側）
        f_opp_lab=plab[best_cand[to]], f_opp_m=margins[to], f_opp_best=players[best_cand[to]],  # 對手側的等級、margin 與最佳候選人
        f_tgt_lab=plab[best_cand[tt]], f_tgt_m=margins[tt], f_tgt_best=players[best_cand[tt]])  # 本人側的等級、margin 與最佳候選人
    rep = {"weights": fusion_weights.tolist(), "heldout": acc,  # 摘要：權重、命中、與 5e 的一致率
        "same_top_candidate_as_5e": {"validation": float((val["f_opp_best"] == d82["f5e_opp_best"]).mean()),  # 驗證對手側與 5e 最佳候選人的一致率
            "test": float((players[best_cand[to]] == t82["f5e_opp_best"]).mean())}}  # 測試對手側與 5e 最佳候選人的一致率
    ZN = {**base, "opp_lab": val["f_opp_lab"], "opp_m": val["f_opp_m"],  # 新識別器的錨點輸入
        "imp_m": val["f_imp_m"], "imp_lab": val["f_imp_lab"]}  # 冒充者的 margin 與等級
    ZO = {**base, "opp_lab": d82["f5e_opp_lab"], "opp_m": d82["f5e_opp_m"],  # 5e 的錨點輸入
        "imp_m": d82["f5e_imp_m"], "imp_lab": d82["f5e_imp_lab"]}  # 5e 冒充者的 margin 與等級
    seed_pass = []  # 收集兩組種子的主檢定是否通過
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
        A, B_ = anchors(ZN, seeds), anchors(ZO, seeds)  # 新識別器與 5e 的各折錨點分數
        y, n, pid = (np.concatenate([x[k] for x in A]) for k in (2, 3, 4))  # 四折合併的正解、題目局數與玩家
        res = {}  # 這組種子的三組比較結果
        for label, a, c in (("new_vs_base", [x[0] for x in A], [x[1] for x in A]),  # 三組比較
                ("5e_vs_base", [x[0] for x in B_], [x[1] for x in B_]),  # 第二組：5e 識別器對基礎集成
                ("new_vs_5e", [x[0] for x in A], [x[0] for x in B_])):  # 第三組：新識別器對 5e 識別器
            dd = paired_diff(np.concatenate(a), np.concatenate(c), y, pid, n, sizes=SIZES, n=5000)  # 玩家層 bootstrap 的配對差（5,000 次）
            pf = [balanced_mean_over_n(u, x[2], x[3], sizes=SIZES) - balanced_mean_over_n(v_, x[2], x[3], sizes=SIZES)  # 各折的類別平衡分數差
                for u, v_, x in zip(a, c, A)]  # 逐折配對兩邊得分與該折的正解、局數
            good = (dd["ci95"][0] > 0) and (sum(e > 0 for e in pf) >= 3) and (dd["diff"] >= 0.0025)  # M37 門檻：CI 下界 > 0、≥ 3/4 折為正、差 ≥ 0.0025
            res[label] = {**dd, "per_fold": pf, "pass": bool(good)}  # 記下這組比較的配對差、各折差與是否通過
            log(f"  seeds {seeds} {label:12s} {dd['diff']:+.4f} [{dd['ci95'][0]:+.4f}, {dd['ci95'][1]:+.4f}]  folds "  # 記錄差、信賴區間、各折與各題目局數的差
                + " ".join(f"{e:+.4f}" for e in pf) + "  by n "  # 各折的差，接「by n」標題
                + " ".join(f"{m_}: {x:+.4f}" for m_, x in dd["by_n"].items()) + f"  -> {'PASS' if good else 'no'}")  # 各題目局數的差與是否通過
        rep[f"seeds_{seeds[0]}"] = res  # 以這組種子的第一個編號為鍵存入報告
        seed_pass.append(res["new_vs_5e"]["pass"])  # 主檢定看新識別器對 5e 是否通過
    ref = RV / "m84_ref_eval.json"  # 快取檢查結果檔的路徑
    cache_ok = bool(json.loads(ref.read_text())["cache_ok"]) if ref.exists() else False  # 快取檢查的結果；沒有檔案視為未通過
    rep["cache_ok"] = cache_ok  # 把快取檢查的結果記入報告
    rep["adopt"] = bool(all(seed_pass) and cache_ok)  # 兩組種子都過且快取檢查通過才採用
    log(f"PRE-REGISTERED: identifier {tag} passes against the 5e identifier: {'YES' if rep['adopt'] else 'NO'}")  # 記錄事先登錄的判定
    (RV / f"m84_{tag}_eval.json").write_text(json.dumps(rep, indent=1, default=float))  # 寫出這個標記的評估結果
    finalize()  # 更新上傳指示與候選檔


def stage_wgrid():  # 階 W：融合權重以錨點分數選定
    """Rung W: the matcher's fusion weight chosen by the anchors' score instead of the held-out identification likelihood. One pass fuses
    every weight of WGRID (M82's matcher, cached block); for validation fold v the weight is the one with the best class-balanced score
    (seeds 0-2) on the other three folds; primary = that cross-fitted choice vs M82's weight, M37 on seeds 0-2 and 6-8."""
    import torch  # 需要 GPU 的階段才匯入
    t0 = time.time()  # 起始時間，用來算經過秒數
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附經過秒數的記錄函式
    dev = "cuda"  # 在 GPU 上計算
    q = np.load(CACHE / "queries.npz")  # 讀入查詢表
    players, plab, excl, net = q["players"], q["plab"], q["excl"], q["net"]  # 候選人、其等級、各查詢要排除的本人與負責的網路
    n_val, n_test = int(q["Q"]), int(q["T"])  # 查詢表中驗證與測試兩段的大小
    n_candidates = len(players)  # 候選人數
    V = np.load(CACHE / "var_ref.npz")  # M82 配對器的向量檔（var_ref）
    protos = torch.as_tensor(V["protos"][0], device=dev)  # M82 配對器五個網路的原型
    qvec = V["qvec"][0]  # M82 配對器的查詢向量
    w5e = json.loads((M82 / "report.json").read_text())["weights"]["5e"]["matcher"]  # 現行（M82 的 5e）配對器權重
    grid = [w5e if g is None else g for g in WGRID]  # 格點的 None 換成現行權重
    idx = np.concatenate([np.load(CACHE / f"idx_{k}of4.npy") for k in range(4)])  # 四個分片的查詢編號
    blk = np.concatenate([np.load(CACHE / f"block_{k}of4.npy") for k in range(4)])  # 四個分片的區塊分數
    order = np.argsort(idx)  # 依查詢編號排序的順序
    idx = idx[order]  # 查詢編號排成由小到大
    best_cand = np.zeros((len(grid), len(idx)), np.int64)  # 每個權重各一組最佳候選人
    margins = np.zeros((len(grid), len(idx)))  # 每個權重各一組 margin
    for batch_start in range(0, len(idx), 2048):  # 每批 2,048 個查詢
        ids = idx[batch_start:batch_start + 2048]  # 這一批的查詢編號
        ex = torch.as_tensor(excl[ids], device=dev)  # 各查詢要排除的候選人（本人）
        valid = torch.ones(len(ids), n_candidates, device=dev, dtype=torch.bool)  # 有效候選人遮罩，先全部設為有效
        r = torch.nonzero(ex >= 0)[:, 0]  # 需要排除本人的查詢
        valid[r, ex[r]] = False  # 把這些查詢的本人標成無效
        S = torch.zeros(len(ids), n_candidates, device=dev)  # 各查詢對各候選人的相似度，先填 0
        qv = torch.as_tensor(qvec[ids].astype(np.float32), device=dev)  # 這一批的查詢向量
        nj = torch.as_tensor(net[ids], device=dev).long()  # 每個查詢負責的網路
        for j in range(5):  # 五個交叉擬合網路
            s = nj == j  # 由網路 j 負責的查詢
            if s.any():  # 有才計算
                S[s] = qv[s] @ protos[j].T  # 與原型的相似度
        cnt = valid.sum(1, keepdim=True)  # 每個查詢的有效候選人數
        mu = (S * valid).sum(1, keepdim=True) / cnt  # 有效候選人上的平均
        z = (S - mu) / (((S - mu) ** 2 * valid).sum(1, keepdim=True) / cnt).sqrt().clamp(min=1e-12)  # 在有效候選人上標準化的配對器分數
        B_ = torch.as_tensor(blk[order[batch_start:batch_start + 2048]].astype(np.float32), device=dev)  # 這一批的區塊分數
        for grid_idx, beta in enumerate(grid):  # 逐一候選權重
            top = (B_ + beta * z).masked_fill(~valid, -float("inf")).topk(2, dim=1)  # 該權重下融合分數的前兩名（排除無效候選人）
            best_cand[grid_idx, batch_start:batch_start + 2048] = top.indices[:, 0].cpu().numpy()  # 該權重下的最佳候選人
            margins[grid_idx, batch_start:batch_start + 2048] = (top.values[:, 0] - top.values[:, 1]).cpu().numpy()  # 該權重下第一、二名之差（margin）
    del blk  # 釋放區塊分數
    log(f"fused {len(grid)} weights: " + " ".join(f"{x:.2f}" for x in grid))  # 記錄融合了幾個權重與各自的數值
    val_opp, val_own, test_opp, test_own = slice(0, n_val), slice(n_val, 2 * n_val), slice(2 * n_val,  # 各段的切片：驗證對手側、驗證本人側、測試對手側、測試本人側
        2 * n_val + n_test), slice(2 * n_val + n_test, 2 * n_val + 2 * n_test)  # 測試對手側的終點與測試本人側的範圍
    d82 = dict(np.load(RV / "m82_val.npz"))  # M82 的驗證端輸出
    t82 = dict(np.load(RV / "m82_test.npz"))  # M82 的測試端輸出
    base = {k: d82[k] for k in ("key", "pid", "fold", "y", "hd", "target_black")}  # 沿用 M82 驗證端的基本欄位（局鍵、玩家、折等）
    Z = [{**base, "opp_lab": plab[best_cand[gi][val_opp]], "opp_m": margins[gi][val_opp],  # 每個權重的錨點輸入（對手與冒充者的等級、margin）
            "imp_m": margins[gi][val_own], "imp_lab": plab[best_cand[gi][val_own]]} for gi in range(len(grid))]  # 冒充者的 margin 與等級；走訪每個候選權重
    ref = grid.index(w5e)  # ref＝現行權重在格點中的位置
    rep = {"grid": grid}  # 報告先記下權重格點
    seed_pass = []  # 收集兩組種子是否通過
    pick = None  # 各折選到的權重，尚未選擇
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
        A = [anchors(Z[gi], seeds) for gi in range(len(grid))]  # 每個權重的各折錨點分數
        fold_scores = np.array([[balanced_mean_over_n(A[gi][f][0], A[gi][f][2], A[gi][f][3], sizes=SIZES)  # [權重, 折] 的類別平衡分數
                    for f in range(len(FOLDS))] for gi in range(len(grid))])  # 內層走訪各折，外層走訪每個候選權重
        if pick is None:  # 只在種子 0-2 上選擇一次
            pick = [int(np.argmax(fold_scores[:, [u for u in range(len(FOLDS)) if u != f]].mean(1)))  # 各折取其餘三折平均分數最佳的權重
                for f in range(len(FOLDS))]  # 對每一折各選一次
            final = int(np.argmax(fold_scores.mean(1)))  # 另取四折全體平均最佳者，供寫出輸出用
            log("  score by weight (mean over folds, seeds 0-2): "  # 記錄各權重的分數與選擇
                + " ".join(f"{grid[gi]:.2f}: {fold_scores[gi].mean():.4f}" for gi in range(len(grid)))  # 各候選權重跨折的平均分數
                + f" | cross-fitted picks per fold {[round(grid[x], 2) for x in pick]}; on all folds {grid[final]:.2f}")  # 各折交叉擬合選到的權重與全部折的選擇
        new = [A[pick[f]][f][0] for f in range(len(FOLDS))]  # 各折以交叉擬合選到的權重的得分
        old = [A[ref][f][0] for f in range(len(FOLDS))]  # 各折以現行權重的得分
        y, n, pid = (np.concatenate([x[k] for x in A[ref]]) for k in (2, 3, 4))  # 四折合併的正解、題目局數與玩家
        dd = paired_diff(np.concatenate(new), np.concatenate(old), y, pid, n, sizes=SIZES, n=5000)  # 交叉擬合選擇對現行權重的配對差
        pf = [float(fold_scores[pick[f], f] - fold_scores[ref, f]) for f in range(len(FOLDS))]  # 各折的分數差（選到的權重減現行權重）
        good = (dd["ci95"][0] > 0) and (sum(e > 0 for e in pf) >= 3) and (dd["diff"] >= 0.0025)  # M37 門檻：CI 下界 > 0、≥ 3 折為正、差 ≥ 0.0025
        log(f"  seeds {seeds} cross-fitted weight vs M82's weight {dd['diff']:+.4f} [{dd['ci95'][0]:+.4f}, "  # 記錄比較結果
            f"{dd['ci95'][1]:+.4f}]  folds " + " ".join(f"{e:+.4f}" for e in pf) + f"  -> {'PASS' if good else 'no'}")  # 信賴區間上界、各折的差與是否通過
        rep[f"seeds_{seeds[0]}"] = {"new_vs_5e": {**dd, "per_fold": pf, "pass": bool(good)},  # 記下這組種子的檢定結果與各權重的平均分數
            "score_by_weight": fold_scores.mean(1).tolist()}  # 各權重跨折的平均分數
        seed_pass.append(good)  # 收集這組種子是否通過
    rep.update(picks=[grid[x] for x in pick], final_weight=grid[final],  # 兩組都過且選到的權重不同於現行才採用
        adopt=bool(all(seed_pass) and grid[final] != w5e))  # 採用條件：全部通過且權重不同於 w5e
    log(f"PRE-REGISTERED: rung W passes: {'YES' if rep['adopt'] else 'NO'}")  # 記錄階 W 事先登錄的判定
    grid_idx = final  # 改用四折全體選出的權重
    np.savez_compressed(RV / "m84_W_val.npz", **base, f_opp_lab=plab[best_cand[grid_idx][val_opp]],  # 寫出驗證端輸出（對手與冒充者的等級、margin）
        f_opp_m=margins[grid_idx][val_opp], f_opp_best=players[best_cand[grid_idx][val_opp]],  # 對手側的 margin 與最佳候選人
        f_imp_lab=plab[best_cand[grid_idx][val_own]], f_imp_m=margins[grid_idx][val_own])  # 冒充者的等級與 margin
    np.savez_compressed(RV / "m84_W_test.npz", qid=t82["qid"], hd=t82["hd"], target_black=t82["target_black"],  # 測試端輸出
        f_opp_lab=plab[best_cand[grid_idx][test_opp]], f_opp_m=margins[grid_idx][test_opp],  # 測試對手側的等級與 margin
        f_opp_best=players[best_cand[grid_idx][test_opp]], f_tgt_lab=plab[best_cand[grid_idx][test_own]],  # 對手側最佳候選人與本人側的等級
        f_tgt_m=margins[grid_idx][test_own], f_tgt_best=players[best_cand[grid_idx][test_own]])  # 本人側的 margin 與最佳候選人
    (RV / "m84_W_eval.json").write_text(json.dumps(rep, indent=1, default=float))  # 寫出階 W 的評估結果
    finalize()  # 更新上傳指示與候選檔


def scan_cgrid_matcher_weights(players, var, dev, members, excl, net):  # 掃描各配對器權重的最佳候選人
    """stage_cgrid 的計算段：分批算出全部查詢的配對器分數，對每個候選權重與區塊分數融合後取最佳候選人與 margin；回傳 best_cand、grid 與 margins。"""
    import torch  # 需要 GPU 的階段才匯入
    n_candidates = len(players)  # 候選人數
    V = np.load(CACHE / f"var_{var}.npz")  # 該變體的向量檔
    protos = torch.as_tensor(V["protos"][members], device=dev)  # 成員的原型，放上 GPU
    qvec = V["qvec"][members]  # 成員的查詢向量
    grid = list(CGRID)  # 階 C 的配對器權重候選
    idx = np.concatenate([np.load(CACHE / f"idx_{k}of4.npy") for k in range(4)])  # 四個分片的查詢編號
    blk = np.concatenate([np.load(CACHE / f"block_{k}of4.npy") for k in range(4)])  # 四個分片的區塊分數
    order = np.argsort(idx)  # 依查詢編號排序的順序
    idx = idx[order]  # 查詢編號排成由小到大
    best_cand = np.zeros((len(grid), len(idx)), np.int64)  # 每個權重各一組最佳候選人
    margins = np.zeros((len(grid), len(idx)))  # 每個權重各一組 margin
    for batch_start in range(0, len(idx), 2048):  # 每批 2,048 個查詢
        ids = idx[batch_start:batch_start + 2048]  # 這一批的查詢編號
        ex = torch.as_tensor(excl[ids], device=dev)  # 各查詢要排除的候選人（本人）
        valid = torch.ones(len(ids), n_candidates, device=dev, dtype=torch.bool)  # 有效候選人遮罩，先全部設為有效
        r = torch.nonzero(ex >= 0)[:, 0]  # 需要排除本人的查詢
        valid[r, ex[r]] = False  # 把這些查詢的本人標成無效
        nj = torch.as_tensor(net[ids], device=dev).long()  # 每個查詢負責的網路
        matcher_score = torch.zeros(len(ids), n_candidates, device=dev)  # 各成員的累加分數
        cnt = valid.sum(1, keepdim=True)  # 每個查詢的有效候選人數
        for mi in range(len(members)):  # 逐一成員
            S = torch.zeros(len(ids), n_candidates, device=dev)  # 該成員對各候選人的相似度，先填 0
            qv = torch.as_tensor(qvec[mi, ids].astype(np.float32), device=dev)  # 該成員的查詢向量
            for j in range(5):  # 五個交叉擬合網路
                s = nj == j  # 由網路 j 負責的查詢
                if s.any():  # 有才計算
                    S[s] = qv[s] @ protos[mi, j].T  # 與原型的相似度
            mu = (S * valid).sum(1, keepdim=True) / cnt  # 有效候選人上的平均
            matcher_score += (S - mu) / (((S - mu) ** 2 * valid).sum(1, keepdim=True) / cnt).sqrt().clamp(min=1e-12)  # 在有效候選人上標準化後累加
        matcher_score /= len(members)  # 累加的分數除以成員數，得成員平均
        B_ = torch.as_tensor(blk[order[batch_start:batch_start + 2048]].astype(np.float32), device=dev)  # 這一批的區塊分數
        for grid_idx, beta in enumerate(grid):  # 逐一候選權重
            top = (B_ + beta * matcher_score).masked_fill(~valid, -float("inf")).topk(2, dim=1)  # 該權重下融合分數的前兩名（排除無效候選人）
            best_cand[grid_idx, batch_start:batch_start + 2048] = top.indices[:, 0].cpu().numpy()  # 該權重下的最佳候選人
            margins[grid_idx, batch_start:batch_start + 2048] = (top.values[:, 0] - top.values[:, 1]).cpu().numpy()  # 該權重下第一、二名之差（margin）
    del blk  # 釋放區塊分數
    return best_cand, grid, margins  # 交回最佳候選人、權重表與 margin


def stage_cgrid(tag="C"):  # 階 C：合併版配對器加上權重交叉擬合
    """Rung C: the PR matcher (all games, phase rows, same-level episodes, three seeds averaged) with the fusion weight chosen by the
    anchors' score, cross-fitted over folds on seeds 0-2. Primary: that identifier vs M82's 5e, M37 on seeds 0-2 and 6-8."""
    t0 = time.time()  # 起始時間，用來算經過秒數
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附經過秒數的記錄函式
    var, members, ct_ = TAGS[tag]  # 標記對應的 var 檔、成員與 ct 編號
    dev = "cuda"  # 在 GPU 上計算
    q = np.load(CACHE / "queries.npz")  # 讀入查詢表
    players, plab, excl, net = q["players"], q["plab"], q["excl"], q["net"]  # 候選人、其等級、各查詢要排除的本人與負責的網路
    n_val, n_test = int(q["Q"]), int(q["T"])  # 查詢表中驗證與測試兩段的大小
    best_cand, grid, margins = scan_cgrid_matcher_weights(players, var, dev, members, excl, net)  # 算出各權重下的最佳候選人與 margin
    log(f"fused {len(grid)} weights: " + " ".join(f"{x:.2f}" for x in grid))  # 記錄融合了幾個權重與各自的數值
    val_opp, val_own, test_opp, test_own = slice(0, n_val), slice(n_val, 2 * n_val), slice(2 * n_val,  # 各段的切片：驗證對手側、驗證本人側、測試對手側、測試本人側
        2 * n_val + n_test), slice(2 * n_val + n_test, 2 * n_val + 2 * n_test)  # 測試對手側的終點與測試本人側的範圍
    d82 = dict(np.load(RV / "m82_val.npz"))  # M82 的驗證端輸出
    t82 = dict(np.load(RV / "m82_test.npz"))  # M82 的測試端輸出
    base = {k: d82[k] for k in ("key", "pid", "fold", "y", "hd", "target_black")}  # 沿用 M82 驗證端的基本欄位（局鍵、玩家、折等）
    Z = [{**base, "opp_lab": plab[best_cand[gi][val_opp]], "opp_m": margins[gi][val_opp],  # 各權重的錨點輸入（對手與冒充者的等級、margin）
            "imp_m": margins[gi][val_own], "imp_lab": plab[best_cand[gi][val_own]]} for gi in range(len(grid))]  # 冒充者的 margin 與等級；走訪每個候選權重
    ZO = {**base, "opp_lab": d82["f5e_opp_lab"], "opp_m": d82["f5e_opp_m"],  # 5e 的錨點輸入
        "imp_m": d82["f5e_imp_m"], "imp_lab": d82["f5e_imp_lab"]}  # 5e 冒充者的 margin 與等級
    rep = {"grid": grid}  # 報告先記下權重格點
    seed_pass = []  # 收集兩組種子是否通過
    pick = None  # 各折選到的權重，尚未選擇
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
        A = [anchors(Z[gi], seeds) for gi in range(len(grid))]  # 每個權重的各折錨點分數
        O = anchors(ZO, seeds)  # 5e 的各折錨點分數
        fold_scores = np.array([[balanced_mean_over_n(A[gi][f][0], A[gi][f][2], A[gi][f][3], sizes=SIZES)  # [權重, 折] 的類別平衡分數
                    for f in range(len(FOLDS))] for gi in range(len(grid))])  # 內層走訪各折，外層走訪每個候選權重
        fo = np.array([balanced_mean_over_n(O[f][0], O[f][2], O[f][3], sizes=SIZES) for f in range(len(FOLDS))])  # 5e 各折的分數
        if pick is None:  # 只在種子 0-2 上選擇一次
            pick = [int(np.argmax(fold_scores[:, [u for u in range(len(FOLDS)) if u != f]].mean(1)))  # 各折取其餘三折平均分數最佳的權重
                for f in range(len(FOLDS))]  # 對每一折各選一次
            final = int(np.argmax(fold_scores.mean(1)))  # 另取四折全體平均最佳者，供寫出輸出用
            log("  score by weight (mean over folds, seeds 0-2): "  # 記錄各權重的分數與選擇
                + " ".join(f"{grid[gi]:.2f}: {fold_scores[gi].mean():.4f}" for gi in range(len(grid)))  # 各候選權重跨折的平均分數
                + f" | 5e {fo.mean():.4f} | cross-fitted picks per fold {[grid[x] for x in pick]}; on all folds "  # 5e 的分數與各折交叉擬合選到的權重
                f"{grid[final]:.2f}")  # 全部折一起選到的權重
        new = [A[pick[f]][f][0] for f in range(len(FOLDS))]  # 各折以交叉擬合選到的權重的得分
        old = [O[f][0] for f in range(len(FOLDS))]  # 各折 5e 的得分
        y, n, pid = (np.concatenate([x[k] for x in O]) for k in (2, 3, 4))  # 四折合併的正解、題目局數與玩家
        dd = paired_diff(np.concatenate(new), np.concatenate(old), y, pid, n, sizes=SIZES, n=5000)  # 交叉擬合選擇對 5e 的配對差
        pf = [float(fold_scores[pick[f], f] - fo[f]) for f in range(len(FOLDS))]  # 各折的分數差（選到的權重減 5e）
        good = (dd["ci95"][0] > 0) and (sum(e > 0 for e in pf) >= 3) and (dd["diff"] >= 0.0025)  # M37 門檻：CI 下界 > 0、≥ 3 折為正、差 ≥ 0.0025
        log(f"  seeds {seeds} C (cross-fitted weight) vs 5e {dd['diff']:+.4f} [{dd['ci95'][0]:+.4f}, "  # 記錄比較結果
            f"{dd['ci95'][1]:+.4f}]  folds " + " ".join(f"{e:+.4f}" for e in pf) + f"  -> {'PASS' if good else 'no'}")  # 信賴區間上界、各折的差與是否通過
        rep[f"seeds_{seeds[0]}"] = {"new_vs_5e": {**dd, "per_fold": pf, "pass": bool(good)},  # 記下這組種子的檢定結果與各權重的平均分數
            "score_by_weight": fold_scores.mean(1).tolist()}  # 各權重跨折的平均分數
        seed_pass.append(good)  # 收集這組種子是否通過
    ref = RV / "m84_ref_eval.json"  # 快取檢查結果檔的路徑
    cache_ok = bool(json.loads(ref.read_text())["cache_ok"]) if ref.exists() else False  # 快取檢查的結果；沒有檔案視為未通過
    rep.update(picks=[grid[x] for x in pick], final_weight=grid[final],  # 兩組都過且快取檢查通過才採用
        cache_ok=cache_ok, adopt=bool(all(seed_pass) and cache_ok))  # 快取檢查結果與採用條件
    log(f"PRE-REGISTERED: rung {tag} passes: {'YES' if rep['adopt'] else 'NO'}")  # 記錄這一階事先登錄的判定
    grid_idx = final  # 改用四折全體選出的權重
    np.savez_compressed(RV / f"m84_{tag}_val.npz", **base, f_opp_lab=plab[best_cand[grid_idx][val_opp]],  # 寫出驗證端輸出（對手與冒充者的等級、margin）
        f_opp_m=margins[grid_idx][val_opp], f_opp_best=players[best_cand[grid_idx][val_opp]],  # 對手側的 margin 與最佳候選人
        f_imp_lab=plab[best_cand[grid_idx][val_own]], f_imp_m=margins[grid_idx][val_own])  # 冒充者的等級與 margin
    np.savez_compressed(RV / f"m84_{tag}_test.npz", qid=t82["qid"], hd=t82["hd"], target_black=t82["target_black"],  # 測試端輸出
        f_opp_lab=plab[best_cand[grid_idx][test_opp]], f_opp_m=margins[grid_idx][test_opp],  # 測試對手側的等級與 margin
        f_opp_best=players[best_cand[grid_idx][test_opp]], f_tgt_lab=plab[best_cand[grid_idx][test_own]],  # 對手側最佳候選人與本人側的等級
        f_tgt_m=margins[grid_idx][test_own], f_tgt_best=players[best_cand[grid_idx][test_own]])  # 本人側的 margin 與最佳候選人
    (RV / f"m84_{tag}_eval.json").write_text(json.dumps(rep, indent=1, default=float))  # 寫出評估結果
    if ct_ is not None:  # 有候選檔編號（C 有，Cp 預覽沒有）
        finalize()  # 更新上傳指示與候選檔


def build_readme_and_copy_bundles(md5):  # 組出上傳指示並複製打包檔
    """finalize 的主體段：組出上傳指示 README 的各行，逐版檢視打包檢定結果，把已採用的檔與其不改回版複製到待上傳資料夾；回傳是否有可用的打包檔 has_bundle 與 readme_lines。"""
    readme_lines = [f"# 上傳指示（自動產生，{time.strftime('%Y-%m-%d %H:%M')}）", "", "**2026-11-14 更新：建議的最終檔改為 "  # README 的開頭：目前建議的最終檔與備援
        "ct104b**（`submission_rank_ct104b.csv`，md5 7e00dc32133c，Public 0.8126304，2026-11-14 上傳，歷來最高，已是線上最後一筆；說明見 `ct104_decode.md`）。備援依序為 ct75u（0.8101304）→ ct75s → ct44。以下是 11/13 的說明，保留備查。",  # 11/14 更新的內文：ct104b 的資訊與備援順序
        "", "**（11/13）建議的最終檔：ct75u**（`submission_rank_ct75u.csv`，md5 9974e151b93e，Public 0.8101304，2026-11-13 "  # 空行，接 11/13 建議最終檔 ct75u 的開頭
        "上傳，歷來最高）。**注意：11/13 最後兩次上傳是拆解檔（ct75s_out 0.8092107、ct75s_out_up 0.8076304），線上最後一筆目前不是 ct75u——請再傳一次 ct75u，讀數應為 0.8101304。** ct75u＝ct75s＋五個配方全票通過的 16 題改動。依事先寫下的規則（讀數不低於 ct75s 即建議採用）。備援：ct75s（md5 926f0e7c2153，Public 0.8092107）→ ct44（md5 367ab951442f，Public 0.8067107）。其他讀數：ct73 0.8060501、ct75n 0.8044698。之後若再傳別的檔，最後一筆必須傳回選定的最終檔。",  # ct75u 的重傳提醒、內容、備援與其他讀數
        ""]  # 段落後的空行；結束清單
    if (UPLOAD_DIR / "ct75s_decode.md").exists():  # M102：共同改動的檔案與其解碼表（由 m102_split.py 寫出，重寫這份 README 時保留）
        readme_lines += ["## 目前不用傳任何檔", "", "- `submission_rank_ct75s.csv` 已上傳，Public 0.8092107：共同的 8 題淨多對 1 題、多 1 "  # ct75s 的說明段落
            "題差一級以內（對 ct44 +1.0 分）；由此推得 ct73 獨有的 4 題少對 2 題、ct75n 獨有的 8 題少對 3 題。29 次上傳的讀數聯立仍然相容。對照表與事先寫下的建議見 `ct75s_decode.md`。",  # ct75s 讀數的解讀與對照表所在
            "- 第六版打包（加入與外部玩家一起訓練的認人網路、共五個成員）通過，但選到的配方與第五版相同，產生的檔與 ct75／ct75n 逐位元組相同，沒有新的候選檔。", ""]  # 第六版打包沒有新候選檔的說明；段落後空行
    if (UPLOAD_DIR / "ct104_decode.md").exists():  # M129：2026-11-14 的候選檔（統計量＋「長得像」打包）；重寫這份 README 時保留這段說明
        readme_lines += ["## 2026-11-14 的新候選檔：ct104、ct104a、ct104b", "", "- 三個檔都通過事先登錄的交叉驗證檢定（對 ct75u 規則 +0.003 到 "  # ct104 系列的說明段落
            "+0.005），Public 帳本回測沒有否決；說明、md5 與否決線見 `ct104_decode.md`。要不要上傳、最終用哪一個，由使用者決定。", ""]  # 帳本回測、說明檔所在與由使用者決定；段落後空行
    if (UPLOAD_DIR / "ct75u_decode.md").exists():  # M104：全票通過的候選檔
        readme_lines += ["- `submission_rank_ct75u.csv` 已上傳，Public 0.8101304：對 ct75s 多 1 題差一級以內（+0.37 分），9 題不同。30 "  # ct75u 的說明段落
            "次上傳的讀數聯立仍然相容。交叉驗證對 ct75s 的規則 +0.0046／+0.0036（八折全正）。對照表在 `ct75u_decode.md`。", ""]  # 讀數聯立、交叉驗證結果與對照表所在；段落後空行
    plain = lambda s_: s_.replace("id=SP2y", "全部對局的逐手認人模型（5 個成員：3 seed＋外部玩家版＋對照版）＋分階段比對").replace("id=SP2x",  # noqa: E731  把組合標籤換成中文說明
        "全部對局的逐手認人模型（3 seed＋外部玩家版）＋分階段比對").replace("id=SP2e", "全部對局的逐手認人模型（3 seed）＋分階段比對").replace("id=S2e",  # SP2x 的中文說明，接著換 SP2e 與 S2e
        "全部對局的逐手認人模型（3 seed）").replace("id=SP2", "全部對局的逐手認人模型＋分階段比對").replace("id=S2", "全部對局的逐手認人模型").replace("id=SP",  # S2e 的說明，接著換 SP2、S2 與 SP
        "逐手認人模型＋分階段比對").replace("id=S", "逐手認人模型").replace("id=P3", "比對改用全部對局＋分階段描述").replace("enc",  # SP 的說明，接著換 S、P3 與 enc
        "加入整局編碼器的證據").replace("cc", "證據表依等級分別估").replace("temp",  # enc 的說明，接著換 cc 與 temp
        "20 局的題目證據降溫").replace("pi0", "修正混合權重").replace("+", "；")  # temp 的說明，再換 pi0 並把 + 改成分號
    bundles = []  # 依順位排列的（json、說明）：第一個採用且有檔案者就是要上傳的檔
    for jn, note in (("m86g_bundle.json", "第六版（再加一組與外部公開棋譜玩家一起訓練的認人網路）"),  # 各版打包檢定的結果檔，由新到舊
            ("m86f_bundle.json", "第五版（全部對局的逐手認人模型，3 個 seed 平均）"), ("m86e_bundle.json", "第四版（逐手認人模型用全部對局訓練）"),  # 第五版與第四版的結果檔
            ("m86d_bundle.json", "第三版（含逐手認人模型，全部把握帶）"), ("m86c_bundle.json", "第二版（全部把握帶）"),  # 第三版與第二版（全部把握帶）的結果檔
            ("m86b_bundle.json", "第二版（只用高把握帶）"), ("m86_bundle.json", "第一版")):  # 第二版（只用高把握帶）與第一版的結果檔
        if (RV / jn).exists():  # 有結果檔才處理
            bj_ = json.loads((RV / jn).read_text())  # 讀這一版打包檢定的結果
            bundle_path = ROOT / f"submission_rank_{bj_.get('file', 'ct64')}.csv"  # 對應的候選檔（結果沒註明時為 ct64）
            if jn == "m86g_bundle.json" and not bundle_path.exists():  # 第六版選到第五版的配方：其檔案與 ct75 逐位元組相同，已刪除
                continue  # 略過
            bundles.append((bj_, note, bundle_path, bool(bj_.get("adopt") and bundle_path.exists())))  # 記下是否採用且檔案存在
    has_bundle = any(x[3] for x in bundles)  # 是否有可用的打包檔
    first = True  # first 標記第一個採用的打包檔
    for bj_, note, bundle_path, ok_ in bundles:  # 逐一把打包結果寫進 README
        seed_results = [bj_[k]["bundle_vs_off"] for k in ("seeds_0", "seeds_6")]  # 兩組種子的打包檢定結果（bundle_vs_off）
        up_ = {"ct64": 0.8038092, "ct71": 0.8053895, "ct72": 0.8038092}.get(bj_.get("file"))  # 已上傳過的檔與其 Public 讀數，沒傳過為 None
        old_ = bj_.get("file") in ("ct64", "ct70", "ct71", "ct72")  # 是否為 ct64、ct70 到 ct72 這幾個較早的打包檔
        if ok_:  # 已採用且有檔案
            shutil.copy(bundle_path, UPLOAD_DIR / bundle_path.name)  # 複製到 upload_next/
            if first and bj_.get("file") not in ("ct64", "ct70", "ct71", "ct72"):  # 2026-11-12 起的固定組合方式：不改回 ct44 的改動
                import csv  # 讀寫提交檔
                rd = lambda n_: {r_["question_id"]: r_["pred_rank"]  # noqa: E731  讀提交檔成「題號→等級」
                    for r_ in csv.DictReader(open(ROOT / f"submission_rank_{n_}.csv"))}  # 逐列讀該提交檔的 CSV
                c28_, c44_, cn_ = rd("ct28"), rd("ct44"), rd(bj_["file"])  # 讀 ct28、ct44 與新檔的答案
                fn_ = ROOT / f"submission_rank_{bj_['file']}n.csv"  # 「不改回」版的檔名結尾加 n
                with open(fn_, "w", newline="") as fh:  # 寫出不改回版
                    w_ = csv.writer(fh, lineterminator="\n")  # csv 寫入器，換行固定用 LF
                    w_.writerow(["question_id", "pred_rank"])  # 寫入表頭 question_id、pred_rank
                    w_.writerows([k_, c44_[k_] if c44_[k_] != c28_[k_] else cn_[k_]] for k_ in c44_)  # ct44 已改的題維持 ct44，其餘用新檔
                shutil.copy(fn_, UPLOAD_DIR / fn_.name)  # 把「不改回」版複製到 upload_next/
                nd_ = sum(1 for k_ in c44_ if (c44_[k_] if c44_[k_] != c28_[k_] else cn_[k_]) != c44_[k_])  # 計算「不改回」版對 ct44 改了幾題
                same_ = fn_.read_bytes() == (ROOT / "submission_rank_ct73.csv").read_bytes()  # 是否與現任最終檔 ct73 完全相同
                upn_ = {"ct75n": 0.8044698}.get(fn_.stem.replace("submission_rank_", ""))  # 已上傳過的不改回版
                readme_lines += [  # 不改回版的標題與內容說明
                    f"## {'不必上傳（內容與現任最終檔 ct73 完全相同）' if same_ else '已上傳過（Public ' + format(upn_, '.7f') + '，高於 0.8027 的否決線）' if upn_ is not None else '要傳的檔'}：`{fn_.name}`（md5 {md5(fn_)}）",  # 標題：依是否相同或已上傳決定用語，附檔名與 md5
                    "", f"- 內容：`{bundle_path.name}` 的「不改回」版：ct44 已改過的題目維持 ct44 的答案，其餘用新檔的答案（11/12 起的固定組合方式）。對 ct44 改 "  # 空行，接內容說明：「不改回」版的組合方式
                    f"{nd_} 題。",  # 對 ct44 改動的題數
                      (f"- 完整版 `{bundle_path.name}`（md5 {md5(bundle_path)}）已上傳（Public {up_:.7f}）；CV 上它比「不改回」版高約 0.002 "  # 完整版的說明
                          f"到 0.004，Public 上因為改回了 ct44 的改動而偏低。最終檔選定後，最後一筆必須再傳那個檔。" if up_ is not None  # 已上傳時：Public 偏低的原因與最後一筆的提醒
                          else f"- 完整版 `{bundle_path.name}`（md5 {md5(bundle_path)}）是 CV 最高的版本，兩者期望差約 "  # 未上傳時：完整版是 CV 最高的版本
                          f"0.002；有多的上傳次數可以也傳，但最後一筆請留「不改回」版或現任最終檔。"), ""]  # 上傳建議與最後一筆的提醒；段落後空行
            if first:  # 第一個採用的打包檔
                readme_lines += [  # 標題、內容與選驗分開的估計
                    f"## {'完整版（已上傳，Public ' + format(up_, '.7f') + '）' if up_ is not None and not old_ else '目前不用傳。最新通過的打包檔（已上傳過，Public ' + format(up_, '.7f') + '）' if up_ is not None else '完整版' if bj_.get('file') not in ('ct64', 'ct70', 'ct71', 'ct72') else '要傳的檔'}：`{bundle_path.name}`（md5 {md5(bundle_path)}）",  # 標題：依上傳狀態決定用語，附檔名與 md5
                    "", f"- 內容：ct44 加上一包小改良，{note}（{plain(bj_['picks']['all_folds'])}；設計文件 M86–M90）。", f"- 選與驗分開的 CV "  # 空行，接內容說明與選驗分開估計的開頭
                    f"估計：{seed_results[0]['diff']:+.4f} [{seed_results[0]['ci95'][0]:+.4f}, {seed_results[0]['ci95'][1]:+.4f}]／{seed_results[1]['diff']:+.4f} [{seed_results[1]['ci95'][0]:+.4f}, {seed_results[1]['ci95'][1]:+.4f}]；對 ct44 改 {bj_['test']['changed_vs_ct44']} 題（Public {bj_['test']['public']}／Private {bj_['test']['private']}）。",  # 兩組種子的差與信賴區間、對 ct44 的改動題數
                      "- 已上傳過，不必再傳。讀數高於 0.8027 的否決線，但低於 ct73（0.8060501）與 ct44（0.8067107）。" if up_ is not None  # 上傳狀態的說明
                      and not old_ else "- 已上傳過，不必再傳；它的「不改回」版就是現任最終檔 ct73。" if up_ is not None  # 已上傳的舊檔：其「不改回」版即現任最終檔
                      else "- 傳一次、記下讀數即可；回來後判定（讀數 ≥ 0.8027 才可能取代現任最終檔）。", ""]  # 未上傳時：傳一次並記下讀數；段落後空行
                first = False  # 之後的打包檔只列一行
            else:  # 其他已採用的打包檔
                readme_lines += [f"- 其他已通過的打包檔（不必傳）：`{bundle_path.name}`（md5 {md5(bundle_path)}，{note}，CV "  # 只列一行
                    f"{seed_results[0]['diff']:+.4f}／{seed_results[1]['diff']:+.4f}{'，已上傳過，Public ' + format(up_, '.7f') if up_ is not None else ''}）"]  # 兩組種子的 CV 差；已上傳時附 Public 讀數
        else:  # 沒採用或沒有檔案
            readme_lines += [  # 記下沒過的原因與差
                f"- 打包檢定{note}：{'沒過' if not bj_.get('passed_cv') else '建檔檢查沒過'}（{seed_results[0]['diff']:+.4f}／{seed_results[1]['diff']:+.4f}）。"]  # 沒過的種類（CV 或建檔檢查）與兩組種子的差
    readme_lines += [""]  # 段落空行
    return has_bundle, readme_lines  # 交回有無打包檔與 README 各行


def finalize():  # 產生 upload_next/ 的上傳指示與候選檔
    """upload_next/: the candidate of the highest-priority variant that passed, built with the unchanged composition, and a README for the user."""
    UPLOAD_DIR.mkdir(exist_ok=True)  # 確保 upload_next/ 資料夾存在
    variant_evals = {t: json.loads((RV / f"m84_{t}_eval.json").read_text())  # 讀各變體已有的評估結果
        for t in PRIORITY if (RV / f"m84_{t}_eval.json").exists()}  # 依 PRIORITY 走訪，只取評估檔已存在的變體
    passing = [t for t in PRIORITY if variant_evals.get(t, {}).get("adopt")]  # 依事先固定的順位列出通過者
    md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()[:12]  # noqa: E731  檔案 md5 的前 12 碼
    for tag in passing:  # 逐一通過的變體
        cand_num, b = TAGS[tag][2]  # 候選檔與保守版的編號
        cand_path = ROOT / f"submission_rank_ct{cand_num}.csv"  # 候選檔的路徑
        if not cand_path.exists():  # 還沒建檔才建
            r = subprocess.run([sys.executable, "-I", "scripts/m_series/m78_build_candidate.py", "--source", "file",  # 以 m78_build_candidate.py 建檔（組合方式不變，--ref ct44 只是比較基準）
                    "--val", str(RV / f"m84_{tag}_val.npz"), "--test", str(RV / f"m84_{tag}_test.npz"), "--prefix",  # 驗證與測試的識別器輸出檔，接欄位前綴選項
                    "f_", "--ref", "ct44", "--out", cand_num, b], capture_output=True, text=True, cwd=ROOT)  # 前綴值、比較基準、輸出編號；擷取輸出並在 ROOT 執行
            (UPLOAD_DIR / f"build_{tag}.log").write_text(r.stdout + "\n" + r.stderr[-3000:])  # 保存建檔紀錄（標準輸出與錯誤輸出的末段）
            print(r.stdout[-2500:], flush=True)  # 印出建檔輸出的末段
    desc = DESC  # 各變體的中文說明
    has_bundle, readme_lines = build_readme_and_copy_bundles(md5)  # 產生 README 內容並整理待上傳檔
    built = [t for t in passing if (ROOT / f"submission_rank_ct{TAGS[t][2][0]}.csv").exists()]  # 已建好候選檔的單項變體
    if built and has_bundle:  # 已有打包檔時，單項變體只列出不上傳
        for built_tag in built:  # 逐一列出
            built_num = TAGS[built_tag][2][0]  # 該單項變體的候選檔編號
            built_path = ROOT / f"submission_rank_ct{built_num}.csv"  # 該單項變體候選檔的路徑
            readme_lines += [f"- 單項通過 CV 的比對變體（不必傳，已包含在上面的打包檔裡）：`submission_rank_ct{built_num}.csv`（md5 "  # README 註明單項變體不必上傳
                f"{md5(built_path)}，{desc[built_tag]}）"]  # md5 與該變體的中文說明
        readme_lines += [""]  # 段落空行
    elif built:  # 沒有打包檔但有單項候選
        tag = built[0]  # 順位最高的單項候選
        cand_num = TAGS[tag][2][0]  # 它的候選檔編號
        cand_path = ROOT / f"submission_rank_ct{cand_num}.csv"  # 順位最高的單項候選檔的路徑
        shutil.copy(cand_path, UPLOAD_DIR / cand_path.name)  # 複製到 upload_next/
        seed_results = [variant_evals[tag][k]["new_vs_5e"]["diff"] for k in ("seeds_0", "seeds_6")]  # 兩組種子對 5e 的錨點差
        readme_lines += [f"## 要傳的檔：`submission_rank_ct{cand_num}.csv`（md5 {md5(cand_path)}）", "",  # 要傳的檔與說明
            f"- 內容：ct44 的做法，比對成分改成「{desc[tag]}」。CV 對 ct44 的認人方法 {seed_results[0]:+.4f}／{seed_results[1]:+.4f}，兩組 seed 都通過。",  # 內容說明與兩組種子的 CV 差
            "- 傳一次即可，把 Public 讀數記下來；不必當場判斷。",  # 提醒傳一次並記下讀數
              "- 規則（回來後由 Claude 解碼判定）：讀數 ≥ 0.8027（ct44 − 0.004）才取代 ct44。",  # 判定規則與最後一筆的提醒
              "- 最後一筆只在 11/24 截止時才算數；有空的話最後再傳一次 ct44，沒空就不用。", ""]  # 最後一筆的提醒；段落後空行
        for built_tag in built[1:]:  # 其餘通過的單項候選
            built_num = TAGS[built_tag][2][0]  # 其餘通過者的候選檔編號
            built_path = ROOT / f"submission_rank_ct{built_num}.csv"  # 其餘通過者候選檔的路徑
            shutil.copy(built_path, UPLOAD_DIR / built_path.name)  # 也複製到 upload_next/
            readme_lines += [f"- 另一個也通過 CV 的檔（次要，有多的上傳次數再傳）：`submission_rank_ct{built_num}.csv`（md5 "  # README 列為次要候選
                f"{md5(built_path)}，{desc[built_tag]}）"]  # md5 與該變體的中文說明
    elif not has_bundle:  # 完全沒有通過者
        readme_lines += ["## 目前不用傳", "", "- 還沒有任何新候選通過 CV 規則。ct44 維持最終檔。", ""]  # ct44 維持最終檔
    mj = RV / "m85_mirror_eval.json"  # M85 鏡像通道結果檔的路徑
    mir = json.loads(mj.read_text()) if mj.exists() else None  # 讀鏡像通道的結果；沒有檔案則為 None
    f56 = ROOT / "submission_rank_ct56.csv"  # 鏡像通道的候選檔 ct56
    if mir is not None and mir.get("adopt") and f56.exists():  # 鏡像通道通過且已建檔
        shutil.copy(f56, UPLOAD_DIR / f56.name)  # 把 ct56 複製到 upload_next/
        seed_results = [mir[k]["both_vs_forward"]["diff"] for k in ("seeds_0", "seeds_6")]  # 取兩組種子的差（both_vs_forward）
        readme_lines += ["", f"## 也要傳的檔：`submission_rank_ct56.csv`（md5 {md5(f56)}）", "",  # 鏡像通道的說明
            f"- 內容：ct44 再加上「鏡像通道」的證據（測試玩家以對手身分出現在訓練棋譜裡）。CV 在 ct44 的做法之上 {seed_results[0]:+.4f}／{seed_results[1]:+.4f}，兩組 seed 都通過；對 ct44 改 {mir['test']['changed_vs_ct44']} 題（Public {mir['test']['public']}／Private {mir['test']['private']}）。",  # 內容說明、兩組種子的 CV 差與改動題數
              "- 一樣傳一次、記下讀數；≥ 0.8027 才可能取代 ct44，回來後判定。", ""]  # 判定規則
    elif mir is not None:  # 跑完但沒過
        readme_lines += ["", f"- 鏡像通道（M85）：已跑完，{'CV 沒過' if not mir.get('passed_cv') else '測試端安全檢查沒過'}，沒有建檔。"]  # 記下沒過的原因
    else:  # 還沒有結果
        readme_lines += ["", "- 鏡像通道（M85）：尚未完成。"]  # 註明尚未完成
    readme_lines += ["", "## 各變體的狀態", "", "| 變體 | 內容 | 狀態 | 對 ct44 認人方法的錨點差（seed 0–2／6–8） |", "|---|---|---|---|"]  # 各變體狀態表的表頭
    for tag in ("A", "R", "B", "B3", "P", "P3", "W", "C", "S", "SP", "S2", "SP2", "S2e", "SP2e"):  # 依序列出各變體
        if tag in variant_evals:  # 已有評估結果
            seed_results = [variant_evals[tag][k]["new_vs_5e"] for k in ("seeds_0", "seeds_6")]  # 兩組種子對 5e 的錨點差與信賴區間
            readme_lines.append(f"| {tag} | {desc[tag]} | {'通過' if variant_evals[tag]['adopt'] else '沒過'} | "  # 狀態表的一列：是否通過與兩組種子的錨點差
                f"{seed_results[0]['diff']:+.4f} [{seed_results[0]['ci95'][0]:+.4f}, {seed_results[0]['ci95'][1]:+.4f}]／{seed_results[1]['diff']:+.4f} [{seed_results[1]['ci95'][0]:+.4f}, {seed_results[1]['ci95'][1]:+.4f}] |")  # 兩組種子的差與 95% 信賴區間
        else:  # 尚未評估
            readme_lines.append(f"| {tag} | {desc[tag]} | 尚未完成 | — |")  # 標為尚未完成
    readme_lines += ["", "採用順序事先固定為 SP2e > S2e > SP2 > S2 > SP > S > C > P3 > P > B3 > B > R > A > W（設計文件 "  # 採用順序與下載方式
        "M84、M88、M90）。下載：`sftp -P 2222 ...:BK_AICUP_2026-1/upload_next/*`（一次 OTP）。"]  # 設計文件編號與 sftp 下載指令
    (UPLOAD_DIR / "README.md").write_text("\n".join(readme_lines) + "\n")  # 寫出 README
    shutil.copy(ROOT / "submission_rank_ct44.csv", UPLOAD_DIR / "submission_rank_ct44.csv")  # 附上 ct44 當備援
    print("upload_next/README.md written; passing: " + (", ".join(passing) or "none"), flush=True)  # 印出已寫出 README 與通過的變體


if __name__ == "__main__":  # 直接執行時
    ap = argparse.ArgumentParser()  # 建立命令列解析器
    ap.add_argument("--stage", required=True, choices=("embed", "eval", "finalize", "wgrid", "cgrid"))  # --stage：要執行的階段（必填）
    ap.add_argument("--var", default="A")  # --var：embed 階段的變體，預設 A
    ap.add_argument("--tag", default="A")  # --tag：評估的標記，預設 A
    a_ = ap.parse_args()  # 解析命令列參數
    if a_.stage == "embed":  # 訓練配對器變體
        stage_embed(a_.var)  # 訓練 --var 指定的變體（ref 只轉存 M82 的嵌入）
    elif a_.stage == "eval":  # 評估識別器
        stage_eval_multi(a_.tag) if a_.tag in MULTI else stage_eval(a_.tag)  # 多來源的標記走 stage_eval_multi
    elif a_.stage == "wgrid":  # 階 W
        stage_wgrid()  # 權重格點
    elif a_.stage == "cgrid":  # 階 C
        stage_cgrid(a_.tag if a_.tag in ("C", "Cp") else "C")  # 標記為 C 或 Cp，其他一律以 C 執行
    else:  # 其餘即 finalize 階段
        finalize()  # 重寫上傳指示（通過者若還沒有候選檔會先建檔）
