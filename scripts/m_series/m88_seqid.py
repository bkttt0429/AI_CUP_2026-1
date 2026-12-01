"""Section 4M M88 (2026-11-11): single-game identification as the main model -- a sequence-level conditional matcher.
M87's funnel: the opponent is a training player in more than half of the games, the current identifier gets him at top-1 in about a
fifth, and the anchor gain is close to linear in that rate. The M82 / M84 matcher only sees a game side as mean / std (and phase means)
of the trunk vectors. Here a Transformer reads the whole game ply by ply (both players' plies, up to 256): per ply the two 64-dim trunk
vectors (board-pooled, played point), the played point, colour, ply index, the displacement to the previous ply and to the mover's own
previous move, and whether the ply belongs to the SUBJECT side (the side to identify). Output: a unit vector for the subject side.
Training is conditional, as M82: an episode takes P players x M games each; every game is a query against the prototypes (normalised
sums of the players' game vectors, its own left out); cross-entropy over the P players.
Cross-fit as M82: net v never sees fold v's players (validation queries of fold v use it), net -1 sees every player (test, held-out).
  --stage train --net v [--smoke]   trains one network (resumable), keeps the state with the best held-out top-1, writes results/m88/out_{v}.npz
  --stage merge                     results/m84_cache/var_S.npz in m84_variant.py's format (then: m84_variant.py --stage eval --tag S / SP)
"""
import argparse  # 解析命令列參數
import json  # 讀寫訓練紀錄與摘要
import math  # 學習率排程的 cos 與尺度的 log
import multiprocessing as mp  # 平行讀取分段檔
import sys  # 設定匯入路徑
import time  # 計時
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算
import pandas as pd  # 讀取分段檔的對局表與訓練 CSV

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 加入 src 與實驗腳本的路徑
CACHE, M82, OUT = ROOT / "results/m84_cache", ROOT / "results/m82", ROOT / "results/m88"  # 查詢表快取、M82 的留出局清單、本模型的輸出
DIRS = (ROOT / "results/trunk_vec", ROOT / "results/trunk_vec_x40", ROOT / "results/trunk_vec_x80")  # 有逐手向量的訓練分段檔資料夾（base、x40、x80）
TEST = ROOT / "results/ct_submission/vec"  # 測試分段檔資料夾
T_MAX, NETS = 256, (1, 2, 3, 4, -1)  # 每局最多讀 256 手；五個交叉擬合網路
D, LAYERS, HEADS, FFN, DROP, D_OUT = 384, 8, 8, 1536, 0.1, 128  # Transformer 的寬度、層數、注意力頭數、FFN 寬度、dropout 與輸出維度
P_EP, M_EP, STEPS, LR, WD, WARM, EVAL_EVERY, MIN_GAMES = 256, 8, 40000, 3e-4, 0.05, 1000, 5000, 8  # 每回合 256 人 × 8 局、步數、學習率、權重衰減、暖身、評估間隔、參與訓練的最少局數
NONE = 37 * 37  # 位移索引的「無」（虛手、填充或不存在）


def read_part(csv_path):  # 把一個主幹向量分段檔讀成補齊的陣列
    """One trunk-vector part as padded per-game arrays: trunk vectors [G, T_MAX, 128] fp16, point [G, T_MAX] (362 = padding), mover,
    length, the colour of the part's target player (0 Black / 1 White), and the game keys (training) or task numbers (test)."""
    csv_path = Path(csv_path)  # 路徑統一轉成 Path
    tab = pd.read_csv(csv_path, dtype=str, keep_default_na=False)  # 讀入分段檔的對局表
    with np.load(csv_path.with_name(csv_path.name.replace("games_", "moves_").replace(".csv", ".npz"))) as z:  # 對應的逐手向量檔
        g, l, pos, mover, target, row, ply_index = (z["g"], z["l"],  # 盤面／落點向量、落點、執子方、是否本人、所屬局、手數
            z["pos"], z["mover"], z["target"], z["game_row"], z["t"])  # 落點、執子方、是否本人、所屬局與手數
    n_games = len(tab)  # 這個分段檔的局數
    trunk_vecs = np.zeros((n_games, T_MAX, 128), np.float16)  # 主幹向量的補齊陣列（盤面與落點各 64 維）
    POS = np.full((n_games, T_MAX), 362, np.int16)  # 落點陣列，以 362 填充
    MOV = np.zeros((n_games, T_MAX), np.int8)  # 執子方陣列
    SUBJ = np.zeros(n_games, np.int8)  # 各局目標玩家的顏色
    m = ply_index < T_MAX  # 只留前 256 手（T_MAX 以內）
    trunk_vecs[row[m], ply_index[m], :64] = g[m]  # 前 64 維填入盤面向量
    trunk_vecs[row[m], ply_index[m], 64:] = l[m]  # 後 64 維填入落點向量
    POS[row[m], ply_index[m]] = pos[m]  # 填入每手的落點
    MOV[row[m], ply_index[m]] = mover[m]  # 填入每手的執子方
    SUBJ[row[target]] = mover[target]  # SUBJ＝目標玩家的顏色，取自本人落子那幾手的執子方
    train = "player_id" in tab.columns  # 有 player_id 欄的是訓練分段檔
    return ((tab["game_key"].to_numpy().astype(str) if train else tab["task"].to_numpy().astype(int)),  # 局鍵／棋局編號、玩家／題號、各陣列與截斷後的局長
        (tab["player_id"].to_numpy().astype(str) if train else tab["question_id"].to_numpy().astype(str)),  # 玩家（訓練）或題號（測試）
        trunk_vecs, POS, MOV, np.minimum(np.bincount(row, minlength=n_games), T_MAX).astype(np.int16), SUBJ)  # 向量、落點、執子方、截斷到 T_MAX 的局長與 SUBJ


FULL = False  # --full（M90）：再加入 m90_ply_extract.py 補算的 595k 局；輸出到 results/m90，變體名 S2，60,000 步
VAR = "S"  # 寫進快取的變體名
EXT = None  # --ext-ply／--ext-select（M101）：外部玩家的逐手分段檔（M90 的格式）與其 game_key -> 帳號對照表；他們在每個網路都參與訓練，但永遠不當候選人
EXT_SHARE = None  # --ext-share：每個回合的玩家中外部玩家所占的比例（None：不設配額）
SEED = 0  # --seed（M90 補登）：同一網路的其他訓練種子，供其標準化分數取平均


def read_m90(path):  # 讀一個 m90_ply_extract.py 的分段檔
    """One part of m90_ply_extract.py as padded arrays (trunk vectors dequantised to fp16)."""
    st = np.load(ROOT / "results/m90/glstats.npz")  # 載入量化用的平均／標準差
    part_npz = np.load(path)  # 開啟這個補算分段檔
    L = part_npz["LEN"].astype(np.int64)  # 各局的手數
    n = len(L)  # 這個分段檔的局數
    row = np.repeat(np.arange(n), L)  # 每手所屬的局
    t = np.concatenate([np.arange(x) for x in L]) if n else np.zeros(0, np.int64)  # 每手在局內的手數序號（沒有對局時給空陣列）
    GL = np.zeros((n, T_MAX, 128), np.float16)  # 主幹向量的補齊陣列
    POS = np.full((n, T_MAX), 362, np.int16)  # 落點陣列，以 362 填充
    MOV = np.zeros((n, T_MAX), np.int8)  # 執子方陣列
    GL[row, t] = (part_npz["GLQ"].astype(np.float32) / 20.0 * st["sd"] + st["mu"]).astype(np.float16)  # int8 反量化主幹向量：x＝q / 20 · sd＋mu，存成 fp16
    POS[row, t] = part_npz["POS"]  # 填入每手的落點
    MOV[row, t] = part_npz["MOV"]  # 填入每手的執子方
    return part_npz["key"].astype(str), GL, POS, MOV, part_npz["LEN"].astype(np.int16), part_npz["SUBJ"].astype(np.int8)  # 局鍵、各陣列、局長與目標玩家的顏色


def load_games_v1(smoke, log):  # 第一版載入程式（保留給 m90_loader_check.py 與新版逐欄比對）
    files, folds = [], []  # 訓練分段檔與其所屬的折
    for d in DIRS:  # base、x40、x80 三個資料夾
        for f in range(5):  # 折 0–4
            fs = sorted((d / f"fold{f}").glob("games_s*_p*.csv"))  # 這個資料夾、這一折的訓練分段檔
            fs = fs[:12] if smoke else fs  # 冒煙測試每折只取 12 個分段檔
            files += fs  # 加進訓練分段檔清單
            folds += [f] * len(fs)  # 記下這些分段檔所屬的折
    tf = sorted(TEST.glob("games_s*_p*.csv"))  # 測試分段檔
    with mp.get_context("fork").Pool(12) as pool:  # 12 個行程平行讀取
        res = pool.map(read_part, files, chunksize=2)  # 平行讀入訓練分段檔
        test_parts = pool.map(read_part, tf, chunksize=2)  # 平行讀入測試分段檔
    cat = lambda r, j: np.concatenate([x[j] for x in r])  # noqa: E731  串接各分段檔的第 j 個欄位
    train_games = dict(key=cat(res, 0), pid=cat(res, 1), GL=cat(res, 2), POS=cat(res, 3), MOV=cat(res, 4),  # 訓練對局的全部欄位
        LEN=cat(res, 5), SUBJ=cat(res, 6), fold=np.concatenate(  # 局長與主體顏色；折別另行串接
            [np.full(len(x[0]), f, np.int8) for x, f in zip(res, folds)]))  # 每個分段檔的局都填上該檔的折號；結束 dict
    if FULL:  # --full：再加入補算的對局
        files2 = [f for k in (0, 1, 2) for f in sorted((ROOT / f"results/m90_ply{k}").glob("ply_*.npz"))  # m90_ply0–2 三個資料夾的補算分段檔，略過未寫完的暫存檔
            if not f.name.endswith(".tmp.npz")]  # 檔名以 .tmp.npz 結尾的不取
        files2 = files2[:20] if smoke else files2  # 冒煙測試只取前 20 個
        with mp.get_context("fork").Pool(12) as pool:  # 第二個行程池（此時主行程已持有大量記憶體，見 load_games 的說明）
            extra_parts = pool.map(read_m90, files2, chunksize=2)  # 讀入補算的分段檔
        tab = pd.read_csv(ROOT / "splits/player_folds.csv", dtype={"player_id": str}).set_index("player_id")["fold"]  # 玩家→折的對照，取自分折表
        own = {}  # 局鍵→玩家的對照，先建空表
        for f_ in sorted((ROOT / "data/training").glob("train_*.csv")):  # 逐一官方訓練 CSV
            c = pd.read_csv(f_, usecols=["player_id", "game_id", "rank"], dtype=str)  # 讀這個官方訓練 CSV 的玩家、game_id 與等級
            own.update(zip(c["rank"] + ":" + c["game_id"], c["player_id"]))  # 加入局鍵（等級:game_id）→玩家的對照
        k2 = cat(extra_parts, 0)  # 補算對局的局鍵
        p2 = np.array([own[k] for k in k2])  # 補算對局的玩家，由局鍵查出
        f2 = np.array([int(tab.get(p, -9)) for p in p2], np.int8)  # 補算對局的折（不在分折表者記 -9）
        n_old = len(train_games["key"])  # 既有對局的局數，供紀錄加入前的數量
        train_games = dict(key=np.concatenate([train_games["key"], k2]), pid=np.concatenate([train_games["pid"], p2]),  # 把補算的對局接在既有對局之後
            GL=np.concatenate([train_games["GL"]] + [x[1] for x in extra_parts]),  # 主幹向量 GL：既有的接上各補算分段
            POS=np.concatenate([train_games["POS"]] + [x[2] for x in extra_parts]),  # 落點 POS：既有的接上各補算分段
            MOV=np.concatenate([train_games["MOV"]] + [x[3] for x in extra_parts]),  # 執子方 MOV：既有的接上各補算分段
                 LEN=np.concatenate([train_games["LEN"], cat(extra_parts, 4)]),  # 其餘欄位
                 SUBJ=np.concatenate([train_games["SUBJ"], cat(extra_parts, 5)]),  # 主體顏色 SUBJ 接上補算的部分
                 fold=np.concatenate([train_games["fold"], f2]))  # 折別接上補算局的 f2；結束 dict
        del extra_parts  # 釋放補算結果的暫存
        log(f"added {len(k2)} extracted games to the {n_old} stored ones")  # 記錄加入的局數
    o = np.argsort(cat(test_parts, 0))  # 測試對局依棋局編號的排序順序
    Tt = dict(task=cat(test_parts, 0)[o], GL=cat(test_parts, 2)[o], POS=cat(test_parts, 3)[o],  # 測試對局的各欄位，依棋局編號排好
        MOV=cat(test_parts, 4)[o], LEN=cat(test_parts, 5)[o], SUBJ=cat(test_parts, 6)[o])  # 執子方、局長與主體顏色，同樣依 o 排序
    assert np.array_equal(Tt["task"], np.arange(len(o)))  # 確認棋局編號從 0 起連號
    log(f"games loaded: {len(train_games['key'])} training games ({train_games['GL'].nbytes / 1e9:.1f} GB), {len(o)} "  # 記錄局數、記憶體用量與手數
        f"test games; mean plies {float(train_games['LEN'].mean()):.0f}, truncated at {T_MAX}: {float((train_games['LEN'] >= T_MAX).mean()):.3f}")  # 訊息後半：測試局數、平均手數與截斷比例
    return train_games, Tt  # 訓練與測試對局


def count_part(csv_path):  # 數一個主幹向量分段檔有幾局
    return len(pd.read_csv(csv_path, usecols=[0], dtype=str, keep_default_na=False))  # 只讀第一欄來計列數


def count_m90(path):  # 數一個補算分段檔有幾局
    with np.load(path) as z:  # 開啟分段檔
        return len(z["LEN"])  # 局長陣列的長度即局數


def load_games(smoke, log):  # 載入全部對局（只開一個行程池的新版）
    """All games as padded arrays. One worker pool, started before anything large exists, and every part written straight into
    preallocated arrays. The compute nodes run with strict overcommit (vm.overcommit_memory = 2, one commit limit for the whole node):
    the first version (load_games_v1) forked a second pool of twelve workers from a parent already holding ~50 GB and kept every part
    in a list next to the concatenated copy; with five loaders on a node that exhausted the node's commit limit (2026-11-12, 13 of 15
    networks died with MemoryError / ENOSPC). Same arrays in the same order as load_games_v1."""
    files, folds = [], []  # 訓練分段檔與其所屬的折
    for d in DIRS:  # base、x40、x80 三個資料夾
        for f in range(5):  # 折 0–4
            fs = sorted((d / f"fold{f}").glob("games_s*_p*.csv"))  # 這個資料夾、這一折的訓練分段檔
            fs = fs[:12] if smoke else fs  # 冒煙測試每折只取 12 個分段檔
            files += fs  # 加進訓練分段檔清單
            folds += [f] * len(fs)  # 記下這些分段檔所屬的折
    test_files = sorted(TEST.glob("games_s*_p*.csv"))  # 測試分段檔
    files2 = []  # 補算分段檔的清單，沒有 --full 時維持空的
    if FULL:  # --full：加入補算的對局
        files2 = [f for k in (0, 1, 2) for f in sorted((ROOT / f"results/m90_ply{k}").glob("ply_*.npz"))  # m90_ply0–2 三個資料夾的補算分段檔，略過未寫完的暫存檔
            if not f.name.endswith(".tmp.npz")]  # 檔名以 .tmp.npz 結尾的不取
        files2 = files2[:20] if smoke else files2  # 冒煙測試只取前 20 個
        if EXT:  # 有外部玩家時
            fx = sorted(f for f in Path(EXT[0]).glob("ply_x_*.npz") if not f.name.endswith(".tmp.npz"))  # 外部玩家的分段檔，冒煙測試也全部讀入（一個帳號的 20 局分散各檔）
            files2 += fx  # 外部分段檔接在補算分段檔清單之後
    cat = lambda r, j: np.concatenate([x[j] for x in r])  # noqa: E731  串接各分段檔的第 j 個欄位
    with mp.get_context("fork").Pool(12) as pool:  # 唯一的行程池，在配置大陣列之前啟動
        train_part_counts = pool.map(count_part, files, chunksize=8)  # 先數各訓練分段檔的局數以便預先配置
        n2 = pool.map(count_m90, files2, chunksize=8) if files2 else []  # 數各補算分段檔的局數（沒有時為空）
        n_old = int(sum(train_part_counts))  # 既有對局的總局數
        n_total = n_old + int(sum(n2))  # 全部對局的總局數（既有加補算）
        trunk_vecs = np.zeros((n_total, T_MAX, 128), np.float16)  # 一次配置全部對局的主幹向量陣列
        POS = np.full((n_total, T_MAX), 362, np.int16)  # 落點陣列，以 362 填充
        MOV = np.zeros((n_total, T_MAX), np.int8)  # 執子方陣列
        LEN = np.zeros(n_total, np.int16)  # 各局局長的陣列
        SUBJ = np.zeros(n_total, np.int8)  # 各局目標玩家顏色的陣列
        keys, pids, write_start = [], [], 0  # 局鍵與玩家的清單，以及寫入位置的起點
        for part in pool.imap(read_part, files, chunksize=2):  # 依序讀入既有的分段檔
            write_end = write_start + len(part[0])  # 這個分段檔寫入範圍的終點
            keys.append(part[0])  # 收集這個分段檔的局鍵
            pids.append(part[1])  # 收集這個分段檔的玩家
            trunk_vecs[write_start:write_end] = part[2]  # 主幹向量直接寫進預先配置的位置
            POS[write_start:write_end] = part[3]  # 落點寫進預先配置的位置
            MOV[write_start:write_end] = part[4]  # 執子方寫進預先配置的位置
            LEN[write_start:write_end] = part[5]  # 局長寫進預先配置的位置
            SUBJ[write_start:write_end] = part[6]  # 目標玩家的顏色寫進預先配置的位置
            write_start = write_end  # 下一個分段檔從這裡接著寫
        assert write_start == n_old, (write_start, n_old)  # 確認局數與預先計數相符
        for part in pool.imap(read_m90, files2, chunksize=2):  # 依序讀入補算（與外部帳號）的分段檔
            write_end = write_start + len(part[0])  # 這個補算分段檔寫入範圍的終點
            keys.append(part[0])  # 收集這個補算分段檔的局鍵
            trunk_vecs[write_start:write_end] = part[1]  # 主幹向量直接寫進預先配置的位置
            POS[write_start:write_end] = part[2]  # 落點寫進預先配置的位置
            MOV[write_start:write_end] = part[3]  # 執子方寫進預先配置的位置
            LEN[write_start:write_end] = part[4]  # 局長寫進預先配置的位置
            SUBJ[write_start:write_end] = part[5]  # 目標玩家的顏色寫進預先配置的位置
            write_start = write_end  # 下一個補算分段檔從這裡接著寫
        assert write_start == n_total, (write_start, n_total)  # 確認總局數相符
        test_parts = pool.map(read_part, test_files, chunksize=2)  # 讀入測試分段檔
    key = np.concatenate(keys)  # 全部對局的局鍵串成一個陣列
    pid = np.concatenate(pids)  # 既有對局的玩家串成一個陣列
    fold = np.concatenate([np.full(n, f, np.int8) for n, f in zip(train_part_counts, folds)])  # 既有對局的折，依各分段檔的局數展開
    if FULL:  # 補上補算對局的玩家與折
        tab = pd.read_csv(ROOT / "splits/player_folds.csv", dtype={"player_id": str}).set_index("player_id")["fold"]  # 玩家→折的對照，取自分折表
        own = {}  # 局鍵→玩家的對照，先建空表
        for f_ in sorted((ROOT / "data/training").glob("train_*.csv")):  # 逐一官方訓練 CSV
            c = pd.read_csv(f_, usecols=["player_id", "game_id", "rank"], dtype=str)  # 讀這個官方訓練 CSV 的玩家、game_id 與等級
            own.update(zip(c["rank"] + ":" + c["game_id"], c["player_id"]))  # 加入局鍵（等級:game_id）→玩家的對照
        if EXT:  # 有外部玩家時
            xs = pd.read_csv(EXT[1], usecols=["game_key", "account"], dtype=str)  # 讀入外部對局的 game_key 與帳號對照表
            own.update(zip(xs["game_key"], "x:" + xs["account"]))  # 外部帳號加上前綴 x:，與競賽玩家區分
        k2 = key[n_old:]  # 補算對局的局鍵（排在既有對局之後）
        p2 = np.array([own[k] for k in k2])  # 補算對局的玩家，由局鍵查出
        f2 = np.array([int(tab.get(p, -9)) for p in p2], np.int8)  # 補算對局的折（不在分折表者記 -9，例如外部帳號）
        pid = np.concatenate([pid, p2])  # 補算對局的玩家接在既有對局之後
        fold = np.concatenate([fold, f2])  # 補算對局的折接在既有對局之後
        log(f"added {len(k2)} extracted games to the {n_old} stored ones")  # 記錄加入的局數
    G = dict(key=key, pid=pid, GL=trunk_vecs, POS=POS, MOV=MOV, LEN=LEN, SUBJ=SUBJ, fold=fold)  # 訓練對局的全部欄位
    o = np.argsort(cat(test_parts, 0))  # 測試對局依棋局編號的排序順序
    Tt = dict(task=cat(test_parts, 0)[o], GL=cat(test_parts, 2)[o], POS=cat(test_parts, 3)[o],  # 測試對局的各欄位，依棋局編號排好
        MOV=cat(test_parts, 4)[o], LEN=cat(test_parts, 5)[o], SUBJ=cat(test_parts, 6)[o])  # 執子方、局長與主體顏色，同樣依 o 排序
    assert np.array_equal(Tt["task"], np.arange(len(o)))  # 確認棋局編號從 0 起連號
    log(f"games loaded: {len(G['key'])} training games ({G['GL'].nbytes / 1e9:.1f} GB), {len(o)} test games; mean "  # 記錄局數、記憶體用量與手數
        f"plies {float(G['LEN'].mean()):.0f}, truncated at {T_MAX}: {float((G['LEN'] >= T_MAX).mean()):.3f}")  # 訊息後半：平均手數與達 T_MAX 被截斷的比例
    return G, Tt  # 訓練與測試對局


def build_model():  # 建立序列辨識網路
    import torch  # 需要時才匯入 PyTorch
    from torch import nn  # 神經網路模組

    class SeqID(nn.Module):  # 逐手讀整局的 Transformer 認人網路
        def __init__(self):  # 建立各層
            super().__init__()  # 初始化父類別
            self.gl = nn.Linear(128, D)  # 128 維主幹向量投影到模型寬度
            self.pos = nn.Embedding(363, D)  # 落點的嵌入（盤上 361 點加上虛手與填充）
            self.side = nn.Embedding(2, D)  # 是否 SUBJECT 方的嵌入
            self.col = nn.Embedding(2, D)  # 執子顏色的嵌入
            self.tpos = nn.Embedding(T_MAX, D)  # 手數的嵌入
            self.dprev = nn.Embedding(NONE + 1, D)  # 相對上一手的位移嵌入
            self.down = nn.Embedding(NONE + 1, D)  # 相對同方上一手（兩手前）的位移嵌入
            self.cls = nn.Parameter(torch.zeros(1, 1, D))  # [CLS] 向量，可學參數
            self.norm = nn.LayerNorm(D)  # 每手輸入相加後的正規化
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, HEADS, FFN, DROP,  # 8 層 pre-norm 的 Transformer 編碼器
                    activation="gelu", batch_first=True, norm_first=True), LAYERS, enable_nested_tensor=False)  # GELU、batch 在前、pre-norm；層數與關閉巢狀張量
            self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D_OUT))  # 輸出頭：正規化後線性投影到輸出維度
            self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))  # 可學的相似度尺度，以 log 儲存，初值 10
            self.register_buffer("mu", torch.zeros(128))  # 主幹向量標準化用的平均，初值 0
            self.register_buffer("sd", torch.ones(128))  # 主幹向量標準化用的標準差，初值 1

        @staticmethod  # 不需要網路狀態
        def disp(pos, n_back):  # 相對 n_back 手前的位移索引
            """Index of the displacement from the ply n_back steps earlier to this ply ((dx + 18) * 37 + dy + 18), NONE when either is a pass / padding / missing."""
            import torch  # 靜態方法內另行匯入
            prev = torch.full_like(pos, 362)  # n_back 手前的落點，先全部填成填充值 362
            prev[:, n_back:] = pos[:, :-n_back]  # 把落點往後移 n_back 手，得到 n_back 手前的落點
            ok = (pos < 361) & (prev < 361)  # 兩手都在盤上才有位移
            return torch.where(ok, (pos % 19 - prev % 19 + 18) * 37 + (pos // 19 - prev // 19 + 18),  # 位移索引，否則為 NONE
                torch.full_like(pos, NONE))  # 無效位置一律填 NONE

        def forward(self, trunk_vecs, pos, mov, length, subj):  # 前向：回傳每局 SUBJECT 方的單位向量
            import torch  # 前向內另行匯入
            B, T = pos.shape  # 批次大小與每局的手數長度
            x = (self.gl((trunk_vecs.float() - self.mu) / self.sd) + self.pos(pos)  # 每手的輸入：主幹向量投影與各項嵌入相加
                + self.side((mov == subj[:, None]).long()) + self.col(mov)  # 本方／對方與執子顏色的嵌入
                + self.tpos(torch.arange(T, device=pos.device))[None]  # 手數位置嵌入（對 batch 廣播）
                + self.dprev(self.disp(pos, 1)) + self.down(self.disp(pos, 2)))  # 與前一手、前兩手的相對位移嵌入
            x = torch.cat([self.cls.expand(B, -1, -1), self.norm(x)], dim=1)  # 正規化後在最前面接上 [CLS]，位置 0 是 [CLS]
            pad = torch.arange(T + 1, device=pos.device)[None] > length[:, None]  # 填充遮罩：超過局長的位置不參與注意力
            h = self.enc(x, src_key_padding_mask=pad)[:, 0]  # 取 [CLS] 的輸出
            return torch.nn.functional.normalize(self.head(h).float(), dim=-1)  # 經輸出頭後單位化
    return SeqID()  # 回傳新網路


def embed_games(src, rows, subj, net, to_tensor, D_OUT):  # 分批計算對局的單位向量（M88、M120、M161p、M161q 的訓練函式共用）
    """以評估模式分批算出 src（訓練對局或測試對局的字典）中 rows 各局、主體顏色為 subj 的單位向量，算完切回訓練模式。net 是網路、to_tensor 把陣列轉成 GPU 張量、D_OUT 是輸出維度，都由呼叫端的訓練函式傳入。"""
    import torch  # 延後匯入：本模組在匯入時不載入 torch
    net.eval()  # 切到推論模式
    out = np.zeros((len(rows), D_OUT), np.float32)  # 輸出陣列，每局一個單位向量
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):  # 不需梯度，以 bf16 計算
        for i in range(0, len(rows), 1024):  # 每批 1,024 局
            r = rows[i:i + 1024]  # 這一批（最多 1,024 局）的對局列
            out[i:i + 1024] = net(to_tensor(src["GL"][r]), to_tensor(src["POS"][r].astype(np.int64)),  # 前向算出單位向量後存回 CPU
                to_tensor(src["MOV"][r].astype(np.int64)), to_tensor(src["LEN"][r].astype(np.int64)),  # 執子方與局長，轉成 int64 張量
                to_tensor(subj[i:i + 1024].astype(np.int64))).float().cpu().numpy()  # 主體顏色；結果轉 float 搬回 CPU
    net.train()  # 切回訓練模式
    return out  # 回傳各局的單位向量


def evaluate_held(step, n_candidates, D_OUT, train_games, embed, h_truth, held_rows, is_held, log, owner, seen):  # 在留出本人局上量 top-1／5／20（M88、M120 的訓練函式共用）
    """原型＝競賽玩家全部非留出局的向量和再單位化；回傳（評估結果, 原型）。step 以外的參數都由呼叫端的訓練函式傳入，是該函式內對應的變數。"""
    rows = np.flatnonzero(~is_held & (owner < n_candidates))  # 競賽玩家全部非留出局的對局列
    E = embed(train_games, rows, train_games["SUBJ"][rows])  # 這些對局以本人為主體的單位向量
    prototypes = np.zeros((n_candidates, D_OUT))  # 原型矩陣，每位競賽玩家一列，先填 0
    np.add.at(prototypes, owner[rows], E)  # 把每局的向量加到其主人的原型上
    prototypes /= np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12)  # 原型單位化（長度為 0 時避免除以 0）
    S = embed(train_games, held_rows, train_games["SUBJ"][held_rows]) @ prototypes.T  # 留出局對各原型的相似度
    r = (S > S[np.arange(len(held_rows)), h_truth][:, None]).sum(1)  # 正解的名次＝相似度比正解高的原型數
    res = {"step": step}  # 評估結果，先記下步數
    for name, s in (("seen", seen), ("unseen", ~seen)):  # 看過與沒看過的玩家分開統計
        if s.any():  # 有該類留出局才計算
            res[name] = {"n": int(s.sum()), "top1": float((r[s] == 0).mean()),  # 局數與 top-1／5／20
                "top5": float((r[s] < 5).mean()), "top20": float((r[s] < 20).mean())}  # top-5 與 top-20 的比例
    log(f"  step {step}: held-out own games " + "; ".join(  # 記錄評估結果
            f"{k} ({x['n']}) top-1 / top-5 / top-20 {x['top1']:.3f} / {x['top5']:.3f} / {x['top20']:.3f}"  # 每組的局數與三項命中率
            for k, x in res.items() if k != "step"))  # 走訪各組結果，略過 step 欄
    return res, prototypes  # 評估結果與原型


def stage_train(net_id, smoke):  # 訓練一個交叉擬合網路
    import torch  # 需要 GPU 的階段才匯入
    t0 = time.time()  # 記下開始時間，供計算經過秒數
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附經過秒數的記錄函式
    OUT.mkdir(parents=True, exist_ok=True)  # 建立輸出資料夾
    dev = "cuda"  # 訓練固定用 GPU
    tag = f"{net_id}{'_smoke' if smoke else ''}{f'_s{SEED}' if SEED else ''}"  # 輸出標記含網路、冒煙與種子
    steps = 300 if smoke else STEPS  # 冒煙測試把訓練步數縮短為 300
    eval_every = 100 if smoke else EVAL_EVERY  # 冒煙測試每 100 步評估一次
    log(f"net {net_id}: GPU {torch.cuda.get_device_name(0)}, "  # 記錄 GPU 型號與記憶體
        f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB")  # 該 GPU 的總記憶體（GB）
    train_games, test_games = load_games(smoke, log)  # 載入訓練與測試對局
    queries = np.load(CACHE / "queries.npz")  # 載入查詢表快取
    players = queries["players"]  # 候選人（競賽玩家）清單
    pidx = {p: i for i, p in enumerate(players)}  # 玩家→候選人索引
    n_candidates = len(players)  # 候選人數
    held = set(json.load(open(M82 / "held_keys.json")))  # M82 的留出局局鍵集合
    ext_p = sorted(set(p for p in train_games["pid"] if p.startswith("x:")))  # 外部玩家（前綴 x:）的清單
    pidx.update({p: n_candidates + i for i, p in enumerate(ext_p)})  # 外部玩家的索引排在競賽玩家之後
    n_all_players = n_candidates + len(ext_p)  # 含外部玩家的總人數；原型與查詢仍只有競賽玩家
    owner = np.array([pidx[p] for p in train_games["pid"]])  # 每局的主人（玩家索引）
    is_held = np.array([k in held for k in train_games["key"]])  # 每局是否為留出局
    gidx = {k: i for i, k in enumerate(train_games["key"])}  # 局鍵→對局列的對照
    use = ~is_held & (train_games["fold"] != net_id)  # 可用於訓練的局：排除留出局與折 net_id
    cnt = np.bincount(owner[use], minlength=n_all_players)  # 每位玩家可用的局數
    train_players = np.flatnonzero(cnt >= MIN_GAMES)  # 局數夠（至少 MIN_GAMES 局）的玩家參與訓練
    table_width = int(cnt.max())  # 單一玩家最多的可用局數，即索引表的寬度
    tp_ext, tp_own = train_players[train_players >= n_candidates], train_players[train_players < n_candidates]  # 參與訓練的玩家分成外部玩家與競賽玩家
    n_ext = 0 if EXT_SHARE is None or not len(tp_ext) else min(int(round(P_EP * EXT_SHARE)), len(tp_ext))  # 每回合的外部玩家數（沒設配額或沒有外部玩家時為 0）
    if len(ext_p):  # 有外部玩家時
        log(f"external players: {len(tp_ext)} with {int((use & (owner >= n_candidates)).sum())} games"  # 記錄外部玩家數、局數與配額
            + ("" if EXT_SHARE is None else f", {n_ext} of the {P_EP} players of every episode"))  # 有外部配額時附每回合的外部玩家數
    idx = np.flatnonzero(use)  # 可用於訓練的對局列
    o = owner[idx]  # 這些對局的主人
    order = np.argsort(o, kind="stable")  # 依主人穩定排序的順序
    idx, o = idx[order], o[order]  # 對局列與主人都排成同一玩家相鄰
    pos_ = np.arange(len(o)) - np.searchsorted(o, o, side="left")  # 每局在自己玩家內的序號
    tab = np.full((n_all_players, table_width), -1, np.int64)  # 玩家 × 局的索引表，先全部填 -1（空）
    tab[o, pos_] = idx  # 把每局的對局列填進其主人的那一列
    rng = np.random.default_rng(880 + net_id + 1000 * SEED)  # 依網路與種子固定 numpy 亂數（抽玩家與對局用）
    torch.manual_seed(880 + net_id + 1000 * SEED)  # 依網路與種子固定 torch 亂數
    net = build_model().to(dev)  # 建立網路並放上 GPU
    sample = train_games["GL"][  # 抽 4,000 局估計標準化參數
        rng.choice(np.flatnonzero(use), min(4000, int(use.sum())), replace=False)].astype(np.float32)  # 從可用的局不重複抽至多 4000 局，轉 float32
    flat = sample.reshape(-1, 128)  # 抽樣的主幹向量攤平成每手一列
    flat = flat[np.abs(flat).sum(1) > 0]  # 去掉全為 0 的填充手
    net.mu.copy_(torch.as_tensor(flat.mean(0)))  # 平均寫進網路的標準化參數
    net.sd.copy_(torch.as_tensor(flat.std(0) + 1e-6))  # 標準差（加上極小值）寫進網路的標準化參數
    del sample, flat  # 釋放抽樣用的暫存陣列
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)  # AdamW 最佳化器，帶權重衰減
    sched = torch.optim.lr_scheduler.LambdaLR(opt,  # 學習率排程：線性暖身後 cosine 衰減
        lambda s: min(1.0, (s + 1) / WARM) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))  # 係數：暖身比例乘上 cosine 衰減值
    ckpt_path = OUT / f"ckpt_{tag}.pt"  # 檢查點路徑
    start = 0  # 起始步數，沒有檢查點時從 0 開始
    best = {"top1": -1.0, "step": -1}  # 目前最佳的留出 top-1 與其步數
    best_state = None  # 最佳狀態的網路參數，尚未有
    if ckpt_path.exists():  # 有檢查點就續跑
        st = torch.load(ckpt_path, map_location=dev, weights_only=False)  # 載入檢查點
        net.load_state_dict(st["net"])  # 還原網路參數
        opt.load_state_dict(st["opt"])  # 還原最佳化器
        sched.load_state_dict(st["sched"])  # 還原學習率排程
        start = st["step"]  # 從檢查點的步數接著訓練
        best = st["best"]  # 還原最佳的留出 top-1 紀錄
        best_state = st["best_state"]  # 還原最佳狀態的網路參數
        log(f"resumed at step {start}, best so far {best}")  # 記錄續跑的步數與目前最佳
    to_tensor = lambda a, dt=None: torch.as_tensor(a,  # noqa: E731  轉成 GPU 張量
        device=dev) if dt is None else torch.as_tensor(a, device=dev, dtype=dt)  # 沒指定型別時沿用原型別，否則轉成 dt

    def embed(src, rows, subj):  # 分批計算對局的單位向量
        """Unit vectors of games `rows` of `src` (train_games or the test dict) with subject colours `subj`."""
        return embed_games(src, rows, subj, net, to_tensor, D_OUT)  # 本體在本檔的 embed_games（重複函式合併後的共用版本）

    held_rows = np.array([gidx[k] for k in queries["qkey"][2 * int(queries["Q"]):2  # 留出本人局的對局列（只取載入對局中找得到的）
                * int(queries["Q"]) + int(queries["H"])] if k in gidx])  # 留出段的終點；只留 gidx 裡有的鍵
    h_truth = owner[held_rows]  # 留出局的正解玩家
    seen = train_games["fold"][held_rows] != net_id  # 「看過的玩家」標記：玩家不在折 net_id，這個網路訓練時看過

    def evaluate(step):  # 在留出本人局上量 top-1／5／20
        return evaluate_held(step, n_candidates, D_OUT, train_games,  # 本體在本檔的 evaluate_held（重複函式合併後的共用版本）
            embed, h_truth, held_rows, is_held, log, owner, seen)  # 嵌入函式、留出真值與列、紀錄函式等其餘引數
    hist = []  # 評估紀錄
    net.train()  # 切到訓練模式
    episode_ids = np.arange(P_EP)  # 回合內 256 位玩家的編號，用來組交叉熵的目標
    loss_sum = 0.0  # 損失的累計
    hit_sum = 0.0  # 回合內命中的累計
    t_last = time.time()  # 計時起點，用來算每步秒數
    for step in range(start, steps):  # 訓練迴圈（可由檢查點續跑）
        pl = rng.choice(train_players, P_EP, replace=False) if not n_ext else np.concatenate(  # 抽 256 位玩家（有外部配額時外部與競賽玩家分開抽）
            [rng.choice(tp_ext, n_ext, replace=False), rng.choice(tp_own, P_EP - n_ext, replace=False)])  # 外部玩家抽 n_ext 位，其餘名額抽競賽玩家
        u = rng.random((P_EP, table_width))  # 每位玩家每個局位置一個隨機數，用來隨機挑局
        u[np.arange(table_width)[None] >= cnt[pl][:, None]] = 2.0  # 超出該玩家局數的空位設成 2，排序時排到最後
        rows = tab[pl[:, None], np.argsort(u, axis=1)[:, :M_EP]].reshape(-1)  # 每人取隨機數最小的 8 局，得到 2,048 個對局列
        with torch.autocast("cuda", dtype=torch.bfloat16):  # 以 bf16 前向
            z = net(to_tensor(train_games["GL"][rows]), to_tensor(train_games["POS"][rows].astype(np.int64)),  # 2,048 局的單位向量
                to_tensor(train_games["MOV"][rows].astype(np.int64)),  # 執子方序列
                to_tensor(train_games["LEN"][rows].astype(np.int64)),  # 各局的局長
                to_tensor(train_games["SUBJ"][rows].astype(np.int64)))  # 主體顏色；結束呼叫
        z = z.float().reshape(P_EP, M_EP, D_OUT)  # 單位向量排成 [玩家, 局, 維度]
        tot = z.sum(1)  # 各玩家 8 局的向量和（原型的來源）
        sim_scale = net.log_scale.exp()  # 可學的相似度尺度
        logits = sim_scale * z.reshape(-1, D_OUT) @ torch.nn.functional.normalize(tot, dim=-1).T  # 每局對 256 個原型（各玩家向量和單位化）的相似度
        own = sim_scale * (z * torch.nn.functional.normalize(tot[:, None] - z, dim=-1)).sum(-1).reshape(-1)  # 自己玩家的原型改用留一法（扣掉這一局）算相似度
        tgt = to_tensor(np.repeat(episode_ids, M_EP))  # 每局的目標＝所屬玩家在回合內的編號
        logits = logits.scatter(1, tgt[:, None], own[:, None])  # 把自己玩家那一格換成留一法的相似度
        loss = torch.nn.functional.cross_entropy(logits, tgt)  # 對 256 位玩家的交叉熵損失
        opt.zero_grad(set_to_none=True)  # 清空上一步的梯度
        loss.backward()  # 反向傳播
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # 梯度裁剪到範數 1.0
        opt.step()  # 更新參數
        sched.step()  # 更新學習率
        loss_sum += float(loss.detach())  # 累計損失
        hit_sum += float((logits.argmax(1) == tgt).float().mean())  # 累計回合內命中（top-1）
        if (step + 1) % (50 if smoke else 500) == 0:  # 每 500 步（冒煙測試 50 步）記錄一次
            k_ = 50 if smoke else 500  # 這次記錄涵蓋的步數（冒煙測試 50，否則 500）
            log(f"  step {step + 1}/{steps}: loss {loss_sum / k_:.4f}, episode top-1 {hit_sum / k_:.3f} of {P_EP}, "  # 記錄平均損失、命中、尺度與每步秒數
                f"scale {float(sim_scale):.1f}, {(time.time() - t_last) / k_:.2f} s/step")  # 訊息後半：相似度尺度與每步秒數
            loss_sum = hit_sum = 0.0  # 損失與命中的累計歸零
            t_last = time.time()  # 重設每步秒數的計時起點
        if (step + 1) % eval_every == 0 or step + 1 == steps:  # 每 5,000 步（冒煙測試 100 步）與最後一步評估
            res, _ = (evaluate(step + 1) if len(held_rows)  # 在留出局上評估；沒有留出局時以步數當假分數
                else ({"step": step + 1, "seen": {"n": 0, "top1": float(step + 1), "top5": 0.0, "top20": 0.0}}, None))  # 沒有留出局時的替代結果（top-1 填步數）
            hist.append(res)  # 評估結果加入紀錄
            key_ = "seen" if "seen" in res else "unseen"  # 以看過的玩家為準，沒有時才用沒看過的
            if res[key_]["top1"] > best["top1"]:  # 留出 top-1 創新高
                best = {"top1": res[key_]["top1"], "step": step + 1}  # 記下最佳的留出 top-1 與步數
                best_state = {k: x.detach().cpu().clone() for k, x in net.state_dict().items()}  # 最佳狀態的網路參數複製到 CPU
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),  # 存檢查點（網路、最佳化器、排程、步數、最佳狀態）以便續跑
                    "step": step + 1, "best": best, "best_state": best_state}, ckpt_path)  # 目前步數、最佳紀錄與最佳權重，寫到 ckpt_path
            t_last = time.time()  # 重設計時起點，評估與存檔的時間不算進每步秒數
    net.load_state_dict(best_state)  # 換回留出局最佳的狀態
    log(f"net {net_id}: best held-out top-1 {best['top1']:.3f} at step {best['step']}")  # 記錄最佳的留出 top-1 與其步數
    if not len(held_rows):  # 在子集上的冒煙測試可能沒有任何留出局：用一組假查詢讓程式路徑能跑完
        held_rows = np.flatnonzero(~is_held)[:8]  # 取前 8 個非留出局當假的留出局
        h_truth = owner[held_rows]  # 假留出局的正解玩家
        seen = np.ones(len(held_rows), bool)  # 假留出局一律標為看過的玩家
    res, prototypes = evaluate(best["step"])  # 以最佳狀態重新評估並取得原型
    j = NETS.index(net_id)  # 這個網路在五個交叉擬合網路中的序號
    mine = np.flatnonzero(queries["net"] == j)  # 由這個網路負責的查詢
    query_vecs = np.zeros((len(mine), D_OUT), np.float32)  # 這些查詢的查詢向量，先填 0
    tr = mine[queries["qtest"][mine] < 0]  # 非測試查詢（驗證或留出局）
    has_game = np.array([k in gidx for k in queries["qkey"][tr]])  # 這些查詢的局鍵是否在載入的對局中
    rows = np.array([gidx[k] for k in queries["qkey"][tr][has_game]], dtype=np.int64)  # 找得到對局的查詢所對應的對局列
    subj = np.where(queries["side"][tr][has_game] == 1, 1 - train_games["SUBJ"][rows], train_games["SUBJ"][rows])  # 主體顏色：對手側時 SUBJECT 取另一個顏色
    loc = {g_: i for i, g_ in enumerate(mine)}  # 查詢編號→輸出列
    if len(rows):  # 有找得到對局的查詢
        query_vecs[[loc[g_] for g_ in tr[has_game]]] = embed(train_games, rows, subj)  # 計算查詢向量
    te = mine[queries["qtest"][mine] >= 0]  # 測試端查詢（由全體網路負責）
    if len(te):  # 有測試查詢時
        rows = queries["qtest"][te].astype(np.int64)  # 測試查詢對應的測試對局列
        subj = np.where(queries["side"][te] == 1, 1 - test_games["SUBJ"][rows], test_games["SUBJ"][rows])  # 測試查詢的主體顏色：對手側時取另一個顏色
        query_vecs[[loc[g_] for g_ in te]] = embed(test_games, rows, subj)  # 測試對局的查詢向量，填進對應的輸出列
    np.savez(OUT / f"out_{tag}.npz", protos=prototypes.astype(np.float32), qidx=mine, qvec=query_vecs)  # 寫出原型、負責的查詢編號與查詢向量
    (OUT / f"train_{tag}.json").write_text(json.dumps(  # 寫出訓練紀錄（最佳、歷程、最後評估與各項計數）
            {"best": best, "history": hist, "final": res, "queries": int(len(mine)),  # 最佳、歷程、最後評估與查詢數
                "queries_without_game": int((~has_game).sum()),  # 找不到對局的查詢數
                "players_trained": int(len(train_players)), "games": int(use.sum())}, indent=1))  # 訓練玩家數與使用局數；結束寫檔
    log(f"net {net_id}: outputs written ({len(mine)} queries, {int((~has_game).sum())} without a game)")  # 記錄查詢數與找不到對局的查詢數


def stage_merge(seeds):  # 把各網路的輸出合成 m84_variant.py 的快取格式
    q = np.load(CACHE / "queries.npz")  # 載入查詢表快取
    N, C = len(q["qkey"]), len(q["players"])  # 查詢總數與候選人數
    protos = np.zeros((len(seeds), 5, C, D_OUT), np.float32)  # 各種子、五個網路的原型陣列
    qvec = np.zeros((len(seeds), N, D_OUT), np.float16)  # 各種子的查詢向量陣列（fp16）
    rep = {}  # 各網路最佳紀錄的摘要
    var = VAR if len(seeds) == 1 else VAR + "e"  # 多個種子時變體名加 e（如 S2e）
    for si, sd_ in enumerate(seeds):  # 逐一種子
        for j, v in enumerate(NETS):  # 逐一交叉擬合網路
            t_ = f"{v}{f'_s{sd_}' if sd_ else ''}"  # 這個網路與種子的輸出標記
            z = np.load(OUT / f"out_{t_}.npz")  # 讀入這個網路的輸出檔
            protos[si, j] = z["protos"]  # 存入這個種子、這個網路的原型
            qvec[si, z["qidx"]] = z["qvec"]  # 查詢向量填到它負責的查詢位置
            rep[t_] = json.loads((OUT / f"train_{t_}.json").read_text())["best"]  # 記下最佳的 top-1 與步數
    np.savez(CACHE / f"var_{var}.npz", protos=protos, qvec=qvec)  # 寫出 var 檔（原型與查詢向量）
    (CACHE / f"var_{var}.json").write_text(json.dumps(rep, indent=1))  # 寫出各網路最佳紀錄的 JSON 摘要
    print(f"var_{var} written ({len(seeds)} seed(s)); best held-out top-1 per net: "  # 列出各網路最佳的留出 top-1 與步數
        + ", ".join(f"{k}: {x['top1']:.3f} (step {x['step']})" for k, x in rep.items()), flush=True)  # 各網路的最佳 top-1 與所在步數，立即輸出


if __name__ == "__main__":  # 直接執行時
    parser = argparse.ArgumentParser()  # 建立參數解析器
    parser.add_argument("--stage", required=True, choices=("train", "merge"))  # --stage：訓練（train）或合併（merge）階段
    parser.add_argument("--net", type=int, default=-1)  # --net：要訓練的交叉擬合網路，-1 為全體網路
    parser.add_argument("--smoke", action="store_true")  # --smoke：冒煙測試，只用少量分段檔與步數
    parser.add_argument("--full", action="store_true")  # --full：M90，再加入補算的對局
    parser.add_argument("--seed", type=int, default=0)  # --seed：這次訓練的種子
    parser.add_argument("--seeds", default="0")  # --seeds：合併階段要合併的種子清單（逗號分隔）
    parser.add_argument("--ext-ply", default=None)  # --ext-ply：外部玩家逐手分段檔的資料夾（M101）
    parser.add_argument("--ext-select", default=None)  # --ext-select：外部對局 game_key 到帳號的對照表
    parser.add_argument("--ext-share", type=float, default=None)  # --ext-share：每回合玩家中外部玩家所占的比例
    parser.add_argument("--out", default=None,  # --out：輸出資料夾與變體名，格式為「資料夾:變體名」
        help="output folder under results/ and variant name, as folder:VAR (M101: m101:S3)")  # 說明文字：資料夾:變體名的格式與範例
    parser.add_argument("--steps", type=int, default=None,  # --steps：訓練步數，即 cosine 排程的終點
        help="training steps = end of the cosine schedule (default 40,000; 60,000 with --full)")  # 說明文字：預設 40,000 步，--full 時 60,000
    args = parser.parse_args()  # 解析命令列參數
    SEED = args.seed  # --seed 設定全域種子 SEED
    if args.full:  # M90：使用全部對局
        FULL, VAR, OUT, STEPS = True, "S2", ROOT / "results/m90", 60000  # 輸出到 results/m90、變體 S2、60,000 步
    if args.ext_ply:  # M101：加入外部玩家
        assert args.full and args.ext_select and args.out, "--ext-ply needs --full, --ext-select and --out"  # 外部玩家須搭配 --full、--ext-select 與 --out
        EXT, EXT_SHARE = (args.ext_ply, args.ext_select), args.ext_share  # 設定外部分段檔資料夾、對照表與外部配額
    if args.out:  # 指定輸出資料夾與變體名
        OUT, VAR = ROOT / "results" / args.out.split(":")[0], args.out.split(":")[1]  # 格式為「資料夾:變體名」
    if args.steps:  # 指定訓練步數
        STEPS = args.steps  # 覆寫 cosine 排程的終點
    if args.stage == "train":  # 訓練階段
        stage_train(args.net, args.smoke)  # 訓練 --net 指定的網路
    else:  # 合併階段
        stage_merge([int(x) for x in args.seeds.split(",")])  # 合併 --seeds 列出的種子
