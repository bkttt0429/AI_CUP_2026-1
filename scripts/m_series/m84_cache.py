"""Section 4M M84 tooling (2026-11-11): cache of the five-component block score of every query, so that a new matcher variant is fused
in minutes instead of re-scoring the five components (40 minutes x 4 jobs). Same set-up as m82_cond_id.py's score stage (pools, held-out
games, queries, exclusions). block_i[c] = sum_j w_j z_ij[c] over the five components with M82's "5e" sub-weights (frozen), each z
standardised over the valid candidates of the query; the excluded candidate (a validation query's own player) is -inf. float16.
  --shard k/K -> results/m84_cache/block_{k}of{K}.npy (+ idx); shard 0 also writes block_held.npy and queries.npz (the query table:
  game key / test index, side, network, exclusion; players, labels, held-out truth)
"""
import argparse  # 解析分片參數
import json  # 讀取融合權重與驗證題
import multiprocessing as mp  # 平行建視角與評分
import sys  # 調整模組搜尋路徑
import time  # 計時
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 以目前目錄當專案根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series"), str(Path.home() / "BK_AICUP_2026-2/src")]  # 加入本專案、同目錄與競賽一 aicup_pid 的程式
import ident_pool as ident_pool_mod  # noqa: E402  五個習慣成分的向量化模型
import m81_tactic_id as m81  # noqa: E402  訓練列與測試局的載入
from aicup.metric import LEVELS  # noqa: E402  十個等級的順序

RANK = {lv: i for i, lv in enumerate(LEVELS)}  # 等級名稱轉成索引
COMPS = ident_pool_mod.COMPS  # 五個成分的名稱
M82 = ROOT / "results/m82"  # M82 的輸出資料夾（子權重與留出局清單）
CACHE = ROOT / "results/m84_cache"  # 本快取的資料夾
OTHER = {"B": "W", "W": "B"}  # 對手的顏色
G = {}  # 子行程共用的全域資料（fork 後繼承）


def block_chunk(idx):  # 一批查詢的五成分區塊分數
    C = G["C"]  # 候選人數
    out = np.empty((len(idx), C), np.float16)  # 這批查詢的區塊分數，以 float16 存放
    for out_row, i in enumerate(idx):  # 逐一查詢
        v = G["qviews"][i]  # 這個查詢的視角
        sc = G["pools"][v[0]].scores([v])  # 用視角記號對應的候選池算各成分分數
        S = np.stack([sc[c] for c in COMPS])  # 五成分原始分數疊成 [5, 候選人]
        ex = G["excl"][i]  # 要排除的候選人，-1 表示沒有
        valid = np.ones(C, bool)  # 有效候選人的遮罩，預設全部有效
        if ex >= 0:  # 驗證查詢要排除本人
            valid[ex] = False  # 本人不參與標準化
        b = G["w5"] @ ((S - S[:, valid].mean(1, keepdims=True)) / np.maximum(S[:, valid].std(1, keepdims=True), 1e-12))  # 標準化後以凍結的子權重加總
        if ex >= 0:  # 被排除的本人
            b[ex] = -np.inf  # 設為負無限大
        out[out_row] = b  # 存入這一列
    return out  # 回傳區塊分數


def main(shard, n_shards):  # 計算第 shard 個分片
    t0 = time.time()  # 記下開始時間
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附經過秒數的記錄函式
    w = json.loads((M82 / "report.json").read_text())["weights"]["5e"]  # 讀入 M82「5e」融合的權重
    sub_weights = np.array([w[c] for c in COMPS])  # 取出五個成分的子權重，凍結使用
    log("frozen sub-weights " + " ".join(f"{c} {x:.2f}" for c, x in zip(COMPS, sub_weights)))  # 記錄凍結的子權重
    rows = m81.load_rows()  # 載入訓練列
    players = np.array(sorted(rows.player_id.unique()))  # 候選人清單（依玩家 id 排序）
    pidx = {p: i for i, p in enumerate(players)}  # 玩家 id 轉成候選人索引
    n_candidates = len(players)  # 候選人數
    plab = rows.drop_duplicates("player_id").set_index("player_id")["rank"].reindex(players).map(RANK).to_numpy()  # 每位候選人的等級標籤
    row_player = rows.player_id.map(pidx).to_numpy(dtype=np.int64)  # 每列的玩家索引
    keys = rows.game_key.tolist()  # 每列的棋局鍵
    key_index = {k_: i for i, k_ in enumerate(keys)}  # 棋局鍵對應到列的位置
    sgf = rows.sgf_content.tolist()  # 每列的棋譜
    col = rows.color.tolist()  # 每列的執色
    ctx = mp.get_context("fork")  # 以 fork 讓子行程共用資料
    with ctx.Pool(12) as pool:  # 12 個工作行程
        views = list(pool.imap(ident_pool_mod.game_view, zip(sgf, col), chunksize=512))  # 每列以本人為主體的視角
    marks = np.array([v[0] for v in views])  # 每列視角的標記，用來分 B、W 兩個候選池
    qrow, qfold, qpid = [], [], []  # 收集查詢列、折與玩家
    for v in (1, 2, 3, 4):  # 四個驗證折
        m = json.load(open(ROOT / f"results/trunk_seq/r_val{v}.json"))["val"]  # 本折的驗證題
        for pid, ng, gk in zip(m["player_id"], m["n_games"], m["game_keys"]):  # 逐題
            if ng == 20:  # 只用 n = 20 的題
                for k_ in gk:  # 這題的 20 局
                    qrow.append(key_index[k_])  # 加入一個查詢的列
                    qfold.append(v)  # 這個查詢所屬的驗證折
                    qpid.append(pid)  # 這個查詢的本人玩家，之後用來排除本人
    qrow = np.array(qrow)  # 查詢列轉成陣列
    qfold = np.array(qfold)  # 查詢的折轉成陣列
    n_val = len(qrow)  # 驗證查詢數（單側）
    with ctx.Pool(12) as pool:  # 平行建對手側視角
        opp_views = list(pool.imap(ident_pool_mod.game_view, [(sgf[r], OTHER[col[r]]) for r in qrow], chunksize=512))  # 以對手為主體的視角
    held_keys = json.load(open(M82 / "held_keys.json"))  # 沿用 M82 的留出局棋局鍵
    held = np.array([key_index[k_] for k_ in held_keys])  # 留出局所在的列
    n_held = len(held)  # 留出局數
    include = np.ones(len(rows), bool)  # 納入候選池的列，預設全部納入
    include[held] = False  # 留出局不進候選池
    tg = m81.load_tests()  # 載入測試局
    n_test = len(tg)  # 測試局數
    with ctx.Pool(12) as pool:  # 平行建測試局視角
        t_tgt = list(pool.imap(ident_pool_mod.game_view, [g for _, g in tg], chunksize=256))  # 測試局本人側的視角
        t_opp = list(pool.imap(ident_pool_mod.game_view, [(g[0], OTHER[g[1]]) for _, g in tg], chunksize=256))  # 測試局對手側的視角
    qviews = opp_views + [views[r] for r in qrow] + [views[r] for r in held] + t_opp + t_tgt  # 全部查詢的視角，順序同 M82
    excl = np.array([pidx[p_] for p_ in qpid] * 2 + [-1] * n_held + [-1] * (2 * n_test))  # 驗證查詢排除本人，留出局與測試查詢為 -1
    need = [np.unique(np.concatenate([v[1][:, j] for v in qviews])) for j in range(4)]  # 查詢用到的開局鍵，只為這些建表
    pools = ident_pool_mod.fit_scenario(views, marks, row_player, include, need, n_candidates, log)  # 以留出局以外的訓練列擬合候選池
    G.update(qviews=qviews, pools=pools, excl=excl, C=n_candidates, w5=sub_weights)  # 放進全域，讓 fork 出的子行程共用
    held_start = 2 * n_val  # 驗證查詢總數（對手側加本人側）
    n_queries = len(qviews)  # 全部查詢數
    if shard == 0:  # 只有分片 0 寫留出區塊與查詢表
        with ctx.Pool(12) as pool:  # 平行評分
            hb = np.concatenate(pool.map(block_chunk, np.array_split(np.arange(held_start, held_start + n_held), 48)))  # 留出查詢的區塊分數
        np.save(CACHE / "block_held.npy", hb)  # 寫出留出局的區塊
        net = np.full(n_queries, 4, np.int8)  # 網路索引預設 4，即 (1, 2, 3, 4, -1) 中的 -1
        net[:n_val] = net[n_val:held_start] = qfold - 1  # 驗證查詢兩側都用所屬折的網路索引
        side = np.zeros(n_queries, np.int8)  # 查詢側別，預設 0；1 = 該局對手方的手
        side[:n_val] = 1  # 驗證查詢的對手側標為 1
        side[held_start + n_held:held_start + n_held + n_test] = 1  # 測試查詢的對手側標為 1
        qkey = np.array([keys[r] for r in qrow] * 2 + list(held_keys) + [""] * (2 * n_test))  # 查詢的棋局鍵，測試查詢留空字串
        qtest = np.full(n_queries, -1, np.int32)  # 對應的測試局索引，預設 -1 表示不是測試查詢
        qtest[held_start + n_held:held_start + n_held  # 測試查詢兩側各填入對應的測試局索引
            + n_test] = qtest[held_start + n_held + n_test:] = np.arange(n_test)  # 另一側的區段同樣填 0 到 n_test-1
        np.savez_compressed(CACHE / "queries.npz", qkey=qkey, qtest=qtest, side=side, net=net, excl=excl,  # 寫出查詢表
            players=players, plab=plab, Q=n_val, H=n_held, T=n_test, held_truth=row_player[held], w5=sub_weights)  # 玩家清單、標籤、各段查詢數、留出真值與子權重
        log(f"held-out block and the query table written ({n_queries} queries)")  # 記錄完成
    rest = np.concatenate([np.arange(held_start), np.arange(held_start + n_held, n_queries)])  # 留出局以外的查詢
    mine = np.array_split(rest, n_shards)[shard]  # 分成 n_shards 份後取本分片
    with ctx.Pool(12) as pool:  # 平行評分
        blk = np.concatenate(pool.map(block_chunk, np.array_split(mine, 240)))  # 本分片的區塊分數
    np.save(CACHE / f"block_{shard}of{n_shards}.npy", blk)  # 寫出本分片的區塊
    np.save(CACHE / f"idx_{shard}of{n_shards}.npy", mine)  # 寫出對應的查詢索引
    log(f"shard {shard} of {n_shards}: {len(mine)} queries, block {blk.shape} {blk.dtype} written")  # 記錄本分片的查詢數與區塊形狀


if __name__ == "__main__":  # 直接執行時
    ap = argparse.ArgumentParser()  # 建立命令列參數解析器
    ap.add_argument("--shard", default="0/1")  # 分片參數 k/K，預設 0/1
    a_ = ap.parse_args()  # 解析命令列參數
    main(*map(int, a_.shard.split("/")))  # 拆出 k 與 K 後執行
