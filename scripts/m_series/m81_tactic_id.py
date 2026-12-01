"""Section 4M M81 (2026-11-10): a sixth identification component -- tactical events -- next to M73's five (opening, style, local,
orient, hd). Every game is replayed on KataGo's Board (HD >= 2: handicap stones restored, actual colours); each non-pass move from ply 12
on becomes one token = (stones captured 0 / 1 / 2+) x (gives atari) x (response to an atari the opponent's last move made on an own group:
none / saved without capturing / saved by capturing / played on the liberty and still in atari / ignored) x (liberties of the played
stone's group 1 / 2 / 3 / 4+) x (ko: none / ko capture / move under a ko ban) x (own groups adjacent 0 / 1 / 2+) x (opponent groups
adjacent 0 / 1 / 2+) x (phase < 60 / < 150 / rest): 9,720 values, invariant under board symmetries and colour.
Per training player a multinomial shrunk towards the pool background; the shrinkage strength is the Dirichlet-multinomial precision
fitted on the pool (Minka's fixed point; no validation outcome involved). One pool for both colours.
Everything else is m73_fused_id.py verbatim (pools, held-out own games, queries, seed), so the five-component outputs must reproduce M73.
  --stage tac                 tokens of both sides of every training row and test game -> results/m81/tac_{train,test}_{ids,off}.npy
  --stage score --shard k/K   five- and six-component fusion of shard k of the queries -> results/m81/part{k}of{K}.npz (+ report, shard 0)
"""
import argparse  # 解析命令列參數
import json  # 讀取驗證題、寫出報告
import multiprocessing as mp  # 平行重放與評分
import re  # 從 SGF 取出讓子數 HD
import sys  # 調整模組搜尋路徑
import time  # 計時
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算
import pandas as pd  # 讀取訓練資料
from scipy.special import digamma  # 擬合 Dirichlet 精度用的 digamma

ROOT = Path.cwd()  # 以目前目錄當專案根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series"), str(Path.home() / "BK_AICUP_2026-2/src")]  # 加入本專案、同目錄與競賽一 aicup_pid 的程式
import ident_pool as ident_pool_mod  # noqa: E402  五個習慣成分的向量化模型
from aicup.metric import LEVELS  # noqa: E402  十個等級的順序
from aicup.sgf import board_size, parse_moves, setup_and_moves  # noqa: E402  棋盤大小、著手與讓子石的解析
from katago.game.board import Board  # noqa: E402  KataGo 的棋盤，用來重放對局

RANK = {lv: i for i, lv in enumerate(LEVELS)}  # 等級名稱轉成索引
COMPS = ident_pool_mod.COMPS  # 五個成分的名稱
OUT = ROOT / "results/m81"  # 戰術 token 與分片結果的資料夾
G = {}  # 子行程共用的全域資料（fork 後繼承）
OTHER = {"B": "W", "W": "B"}  # 對手的顏色
FIELDS = (("cap", 3), ("atk", 2), ("threat", 5), ("libs", 4), ("ko", 3), ("own", 3), ("opp", 3), ("phase", 3))  # token 的各欄位與取值個數
V_TAC = int(np.prod([n for _, n in FIELDS]))  # token 的取值總數（9,720）
START = 12  # 手數索引（0 起算）>= 12 才產生 token，即從第 13 手起
_ARR = ("board", "group_head", "group_stone_count", "group_liberty_count", "group_next", "group_prev")  # 要改成 Python list 加速存取的 Board 陣列


def decode(tid):  # 把 token 編號拆回各欄位（自我檢查用）
    out = {}  # 各欄位的值
    for name, n in reversed(FIELDS):  # 由最後一個欄位往前拆
        out[name] = int(tid % n)  # 餘數是本欄位的值
        tid //= n  # 除掉這一位，剩下前面欄位的編碼
    return out  # 回傳欄位字典


def tactic_ids(sgf, start=START, fast=True):  # 重放一局並產生雙方的戰術 token
    """{actual colour: [token ids]} of both sides' non-pass moves at ply >= start. fast: the Board's arrays as Python lists (same
    values, about 3x faster scalar access; the class only indexes them)."""
    try:  # 先試著取出讓子石與著手
        stones, moves = setup_and_moves(sgf)  # 讓子石（HD >= 2 時）與換回實際顏色的著手
    except ValueError:  # 讓子數不在讓子石表內（HD >= 10）時
        stones, moves = [], parse_moves(sgf)  # 不放讓子石，著手照記錄上的顏色
    game_board = Board(board_size(sgf))  # 建立空棋盤
    if fast:  # 改用 Python list 加速
        for a in _ARR:  # 逐一陣列
            setattr(game_board, a, getattr(game_board, a).tolist())  # numpy 陣列換成內容相同的 list
    for x, y in stones:  # 放上讓子石
        game_board.set_stone(Board.BLACK, game_board.loc(x, y))  # 讓子石為黑子
    board_cells, group_heads, liberty_counts, stone_counts, adjs = (game_board.board, game_board.group_head,  # 常用陣列的區域別名
        game_board.group_liberty_count, game_board.group_stone_count, game_board.adj)  # 氣數、子數與鄰接表，皆取自 game_board
    out = {"B": [], "W": []}  # 黑白每方的 token 清單
    last = [None, None, None]  # 每方上一手的位置（索引 1 黑、2 白）
    for ply_index, (move_color, x, y) in enumerate(moves):  # 逐手重放
        pla = 1 if move_color == "B" else 2  # 本方的編號：黑 1、白 2
        opp = 3 - pla  # 對方的編號
        if x is None:  # 虛手
            game_board.playUnsafe(pla, Board.PASS_LOC)  # 在棋盤上下虛手
            last[pla] = None  # 清除本方上一手的位置
            continue  # 虛手不產生 token
        loc = game_board.loc(x, y)  # 落點位置
        if board_cells[loc] != 0:  # 落在已有子的點上無法重放：不產生 token
            last[pla] = None  # 清除本方上一手
            continue  # 跳過這一手
        own, oppg = set(), set()  # 相鄰的本方與對方棋串
        for adj_offset in adjs:  # 四個相鄰方向
            v = board_cells[loc + adj_offset]  # 相鄰點的狀態
            if v == pla:  # 本方的子
                own.add(int(group_heads[loc + adj_offset]))  # 記下所屬棋串
            elif v == opp:  # 對方的子
                oppg.add(int(group_heads[loc + adj_offset]))  # 記下所屬棋串
        cap = sum(int(stone_counts[h]) for h in oppg if liberty_counts[h] == 1)  # 這手提掉的子數（只剩一氣的對方棋串）
        ko_state = (1 if (cap == 1 and game_board.wouldBeKoCapture(loc, pla))  # 1 = 提劫、2 = 在劫爭禁著期間落子、0 = 無
            else 2 if game_board.simple_ko_point is not None else 0)  # 否則有劫爭禁著點記 2，沒有記 0
        thr, thr_libs = [], []  # 被對方上一手叫吃的本方棋串與它們的氣
        lo = last[opp]  # 對方上一手的位置
        if lo is not None and board_cells[lo] == opp:  # 對方上一手的子仍在盤上
            for adj_offset in adjs:  # 檢查它的四個鄰點
                a = lo + adj_offset  # 鄰點位置
                if board_cells[a] == pla and liberty_counts[group_heads[a]] == 1:  # 本方棋串只剩一氣，即被叫吃
                    thr.append(a)  # 記下被叫吃的本方棋串
                    game_board.findLiberties(a, thr_libs)  # 收集這個棋串的氣，供判斷是否下在那口氣上
        game_board.playUnsafe(pla, loc)  # 落子
        libs = min(max(int(liberty_counts[group_heads[loc]]), 1), 4) if board_cells[loc] == pla else 1  # 落子後所屬棋串的氣數（1 到 4+）
        atk = int(any(board_cells[loc + d] == opp and liberty_counts[group_heads[loc + d]] == 1 for d in adjs))  # 是否叫吃相鄰的對方棋串
        if not thr:  # 沒有被叫吃的棋串
            th = 0  # 無叫吃
        elif any(board_cells[a] == pla and liberty_counts[group_heads[a]] >= 2 for a in thr):  # 被叫吃的棋串已脫離叫吃
            th = 2 if cap > 0 else 1  # 靠提子救出為 2，否則為 1
        elif loc in thr_libs:  # 下在那口氣上但仍被叫吃
            th = 3  # 長出後仍被叫吃
        else:  # 沒有理會叫吃
            th = 4  # 不理會叫吃
        if ply_index >= start:  # 手數索引（0 起算）達 start 才記錄
            tid = 0  # token 編號
            for val, (_, n) in zip((min(cap, 2), atk, th, libs - 1, ko_state, min(len(own), 2),  # 提子、叫吃、應對、氣、劫、相鄰本方、相鄰對方、階段
                        min(len(oppg), 2), 0 if ply_index < 60 else 1 if ply_index < 150 else 2), FIELDS):  # 相鄰對方群數、階段（60／150 手分界）與欄位定義
                tid = tid * n + val  # 混合進位編碼
            out[move_color].append(tid)  # 記到該方
        last[pla] = loc  # 更新本方上一手
    return out  # 回傳雙方的 token


def _tac_row(args):  # 一列訓練資料或一局測試的雙方 token
    sgf, col = args  # 取出棋譜與本人的執色
    d = tactic_ids(sgf)  # 重放整局，得到雙方的 token
    return np.asarray(d[col], np.int16), np.asarray(d[OTHER[col]], np.int16)  # 先本人、後對手


def self_test(sgfs):  # 手工局面與兩種 Board 實作的自我檢查
    xy = lambda x, y: chr(97 + x) + chr(97 + y)  # noqa: E731  座標轉成 SGF 字母
    game = lambda seq: "(;SZ[19]HD[0]" + "".join(f";{c}[{xy(x, y)}]" for c, (x, y) in zip("BW" * 40, seq)) + ")"  # noqa: E731  由座標序列組出黑白交替的 SGF
    side_tokens = tactic_ids(game([(3, 3), (2, 3), (15, 15), (4, 3), (15, 3), (3, 2), (3, 4)]), start=0)  # 手工局面：黑子被叫吃後長出
    black_fields = decode(side_tokens["B"][3])  # 解出黑方第 4 手的 token
    assert (black_fields["threat"], black_fields["cap"], black_fields["libs"], black_fields["own"],  # 長出脫離叫吃
        black_fields["opp"], black_fields["atk"], black_fields["ko"]) == (1, 0, 2, 1, 0, 0, 0), black_fields  # 其餘欄位與期望值；失敗時印出各欄位
    side_tokens = tactic_ids(game([(3, 3), (2, 3), (15, 15), (4, 3), (15, 3), (3, 2), (3, 15)]), start=0)  # 手工局面：黑子被叫吃後下在別處
    assert decode(side_tokens["B"][3])["threat"] == 4  # 黑方第 4 手應記為不理會叫吃
    side_tokens = tactic_ids(game([(1, 0), (0, 0), (0, 1)]), start=0)  # 手工局面：角上提子
    black_fields = decode(side_tokens["B"][1])  # 解出黑方提子那一手的 token
    w = decode(side_tokens["W"][0])  # 解出白方被提那顆子的 token
    assert (black_fields["cap"], black_fields["ko"], black_fields["own"],  # 角上提子，不是劫
        black_fields["opp"], black_fields["libs"]) == (1, 0, 0, 1, 2), black_fields  # 相鄰對方、氣數與期望值；失敗時印出各欄位
    assert (w["libs"], w["atk"]) == (0, 0), w  # 被提的那顆子是自己送進叫吃
    side_tokens = tactic_ids(game([(1, 0), (2, 0), (0, 1), (3, 1), (1, 2), (2, 2), (16, 16), (1, 1), (2, 1), (15, 15)]),  # 劫的局面
        start=0)  # 從第 0 手起計算 token
    w = decode(side_tokens["W"][3])  # 白方第 4 手，預期是撲入並叫吃
    black_fields = decode(side_tokens["B"][4])  # 黑方第 5 手，預期是提劫
    w2 = decode(side_tokens["W"][4])  # 白方第 5 手，預期是在劫爭禁著期間落子
    assert (w["atk"], w["libs"], w["own"], w["opp"], w["cap"]) == (1, 0, 0, 2, 0), w  # 撲入並叫吃
    assert (black_fields["cap"], black_fields["ko"], black_fields["libs"],  # 提劫，同時救出被叫吃的子
        black_fields["threat"]) == (1, 1, 0, 2), black_fields  # threat 欄與期望值；失敗時印出各欄位
    assert w2["ko"] == 2, w2  # 下一手是在劫爭禁著期間落子
    t0 = time.time()  # numpy 版的起算時間
    slow = [tactic_ids(s, fast=False) for s in sgfs]  # 以 numpy 版 Board 重放全部棋局
    t1 = time.time()  # numpy 版結束、list 版開始的時間
    quick = [tactic_ids(s) for s in sgfs]  # 以 list 版 Board 重放全部棋局
    t2 = time.time()  # list 版的結束時間
    assert all(x == y for x, y in zip(slow, quick)), "list-backed Board differs from the numpy-backed one"  # list 版必須與 numpy 版完全相同
    print(f"self-test passed: 4 hand-made positions; list-backed = numpy-backed Board on {len(sgfs)} games "  # 印出通過訊息與速度
        f"({(t1 - t0) / len(sgfs) * 1e3:.1f} vs {(t2 - t1) / len(sgfs) * 1e3:.1f} ms per game)", flush=True)  # 訊息後半：兩種棋盤每局耗時（毫秒）


def pack(arrs):  # 多段 token 陣列攤平成一維加偏移
    off = np.zeros(len(arrs) + 1, np.int64)  # 偏移陣列，比段數多一格，開頭為 0
    off[1:] = np.cumsum([len(a) for a in arrs])  # 各段長度的累計和，即每段的起點偏移
    return np.concatenate(arrs).astype(np.int16), off  # 攤平的 token 與偏移


class Flat:  # 讀取攤平儲存的 token
    def __init__(self, name):  # 載入 token 與偏移
        self.ids = np.load(OUT / f"{name}_ids.npy")  # 載入攤平的 token
        self.off = np.load(OUT / f"{name}_off.npy")  # 載入每段的偏移

    def get(self, segment_index):  # 取第 segment_index 段的 token
        return self.ids[self.off[segment_index]:self.off[segment_index + 1]]  # 依偏移切出


def load_rows():  # 讀入全部訓練列（其他腳本共用）
    rows = pd.concat([pd.read_csv(p, usecols=["player_id", "game_id", "rank", "color", "sgf_content"], dtype=str)  # 合併所有訓練 CSV
            for p in sorted((ROOT / "data/training").glob("train_*.csv"))], ignore_index=True)  # 依檔名順序走訪 train_*.csv，索引重編
    rows["game_key"] = rows["rank"] + ":" + rows["game_id"]  # 棋局鍵＝等級:棋局 ID
    return rows  # 回傳訓練列


def load_tests():  # 讀入測試局（其他腳本共用）
    questions = ident_pool_mod.read_tests([ROOT / "data/tests/rank_prediction_test_public.csv",  # Public 與 Private 測試題
            ROOT / "data/tests/rank_prediction_test_private.csv"])  # Private 測試檔的路徑
    return [(q["question_id"], g) for q in questions for g in q["games"]]  # 每局一筆（題號, (棋譜, 執色)）


def stage_tac():  # tac 階段：產生全部對局的戰術 token
    t0 = time.time()  # tac 階段的起算時間
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附經過秒數的記錄函式
    OUT.mkdir(parents=True, exist_ok=True)  # 建立輸出資料夾
    rows = load_rows()  # 讀入全部訓練列
    sgf = rows.sgf_content.tolist()  # 每列的棋譜
    col = rows.color.tolist()  # 每列本人的執色
    tg = load_tests()  # 讀入測試局
    log(f"{len(rows)} rows, {len(tg)} test games")  # 記錄訓練列數與測試局數
    self_test(sgf[:200])  # 先做自我檢查，以前 200 局比對兩種實作
    ctx = mp.get_context("fork")  # 以 fork 建立工作行程
    with ctx.Pool(12) as pool:  # 12 個工作行程
        res = list(pool.imap(_tac_row, zip(sgf, col), chunksize=512))  # 平行重放訓練列，得到雙方的 token
        log("training rows tokenised")  # 記錄訓練列已處理完
        rest = list(pool.imap(_tac_row, [g for _, g in tg], chunksize=128))  # 測試局的雙方 token
    for name, r in (("tac_train", res), ("tac_test", rest)):  # 訓練與測試分開存檔
        ids, off = pack([a for pair in r for a in pair])  # 每局兩段（2j 本人、2j+1 對手）攤平成一維加偏移
        np.save(OUT / f"{name}_ids.npy", ids)  # 存下攤平的 token
        np.save(OUT / f"{name}_off.npy", off)  # 存下每段的偏移
        log(f"{name}: {len(r)} games, {len(ids)} tokens ({len(ids) / max(2 * len(r), 1):.1f} per side), "  # 記錄 token 數與用到的取值數
            f"{len(np.unique(ids))} of {V_TAC} token values used")  # 訊息後半：實際用到的 token 取值數
    ids = np.load(OUT / "tac_train_ids.npy")[::7].astype(np.int64)  # 訓練 token 每 7 個取 1，用來統計欄位分布
    div = V_TAC  # 拆欄位用的除數，從取值總數開始
    for name, n in FIELDS:  # 逐欄位
        div //= n  # 除數縮到本欄位所在的位
        v = (ids // div) % n  # 拆出每個 token 在本欄位的值
        print(f"  {name:7s} " + " ".join(f"{k}: {(v == k).mean():.4f}" for k in range(n)), flush=True)  # 印出本欄位各值的比例
    log("written")  # 完成


def eb_precision(counts, p_bg, precision=50.0, iters=200):  # 以 Minka 固定點法估 Dirichlet 精度
    """Dirichlet-multinomial precision `precision` for a fixed mean p_bg (Minka 2000, fixed point): the per-player counts are draws from
    Dirichlet(precision * p_bg)-multinomials."""
    r, c = np.nonzero(counts)  # 計數非零的（玩家, token 值）位置
    x = counts[r, c]  # 這些位置的非零計數
    m = p_bg[c]  # 對應 token 值的背景機率
    n = counts.sum(1)  # 每位玩家的 token 總數
    n = n[n > 0]  # 只留有 token 的玩家
    for _ in range(iters):  # 固定點迭代
        new = (precision * float((m * (digamma(x + precision * m) - digamma(precision * m))).sum())  # Minka 的更新式
            / float((digamma(n + precision) - digamma(precision)).sum()))  # 分母：各玩家總數的 digamma 差之和
        done = abs(new - precision) < 1e-4 * precision  # 判斷收斂：相對變化小於 1e-4
        precision = float(np.clip(new, 1.0, 1e6))  # 更新精度並限制在 1 到 1e6 之間
        if done:  # 已收斂
            break  # 結束迭代
    return precision  # 回傳精度 precision


def raw_scores(query_index):  # 第 query_index 個查詢的六成分原始分數
    v = G["qviews"][query_index]  # 這個查詢的視角
    sc = G["pools"][v[0]].scores([v])  # 用它所屬視角的候選池算五成分分數
    u, cnt = np.unique(G["qtac"][query_index], return_counts=True)  # 查詢的 token 值與各自的次數
    tac = cnt.astype(np.float64) @ G["logpT"][u] if len(u) else np.zeros(G["C"])  # 戰術成分：各候選人的多項式對數似然
    return np.vstack([np.stack([sc[c] for c in COMPS]), tac[None]])  # 形狀 [6, C]：五成分加戰術成分


top2 = ident_pool_mod.best_margin  # 取最高分的候選人與領先第二名的差：本體是 ident_pool 的 best_margin（M73、M81 共用；ident_pool 自己的 top2 是另一個函式）


def score_chunk(idx):  # 一批查詢的六成分與五成分融合 top-1
    out = []  # 這批查詢的結果清單
    w6, weights5 = G["w6"], G["w5"]  # 六成分與五成分的兩組融合權重
    C = G["C"]  # 候選人數
    for i in idx:  # 逐一查詢
        S = raw_scores(i)  # 這個查詢的六成分原始分數
        ex = G["excl"][i]  # 要排除的候選人（驗證查詢的本人，沒有時為 -1）
        valid = np.ones(C, bool)  # 參與標準化的候選人遮罩，先全部算入
        if ex >= 0:  # 驗證查詢要排除本人
            valid[ex] = False  # 本人不參與標準化
        Z = (S - S[:, valid].mean(1, keepdims=True)) / np.maximum(S[:, valid].std(1, keepdims=True), 1e-12)  # 每個成分對有效候選人標準化
        b6, m6 = top2(w6 @ Z, ex)  # 六成分融合的 top-1 與 margin
        b5, m5 = top2(weights5 @ Z[:5], ex)  # 五成分融合的 top-1 與 margin
        out.append((i, b6, m6, b5, m5))  # 記下結果
    return out  # 回傳這批結果


def full_chunk(idx):  # 一批留出查詢的完整原始分數，供擬合權重
    return [(i, raw_scores(i).astype(np.float32)) for i in idx]  # 以 float32 節省記憶體


def stage_score(shard, n_shards):  # score 階段：第 shard 個分片的融合評分
    t0 = time.time()  # score 階段的起算時間
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附經過秒數的記錄函式
    rng = np.random.default_rng(20261110)  # 與 M73 相同的種子
    rows = load_rows()  # 讀入訓練列
    players = np.array(sorted(rows.player_id.unique()))  # 候選人（訓練玩家）清單，依 ID 排序
    pidx = {p: i for i, p in enumerate(players)}  # 玩家 ID 到候選人索引的對照
    n_candidates = len(players)  # 候選人數
    plab = rows.drop_duplicates("player_id").set_index("player_id")["rank"].reindex(players).map(RANK).to_numpy()  # 每位候選人的等級標籤
    row_players = rows.player_id.map(pidx).to_numpy(dtype=np.int64)  # 每列的玩家索引
    keys = rows.game_key.tolist()  # 每列的棋局鍵
    key_index = {k_: i for i, k_ in enumerate(keys)}  # 棋局鍵到列號的對照，用來找驗證題的局
    sgf = rows.sgf_content.tolist()  # 每列的棋譜
    col = rows.color.tolist()  # 每列本人的執色
    handicaps = np.array([int(m.group(1)) if (m := re.search(r"HD\[(\d+)\]", s)) else 0 for s in sgf])  # 每列的讓子數，SGF 沒有 HD 時為 0
    ctx = mp.get_context("fork")  # 以 fork 讓子行程共用資料
    with ctx.Pool(12) as pool:  # 12 個工作行程
        views = list(pool.imap(ident_pool_mod.game_view, zip(sgf, col), chunksize=512))  # 每列以本人為主體的視角
    marks = np.array([v[0] for v in views])  # 每列的視角標記（B 或 W 候選池）
    log(f"{len(rows)} rows, {n_candidates} players; target-side views built")  # 記錄列數、玩家數與本人側視角已建好
    qrow, qfold, qy, qpid = [], [], [], []  # 查詢列、折、真值與玩家
    for v in (1, 2, 3, 4):  # 四個驗證折
        m = json.load(open(ROOT / f"results/trunk_seq/r_val{v}.json"))["val"]  # 本折的驗證題
        for pid, rank, ng, gk in zip(m["player_id"], m["rank"], m["n_games"], m["game_keys"]):  # 逐題
            if ng == 20:  # 只用 n = 20 的題
                for k_ in gk:  # 這題的 20 局
                    qrow.append(key_index[k_])  # 這個查詢對應的訓練列
                    qfold.append(v)  # 查詢所屬的驗證折
                    qy.append(RANK[rank])  # 查詢的真值等級
                    qpid.append(pid)  # 查詢的玩家，之後用來排除本人
    qrow = np.array(qrow)  # 轉成陣列
    with ctx.Pool(12) as pool:  # 平行建對手側視角
        opp_views = list(pool.imap(ident_pool_mod.game_view, [(sgf[r], OTHER[col[r]]) for r in qrow], chunksize=512))  # 以對手為主體的視角
    used = set(qrow.tolist())  # 驗證題用到的列，不能再抽作留出局
    held = []  # 留出列的清單，先設為空
    by_player = rows.groupby("player_id").indices  # 每位玩家的列
    for p_ in rng.choice(players, 2400, replace=False):  # 抽 2,400 位玩家（同 M73）
        cand = [r for r in by_player[p_] if r not in used and handicaps[r] < 2]  # 不在驗證題且 HD < 2 的局
        if len(cand) >= 8:  # 至少 8 局才留出
            held += rng.choice(cand, 2, replace=False).tolist()  # 每人留出 2 局
    held = np.array(held)  # 留出列轉成陣列
    include = np.ones(len(rows), bool)  # 每列是否進候選池，先全部納入
    include[held] = False  # 留出局不進候選池
    test_games = load_tests()  # 測試局
    with ctx.Pool(12) as pool:  # 平行建測試局視角
        t_tgt = list(pool.imap(ident_pool_mod.game_view, [g for _, g in test_games], chunksize=256))  # 測試局本人側的視角
        t_opp = list(pool.imap(ident_pool_mod.game_view, [(g[0], OTHER[g[1]]) for _, g in test_games], chunksize=256))  # 測試局對手側的視角
    log(f"query views: validation {len(qrow)} x 2, held-out {len(held)}, test {len(test_games)} x 2")  # 記錄各類查詢數
    qviews = opp_views + [views[r] for r in qrow] + [views[r] for r in held] + t_opp + t_tgt  # 順序：驗證對手側、驗證本人側、留出局、測試對手側、測試本人側
    excl = [pidx[p_] for p_ in qpid] * 2 + [-1] * len(held) + [-1] * (2 * len(test_games))  # 驗證查詢排除本人，其餘不排除
    need = [np.unique(np.concatenate([v[1][:, j] for v in qviews])) for j in range(4)]  # 查詢用到的開局鍵，只為這些建表
    pools = ident_pool_mod.fit_scenario(views, marks, row_players, include, need, n_candidates, log)  # 擬合 B、W 兩個視角的候選池
    # 戰術成分：一個候選池，黑白兩色共用
    train, test = Flat("tac_train"), Flat("tac_test")  # 讀入訓練與測試的 token
    assert len(train.off) == 2 * len(rows) + 1 and len(test.off) == 2 * len(test_games) + 1  # 確認每局兩段：偏移數為局數的兩倍加一
    idx = np.flatnonzero(include)  # 進候選池的列
    ids = np.concatenate([train.get(2 * r) for r in idx]).astype(np.int64)  # 候選池各列本人側的 token
    ptok = np.repeat(row_players[idx], train.off[2 * idx + 1] - train.off[2 * idx])  # 每個 token 所屬的玩家
    counts = np.bincount(ptok * V_TAC + ids,  # 每位玩家各 token 值的次數 [C, V]
        minlength=n_candidates * V_TAC).reshape(n_candidates, V_TAC).astype(np.float64)  # 補足長度後重排成 [玩家, token 值] 的浮點矩陣
    del ids, ptok  # 釋放已用完的 token 與玩家陣列
    pool_counts = counts.sum(0)  # 候選池整體各 token 值的次數
    p_bg = (pool_counts + 5.0 / V_TAC) / (pool_counts.sum() + 5.0)  # 候選池的背景分布，加少量平滑避免機率為 0
    precision = eb_precision(counts, p_bg)  # 以候選池擬合 Dirichlet 精度，當收縮強度
    logpT = np.ascontiguousarray(np.log((counts + precision * p_bg) / (counts.sum(1, keepdims=True) + precision))  # 向背景收縮後的對數機率，轉置成 [V, C]
        .T.astype(np.float32))  # 轉置並轉成 float32
    del counts  # 釋放計數矩陣
    log(f"tactic pool: {int(pool_counts.sum())} tokens, {int((pool_counts > 0).sum())} token values in use, Dirichlet "  # 記錄候選池規模與精度
        f"precision {precision:.1f}")  # 訊息後半：Dirichlet 精度
    qtac = [train.get(2 * r + 1) for r in qrow] + [train.get(2 * r) for r in qrow] + [train.get(2 * r)  # 各查詢的 token，順序同 qviews
        for r in held] + [test.get(2 * j + 1)  # 走訪留出局；接測試局的對手側 token
        for j in range(len(test_games))] + [test.get(2 * j) for j in range(len(test_games))]  # 走訪測試局；最後是測試局的本人側 token
    assert len(qtac) == len(qviews)  # 確認與視角一一對應
    G.update(qviews=qviews, pools=pools, excl=excl, C=n_candidates, qtac=qtac, logpT=logpT)  # 放進全域給子行程使用
    held_start = 2 * len(qrow)  # 驗證查詢的總數，也是留出查詢的起點
    hidx = np.arange(held_start, held_start + len(held))  # 留出查詢在查詢清單中的索引
    truth = row_players[held]  # 留出查詢真正的玩家
    with ctx.Pool(12) as pool:  # 平行評分
        full = [x for part in pool.map(full_chunk, np.array_split(hidx, 48)) for x in part]  # 留出查詢的完整原始分數
    full.sort(key=lambda x: x[0])  # 依查詢索引排回原順序
    held_scores = np.stack([x[1] for x in full]).transpose(1, 0, 2)  # 疊成形狀 [6, Q, C]：成分、查詢、候選人
    z_scores = [ident_pool_mod.standardise(held_scores[j]) for j in range(6)]  # 每個成分各自標準化
    weights6 = ident_pool_mod.fit_weights(z_scores, truth)  # 擬合六成分的融合權重
    weights5 = ident_pool_mod.fit_weights(z_scores[:5], truth)  # 擬合五成分的融合權重（不含戰術成分）
    names = (*COMPS, "tactic")  # 六個成分的名稱：五成分加戰術
    rank = lambda F: (F > F[np.arange(len(truth)), truth][:, None]).sum(1)  # noqa: E731  真正玩家的名次（0 = 第一名）
    acc = {}  # 各成分與融合的認人準度
    for name, F in [(c, z_scores[j]) for j, c in enumerate(names)] + [  # 六個成分各自與兩種融合
            ("fused5", np.einsum("j,jqc->qc", weights5, np.stack(z_scores[:5]))),  # 五成分融合：以 weights5 加權前五個成分
            ("fused6", np.einsum("j,jqc->qc", weights6, np.stack(z_scores)))]:  # 六成分融合：以 weights6 加權全部成分
        r = rank(F)  # 真正玩家在這組分數下的名次
        acc[name] = {"top1": float((r == 0).mean()), "top5": float((r < 5).mean()),  # top-1／5／20 與名次中位數
            "top20": float((r < 20).mean()), "median_rank": float(np.median(r) + 1)}  # top-20 比例與名次中位數（從 1 起算）
    log("weights (six) " + " ".join(f"{c} {x:.2f}" for c, x in zip(names, weights6))  # 記錄兩組權重
        + " | (five) " + " ".join(f"{c} {x:.2f}" for c, x in zip(COMPS, weights5)))  # 訊息後半：五成分融合的權重
    log("held-out own games, top-1 / top-5 / top-20: "  # 記錄認人準度
        + "; ".join(f"{k_} {v['top1']:.3f}/{v['top5']:.3f}/{v['top20']:.3f}" for k_, v in acc.items()))  # 各成分與融合的三項準度，以分號串接
    del full, held_scores, z_scores  # 釋放記憶體
    G.update(w6=weights6, w5=weights5)  # 融合權重給子行程使用
    if shard == 0:  # 只有分片 0 寫報告
        Path(OUT / "report.json").write_text(json.dumps(  # 寫出權重與準度
                {"weights6": dict(zip(names, map(float, weights6))), "weights5": dict(zip(COMPS, map(float, weights5))),  # 六成分與五成分的融合權重
                    "held_queries": int(len(held)), "heldout_accuracy": acc,  # 留出查詢數與認人準度
                                                         "dirichlet_precision": precision,  # 以及戰術候選池的統計
                                                         "tokens": int(pool_counts.sum()),  # 候選池的 token 總數
                                                         "token_values_used": int((pool_counts > 0).sum())}, indent=1))  # 用到的 token 取值數；結束 JSON 與寫檔
        np.savez_compressed(OUT / "meta.npz", players=players, plab=plab, Q=len(qrow), H=len(held), T=len(test_games))  # 候選人、標籤與各類查詢數
    rest = np.concatenate([np.arange(held_start), np.arange(held_start + len(held), len(qviews))])  # 留出局以外的查詢（驗證與測試）
    mine = np.array_split(rest, n_shards)[shard]  # 切成 n_shards 份後取本分片
    with ctx.Pool(12) as pool:  # 平行評分
        res = [x for part in pool.map(score_chunk, np.array_split(mine, 240)) for x in part]  # 本分片的融合結果
    res.sort(key=lambda x: x[0])  # 結果依查詢索引排序
    a = np.array([x[0] for x in res])  # 結果中的查詢索引
    assert np.array_equal(a, mine)  # 確認本分片的查詢都有結果且順序一致
    np.savez_compressed(OUT / f"part{shard}of{n_shards}.npz", idx=a, b6=np.array([x[1] for x in res]),  # 寫出本分片
        m6=np.array([x[2] for x in res]), b5=np.array([x[3] for x in res]), m5=np.array([x[4] for x in res]))  # 六成分的 margin、五成分的最佳候選與 margin
    log(f"shard {shard} of {n_shards}: {len(mine)} queries scored and written")  # 記錄完成


if __name__ == "__main__":  # 直接執行時
    ap = argparse.ArgumentParser()  # 建立命令列解析器
    ap.add_argument("--stage", required=True, choices=("tac", "score"))  # 階段參數：tac 產生 token、score 融合評分
    ap.add_argument("--shard", default="0/1")  # 分片參數 k/K，預設不分片
    a_ = ap.parse_args()  # 解析參數
    if a_.stage == "tac":  # 產生 token
        stage_tac()  # 執行 tac 階段
    else:  # 融合評分
        stage_score(*map(int, a_.shard.split("/")))  # 解析 k/K 後執行 score 階段
