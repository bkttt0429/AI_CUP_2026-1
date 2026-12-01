"""Section 4M M73 (2026-11-10): single-game identification of the opponent with the five habit components of competition 1
(opening, style, local shape, orientation, HD class; ident_pool.py's vectorised models), fused with weights fitted on held-out OWN games.
Pools: all training rows except 2 held-out games per player (the weight-fitting queries). Queries, test regime (only the own player
excluded): the 20 games of every validation player's n = 20 question, opponent side and target side (impostor); the test games.
Saves per query, for the fused score and for the opening component alone: top-1 candidate label, margin, candidate.
  python -I scripts/m_series/m73_fused_id.py
"""
import json  # 讀取驗證折題目、寫出報告
import multiprocessing as mp  # 平行建視角與評分
import re  # 從 SGF 取出讓子數 HD
import sys  # 調整模組搜尋路徑
import time  # 計時
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算
import pandas as pd  # 讀取訓練資料

ROOT = Path.cwd()  # 以目前目錄當專案根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series"), str(Path.home() / "BK_AICUP_2026-2/src")]  # 加入本專案、同目錄與競賽一 aicup_pid 的程式
import ident_pool as ident_pool_mod  # noqa: E402  五個習慣成分的向量化模型
from aicup.metric import LEVELS  # noqa: E402  十個等級的順序

RANK = {lv: i for i, lv in enumerate(LEVELS)}  # 等級名稱轉成索引
COMPS = ident_pool_mod.COMPS  # 五個成分的名稱
G = {}  # 子行程共用的全域資料（fork 後繼承）
OTHER = {"B": "W", "W": "B"}  # 對手的顏色


def raw_scores(query_index):  # 第 query_index 個查詢對全部候選人的五成分原始分數
    v = G["qviews"][query_index]  # 第 query_index 個查詢的視角
    sc = G["pools"][v[0]].scores([v])  # 依查詢視角的標記選候選池評分
    return np.stack([sc[c] for c in COMPS])  # [5, C]，每個成分一列


top2 = ident_pool_mod.best_margin  # 取最高分的候選人與領先第二名的差：本體是 ident_pool 的 best_margin（M73、M81 共用；ident_pool 自己的 top2 是另一個函式）


def score_chunk(idx):  # 一批查詢的融合與開局 top-1
    out = []  # 這批查詢的輸出清單
    w = G["w"]  # 融合權重，取自全域資料
    C = G["C"]  # 候選人數
    for i in idx:  # 逐一查詢
        S = raw_scores(i)  # 這個查詢的五成分原始分數
        ex = G["excl"][i]  # 這個查詢要排除的候選人（-1 表示不排除）
        valid = np.ones(C, bool)  # 有效候選人遮罩，先全部設為有效
        if ex >= 0:  # 驗證查詢要排除本人
            valid[ex] = False  # 本人不參與標準化
        Z = (S - S[:, valid].mean(1, keepdims=True)) / np.maximum(S[:, valid].std(1, keepdims=True), 1e-12)  # 每個成分對有效候選人標準化
        bf, mf = top2(w @ Z, ex)  # 融合分數的 top-1 候選人與 margin
        bo, mo = top2(S[0], ex)  # 只用開局成分的 top-1 候選人與 margin
        out.append((i, bf, mf, bo, mo))  # 記下結果
    return out  # 回傳這批結果


def full_chunk(idx):  # 一批留出查詢的完整原始分數，供擬合權重
    return [(i, raw_scores(i).astype(np.float32)) for i in idx]  # 以 float32 節省記憶體


def main():  # 主流程
    t0 = time.time()  # 記下開始時間，供計算經過秒數
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附經過秒數的記錄函式
    rng = np.random.default_rng(20261110)  # 固定種子抽留出局
    rows = pd.concat([pd.read_csv(p, usecols=["player_id", "game_id", "rank", "color", "sgf_content"], dtype=str)  # 讀入全部訓練列
            for p in sorted((ROOT / "data/training").glob("train_*.csv"))], ignore_index=True)  # 依檔名順序讀各 train_*.csv 並重編列索引
    rows["game_key"] = rows["rank"] + ":" + rows["game_id"]  # 棋局鍵＝等級:棋局 ID
    players = np.array(sorted(rows.player_id.unique()))  # 候選人（訓練玩家）清單，依玩家 ID 排序
    pidx = {p: i for i, p in enumerate(players)}  # 玩家 ID→候選人索引
    n_candidates = len(players)  # 候選人數
    plab = rows.drop_duplicates("player_id").set_index("player_id")["rank"].reindex(players).map(RANK).to_numpy()  # 每位候選人的等級標籤
    row_players = rows.player_id.map(pidx).to_numpy(dtype=np.int64)  # 每列的玩家索引
    keys = rows.game_key.tolist()  # 每列的棋局鍵
    key_index = {k: i for i, k in enumerate(keys)}  # 棋局鍵→訓練列的對照
    sgf = rows.sgf_content.tolist()  # 每列的棋譜
    col = rows.color.tolist()  # 每列本人的執色
    handicaps = np.array([int(m.group(1)) if (m := re.search(r"HD\[(\d+)\]", s)) else 0 for s in sgf])  # 每列的讓子數，取自棋譜的 HD 標記（沒有時為 0）
    ctx = mp.get_context("fork")  # 以 fork 讓子行程共用資料
    with ctx.Pool(12) as pool:  # 12 個工作行程
        views = list(pool.imap(ident_pool_mod.game_view, zip(sgf, col), chunksize=512))  # 每列以本人為主體的視角
    marks = np.array([v[0] for v in views])  # 每列的視角標記（B 或 W 候選池）
    log(f"{len(rows)} rows, {n_candidates} players; target-side views built")  # 記錄列數、玩家數與本人側視角已建好
    # 驗證查詢
    qrow, qfold, query_truth, qpid = [], [], [], []  # 查詢列、折、真值與玩家
    for v in (1, 2, 3, 4):  # 四個驗證折
        m = json.load(open(ROOT / f"results/trunk_seq/r_val{v}.json"))["val"]  # 本折的驗證題
        for pid, rank, ng, gk in zip(m["player_id"], m["rank"], m["n_games"], m["game_keys"]):  # 逐題
            if ng == 20:  # 只用 n = 20 的題
                for k in gk:  # 這題的 20 局
                    qrow.append(key_index[k])  # 這個查詢對應的訓練列
                    qfold.append(v)  # 這個查詢所屬的驗證折
                    query_truth.append(RANK[rank])  # 這個查詢的真值等級索引
                    qpid.append(pid)  # 這個查詢所屬的玩家
    qrow = np.array(qrow)  # 轉成陣列
    with ctx.Pool(12) as pool:  # 平行建對手側視角
        opp_views = list(pool.imap(ident_pool_mod.game_view, [(sgf[r], OTHER[col[r]]) for r in qrow], chunksize=512))  # 以對手為主體的視角
    # 擬合權重用的留出本人對局：從抽樣的玩家中每人取 2 局，絕不使用驗證題的局
    used = set(qrow.tolist())  # 驗證題用到的列，留出局不可取這些
    held = []  # 留出列的清單
    by_player = rows.groupby("player_id").indices  # 每位玩家的列
    for p_ in rng.choice(players, 2400, replace=False):  # 抽 2,400 位玩家
        cand = [r for r in by_player[p_] if r not in used and handicaps[r] < 2]  # 不在驗證題且 HD < 2 的局
        if len(cand) >= 8:  # 至少 8 局才留出
            held += rng.choice(cand, 2, replace=False).tolist()  # 每人留出 2 局
    held = np.array(held)  # 留出列轉成陣列
    include = np.ones(len(rows), bool)  # 進候選池的列，先全部納入
    include[held] = False  # 留出局不進候選池
    # 測試集
    questions = ident_pool_mod.read_tests([ROOT / "data/tests/rank_prediction_test_public.csv",  # 讀入 Public 與 Private 測試題
            ROOT / "data/tests/rank_prediction_test_private.csv"])  # Private 測試檔的路徑
    test_games = [(q["question_id"], g) for q in questions for g in q["games"]]  # 每局一筆（題號, (棋譜, 執色)）
    with ctx.Pool(12) as pool:  # 平行建測試局視角
        t_tgt = list(pool.imap(ident_pool_mod.game_view, [g for _, g in test_games], chunksize=256))  # 測試局以本人為主體的視角（本人側）
        t_opp = list(pool.imap(ident_pool_mod.game_view, [(g[0], OTHER[g[1]]) for _, g in test_games], chunksize=256))  # 測試局以對手為主體的視角（對手側）
    log(f"query views: validation {len(qrow)} x 2, held-out {len(held)}, test {len(test_games)} x 2")  # 記錄各類查詢數
    qviews = opp_views + [views[r] for r in qrow] + [views[r] for r in held] + t_opp + t_tgt  # 順序：驗證對手側、驗證本人側、留出局、測試對手側、測試本人側
    excl = [pidx[p_] for p_ in qpid] * 2 + [-1] * len(held) + [-1] * (2 * len(test_games))  # 驗證查詢排除本人，其餘不排除
    need = [np.unique(np.concatenate([v[1][:, j] for v in qviews])) for j in range(4)]  # 查詢用到的開局鍵，只為這些建表
    pools = ident_pool_mod.fit_scenario(views, marks, row_players, include, need, n_candidates, log)  # 擬合 B、W 兩個視角的候選池
    G.update(qviews=qviews, pools=pools, excl=excl, C=n_candidates)  # 放進全域給子行程使用
    # 以留出的本人對局擬合權重
    held_start = 2 * len(qrow)  # 留出查詢的起點：排在驗證對手側與本人側之後
    hidx = np.arange(held_start, held_start + len(held))  # 留出查詢的索引
    truth = row_players[held]  # 留出查詢真正的玩家
    with ctx.Pool(12) as pool:  # 平行評分
        full = [x for part in pool.map(full_chunk, np.array_split(hidx, 48)) for x in part]  # 留出查詢的完整原始分數
    full.sort(key=lambda x: x[0])  # 依查詢索引排回原本順序
    held_scores = np.stack([x[1] for x in full]).transpose(1, 0, 2)  # 疊成形狀 [5, Q, C]：成分、查詢、候選人
    z_scores = [ident_pool_mod.standardise(held_scores[j]) for j in range(len(COMPS))]  # 各成分的分數標準化
    fusion_weights = ident_pool_mod.fit_weights(z_scores, truth)  # 以多項式似然擬合融合權重
    rep = {"weights": dict(zip(COMPS, map(float, fusion_weights))), "held_queries": int(len(held))}  # 報告先記下權重與留出查詢數
    rank = lambda F: (F > F[np.arange(len(truth)), truth][:, None]).sum(1)  # noqa: E731  真正玩家的名次（0 = 第一名）
    acc = {}  # 各成分與融合的認人準度
    for name, F in ([(c, z_scores[j]) for j, c in enumerate(COMPS)]  # 五個成分各自與融合後
            + [("fused", np.einsum("j,jqc->qc", fusion_weights, np.stack(z_scores)))]):  # 最後加上以融合權重加總的分數
        r = rank(F)  # 真正玩家在這組分數中的名次
        acc[name] = {"top1": float((r == 0).mean()), "top5": float((r < 5).mean()),  # top-1／5／20 與名次中位數
            "top20": float((r < 20).mean()), "median_rank": float(np.median(r) + 1)}  # top-20 與名次中位數（從 1 起算）
    rep["heldout_accuracy"] = acc  # 存入報告
    log("weights " + " ".join(f"{c} {x:.2f}" for c, x in zip(COMPS, fusion_weights))  # 記錄權重與準度
        + " | held-out own games, top-1 / top-5 / top-20: "  # 準度段的標題
        + "; ".join(f"{k} {v['top1']:.3f}/{v['top5']:.3f}/{v['top20']:.3f}" for k, v in acc.items()))  # 各成分與融合的 top-1／5／20
    del full, held_scores, z_scores  # 釋放記憶體
    G["w"] = fusion_weights  # 融合權重給子行程使用
    with ctx.Pool(12) as pool:  # 平行評分其餘查詢
        res = [x for part in pool.map(score_chunk,  # 驗證與測試查詢，跳過留出局
                np.array_split(np.concatenate([np.arange(held_start), np.arange(held_start + len(held), len(qviews))]),  # 留出局之前與之後的查詢編號
                    480)) for x in part]  # 切成 480 份平行計分後攤平
    res = {i: r for i, *r in res}  # 查詢索引對應（融合 top-1、margin、開局 top-1、margin）
    log("all queries scored")  # 記錄全部查詢已評分
    Q = len(qrow)  # 驗證查詢數（每側）
    get = lambda rng_, j: np.array([res[i][j] for i in rng_])  # noqa: E731  取出一段查詢的某個欄位
    o, t_ = range(0, Q), range(Q, 2 * Q)  # 驗證對手側與本人側的查詢範圍
    base = dict(key=np.array([keys[r] for r in qrow]), pid=np.array(qpid), fold=np.array(qfold),  # 驗證查詢的基本欄位：局鍵、玩家、折、真值、讓子數、目標是否執黑
        y=np.array(query_truth), hd=handicaps[qrow], target_black=np.array([col[r] for r in qrow]) == "B")  # 真值、讓子數與目標是否執黑
    np.savez_compressed(ROOT / "results/r_variants/m73_val.npz", **base,  # 寫出驗證查詢的結果
                        f_opp_lab=plab[get(o, 0)], f_opp_m=get(o, 1), f_opp_best=players[get(o, 0)],  # f_ = 融合：對手側與冒充者
                        f_imp_lab=plab[get(t_, 0)], f_imp_m=get(t_, 1),  # 冒充者（本人側第一名）的等級與統計量
                        o_opp_lab=plab[get(o, 2)], o_opp_m=get(o, 3), o_opp_best=players[get(o, 2)],  # o_ = 只用開局成分
                        o_imp_lab=plab[get(t_, 2)], o_imp_m=get(t_, 3))  # 只用開局時冒充者的等級與統計量
    s0 = held_start + len(held)  # 測試查詢的起點：排在留出查詢之後
    to, tt = range(s0, s0 + len(test_games)), range(s0 + len(test_games), s0 + 2 * len(test_games))  # 測試對手側與本人側的範圍
    thd = np.array([int(m.group(1)) if (m := re.search(r"HD\[(\d+)\]", g[0])) else 0 for _, g in test_games])  # 測試局的讓子數
    np.savez_compressed(ROOT / "results/r_variants/m73_test.npz", qid=np.array([q for q, _ in test_games]),  # 寫出測試查詢的結果
        hd=thd, target_black=np.array([g[1] for _, g in test_games]) == "B",  # 讓子數與目標是否執黑
                        f_opp_lab=plab[get(to, 0)], f_opp_m=get(to, 1), f_opp_best=players[get(to, 0)],  # 融合：對手側與本人側
                        f_tgt_lab=plab[get(tt, 0)], f_tgt_m=get(tt, 1), f_tgt_best=players[get(tt, 0)],  # 本人側第一名的等級、統計量與玩家
                        o_opp_lab=plab[get(to, 2)], o_opp_m=get(to, 3), o_opp_best=players[get(to, 2)],  # 只用開局：對手側與本人側
                        o_tgt_lab=plab[get(tt, 2)], o_tgt_m=get(tt, 3))  # 只用開局時本人側第一名的等級與統計量
    Path(ROOT / "results/r_variants/m73_fused_id.json").write_text(json.dumps(rep, indent=1))  # 寫出權重與準度報告
    log("written")  # 記錄報告已寫出


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
