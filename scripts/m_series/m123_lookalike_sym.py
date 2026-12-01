"""Section 4M M123 (2026-11-14): M115 unchanged except for the identity vectors (var_S4e: the three symmetry-augmented seeds) and the
file name; registered as a single re-test (design doc M123). Original docstring:
Section 4M M115 (2026-11-14): M114's look-alike reading with (a) the average push per level removed (the log reading is centred
per level over the evaluated questions) and (b) a weight per question size picked by cross-fitting (design doc M115).
Below: M114's description; the grid is now sharpness 20 only and weights per size.
Section 4M M114: the target's look-alikes in the identity space as a second estimate of the level (design doc M114).
Reading of a question: mean target-side identity vector of its games (five members, var_S2y) against the prototypes of the training
players the network has seen (validation: the validation fold left out; test: all 8,007); level weights sum exp(beta x similarity)
divided by the level's number of candidates. Base probabilities P' ~ P x reading^w; then the whole ct75u rule on P'.
(beta, w) from {20, 30} x {0.2, 0.3, 0.5}, picked on one half of the folds (seeds 0-2) and judged on the other; seeds 6-8 reuse.
M37: the ct75u rule on P' against the ct75u rule on P - CI lower bound > 0, >= 3 of 4 folds, difference >= 0.0025, both seed sets.
On a pass (or --build): ct76 = the ct75u composition rebuilt on P9' (ct28's 38 locked answers untouched; with w = 0 the builder
must reproduce the files ct44 and ct75u), the reading's distribution on test against validation, and the feasible Public readings.
  python -I experiments/nano4/m114_lookalike_test.py [--build]
"""
import argparse  # 解析命令列參數
import csv  # 寫出提交檔
import hashlib  # 計算提交檔的 md5
import json  # 寫出報告
import sys  # 調整模組搜尋路徑與錯誤結束
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算
import pandas as pd  # 讀取提交檔與分折表

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同資料夾的實驗模組可被匯入
import m103_stability as m3  # noqa: E402  匯入前須先設定 sys.path；每局證據與配方設定（M103）
import m110_fusion as mf  # noqa: E402  ct75u 規則（M110）
from aicup.metric import LEVELS  # noqa: E402  10 個等級名稱
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  類別平衡分數與成對比較

b, s2, mb, ES, FOLDS, REC, SM = m3.b, m3.s2, m3.mb, m3.ES, m3.FOLDS, m3.REC, m3.SM  # 沿用 m103 的模組、折、配方與計分矩陣（原有的 E1 = math.exp(-1.0) 不再使用）
CACHE = ROOT / "results/m84_cache"  # 配對器快取資料夾（查詢檔與各變體的向量）
FIVE = ("v3", "v5", "s2", "s3c", "s3")  # 五個投票配方
WEIGHT_GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)  # 讀數併入基礎機率的權重網格
BE = 20.0  # 讀數的銳度 beta 固定為 20
NAME = "ct102"  # 候選檔名 ct102（ct76-ct99 已被占用）
VAR = "S4e"  # M123：改用對稱擴增網路的向量（var_S4e）做同一個檢定


def reading(tq_by_member, protos_by_member, cand_lab, beta):  # 「長得像的人」的等級讀數
    """log of the balanced level distribution of the look-alikes: tq [members, Q, 128] unit vectors, protos [members, C, 128]."""
    S = 0.0  # 各成員相似度的平均
    for m in range(len(tq_by_member)):  # 逐一成員
        S = S + tq_by_member[m] @ protos_by_member[m].T / len(tq_by_member)  # 題目向量對各候選人原型的相似度
    oh = np.eye(10)[cand_lab]  # 候選人等級的 one-hot，用來依等級加總
    w = np.exp(beta * (S - S.max(1, keepdims=True))) @ oh / oh.sum(0)  # 依等級加總 exp(beta x 相似度)，除以該等級的候選人數
    w = (w + 1e-9) / (w + 1e-9).sum(1, keepdims=True)  # 加上極小值後每題正規化成等級分布
    return np.log(w), S.max(1), -(w * np.log(w)).sum(1)  # 對數讀數、最高相似度、等級分布的熵


def pooled(base_proba, log_reading, weight):  # 把讀數以權重 weight 併入基礎機率
    weight = np.asarray(weight, float).reshape(-1, 1) if np.ndim(weight) else weight  # weight 可為每題一個：是陣列時轉成直行以便逐題套用
    x = base_proba * np.exp(weight * (log_reading - log_reading.max(1, keepdims=True)))  # base_proba' ~ base_proba x 讀數^weight（先減每題最大值避免溢位）
    return x / x.sum(1, keepdims=True)  # 正規化後回傳併入讀數的機率


def score_folds_over_weights(fold_data, seeds, base_scores, ct75u_scores):  # 計算各折在各讀數權重下的分數
    """main 中每組種子的計分段：逐一驗證折在不併入與併入讀數的各個權重下套用 ct75u 規則，把基礎層與規則後的逐題分數累積到 base_scores 與 ct75u_scores，沒有回傳值。"""
    for val_fold in FOLDS:  # 逐一驗證折
        yv, nv, _, recipe_evidence, centred_reading = fold_data[val_fold]  # 取出本折的標籤、局數、各配方證據與讀數
        P = np.mean([np.load(ES / f"val{val_fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 標準成員在這組種子上的平均機率
                for arm in s2.STD for s in seeds], axis=0)  # 走過各標準結構與本組種子，沿成員軸平均
        d0, du = mf.rule75u(P, recipe_evidence)  # 不併入讀數時的基礎決策與 ct75u 規則決策
        base_scores.setdefault("base", []).append(SM[d0, yv])  # 基礎層的逐題基準分數
        ct75u_scores.setdefault("base", []).append(SM[du, yv])  # 套用 ct75u 規則後的逐題基準分數
        for w in WEIGHT_GRID[1:]:  # 每個正的權重
            d0, du = mf.rule75u(pooled(P, centred_reading, w), recipe_evidence)  # 在 P' 上套用 ct75u 規則
            base_scores.setdefault(w, []).append(SM[d0, yv])  # 權重 w 下基礎層的逐題分數
            ct75u_scores.setdefault(w, []).append(SM[du, yv])  # 權重 w 下套用 ct75u 規則後的逐題分數
        base_scores[0.0] = base_scores["base"]  # 基礎層：權重 0 即為基準
        ct75u_scores[0.0] = ct75u_scores["base"]  # ct75u 規則後：權重 0 即為基準


def build_test_evidence_composer(test_outputs, val_outputs, qids, Tq, l28, locked):  # 準備測試端證據並建立合併函式
    """main 的測試端準備段：算出編碼器與各配方的測試端每題證據，並定義以這些證據套用合併規則的 compose；回傳 compose 函式。"""
    Leq = pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, "enc", 0, 1, m3.R_ENC, 1)).groupby(  # 編碼器的測試證據（每題加總）
        test_outputs["enc"]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 依題號加總、對齊 qids，缺的補 0
    LQ = {}  # 各配方的測試端每題證據
    for name in ("v44",) + FIVE:  # ct44 配方與五個投票配方
        idn, enc, class_cond, temp, pi0, bmin, scale = REC[name]  # 取出此配方的設定
        Lq = pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, idn, class_cond, pi0, scale, bmin)).groupby(  # 主識別器的每題證據（各局加總）
            test_outputs[idn]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 依題號加總、對齊 qids，缺的補 0
        LQ[name] = ((Lq + b.U_ENC * Leq) if enc else Lq) * (Tq if temp else 1.0)  # 依配方加入編碼器並溫度縮放

    def compose(base_proba):  # 在給定的基礎機率上組出 ct44 與 ct75u 的答案
        dR, free_decisions = {}, {}  # 各配方的邊界區決策與不受限決策
        for name in LQ:  # 逐一配方
            d0, da, dr, _, region = mb.decisions(base_proba, LQ[name], 0.5, 3.0, 0.6)  # 此配方的基礎決策、不受限決策、邊界區決策與邊界區遮罩
            dR[name] = np.where(locked, l28, dr)  # 邊界區決策；鎖定題維持 ct28
            free_decisions[name] = np.where(locked, l28, da)  # 不受限決策；鎖定題維持 ct28
        base = np.where(locked, l28, d0)  # 基礎答案，鎖定題用 ct28
        d44 = dR["v44"]  # ct44 答案（v44 配方的邊界區決策）
        keep = d44 != base  # ct44 相對基礎答案有改動的題
        fin = np.where(keep, d44, np.where(dR["v3"] == dR["v5"], dR["v5"], d44))  # ct75s 型規則：ct44 沒改的題在 v3、v5 一致時採用其答案
        vR = np.stack([dR[k] for k in FIVE])  # 五個配方的邊界區決策票
        vA = np.stack([free_decisions[k] for k in FIVE])  # 五個配方的不受限決策票
        rev = keep & (vR == vR[0]).all(0) & (vR[0] != d44)  # 五票一致且與 ct44 不同時，才推翻 ct44 的改動
        out = ~region & ~keep & ~locked & (vA == vA[0]).all(0) & (vA[0] != base)  # 邊界區以外、未改動、未鎖定的題，全票一致才動
        fin[rev] = vR[0][rev]  # 套用全票推翻 ct44 改動的答案
        fin[out] = vA[0][out]  # 套用全票改動邊界區以外題目的答案
        return d44, fin  # 回傳 ct44 與 ct75u 的答案
    return compose  # 交回套用合併規則的 compose


def main():  # 命令列進入點
    ap = argparse.ArgumentParser()  # 建立命令列參數解析器
    ap.add_argument("--build", action="store_true")  # --build：即使沒過檢定也建檔
    args = ap.parse_args()  # 解析命令列參數
    val_outputs, test_outputs, key_pid, used = b.sources(["5e", "SP", "SP2e", "S2", "S3c", "S3"])  # 讀入 ct44 配方與五個投票配方所用識別器的驗證、測試輸出
    z = val_outputs["5e"]  # 以 5e 識別器的驗證輸出當對局順序的基準
    row = {k: i for i, k in enumerate(z["key"])}  # 對局鍵對應到查詢列號
    queries = np.load(CACHE / "queries.npz")  # 讀入配對器快取的查詢檔
    n_val_queries = int(queries["Q"])  # 驗證端的對局（查詢）數
    assert np.array_equal(queries["qkey"][:n_val_queries].astype(str), z["key"])  # 確認查詢檔與識別器輸出的對局順序一致
    players = queries["players"].astype(str)  # 訓練玩家（候選人）的 id
    plab = queries["plab"]  # 訓練玩家的等級標籤
    pfold = pd.read_csv(ROOT / "splits/player_folds.csv",  # 訓練玩家所屬的折，依候選人順序排列
        dtype=str).set_index("player_id").fold.astype(int).reindex(players).to_numpy()  # 以 player_id 對齊 players 後取 fold
    v_ = np.load(CACHE / f"var_{VAR}.npz")  # 讀入 var_S4e 的向量檔
    query_vecs, prototypes = v_["qvec"], v_["protos"]  # var_S4e 的查詢向量與原型
    n_members = query_vecs.shape[0]  # 向量的成員（網路）數
    fold_data = {}  # 各折資料，以折號為鍵
    val_stats = []  # 驗證端讀數的統計（局數、最高相似度、熵）
    for val_fold in FOLDS:  # 逐一驗證折
        labels, game_counts, pid, qd = m3.load_fold(val_fold)  # 本折的題目：標籤、每題局數、玩家 id 與題目表
        labels, game_counts, pid = np.asarray(labels), np.asarray(game_counts), np.asarray(pid)  # 轉成陣列以便用遮罩與索引
        gk = list(qd["game_keys"])  # 每題的對局鍵
        Tn = np.array([b.TN[int(m)] for m in game_counts])[:, None]  # 依局數的溫度，排成直行供逐題相乘
        recipe_evidence = {}  # 本折各配方的每題證據
        for name, (idn, enc, class_cond, temp, pi0, bmin, scale) in REC.items():  # 逐一配方
            ev = m3.evidence(val_outputs[idn], val_fold, class_cond, pi0, bmin, scale)  # 主識別器的每局證據
            ee = m3.evidence(val_outputs["enc"], val_fold, 0, pi0, bmin, m3.R_ENC) if enc else {}  # 編碼器的每局證據（配方選用時才算）
            L = np.stack([sum((ev.get(k, m3.Z10) + b.U_ENC * ee.get(k, m3.Z10) for k in g_), m3.Z10) for g_ in gk])  # 每題的總證據：各局主識別器加上加權的編碼器證據
            recipe_evidence[name] = L * Tn if temp else L  # 必要時溫度縮放後存入此配方
        qi = np.concatenate([np.full(sum(k in row for k in g_), j) for j, g_ in enumerate(gk)])  # 每局所屬的題（只算查詢檔中有的對局）
        gi = np.concatenate([[row[k] for k in g_ if k in row] for g_ in gk]).astype(int)  # 每局對應的查詢列
        cand = np.flatnonzero(pfold != val_fold)  # 候選人 = 不在本折的玩家
        question_vecs = np.zeros((n_members, len(labels), 128))  # 各成員的題目向量加總區，先填 0
        for m in range(n_members):  # 逐一成員
            np.add.at(question_vecs[m], qi, query_vecs[m, n_val_queries + gi].astype(np.float64))  # 目標方查詢向量（查詢檔第二段）加總到所屬題目
        question_vecs /= np.maximum(np.linalg.norm(question_vecs, axis=2, keepdims=True), 1e-9)  # 題目平均向量正規化成單位向量
        centred_reading = {}  # 本折讀數的初始值（稍後換成置中後的讀數）
        lr_, smax, ent = reading(question_vecs, [prototypes[m, val_fold - 1][cand].astype(np.float64)  # 對沒看過本折的網路 val_fold 的原型取讀數、最高相似度與熵
                for m in range(n_members)], plab[cand], BE)  # 各成員的候選人原型、候選人標籤與 BE
        centred_reading = lr_ - lr_.mean(0, keepdims=True)  # 每個等級在本折的題目上置中
        val_stats.append(np.stack([game_counts, smax, ent], 1))  # 記下本折每題的局數、最高相似度與熵
        fold_data[val_fold] = (labels, game_counts, pid, recipe_evidence, centred_reading)  # 存下本折的資料
    half = (list(FOLDS[:2]), list(FOLDS[2:]))  # 交叉擬合的兩半折
    fold_position = {v: i for i, v in enumerate(FOLDS)}  # 折號對應到串列中的位置
    picks = None  # 交叉擬合選出的權重，尚未選定
    seed_verdicts = []  # 各組種子的判定結果
    rep = {}  # 報告內容
    fold_labels = [fold_data[v][0] for v in FOLDS]  # 各折的題目標籤
    fold_game_counts = [fold_data[v][1] for v in FOLDS]  # 各折每題的局數
    labels, game_counts, pid = (np.concatenate([fold_data[v][k] for v in FOLDS]) for k in (0, 1, 2))  # 四折合併後的標籤、局數與玩家 id
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
        base_scores, ct75u_scores = {}, {}  # 基礎層與套用 ct75u 規則後的逐題分數，以權重為鍵
        score_folds_over_weights(fold_data, seeds, base_scores, ct75u_scores)  # 累積這組種子各權重的逐題分數
        fold_scores = lambda S, k: np.array([balanced_mean_over_n(s_, yy, nn, sizes=SIZES)  # noqa: E731  各折的類別平衡分數
                for s_, yy, nn in zip(S[k], fold_labels, fold_game_counts)])  # 逐折配對分數、標籤與局數
        fsz = lambda S, k, m: np.array([balanced_mean_over_n(s_, yy, nn, sizes=(m,))  # noqa: E731  各折在單一局數的分數
                for s_, yy, nn in zip(S[k], fold_labels, fold_game_counts)])  # 逐折配對分數、標籤與局數
        if picks is None:  # 只在第一組種子上選權重
            best = lambda fl, m: max(WEIGHT_GRID,  # noqa: E731  在指定折上該局數分數最高的權重
                key=lambda c: fsz(ct75u_scores, c, m)[[fold_position[v] for v in fl]].mean())  # 準則：該權重在這些折、該局數的平均分數
            picks = {**{v: {m: best(half[1], m) for m in SIZES} for v in half[0]},  # 每折用另一半選出的權重（交叉擬合）
                **{v: {m: best(half[0], m) for m in SIZES} for v in half[1]}}  # 後一半的折用前一半選出的權重
            final = {m: best(list(FOLDS), m) for m in SIZES}  # 四折全體選出的權重，供建檔
            print(f"weights by question size picked on folds {half[0]}: { {m: best(half[0], m) for m in SIZES} } | on "  # 印出兩半與四折全體在各局數選到的權重
                f"folds {half[1]}: { {m: best(half[1], m) for m in SIZES} } | on all four: {final}")  # 訊息後半：另一半折與四折全體選到的權重
            for m in SIZES:  # 逐一局數
                print(f"    n={m}: after the ct75u rule, by weight: "  # 各權重相對基準的差
                    + "  ".join(f"{w}: {fsz(ct75u_scores, w, m).mean() - fsz(ct75u_scores, 'base', m).mean():+.4f}"  # 各權重的分數減基準分數
                        for w in WEIGHT_GRID[1:]))  # 走過基準以外的權重
        new = [np.where(fold_data[v][1] == SIZES[0], ct75u_scores[picks[v][SIZES[0]]][fold_position[v]],  # 每題依其局數取交叉擬合權重下的分數
                np.where(fold_data[v][1] == SIZES[1], ct75u_scores[picks[v][SIZES[1]]][fold_position[v]],  # 第二種局數的題取其權重下的分數
                    ct75u_scores[picks[v][SIZES[2]]][fold_position[v]])) for v in FOLDS]  # 其餘取第三種局數的權重；逐折處理
        old = ct75u_scores["base"]  # 比較基準：不併入讀數的 ct75u 規則分數
        dd = paired_diff(np.concatenate(new), np.concatenate(old), labels, pid, game_counts, sizes=SIZES, n=5000)  # 對基準的成對差與信賴區間
        pf = [float(balanced_mean_over_n(a, yy, nn, sizes=SIZES) - balanced_mean_over_n(c, yy, nn, sizes=SIZES))  # 各折的類別平衡分數差
            for a, c, yy, nn in zip(new, old, fold_labels, fold_game_counts)]  # 逐折配對新舊分數、標籤與局數
        good = (dd["ci95"][0] > 0) and (dd["diff"] >= 0.0025) and (sum(e > 0 for e in pf) >= 3)  # M37 判定：區間下界 > 0、差 >= 0.0025、至少三折為正
        seed_verdicts.append(good)  # 收集此組種子的判定
        A_, B_ = np.concatenate(new), np.concatenate(old)  # 合併各折的新舊逐題分數，供分組報告
        print(f"seeds {seeds}: ct75u rule on P' against the ct75u rule on P (cross-fitted picks): {dd['diff']:+.4f} "  # 印出判定結果
            f"[{dd['ci95'][0]:+.4f}, {dd['ci95'][1]:+.4f}]  folds " + " ".join(f"{e:+.4f}" for e in pf)  # 信賴區間與各折差
            + f"  -> {'PASS' if good else 'no'}   (scores {fold_scores(ct75u_scores, 'base').mean():.4f} -> "  # PASS 判定與原本的分數
            f"{np.mean([balanced_mean_over_n(a, yy, nn, sizes=SIZES) for a, yy, nn in zip(new, fold_labels, fold_game_counts)]):.4f}; answers changed {float((A_ != B_).mean()):.3f} of the questions by score)")  # 新的分數與答案改變的題目比例
        print("    by size: "  # 依局數與真實等級的差
            + "  ".join(  # 以兩格空白串接各局數的項目
                f"n={m}: {float(np.mean([balanced_mean_over_n(a, yy, nn, sizes=(m,)) - balanced_mean_over_n(c, yy, nn, sizes=(m,)) for a, c, yy, nn in zip(new, old, fold_labels, fold_game_counts)])):+.4f}"  # 該局數下各折分數差的平均
                for m in SIZES) + " | by true level: "  # 走過各局數，接上依真實等級的標頭
            + "  ".join(f"{LEVELS[c]} {float((A_ - B_)[labels == c].mean()):+.4f}" for c in range(10)), flush=True)  # 各真實等級的平均分數差；立即輸出
        ng_ = pd.read_csv(ROOT / "splits/player_folds.csv",  # 每題玩家在資料集中的局數
            dtype=str).set_index("player_id").n_games.astype(int).reindex(pid.astype(str)).to_numpy()  # 以 player_id 對齊各題玩家後取 n_games
        print("    by the player's number of games in the data set (plain mean of the score difference; all sizes | "  # 依玩家局數分組的差
            "5-game questions): "  # 標題後半：5 局題那一欄
            + "  ".join(  # 以兩格空白串接各組
                f"{nm_}: {float((A_ - B_)[s_].mean()):+.4f} | {float((A_ - B_)[s_ & (game_counts == 5)].mean()):+.4f}"  # 全部題與 5 局題的平均分數差
                for nm_, s_ in (("1-25", ng_ <= 25), ("26-40", (ng_ > 25) & (ng_ <= 40)),  # 玩家局數 1-25 與 26-40 兩組
                    ("41-70", (ng_ > 40) & (ng_ <= 70)), ("71-170", (ng_ > 70) & (ng_ <= 170)), ("171+", ng_ > 170))),  # 玩家局數 41-70、71-170 與 171 以上三組
            flush=True)  # 立即輸出
        rep[f"seeds_{seeds[0]}"] = {**dd, "per_fold": pf, "pass": bool(good)}  # 記錄此組種子的結果
    passed = bool(all(seed_verdicts))  # 兩組種子都過才算通過
    print(f"PRE-REGISTERED (M37 on both seed sets): {'PASS' if passed else 'NO'}")  # 印出預先登記檢定（M37）的結果
    rep.update(passed=passed, final={str(k): v for k, v in final.items()})  # 把是否通過與四折全體的權重記入報告
    (ROOT / "results/r_variants/m123_lookalike_sym.json").write_text(json.dumps(rep, indent=1, default=float))  # 寫出報告 m123_lookalike_sym.json
    if not (passed or args.build):  # 沒通過且沒要求建檔
        return  # 到此結束
    # ---------------------------------------------------------------- 測試端
    pr = pd.read_csv(ROOT / "submission_rank_ct9_proba.csv", dtype={"question_id": str})  # 讀入測試端的基礎機率（ct9）
    qids = pr.question_id.to_numpy()  # 測試題的題號
    ct9_proba = pr[[f"p_{lv}" for lv in LEVELS]].to_numpy(float)  # ct9 的十級機率矩陣
    lev = np.array(LEVELS)  # 等級索引轉等級名稱用的陣列
    level_to_index = np.vectorize(b.RANK.get)  # 等級名稱轉等級索引的向量化函式
    sub = lambda k: pd.read_csv(ROOT / f"submission_rank_{k}.csv",  # noqa: E731  依題號讀取某個提交檔的答案
        dtype=str).set_index("question_id").pred_rank.reindex(qids).to_numpy()  # 以 question_id 對齊 qids 後取 pred_rank
    c9, c28, c44, c75u = (sub(k) for k in ("ct9", "ct28", "ct44", "ct75u"))  # 歷次提交檔 ct9、ct28、ct44、ct75u 的答案
    locked = c28 != c9  # ct28 的推移鎖定：與 ct9 不同的題
    l28 = level_to_index(c28)  # ct28 答案的等級索引，鎖定題沿用
    tqid = test_outputs["5e"]["qid"].astype(str)  # 測試端每局所屬的題
    nq_t = pd.Series(tqid).value_counts().reindex(qids).to_numpy()  # 每題的局數
    Tq = np.array([b.TN[int(m)] for m in nq_t])[:, None]  # 依每題局數的溫度
    pub = np.char.startswith(qids.astype(str), "pub_")  # Public 題的標記
    compose = build_test_evidence_composer(test_outputs, val_outputs, qids, Tq, l28, locked)  # 算好測試端證據，取得合併函式
    d44_0, fin_0 = compose(ct9_proba)  # 權重 0（原始 ct9 機率）下組出 ct44 與 ct75u 的答案
    assert (lev[d44_0] == c44).all(), int((lev[d44_0] != c44).sum())  # 必須逐題重現 ct44，否則回報不同的題數
    assert (lev[fin_0] == c75u).all(), int((lev[fin_0] != c75u).sum())  # 必須逐題重現 ct75u，否則回報不同的題數
    print("checks: with weight 0 the builder reproduces the files ct44 and ct75u")  # 回報重現檢查通過
    ti = np.flatnonzero(queries["qtest"] >= 0)  # 查詢檔中屬於測試端的查詢列
    tgt = ti[queries["side"][ti] == 0]  # 其中的目標方查詢
    tgt = tgt[np.argsort(queries["qtest"][tgt])]  # 依測試對局的順序排序
    assert len(tgt) == len(tqid) == 10000  # 確認目標方查詢與測試對局同為 10000 局
    qpos = {x: i for i, x in enumerate(qids)}  # 題號對應到題目位置
    gq = np.array([qpos[x] for x in tqid])  # 每局所屬的題
    question_vecs = np.zeros((n_members, 800, 128))  # 測試端 800 題的題目向量加總區，先填 0
    for m in range(n_members):  # 逐一成員
        np.add.at(question_vecs[m], gq, query_vecs[m, tgt].astype(np.float64))  # 加總到所屬題目
    question_vecs /= np.maximum(np.linalg.norm(question_vecs, axis=2, keepdims=True), 1e-9)  # 題目平均向量正規化成單位向量
    own = float(((query_vecs[0, tgt].astype(np.float64) @ question_vecs[0].T).argmax(1) == gq).mean())  # 每局向量最接近自己題目平均向量的比例（對齊檢查）
    print(f"alignment check (same member): a test game's target-side vector is closest to its own question's mean "  # 印出對齊檢查的比例
        f"vector in {own:.3f} of the games")  # 訊息後半：符合的對局比例
    assert own > 0.5, "test games and questions are not aligned"  # 比例不到一半表示對局與題目沒對齊，中止
    lr, smax20, ent20 = reading(question_vecs,  # 對看過全部玩家的網路 -1 的原型取讀數、最高相似度與熵
        [prototypes[m, 4].astype(np.float64) for m in range(n_members)], plab, BE)  # 各成員的全玩家原型、玩家標籤與 BE
    lr = lr - lr.mean(0, keepdims=True)  # 每個等級在測試題上置中
    wq = np.array([{5: final[5], 10: final[10], 15: (final[10] + final[20]) / 2, 20: final[20]}[int(m)] for m in nq_t])  # 每題的權重（15 局取 10 與 20 的平均）
    vs = np.concatenate(val_stats)  # 合併各折的驗證端讀數統計，供與測試端比較
    print("the reading on test against validation (sharpness 20), by question size: mean top similarity | mean entropy "  # 測試端與驗證端讀數比較的標題
        "of the level distribution")  # 標題後半：等級分布的熵
    for m in (5, 10, 15, 20):  # 逐一局數
        s_t = nq_t == m  # 測試端此局數的題
        s_v = vs[:, 0] == m  # 驗證端此局數的題
        print(f"    n={m}: test {smax20[s_t].mean():.3f} | {ent20[s_t].mean():.3f}"  # 印出兩端的平均最高相似度與平均熵
            + (f"   validation {vs[s_v, 1].mean():.3f} | {vs[s_v, 2].mean():.3f}"  # 驗證端的平均最高相似度與平均熵
                if s_v.any() else "   (no validation questions of this size)"))  # 驗證端沒有這種局數的題時改印說明
    d44_1, fin_1 = compose(pooled(ct9_proba, lr, wq))  # 在 P9' 上重建 ct75u 組合
    fin = lev[fin_1]  # 最終答案轉回等級名稱
    for nm, o in (("ct75u", c75u), ("ct44", c44), ("ct28", c28)):  # 與先前幾個檔比較
        ch = fin != o  # 與該檔答案不同的題
        jj = np.abs(level_to_index(fin) - level_to_index(o))  # 兩邊答案相差的級數
        print(f"{NAME} vs {nm}: {int(ch.sum())} differ (Public {int((ch & pub).sum())}, Private "  # 印出不同題數（分 Public、Private）與差幾級
            f"{int((ch & ~pub).sum())}); one level {int((jj == 1).sum())}, two or more {int((jj >= 2).sum())}")  # 訊息後半：Private 題數、差一級與差兩級以上
    print("predicted levels, ct75u -> " + NAME + ": "  # 各等級答案數的變化
        + "  ".join(f"{lv} {int((c75u == lv).sum())}->{int((fin == lv).sum())}" for lv in LEVELS))  # 各等級在 ct75u 與新檔的答案數
    submission_path = ROOT / f"submission_rank_{NAME}.csv"  # 候選提交檔路徑
    if submission_path.exists():  # 不覆寫既有檔案
        sys.exit(f"{submission_path.name} exists already: nothing overwritten")  # 中止
    with open(submission_path, "w", newline="") as fh:  # 寫出提交檔
        wr = csv.writer(fh, lineterminator="\n")  # 以 LF 換行的 CSV 寫入器
        wr.writerow(["question_id", "pred_rank"])  # 寫入標頭
        wr.writerows(zip(qids, fin))  # 寫入每題答案
    raw = submission_path.read_bytes()  # 讀回提交檔的位元組
    md5 = hashlib.md5(raw).hexdigest()[:12]  # 計算 md5（取前 12 碼）
    (ROOT / "upload_next" / submission_path.name).write_bytes(raw)  # 複製到待上傳資料夾
    print(f"{submission_path.name} written, md5 {md5}; weights by size = {final} (15 games: the mean of 10 and 20); "  # 回報檔名、md5、各局數的權重與是否通過登記的檢定
        f"passed the registered test: {passed}")  # 訊息後半：是否通過登記的檢定


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
