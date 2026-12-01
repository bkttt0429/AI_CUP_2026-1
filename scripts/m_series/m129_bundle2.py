#!/usr/bin/env python
"""Section 4M M129 (2026-11-14): one bundle test of two small, independent gains (design doc M129).

  A  the banding statistic of the opponent anchors: 0 = first minus second (current); 1 = m15 (first minus the mean of the 2nd-5th
     fused score) for recipe v5 only (M126); 2 = m15 for the five recipes v3, v5, s2, s3c, s3 (identifier files m84_<id>~m15_*.npz
     of scripts/m_series/m127_conf_family.py; the test-side density ratio of every m15 identifier computed as in m105_voters.py).
  B  the look-alike reading of M123 (mean target-side identity vector of the question, var_S4e, against the prototypes of the seen
     players; balanced level weights, sharpness 20, centred per level), pooled into the base probabilities with a weight per
     question size from {0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0}.
Protocol (M86's): on folds {1, 2} the best (A, three weights) by the class-balanced score after the ct75u composition (seeds 0-2)
is chosen and scored on folds {3, 4}, and the other way round; seeds 6-8 use the same choices. Registered: the cross-fitted
choice against "all off" (= the ct75u rule) - CI lower bound > 0, >= 3 of 4 folds positive, difference >= 0.0025, on both seed
sets. On a pass the choice made on all four folds is built as --name (ct28's 38 locked answers untouched; with everything off the
builder must reproduce ct44 and ct75u question by question; the file is never overwritten).

  python -I scripts/m_series/m129_bundle2.py [--name ct104]
"""
import argparse  # 解析命令列參數
import csv  # 寫出提交檔
import hashlib  # 計算提交檔的 md5
import json  # 讀寫報告與先前的選擇
import sys  # 調整模組搜尋路徑與錯誤結束
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算
import pandas as pd  # 讀取提交檔與分折表

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同資料夾的實驗模組可被匯入
import m103_stability as m3  # noqa: E402  匯入前須先設定 sys.path；每局證據與配方設定（M103）
import m105_voters as voters_m105  # noqa: E402  測試端密度比（M105）
import m110_fusion as mf  # noqa: E402  ct75u 規則（M110）
import m123_lookalike_sym as la  # noqa: E402  使用其 reading、pooled、VAR、BE
from aicup.metric import LEVELS  # noqa: E402  10 個等級名稱
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  類別平衡分數與成對比較

b, s2, mb, ES, FOLDS, REC, SM = m3.b, m3.s2, m3.mb, m3.ES, m3.FOLDS, m3.REC, m3.SM  # 沿用 m103 的模組、配方與計分矩陣
CACHE = ROOT / "results/m84_cache"  # 配對器快取資料夾
FIVE = ("v3", "v5", "s2", "s3c", "s3")  # 五個投票配方
WEIGHT_GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)  # B 的權重網格
SWITCH_A_VALUES = (0, 1, 2)  # A 的三個水準
STAT = "m15"  # 分帶統計量


def add_bundle_arguments(ap):  # 註冊打包檢定的命令列參數
    """main 的參數定義段：把候選檔名稱、不套用的改動種類、沿用既有選擇的報告與報告檔名等參數加到解析器，沒有回傳值。"""
    ap.add_argument("--name", default="ct104")  # --name：候選檔名稱
    ap.add_argument("--drop", nargs="*", default=[], help="M129b: kinds of changes that are not applied, OLD>NEW with "  # M129b：不套用的改動種類
        "level names, NEW may be * (e.g. 'A>*' '5D>6D'); the ct75u answer stays")  # 說明後半：NEW 可用 * 與 ct75u 答案保留
    ap.add_argument("--picks-from", default=None,  # M129b：沿用既有報告的選擇
        help="M129b: reuse the cross-fitted choices of this m129 JSON instead of choosing again")  # 說明文字：重用該 m129 JSON 的交叉擬合選擇
    ap.add_argument("--json", default="m129_bundle2.json")  # --json：報告檔名


def swap_recipes_to_stat_ident(scale, rec):  # 把投票配方換成統計量版識別器
    """main 的配方表段：把五個投票配方換成 m15 統計量版識別器與其密度比，A=2 五個都換、A=1 只換參考配方 v5，直接寫入 rec，沒有回傳值。"""
    for k in FIVE:  # 五個投票配方
        idn, enc, use_cond_table, temp, pi0, bmin, _ = REC[k]  # 取出此配方原本的設定
        new = (f"{idn}~{STAT}", enc, use_cond_table, temp, pi0, bmin, scale[idn])  # 換成 m15 識別器與其密度比
        rec[2][k] = new  # A=2 五個都換
        if k == "v5":  # 參考配方
            rec[1][k] = new  # A=1 只換 v5


def score_folds_over_switch_grid(fold_inputs, seeds, grid_scores, keep_old):  # 計算各折在開關組合下的分數
    """main 中每組種子的計分段：逐一驗證折對開關 A 與讀數權重的每個組合套用 ct75u 規則，撤銷被排除的改動後把逐題分數累積到 grid_scores，沒有回傳值。"""
    for fold in FOLDS:  # 逐一驗證折
        yv, nv, _, recipe_evidence, RD = fold_inputs[fold]  # 取出本折的標籤、局數、各水準的證據與讀數
        base_proba = np.mean([np.load(ES / f"val{fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 標準成員的基礎機率（這組種子的平均）
                for arm in s2.STD for s in seeds], axis=0)  # 走遍標準成員與這組種子後取平均
        _, du0 = mf.rule75u(base_proba, recipe_evidence[0])  # 全部關閉時的 ct75u 決策（撤銷改動時的基準）
        for switch_a in SWITCH_A_VALUES:  # 開關 A
            for w in WEIGHT_GRID:  # 開關 B 的權重
                _, du = mf.rule75u(base_proba if w == 0 else la.pooled(base_proba, RD, w),  # 套用組合：w 為 0 時不併入讀數，證據依 A 的水準
                    recipe_evidence[switch_a])  # 第二個引數：開關 A 對應的配方證據
                grid_scores.setdefault((switch_a, w), []).append(SM[keep_old(du, du0), yv])  # 撤銷被排除的改動後記錄逐題分數


def main():  # 命令列進入點
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 說明取模組說明的第一行
    add_bundle_arguments(ap)  # 定義命令列參數
    args = ap.parse_args()  # 解析命令列參數
    drops = [(LEVELS.index(x.split(">")[0]), None if x.split(">")[1] == "*" else LEVELS.index(x.split(">")[1]))  # OLD>NEW 轉成等級索引（NEW 為 * 時是 None）
        for x in args.drop]  # 逐一處理 --drop 給的每個項目

    def keep_old(d_new, d_old):  # 撤銷被排除種類的改動
        """The decisions with the dropped kinds of changes undone."""
        d = d_new.copy()  # 從新決策出發
        for o, w_ in drops:  # 逐一排除的種類
            m = (d_old == o) & (d_new != d_old) if w_ is None else (d_old == o) & (d_new == w_)  # 原答案為 o 且被改動（或改成 w_）的題
            d[m] = d_old[m]  # 恢復舊答案
        return d  # 回傳決策
    ids = [REC[k][0] for k in FIVE]  # 五個投票配方所用的識別器
    val_outputs, test_outputs, key_pid, used = b.sources(["5e", *ids, *[f"{x}~{STAT}" for x in ids]])  # 讀入這些識別器與其 m15 版本的輸出
    missing = [f"{x}~{STAT}" for x in ids if f"{x}~{STAT}" not in used]  # 找出缺少的 m15 識別器檔
    if missing:  # 缺少 m15 識別器檔
        sys.exit(f"identifier files missing: {missing}")  # 中止並列出缺少的檔
    fold_questions = {v: m3.load_fold(v) for v in FOLDS}  # 各驗證折的題目資料
    dec = {}  # 基礎決策，以玩家 id 為鍵
    for fold in FOLDS:  # 驗證端的基礎決策（密度比用）
        labels, game_counts, pid, q_ = fold_questions[fold]  # 本折的標籤、局數、玩家 id 與題目表
        base_proba = np.mean([np.load(ES / f"val{fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 標準成員在種子 0-2 上的平均機率
                for arm in s2.STD for s in (0, 1, 2)], axis=0)  # 走遍標準成員與種子 0-2 後取平均
        dec.update({p_: d_ for p_, n_, d_ in zip(pid, game_counts, np.asarray(b.decide(base_proba), int)) if n_ == 20})  # 每位玩家 20 局題的基礎決策
    ct9s = pd.read_csv(ROOT / "submission_rank_ct9.csv", dtype=str).set_index("question_id").pred_rank.map(b.RANK)  # ct9 的答案（轉成等級索引）
    nominal = np.diff(np.concatenate([[0.0], s2.QS, [1.0]]))  # 各帶的名目占比
    scale = {x: round(voters_m105.density_ratio(val_outputs[f"{x}~{STAT}"],  # 各 m15 識別器的測試端密度比（算法同 M105）
                test_outputs[f"{x}~{STAT}"], key_pid, dec, ct9s, nominal), 3) for x in ids}  # 測試端輸出與其餘參數，四捨五入到三位
    print("test-side density ratio of the m15 identifiers: "  # 與 m12 版本的記錄值並列
        + ", ".join(f"{x} {scale[x]:.3f} (m12: {REC[k][6]})" for k, x in zip(FIVE, ids)), flush=True)  # 各識別器的密度比與 m12 記錄值
    rec = {0: dict(REC), 1: dict(REC), 2: dict(REC)}  # 開關 A 的三個水準各一份配方表
    swap_recipes_to_stat_ident(scale, rec)  # 填好開關 A 各水準的配方表
    z = val_outputs["5e"]  # 以 5e 識別器的驗證輸出當對局順序的基準
    row = {k: i for i, k in enumerate(z["key"])}  # 對局鍵對應到查詢列號
    queries = np.load(CACHE / "queries.npz")  # 讀入配對器快取的查詢檔
    num_val_queries = int(queries["Q"])  # 驗證端的對局（查詢）數
    assert np.array_equal(queries["qkey"][:num_val_queries].astype(str), z["key"])  # 查詢檔與識別器的對局順序必須一致
    players = queries["players"].astype(str)  # B 的材料：訓練玩家（候選人）的 id
    plab = queries["plab"]  # 訓練玩家的等級標籤
    pfold = pd.read_csv(ROOT / "splits/player_folds.csv",  # 訓練玩家所屬的折，依候選人順序排列
        dtype=str).set_index("player_id").fold.astype(int).reindex(players).to_numpy()  # 以玩家編號取折號並對齊 players
    v_ = np.load(CACHE / f"var_{la.VAR}.npz")  # 讀入 var_S4e 的向量檔
    query_vecs, prototypes = v_["qvec"], v_["protos"]  # var_S4e 的查詢向量與原型
    num_networks = query_vecs.shape[0]  # 向量的成員（網路）數
    fold_inputs = {}  # 各折資料
    for fold in FOLDS:  # 逐一驗證折
        labels, game_counts, pid, qd = fold_questions[fold]  # 本折的題目：標籤、每題局數、玩家 id 與題目表
        labels, game_counts, pid = np.asarray(labels), np.asarray(game_counts), np.asarray(pid)  # 轉成陣列以便用遮罩與索引
        game_keys = list(qd["game_keys"])  # 每題的對局鍵
        cooling_factors = np.array([b.TN[int(m)] for m in game_counts])[:, None]  # 依局數的溫度，排成直行供逐題相乘
        recipe_evidence = {}  # 各 A 水準下各配方的每題證據
        cache = {}  # 快取：相同設定的證據只算一次
        for switch_a in SWITCH_A_VALUES:  # 開關 A 的三個水準
            recipe_evidence[switch_a] = {}  # 此水準各配方的證據
            for name, spec in rec[switch_a].items():  # 逐一配方
                if spec not in cache:  # 尚未算過的設定
                    idn, enc, use_cond_table, temp, pi0, bmin, sc = spec  # 取出此配方的設定
                    ev = m3.evidence(val_outputs[idn], fold, use_cond_table, pi0, bmin, sc)  # 主識別器的每局證據
                    ee = m3.evidence(val_outputs["enc"], fold, 0, pi0, bmin, m3.R_ENC) if enc else {}  # 編碼器的每局證據（配方選用時才算）
                    L = np.stack([sum((ev.get(k, m3.Z10) + b.U_ENC * ee.get(k, m3.Z10) for k in g_), m3.Z10)  # 每題總證據：各局主識別器加上加權的編碼器證據
                            for g_ in game_keys])  # 逐題走遍它的各局鍵
                    cache[spec] = L * cooling_factors if temp else L  # 必要時溫度縮放後放入快取
                recipe_evidence[switch_a][name] = cache[spec]  # 取用快取的證據
        qi = np.concatenate([np.full(sum(k in row for k in g_), j) for j, g_ in enumerate(game_keys)])  # 每局所屬的題（只算查詢檔中有的對局）
        gi = np.concatenate([[row[k] for k in g_ if k in row] for g_ in game_keys]).astype(int)  # 每局對應的查詢列
        cand = np.flatnonzero(pfold != fold)  # 候選人 = 不在本折的玩家
        question_vecs = np.zeros((num_networks, len(labels), 128))  # 各成員的題目向量加總區，先填 0
        for net_index in range(num_networks):  # 逐一成員
            np.add.at(question_vecs[net_index], qi, query_vecs[net_index, num_val_queries + gi].astype(np.float64))  # 目標方查詢向量加總到所屬題目
        question_vecs /= np.maximum(np.linalg.norm(question_vecs, axis=2, keepdims=True), 1e-9)  # 正規化成單位向量
        lr_, _, _ = la.reading(question_vecs, [prototypes[m, fold - 1][cand].astype(np.float64)  # B：長得像的人讀數（對沒看過本折的網路的原型）
                for m in range(num_networks)], plab[cand], la.BE)  # 走遍各網路，附候選人標籤與 BE 參數
        fold_inputs[fold] = (labels, game_counts, pid, recipe_evidence, lr_ - lr_.mean(0, keepdims=True))  # 存下本折資料，讀數每個等級在本折置中
    half = (list(FOLDS[:2]), list(FOLDS[2:]))  # 交叉擬合的兩半折
    fold_position = {v: i for i, v in enumerate(FOLDS)}  # 折號對應到串列中的位置
    picks = None  # 交叉擬合的選擇，尚未選定
    seed_verdicts = []  # 各組種子的判定結果
    rep = {"density_ratio": scale}  # 報告內容，先記入各 m15 識別器的密度比
    fold_labels = [fold_inputs[v][0] for v in FOLDS]  # 各折的題目標籤
    fold_game_counts = [fold_inputs[v][1] for v in FOLDS]  # 各折每題的局數
    labels, game_counts, pid = (np.concatenate([fold_inputs[v][k] for v in FOLDS]) for k in (0, 1, 2))  # 四折合併後的標籤、局數與玩家 id
    ng_ = pd.read_csv(ROOT / "splits/player_folds.csv",  # 每題玩家在資料集中的局數
        dtype=str).set_index("player_id").n_games.astype(int).reindex(pid.astype(str)).to_numpy()  # 以玩家編號取局數並對齊各題的 pid
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
        grid_scores = {}  # 套用 ct75u 組合後的逐題分數，以 (switch_a, w) 為鍵
        score_folds_over_switch_grid(fold_inputs, seeds, grid_scores, keep_old)  # 累積這組種子各組合的逐題分數
        fsz = lambda k, m: np.array([balanced_mean_over_n(s_, yy, nn, sizes=(m,))  # noqa: E731  各折在單一局數的分數
                for s_, yy, nn in zip(grid_scores[k], fold_labels, fold_game_counts)])  # 逐折配對得分、標籤與局數
        fold_scores_of = lambda k: np.array([balanced_mean_over_n(s_, yy, nn, sizes=SIZES)  # noqa: E731  各折的類別平衡分數
                for s_, yy, nn in zip(grid_scores[k], fold_labels, fold_game_counts)])  # 逐折配對得分、標籤與局數

        def assemble(choice):  # 依選擇組出各折的逐題分數
            """Per fold the scores of the choice {fold: (A, {size: weight})}."""
            out = []  # 各折結果
            for v in FOLDS:  # 逐一折
                A, wm = choice[v]  # 此折選到的 A 與各局數的權重
                x = np.zeros(len(fold_inputs[v][0]))  # 此折的逐題分數，先填 0
                for m in SIZES:  # 逐一局數
                    s_ = fold_inputs[v][1] == m  # 該局數的題目
                    x[s_] = grid_scores[(A, wm[m])][fold_position[v]][s_]  # 這些題目用對應權重的分數
                out.append(x)  # 存下此折
            return out  # 回傳各折的逐題分數
        if picks is None:  # 只在第一組種子上選擇
            def best(selection_folds):  # 在指定折上選出最好的 (A, 各局數權重)
                idx = [fold_position[v] for v in selection_folds]  # 指定折在串列中的位置
                cands = []  # 候選組合（平均分數, A, 各局數權重）
                for A in SWITCH_A_VALUES:  # 逐一 A
                    wm = {m: max(WEIGHT_GRID, key=lambda c: fsz((A, c), m)[idx].mean()) for m in SIZES}  # 各局數各自挑最好的權重
                    cands.append((float(np.mean([fsz((A, wm[m]), m)[idx].mean() for m in SIZES])), A, wm))  # 記下此 A 的平均分數與所選權重
                return max(cands, key=lambda c: c[0])[1:]  # 回傳分數最高的 (A, 權重)
            picks = {**{v: best(half[1]) for v in half[0]}, **{v: best(half[0]) for v in half[1]}}  # 每折用另一半選出的組合（交叉擬合）
            final = best(list(FOLDS))  # 四折全體的選擇供建檔
            if args.picks_from:  # M129b：沿用登記那次執行的選擇，不重新挑選
                pj = json.load(open(ROOT / "results/r_variants" / args.picks_from))["picks"]  # 讀入先前報告中的選擇
                conv = lambda x: (int(x[0]), {int(k): float(v) for k, v in x[1].items()})  # noqa: E731  把 JSON 的 (A, 權重) 轉回數值型別
                picks = {**{v: conv(pj["second_half"]) for v in half[0]},  # 以先前的選擇取代：每折用另一半當時選出的組合
                    **{v: conv(pj["first_half"]) for v in half[1]}}  # 後半各折改用前半選出的組合
                final = conv(pj["all_folds"])  # 四折全體的選擇也換成先前的
                print(f"choices taken from {args.picks_from}; kinds of changes not applied: {args.drop}")  # 回報選擇的來源與不套用的改動種類
            print(f"chosen on folds {half[0]}: A={best(half[0])[0]}, weights {best(half[0])[1]} | on folds {half[1]}: "  # 印出各半與全體的選擇
                f"A={best(half[1])[0]}, weights {best(half[1])[1]} | on all four: A={final[0]}, weights {final[1]}")  # 訊息後半：後半折與四折的選擇
            print("  class-balanced score after the ct75u composition, difference to all off (seeds 0-2, mean of the "  # 表頭
                "four folds):")  # 表頭結尾：四折平均
            for switch_a in SWITCH_A_VALUES:  # 逐一 A
                print(f"    A={switch_a}: " + "  ".join(  # 各權重相對全部關閉的差
                        f"w={w}: {fold_scores_of((switch_a, w)).mean() - fold_scores_of((0, 0.0)).mean():+.4f}"  # 該權重的四折平均減全部關閉的平均
                        for w in WEIGHT_GRID))  # 走遍權重格點
            rep["picks"] = {"first_half": [best(half[0])[0], {str(k): v for k, v in best(half[0])[1].items()}],  # 記錄選擇（可供 --picks-from 重用）
                "second_half": [best(half[1])[0], {str(k): v for k, v in best(half[1])[1].items()}],  # 後半折選出的 A 與權重
                "all_folds": [final[0], {str(k): v for k, v in final[1].items()}]}  # 四折一起選出的 A 與權重
        new, old = assemble(picks), grid_scores[(0, 0.0)]  # 交叉擬合組合的各折分數，與全部關閉（ct75u 規則）的分數
        A_, B_ = np.concatenate(new), np.concatenate(old)  # 合併各折的新舊逐題分數
        dd = paired_diff(A_, B_, labels, pid, game_counts, sizes=SIZES, n=5000)  # 交叉擬合的組合對全部關閉的成對差
        pf = [float(balanced_mean_over_n(a, yy, nn, sizes=SIZES) - balanced_mean_over_n(c, yy, nn, sizes=SIZES))  # 各折的類別平衡分數差
            for a, c, yy, nn in zip(new, old, fold_labels, fold_game_counts)]  # 逐折配對新舊得分、標籤與局數
        good = (dd["ci95"][0] > 0) and (dd["diff"] >= 0.0025) and (sum(e > 0 for e in pf) >= 3)  # M37 判定：區間下界 > 0、差 >= 0.0025、至少三折為正
        seed_verdicts.append(good)  # 收集此組種子的判定
        print(f"seeds {seeds}: cross-fitted bundle against the ct75u rule: {dd['diff']:+.4f} [{dd['ci95'][0]:+.4f}, "  # 印出判定結果
            f"{dd['ci95'][1]:+.4f}]  folds " + " ".join(f"{e:+.4f}" for e in pf) + "  by n "  # 信賴區間上界、各折的差與局數標題
            + " ".join(f"{m}: {v:+.4f}" for m, v in dd["by_n"].items())  # 各題目局數的差
            + f"  changed {float((A_ != B_).mean()):.3f} -> {'PASS' if good else 'no'}")  # 改動比例與是否通過
        print("    single switches at the all-folds choice (not cross-fitted, report): "  # 只報告：四折選擇下單開 A、單開 B、兩者都開
            + "  ".join(  # 以兩個空格串接三種開關的結果
                f"{nm}: {float(np.mean([balanced_mean_over_n(a, yy, nn, sizes=SIZES) for a, yy, nn in zip(assemble({v: ch for v in FOLDS}), fold_labels, fold_game_counts)]) - fold_scores_of((0, 0.0)).mean()):+.4f}"  # 該開關組合的四折平均減全部關閉的平均
                for nm, ch in (("A only", (final[0], {m: 0.0 for m in SIZES})),  # 三種組合之一：只開 A（權重全為 0）
                    ("B only", (0, final[1])), ("both", final))))  # 其餘兩種：只開 B、兩者都開
        print("    by true level: " + "  ".join(f"{LEVELS[c]} {float((A_ - B_)[labels == c].mean()):+.4f}"  # 依真實等級與玩家局數的差
                for c in range(10)) + " | players by games in the data set: "  # 走遍十個等級，再接玩家局數分組的標題
            + "  ".join(f"{nm_}: {float((A_ - B_)[s_].mean()):+.4f}"  # 各局數分組的平均差
                for nm_, s_ in (("1-40", ng_ <= 40), ("41-170", (ng_ > 40) & (ng_ <= 170)), ("171+", ng_ > 170))),  # 三個分組：1-40、41-170、171 局以上
            flush=True)  # 立即送出輸出
        rep[f"seeds_{seeds[0]}"] = {**dd, "per_fold": pf, "pass": bool(good)}  # 記錄此組種子的結果
    passed = bool(all(seed_verdicts))  # 兩組種子都過才算通過
    print(f"PRE-REGISTERED (M37 on both seed sets): {'PASS' if passed else 'NO'}")  # 印出預先登記檢定（M37）的結果
    rep["passed"] = passed  # 把是否通過記入報告
    rep["drop"] = args.drop  # 記下不套用的改動種類
    (ROOT / "results/r_variants" / args.json).write_text(json.dumps(rep, indent=1, default=float))  # 寫出報告
    if not passed:  # 未通過登記的檢定
        print("no file: the registered test did not pass")  # 說明未通過登記的檢定，所以沒有檔案
        return  # 不建檔，到此結束
    # ---------------------------------------------------------------- 測試端（m123 的建檔程式，投票配方的證據依開關 A 而定）
    A_fin, w_fin = final  # 四折全體選出的 A 與權重
    pr = pd.read_csv(ROOT / "submission_rank_ct9_proba.csv", dtype={"question_id": str})  # 讀入測試端的基礎機率（ct9）
    qids = pr.question_id.to_numpy()  # 測試題的題號
    ct9_proba = pr[[f"p_{lv}" for lv in LEVELS]].to_numpy(float)  # ct9 的十級機率矩陣
    lev = np.array(LEVELS)  # 等級索引轉等級名稱用的陣列
    to_level_index = np.vectorize(b.RANK.get)  # 等級名稱轉等級索引的向量化函式
    sub = lambda k: pd.read_csv(ROOT / f"submission_rank_{k}.csv",  # noqa: E731  依題號讀取某個提交檔的答案
        dtype=str).set_index("question_id").pred_rank.reindex(qids).to_numpy()  # 以題號為索引取預測等級並對齊 qids
    ct9_answers, c28, c44, c75u = (sub(k) for k in ("ct9", "ct28", "ct44", "ct75u"))  # 歷次提交檔 ct9、ct28、ct44、ct75u 的答案
    locked = c28 != ct9_answers  # ct28 的推移鎖定：與 ct9 不同的題
    l28 = to_level_index(c28)  # ct28 答案的等級索引，鎖定題沿用
    tqid = test_outputs["5e"]["qid"].astype(str)  # 測試端每局所屬的題
    nq_t = pd.Series(tqid).value_counts().reindex(qids).to_numpy()  # 每題的局數
    Tq = np.array([b.TN[int(m)] for m in nq_t])[:, None]  # 依每題局數的溫度
    pub = np.char.startswith(qids.astype(str), "pub_")  # Public 題的標記
    Leq = pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, "enc", 0, 1, m3.R_ENC, 1)).groupby(  # 編碼器的測試證據（每題加總）
        test_outputs["enc"]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 依題號加總，沒有證據的題補 0

    def evidence_of(switch_a):  # 開關 A 水準下各配方的測試端證據
        LQ = {}  # 各配方的每題證據
        for name in ("v44",) + FIVE:  # ct44 配方與五個投票配方
            idn, enc, cc, temp, pi0, bmin, sc = rec[switch_a][name]  # 取出 A 水準下此配方的設定
            Lq = pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, idn, cc, pi0, sc, bmin)).groupby(  # 主識別器的每題證據（各局加總）
                test_outputs[idn]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 依題號加總，沒有證據的題補 0
            LQ[name] = ((Lq + b.U_ENC * Leq) if enc else Lq) * (Tq if temp else 1.0)  # 依配方加入編碼器並溫度縮放
        return LQ  # 回傳各配方的證據

    def compose(base_proba, evidence_by_source):  # 組出 ct44 與 ct75u 的答案
        return mf.compose_rules(base_proba, evidence_by_source, l28, locked)  # 本體在 m110_fusion.py 的 compose_rules（重複函式合併後的共用版本）
    d44_0, fin_0 = compose(ct9_proba, evidence_of(0))  # 全部關閉時組出 ct44 與 ct75u 的答案
    assert (lev[d44_0] == c44).all(), int((lev[d44_0] != c44).sum())  # 必須逐題重現 ct44，否則回報不同的題數
    assert (lev[fin_0] == c75u).all(), int((lev[fin_0] != c75u).sum())  # 必須逐題重現 ct75u，否則回報不同的題數
    print("checks: with every switch off the builder reproduces the files ct44 and ct75u")  # 回報重現檢查通過
    ti = np.flatnonzero(queries["qtest"] >= 0)  # 查詢檔中屬於測試端的查詢列
    tgt = ti[queries["side"][ti] == 0]  # 其中的目標方查詢
    tgt = tgt[np.argsort(queries["qtest"][tgt])]  # 依測試對局的順序排序
    assert len(tgt) == len(tqid) == 10000  # 確認目標方查詢與測試對局同為 10000 局
    qpos = {x: i for i, x in enumerate(qids)}  # 題號對應到題目位置
    gq = np.array([qpos[x] for x in tqid])  # 每局所屬的題
    question_vecs = np.zeros((num_networks, 800, 128))  # 測試端 800 題的題目向量加總區，先填 0
    for net_index in range(num_networks):  # 逐一成員
        np.add.at(question_vecs[net_index], gq, query_vecs[net_index, tgt].astype(np.float64))  # 加總到所屬題目
    question_vecs /= np.maximum(np.linalg.norm(question_vecs, axis=2, keepdims=True), 1e-9)  # 題目平均向量正規化成單位向量
    own = float(((query_vecs[0, tgt].astype(np.float64) @ question_vecs[0].T).argmax(1) == gq).mean())  # 每局向量最接近自己題目平均向量的比例（對齊檢查）
    assert own > 0.5, "test games and questions are not aligned"  # 比例不到一半表示對局與題目沒對齊，中止
    lr, _, _ = la.reading(question_vecs,  # 對看過全部玩家的網路 -1 的原型取讀數
        [prototypes[m, 4].astype(np.float64) for m in range(num_networks)], plab, la.BE)  # 各網路第 4 組原型、玩家標籤與 BE 參數
    lr = lr - lr.mean(0, keepdims=True)  # 每個等級在測試題上置中
    wq = np.array([{5: w_fin[5], 10: w_fin[10], 15: (w_fin[10] + w_fin[20]) / 2, 20: w_fin[20]}[int(m)] for m in nq_t])  # 每題的權重（15 局取 10 與 20 的平均）
    P9n = la.pooled(ct9_proba, lr, wq) if any(w_fin.values()) else ct9_proba  # 有非零權重時把讀數併入 ct9 機率，否則沿用 ct9
    _, fin_1 = compose(P9n, evidence_of(A_fin))  # 套用選到的 A 水準，組出新的答案
    n_before = int((lev[fin_1] != c75u).sum())  # 撤銷改動前與 ct75u 不同的題數
    fin_1 = keep_old(fin_1, fin_0)  # 撤銷被排除種類的改動（恢復全部關閉時的答案）
    fin = lev[fin_1]  # 最終答案轉回等級名稱
    assert (fin[locked] == c28[locked]).all()  # 鎖定題不可變：必須仍是 ct28 的答案
    if drops:  # 有排除的改動種類時
        print(f"kinds of changes not applied {args.drop}: {n_before} -> {int((fin != c75u).sum())} questions differ "  # 回報排除前後與 ct75u 不同的題數
            f"from ct75u")  # 訊息結尾：比較對象是 ct75u
    Lm = evidence_of(A_fin)["v5"]  # 所選 A 水準下 v5 配方的證據
    post = P9n * np.exp(Lm - Lm.max(1, keepdims=True))  # 組合後的 v5 後驗：併入讀數的機率乘上證據
    post /= post.sum(1, keepdims=True)  # 組合後的後驗正規化
    L0 = evidence_of(0)["v5"]  # 全部關閉時 v5 配方的證據
    post0 = ct9_proba * np.exp(L0 - L0.max(1, keepdims=True))  # 現行的 v5 後驗：ct9 機率乘上證據
    post0 /= post0.sum(1, keepdims=True)  # 現行的後驗正規化
    np.savez(ROOT / "results/r_variants/m129_test_posterior.npz", qid=qids, bundle=post, current=post0, base=ct9_proba)  # 供帳本回測：決策背後的後驗（長得像的人讀數 x 所選統計量下 v5 的證據），以及現行的後驗
    for nm, parts in (("A only", (ct9_proba, evidence_of(A_fin))), ("B only", (P9n, evidence_of(0)))):  # 只報告：單開 A 或單開 B
        f_ = lev[compose(*parts)[1]]  # 只開這一個開關時的答案
        print(f"  {nm}: {int((f_ != c75u).sum())} questions differ from ct75u (Public "  # 印出與 ct75u 不同的題數（分 Public、Private）
            f"{int(((f_ != c75u) & pub).sum())}, Private {int(((f_ != c75u) & ~pub).sum())})")  # Public 與 Private 各自的不同題數
    for nm, o in (("ct75u", c75u), ("ct44", c44), ("ct28", c28)):  # 與先前幾個檔比較
        ch = fin != o  # 與該檔答案不同的題
        jj = np.abs(to_level_index(fin) - to_level_index(o))  # 兩邊答案相差的級數
        print(f"{args.name} vs {nm}: {int(ch.sum())} differ (Public {int((ch & pub).sum())}, Private "  # 印出不同題數（分 Public、Private）與差幾級
            f"{int((ch & ~pub).sum())}); one level {int((jj == 1).sum())}, two or more {int((jj >= 2).sum())}")  # Private 題數、差一級與差兩級以上的題數
    print("predicted levels, ct75u -> " + args.name + ": "  # 各等級答案數的變化
        + "  ".join(f"{lv} {int((c75u == lv).sum())}->{int((fin == lv).sum())}" for lv in LEVELS))  # 每個等級在 ct75u 與新檔中的題數
    for i in np.flatnonzero(fin != c75u):  # 逐一列出與 ct75u 不同的題
        print(f"    {qids[i]} ({int(nq_t[i])} games): ct9 {ct9_answers[i]}, ct44 {c44[i]}, ct75u {c75u[i]} -> {fin[i]}")  # 各檔的答案
    out_path = ROOT / f"submission_rank_{args.name}.csv"  # 候選提交檔路徑
    if out_path.exists():  # 不覆寫既有檔案
        sys.exit(f"{out_path.name} exists already: nothing overwritten")  # 中止
    with open(out_path, "w", newline="") as fh:  # 寫出提交檔
        wr = csv.writer(fh, lineterminator="\n")  # 以 LF 換行的 CSV 寫入器
        wr.writerow(["question_id", "pred_rank"])  # 寫入標頭
        wr.writerows(zip(qids, fin))  # 寫入每題答案
    raw = out_path.read_bytes()  # 讀回提交檔的位元組
    md5 = hashlib.md5(raw).hexdigest()[:12]  # 計算 md5（取前 12 碼）
    (ROOT / "upload_next" / out_path.name).write_bytes(raw)  # 複製到待上傳資料夾
    print(f"{out_path.name} written, md5 {md5}; rows {len(fin)}, LF only {b'\\r' not in raw}, levels valid "  # 檢查列數、換行字元與等級名稱
        f"{set(fin) <= set(LEVELS)}; choice A={A_fin}, weights {w_fin}")  # 等級名稱是否合法、選定的 A 與權重
    rep["file"] = {"name": out_path.name, "md5": md5, "differs_from_ct75u": qids[fin != c75u].tolist(),  # 記錄候選檔資訊
        "public": int(((fin != c75u) & pub).sum()), "private": int(((fin != c75u) & ~pub).sum())}  # Public 與 Private 各有幾題不同
    (ROOT / "results/r_variants" / args.json).write_text(json.dumps(rep, indent=1, default=float))  # 更新報告


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
