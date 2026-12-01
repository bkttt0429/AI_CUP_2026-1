#!/usr/bin/env python
"""Section 4M M120 (2026-11-14): the formal test of the symmetry-augmented identity networks in the anchor pipeline, and the candidate.

v7 = bundle v5's recipe (encoder evidence + class-conditional tables + tempering + corrected mixture weights, every band, test-side
rules) with identifier --id in place of SP2e (default SP2y4: the phase matcher, S2y's five sequence members and the three
symmetry-augmented seeds, each source with its own fusion weight; m84_variant.py --stage eval --tag SP2y4 writes its files).
Registered (design doc M120 and its amendment of 07:06), both needed for a file:
  (1) recipe level   v7's region decisions against v5's: CI lower bound > 0, >= 3 of 4 folds positive, difference >= 0.0025,
                     on seeds 0-2 and 6-8;
  (2) file level     the ct75u composition with v7 in place of v5 (new changes need v3 = v7; reversals of ct44's changes and
                     changes outside the boundary region need all of v3, v7, s2, s3c, s3) against the ct75u composition:
                     difference >= 0 on both seed sets.
Report only: by question size, the players with <= 40 games, the identifiers of --also as v7.
--build (only if both hold): ct100 (ct76-ct99 are taken) by m104_build.py's code path with v7 in place of v5; the same path with v5 must reproduce
ct75u exactly; the feasible Public readings relative to ct75u.

  python -I scripts/m_series/m121_sym_anchor_test.py --id SP2y4 --also SP4e SP2e4 [--build]
"""
import argparse  # 解析命令列參數
import csv  # 寫出提交檔
import hashlib  # 計算提交檔的 md5
import json  # 讀取評估檔、寫出報告
import math  # 指數函式
import sys  # 調整模組搜尋路徑與錯誤結束
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算
import pandas as pd  # 讀取提交檔與證據彙總

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同資料夾的實驗模組可被匯入
import m103_stability as m3  # noqa: E402  匯入前須先設定 sys.path；每局證據與配方設定（M103）
import m105_voters as voters_m105  # noqa: E402  密度比與多數答案（M105）
from aicup.metric import LEVELS  # noqa: E402  10 個等級名稱
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  類別平衡分數與成對比較

b, s2, mb, ES, FOLDS, REC, SM = m3.b, m3.s2, m3.mb, m3.ES, m3.FOLDS, m3.REC, m3.SM  # 沿用 m103 的模組、配方與計分矩陣
FIVE = ("v3", "v5", "s2", "s3c", "s3")  # ct75u 組合的五個投票配方
RV = ROOT / "results/r_variants"  # 識別器檔與報告的資料夾
E1 = math.exp(-1.0)  # 差一級的分數


def compose(base_decision, d44, region_decisions, free_decisions, region, five, locked=None):  # 投票配方的 ct75u 組合
    """The ct75u composition for the voters `five` (the first two are the pair whose shared new changes are taken)."""
    keep = d44 != base_decision  # ct44 配方改過的題
    free = ~region & ~keep if locked is None else ~region & ~keep & ~locked  # 邊界區以外、可以動的題
    r = np.where(keep, d44, np.where(region_decisions[five[0]] == region_decisions[five[1]],  # 保留 ct44 的改動；前兩個配方一致才改
            region_decisions[five[1]], d44))  # 一致時採第二個配方的決策，否則照 ct44
    a5, c5 = voters_m105.modal(np.stack([region_decisions[k] for k in five]), d44)  # 推翻 ct44 改動的多數票：不同於 ct44 答案的最多票答案與票數
    o5, k5 = voters_m105.modal(np.stack([free_decisions[k] for k in five]), base_decision)  # 邊界區以外改動的多數票
    s = keep & (c5 >= len(five))  # 全票才推翻 ct44 的改動：挑出五票一致的題
    r[s] = a5[s]  # 這些題改成投票配方一致的答案
    s = free & (k5 >= len(five))  # 全票才動邊界區以外的題：挑出五票一致的題
    r[s] = o5[s]  # 這些題改成投票配方一致的新答案
    return r  # 回傳組合後的決策


def collect_fold_recipe_evidence(fold_questions, rec, val_outputs, fold_data):  # 彙整各驗證折的配方證據
    """main 的準備段：逐一驗證折算出各配方（含 v7 版本）的每題總證據，連同標籤、局數與玩家存進 fold_data，沒有回傳值。"""
    for val_fold in FOLDS:  # 逐一驗證折準備證據
        labels, game_counts, pid, questions = fold_questions[val_fold]  # 該折的標籤、局數、玩家與題目
        gk = list(questions["game_keys"])  # 每題的對局鍵
        Tn = np.array([b.TN[int(m)] for m in game_counts])[:, None]  # 依題目局數的溫度
        recipe_evidence = {}  # 各配方的每題證據，稍後填入
        for name, (idn, enc, class_cond, temp, pi0, bmin, scale) in rec.items():  # 逐一配方（含 v7 版本）
            ev = m3.evidence(val_outputs[idn], val_fold, class_cond, pi0, bmin, scale)  # 主識別器的每局證據
            ee = m3.evidence(val_outputs["enc"], val_fold, 0, pi0, bmin, m3.R_ENC) if enc else {}  # 編碼器的每局證據（配方沒用編碼器時為空）
            L = np.stack([sum((ev.get(k, m3.Z10) + b.U_ENC * ee.get(k, m3.Z10) for k in g_), m3.Z10) for g_ in gk])  # 每題的總證據：各局主識別器加上編碼器證據
            recipe_evidence[name] = L * Tn if temp else L  # 有 temp 開關時乘上溫度後存入
        fold_data[val_fold] = (np.asarray(labels), np.asarray(game_counts), np.asarray(pid), recipe_evidence)  # 存下本折的資料


def build_test_candidate_file(args, test_outputs, val_outputs, rec, rep):  # 在測試端建立 v7 候選提交檔
    """main 的建檔段：在測試端以 v7 取代 v5 重建各配方決策，先確認同一路徑能重現 ct75s 與 ct75u，再組出候選答案、與舊檔比較、寫出提交檔並更新報告，沒有回傳值。"""
    v7_recipe = f"v7:{args.id}"  # 主要識別器的 v7 配方名稱
    five7 = ("v3", v7_recipe, "s2", "s3c", "s3")  # 測試端用的投票配方：v7 取代 v5
    pr = pd.read_csv(ROOT / "submission_rank_ct9_proba.csv", dtype={"question_id": str})  # 讀入 ct9 的測試端機率檔
    qids = pr.question_id.to_numpy()  # 測試題的題號
    ct9_proba = pr[[f"p_{lv}" for lv in LEVELS]].to_numpy(float)  # 測試端的基礎機率（ct9）
    lev = np.array(LEVELS)  # 等級名稱陣列，把索引轉回名稱
    level_to_index = np.vectorize(b.RANK.get)  # 等級名稱轉成索引的向量化函式
    sub = lambda k: pd.read_csv(ROOT / f"submission_rank_{k}.csv",  # noqa: E731  依題號讀取某個提交檔的答案
        dtype=str).set_index("question_id").pred_rank.reindex(qids).to_numpy()  # 以 question_id 對齊 qids 後取 pred_rank
    ct9_answers, c28, c44, c75s, c75u = (sub(k) for k in ("ct9", "ct28", "ct44", "ct75s", "ct75u"))  # 歷次提交檔的答案
    locked = c28 != ct9_answers  # ct28 改過的題：推移鎖定
    keep = c44 != c28  # ct44 相對 ct28 的改動
    nq_t = pd.Series(test_outputs["5e"]["qid"]).value_counts().reindex(qids).to_numpy()  # 每題的局數
    Tq = np.array([b.TN[int(m)] for m in nq_t])[:, None]  # 依局數的溫度
    pub = np.char.startswith(qids.astype(str), "pub_")  # Public 題的標記
    Leq = pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, "enc", 0, 1, m3.R_ENC, 1)).groupby(  # 編碼器的測試證據（每題加總）
        test_outputs["enc"]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 依題號加總、對齊 qids，缺的補 0
    region_decisions, free_decisions = {}, {}  # 各配方在測試端的兩種決策，稍後填入
    region = None  # 邊界區，由迴圈中的決策給出
    for name in (*FIVE, v7_recipe):  # 五個投票配方與 v7 在測試端的決策
        idn, enc, class_cond, temp, pi0, bmin, scale = rec[name]  # 取出該配方的識別器與各開關設定
        Lq = (pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, idn, class_cond, pi0, scale, bmin))  # 每題總證據（含編碼器）再乘溫度
            .groupby(test_outputs[idn]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy() + b.U_ENC * Leq) * Tq  # 依題號加總對齊後加編碼器證據並乘 Tq
        base_decision, da, dr, _, region = mb.decisions(ct9_proba, Lq, 0.5, 3.0, 0.6)  # 基礎決策、不受限與邊界區兩種決策，以及邊界區
        region_decisions[name] = np.where(locked, c28, lev[dr])  # 邊界區決策；鎖定題維持 ct28
        free_decisions[name] = np.where(locked, c28, lev[da])  # 不受限的決策；鎖定題維持 ct28

    def build(five):  # 以 m104_build.py 的路徑組出答案
        r = np.where(keep, c44, np.where(region_decisions[five[0]] == region_decisions[five[1]],  # ct75s 型規則：保留 ct44 的改動，前兩個配方一致才改
                region_decisions[five[1]], c44))  # 一致時採第二個配方的決策，否則照 ct44
        vR = np.stack([region_decisions[k] for k in five])  # 五個配方的邊界區決策票
        vA = np.stack([free_decisions[k] for k in five])  # 五個配方的不受限決策票
        rev = keep & (vR == vR[0]).all(0) & (vR[0] != c44)  # 全票且不同於 ct44 才推翻 ct44 的改動
        out = ~region & ~keep & ~locked & (vA == vA[0]).all(0) & (vA[0] != ct9_answers)  # 邊界區以外、未鎖定且全票不同於 ct9 的題才動
        fin = r.copy()  # 從 ct75s 型答案複製出最終答案
        fin[rev] = vR[0][rev]  # 套用被推翻的 ct44 改動
        fin[out] = vA[0][out]  # 套用邊界區以外的改動
        return fin, r, rev, out  # 回傳最終答案與中間結果
    chk, chk_s, _, _ = build(FIVE)  # 用 v5 的五個配方走同一條路徑
    assert (chk_s == c75s).all() and (chk == c75u).all(), (int((chk_s != c75s).sum()), int((chk != c75u).sum()))  # 必須逐題重現 ct75s 與 ct75u，否則回報不同的題數
    print("\nchecks: the same path with v5 reproduces ct75s and ct75u exactly")  # 印出重現檢查通過的訊息
    fin, r7, rev, out = build(five7)  # 以 v7 建檔
    assert (fin[locked] == c28[locked]).all()  # 鎖定題不可變：必須仍是 ct28 的答案
    for nm, o in (("ct75u", c75u), ("ct75s", c75s), ("ct44", c44), ("ct28", c28)):  # 與先前幾個檔比較
        ch = fin != o  # 與該檔答案不同的題
        j = np.abs(level_to_index(fin) - level_to_index(o))  # 每題相差的級數
        print(f"{args.name} vs {nm}: {int(ch.sum())} differ (Public {int((ch & pub).sum())}, Private "  # 印出不同題數（Public / Private）與差幾級
            f"{int((ch & ~pub).sum())}); one level {int((j == 1).sum())}, two or more {int((j >= 2).sum())}")  # 訊息後半：Private 題數、差一級與差兩級以上
    for i in np.flatnonzero(fin != c75u):  # 逐一列出與 ct75u 不同的題
        print(f"    {qids[i]} ({int(nq_t[i])} games): ct9 {ct9_answers[i]}, ct44 {c44[i]}, ct75u {c75u[i]} -> {fin[i]} "  # 各檔答案與三個配方的決策
            f" (v3 {region_decisions['v3'][i]}, v5 {region_decisions['v5'][i]}, v7 {region_decisions[v7_recipe][i]})")  # 訊息後半：v3、v5、v7 三個配方的決策
    submission_path = ROOT / f"submission_rank_{args.name}.csv"  # 候選提交檔路徑
    if submission_path.exists():  # 不覆寫既有檔案
        sys.exit(f"{submission_path.name} exists already: nothing overwritten (choose another --name)")  # 中止並提示換名稱
    with open(submission_path, "w", newline="") as fh:  # 寫出提交檔
        w = csv.writer(fh, lineterminator="\n")  # CSV 寫入器，換行固定用 LF
        w.writerow(["question_id", "pred_rank"])  # 寫入標頭
        w.writerows(zip(qids, fin))  # 寫入每題答案
    raw = submission_path.read_bytes()  # 讀回提交檔的位元組
    md5 = hashlib.md5(raw).hexdigest()[:12]  # 計算 md5（取前 12 碼）
    (ROOT / "upload_next" / submission_path.name).write_bytes(raw)  # 複製一份到待上傳資料夾
    print(f"{submission_path.name} written, md5 {md5}; rows {len(fin)}, LF only {b'\\r' not in raw}, levels valid "  # 檢查列數、換行字元與等級名稱
        f"{set(fin) <= set(LEVELS)}")  # 訊息結尾：等級名稱是否都合法
    rep["file"] = {"name": submission_path.name, "md5": md5, "differs_from_ct75u": qids[fin != c75u].tolist(),  # 記錄候選檔資訊
        "public": int(((fin != c75u) & pub).sum()), "private": int(((fin != c75u) & ~pub).sum())}  # 與 ct75u 不同的題在 Public、Private 各幾題
    (RV / "m121_sym_anchor_test.json").write_text(json.dumps(rep, indent=1, default=float))  # 更新報告


def main():  # 命令列進入點
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 說明取模組說明的第一行
    ap.add_argument("--id", default="SP2y4")  # 主要檢定的識別器
    ap.add_argument("--also", nargs="*", default=[])  # 只報告的其他識別器
    ap.add_argument("--build", action="store_true")  # 兩項都通過時建檔
    ap.add_argument("--name", default="ct100")  # 候選檔名稱
    args = ap.parse_args()  # 解析參數
    new_ids = [args.id, *args.also]  # 要當作 v7 的識別器
    val_outputs, test_outputs, key_pid, used = b.sources(["5e", "SP", "SP2e", "S2", "S3c", "S3", *new_ids])  # 讀入現有與新識別器的輸出
    missing = [x for x in new_ids if x not in used]  # 缺檔的識別器
    if args.id in missing:  # 主要識別器缺檔時
        sys.exit(  # 中止並提示先評估
            f"identifier {args.id}: evaluation files missing; run m84_variant.py --stage eval --tag {args.id} first")  # 訊息：缺評估檔，提示先跑 m84_variant.py 的 eval 階段
    new_ids = [x for x in new_ids if x in used]  # 只保留有檔的識別器
    fold_questions = {v: m3.load_fold(v) for v in FOLDS}  # 讀入各驗證折的題目
    dec = {}  # 玩家對應基礎決策的表，稍後填入
    for val_fold in FOLDS:  # 驗證端的基礎決策（密度比用）
        labels, game_counts, pid, questions = fold_questions[val_fold]  # 該折的標籤、局數、玩家與題目
        base_proba = np.mean([np.load(ES / f"val{val_fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 標準成員的基礎機率（各成員、種子 0-2 平均）
                for arm in s2.STD for s in (0, 1, 2)], axis=0)  # 走過各標準結構與種子 0-2，沿成員軸平均
        dec.update({p_: d_ for p_, n_, d_ in zip(pid, game_counts, np.asarray(b.decide(base_proba), int)) if n_ == 20})  # 每位玩家 20 局題的基礎決策
    ct9s = pd.read_csv(ROOT / "submission_rank_ct9.csv", dtype=str).set_index("question_id").pred_rank.map(b.RANK)  # ct9 的答案，轉成等級索引
    nominal = np.diff(np.concatenate([[0.0], s2.QS, [1.0]]))  # 各帶的名目占比
    rec = dict(REC)  # 複製配方表，稍後加入 v7 版本
    rep = {"id": args.id, "density_ratio": {}, "heldout": {}}  # 報告：主要識別器、密度比與留出成績
    for identifier in new_ids:  # 每個新識別器
        r = voters_m105.density_ratio(val_outputs[identifier], test_outputs[identifier], key_pid, dec, ct9s, nominal)  # 算出該識別器測試端的密度比
        rec[f"v7:{identifier}"] = (identifier, 1, 1, 1, 1, 1, round(r, 3))  # 建立開啟全部開關的 v7 配方，並帶入密度比
        rep["density_ratio"][identifier] = r  # 把密度比記入報告
        ev = RV / f"m84_{identifier}_eval.json"  # 該識別器的評估檔
        if ev.exists():  # 有評估檔時
            rep["heldout"][identifier] = json.loads(ev.read_text()).get("heldout", {}).get("fused")  # 留出對局的融合成績
        print(f"identifier {identifier}: test-side density ratio {r:.3f}; held-out fused top-1 / top-5 / top-20 "  # 回報密度比與留出成績
            f"{rep['heldout'].get(identifier)}", flush=True)  # 訊息後半：留出成績；立即輸出
    for identifier in ("SP2e",):  # 核對：v5 的識別器
        print(f"identifier {identifier} (v5): density ratio recorded {REC['v5'][6]}, computed "  # 記錄值與重算值並列
            f"{voters_m105.density_ratio(val_outputs[identifier], test_outputs[identifier], key_pid, dec, ct9s, nominal):.3f}")  # 以 density_ratio 重算出的值
    ngames = pd.read_csv(ROOT / "splits/player_folds.csv", dtype={"player_id": str}).set_index("player_id").n_games  # 每位玩家的局數
    fold_data = {}  # 各折的資料
    collect_fold_recipe_evidence(fold_questions, rec, val_outputs, fold_data)  # 先備妥各折各配方的證據
    all_labels, all_game_counts, all_players = (np.concatenate([fold_data[v][k] for v in FOLDS]) for k in (0, 1, 2))  # 合併各折的標籤、局數與玩家
    low = ngames.reindex(all_players).to_numpy() <= 40  # 標出局數 <= 40 的玩家
    verdict = {}  # 各識別器的判定
    for identifier in new_ids:  # 每個新識別器當作 v7
        v7_recipe = f"v7:{identifier}"  # 該識別器的 v7 配方名稱
        five7 = ("v3", v7_recipe, "s2", "s3c", "s3")  # 以 v7 取代 v5 的五個投票配方
        ok1, ok2 = [], []  # 兩項檢定在各組種子的通過紀錄
        for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
            decision_scores = {k: [] for k in ("v5", "v7", "u5", "u7", "base", "v44")}  # 各決策的逐題分數
            changed = 0  # 組合改變的題數，從 0 累計
            for val_fold in FOLDS:  # 逐一驗證折
                labels, game_counts, pid, recipe_evidence = fold_data[val_fold]  # 該折的標籤、局數、玩家與各配方證據
                base_proba = np.mean([np.load(ES / f"val{val_fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 標準成員的基礎機率（這組種子平均）
                        for arm in s2.STD for s in seeds], axis=0)  # 走過各標準結構與本組種子，沿成員軸平均
                region_decisions, free_decisions = {}, {}  # 各配方的邊界區決策與不受限決策，稍後填入
                base_decision, _, d44, _, region = mb.decisions(base_proba, recipe_evidence["v44"], 0.5, 3.0, 0.6)  # 基礎決策、ct44 配方決策與邊界區
                for name in (*FIVE, v7_recipe):  # 五個投票配方與 v7
                    _, free_decisions[name], region_decisions[name], _, _ = mb.decisions(base_proba,  # 不受限的決策與邊界區決策
                        recipe_evidence[name], 0.5, 3.0, 0.6)  # 該配方的證據與 mass、rmax、tau 三個參數
                u5, u7 = compose(base_decision, d44, region_decisions, free_decisions, region,  # 現行 ct75u 組合與換成 v7 的組合
                    FIVE), compose(base_decision, d44, region_decisions, free_decisions, region, five7)  # 現行組合用 FIVE，另一組改用 five7
                changed += int((u5 != u7).sum())  # 累計兩種組合答案不同的題數
                for k, d in (("v5", region_decisions["v5"]), ("v7", region_decisions[v7_recipe]),  # 每種決策
                        ("u5", u5), ("u7", u7), ("base", base_decision), ("v44", d44)):  # 兩種組合、基礎決策與 ct44 決策
                    decision_scores[k].append(SM[d, labels])  # 逐題官方分數
            fs = lambda k: np.array([balanced_mean_over_n(s_, fold_data[v][0], fold_data[v][1], sizes=SIZES)  # noqa: E731  各折的類別平衡分數
                    for s_, v in zip(decision_scores[k], FOLDS)])  # 逐折配對該決策的分數
            print(f"\n=== {identifier} as v7, seeds {seeds}: base {fs('base').mean():.4f}, ct44 rule "  # 各決策的平均分數
                f"{fs('v44').mean():.4f}, v5 recipe {fs('v5').mean():.4f}, v7 recipe {fs('v7').mean():.4f}, ct75u rule {fs('u5').mean():.4f}, with v7 {fs('u7').mean():.4f} ===")  # 訊息後半：ct44、v5、v7 配方與兩種組合的分數
            out = {}  # 兩項檢定的結果
            for tag, new, old in (("recipe", "v7", "v5"), ("file", "u7", "u5")):  # (1) 配方層級、(2) 檔案層級
                A_, B_ = np.concatenate(decision_scores[new]), np.concatenate(decision_scores[old])  # 新、舊決策合併四折的逐題分數
                d = paired_diff(A_, B_, all_labels, all_players, all_game_counts, sizes=SIZES, n=5000)  # 成對差與信賴區間
                pf = (fs(new) - fs(old)).tolist()  # 各折的類別平衡分數差
                dl = paired_diff(A_[low], B_[low], all_labels[low],  # 只報告：局數少的玩家
                    all_players[low], all_game_counts[low], sizes=SIZES, n=3000)  # 玩家、局數與 3000 次 bootstrap
                print(f"  [{tag}] {new} vs {old}: {d['diff']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]  folds "  # 印出差值、各折與各局數的差
                    + " ".join(f"{e:+.4f}" for e in pf) + "  by n "  # 各折差與各局數段的標頭
                    + " ".join(f"{m_}: {v_:+.4f}" for m_, v_ in d["by_n"].items())  # 各局數的差
                      + f"  changed {float((A_ != B_).mean()):.4f}  | players with <= 40 games {dl['diff']:+.4f} "  # 接著印改變比例與局數少的玩家
                      f"[{dl['ci95'][0]:+.4f}, {dl['ci95'][1]:+.4f}]", flush=True)  # 局數少玩家的信賴區間；立即輸出
                out[tag] = {**d, "per_fold": pf, "low_activity": dl, "share_changed": float((A_ != B_).mean())}  # 記錄結果
            ok1.append((out["recipe"]["ci95"][0] > 0) and (out["recipe"]["diff"] >= 0.0025)  # (1) 依 M37：CI 下界 > 0、差 >= 0.0025、至少三折為正
                and (sum(e > 0 for e in out["recipe"]["per_fold"]) >= 3))  # 且至少三折的差為正
            ok2.append(out["file"]["diff"] >= 0)  # (2) 檔案層級的差不為負
            rep[f"{identifier}|seeds_{seeds[0]}"] = {**out, "decisions_changed_by_the_composition": changed}  # 存入報告
        verdict[identifier] = {"recipe_M37": bool(all(ok1)), "file_not_worse": bool(all(ok2))}  # 兩組種子都要成立
        print(f"REGISTERED ({'primary' if identifier == args.id else 'report only'}) {identifier}: (1) recipe level "  # 印出判定
            f"{'PASS' if all(ok1) else 'NO'}; (2) file level {'PASS' if all(ok2) else 'NO'}")  # 配方層級與檔案層級各自的 PASS 或 NO
    rep["verdict"] = verdict  # 把各識別器的判定存入報告
    rep["adopt"] = bool(verdict[args.id]["recipe_M37"] and verdict[args.id]["file_not_worse"])  # 只有主要識別器兩項都過才採用
    (RV / "m121_sym_anchor_test.json").write_text(json.dumps(rep, indent=1, default=float))  # 寫出報告
    if not args.build:  # 沒要求建檔
        return  # 到此結束
    if not rep["adopt"]:  # 未通過登記的條件
        print("no file: the registered conditions are not both met")  # 提示登記的兩項條件沒有同時成立
        return  # 不建檔，直接結束
    # ---- 測試端：m104_build.py 的路徑，以 v7 取代 v5
    build_test_candidate_file(args, test_outputs, val_outputs, rec, rep)  # 條件成立後建立候選檔並更新報告


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
