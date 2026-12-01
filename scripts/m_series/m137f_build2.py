#!/usr/bin/env python
"""Section 4M M137e amendment (2026-11-14): the L0 pool of M137b with the guards taken relative to the CURRENT FINAL answers
(the ct104b rule): no change out of A, no 5D -> 6D, no change out of D, no change of two or more levels. Derived from
m137b_build.py; only the composition differs. Builds ct106 when the amended rule meets M37 on both seed sets.

Original header of m137b_build.py follows.
Section 4M M137b (2026-11-14): the learned log-linear pool of M137 - ablations, the cross-validation under ct104b's two
composition guards, and (only when the registered build rule holds) the test-side file.

Variants: L = the registered model (alpha, six betas, gamma, a level offset; one set per question size); L0 = no level offset;
L1 = no offset and alpha fixed at 1; Lb = only the offset (the rest at the hand-set values). Guarded: a variant's decisions with
the changes "out of A" and "5D -> 6D" undone relative to the ct75u rule's answers, compared with the ct104b rule (the M129 rule
under the same guards). Build rule (design doc M137b): L0 under the guards must meet M37 on both seed sets; L replaces it only if
it is better by >= 0.002 on both. Test side: coefficients fitted on all four folds (seeds 0-2), 15-game questions use the mean
of the 10- and 20-game coefficients; ct28's 38 locked answers untouched; the guards relative to ct75u; never overwrites a file.

  python -I scripts/m_series/m137b_build.py [--name ct105] [--no-build]
"""
import argparse  # 解析命令列參數
import csv  # 寫出提交檔
import hashlib  # 計算輸出檔的 md5
import json  # 讀寫結果 JSON
import sys  # 設定模組搜尋路徑與中止程式
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算
import pandas as pd  # 讀取 CSV 與依題目分組加總

ROOT = Path.cwd()  # 以目前目錄為 repo 根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄的實驗模組可匯入
import m103_stability as m3  # noqa: E402  M103 的錨點證據計算與共用設定
import m110_fusion as mf  # noqa: E402  提供 ct75u 規則的決策
import m123_lookalike_sym as la  # noqa: E402  「長得像的人」讀數（M123）
import m137b_build as mb7  # noqa: E402  M137b 的兩條防護、合併係數的擬合與套用、測試端證據（本檔沿用）
from aicup.metric import LEVELS  # noqa: E402  十個等級的名稱
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  題目大小、類別平衡分數與成對差檢定

b, s2, mb, ES, FOLDS, REC, SM = m3.b, m3.s2, m3.mb, m3.ES, m3.FOLDS, m3.REC, m3.SM  # 沿用 M103 的模組、路徑、折、配方表與計分矩陣
CACHE = ROOT / "results/m84_cache"  # M84 快取的位置（查詢表與身分向量）
FIVE = ("v3", "v5", "s2", "s3c", "s3")  # 五個投票配方的名稱
NAMES = ("v44",) + FIVE  # 六個錨點來源：v44 加上五個投票配方
STAT = "m15"  # 分帶統計量採用 m15
W_FIN = {5: 0.5, 10: 0.5, 20: 0.1}  # 長得像的人的手工權重（依局數）
VARIANTS = {"L0": (False, True, True)}  # 只做 L0；要學的項目：（偏移、alpha、來源權重）


keep_old, fit, apply = mb7.keep_old, mb7.fit, mb7.apply  # 原本兩條防護、合併係數的擬合與套用都與 M137b 相同，直接沿用（本檔只用的 L0 在兩檔的 VARIANTS 定義相同）


def guard2(d_new, ref):  # 修訂後的四條防護
    """The amended composition: relative to the reference answers, undo changes out of A, out of D, 5D -> 6D, and of two or more levels."""
    A_, D_, D5, D6 = LEVELS.index("A"), LEVELS.index("D"), LEVELS.index("5D"), LEVELS.index("6D")  # 四個相關等級的索引
    d = d_new.copy()  # 從新決策出發
    m = (((ref == A_) | (ref == D_)) & (d_new != ref)) | ((ref == D5) & (d_new == D6)) | (np.abs(d_new - ref) >= 2)  # 違反任一條防護的題目
    d[m] = ref[m]  # 改回參考答案
    return d  # 回傳加防護後的決策


def score_reference_and_pool_rules(fold_inputs, seeds, X012):  # 計算參考規則與 L0 合併的得分
    """main 中每組種子的計分段：備妥各折的合併輸入、記下三個參考規則的逐題得分，再交叉擬合 L0 合併並記錄不加防護與加四條防護的得分；回傳留給測試端擬合的 X012 與各規則得分 rule_scores。"""
    fold_pool_inputs, rule_scores = {}, {}  # 各折的合併輸入與各規則的逐題得分
    for fold in FOLDS:  # 每個驗證折
        f = fold_inputs[fold]  # 這一折先前準備好的輸入
        P = np.mean([np.load(ES / f"val{fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 基礎集成機率：C、T 兩種結構乘三個種子的平均
                for arm in s2.STD for s in seeds], axis=0)  # 走遍標準成員與這組種子後取平均
        fold_pool_inputs[fold] = {"logp": np.log(np.maximum(P, 1e-12)),  # 合併的輸入：基礎對數機率、讀數、配方表 2（五個配方用 m15）的六個來源證據
            "R": f["R"], **{k: f["Ls"][2][k] for k in NAMES}}  # 讀數與六個來源的證據
        d0, du = mf.rule75u(P, f["Ls"][0])  # ct75u 規則的決策（用原設定配方表的證據）
        _, db = mf.rule75u(la.pooled(P, f["R"], f["wq"]), f["Ls"][2])  # M129 規則的決策：加入長得像的人讀數並用 m15 版證據
        f["du"] = du  # 存下 ct75u 規則的決策
        f["dc"] = keep_old(db, du)  # ct104b 規則的答案，當防護的參考
        for ref_name, d_ in (("m129_rule", db), ("ct104b_rule", keep_old(db, du)), ("ct75u_rule", du)):  # 三個參考規則
            rule_scores.setdefault(ref_name, []).append(SM[d_, f["y"]])  # 記錄逐題得分
    if seeds == (0, 1, 2):  # 提交用的種子組
        X012 = fold_pool_inputs  # 留給測試端擬合
    for var in VARIANTS:  # 每個版本（只有 L0）
        for fold in FOLDS:  # 交叉擬合：輪流留出一折評估
            tr = [u for u in FOLDS if u != fold]  # 其餘三折當訓練折
            pool_inputs = {k: np.concatenate([fold_pool_inputs[u][k] for u in tr]) for k in fold_pool_inputs[fold]}  # 把三個訓練折的合併輸入接起來當訓練資料
            coef = fit(pool_inputs, np.concatenate([fold_inputs[u]["y"] for u in tr]),  # 擬合係數
                np.concatenate([fold_inputs[u]["n"] for u in tr]),  # 訓練折串接的每題局數
                np.concatenate([fold_inputs[u]["cw"] for u in tr]), var)  # 訓練折串接的類別權重與變體名稱
            ds = np.asarray(b.decide(apply(coef, fold_pool_inputs[fold], fold_inputs[fold]["n"])), int)  # 在留出折上以期望分數決策
            rule_scores.setdefault(var, []).append(SM[ds, fold_inputs[fold]["y"]])  # 記錄不加防護的逐題得分
            rule_scores.setdefault(var + "+guards",  # 記錄加四條防護後的逐題得分
                []).append(SM[guard2(ds, fold_inputs[fold]["dc"]), fold_inputs[fold]["y"]])  # 以四條防護後的決策對真實等級查得分表
    return X012, rule_scores  # 交回測試端用的輸入與各規則得分


def main():  # 主流程：交叉驗證、建檔規則、測試端建檔
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 建立參數解析器，說明取自檔頭第一行
    ap.add_argument("--name", default="ct106")  # 輸出檔名（預設 ct106）
    ap.add_argument("--no-build", action="store_true")  # 只檢定不建檔的開關
    ap.add_argument("--json", default="m137f_build2.json")  # 報告檔名
    args = ap.parse_args()  # 解析命令列參數
    pj = json.load(open(ROOT / "results/r_variants/m129_bundle2.json"))  # 讀入 M129 的結果檔
    scale = pj["density_ratio"]  # 取出其中各 m15 來源的密度比
    ids = [REC[k][0] for k in FIVE]  # 五個配方各自使用的識別器名稱
    val_outputs, test_outputs, key_pid, used = b.sources(["5e", *ids, *[f"{x}~{STAT}" for x in ids]])  # 載入 5e 與這些識別器（各含 m15 版）的驗證端與測試端輸出
    rec0, rec2 = dict(REC), dict(REC)  # 兩套配方表：0＝原設定，2＝五個配方都用 m15（M129 的 A＝2）
    for k in FIVE:  # 五個投票配方
        idn, enc, use_cond_table, temp, pi0, bmin, _ = REC[k]  # 拆出這個配方原本的設定
        rec2[k] = (f"{idn}~{STAT}", enc, use_cond_table, temp, pi0, bmin, float(scale[idn]))  # 改用 m15 來源並換上它的密度比，其餘設定不變
    fold_questions = {v: m3.load_fold(v) for v in FOLDS}  # 各驗證折的題目
    z = val_outputs["5e"]  # 5e 識別器的驗證端輸出
    row = {k: i for i, k in enumerate(z["key"])}  # 局鍵到列號的索引
    queries = np.load(CACHE / "queries.npz")  # 讀入 M84 快取的查詢表
    num_val_queries = int(queries["Q"])  # 查詢表記錄的 Q，用來定位本人側的查詢列
    players = queries["players"].astype(str)  # 訓練玩家的編號
    plab = queries["plab"]  # 各訓練玩家的等級
    pfold = pd.read_csv(ROOT / "splits/player_folds.csv",  # 各訓練玩家所屬的折，順序對齊 players
        dtype=str).set_index("player_id").fold.astype(int).reindex(players).to_numpy()  # 以玩家編號取折號並對齊 players
    v_ = np.load(CACHE / f"var_{la.VAR}.npz")  # 讀入身分向量（S4e）的快取檔
    query_vecs, prototypes = v_["qvec"], v_["protos"]  # 取出查詢向量與原型
    num_networks = query_vecs.shape[0]  # 網路數
    fold_inputs = {}  # 各折的輸入
    for fold in FOLDS:  # 逐一準備驗證折
        labels, game_counts, pid, qd = fold_questions[fold]  # 這一折的標籤、局數、玩家與題目資料
        labels, game_counts, pid = np.asarray(labels), np.asarray(game_counts), np.asarray(pid)  # 標籤、局數、玩家都轉成陣列
        game_keys = list(qd["game_keys"])  # 各題的局鍵清單
        cooling_factors = np.array([b.TN[int(m)] for m in game_counts])[:, None]  # 依各題局數查出的降溫係數（排成直行以便相乘）
        recipe_evidence = {}  # 兩套配方表的各來源證據，稍後填入
        cache = {}  # 相同設定的證據快取，避免重算
        for A, rec in ((0, rec0), (2, rec2)):  # 兩套配方表
            recipe_evidence[A] = {}  # 這一套的各來源證據
            for name, spec in rec.items():  # 逐一配方
                if spec not in cache:  # 相同設定只算一次
                    idn, enc, use_cond_table, temp, pi0, bmin, sc = spec  # 拆出配方的識別器、編碼器開關、校準設定與密度比
                    ev = m3.evidence(val_outputs[idn], fold, use_cond_table, pi0, bmin, sc)  # 折外校準的錨點證據
                    ee = m3.evidence(val_outputs["enc"], fold, 0, pi0, bmin, m3.R_ENC) if enc else {}  # 配方用到編碼器時的編碼器證據，否則為空
                    L = np.stack([sum((ev.get(k, m3.Z10) + b.U_ENC * ee.get(k, m3.Z10) for k in g_), m3.Z10)  # 每題加總各局的錨點證據與加權後的編碼器證據
                            for g_ in game_keys])  # 逐題走遍它的各局鍵
                    cache[spec] = L * cooling_factors if temp else L  # 配方要求降溫時乘上降溫係數，再存入快取
                recipe_evidence[A][name] = cache[spec]  # 存入這個配方
        qi = np.concatenate([np.full(sum(k in row for k in g_), j) for j, g_ in enumerate(game_keys)])  # 每局所屬的題號（只算查詢表中找得到的局）
        gi = np.concatenate([[row[k] for k in g_ if k in row] for g_ in game_keys]).astype(int)  # 每局在查詢表中的查詢列
        cand = np.flatnonzero(pfold != fold)  # 候選人：排除驗證折玩家後的訓練玩家
        question_vecs = np.zeros((num_networks, len(labels), 128))  # 各網路的每題身分向量，先填 0 待加總
        for m in range(num_networks):  # 每個網路
            np.add.at(question_vecs[m], qi, query_vecs[m, num_val_queries + gi].astype(np.float64))  # 把本人側的局向量加總到題目
        question_vecs /= np.maximum(np.linalg.norm(question_vecs, axis=2, keepdims=True), 1e-9)  # 正規化成單位向量
        lr_, _, _ = la.reading(question_vecs, [prototypes[m, fold - 1][cand].astype(np.float64)  # 長得像的人讀數：對其他折訓練玩家的原型
                for m in range(num_networks)], plab[cand], la.BE)  # 走遍各網路，附候選人標籤與 BE 參數
        cw = np.zeros(len(labels))  # 類別平衡權重
        for s in SIZES:  # 每種題目大小
            for c in range(10):  # 每個等級
                m = (game_counts == s) & (labels == c)  # 該題目大小、該等級的題目遮罩
                cw[m] = 1.0 / max(int(m.sum()), 1)  # 權重＝該大小該等級題數的倒數
        fold_inputs[fold] = dict(y=labels, n=game_counts, pid=pid, Ls=recipe_evidence,  # 存下這一折的輸入（讀數先置中）
            R=lr_ - lr_.mean(0, keepdims=True), wq=np.array([W_FIN[int(m)] for m in game_counts]), cw=cw)  # 置中的讀數、各題的讀數權重與類別權重
        print(f"fold {fold}: inputs ready ({len(labels)} questions)", flush=True)  # 回報進度
    fold_labels = [fold_inputs[v]["y"] for v in FOLDS]  # 各折的標籤，算類別平衡分數用
    fold_game_counts = [fold_inputs[v]["n"] for v in FOLDS]  # 各折的局數，算類別平衡分數用
    labels, game_counts, pid = (np.concatenate([fold_inputs[v][k] for v in FOLDS]) for k in ("y", "n", "pid"))  # 合併四折的標籤、局數與玩家
    rep = {}  # 報告內容，稍後逐組種子填入
    passes = {k: [] for k in VARIANTS}  # 各版本加防護後是否通過的紀錄
    gdiff = {k: [] for k in VARIANTS}  # 各版本加防護後的差值紀錄
    X012 = None  # 種子 0-2 的合併輸入，留給測試端擬合，先設為空
    bal = lambda S_: float(np.mean([balanced_mean_over_n(x, yy, nn, sizes=SIZES)  # noqa: E731  四折類別平衡分數的平均
                for x, yy, nn in zip(S_, fold_labels, fold_game_counts)]))  # 逐折配對得分、標籤與局數
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子各檢定一次
        X012, rule_scores = score_reference_and_pool_rules(fold_inputs, seeds, X012)  # 算出這組種子各規則的逐題得分
        print(f"seeds {seeds}: ct75u rule {bal(rule_scores['ct75u_rule']):.4f}, M129 rule "  # 印出參考規則的分數
            f"{bal(rule_scores['m129_rule']):.4f}, ct104b rule (guards) {bal(rule_scores['ct104b_rule']):.4f}")  # M129 規則的分數與 ct104b 規則（含防護）的分數
        out = {}  # 這組種子的比較結果
        for var in VARIANTS:  # 每個版本
            line = f"  {var:3s}"  # 報表行開頭
            for new, old in ((var, "m129_rule"), (var + "+guards", "ct104b_rule")):  # 不加防護對 M129 規則、加防護對 ct104b 規則
                A_, B_ = np.concatenate(rule_scores[new]), np.concatenate(rule_scores[old])  # 四折接起來的新規則與參考規則逐題得分
                dd = paired_diff(A_, B_, labels, pid, game_counts, sizes=SIZES, n=5000)  # 成對差與信賴區間（重抽 5000 次）
                pf = [float(balanced_mean_over_n(x, yy, nn, sizes=SIZES) - balanced_mean_over_n(c, yy, nn, sizes=SIZES))  # 各折的差
                    for x, c, yy, nn in zip(rule_scores[new], rule_scores[old], fold_labels, fold_game_counts)]  # 逐折配對新舊規則得分、標籤與局數
                good = (dd["ci95"][0] > 0) and (dd["diff"] >= 0.0025) and (sum(e > 0 for e in pf) >= 3)  # M37：CI 下界 > 0、差 >= 0.0025、至少三折為正
                line += (f" | {'four guards vs ct104b rule' if '+' in new else 'plain vs M129 rule'}: "  # 加入這個比較的報表
                    f"{bal(rule_scores[new]):.4f} {dd['diff']:+.4f} [{dd['ci95'][0]:+.4f}, {dd['ci95'][1]:+.4f}] folds "  # 新規則分數、差與 95% 信賴區間
                    + " ".join(f"{e:+.4f}" for e in pf)  # 各折的差
                    + f" changed {float((A_ != B_).mean()):.3f} {'PASS' if good else 'no'}")  # 改動比例與是否通過
                out[f"{new} - {old}"] = {**dd, "per_fold": pf, "meets_m37": bool(good), "level": bal(rule_scores[new])}  # 存入報告
                if "+" in new:  # 加防護的比較
                    passes[var].append(bool(good))  # 記下是否通過 M37，供建檔規則使用
                    gdiff[var].append(float(dd["diff"]))  # 記下加防護後的差值
                    lv = "  ".join(f"{LEVELS[c]} {float((A_ - B_)[labels == c].mean()):+.4f}" for c in range(10))  # 依真實等級的得失
            print(line)  # 印出這個版本的比較結果
            print(f"        guarded, by true level: {lv}", flush=True)  # 印出加防護後依真實等級的得失
        rep[f"seeds_{seeds[0]}"] = out  # 存入報告
    choice = "L0" if all(passes["L0"]) else None  # L0 加四條防護在兩組種子都達 M37 才建檔
    print(f"REGISTERED BUILD RULE (amended composition): L0 under the four guards relative to the ct104b rule "  # 印出登錄建檔規則的判定
        f"{'meets' if choice else 'does not meet'} M37 on both seed sets -> {'build' if choice else 'NO FILE'}")  # 兩組種子是否都達 M37，以及建檔或不出檔
    rep["choice"] = choice  # 把建檔規則選中的版本記入報告
    (ROOT / "results/r_variants" / args.json).write_text(json.dumps(rep, indent=1, default=float))  # 寫出報告 JSON
    if choice is None or args.no_build:  # 不建檔的情況
        return  # 到此結束
    # ---------------------------------------------------------------- 測試端（輸入與 m129_bundle2.py 建出的完全相同）
    Xall = {k: np.concatenate([X012[v][k] for v in FOLDS]) for k in X012[FOLDS[0]]}  # 四折合起來的輸入（種子 0-2）
    coef = fit(Xall, labels, game_counts, np.concatenate([fold_inputs[v]["cw"] for v in FOLDS]), choice)  # 以四折全部資料擬合合併係數
    coef[15] = ((coef[10][0] + coef[20][0]) / 2, (coef[10][1] + coef[20][1]) / 2)  # 15 局題用 10 與 20 局係數的平均
    print("coefficients fitted on all four folds (seeds 0-2): "  # 印出測試端用的係數
        + " | ".join(f"n={s}: alpha {coef[s][0][0]:.2f}, beta "  # 每個題目局數的 alpha 與 beta 標題
            + " ".join(f"{k} {coef[s][0][1 + i]:+.2f}" for i, k in enumerate(NAMES)) + f", gamma {coef[s][0][7]:.2f}"  # 六個來源的 beta 與讀數的 gamma
            for s in SIZES))  # 走遍各題目局數
    pr = pd.read_csv(ROOT / "submission_rank_ct9_proba.csv", dtype={"question_id": str})  # 讀入 ct9 的基礎機率檔
    qids = pr.question_id.to_numpy()  # 測試題的題號
    ct9_proba = pr[[f"p_{lv}" for lv in LEVELS]].to_numpy(float)  # ct9 的十級基礎機率矩陣
    lev = np.array(LEVELS)  # 等級名稱陣列，供索引轉回名稱
    to_level_index = np.vectorize(b.RANK.get)  # 把等級名稱轉成索引的向量化函式
    sub = lambda k: pd.read_csv(ROOT / f"submission_rank_{k}.csv",  # noqa: E731  讀取既有提交檔的答案
        dtype=str).set_index("question_id").pred_rank.reindex(qids).to_numpy()  # 以題號為索引取預測等級並對齊 qids
    ct9_answers, c28, c44, c75u, c104b = (sub(k) for k in ("ct9", "ct28", "ct44", "ct75u", "ct104b"))  # 五個既有提交檔的答案
    locked = c28 != ct9_answers  # ct28 鎖定題：答案與 ct9 不同的題
    l28 = to_level_index(c28)  # ct28 答案的等級索引
    tqid = test_outputs["5e"]["qid"].astype(str)  # 測試端每局所屬的題號
    nq_t = pd.Series(tqid).value_counts().reindex(qids).to_numpy()  # 各題的局數
    Tq = np.array([b.TN[int(m)] for m in nq_t])[:, None]  # 依各題局數查出的測試端降溫係數
    pub = np.char.startswith(qids.astype(str), "pub_")  # Public 題遮罩
    Leq = pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, "enc", 0, 1, m3.R_ENC, 1)).groupby(  # 測試端編碼器證據（每題加總）
        test_outputs["enc"]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 依題號加總，沒有證據的題補 0

    def evidence_of(rec):  # 依配方表算測試端各來源的每題證據
        return mb7.evidence_table(rec, Leq, test_outputs, Tq, val_outputs, qids)  # 本體在 m137b_build.py 的 evidence_table（重複函式合併後的共用版本）

    def compose(base_proba, evidence_by_source):  # 重現 ct44 與 ct75u 的手工組成規則
        return mf.compose_rules(base_proba, evidence_by_source, l28, locked)  # 本體在 m110_fusion.py 的 compose_rules（重複函式合併後的共用版本）
    d44_0, fin_0 = compose(ct9_proba, evidence_of(rec0))  # 用原設定配方表、不經學出來的合併重建決策
    assert (lev[d44_0] == c44).all() and (lev[fin_0] == c75u).all()  # 檢查：必須逐題重現 ct44 與 ct75u
    print("checks: with the learned pool off the builder reproduces the files ct44 and ct75u")  # 回報重現檢查通過
    ti = np.flatnonzero(queries["qtest"] >= 0)  # 查詢表中屬於測試局的查詢列
    tgt = ti[queries["side"][ti] == 0]  # 只留本人側的查詢列
    tgt = tgt[np.argsort(queries["qtest"][tgt])]  # 依測試局列號排序，使順序對齊各局的題號
    assert len(tgt) == len(tqid) == 10000  # 確認本人側查詢與測試局同為 10000 列
    qpos = {x: i for i, x in enumerate(qids)}  # 題號到題目位置的對照
    gq = np.array([qpos[x] for x in tqid])  # 每個測試局對應到 800 題中的位置
    question_vecs = np.zeros((num_networks, 800, 128))  # 各網路的 800 題身分向量，先填 0 待加總
    for m in range(num_networks):  # 每個網路
        np.add.at(question_vecs[m], gq, query_vecs[m, tgt].astype(np.float64))  # 把各局向量加總到題目
    question_vecs /= np.maximum(np.linalg.norm(question_vecs, axis=2, keepdims=True), 1e-9)  # 正規化成單位向量
    lr, _, _ = la.reading(question_vecs,  # 以全體玩家網路（-1）的原型算長得像的人讀數
        [prototypes[m, 4].astype(np.float64) for m in range(num_networks)], plab, la.BE)  # 各網路第 4 組原型、玩家標籤與 BE 參數
    lr = lr - lr.mean(0, keepdims=True)  # 讀數置中：沿第 0 軸減去平均
    LQ2 = evidence_of(rec2)  # 測試端 m15 版配方表的各來源證據
    pool_inputs = {"logp": np.log(np.maximum(ct9_proba, 1e-12)), "R": lr, **{k: LQ2[k] for k in NAMES}}  # 測試端的合併輸入：ct9 對數機率、讀數與六個來源證據
    Pl = apply(coef, pool_inputs, nq_t.astype(int))  # 套用合併係數，得到測試題合併後的機率
    d_plain = np.where(locked, l28, np.asarray(b.decide(Pl), int))  # 合併後的期望分數決策，鎖定題維持 ct28
    fin_i = guard2(d_plain, to_level_index(c104b).astype(int))  # 套上相對於 ct104b 檔答案的四條防護
    fin = lev[fin_i]  # 決策索引轉回等級名稱
    assert (fin[locked] == c28[locked]).all()  # 確認鎖定題的答案不變
    c105 = sub("ct105")  # 讀入 ct105 的答案供比較
    print(f"guards: {int((lev[d_plain] != c104b).sum())} -> {int((fin != c104b).sum())} questions differ from ct104b; "  # 印出防護前後與 ct104b 不同的題數，以及與 ct105 的差異
        f"against ct105: {int((fin != c105).sum())} differ (Public {int(((fin != c105) & pub).sum())})")  # 與 ct105 不同的題數及其中 Public 題數
    for ref_name, o in (("ct104b", c104b), ("ct75u", c75u), ("ct44", c44), ("ct28", c28)):  # 與既有各檔比較
        ch = fin != o  # 答案與這個既有檔不同的題
        jj = np.abs(to_level_index(fin) - to_level_index(o))  # 兩檔答案相差的級數
        print(f"{args.name} vs {ref_name}: {int(ch.sum())} differ (Public {int((ch & pub).sum())}, Private "  # 印出不同的題數（分 Public／Private）與差幾級
            f"{int((ch & ~pub).sum())}); one level {int((jj == 1).sum())}, two or more {int((jj >= 2).sum())}")  # Private 題數、差一級與差兩級以上的題數
    print("predicted levels, ct104b -> " + args.name + ": "  # 各等級預測題數的變化
        + "  ".join(f"{lv}{int((c104b == lv).sum())}->{int((fin == lv).sum())}" for lv in LEVELS))  # 每個等級在 ct104b 與新檔中的題數
    kinds = pd.Series([f"{o}>{x}" for o, x in zip(c104b[fin != c104b], fin[fin != c104b])]).value_counts()  # 對 ct104b 的改動類別（舊答案>新答案）與各類題數
    print("kinds of changes against ct104b: " + ", ".join(f"{k} {v}" for k, v in kinds.items()))  # 印出各類改動的題數
    for i in np.flatnonzero(fin != c104b):  # 逐題列出改動
        print(f"    {qids[i]} ({int(nq_t[i])} games): ct9 {ct9_answers[i]}, ct75u {c75u[i]}, ct104b {c104b[i]} -> "  # 題號、局數與各檔答案
            f"{fin[i]}")  # 訊息結尾：新檔的答案
    f = ROOT / f"submission_rank_{args.name}.csv"  # 輸出檔路徑
    if f.exists():  # 不覆寫既有檔
        sys.exit(f"{f.name} exists already: nothing overwritten")  # 已存在就中止
    with open(f, "w", newline="") as fh:  # 寫出提交檔
        wr = csv.writer(fh, lineterminator="\n")  # 只用 LF 換行的 CSV 寫入器
        wr.writerow(["question_id", "pred_rank"])  # 寫入表頭
        wr.writerows(zip(qids, fin))  # 寫入每題的答案
    raw = f.read_bytes()  # 讀回剛寫出的檔案位元組
    md5 = hashlib.md5(raw).hexdigest()[:12]  # 計算 md5 前 12 碼
    print(f"{f.name} written (not copied to upload_next: the ledger back-test comes first), md5 {md5}; rows "  # 回報檔案與格式檢查
        f"{len(fin)}, LF only {b'\\r' not in raw}, levels valid {set(fin) <= set(LEVELS)}; variant {choice}")  # 列數、是否只有 LF、等級是否合法與變體
    rep["file"] = {"name": f.name, "md5": md5, "variant": choice, "differs_from_ct104b": qids[fin != c104b].tolist(),  # 檔案資訊寫入報告
        "public": int(((fin != c104b) & pub).sum()), "private": int(((fin != c104b) & ~pub).sum())}  # Public 與 Private 各有幾題不同
    (ROOT / "results/r_variants" / args.json).write_text(json.dumps(rep, indent=1, default=float))  # 重寫報告


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
