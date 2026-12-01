#!/usr/bin/env python
"""Section 4M M137b (2026-11-14): the learned log-linear pool of M137 - ablations, the cross-validation under ct104b's two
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
import torch  # 以 LBFGS 擬合合併係數

ROOT = Path.cwd()  # 以目前目錄為 repo 根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄的實驗模組可匯入
import m103_stability as m3  # noqa: E402  M103 的錨點證據計算與共用設定
import m110_fusion as mf  # noqa: E402  提供 ct75u 規則的決策
import m123_lookalike_sym as la  # noqa: E402  「長得像的人」讀數（M123）
from aicup.metric import LEVELS  # noqa: E402  十個等級的名稱
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  題目大小、類別平衡分數與成對差檢定

b, s2, mb, ES, FOLDS, REC, SM = m3.b, m3.s2, m3.mb, m3.ES, m3.FOLDS, m3.REC, m3.SM  # 沿用 M103 的模組、路徑、折、配方表與計分矩陣
CACHE = ROOT / "results/m84_cache"  # M84 快取的位置（查詢表與身分向量）
FIVE = ("v3", "v5", "s2", "s3c", "s3")  # 五個投票配方的名稱
NAMES = ("v44",) + FIVE  # 六個錨點來源：v44 加上五個投票配方
STAT = "m15"  # 分帶統計量採用 m15
W_FIN = {5: 0.5, 10: 0.5, 20: 0.1}  # 長得像的人讀數的手工權重，依題目局數
RIDGE = 1e-3  # 擬合係數時的 L2 收縮強度
DROPS = [(LEVELS.index("A"), None), (LEVELS.index("5D"), LEVELS.index("6D"))]  # 兩條防護：不移出 A、不做 5D→6D
VARIANTS = {"L": (True, True, True), "L0": (False, True, True), "L1": (False, False, True), "Lb": (True, False, False)}  # 各版本要學的項目：（偏移、alpha、來源權重）


def keep_old(d_new, d_old):  # 套用兩條防護：違反的改動還原成舊答案
    d = d_new.copy()  # 從新決策出發
    for o, w_ in DROPS:  # 逐條防護
        m = (d_old == o) & (d_new != d_old) if w_ is None else (d_old == o) & (d_new == w_)  # 找出違反這條防護的題目
        d[m] = d_old[m]  # 改回舊答案
    return d  # 回傳加防護後的決策


def fit(pool_inputs, y, game_counts, w, variant, steps=300):  # 依題目大小擬合一個版本的合併係數
    """{size: (theta [8] = alpha, six betas, gamma; offset [10])} of one variant."""
    use_b, use_a, use_s = VARIANTS[variant]  # 取出這個版本要學哪些項：偏移、alpha、來源權重
    out = {}  # 各題目大小的係數存放處
    free = torch.tensor([1.0 if use_a else 0.0] + [1.0 if use_s else 0.0] * 7, dtype=torch.float64)  # 遮罩：哪些係數可以離開初始值
    for size in SIZES:  # 每種題目大小各擬合一組
        m = game_counts == size  # 這個大小的題目
        base_logp, reading = torch.tensor(pool_inputs["logp"][m]), torch.tensor(pool_inputs["R"][m])  # 基礎對數機率與長得像的人讀數，轉成張量
        source_evidence = torch.stack([torch.tensor(pool_inputs[k][m]) for k in NAMES], 0)  # 六個來源的證據疊成一個張量
        true_levels, balance_weights = torch.tensor(y[m]), torch.tensor(w[m])  # 真實等級與類別平衡權重
        th0 = torch.tensor([1.0] + [1.0 if k == "v5" else 0.0 for k in NAMES] + [W_FIN[size]], dtype=torch.float64)  # 初始值＝手工規則（alpha 1、只有 v5 為 1、gamma 用手工權重）
        coef_delta = torch.zeros(8, dtype=torch.float64, requires_grad=True)  # 要學的 8 個係數增量，從 0 起步
        bias = torch.zeros(10, dtype=torch.float64, requires_grad=True)  # 要學的 10 維等級偏移，從 0 起步
        opt = torch.optim.LBFGS([coef_delta, bias], lr=0.5, max_iter=steps, line_search_fn="strong_wolfe")  # 以 LBFGS（強 Wolfe 線搜尋）同時最佳化係數增量與偏移

        def closure():  # LBFGS 每次評估損失時呼叫
            opt.zero_grad()  # 清除上一次的梯度
            th = th0 + free * coef_delta  # 目前的係數＝初始值加上可學部分的增量
            bb = bias if use_b else bias * 0.0  # 不學偏移的版本把偏移歸 0
            z = th[0] * base_logp + (th[1:7, None, None] * source_evidence).sum(0) + th[7] * reading + bb  # 對數線性合併的 logit
            loss = ((torch.nn.functional.cross_entropy(z, true_levels, reduction="none") * balance_weights).sum()  # 類別平衡交叉熵加上對初始值的 L2 收縮
                / balance_weights.sum() + RIDGE * (((free * coef_delta) ** 2).sum() + (bb ** 2).sum()))  # 除以權重總和，再加係數變動與偏移的 L2 項
            loss.backward()  # 反向傳播求梯度
            return loss  # 交給 LBFGS
        opt.step(closure)  # 執行最佳化
        out[size] = ((th0 + free * coef_delta).detach().numpy().copy(),  # 存下這個大小的係數與偏移
            (bias.detach().numpy().copy() if use_b else np.zeros(10)))  # 偏移：未啟用時填十個 0
    return out  # 回傳各大小的係數


def apply(coef, pool_inputs, game_counts):  # 以擬合的係數算出合併後的後驗
    P = np.zeros_like(pool_inputs["logp"])  # 輸出的後驗機率
    for s in sorted(set(int(x) for x in game_counts)):  # 逐一處理出現的題目大小
        m = game_counts == s  # 這個大小的題目遮罩
        th, bias = coef[s]  # 取出這個大小的係數與等級偏移
        z = th[0] * pool_inputs["logp"][m] + sum(th[1 + i] * pool_inputs[k][m]  # 合併的 logit
            for i, k in enumerate(NAMES)) + th[7] * pool_inputs["R"][m] + bias  # 六個來源證據、讀數項與偏移
        z = z - z.max(1, keepdims=True)  # 先減去每題的最大值，避免指數溢位
        e = np.exp(z)  # 取指數得到未正規化的機率
        P[m] = e / e.sum(1, keepdims=True)  # 正規化成後驗，完成數值穩定的 softmax
    return P  # 回傳後驗


def evidence_table(rec, Leq, test_outputs, cooling_factors, val_outputs, qids):  # 依配方表算測試端各來源的每題證據（M137b、M137f 的建檔流程共用）
    """rec 是配方表；回傳 {來源: 每題證據}。Leq、test_outputs、cooling_factors、val_outputs、qids 對應呼叫端 main 內的 Leq、test_outputs、Tq、val_outputs、qids（編碼器證據、測試端輸出、降溫係數、驗證端輸出、題號）。"""
    LQ = {}  # 各來源的每題證據
    for name in NAMES:  # 六個來源
        idn, enc, cc, temp, pi0, bmin, sc = rec[name]  # 拆開這個來源的配方設定
        Lq = pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, idn, cc, pi0, sc, bmin)).groupby(  # 測試端各局證據依題號加總，沒有證據的題補 0
            test_outputs[idn]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 依題號加總，沒有證據的題補 0
        LQ[name] = ((Lq + b.U_ENC * Leq) if enc else Lq) * (cooling_factors if temp else 1.0)  # 需要時加上編碼器證據並乘上降溫係數
    return LQ  # 回傳各來源證據


def score_reference_and_pool_rules(fold_inputs, seeds, X012):  # 計算參考規則與各合併版本的得分
    """main 中每組種子的計分段：備妥各折的合併輸入、記下三個參考規則的逐題得分，再交叉擬合各版本的合併並記錄加與不加防護的得分；回傳留給測試端擬合的 X012 與各規則得分 rule_scores。"""
    fold_pool_inputs, rule_scores = {}, {}  # 各折的合併輸入與各規則的逐題得分
    for fold in FOLDS:  # 每個驗證折
        f = fold_inputs[fold]  # 這一折準備好的輸入
        P = np.mean([np.load(ES / f"val{fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 基礎集成機率：C、T 兩種結構乘三個種子的平均
                for arm in s2.STD for s in seeds], axis=0)  # 走遍標準成員與這組種子後取平均
        fold_pool_inputs[fold] = {"logp": np.log(np.maximum(P, 1e-12)),  # 合併的輸入：基礎對數機率、讀數、配方表 2（五個配方用 m15）的六個來源證據
            "R": f["R"], **{k: f["Ls"][2][k] for k in NAMES}}  # 讀數與六個來源的證據
        d0, du = mf.rule75u(P, f["Ls"][0])  # ct75u 規則的決策（原設定的配方表）
        _, db = mf.rule75u(la.pooled(P, f["R"], f["wq"]), f["Ls"][2])  # M129 規則的決策：併入長得像的人讀數並用 m15 證據
        f["du"] = du  # 留下 ct75u 規則的答案，作為防護的基準
        for ref_name, d_ in (("m129_rule", db), ("ct104b_rule", keep_old(db, du)), ("ct75u_rule", du)):  # 三個參考規則
            rule_scores.setdefault(ref_name, []).append(SM[d_, f["y"]])  # 記錄逐題得分
    if seeds == (0, 1, 2):  # 提交用的種子組
        X012 = fold_pool_inputs  # 留給測試端擬合
    for var in VARIANTS:  # 每個版本
        for fold in FOLDS:  # 交叉擬合：輪流留出一折評估
            tr = [u for u in FOLDS if u != fold]  # 其餘三折當訓練折
            pool_inputs = {k: np.concatenate([fold_pool_inputs[u][k] for u in tr]) for k in fold_pool_inputs[fold]}  # 把三個訓練折的合併輸入接成訓練資料
            coef = fit(pool_inputs, np.concatenate([fold_inputs[u]["y"] for u in tr]),  # 擬合係數
                np.concatenate([fold_inputs[u]["n"] for u in tr]),  # 訓練折串接的每題局數
                np.concatenate([fold_inputs[u]["cw"] for u in tr]), var)  # 訓練折串接的類別權重與變體名稱
            ds = np.asarray(b.decide(apply(coef, fold_pool_inputs[fold], fold_inputs[fold]["n"])), int)  # 在留出折上以期望分數決策
            rule_scores.setdefault(var, []).append(SM[ds, fold_inputs[fold]["y"]])  # 記錄不加防護的逐題得分
            rule_scores.setdefault(var + "+guards",  # 記錄加防護（相對 ct75u 規則）後的逐題得分
                []).append(SM[keep_old(ds, fold_inputs[fold]["du"]), fold_inputs[fold]["y"]])  # 以防護後的決策對真實等級查得分表
    return X012, rule_scores  # 交回測試端用的輸入與各規則得分


def main():  # 主流程：交叉驗證、建檔規則、測試端建檔
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 建立參數解析器，說明取自 docstring 第一行
    ap.add_argument("--name", default="ct105")  # 參數：輸出檔名（預設 ct105）
    ap.add_argument("--no-build", action="store_true")  # 參數：只檢定不建檔
    ap.add_argument("--json", default="m137b_build.json")  # 參數：報告檔名
    args = ap.parse_args()  # 解析命令列參數
    pj = json.load(open(ROOT / "results/r_variants/m129_bundle2.json"))  # 讀入 M129 的結果檔
    scale = pj["density_ratio"]  # 取出 M129 算好的各 m15 來源密度比
    ids = [REC[k][0] for k in FIVE]  # 五個投票配方各自使用的識別器
    val_outputs, test_outputs, key_pid, used = b.sources(["5e", *ids, *[f"{x}~{STAT}" for x in ids]])  # 載入 5e 與五個識別器（各含 m15 版）的驗證端與測試端輸出
    rec0, rec2 = dict(REC), dict(REC)  # 兩套配方表：0＝原設定，2＝五個配方都用 m15（M129 的 A＝2）
    for k in FIVE:  # 五個投票配方
        idn, enc, use_cond_table, temp, pi0, bmin, _ = REC[k]  # 拆開這個配方的原設定
        rec2[k] = (f"{idn}~{STAT}", enc, use_cond_table, temp, pi0, bmin, float(scale[idn]))  # 改用 m15 來源並換上它的密度比
    fold_questions = {v: m3.load_fold(v) for v in FOLDS}  # 各驗證折的題目
    z = val_outputs["5e"]  # 5e 識別器的驗證端輸出
    row = {k: i for i, k in enumerate(z["key"])}  # 局鍵到列號的索引
    queries = np.load(CACHE / "queries.npz")  # 讀入 M84 快取的查詢表
    num_val_queries = int(queries["Q"])  # 驗證查詢數，本人側的查詢列由此起算
    players = queries["players"].astype(str)  # 訓練玩家清單
    plab = queries["plab"]  # 每位訓練玩家的等級
    pfold = pd.read_csv(ROOT / "splits/player_folds.csv",  # 每位訓練玩家所屬的折
        dtype=str).set_index("player_id").fold.astype(int).reindex(players).to_numpy()  # 以玩家編號取折號並對齊 players
    v_ = np.load(CACHE / f"var_{la.VAR}.npz")  # 讀入身分向量（S4e）的快取檔
    query_vecs, prototypes = v_["qvec"], v_["protos"]  # 各網路的查詢向量與玩家原型
    num_networks = query_vecs.shape[0]  # 身分網路的數目
    fold_inputs = {}  # 各折的輸入
    for fold in FOLDS:  # 逐一準備驗證折
        labels, game_counts, pid, qd = fold_questions[fold]  # 這一折題目的標籤、局數、玩家與題目表
        labels, game_counts, pid = np.asarray(labels), np.asarray(game_counts), np.asarray(pid)  # 標籤、局數、玩家轉成陣列，方便遮罩與索引
        game_keys = list(qd["game_keys"])  # 各題的局鍵
        cooling_factors = np.array([b.TN[int(m)] for m in game_counts])[:, None]  # 依題目局數的降溫係數
        recipe_evidence = {}  # 兩套配方表各來源的證據
        cache = {}  # 相同設定的證據只算一次的快取
        for A, rec in ((0, rec0), (2, rec2)):  # 兩套配方表
            recipe_evidence[A] = {}  # 這一套的各來源證據
            for name, spec in rec.items():  # 逐一配方
                if spec not in cache:  # 相同設定只算一次
                    idn, enc, use_cond_table, temp, pi0, bmin, sc = spec  # 拆開這個配方的設定
                    ev = m3.evidence(val_outputs[idn], fold, use_cond_table, pi0, bmin, sc)  # 折外校準的錨點證據
                    ee = m3.evidence(val_outputs["enc"], fold, 0, pi0, bmin, m3.R_ENC) if enc else {}  # 配方需要時才算編碼器證據，否則為空
                    L = np.stack([sum((ev.get(k, m3.Z10) + b.U_ENC * ee.get(k, m3.Z10) for k in g_), m3.Z10)  # 每題加總各局的錨點證據與編碼器證據
                            for g_ in game_keys])  # 逐題走遍它的各局鍵
                    cache[spec] = L * cooling_factors if temp else L  # 需要降溫的配方乘上降溫係數後存入快取
                recipe_evidence[A][name] = cache[spec]  # 存入這個配方
        qi = np.concatenate([np.full(sum(k in row for k in g_), j) for j, g_ in enumerate(game_keys)])  # 每個有查詢列的局所屬的題號
        gi = np.concatenate([[row[k] for k in g_ if k in row] for g_ in game_keys]).astype(int)  # 這些局在查詢表中的列號
        cand = np.flatnonzero(pfold != fold)  # 候選人排除驗證折玩家
        question_vecs = np.zeros((num_networks, len(labels), 128))  # 各網路每題的身分向量，先填 0
        for m in range(num_networks):  # 每個網路
            np.add.at(question_vecs[m], qi, query_vecs[m, num_val_queries + gi].astype(np.float64))  # 把本人側的局向量加總到題目
        question_vecs /= np.maximum(np.linalg.norm(question_vecs, axis=2, keepdims=True), 1e-9)  # 正規化成單位向量
        lr_, _, _ = la.reading(question_vecs, [prototypes[m, fold - 1][cand].astype(np.float64)  # 長得像的人讀數：對其他折訓練玩家的原型
                for m in range(num_networks)], plab[cand], la.BE)  # 走遍各網路，附候選人標籤與 BE 參數
        cw = np.zeros(len(labels))  # 類別平衡權重
        for s in SIZES:  # 每種題目大小
            for c in range(10):  # 每個等級
                m = (game_counts == s) & (labels == c)  # 該大小、該等級的題目
                cw[m] = 1.0 / max(int(m.sum()), 1)  # 權重＝該大小該等級題數的倒數
        fold_inputs[fold] = dict(y=labels, n=game_counts, pid=pid, Ls=recipe_evidence,  # 存下這一折的輸入（讀數先置中）
            R=lr_ - lr_.mean(0, keepdims=True), wq=np.array([W_FIN[int(m)] for m in game_counts]), cw=cw)  # 置中的讀數、各題的讀數權重與類別權重
        print(f"fold {fold}: inputs ready ({len(labels)} questions)", flush=True)  # 回報進度
    fold_labels = [fold_inputs[v]["y"] for v in FOLDS]  # 各折的標籤，供逐折算類別平衡分數
    fold_game_counts = [fold_inputs[v]["n"] for v in FOLDS]  # 各折的題目局數，供逐折算類別平衡分數
    labels, game_counts, pid = (np.concatenate([fold_inputs[v][k] for v in FOLDS]) for k in ("y", "n", "pid"))  # 合併四折的標籤、局數與玩家
    rep = {}  # 準備報告
    passes = {k: [] for k in VARIANTS}  # 各版本在兩組種子是否通過的紀錄
    gdiff = {k: [] for k in VARIANTS}  # 各版本加防護後的差值紀錄
    X012 = None  # 種子 0-2 的合併輸入，稍後留給測試端擬合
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
                A_, B_ = np.concatenate(rule_scores[new]), np.concatenate(rule_scores[old])  # 新規則與舊規則四折合併的逐題得分
                dd = paired_diff(A_, B_, labels, pid, game_counts, sizes=SIZES, n=5000)  # 成對差與信賴區間
                pf = [float(balanced_mean_over_n(x, yy, nn, sizes=SIZES) - balanced_mean_over_n(c, yy, nn, sizes=SIZES))  # 各折的差
                    for x, c, yy, nn in zip(rule_scores[new], rule_scores[old], fold_labels, fold_game_counts)]  # 逐折配對新舊規則得分、標籤與局數
                good = (dd["ci95"][0] > 0) and (dd["diff"] >= 0.0025) and (sum(e > 0 for e in pf) >= 3)  # M37：CI 下界 > 0、差 >= 0.0025、至少三折為正
                line += (f" | {'guarded vs ct104b rule' if '+' in new else 'plain vs M129 rule'}: "  # 加入這個比較的報表
                    f"{bal(rule_scores[new]):.4f} {dd['diff']:+.4f} [{dd['ci95'][0]:+.4f}, {dd['ci95'][1]:+.4f}] folds "  # 新規則分數、差與 95% 信賴區間
                    + " ".join(f"{e:+.4f}" for e in pf)  # 各折的差
                    + f" changed {float((A_ != B_).mean()):.3f} {'PASS' if good else 'no'}")  # 改動比例與是否通過
                out[f"{new} - {old}"] = {**dd, "per_fold": pf, "meets_m37": bool(good), "level": bal(rule_scores[new])}  # 存入報告
                if "+" in new:  # 加防護的比較
                    passes[var].append(bool(good))  # 記下這組種子是否通過，供建檔規則使用
                    gdiff[var].append(float(dd["diff"]))  # 記下加防護後的差值，供比較 L 與 L0
                    lv = "  ".join(f"{LEVELS[c]} {float((A_ - B_)[labels == c].mean()):+.4f}" for c in range(10))  # 依真實等級的得失
            print(line)  # 印出這個版本的報表行
            print(f"        guarded, by true level: {lv}", flush=True)  # 印出加防護後依真實等級的得失
        rep[f"seeds_{seeds[0]}"] = out  # 存入報告
    choice = None  # 預設不建檔
    if all(passes["L0"]):  # L0 加防護在兩組種子都達 M37
        choice = "L0"  # 以 L0 建檔
    if all(passes["L"]) and all(g - h >= 0.002 for g, h in zip(gdiff["L"], gdiff["L0"])):  # L 也通過且兩組種子都比 L0 多 >= 0.002
        choice = "L"  # 改用 L
    print(f"REGISTERED BUILD RULE: L0 under the guards {'meets' if all(passes['L0']) else 'does not meet'} M37 on both "  # 印出登錄建檔規則的判定
        f"seed sets; L {'meets' if all(passes['L']) else 'does not meet'} it; L minus L0 under the guards "  # 兩組種子上 L 是否達標，再接差值的標題
          + " / ".join(f"{g - h:+.4f}" for g, h in zip(gdiff["L"], gdiff["L0"]))  # 接上 L 減 L0 的差與結論
          + f" -> {'build ' + choice if choice else 'NO FILE'}")  # 結論：建哪個變體或不出檔
    rep["choice"] = choice  # 把建檔的選擇記入報告
    (ROOT / "results/r_variants" / args.json).write_text(json.dumps(rep, indent=1, default=float))  # 寫出報告 JSON
    if choice is None or args.no_build:  # 不建檔的情況
        return  # 到此結束
    # ---------------------------------------------------------------- 測試端（輸入與 m129_bundle2.py 建出的完全相同）
    Xall = {k: np.concatenate([X012[v][k] for v in FOLDS]) for k in X012[FOLDS[0]]}  # 四折合起來的輸入（種子 0-2）
    coef = fit(Xall, labels, game_counts, np.concatenate([fold_inputs[v]["cw"] for v in FOLDS]), choice)  # 以四折全部擬合選定版本的係數
    coef[15] = ((coef[10][0] + coef[20][0]) / 2, (coef[10][1] + coef[20][1]) / 2)  # 15 局題用 10 與 20 局係數的平均
    print("coefficients fitted on all four folds (seeds 0-2): "  # 印出測試端用的係數
        + " | ".join(f"n={s}: alpha {coef[s][0][0]:.2f}, beta "  # 每個題目局數的 alpha 與 beta 標題
            + " ".join(f"{k} {coef[s][0][1 + i]:+.2f}" for i, k in enumerate(NAMES)) + f", gamma {coef[s][0][7]:.2f}"  # 六個來源的 beta 與讀數的 gamma
            for s in SIZES))  # 走遍各題目局數
    pr = pd.read_csv(ROOT / "submission_rank_ct9_proba.csv", dtype={"question_id": str})  # 讀入 ct9 的基礎機率檔
    qids = pr.question_id.to_numpy()  # 測試題的題號，作為各表的順序
    ct9_proba = pr[[f"p_{lv}" for lv in LEVELS]].to_numpy(float)  # ct9 的十級基礎機率
    lev = np.array(LEVELS)  # 等級名稱陣列，用來把索引轉回等級
    to_level_index = np.vectorize(b.RANK.get)  # 把等級名稱轉成索引的向量化函式
    sub = lambda k: pd.read_csv(ROOT / f"submission_rank_{k}.csv",  # noqa: E731  讀取既有提交檔的答案
        dtype=str).set_index("question_id").pred_rank.reindex(qids).to_numpy()  # 以題號為索引取預測等級並對齊 qids
    ct9_answers, c28, c44, c75u, c104b = (sub(k) for k in ("ct9", "ct28", "ct44", "ct75u", "ct104b"))  # 既有各提交檔的答案
    locked = c28 != ct9_answers  # ct28 鎖定題：答案與 ct9 不同的題
    l28 = to_level_index(c28)  # ct28 答案的等級索引
    tqid = test_outputs["5e"]["qid"].astype(str)  # 測試端每局所屬的題號
    nq_t = pd.Series(tqid).value_counts().reindex(qids).to_numpy()  # 各題的局數
    Tq = np.array([b.TN[int(m)] for m in nq_t])[:, None]  # 依題目局數的降溫係數
    pub = np.char.startswith(qids.astype(str), "pub_")  # Public 題的遮罩
    Leq = pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, "enc", 0, 1, m3.R_ENC, 1)).groupby(  # 測試端編碼器證據（每題加總）
        test_outputs["enc"]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 依題號加總，沒有證據的題補 0

    def evidence_of(rec):  # 依配方表算測試端各來源的每題證據
        return evidence_table(rec, Leq, test_outputs, Tq, val_outputs, qids)  # 本體在本檔的 evidence_table（重複函式合併後的共用版本）

    def compose(base_proba, evidence_by_source):  # 重現 ct44 與 ct75u 的手工組成規則
        return mf.compose_rules(base_proba, evidence_by_source, l28, locked)  # 本體在 m110_fusion.py 的 compose_rules（重複函式合併後的共用版本）
    d44_0, fin_0 = compose(ct9_proba, evidence_of(rec0))  # 用原設定的配方表重跑手工組成規則
    assert (lev[d44_0] == c44).all() and (lev[fin_0] == c75u).all()  # 檢查：不用學出來的合併時要逐題重現 ct44 與 ct75u
    print("checks: with the learned pool off the builder reproduces the files ct44 and ct75u")  # 回報重現檢查通過
    ti = np.flatnonzero(queries["qtest"] >= 0)  # 查詢表中屬於測試局的查詢列
    tgt = ti[queries["side"][ti] == 0]  # 只留本人側的查詢列
    tgt = tgt[np.argsort(queries["qtest"][tgt])]  # 依測試局索引排序，與測試端輸出同序
    assert len(tgt) == len(tqid) == 10000  # 確認測試局恰為 10000 局
    qpos = {x: i for i, x in enumerate(qids)}  # 題號到題目位置的索引
    gq = np.array([qpos[x] for x in tqid])  # 每個測試局對應到 800 題中的哪一題
    question_vecs = np.zeros((num_networks, 800, 128))  # 各網路每題的身分向量，先填 0
    for m in range(num_networks):  # 每個網路
        np.add.at(question_vecs[m], gq, query_vecs[m, tgt].astype(np.float64))  # 把各局向量加總到題目
    question_vecs /= np.maximum(np.linalg.norm(question_vecs, axis=2, keepdims=True), 1e-9)  # 正規化成單位向量
    lr, _, _ = la.reading(question_vecs,  # 以全體玩家網路（-1）的原型算長得像的人讀數
        [prototypes[m, 4].astype(np.float64) for m in range(num_networks)], plab, la.BE)  # 各網路第 4 組原型、玩家標籤與 BE 參數
    lr = lr - lr.mean(0, keepdims=True)  # 讀數置中，與驗證端的作法一致
    LQ2 = evidence_of(rec2)  # 測試端各來源的每題證據（m15 版）
    pool_inputs = {"logp": np.log(np.maximum(ct9_proba, 1e-12)), "R": lr, **{k: LQ2[k] for k in NAMES}}  # 測試端的合併輸入：基礎對數機率、讀數與六個來源證據
    Pl = apply(coef, pool_inputs, nq_t.astype(int))  # 以擬合的係數算測試端合併後的後驗
    d_plain = np.where(locked, l28, np.asarray(b.decide(Pl), int))  # 以期望分數決策，鎖定題維持 ct28 的答案
    fin_i = keep_old(d_plain, fin_0)  # 套上相對於 ct75u 的兩條防護
    fin = lev[fin_i]  # 等級索引轉回等級名稱
    assert (fin[locked] == c28[locked]).all()  # 確認鎖定題不變
    np.savez(ROOT / "results/r_variants/m137_test_posterior.npz", qid=qids, learned=Pl, base=ct9_proba)  # 存下測試端的後驗
    print(f"guards: {int((lev[d_plain] != c75u).sum())} -> {int((fin != c75u).sum())} questions differ from ct75u")  # 防護前後與 ct75u 不同的題數
    for ref_name, o in (("ct104b", c104b), ("ct75u", c75u), ("ct44", c44), ("ct28", c28)):  # 與既有各檔比較
        ch = fin != o  # 與這個既有檔答案不同的題
        jj = np.abs(to_level_index(fin) - to_level_index(o))  # 每題與既有檔差幾級
        print(f"{args.name} vs {ref_name}: {int(ch.sum())} differ (Public {int((ch & pub).sum())}, Private "  # 印出不同的題數（分 Public、Private）與差幾級
            f"{int((ch & ~pub).sum())}); one level {int((jj == 1).sum())}, two or more {int((jj >= 2).sum())}")  # Private 題數、差一級與差兩級以上的題數
    print("predicted levels, ct104b -> " + args.name + ": "  # 各等級預測題數的變化
        + "  ".join(f"{lv}{int((c104b == lv).sum())}->{int((fin == lv).sum())}" for lv in LEVELS))  # 每個等級在 ct104b 與新檔中的題數
    kinds = pd.Series([f"{o}>{x}" for o, x in zip(c104b[fin != c104b], fin[fin != c104b])]).value_counts()  # 統計對 ct104b 的改動類別（舊答案>新答案）
    print("kinds of changes against ct104b: " + ", ".join(f"{k} {v}" for k, v in kinds.items()))  # 印出對 ct104b 的改動類別與各類題數
    for i in np.flatnonzero(fin != c104b):  # 逐題列出改動
        print(f"    {qids[i]} ({int(nq_t[i])} games): ct9 {ct9_answers[i]}, ct75u {c75u[i]}, ct104b {c104b[i]} -> "  # 題號、局數與各檔答案
            f"{fin[i]}")  # 訊息結尾：新檔的答案
    f = ROOT / f"submission_rank_{args.name}.csv"  # 輸出檔路徑
    if f.exists():  # 不覆寫既有檔
        sys.exit(f"{f.name} exists already: nothing overwritten")  # 已存在就中止
    with open(f, "w", newline="") as fh:  # 寫出提交檔
        wr = csv.writer(fh, lineterminator="\n")  # CSV 寫入器，只用 LF 換行
        wr.writerow(["question_id", "pred_rank"])  # 寫入表頭
        wr.writerows(zip(qids, fin))  # 寫入每題的題號與答案
    raw = f.read_bytes()  # 讀回剛寫出的檔案內容
    md5 = hashlib.md5(raw).hexdigest()[:12]  # 計算 md5 前 12 碼
    print(f"{f.name} written (not copied to upload_next: the ledger back-test comes first), md5 {md5}; rows "  # 回報檔案與格式檢查
        f"{len(fin)}, LF only {b'\\r' not in raw}, levels valid {set(fin) <= set(LEVELS)}; variant {choice}")  # 列數、是否只有 LF、等級是否合法與變體
    rep["file"] = {"name": f.name, "md5": md5, "variant": choice, "differs_from_ct104b": qids[fin != c104b].tolist(),  # 檔案資訊寫入報告
        "public": int(((fin != c104b) & pub).sum()), "private": int(((fin != c104b) & ~pub).sum())}  # Public 與 Private 各有幾題不同
    (ROOT / "results/r_variants" / args.json).write_text(json.dumps(rep, indent=1, default=float))  # 重寫報告


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
