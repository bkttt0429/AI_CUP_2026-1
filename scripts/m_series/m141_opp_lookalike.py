#!/usr/bin/env python
"""Section 4M M141 (2026-11-15): the opponent-side look-alike reading as a new input of the learned pool (design doc M141).

Reading: every even game's opponent-side identity vector (var_S4e) against the prototypes of the labelled training players
(m123's reading: balanced level weights, sharpness 20) -> a log distribution over the ten levels; a question takes the mean over
its even games, centred per level over the questions. The pool of M137 (L0: alpha, six betas, gamma) gets one more coefficient
per question size. Composition: the four guards relative to the current final's rule (ct106 = L0 + guards relative to the
ct104b rule). Registered: the pool with the new input against the ct106 rule, M37 on seeds 0-2 and 6-8. On a pass the test-side
file is built (ct28's locked answers untouched, guards relative to ct106's answers; never overwrites).

  python -I scripts/m_series/m141_opp_lookalike.py [--name ct107] [--no-build]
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
import m137b_build as mb7  # noqa: E402  匯入 M137b 的合併擬合、防護與共用設定
import m137f_build2 as mf7  # noqa: E402  匯入 M137e 修訂後的四條防護（guard2）
from aicup.metric import LEVELS  # noqa: E402  十個等級的名稱
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  題目大小、類別平衡分數與成對差檢定

m3, mf, la, b, s2, mb, ES, FOLDS, REC, SM = (mb7.m3, mb7.mf, mb7.la,  # 沿用 M137b 匯入的模組與設定
    mb7.b, mb7.s2, mb7.mb, mb7.ES, mb7.FOLDS, mb7.REC, mb7.SM)  # 其餘模組、資料夾、折、記錄表與得分表
NAMES, FIVE, STAT, W_FIN, CACHE, RIDGE = mb7.NAMES, mb7.FIVE, mb7.STAT, mb7.W_FIN, mb7.CACHE, mb7.RIDGE  # 沿用 M137b 的來源名稱、權重、快取位置與收縮強度
EXTRA = ("Ro",)  # 新的輸入，每種題目大小各一個係數（初始 0）


def fit(pool_inputs, y, num_games, w, extra, steps=300):  # 擬合含額外輸入的 L0 合併係數
    """{size: theta = alpha, six betas, gamma, one per extra input} (no level offset: the L0 pool)."""
    out = {}  # 各大小的係數
    for question_size in SIZES:  # 每種題目大小各擬合一組
        m = num_games == question_size  # 這個大小的題目
        base_logp, own_reading = torch.tensor(pool_inputs["logp"][m]), torch.tensor(pool_inputs["R"][m])  # 這個大小題目的基礎對數機率與本人側讀數
        source_evidence = torch.stack([torch.tensor(pool_inputs[k][m]) for k in NAMES], 0)  # 六個來源的證據疊成一個張量
        extra_inputs = [torch.tensor(pool_inputs[k][m]) for k in extra]  # 各個額外輸入
        target_levels, class_weights = torch.tensor(y[m]), torch.tensor(w[m])  # 真實等級與類別平衡權重
        th0 = torch.tensor([1.0] + [1.0 if k == "v5" else 0.0 for k in NAMES]  # 初始值＝手工規則，額外輸入的係數從 0 開始
            + [W_FIN[question_size]] + [0.0] * len(extra), dtype=torch.float64)  # 讀數的手工權重，額外輸入補 0
        coef_delta = torch.zeros(len(th0), dtype=torch.float64, requires_grad=True)  # 要學的係數增量（沒有偏移）
        opt = torch.optim.LBFGS([coef_delta], lr=0.5, max_iter=steps, line_search_fn="strong_wolfe")  # 以 LBFGS（強 Wolfe 線搜尋）最佳化係數增量

        def closure():  # LBFGS 每次評估損失時呼叫
            opt.zero_grad()  # 清除上一次的梯度
            th = th0 + coef_delta  # 目前的係數＝初始值加上增量
            z = th[0] * base_logp + (th[1:7, None, None] * source_evidence).sum(0) + th[7] * own_reading  # 原有輸入的合併 logit
            for i, e in enumerate(extra_inputs):  # 逐一加入額外輸入
                z = z + th[8 + i] * e  # 乘上各自的係數
            loss = (torch.nn.functional.cross_entropy(z, target_levels, reduction="none")  # 類別平衡交叉熵加上 L2 收縮
                * class_weights).sum() / class_weights.sum() + RIDGE * (coef_delta ** 2).sum()  # 乘類別權重後正規化，再加係數變動的 L2 項
            loss.backward()  # 反向傳播求梯度
            return loss  # 交給 LBFGS
        opt.step(closure)  # 執行最佳化
        out[question_size] = (th0 + coef_delta).detach().numpy().copy()  # 存下這個大小的係數
    return out  # 回傳各大小的係數


def apply(coef, pool_inputs, num_games, extra):  # 以擬合的係數算出合併後驗（含額外輸入）
    P = np.zeros_like(pool_inputs["logp"])  # 輸出的後驗機率
    for s in sorted(set(int(x) for x in num_games)):  # 逐一處理出現的題目大小
        m = num_games == s  # 這個大小的題目
        th = coef[s]  # 這個大小擬合出的係數
        z = th[0] * pool_inputs["logp"][m] + sum(th[1 + i] * pool_inputs[k][m]  # 合併的 logit（含額外輸入）
            for i, k in enumerate(NAMES)) + th[7] * pool_inputs["R"][m] + sum(th[8 + i] * pool_inputs[k][m]  # 六個來源證據、讀數項，再開始額外輸入的加總
            for i, k in enumerate(extra))  # 走遍額外輸入，係數從第 8 個起
        z = z - z.max(1, keepdims=True)  # 每題減去最大值，避免指數溢位
        e = np.exp(z)  # 取指數
        P[m] = e / e.sum(1, keepdims=True)  # 正規化成機率，完成數值穩定的 softmax
    return P  # 回傳後驗


def opp_reading(vecs, protos, labels, beta, owner, n_q, use):  # 對手側讀數：每題取可用各局讀數的平均
    """[n_q, 10]: per question the mean over its used games of the per-game log reading of the opponent-side vectors (zeros when
    a question has no used game). vecs [members, G, 128] unit vectors, owner [G] question index, use [G] bool."""
    lr, _, _ = la.reading(vecs[:, use], protos, labels, beta)  # 只對可用的局逐局讀數
    out = np.zeros((n_q, 10))  # 每題的讀數總和，先填 0
    cnt = np.zeros(n_q)  # 每題的可用局數，先填 0
    np.add.at(out, owner[use], lr)  # 依題目加總各局的讀數
    np.add.at(cnt, owner[use], 1.0)  # 依題目累計可用局數
    return out / np.maximum(cnt, 1.0)[:, None], cnt  # 回傳每題的平均與可用局數


def prepare_pool_inputs_by_fold(fold_inputs, seeds, inputs_by_fold, rule_scores):  # 備妥各折的合併輸入與基準答案
    """main 中每組種子的準備段：逐一驗證折組出合併的輸入（含三種對手側讀數），算出 ct104b 規則的答案並記下其逐題得分，沒有回傳值。"""
    for val_fold in FOLDS:  # 每個驗證折
        f = fold_inputs[val_fold]  # 這一折準備好的輸入
        P = np.mean([np.load(ES / f"val{val_fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 基礎集成機率：C、T 兩種結構乘三個種子的平均
                for arm in s2.STD for s in seeds], axis=0)  # 走遍標準成員與這組種子後取平均
        inputs_by_fold[val_fold] = {"logp": np.log(np.maximum(P, 1e-12)), "R": f["R"],  # 合併的輸入（含三種對手側讀數）
            "Ro": f["Ro"], "Ro50": f["Ro50"], "Ro1": f["Ro1"], **{k: f["Ls"][2][k] for k in NAMES}}  # 三種對手側讀數與六個來源的證據
        base_decision, du = mf.rule75u(P, f["Ls"][0])  # 原配方表下的基礎決策與 ct75u 規則答案
        _, db = mf.rule75u(la.pooled(P, f["R"], f["wq"]), f["Ls"][2])  # 併入本人側讀數後、m15 配方表下的 ct75u 規則答案
        f["dc"] = mb7.keep_old(db, du)  # 兩者以 keep_old 組合成 ct104b 規則的答案
        rule_scores.setdefault("ct104b rule", []).append(SM[f["dc"], f["y"]])  # 記錄 ct104b 規則的得分


def crossfit_variant_scores(VARI, inputs_by_fold, fold_inputs, coefs, rule_scores):  # 交叉擬合各版本並記錄得分
    """main 中每組種子的交叉擬合段：對每個版本輪流留出一折擬合合併係數並決策，基準版本得出 ct106 規則的答案，其餘版本記下加防護與不加防護的逐題得分，係數存進 coefs，沒有回傳值。"""
    for name, extra in VARI.items():  # 每個版本
        for val_fold in FOLDS:  # 交叉擬合：輪流留出一折評估
            tr = [u for u in FOLDS if u != val_fold]  # 其餘三折當訓練折
            pool_inputs = {k: np.concatenate([inputs_by_fold[u][k] for u in tr]) for k in inputs_by_fold[val_fold]}  # 把三折的輸入接成訓練資料
            coef = fit(pool_inputs, np.concatenate([fold_inputs[u]["y"] for u in tr]),  # 用三折的標籤、局數與類別平衡權重擬合係數
                np.concatenate([fold_inputs[u]["n"] for u in tr]),  # 訓練折串接的每題局數
                np.concatenate([fold_inputs[u]["cw"] for u in tr]), extra)  # 訓練折串接的類別權重與額外輸入名稱
            coefs[(name, val_fold)] = coef  # 保存這個版本、這一折的係數
            ds = np.asarray(b.decide(apply(coef, inputs_by_fold[val_fold], fold_inputs[val_fold]["n"], extra)), int)  # 在留出折上以期望分數決策
            if not extra:  # 基準版本
                fold_inputs[val_fold]["d106"] = mf7.guard2(ds, fold_inputs[val_fold]["dc"])  # 加四條防護（相對 ct104b 規則）＝ct106 規則的答案
                rule_scores.setdefault(name,  # 記錄基準版本在留出折的逐題得分
                    []).append(SM[fold_inputs[val_fold]["d106"], fold_inputs[val_fold]["y"]])  # 以 ct106 規則的決策對真實等級查得分表
            else:  # 加了新輸入的版本
                rule_scores.setdefault(name,  # 相對於 ct106 規則加防護後的逐題得分
                    []).append(SM[mf7.guard2(ds, fold_inputs[val_fold]["d106"]), fold_inputs[val_fold]["y"]])  # 以防護後的決策對真實等級查得分表
                rule_scores.setdefault(name + " (plain)", []).append(SM[ds, fold_inputs[val_fold]["y"]])  # 不加防護的逐題得分，另存 (plain)


def main():  # 主流程：交叉驗證、登錄判定、測試端建檔
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 建立參數解析器，說明取模組說明的第一行
    ap.add_argument("--name", default="ct107")  # --name：輸出檔名（預設 ct107）
    ap.add_argument("--no-build", action="store_true")  # --no-build：只檢定不建檔
    ap.add_argument("--json", default="m141_opp_lookalike.json")  # --json：報告檔名
    args = ap.parse_args()  # 解析命令列參數
    pj = json.load(open(ROOT / "results/r_variants/m129_bundle2.json"))  # 讀入 M129 的結果檔
    scale = pj["density_ratio"]  # 取出 M129 算好的各 m15 來源密度比
    ids = [REC[k][0] for k in FIVE]  # 五個配方各自使用的識別器名稱
    val_outputs, test_outputs, key_pid, used = b.sources(["5e", *ids, *[f"{x}~{STAT}" for x in ids]])  # 載入 5e 與五個配方的識別器（各含 m15 版）的輸出
    rec0, rec2 = dict(REC), dict(REC)  # 兩套配方表：原設定與五個配方改用 m15
    for k in FIVE:  # 五個投票配方
        idn, enc, class_cond, temp, pi0, bmin, _ = REC[k]  # 取出這個配方的原設定（原本的密度比不用）
        rec2[k] = (f"{idn}~{STAT}", enc, class_cond, temp, pi0, bmin, float(scale[idn]))  # 改用 m15 來源並換上它的密度比
    fold_questions = {v: m3.load_fold(v) for v in FOLDS}  # 各驗證折的題目
    z = val_outputs["5e"]  # 5e 來源的輸出，局鍵與讓子資訊都取自它
    row = {k: i for i, k in enumerate(z["key"])}  # 局鍵索引：對局鍵對應到列號
    query_table = np.load(CACHE / "queries.npz")  # 讀入查詢表
    games_per_side = int(query_table["Q"])  # 查詢表中每一側的局數 Q
    hd_val = np.asarray(z["hd"])  # 每局的讓子級別（HD：0 互先、1 讓先、2 以上讓子）
    assert np.array_equal(query_table["qkey"][:games_per_side].astype(str),  # 確認查詢表的排列：先對手側、再本人側
        z["key"]) and (query_table["side"][:games_per_side]  # 前段的鍵須與 z 的鍵一致，且前段的 side
        == 1).all() and (query_table["side"][games_per_side:2 * games_per_side]  # 前段須為 1（對手側），再取後段的 side
        == 0).all(), "queries: the first Q entries must be the opponent side, the next Q the target side"  # 後段須為 0（本人側）；不符時的錯誤訊息
    players = query_table["players"].astype(str)  # 訓練玩家的編號
    plab = query_table["plab"]  # 各訓練玩家的等級
    pfold = pd.read_csv(ROOT / "splits/player_folds.csv",  # 各訓練玩家所屬的折
        dtype=str).set_index("player_id").fold.astype(int).reindex(players).to_numpy()  # 以玩家編號取折號並對齊 players
    v_ = np.load(CACHE / f"var_{la.VAR}.npz")  # 讀入身分向量（S4e）的快取檔
    query_vecs, cached_protos = v_["qvec"], v_["protos"]  # 查詢向量與原型
    num_members = query_vecs.shape[0]  # 身分向量的網路（成員）數
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=2, keepdims=True), 1e-9)  # noqa: E731  正規化成單位向量
    fold_inputs = {}  # 各折的輸入
    for val_fold in FOLDS:  # 逐一準備驗證折
        labels, num_games, pid, qd = fold_questions[val_fold]  # 本折題目的標籤、局數、玩家與題目資料
        labels, num_games, pid = np.asarray(labels), np.asarray(num_games), np.asarray(pid)  # 標籤、局數、玩家都轉成陣列
        q_game_keys = list(qd["game_keys"])  # 各題的局鍵
        temper_coef = np.array([b.TN[int(m)] for m in num_games])[:, None]  # 依每題局數查出的降溫係數
        recipe_evidence = {}  # 兩套配方表的各來源證據
        cache = {}  # 相同設定的證據快取，避免重算
        for A, rec in ((0, rec0), (2, rec2)):  # 兩套配方表
            recipe_evidence[A] = {}  # 這一套的各來源證據
            for name, spec in rec.items():  # 逐一配方
                if spec not in cache:  # 相同設定只算一次
                    idn, enc, class_cond, temp, pi0, bmin, density_scale = spec  # 拆出這個配方的識別器、編碼器開關與校準設定
                    ev = m3.evidence(val_outputs[idn], val_fold, class_cond, pi0, bmin, density_scale)  # 折外校準的錨點證據（每局）
                    ee = m3.evidence(val_outputs["enc"], val_fold, 0, pi0, bmin, m3.R_ENC) if enc else {}  # 配方有用編碼器時的編碼器證據，否則為空
                    L = np.stack([sum((ev.get(k, m3.Z10) + b.U_ENC * ee.get(k, m3.Z10) for k in g_), m3.Z10)  # 每題加總各局的錨點證據與加權的編碼器證據
                            for g_ in q_game_keys])  # 逐題走遍它的各局鍵
                    cache[spec] = L * temper_coef if temp else L  # 需要時乘上降溫係數，存入快取
                recipe_evidence[A][name] = cache[spec]  # 存入這個配方
        game_question = np.concatenate([np.full(sum(k in row for k in g_), j) for j, g_ in enumerate(q_game_keys)])  # 每局所屬的題號（只算查得到的局）
        game_row = np.concatenate([[row[k] for k in g_ if k in row] for g_ in q_game_keys]).astype(int)  # 每局在查詢表中的列
        cand = np.flatnonzero(pfold != val_fold)  # 候選人：排除驗證折玩家後的訓練玩家
        own_side_vecs = np.zeros((num_members, len(labels), 128))  # 每題本人側的向量總和，各網路一份，先填 0
        for m in range(num_members):  # 每個網路
            np.add.at(own_side_vecs[m], game_question, query_vecs[m, games_per_side + game_row].astype(np.float64))  # 把本人側的局向量加總到題目
        own_side_vecs /= np.maximum(np.linalg.norm(own_side_vecs, axis=2, keepdims=True), 1e-9)  # 正規化成單位向量
        protos = [cached_protos[m, val_fold - 1][cand].astype(np.float64) for m in range(num_members)]  # 各成員中留出第 val_fold 折的網路對其他折訓練玩家的原型
        lr_, _, _ = la.reading(own_side_vecs, protos, plab[cand], la.BE)  # 本人側的長得像的人讀數
        ov = unit(query_vecs[:, game_row].astype(np.float64))  # 題目各局的對手側向量（被多題使用的局每題各出現一次）
        opp_readout, cnt = opp_reading(ov, protos, plab[cand], la.BE, game_question, len(labels), hd_val[game_row] == 0)  # 對手側讀數：只用互先局
        Ro50, _ = opp_reading(ov, protos, plab[cand], 50.0, game_question, len(labels), hd_val[game_row] == 0)  # 只報告的版本：銳度 50
        Ro1, _ = opp_reading(ov, protos, plab[cand], la.BE, game_question, len(labels), hd_val[game_row] <= 1)  # 只報告的版本：納入讓先局
        cw = np.zeros(len(labels))  # 類別平衡權重
        for s in SIZES:  # 每種題目大小
            for c in range(10):  # 每個等級
                m = (num_games == s) & (labels == c)  # 這個大小、這個等級的題目
                cw[m] = 1.0 / max(int(m.sum()), 1)  # 權重＝該大小該等級題數的倒數
        cen = lambda x: x - x.mean(0, keepdims=True)  # noqa: E731  各等級在本折的題目上置中
        fold_inputs[val_fold] = dict(y=labels, n=num_games, pid=pid, Ls=recipe_evidence, R=cen(lr_),  # 存下這一折的輸入（讀數都先置中）
            Ro=cen(opp_readout), Ro50=cen(Ro50), Ro1=cen(Ro1), wq=np.array([W_FIN[int(m)] for m in num_games]), cw=cw)  # 三種對手側讀數、各題的讀數權重與類別權重
        print(f"fold {val_fold}: inputs ready ({len(labels)} questions; share of questions without an even game "  # 回報沒有互先局的比例與讀數單獨的準度
            f"{float((cnt == 0).mean()):.3f}; opponent reading alone: level of its maximum equals the truth {float((opp_readout.argmax(1) == labels)[cnt > 0].mean()):.3f}, within one {float((np.abs(opp_readout.argmax(1) - labels) <= 1)[cnt > 0].mean()):.3f})",  # 無互先局的比例，對手讀數命中與差一級內的比例
            flush=True)  # 立即送出輸出
    fold_labels = [fold_inputs[v]["y"] for v in FOLDS]  # 各折的標籤
    fold_num_games = [fold_inputs[v]["n"] for v in FOLDS]  # 各折的每題局數
    labels, num_games, pid = (np.concatenate([fold_inputs[v][k] for v in FOLDS]) for k in ("y", "n", "pid"))  # 合併四折的標籤、局數與玩家
    rep = {}  # 要寫出的報告
    seed_passes = []  # 兩組種子是否通過的紀錄
    X012 = None  # 種子 0-2 的合併輸入，留給測試端擬合
    bal = lambda S_: float(np.mean([balanced_mean_over_n(x, yy, nn, sizes=SIZES)  # noqa: E731  四折類別平衡分數的平均
                for x, yy, nn in zip(S_, fold_labels, fold_num_games)]))  # 逐折配對得分、標籤與局數
    VARI = {"L0 (ct106 rule)": (), "+ opponent reading": ("Ro",),  # 比較的版本：基準（ct106 規則）與三種加入對手側讀數的版本
        "+ opponent reading, beta 50": ("Ro50",), "+ opponent reading, with HD1 games": ("Ro1",)}  # beta 50 的版本與併入 HD1 局的版本
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子各檢定一次
        inputs_by_fold, rule_scores = {}, {}  # 各折的合併輸入與逐題得分
        prepare_pool_inputs_by_fold(fold_inputs, seeds, inputs_by_fold, rule_scores)  # 準備各折輸入並記下基準得分
        if seeds == (0, 1, 2):  # 提交用的種子組
            X012 = inputs_by_fold  # 留給測試端擬合
        coefs = {}  # 各版本各折的係數
        crossfit_variant_scores(VARI, inputs_by_fold, fold_inputs, coefs, rule_scores)  # 逐版本交叉擬合並累積得分
        print(f"seeds {seeds}: ct104b rule {bal(rule_scores['ct104b rule']):.4f}, ct106 rule "  # 印出兩個參考規則的分數
            f"{bal(rule_scores['L0 (ct106 rule)']):.4f}")  # 訊息後半：ct106 規則的分數
        out = {}  # 這組種子的比較結果
        for name, extra in VARI.items():  # 每個版本
            if not extra:  # 基準本身不比較
                continue  # 略過
            A_, B_ = np.concatenate(rule_scores[name]), np.concatenate(rule_scores["L0 (ct106 rule)"])  # 這個版本與 ct106 規則的四折逐題得分
            dd = paired_diff(A_, B_, labels, pid, num_games, sizes=SIZES, n=5000)  # 對 ct106 規則的成對差與信賴區間
            pf = [float(balanced_mean_over_n(x, yy, nn, sizes=SIZES) - balanced_mean_over_n(c, yy, nn, sizes=SIZES))  # 各折的差
                for x, c, yy, nn in zip(rule_scores[name], rule_scores["L0 (ct106 rule)"], fold_labels, fold_num_games)]  # 逐折配對此版本與基準的得分、標籤與局數
            good = (dd["ci95"][0] > 0) and (dd["diff"] >= 0.0025) and (sum(e > 0 for e in pf) >= 3)  # M37：CI 下界 > 0、差 >= 0.0025、至少三折為正
            print(f"  {name:36s}: {bal(rule_scores[name]):.4f}; against the ct106 rule {dd['diff']:+.4f} "  # 印出比較結果與各題目大小的差
                f"[{dd['ci95'][0]:+.4f}, {dd['ci95'][1]:+.4f}] folds " + " ".join(f"{e:+.4f}" for e in pf)  # 95% 信賴區間與各折的差
                + "  by n " + " ".join(f"{m}: {x:+.4f}" for m, x in dd["by_n"].items())  # 各題目局數的差
                  + f"  changed {float((A_ != B_).mean()):.3f} {'PASS' if good else 'no'}; without guards "  # 接上改動比例、不加防護的分數與新輸入的係數
                  f"{bal(rule_scores[name + ' (plain)']):.4f}; coefficient of the new input "  # 不加防護的分數與新輸入係數的標題
                  + " ".join(f"n={s}: {np.mean([coefs[(name, v)][s][8] for v in FOLDS]):+.2f}" for s in SIZES))  # 各題目局數下新輸入係數的四折平均
            if name == "+ opponent reading":  # 登錄的主要版本
                seed_passes.append(bool(good))  # 記錄登錄版本在這組種子是否通過
                print("        by true level: " + "  ".join(f"{LEVELS[c]} {float((A_ - B_)[labels == c].mean()):+.4f}"  # 印出依真實等級的得失
                        for c in range(10)))  # 走遍十個等級
                print("        other coefficients (mean of the four fits): " + " | ".join(f"n={s}: alpha "  # 印出其他係數（四次擬合的平均）
                        f"{np.mean([coefs[(name, v)][s][0] for v in FOLDS]):.2f}, v5 {np.mean([coefs[(name, v)][s][2] for v in FOLDS]):.2f}, own look-alike {np.mean([coefs[(name, v)][s][7] for v in FOLDS]):.2f}"  # alpha、v5 與本人讀數係數的四次平均
                        for s in SIZES), flush=True)  # 走遍各題目局數並立即送出
            out[name] = {**dd, "per_fold": pf, "meets_m37": bool(good)}  # 存入報告
        rep[f"seeds_{seeds[0]}"] = out  # 存入報告
    passed = all(seed_passes)  # 登錄的判定：兩組種子都要通過
    print(f"REGISTERED (M37 on both seed sets, the pool with the opponent reading against the ct106 rule): "  # 印出登錄判定的結果
        f"{'PASS' if passed else 'NO'}")  # 訊息結尾：通過或不通過
    rep["passed"] = passed  # 判定結果寫入報告
    (ROOT / "results/r_variants" / args.json).write_text(json.dumps(rep, indent=1, default=float))  # 寫出報告
    if not passed or args.no_build:  # 沒通過或只檢定
        return  # 到此結束
    # ---------------------------------------------------------------- 測試端
    extra = ("Ro",)  # 測試端只加對手側讀數這個新輸入
    Xall = {k: np.concatenate([X012[v][k] for v in FOLDS]) for k in X012[FOLDS[0]]}  # 四折合起來的輸入（種子 0-2）
    coef = fit(Xall, labels, num_games, np.concatenate([fold_inputs[v]["cw"] for v in FOLDS]), extra)  # 以四折全部擬合含對手側讀數的係數
    coef[15] = (coef[10] + coef[20]) / 2  # 15 局題用 10 與 20 局係數的平均
    pr = pd.read_csv(ROOT / "submission_rank_ct9_proba.csv", dtype={"question_id": str})  # 讀入 ct9 的基礎機率檔
    qids = pr.question_id.to_numpy()  # 測試題的題號
    ct9_proba = pr[[f"p_{lv}" for lv in LEVELS]].to_numpy(float)  # ct9 對十個等級的基礎機率
    lev = np.array(LEVELS)  # 等級名稱陣列，用來把索引轉回名稱
    level_to_index = np.vectorize(b.RANK.get)  # 把等級名稱轉成索引的向量化函式
    sub = lambda k: pd.read_csv(ROOT / f"submission_rank_{k}.csv",  # noqa: E731  讀取既有提交檔的答案
        dtype=str).set_index("question_id").pred_rank.reindex(qids).to_numpy()  # 以題號為索引取預測等級並對齊 qids
    ct9_answers, c28, c104b, c106 = (sub(k) for k in ("ct9", "ct28", "ct104b", "ct106"))  # ct9、ct28、ct104b、ct106 各既有檔的答案
    locked = c28 != ct9_answers  # ct28 鎖定題：ct28 與 ct9 答案不同的題
    l28 = level_to_index(c28)  # ct28 答案的等級索引
    tqid = test_outputs["5e"]["qid"].astype(str)  # 測試端每局所屬的題號
    nq_t = pd.Series(tqid).value_counts().reindex(qids).to_numpy()  # 測試端各題的局數
    Tq = np.array([b.TN[int(m)] for m in nq_t])[:, None]  # 依各題局數查出的降溫係數
    pub = np.char.startswith(qids.astype(str), "pub_")  # Public 題的遮罩
    Leq = pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, "enc", 0, 1, m3.R_ENC, 1)).groupby(  # 測試端編碼器證據（每題加總）
        test_outputs["enc"]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 依題號加總，沒有證據的題補 0
    test_src_evidence = {}  # 測試端各來源的每題證據
    for name in NAMES:  # 六個來源
        idn, enc, class_cond, temp, pi0, bmin, density_scale = rec2[name]  # 取配方表 2 的設定（五個配方用 m15）
        Lq = pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, idn, class_cond, pi0, density_scale,  # 這個來源的測試端證據，每題加總
                bmin)).groupby(test_outputs[idn]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 依題號加總，沒有證據的題補 0
        test_src_evidence[name] = ((Lq + b.U_ENC * Leq) if enc else Lq) * (Tq if temp else 1.0)  # 需要時加上編碼器證據並乘上降溫係數
    ti = np.flatnonzero(query_table["qtest"] >= 0)  # 測試查詢列
    qpos = {x: i for i, x in enumerate(qids)}  # 題號對應到位置
    test_game_question = np.array([qpos[x] for x in tqid])  # 測試端各局所屬題目的位置
    protos = [cached_protos[m, 4].astype(np.float64) for m in range(num_members)]  # 全體玩家網路（-1）的原型，各成員一份
    tgt = ti[query_table["side"][ti] == 0]  # 測試局本人側的查詢列
    tgt = tgt[np.argsort(query_table["qtest"][tgt])]  # 本人側查詢列依局排序
    opp = ti[query_table["side"][ti] == 1]  # 測試局對手側的查詢列
    opp = opp[np.argsort(query_table["qtest"][opp])]  # 對手側查詢列依局排序
    assert len(tgt) == len(opp) == len(tqid) == 10000  # 兩側的查詢列數與測試局數都要是 10000
    own_side_vecs = np.zeros((num_members, 800, 128))  # 每題本人側的平均向量
    for m in range(num_members):  # 每個網路
        np.add.at(own_side_vecs[m], test_game_question, query_vecs[m, tgt].astype(np.float64))  # 把各局向量加總到題目
    own_side_vecs /= np.maximum(np.linalg.norm(own_side_vecs, axis=2, keepdims=True), 1e-9)  # 正規化成單位向量
    lr, _, _ = la.reading(own_side_vecs, protos, plab, la.BE)  # 測試端的本人側讀數
    lr = lr - lr.mean(0, keepdims=True)  # 各等級在測試題上置中
    hd_t = np.asarray(test_outputs["5e"]["hd"])  # 測試端每局的讓子級別
    Ro_t, cnt_t = opp_reading(unit(query_vecs[:, opp].astype(np.float64)),  # 測試端對手側讀數與各題的可用局數（只用互先局）
        protos, plab, la.BE, test_game_question, 800, hd_t == 0)  # 原型、標籤、各局所屬題與只取互先局的遮罩
    Ro_t = Ro_t - Ro_t.mean(0, keepdims=True)  # 對手側讀數各等級置中
    pool_inputs = {"logp": np.log(np.maximum(ct9_proba, 1e-12)),  # 測試端的合併輸入
        "R": lr, "Ro": Ro_t, **{k: test_src_evidence[k] for k in NAMES}}  # 本人讀數、對手側讀數與六個來源的證據
    X0 = {k: v for k, v in pool_inputs.items() if k != "Ro"}  # 去掉新輸入 Ro 的測試端輸入
    c0 = mb7.fit(Xall, labels, num_games, np.concatenate([fold_inputs[v]["cw"] for v in FOLDS]), "L0")  # 以與 ct106 建檔程式完全相同的方式擬合 L0 係數
    c0[15] = ((c0[10][0] + c0[20][0]) / 2, (c0[10][1] + c0[20][1]) / 2)  # 15 局題的 L0 係數用 10 與 20 局的平均
    base_decision = mf7.guard2(np.where(locked, l28, np.asarray(b.decide(mb7.apply(c0, X0, nq_t.astype(int))), int)),  # 不加新輸入的決策：鎖定題用 ct28，再加相對 ct104b 的防護
        level_to_index(c104b).astype(int))  # 防護的參考：ct104b 答案的等級索引
    assert (lev[base_decision] == c106).all(), int((lev[base_decision] != c106).sum())  # 檢查：要逐題重現 ct106，否則中止
    print("checks: without the new input the builder reproduces ct106")  # 印出重現 ct106 的檢查已通過
    Pl = apply(coef, pool_inputs, nq_t.astype(int), extra)  # 含對手側讀數的測試端合併後驗
    d_plain = np.where(locked, l28, np.asarray(b.decide(Pl), int))  # 新合併的決策，鎖定題固定為 ct28 的答案
    fin = lev[mf7.guard2(d_plain, level_to_index(c106).astype(int))]  # 套上相對於 ct106 答案的防護，轉回等級名稱
    assert (fin[locked] == c28[locked]).all()  # 確認鎖定題的答案不變
    np.savez(ROOT / "results/r_variants/m141_test_posterior.npz", qid=qids, learned=Pl, base=ct9_proba)  # 存下測試端的後驗
    print(f"test questions without an even game: {int((cnt_t == 0).sum())}; coefficients of the opponent reading "  # 回報沒有互先局的測試題數與對手側讀數的係數
        + " ".join(f"n={s}: {coef[s][8]:+.2f}" for s in SIZES))  # 各題目局數下對手側讀數的係數
    for nm, o in (("ct106", c106), ("ct104b", c104b)):  # 與既有各檔比較
        ch = fin != o  # 與這個既有檔答案不同的題
        jj = np.abs(level_to_index(fin) - level_to_index(o))  # 兩者相差幾級
        print(f"{args.name} vs {nm}: {int(ch.sum())} differ (Public {int((ch & pub).sum())}, Private "  # 印出不同的題數（分 Public、Private）與差幾級
            f"{int((ch & ~pub).sum())}); one level {int((jj == 1).sum())}, two or more {int((jj >= 2).sum())}")  # Private 題數、差一級與差兩級以上的題數
    kinds = pd.Series([f"{o}>{x}" for o, x in zip(c106[fin != c106], fin[fin != c106])]).value_counts()  # 對 ct106 的改動類別（原答案>新答案）與各類題數
    print("kinds of changes against ct106: " + ", ".join(f"{k} {v}" for k, v in kinds.items()))  # 印出各類改動的題數
    for i in np.flatnonzero(fin != c106):  # 逐題列出改動
        print(f"    {qids[i]} ({int(nq_t[i])} games): ct9 {ct9_answers[i]}, ct104b {c104b[i]}, ct106 {c106[i]} -> "  # 題號、局數與各檔答案
            f"{fin[i]}")  # 訊息結尾：新檔的答案
    f = ROOT / f"submission_rank_{args.name}.csv"  # 輸出檔路徑
    if f.exists():  # 不覆寫既有檔
        sys.exit(f"{f.name} exists already: nothing overwritten")  # 已存在就中止
    with open(f, "w", newline="") as fh:  # 寫出提交檔
        wr = csv.writer(fh, lineterminator="\n")  # CSV 寫入器，只用 LF 換行
        wr.writerow(["question_id", "pred_rank"])  # 寫入表頭
        wr.writerows(zip(qids, fin))  # 寫入每題的題號與答案
    raw = f.read_bytes()  # 讀回剛寫出的檔案位元組
    md5 = hashlib.md5(raw).hexdigest()[:12]  # 計算 md5 前 12 碼
    print(f"{f.name} written (not copied to upload_next), md5 {md5}; rows {len(fin)}, LF only {b'\\r' not in raw}, "  # 回報檔案與格式檢查
        f"levels valid {set(fin) <= set(LEVELS)}")  # 訊息結尾：等級名稱是否合法
    rep["file"] = {"name": f.name, "md5": md5, "differs_from_ct106": qids[fin != c106].tolist(),  # 檔案資訊寫入報告
        "public": int(((fin != c106) & pub).sum()), "private": int(((fin != c106) & ~pub).sum())}  # Public 與 Private 各有幾題不同
    (ROOT / "results/r_variants" / args.json).write_text(json.dumps(rep, indent=1, default=float))  # 重寫報告


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
