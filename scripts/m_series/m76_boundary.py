"""Section 4M M76 (2026-11-10; user: Jev 只想用在分不開的邊界上，參考它的機率設計方法). Report only.
A boundary-only decision module in Jev's shape, on the opponent-anchor evidence (bands >= q90, as ct41):
  region  = the posterior's two most likely levels are adjacent, hold >= MASS of the probability, and their ratio is <= RMAX
  Noul    = pairwise posterior of the second level given the pair, from the model's two probabilities x the anchors' evidence for those two levels
  act     = switch to the second level only when its pairwise posterior >= TAU (0.5 = Bayes within the pair; > 0.5 = act only when confident);
            outside the region the base decision stands
against A = the anchors on all ten levels of every question (the current composition), and "A inside the region only".
Scenarios: CV density with matched weights; test-like density 0.74 with weights x0.74; weights too high (density 0.74, x1.0);
density lower than assumed (0.5, x0.74). Seeds 0-2 and 6-8. Gain vs the base ensemble, share of changed decisions, share of changes of >= 2 levels.
  python -I scripts/m_series/m76_boundary.py
"""
import json  # 寫出 JSON 報告
import sys  # 調整模組搜尋路徑
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 以目前目錄當專案根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄模組可匯入
from aicup.qeval import SIZES, paired_diff  # noqa: E402  題目局數清單與配對 bootstrap
import m71_cv_density as cv_density  # noqa: E402  錨點稀疏化，模擬測試密度
import m71_step2 as s2  # noqa: E402  錨點證據的校準
from ens_compare import ES, FOLDS, load_fold  # noqa: E402  折外機率與驗證折

K = np.arange(10)  # 0 到 9 的等級索引
S = np.where(K[:, None] == K[None, :], 1.0, np.where(np.abs(K[:, None] - K[None, :]) == 1, np.exp(-1), 0.0))  # 官方得分矩陣 S[決策, 真值]：同級 1、差一級 e^-1、其餘 0
KMIN = 3  # 只用帶索引 >= 3（由 0 起算，即 >= q90）的錨點，同 ct41


def fold_data(z_cal, z_eval, scale, seeds):  # 每折的真值、後驗與錨點對數證據
    out = []  # 每折一筆
    for v in FOLDS:  # 逐一驗證折
        truth, n_games, pid, questions = load_fold(v)  # 本折的真值、局數、玩家與題目表
        base_proba = np.mean([np.load(ES / f"val{v}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 標準成員的折外機率平均
                for arm in s2.STD for s in seeds], axis=0)  # 走遍標準成員與這組種子後取平均
        edges, cal, _, _ = s2.fit(z_cal, z_cal["fold"] != v)  # 只用其餘三折校準
        fold_queries = np.flatnonzero(z_eval["fold"] == v)  # 本折的查詢
        tb = z_eval["target_black"][fold_queries]  # 這些查詢的本人執色
        band = np.where(tb, np.searchsorted(edges[False], z_eval["opp_m"][fold_queries]),  # 對手查詢的帶（對手執另一色）
            np.searchsorted(edges[True], z_eval["opp_m"][fold_queries]))  # 目標執白時對手執黑，改用黑方的帶界
        g = s2.group_of(z_eval["hd"][fold_queries], tb)  # 分組（依讓子數與本人執色）
        lab = z_eval["opp_lab"][fold_queries]  # 對手的配對標籤
        logE = np.zeros((len(fold_queries), 10))  # 每局的對數證據，先填 0
        for k in (0, 1, 2):  # 三個分組
            s = g == k  # 屬於第 k 組的查詢
            a = scale * cal[k]["a"] * (np.arange(len(cal[k]["a"])) >= KMIN)  # 各帶權重乘倍數，低於 q90 的帶歸 0
            dd = lab[s][:, None] - K[None, :]  # 標籤差 d：配對標籤減各等級
            logE[s] = np.log((1 - a[band[s]])[:, None] + a[band[s]][:, None] * cal[k]["ratio"][dd + 9])  # 每局的對數證據 log e(c)
        key_row = {k: i for i, k in enumerate(z_eval["key"][fold_queries])}  # 棋局鍵對應查詢列
        L = np.zeros_like(base_proba)  # 題目的對數證據，先填 0
        for i, gk in enumerate(questions["game_keys"]):  # 逐題
            rows = [key_row[k] for k in gk if k in key_row]  # 這題中有查詢的局
            if rows:  # 有錨點證據
                L[i] = logE[rows].sum(axis=0)  # 各局證據相乘（對數相加）
        out.append((truth, n_games, pid, base_proba, L))  # 存下本折
    return out  # 回傳四折的資料


def decisions(base_proba, log_evidence, mass, rmax, tau):  # 各種決策規則的結果
    base_decision = (base_proba @ S.T).argmax(1)  # 基礎集成的期望分決策
    Pa = base_proba * np.exp(log_evidence - log_evidence.max(1, keepdims=True))  # 後驗乘上錨點對全部十級的證據
    dA = (Pa @ S.T).argmax(1)  # 錨點作用於全部十級後的期望分決策
    top = np.argsort(-base_proba, axis=1)[:, :2]  # 後驗最高的兩個等級
    c1, c2 = top[:, 0], top[:, 1]  # 後驗的第一名與第二名
    r = np.arange(len(base_proba))  # 題目的列索引，取各題兩級機率用
    region = (np.abs(c1 - c2) == 1) & (base_proba[r, c1] + base_proba[r, c2]  # 邊界區域：相鄰、合占夠大、比值不懸殊
        >= mass) & (base_proba[r, c1] / np.maximum(base_proba[r, c2], 1e-12) <= rmax)  # 兩級合占至少 mass，且比值不超過 rmax
    w1, w2 = base_proba[r, c1] * np.exp(log_evidence[r, c1]), base_proba[r, c2] * np.exp(log_evidence[r, c2])  # 兩級各自的機率乘上錨點證據
    p2 = w2 / (w1 + w2)  # 第二名在這兩級中的成對後驗（Noul）
    dB = np.where(region & (p2 >= tau), c2, np.where(region & (1 - p2 >= tau), c1, base_decision))  # 區域內取成對後驗 >= tau 的那一級；兩級都未達或在區域外，維持基礎集成的決策
    return base_decision, dA, np.where(region, dA, base_decision), dB, region  # 基礎集成、全部十級、只在區域內、成對規則的決策與區域遮罩


def main():  # 命令列進入點
    val_queries = dict(np.load(ROOT / "results/r_variants/m71_val_regime.npz"))  # 測試制度的驗證查詢表
    rep = {}  # 報告內容
    variants = [("A all levels, all questions", None),  # 要比較的決策變體
        ("A inside the region only", None)] + [(f"pair-only, act at >= {t:.2f}", t) for t in (0.5, 0.6, 0.7)]  # 只在區域內的 A，以及三個門檻的成對決策
    for sc_name, rho, scale in (("CV density, matched weights", 1.0, 1.0),  # 四種密度與權重情境
            ("test-like density 0.74, weights x0.74", 0.74, 0.74), ("weights too high (0.74, x1.0)", 0.74, 1.0),  # 像測試的密度 0.74 與權重偏高兩種情境
            ("density lower than assumed (0.5, x0.74)", 0.5, 0.74)):  # 密度比假設更低的情境
        print(f"== {sc_name}")  # 印出情境標題
        rep[sc_name] = {}  # 此情境在報告中的欄位
        for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
            acc = {nm: [] for nm, _ in variants}  # 各變體每次抽樣的結果
            reg_share = []  # 每次抽樣的區域占比
            for draw in ((1, 2, 3) if rho < 1 else (1,)):  # 稀疏時抽三次
                data = fold_data(val_queries,  # 以完整表校準、稀疏表評估
                    cv_density.thin(val_queries, rho, draw) if rho < 1 else val_queries, scale, seeds)  # rho 小於 1 時抽稀查詢表，再附權重倍率與種子
                truth, n_games, pid = (np.concatenate([d[k] for d in data]) for k in (0, 1, 2))  # 合併四折的真值、局數與玩家
                per = {nm: [] for nm, _ in variants}  # 各變體每折的決策
                d0s, regs = [], []  # 各折基礎集成的決策與區域遮罩
                for yy, nn, pp, P, L in data:  # 逐折
                    for (variant_name, tau) in variants:  # 逐一變體
                        base_decision, dA, dAr, dB, region = decisions(P, L, 0.5, 3.0, tau if tau else 0.5)  # 區域：合占 >= 0.5、比值 <= 3
                        per[variant_name].append(  # 取該變體的決策
                            {"A all levels, all questions": dA, "A inside the region only": dAr}.get(variant_name, dB))  # 兩種 A 變體各取其決策，其餘取成對決策 dB
                    d0s.append(base_decision)  # 收集本折基礎集成的決策
                    regs.append(region)  # 收集本折的區域遮罩
                base_decision = np.concatenate(d0s)  # 合併四折的基礎集成決策
                reg_share.append(float(np.concatenate(regs).mean()))  # 記錄這次抽樣的區域占比
                for variant_name, _ in variants:  # 逐變體比較
                    d = np.concatenate(per[variant_name])  # 合併此變體四折的決策
                    dd = paired_diff(S[d, truth], S[base_decision, truth], truth, pid, n_games, sizes=SIZES, n=2000)  # 對基礎集成決策的配對差
                    ch = d != base_decision  # 決策有改動的題
                    acc[variant_name].append((dd["diff"], dd["ci95"][0], float(ch.mean()),  # 差、CI 下界、改動比例、改動 >= 2 級的比例
                            float((np.abs(d - base_decision)[ch] >= 2).mean()) if ch.any() else 0.0))  # 改動題中差兩級以上的比例，沒有改動時為 0
            for variant_name, _ in variants:  # 逐變體彙整
                a = np.mean(acc[variant_name], axis=0)  # 此變體各次抽樣的結果取平均
                rep[sc_name].setdefault(variant_name, []).append(a.tolist())  # 記錄到此情境此變體，每組種子一筆
            print(f"  seeds {seeds} (region = {np.mean(reg_share):.3f} of questions): "  # 印出本組種子的結果
                + " | ".join(f"{nm}: {np.mean(acc[nm], axis=0)[0]:+.4f} (CI lower {np.mean(acc[nm], axis=0)[1]:+.4f}; "  # 各變體的平均差與 CI 下界
                    f"changed {np.mean(acc[nm], axis=0)[2]:.3f}, >=2 levels {np.mean(acc[nm], axis=0)[3]:.2f})"  # 改動比例與改動兩級以上的比例
                    for nm, _ in variants), flush=True)  # 走遍各變體並立即送出
    Path(ROOT / "results/r_variants/m76_boundary.json").write_text(json.dumps(rep, indent=1, default=float))  # 寫出 JSON 報告
    print("written")  # 回報已寫出


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
