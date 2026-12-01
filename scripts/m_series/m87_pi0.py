"""Section 4M M87 (2026-11-11): the mixture weight a_b = 1 - nominal_b / share_b treats every query as null when it computes the
excess; with a share pi of real matches the null mass in band b is (1 - pi) nominal_b. Correction: 1 - pi = min(1, share_0 / nominal_0)
(the lowest band taken as pure null), a_b = clip(1 - (1 - pi) nominal_b / share_b, 0, 0.98), a_top and K recomputed the same way.
Identifier 5e (m82_val.npz). Primary: corrected vs current evidence, M37, seeds 0-2 and 6-8.
  python -I scripts/m_series/m87_pi0.py
"""
import json  # 寫出結果 JSON
import sys  # 設定匯入路徑
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 加入 src 與實驗腳本的路徑
from aicup.metric import LEVELS  # noqa: E402  十個等級的名稱
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  類別平衡分數與配對差檢定
import m71_step2 as s2  # noqa: E402  錨點證據的現行校正
from ens_compare import ES, FOLDS, load_fold  # noqa: E402  驗證折的成員機率與題目

SM = np.zeros((10, 10))  # 10 x 10 的計分矩陣，先全部填 0
_i = np.arange(10)  # 0 到 9 的等級索引，用來填對角線與相鄰格
SM[_i, _i] = 1.0  # 完全正確得 1 分
SM[_i[:-1], _i[:-1] + 1] = SM[_i[:-1] + 1, _i[:-1]] = np.exp(-1.0)  # 差一級（高、低兩側）得 1/e
NOM = np.diff(np.concatenate([[0.0], s2.QS, [1.0]]))  # 各 margin 帶的名目占比


def corrected(queries, calib_mask):  # 依真配對占比修正的混合權重
    """anchor_step2.fit with the null mass scaled by (1 - pi) per group; returns edges, cal (a, ratio replaced), and the (1 - pi) used."""
    edges, cal, band, g = s2.fit(queries, calib_mask)  # 先做現行的校正
    rank_gap = queries["opp_lab"] - queries["y"]  # rank_gap＝對手等級減本人等級
    null_scale_by_group = {}  # 各組的 1 − pi，稍後填入
    for group_id in (0, 1, 2):  # 三組：HD0、HD1 本人執黑、HD1 本人執白
        group_cal = cal[group_id]  # 該組現行的校正表
        share = group_cal["share"]  # 各帶的實際占比
        q = float(min(1.0, share[0] / NOM[0]))  # 1 − pi＝最低帶的占比除以名目占比（上限 1）
        null_scale_by_group[group_id] = q  # 記下該組的 1 − pi
        s = calib_mask & (g == group_id)  # 校正用的查詢中屬於該組的部分
        a = np.clip(1 - q * NOM / np.maximum(share, 1e-9), 0, 0.98)  # 修正後的各帶權重
        top = s & (band >= 5)  # 該組的高帶（索引 5 以上）查詢
        a_top = float(np.clip(1 - q * NOM[5:].sum() / max(top.sum() / max(s.sum(), 1), 1e-9), 0, 0.98))  # 高帶合併的修正權重
        hist = (np.array([(rank_gap[top] == x).sum() for x in s2.D]) + 1.0) / (top.sum() + len(s2.D))  # 高帶的標籤差分布（加一平滑）
        K = np.clip(hist - (1 - a_top) * group_cal["P0"], 0, None)  # 扣掉零假設的部分得到 K
        K = K / K.sum()  # K 正規化成總和為 1
        cal[group_id] = {**group_cal, "a_old": group_cal["a"], "a": a,  # 保留舊權重，換上修正後的 a 與比值（上限 30）
            "ratio": np.minimum(K / group_cal["P0"], 30.0), "K": K, "a_top": a_top}  # 比值上限 30，另存 K 與 a_top
    return edges, cal, null_scale_by_group  # 帶界、校正表與各組的 1 − pi


def evidence(queries, val_fold, fix):  # 驗證折 val_fold 的每局對數證據（現行或修正）
    tr = queries["fold"] != val_fold  # 以其餘三折校正
    eval_idx = np.flatnonzero(queries["fold"] == val_fold)  # 在折 val_fold 上評估的查詢
    tb = queries["target_black"][eval_idx]  # 這些查詢的本人是否執黑
    if fix:  # 修正版
        edges, cal, _ = corrected(queries, tr)  # 用修正後的權重
    else:  # 現行版
        edges, cal, _, _ = s2.fit(queries, tr)  # 用現行的校正
    band = np.where(tb, np.searchsorted(edges[False], queries["opp_m"][eval_idx]),  # 每個查詢的 margin 帶，帶界依本人顏色選取
        np.searchsorted(edges[True], queries["opp_m"][eval_idx]))  # 本人執白時改用黑方的帶界
    g = s2.group_of(queries["hd"][eval_idx], tb)  # 每個查詢的組別（HD 與本人顏色）
    lab = queries["opp_lab"][eval_idx]  # 每個查詢配到的對手等級
    out = np.zeros((len(eval_idx), 10))  # 每個查詢 10 級的對數證據，先設為 0
    for k in (0, 1, 2):  # 三組
        s = g == k  # 屬於第 k 組的查詢
        a = cal[k]["a"][band[s]][:, None]  # 各查詢所在帶的混合權重 a
        out[s] = np.log((1 - a) + a * cal[k]["ratio"][lab[s][:, None] - np.arange(10)[None, :] + 9])  # e(c)＝(1 − a)＋a·比值，取對數
    return dict(zip(queries["key"][eval_idx], out))  # 局鍵→對數證據


def main():  # 修正對現行的檢定
    d = dict(np.load(ROOT / "results/r_variants/m82_val.npz"))  # 讀入 M82 的驗證端輸出
    z = {**{k: d[k] for k in ("key", "pid", "fold", "y", "hd", "target_black")}, "opp_lab": d["f5e_opp_lab"],  # 整理成 5e 識別器的欄位：共用欄位加上等級與 margin
        "opp_m": d["f5e_opp_m"], "imp_lab": d["f5e_imp_lab"], "imp_m": d["f5e_imp_m"]}  # f5e_ 的對手 margin 與冒充者等級、margin
    _, cal, om = corrected(z, np.ones(len(z["y"]), bool))  # 以全部驗證查詢看修正前後的權重
    for key, nm in ((0, "HD0"), (1, "HD1 target Black"), (2, "HD1 target White")):  # 逐組印出
        print(f"{nm}: 1 - pi = {om[key]:.3f}; a before " + " ".join(f"{x:.2f}" for x in cal[key]["a_old"]) + " | after "  # 1 − pi、修正前後的 a、a_top 與 K
            + " ".join(f"{x:.2f}" for x in cal[key]["a"]) + f" | a_top {cal[key]['a_top']:.2f} | K(-2..2) "  # 修正後的 a，接 a_top 與 K 的標題
            + " ".join(f"{cal[key]['K'][9 + x]:.2f}" for x in (-2, -1, 0, 1, 2)))  # K 在標籤差 -2 到 2 的值
    fold_evidence = {fix: {v: evidence(z, v, fix) for v in FOLDS} for fix in (False, True)}  # 現行與修正兩版在各折的每局證據
    rep = {}  # 報告內容
    primary_passes = []  # 各組種子的主檢定是否通過
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
        scores = {"base": [], False: [], True: []}  # 基礎、現行、修正三種得分
        fold_labels, fold_n_games, pids = [], [], []  # 各折的標籤、局數與玩家
        for fold in FOLDS:  # 逐折
            true_levels, n_games, pid, q = load_fold(fold)  # 該折的題目
            base_proba = np.mean([np.load(ES / f"val{fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 基礎集成的平均機率
                    for arm in s2.STD for s in seeds], axis=0)  # 走訪標準結構與指定種子，沿成員軸平均
            true_levels = np.asarray(true_levels)  # 標籤轉成陣列，方便索引計分矩陣
            scores["base"].append(SM[(base_proba @ SM).argmax(1), true_levels])  # 基礎的期望分數決策得分
            fold_labels.append(true_levels)  # 收集該折的標籤
            fold_n_games.append(np.asarray(n_games))  # 收集該折各題的局數
            pids.append(np.asarray(pid))  # 收集該折各題的玩家
            for fix in (False, True):  # 現行與修正
                L = np.zeros_like(base_proba)  # 每題的對數證據
                for i, gk in enumerate(q["game_keys"]):  # 逐題
                    for key in gk:  # 逐局
                        if key in fold_evidence[fix][fold]:  # 該局有證據
                            L[i] += fold_evidence[fix][fold][key]  # 累加
                scores[fix].append(SM[((base_proba * np.exp(L - L.max(axis=1, keepdims=True))) @ SM).argmax(1),  # 融合後期望分數決策的得分
                        true_levels])  # 以正解等級查分數矩陣
        true_levels, n_games, pid = np.concatenate(fold_labels), np.concatenate(fold_n_games), np.concatenate(pids)  # 合併四折的標籤、局數與玩家
        res = {}  # 這組種子三組比較的結果
        for label, a, b in (("current vs base", False, "base"), ("corrected vs base", True, "base"),  # 三組比較，主檢定為修正對現行
                ("CORRECTED vs CURRENT (primary)", True, False)):  # 主檢定：修正對現行
            dd = paired_diff(np.concatenate(scores[a]), np.concatenate(scores[b]),  # 配對差與信賴區間
                true_levels, pid, n_games, sizes=SIZES, n=5000)  # 正解、玩家、局數、分段與抽樣次數
            pf = [balanced_mean_over_n(x, yy, nn, sizes=SIZES) - balanced_mean_over_n(w, yy, nn, sizes=SIZES)  # 各折的類別平衡分數差
                for x, w, yy, nn in zip(scores[a], scores[b], fold_labels, fold_n_games)]  # 逐折配對兩邊得分與該折的正解、局數
            good = (dd["ci95"][0] > 0) and (sum(e > 0 for e in pf) >= 3) and (dd["diff"] >= 0.0025)  # M37 門檻：CI 下界 > 0、至少三折為正、差 >= 0.0025
            res[label] = {**dd, "per_fold": pf, "pass": bool(good)}  # 記下這組比較的結果與是否通過
            print(f"  seeds {seeds} {label:32s} {dd['diff']:+.4f} [{dd['ci95'][0]:+.4f}, {dd['ci95'][1]:+.4f}]  folds "  # 記錄差、各折、各題目局數的差與改動比例
                + " ".join(f"{e:+.4f}" for e in pf) + "  by n "  # 各折的差，接「by n」標題
                + " ".join(f"{m}: {x:+.4f}" for m, x in dd["by_n"].items())  # 各題目局數的差
                + f"  changed {float((np.concatenate(scores[a]) != np.concatenate(scores[b])).mean()):.3f} -> "  # 兩邊決策得分不同的比例
                f"{'PASS' if good else 'no'}")  # 是否通過
        gain = np.concatenate(scores[True]) - np.concatenate(scores[False])  # 修正減現行的逐題增益
        print("  corrected - current by true class: "  # 印出依真實等級的增益（各局數平均）
            + " ".join(f"{LEVELS[c]} {np.mean([gain[(true_levels == c) & (n_games == m)].mean() for m in SIZES]):+.4f}"  # 該等級在各局數下增益的平均
                for c in range(10)))  # 走訪 10 個等級
        rep[f"seeds_{seeds[0]}"] = res  # 收集這組種子的結果
        primary_passes.append(res["CORRECTED vs CURRENT (primary)"]["pass"])  # 記下主檢定是否通過
    rep["adopt"] = bool(all(primary_passes))  # 兩組種子都過才採用
    print(f"PRE-REGISTERED: corrected mixture weights replace the current ones: {'YES' if rep['adopt'] else 'NO'}")  # 印出預先登記的判定
    Path(ROOT / "results/r_variants/m87_pi0.json").write_text(json.dumps(rep, indent=1, default=float))  # 寫出結果 JSON
    print("written")  # 提示已寫出


if __name__ == "__main__":  # 直接執行時
    main()  # 執行檢定
