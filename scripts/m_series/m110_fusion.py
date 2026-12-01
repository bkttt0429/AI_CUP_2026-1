"""Section 4M M110 (2026-11-14): how much of the external-rank gain of M107 is left at the level of the base ensemble.
The probe's question probabilities (m107 --save-proba) are pooled into the base ensemble, P_f ~ P_base x P_probe^w, w cross-fitted
on fold halves (seeds 0-2; seeds 6-8 reuse the picks). Registered test: base + B (with external players) against base + A (same
architecture, competition players only), M37. Report: each against the base alone; the larger-body pair and lambda 3; and the
same differences after the ct75u rule (anchors unchanged) is applied on top of the pooled probabilities.
  python -I scripts/m_series/m110_fusion.py [--proba results/r_variants/m107_proba.npz]
"""
import argparse  # 解析命令列參數
import json  # 寫出報告
import sys  # 調整模組搜尋路徑
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同資料夾的實驗模組可被匯入
import m103_stability as m3  # noqa: E402  匯入前須先設定 sys.path；每局證據與配方設定（M103）
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  類別平衡分數與成對比較

b, s2, mb, ES, FOLDS, REC, SM = m3.b, m3.s2, m3.mb, m3.ES, m3.FOLDS, m3.REC, m3.SM  # 沿用 m103 匯入的模組、驗證折、配方表與計分矩陣
FIVE = ("v3", "v5", "s2", "s3c", "s3")  # 五個投票配方的名稱
WEIGHT_GRID = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0)  # 融合權重 w 的網格
ARMS = ("A", "B", "A_big", "B_big", "B_lambda_3")  # 探針的各臂（A、B、加大版與 lambda 3）


def rule75u(base_proba, recipe_evidence):  # 套用 ct75u 規則（供其他實驗匯入）
    """Base decision and the ct75u rule's decision for base probabilities base_proba (as m109_error_budget.py)."""
    dR, dA = {}, {}  # 各配方的邊界區決策與不受限決策
    for name in REC:  # 逐一配方
        base_decision, dA[name], dR[name], _, region = mb.decisions(base_proba, recipe_evidence[name], 0.5, 3.0, 0.6)  # 基礎決策、兩種決策與邊界區
    d44 = dR["v44"]  # ct44 規則（v44 配方）的邊界區決策
    keep = d44 != base_decision  # ct44 相對基礎決策有改動的題，這些改動要保留
    ct75u_decision = np.where(keep, d44, np.where(dR["v3"] == dR["v5"], dR["v5"], d44))  # ct75s 規則：ct44 沒改的題在 v3、v5（SP 與 SP2e）一致時才改採 v5
    for votes, ref, mask in ((np.stack([dR[k] for k in FIVE]), d44, keep),  # 兩類題：ct44 改過的題、邊界區以外的題
            (np.stack([dA[k] for k in FIVE]), base_decision, ~region & ~keep)):  # 第二類：不受限決策的票、基礎決策、區外且 ct44 未改的題
        alt = ref.copy()  # 除了參考答案以外的多數答案，先設成參考答案
        cnt = np.zeros(len(base_proba), int)  # 該多數答案的票數，從 0 開始
        for c in range(10):  # 逐一答案
            k_ = (votes == c).sum(0)  # 五個配方中投給答案 c 的票數
            better = (c != ref) & (k_ > cnt)  # c 不是參考答案且票數超過目前最多的題
            alt = np.where(better, c, alt)  # 這些題把其他答案更新為 c
            cnt = np.where(better, k_, cnt)  # 同步更新其他答案的最多票數
        s = mask & (cnt >= 5)  # 屬於本類且五個配方全票的題
        ct75u_decision[s] = alt[s]  # 全票的題才改成那個多數答案
    return base_decision, ct75u_decision  # 回傳基礎決策與 ct75u 規則決策


def compose_rules(base_proba, recipe_evidence, l28, locked):  # 重現 ct44 與 ct75u 的手工組成規則（M129、M137b、M137f 的建檔流程共用）
    """base_proba 是基礎機率、recipe_evidence 是各來源的每題證據；回傳（ct44 規則的答案, ct75u 規則的答案）。l28 是 ct28 的答案、locked 是 ct28 鎖定題的遮罩，由呼叫端傳入。"""
    dR, global_decisions = {}, {}  # 各來源的邊界區決策與全域決策
    for name in recipe_evidence:  # 逐一來源
        d0, da, dr, _, region = mb.decisions(base_proba, recipe_evidence[name], 0.5, 3.0, 0.6)  # 這個來源的基礎決策、全域決策、邊界區決策與邊界區
        dR[name] = np.where(locked, l28, dr)  # 邊界區決策；鎖定題固定為 ct28 的答案
        global_decisions[name] = np.where(locked, l28, da)  # 全域決策，鎖定題同樣固定為 ct28 的答案
    base = np.where(locked, l28, d0)  # 基礎答案，鎖定題用 ct28 的答案
    d44 = dR["v44"]  # ct44 的答案（v44 來源的邊界區決策）
    keep = d44 != base  # ct44 相對基礎答案改過的題
    fin = np.where(keep, d44, np.where(dR["v3"] == dR["v5"], dR["v5"], d44))  # 起點＝ct44 的答案，ct44 沒改的題在 v3、v5 一致時採 v5
    vR = np.stack([dR[k] for k in FIVE])  # 五個投票來源的邊界區決策疊成陣列
    vA = np.stack([global_decisions[k] for k in FIVE])  # 五個投票來源的全域決策疊成陣列
    rev = keep & (vR == vR[0]).all(0) & (vR[0] != d44)  # ct44 改過的題中，五票一致且反對 ct44 答案的題
    out = ~region & ~keep & ~locked & (vA == vA[0]).all(0) & (vA[0] != base)  # 未改過、非鎖定且在邊界區外，五票一致要改答案的題
    fin[rev] = vR[0][rev]  # ct44 改過而被五票一致反對的題改用該票
    fin[out] = vA[0][out]  # 邊界區外五票一致的題改成那個答案
    return d44, fin  # 回傳 ct44 與 ct75u 規則的答案


def main():  # 命令列進入點
    ap = argparse.ArgumentParser()  # 建立命令列參數解析器
    ap.add_argument("--proba", default="results/r_variants/m107_proba.npz")  # --proba：M107 各臂驗證機率的檔案路徑
    a_ = ap.parse_args()  # 解析命令列參數
    probe_proba = np.load(ROOT / a_.proba)  # 讀入 M107 各臂的驗證機率
    V, T, key_pid, used = b.sources(["5e", "SP", "SP2e", "S2", "S3c", "S3"])  # 讀入 5e 與各識別器的輸出
    fold_data = {}  # 各驗證折準備好的資料，以折為鍵
    for fold in FOLDS:  # 逐一驗證折準備錨點證據
        labels, n_games, pid, q = m3.load_fold(fold)  # 本折題目的標籤、局數、玩家與題目資料
        gk = list(q["game_keys"])  # 每題的對局鍵
        Tn = np.array([b.TN[int(m)] for m in n_games])[:, None]  # 依每題局數查出的溫度，排成直行以便相乘
        recipe_evidence = {}  # 各配方的每題證據
        for name, (idn, enc, cc, temp, pi0, bmin, scale) in REC.items():  # 逐一配方
            ev = m3.evidence(V[idn], fold, cc, pi0, bmin, scale)  # 主識別器的每局證據
            ee = m3.evidence(V["enc"], fold, 0, pi0, bmin, m3.R_ENC) if enc else {}  # 配方選用編碼器時再取編碼器的每局證據，否則為空
            L = np.stack([sum((ev.get(k, m3.Z10) + b.U_ENC * ee.get(k, m3.Z10) for k in g_), m3.Z10) for g_ in gk])  # 每題的總證據：各局主證據與加權的編碼器證據加總
            recipe_evidence[name] = L * Tn if temp else L  # 必要時溫度縮放，存成這個配方的每題證據
        fold_data[fold] = (np.asarray(labels), np.asarray(n_games), np.asarray(pid), recipe_evidence)  # 存下本折的資料
    half = (list(FOLDS[:2]), list(FOLDS[2:]))  # 交叉擬合的兩半折
    fold_index = {v: i for i, v in enumerate(FOLDS)}  # 折編號對應到折清單中的位置
    picks = None  # 每臂每折選到的權重，第一組種子上才選
    rep = {}  # 要寫出的報告
    pass_flags = []  # 兩組種子各自是否通過登記檢定
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
        base_scores, ct75u_scores = {}, {}  # 基礎層與套用 ct75u 規則後的分數，以 (臂, w) 為鍵 -> 各折的清單
        for fold in FOLDS:  # 逐一驗證折
            labels, n_games, pid, recipe_evidence = fold_data[fold]  # 取出本折的標籤、局數、玩家與各配方證據
            P = np.mean([np.load(ES / f"val{fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 基礎集成機率：各結構與本組種子的平均
                    for arm in s2.STD for s in seeds], axis=0)  # 走過各標準結構與本組種子，沿成員軸平均
            base_decision, ct75u_decision = rule75u(P, recipe_evidence)  # 基礎決策與 ct75u 規則決策
            base_scores.setdefault(("base", 0), []).append(SM[base_decision, labels])  # 不併入探針的基礎層基準分數
            ct75u_scores.setdefault(("base", 0), []).append(SM[ct75u_decision, labels])  # 不併入探針、套用 ct75u 規則後的基準分數
            for arm in ARMS:  # 探針的每一臂
                Q = np.log(np.clip(probe_proba[f"{arm}__{fold}"].astype(np.float64), 1e-9, None))  # 這一臂探針在本折的對數機率（先截到 1e-9 以上）
                assert len(Q) == len(P)  # 探針與基礎機率的題目須對齊
                for w in WEIGHT_GRID:  # 每個融合權重
                    Pf = P * np.exp(w * (Q - Q.max(1, keepdims=True)))  # 對數線性併入：基礎機率乘上探針機率的 w 次方
                    Pf /= Pf.sum(1, keepdims=True)  # 重新正規化成機率
                    base_decision, ct75u_decision = rule75u(Pf, recipe_evidence)  # 併入後的基礎決策與 ct75u 規則決策
                    base_scores.setdefault((arm, w), []).append(SM[base_decision, labels])  # 記下這個 (臂, w) 的基礎層逐題分數
                    ct75u_scores.setdefault((arm, w), []).append(SM[ct75u_decision, labels])  # 記下這個 (臂, w) 套用 ct75u 規則後的逐題分數
        fold_labels = [fold_data[v][0] for v in FOLDS]  # 各折的標籤
        fold_n_games = [fold_data[v][1] for v in FOLDS]  # 各折的每題局數
        labels, n_games, pid = (np.concatenate([fold_data[v][k] for v in FOLDS]) for k in (0, 1, 2))  # 各折合併後的標籤、局數與玩家，供成對比較
        fold_scores = lambda S, k: np.array([balanced_mean_over_n(s_, yy, nn, sizes=SIZES)  # noqa: E731  算出某組分數在各折的類別平衡分數
                for s_, yy, nn in zip(S[k], fold_labels, fold_n_games)])  # 逐折配對分數、標籤與局數
        if picks is None:  # 只在第一組種子上選權重
            picks = {}  # 每臂每折的權重
            for arm in ARMS:  # 逐一臂
                best = lambda fl: max(WEIGHT_GRID,  # noqa: E731  在指定折上基礎層分數最高的權重
                    key=lambda w: fold_scores(base_scores, (arm, w))[[fold_index[v] for v in fl]].mean())  # 準則：該權重在這些折的平均分數
                picks[arm] = {**{v: best(half[1]) for v in half[0]}, **{v: best(half[0]) for v in half[1]}}  # 每折用另一半選出的權重
            print("weights picked on the other half of the folds (seeds 0-2): "  # 印出選到的權重
                + "  ".join(f"{a}: {[picks[a][v] for v in FOLDS]}" for a in ARMS))  # 各臂在每一折選到的權重
            for arm in ARMS:  # 逐一臂
                print(f"    {arm:11s} base-level score by weight: "  # 各權重的基礎層分數
                    + "  ".join(f"w={w}: {fold_scores(base_scores, (arm, w)).mean():.4f}" for w in WEIGHT_GRID))  # 權重格點上各權重的平均分數
        cf = lambda S, arm: [S[(arm, picks[arm][v])][fold_index[v]] for v in FOLDS] if arm != "base" else S[("base", 0)]  # noqa: E731  取交叉擬合權重下各折的逐題分數
        print(f"\n=== seeds {seeds}: base ensemble {fold_scores(base_scores, ('base', 0)).mean():.4f}; after the ct75u "  # 基準分數
            f"rule {fold_scores(ct75u_scores, ('base', 0)).mean():.4f} ===")  # 訊息後半：套用 ct75u 規則後的分數

        def cmp(arm_scores, new, old, tag):  # 比較兩臂的成對差
            A_, B_ = cf(arm_scores, new), cf(arm_scores, old)  # 新舊兩臂在交叉擬合權重下各折的逐題分數
            d = paired_diff(np.concatenate(A_), np.concatenate(B_), labels, pid, n_games, sizes=SIZES, n=3000)  # 合併各折後的成對差與信賴區間
            pf = [float(balanced_mean_over_n(a, yy, nn, sizes=SIZES) - balanced_mean_over_n(c, yy, nn, sizes=SIZES))  # 各折的類別平衡分數差
                for a, c, yy, nn in zip(A_, B_, fold_labels, fold_n_games)]  # 逐折配對新舊分數、標籤與局數
            print(f"  [{tag}] base+{new:10s} vs {('base+' + old) if old != 'base' else 'base':15s} {d['diff']:+.4f} "  # 印出這項比較的差、信賴區間與各折差
                f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]  folds " + " ".join(f"{e:+.4f}" for e in pf), flush=True)  # 信賴區間與各折差；立即輸出
            rep[f"{seeds[0]}|{tag}|{new} vs {old}"] = {**d, "per_fold": pf}  # 以（種子組、標籤、比較對象）為鍵記錄到報告
            return d, pf  # 回傳成對差與各折差
        d, pf = cmp(base_scores, "B", "A", "base level")  # 登記的檢定：基礎 + B 對基礎 + A 的基礎層成對差
        pass_flags.append((d["ci95"][0] > 0) and (d["diff"] >= 0.0025) and (sum(e > 0 for e in pf) >= 3))  # M37：CI 下界 > 0、差 >= 0.0025、至少三折為正才算過
        for new, old in (("B", "base"), ("A", "base"), ("B_big", "A_big"), ("B_big", "base"),  # 只報告的基礎層比較
                ("A_big", "base"), ("B_lambda_3", "A"), ("B_lambda_3", "base")):  # 其餘比較：A_big 與 B_lambda_3 對各基準
            cmp(base_scores, new, old, "base level")  # 基礎層的差
        for new, old in (("B", "A"), ("B", "base"), ("B_big", "A_big"), ("B_big", "base"), ("B_lambda_3", "base")):  # 只報告的 ct75u 規則後比較
            cmp(ct75u_scores, new, old, "after ct75u rule")  # 套用錨點規則後的差
    passed = bool(all(pass_flags))  # 兩組種子都過才算通過
    print(f"\nREGISTERED TEST (base + B vs base + A at the base level, M37 on both seed sets): "  # 印出登記檢定的結果
        f"{'PASS' if passed else 'NO'}")  # 通過印 PASS，否則印 NO
    rep["passed"] = passed  # 通過與否寫入報告
    rep["picks"] = {a: {str(v): w for v, w in picks[a].items()} for a in ARMS}  # 各臂各折選到的權重寫入報告
    (ROOT / "results/r_variants/m110_fusion.json").write_text(json.dumps(rep, indent=1, default=float))  # 寫出報告


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
