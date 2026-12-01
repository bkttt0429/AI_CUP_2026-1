"""Section 4M M82 evaluation (2026-11-10): merge the shards of m82_cond_id.py and compare the anchors of the four fusions (five, six =
+ tactic, 5e = five + matcher, seven) through M71 step 2's cross-fitted mixture model. Pre-registered primary: seven vs six when M81
adopted the six-component identifier (results/r_variants/m81_eval.json), else five + matcher vs five; M37 rule on seeds 0-2 and 6-8.
Sanity (pre-registered): the five-component anchors against the base must land in +0.010 .. +0.016.
  python -I scripts/m_series/m82_eval.py
"""
import json  # 讀取報告、寫出評估結果
import sys  # 調整模組搜尋路徑
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 以目前目錄當專案根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄模組可匯入
from aicup.qeval import SIZES, balanced_mean_over_n, evaluate, paired_diff  # noqa: E402  官方分數與配對比較
import m71_step2 as s2  # noqa: E402  錨點證據的校準
from ens_compare import ES, FOLDS, load_fold  # noqa: E402  折外機率與驗證折

OUT = ROOT / "results/m82"  # M82 的輸出資料夾
FUS = ("5", "6", "5e", "7")  # 四種融合的名稱
meta = np.load(OUT / "meta.npz")  # 讀入分片 0 寫出的 meta 檔
players, plab = meta["players"], meta["plab"]  # 候選人與其等級標籤
N_VAL, H, T = int(meta["Q"]), int(meta["H"]), int(meta["T"])  # 驗證、留出、測試三類查詢數
parts = [np.load(p) for p in sorted(OUT.glob("part*of*.npz"))]  # 讀入全部分片
idx = np.concatenate([p["idx"] for p in parts])  # 各分片的查詢索引接在一起
order = np.argsort(idx)  # 依查詢索引排序的順序
assert len(idx) == 2 * N_VAL + 2 * T and np.array_equal(idx[order],  # 分片必須剛好涵蓋全部驗證與測試查詢
    np.concatenate([np.arange(2 * N_VAL), np.arange(2 * N_VAL + H,  # 期望的索引：先是全部驗證查詢
                2 * N_VAL + H + 2 * T)])), "shards do not cover the queries"  # 再跳過留出局取測試查詢；不符時的訊息
col = {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0].files if k != "idx"}  # 合併各欄位（b5、m5 等）
o, t_, to, tt = slice(0, N_VAL), slice(N_VAL, 2 * N_VAL), slice(2 * N_VAL,  # 驗證對手側、驗證本人側、測試對手側、測試本人側的範圍
    2 * N_VAL + T), slice(2 * N_VAL + T, 2 * N_VAL + 2 * T)  # 測試對手側的終點與測試本人側的範圍
d73 = dict(np.load(ROOT / "results/r_variants/m73_val.npz"))  # 讀入 M73 的驗證查詢表
t73 = dict(np.load(ROOT / "results/r_variants/m73_test.npz"))  # 讀入 M73 的測試查詢表
base = {k: d73[k] for k in ("key", "pid", "fold", "y", "hd", "target_black")}  # 沿用 M73 驗證查詢表的基本欄位
assert len(base["key"]) == N_VAL and len(t73["qid"]) == T  # 查詢數必須與 M73 相同
val, tst = dict(base), dict(qid=t73["qid"], hd=t73["hd"], target_black=t73["target_black"])  # 驗證與測試輸出的基本欄位
for f in FUS:  # 逐一融合
    b, m = col[f"b{f}"], col[f"m{f}"]  # top-1 候選人與 margin
    val.update({f"f{f}_opp_lab": plab[b[o]], f"f{f}_opp_m": m[o],  # 驗證：對手側與冒充者的標籤、margin、候選人
            f"f{f}_opp_best": players[b[o]], f"f{f}_imp_lab": plab[b[t_]], f"f{f}_imp_m": m[t_]})  # 對手側最佳候選人、冒充者的標籤與 margin
    tst.update({f"f{f}_opp_lab": plab[b[to]], f"f{f}_opp_m": m[to], f"f{f}_opp_best": players[b[to]],  # 測試：對手側與本人側的標籤、margin、候選人
            f"f{f}_tgt_lab": plab[b[tt]], f"f{f}_tgt_m": m[tt], f"f{f}_tgt_best": players[b[tt]]})  # 本人側的標籤、margin 與最佳候選人
np.savez_compressed(ROOT / "results/r_variants/m82_val.npz", **val)  # 寫出合併後的驗證檔
np.savez_compressed(ROOT / "results/r_variants/m82_test.npz", **tst)  # 寫出合併後的測試檔
rep = {"report": json.loads((OUT / "report.json").read_text()),  # 讀入融合與嵌入兩份報告
    "embed": json.loads((OUT / "embed_report.json").read_text())}  # 嵌入（配對器）報告 embed_report.json
r = rep["report"]  # 融合報告：權重與認人準度
e = rep["embed"]  # 嵌入報告：配對器單獨的準度
print("matcher alone, held-out own games (all-players network): top-1 / top-5 / top-20 "  # 印出配對器單獨的準度
    + " / ".join(f"{e['heldout_all_net'][k]:.3f}" for k in ("top1", "top5", "top20"))  # 全部玩家網路的 top-1／5／20
      + " | players the network never saw vs the same players seen, top-1: "  # 以及沒看過對看過的比較
      + "; ".join(  # 以分號串接各折的結果
          f"fold {v}: {e[f'unseen_fold{v}']['unseen']['top1']:.3f} vs {e[f'unseen_fold{v}']['seen']['top1']:.3f}"  # 該折：沒看過對看過的 top-1
          for v in (1, 2, 3, 4)))  # 走訪折 1 到 4；結束 print
for name, w in r["weights"].items():  # 逐一融合
    print(f"weights ({name}): " + " ".join(f"{k} {v:.2f}" for k, v in w.items()))  # 印出融合權重
print("held-out own games, top-1 / top-5 / top-20: "  # 印出各成分與融合的認人準度
    + "; ".join(f"{k} {v['top1']:.3f}/{v['top5']:.3f}/{v['top20']:.3f}" for k, v in r["heldout_accuracy"].items()))  # 各成分與融合的三項準度，以分號串接
print(f"same top candidate as M73's five-component run (different held-out games): validation opponent side "  # 驗證對手側與 M73 五成分 top-1 候選人的一致率（兩者的留出局不同，只看相近程度）
    f"{float((val['f5_opp_best'] == d73['f_opp_best']).mean()):.3f}")  # 訊息後半：最佳候選人相同的比例
ANCHOR_TABLES = {f: {**base, "opp_lab": val[f"f{f}_opp_lab"], "opp_m": val[f"f{f}_opp_m"],  # 每種融合的錨點查詢表
        "imp_m": val[f"f{f}_imp_m"], "imp_lab": val[f"f{f}_imp_lab"]} for f in FUS}  # 冒充者的 margin 與標籤；走訪每種融合
for name, z in ANCHOR_TABLES.items():  # 逐一融合報告帶的統計
    edges, cal, band, g = s2.fit(z, np.ones(len(z["y"]), bool))  # 以全部查詢校準，得到帶的邊界、校準結果、帶與分組
    s = g == 0  # HD0 組的查詢
    ib = np.where(z["target_black"], np.searchsorted(edges[True], z["imp_m"]),  # 冒充者查詢的帶
        np.searchsorted(edges[False], z["imp_m"]))  # 目標執白時改用白方的分位邊界
    hi, ihi = s & (band >= 6), s & (ib >= 6)  # 高於 q99 的對手與冒充者查詢
    rep[f"bands_{name}"] = q = {"hd0_share_above_q99": float(hi.sum() / s.sum()),  # 高於 q99 的占比與同級、鄰級內比例
        "hd0_exact_above_q99": float((z["opp_lab"][hi] == z["y"][hi]).mean()),  # q99 以上對手標籤與真值同級的比例
        "hd0_within1_above_q99": float((np.abs(z["opp_lab"][hi] - z["y"][hi]) <= 1).mean()),  # q99 以上落在鄰級內的比例
                                "impostor_exact_above_q99": float((z["imp_lab"][ihi] == z["y"][ihi]).mean()),  # 冒充者同級率與 HD0 各帶的 a
                                "a_by_band_hd0": cal[0]["a"].tolist()}  # HD0 各帶的校正值 a
    print(f"{name:3s} HD0: opponent queries above the impostor q99 {q['hd0_share_above_q99']:.4f}; exact / within-one "  # 印出帶的統計
        f"agreement there {q['hd0_exact_above_q99']:.3f} / {q['hd0_within1_above_q99']:.3f} "  # 訊息中段：q99 以上的同級與鄰級內吻合率
          f"(impostor exact {q['impostor_exact_above_q99']:.3f}); a by band "  # 以及各帶的 a
          + " ".join(f"{x:.2f}" for x in cal[0]["a"]))  # 各帶的 a，取兩位小數串接


def scores_for(anchor_table, seeds):  # 一種錨點來源在各折的逐題得分
    out = []  # 每折一筆
    for v in FOLDS:  # 逐一驗證折
        truth, n_games, pid, questions = load_fold(v)  # 本折的真值、局數、玩家與題目表
        base_proba = np.mean([np.load(ES / f"val{v}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 標準成員的折外機率平均
                for arm in s2.STD for s in seeds], axis=0)  # 走訪標準結構與指定種子，沿成員軸平均
        te, logE, _ = s2.evidence_per_query(anchor_table, v)  # 交叉擬合的查詢證據：本折查詢與其對數證據
        key_row = {k: i for i, k in enumerate(anchor_table["key"][te])}  # 棋局鍵對應查詢列
        L = np.zeros_like(base_proba)  # 每題的對數證據，先填 0
        for i, gk in enumerate(questions["game_keys"]):  # 逐題
            rows = [key_row[k] for k in gk if k in key_row]  # 這題中有查詢的局
            if rows:  # 有錨點證據
                L[i] = logE[rows].sum(axis=0)  # 各局證據相乘（對數相加）
        Pf = base_proba * np.exp(L - L.max(axis=1, keepdims=True))  # 後驗乘上證據（先減最大值避免溢位）
        Pf /= Pf.sum(axis=1, keepdims=True)  # 正規化成機率
        out.append((evaluate(Pf, truth, questions, sizes=SIZES)[1],  # 加證據與不加的得分、真值、局數、玩家
                evaluate(base_proba, truth, questions, sizes=SIZES)[1], truth, n_games, pid))  # 不加證據的基準得分、真值、局數與玩家
    return out  # 回傳四折結果


def compare(fold_results, ref_results, label):  # 配對比較兩組得分；ref_results 為 None 時與不加證據的基礎集成比較
    y, n, pid = (np.concatenate([x[k] for x in fold_results]) for k in (2, 3, 4))  # 合併四折的真值、局數與玩家
    dd = paired_diff(np.concatenate([x[0] for x in fold_results]),  # 玩家層配對 bootstrap
        np.concatenate([x[0] if ref_results is not None else x[1]  # 對照：有參照結果用其得分，否則用基準
                for x in (ref_results if ref_results is not None else fold_results)]), y, pid, n, sizes=SIZES, n=5000)  # 走訪參照或本身各折；真值、玩家、局數與抽樣次數
    pf = [balanced_mean_over_n(x[0], x[2], x[3], sizes=SIZES)  # 各折的差
        - balanced_mean_over_n((w[0] if ref_results is not None else x[1]), x[2], x[3], sizes=SIZES)  # 減去對照（參照結果或基準）的類別平衡分數
        for x, w in zip(fold_results, ref_results if ref_results is not None else fold_results)]  # 逐折配對本結果與參照結果
    cond = (dd["ci95"][0] > 0) and (sum(e_ > 0 for e_ in pf) >= 3) and (dd["diff"] >= 0.0025)  # M37 規則
    print(f"  {label:34s} {dd['diff']:+.4f} [{dd['ci95'][0]:+.4f}, {dd['ci95'][1]:+.4f}]  folds "  # 印出比較結果
        + " ".join(f"{e_:+.4f}" for e_ in pf) + "  by n "  # 各折的差，接「by n」標題
        + " ".join(f"{m}: {v_:+.4f}" for m, v_ in dd["by_n"].items()) + f"  -> {'PASS' if cond else 'no'}")  # 各局數下的差與是否通過
    return {**dd, "per_fold": pf, "pass": bool(cond)}  # 回傳結果與判定


m81 = ROOT / "results/r_variants/m81_eval.json"  # M81 評估結果的路徑
six = bool(json.loads(m81.read_text())["adopt_six"]) if m81.exists() else False  # M81 是否採用了六成分識別器，沒有檔案視為否
prim = ("7", "6") if six else ("5e", "5")  # 事先登錄的主比較，依 M81 的結果選定
ok, sane = [], []  # 兩組種子的判定與合理性檢查結果
print(f"M81 adopted the six-component identifier: {'yes' if six else 'no'} -> primary = {prim[0]} vs {prim[1]}")  # 印出主比較
for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
    print(f"seeds {seeds}:")  # 印出這組種子
    S = {f: scores_for(ANCHOR_TABLES[f], seeds) for f in FUS}  # 四種融合的逐題得分
    res = {f"{f}_vs_base": compare(S[f], None, f"{f} anchors vs base") for f in FUS}  # 各融合對基礎集成
    res["5e_vs_5"] = compare(S["5e"], S["5"], "five + matcher vs five" + (" (PRIMARY)" if not six else ""))  # 加配對器的比較：五成分加配對器對五成分
    res["7_vs_6"] = compare(S["7"], S["6"], "seven vs six" + (" (PRIMARY)" if six else ""))  # 七成分對六成分的比較
    res["6_vs_5"] = compare(S["6"], S["5"], "six vs five (M81's contrast)")  # 加戰術成分的比較：六成分對五成分（M81 的對照）
    rep[f"seeds_{seeds[0]}"] = res  # 這組種子的比較結果存入報告
    ok.append(res[f"{prim[0]}_vs_{prim[1]}"]["pass"])  # 記下主比較是否通過
    sane.append(0.010 <= res["5_vs_base"]["diff"] <= 0.016)  # 五成分增益是否落在合理範圍 0.010 到 0.016
rep["sanity_five"] = bool(all(sane))  # 合理性檢查是否兩組種子都成立
rep["primary"] = f"{prim[0]}_vs_{prim[1]}"  # 記下主比較的名稱
rep["adopt_matcher"] = bool(all(ok) and all(sane))  # 兩組都通過且合理才採用配對器
print(f"sanity (five-component anchors vs base inside +0.010 .. +0.016 on both seed sets): "  # 印出合理性檢查
    f"{'OK' if all(sane) else 'FAILED'}")  # 全部通過印 OK，否則 FAILED
print(f"PRE-REGISTERED: add the matcher to the identifier: {'YES' if rep['adopt_matcher'] else 'NO'}")  # 印出事先登錄的採用判定
Path(ROOT / "results/r_variants/m82_eval.json").write_text(json.dumps(rep, indent=1, default=float))  # 寫出 JSON 報告
print("written")  # 回報已寫出
