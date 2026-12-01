"""Section 4M M86 (2026-11-11): bundle test of small gains that act at different stages of the anchor pipeline. Switches on top of
ct44's pipeline (5e identifier, pooled evidence, current mixture weights, expected-score decision):
  id    identifier: one of --ids (5e = ct44's; P3 = all games + phase rows + 3 seeds; S / SP = M88's sequence model, alone / with P3)
  enc   the whole-game encoder's (M77) evidence added with weight 0.5 (its own cross-fitted mixture calibration)
  cc    class-conditional evidence tables (M83, kappa 50) for the main identifier
  temp  the question's anchor log-evidence times T_n = 1.0 / 1.0 / 0.6 for n = 5 / 10 / 20 (15 -> 0.8 on the test)
  pi0   (with --pi0) M87's corrected mixture weights, for both evidence sources
Selection and estimation use different folds: the best combination on folds {1, 2} (class-balanced score, seeds 0-2) is scored on folds
{3, 4} against "all off", and the other way round; the two halves together are the cross-fitted estimate. Rule: CI lower bound > 0,
difference >= 0.0025, >= 3 of 4 folds positive, on seeds 0-2 and 6-8 (same picks). If it passes, the combination chosen on all four
folds is written as --out (ct28 locked + boundary region, each source with its own lower density ratio, evidence from the margin bands
>= --floor: 3 = q90 as ct44, 1 = every band with a positive weight, which is what the CV comparison scores); the builder must reproduce
ct44 exactly with every switch off and floor 3.
  v1 (ct64):  python -I scripts/m_series/m86_bundle.py --ids 5e,P3 --floor 3 --out ct64 --json m86_bundle.json
  v2 (ct70):  ... --ids 5e,P3 --pi0 --floor 3 --out ct70 --json m86b_bundle.json
  v2, all bands (ct71):  ... --ids 5e,P3 --pi0 --floor 1 --out ct71 --json m86c_bundle.json
  v3 (ct72):  ... --ids 5e,P3,S,SP --pi0 --floor 1 --out ct72 --json m86d_bundle.json
"""
import argparse  # 解析命令列參數
import hashlib  # 計算候選檔的 md5
import itertools  # 列舉所有開關組合
import json  # 寫出結果 JSON
import subprocess  # 結束時呼叫 m84_variant.py 更新上傳指示
import sys  # 設定匯入路徑、取得目前的直譯器
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算
import pandas as pd  # 讀寫提交檔與機率檔

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 加入 src 與實驗腳本的路徑
from aicup.metric import LEVELS  # noqa: E402  十個等級的名稱
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  類別平衡分數與配對差檢定
from aicup.submission import write_submission  # noqa: E402  寫出提交檔
import m71_step2 as s2  # noqa: E402  錨點證據的校正（不分等級）
import m76_boundary as mb  # noqa: E402  邊界區的決策規則
import m83_classcond as m83  # noqa: E402  依等級的證據表
import m87_pi0 as m87  # noqa: E402  修正後的混合權重
from ens_compare import ES, FOLDS, load_fold  # noqa: E402  驗證折的成員機率與題目
from m43_gate import decide  # noqa: E402  基礎的期望分數決策

RV = ROOT / "results/r_variants"  # 識別器輸出的資料夾
RANK = {lv: i for i, lv in enumerate(LEVELS)}  # 等級→索引
TN = {5: 1.0, 10: 1.0, 15: 0.8, 20: 0.6}  # 依題目局數的降溫係數
U_ENC = 0.5  # 編碼器證據的權重
SM = np.zeros((10, 10))  # 10 x 10 的計分矩陣，先全部填 0
_i = np.arange(10)  # 0 到 9 的等級索引，用來填對角線與相鄰格
SM[_i, _i] = 1.0  # 完全正確得 1 分
SM[_i[:-1], _i[:-1] + 1] = SM[_i[:-1] + 1, _i[:-1]] = np.exp(-1.0)  # 差一級（高、低兩側）得 1/e


def sources(ids):  # 讀入各識別器在驗證端與測試端的輸出
    d82 = dict(np.load(RV / "m82_val.npz"))  # M82（5e）的驗證端輸出
    base = {k: d82[k] for k in ("key", "pid", "fold", "y", "hd", "target_black")}  # 驗證端各識別器共用的欄位
    t82 = dict(np.load(RV / "m82_test.npz"))  # M82（5e）的測試端輸出
    tb_ = {k: t82[k] for k in ("qid", "hd", "target_black")}  # 測試端各識別器共用的欄位
    parts = [dict(np.load(ROOT / f"results/m77/val{v}.npz")) for v in FOLDS]  # M77 整局編碼器各折的驗證輸出
    e = {k: np.concatenate([p[k] for p in parts])  # 把各折的驗證輸出合併成一份
        for k in ("key", "fold", "y", "hd", "target_black", "opp_lab", "opp_m", "imp_lab", "imp_m")}  # 走訪要合併的各個欄位
    te = dict(np.load(ROOT / "results/m77/test.npz"))  # M77 整局編碼器的測試輸出
    val_out = {"5e": {**base, "opp_lab": d82["f5e_opp_lab"], "opp_m": d82["f5e_opp_m"],  # 驗證端：5e 與編碼器
            "imp_lab": d82["f5e_imp_lab"], "imp_m": d82["f5e_imp_m"]}, "enc": e}  # 5e 冒充者的等級與 margin；編碼器用合併後的 e
    test_out = {"5e": {**tb_, "opp_lab": t82["f5e_opp_lab"], "opp_m": t82["f5e_opp_m"]},  # 測試端：5e 與編碼器
        "enc": {k: te[k] for k in ("qid", "hd", "target_black", "opp_lab", "opp_m")}}  # 編碼器只取題號、讓子、顏色與對手側欄位
    used = ["5e"]  # used 記錄實際可用的識別器，5e 一定有
    for name in ids:  # 逐一要求的識別器
        if name == "5e":  # 5e 已經讀入
            continue  # 略過
        fv, ft = RV / f"m84_{name}_val.npz", RV / f"m84_{name}_test.npz"  # m84_variant.py 寫出的識別器輸出
        if not (fv.exists() and ft.exists()):  # 缺檔時
            print(f"identifier {name}: files missing, left out", flush=True)  # 提示該識別器缺檔
            continue  # 略過該識別器
        dp, tp = dict(np.load(fv)), dict(np.load(ft))  # 讀入該識別器的驗證與測試輸出
        assert np.array_equal(dp["key"], base["key"])  # 確認查詢順序與 M82 相同
        val_out[name] = {**base, "opp_lab": dp["f_opp_lab"], "opp_m": dp["f_opp_m"],  # 該識別器在驗證端的等級與 margin（基本欄位沿用 M82）
            "imp_lab": dp["f_imp_lab"], "imp_m": dp["f_imp_m"]}  # 冒充者的等級與 margin
        test_out[name] = {**tb_, "opp_lab": tp["f_opp_lab"], "opp_m": tp["f_opp_m"]}  # 該識別器在測試端的等級與 margin
        used.append(name)  # 記為可用的識別器
    return val_out, test_out, dict(zip(base["key"], base["pid"])), used  # 驗證、測試、局鍵→玩家、可用的識別器


def evidence(ident_out, val_fold, class_cond, pi0):  # 驗證折 val_fold 的每局對數證據
    """{game_key: log e [10]} of fold val_fold, calibrated on the other folds: pooled or class-conditional tables, current or corrected weights."""
    tr = ident_out["fold"] != val_fold  # 校正用的部分：折 val_fold 以外的其餘三折
    edges, cal, band_all, g_all = s2.fit(ident_out, tr)  # 以其餘三折擬合帶界與校正表
    if pi0:  # pi0 開關
        _, cal, _ = m87.corrected(ident_out, tr)  # 換成 M87 修正後的混合權重
    class_tables = m83.tables(ident_out, tr, cal, band_all, g_all, m83.KAPPA) if class_cond else None  # class_cond 開關時建依等級的證據表
    fold_queries = np.flatnonzero(ident_out["fold"] == val_fold)  # 取折 val_fold 的查詢
    tb = ident_out["target_black"][fold_queries]  # 這些查詢的本人是否執黑
    band = np.where(tb, np.searchsorted(edges[False], ident_out["opp_m"][fold_queries]),  # 每個查詢的 margin 帶，帶界依本人顏色選取
        np.searchsorted(edges[True], ident_out["opp_m"][fold_queries]))  # 本人執白時改用黑方的帶界
    g = s2.group_of(ident_out["hd"][fold_queries], tb)  # 每個查詢的組別（HD 與本人顏色）
    lab = ident_out["opp_lab"][fold_queries]  # 每個查詢配到的對手等級
    out = np.zeros((len(fold_queries), 10))  # 每個查詢 10 級的對數證據，先設為 0
    for k in (0, 1, 2):  # 三組：HD0、HD1 本人執黑、HD1 本人執白
        s_ = g == k  # 屬於第 k 組的查詢
        a = cal[k]["a"][band[s_]][:, None]  # 各查詢所在帶的混合權重 a
        ratio = (class_tables[k][:, lab[s_]].T if class_cond  # 各等級的比值：class_cond 時查依等級的表，否則查標籤差的表
            else cal[k]["ratio"][lab[s_][:, None] - np.arange(10)[None, :] + 9])  # 否則依標籤差（位移 9）查共用的比值表
        out[s_] = np.log((1 - a) + a * ratio)  # e(c)＝(1 − a)＋a·比值，取對數
    return dict(zip(ident_out["key"][fold_queries], out))  # 局鍵→對數證據


def add_bundle_arguments(ap):  # 註冊打包檢定的命令列參數
    """main 的參數定義段：把識別器清單、pi0 開關、證據帶下限、輸出檔名、結果 JSON 與必要識別器等參數加到解析器，沒有回傳值。"""
    ap.add_argument("--ids", default="5e,P3")  # 識別器清單
    ap.add_argument("--pi0", action="store_true")  # pi0 開關
    ap.add_argument("--floor", type=int, default=3)  # 證據帶下限
    ap.add_argument("--out", default="ct64")  # 輸出檔名
    ap.add_argument("--json", default="m86_bundle.json")  # 結果 JSON 的檔名
    ap.add_argument("--require", default="", help="identifiers that must be present; the run stops if one is missing")  # 必要的識別器，缺少就停止


def collect_fold_evidence(fold_data, IDS, val_out, pi0_options):  # 彙整各驗證折的每題證據
    """main 的準備段：逐一驗證折把主識別器各設定與編碼器的每局證據加總成每題證據，連同標籤、局數、玩家與降溫係數存進 fold_data，沒有回傳值。"""
    for fold in FOLDS:  # 驗證折 1–4
        true_levels, n_games, pid, questions = load_fold(fold)  # 該折的題目
        gk = list(questions["game_keys"])  # 各題的對局
        nq = len(true_levels)  # 該折的題數

        def qsum(game_evidence):  # 把每局證據加總成每題證據
            L = np.zeros((nq, 10))  # 每題 10 級的對數證據
            for i, g in enumerate(gk):  # 逐題
                for k in g:  # 逐局
                    if k in game_evidence:  # 該局有證據
                        L[i] += game_evidence[k]  # 累加
            return L  # 回傳每題證據
        fold_data[fold] = {"y": np.asarray(true_levels), "n": np.asarray(n_games), "pid": np.asarray(pid),  # 主識別器（各 id／cc／pi0）與編碼器的每題證據
            "main": {(a, c, p_): qsum(evidence(val_out[IDS[a]], fold, c, p_)) for a in range(len(IDS)) for c in (0, 1)  # 主識別器：各 id、cc 設定的每題證據
                for p_ in pi0_options}, "enc": {p_: qsum(evidence(val_out["enc"], fold, 0, p_)) for p_ in pi0_options}}  # 走訪 pi0 選項；編碼器在各 pi0 下的每題證據
        fold_data[fold]["T"] = np.array([TN[int(m)] for m in fold_data[fold]["n"]])[:, None]  # 依題目局數的降溫係數


def make_test_answer_builder(pr, test_out, val_out, key_pid, qids, IDS):  # 備妥測試端資料並建立建檔函式
    """main 的測試端準備段：備妥 ct9 機率、驗證端基礎決策與既有提交檔答案，建立依開關組合產生測試端答案的 build 函式；回傳 build、c28、c44 與讀提交檔的 sub。"""
    ct9_proba = pr[[f"p_{lv}" for lv in LEVELS]].to_numpy(float)  # ct9 的測試題機率
    dec = {}  # 驗證玩家對應基礎決策的表，稍後填入
    for f in FOLDS:  # 逐一驗證折
        true_levels, n_games, pid, questions = load_fold(f)  # 該折的題目
        base_proba = np.mean([np.load(ES / f"val{f}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 標準成員的基礎機率（種子 0-2 平均）
                for arm in s2.STD for s in (0, 1, 2)], axis=0)  # 走訪標準結構與種子 0-2，沿成員軸平均
        dec.update({p_: d_ for p_, n_, d_ in zip(pid, n_games, np.asarray(decide(base_proba), int)) if n_ == 20})  # 各驗證玩家 20 局題的基礎決策（估計密度比用）
    ct9 = pd.read_csv(ROOT / "submission_rank_ct9.csv", dtype=str).set_index("question_id").pred_rank.map(RANK)  # ct9 的測試決策，轉成等級索引
    nominal = np.diff(np.concatenate([[0.0], s2.QS, [1.0]]))  # 各 margin 帶的名目占比

    def test_evidence(name, class_cond, pi0, floor):  # 一個來源在測試端的每題證據與密度比
        """Question-level log-evidence [800, 10] of one source on the test (m78_build_candidate.py's rules) and its density ratio."""
        src_val, src_test = val_out[name], test_out[name]  # 該來源的驗證端與測試端輸出
        ones = np.ones(len(src_val["y"]), bool)  # 全選的遮罩：全部驗證查詢都用來校正
        edges, cal, vband, val_group = s2.fit(src_val, ones)  # 以全部驗證查詢擬合帶界與校正表
        cal_e = m87.corrected(src_val, ones)[1] if pi0 else cal  # pi0 時用修正後的權重
        band_of = lambda m, mb_: np.where(mb_, np.searchsorted(edges[True], m), np.searchsorted(edges[False], m))  # noqa: E731  依顏色取帶界算 margin 帶
        vb_imp = band_of(src_val["imp_m"], src_val["target_black"])  # 冒充者的 margin 帶
        test_band = band_of(src_test["opp_m"], ~src_test["target_black"])  # 測試對手的 margin 帶
        test_group = s2.group_of(src_test["hd"], src_test["target_black"])  # 測試查詢的組別
        assert all(k in key_pid for k in src_val["key"]), f"{name}: validation keys outside the anchor query set"  # 確認驗證查詢都屬於錨點題集
        vd = np.array([dec[key_pid[k]] for k in src_val["key"]])  # 驗證查詢所屬題目的基礎決策
        td = ct9.reindex(src_test["qid"]).to_numpy()  # 測試查詢所屬題目的基礎決策（ct9）
        num = den = 0.0  # 密度比的分子與分母，先歸零
        for b in range(4, 9):  # 高把握的帶（索引 4–8）
            w1 = (lambda lab, bb, d_, s: float((np.abs(lab[s & (bb == b)] - d_[s & (bb == b)]) <= 1).mean())  # noqa: E731  該帶裡配到的等級與決策相差 ≤ 1 的比例
                if (s & (bb == b)).any() else np.nan)  # 該帶沒有查詢時回傳 NaN
            av, ai, at = w1(src_val["opp_lab"], vband, vd, val_group >= 0), w1(src_val["imp_lab"],  # 驗證對手、冒充者、測試對手的一致率
                vb_imp, vd, val_group >= 0), w1(src_test["opp_lab"], test_band, td, test_group >= 0)  # 冒充者的帶與遮罩，接著算測試對手側
            w = int(((test_group >= 0) & (test_band == b)).sum())  # 該帶的測試查詢數當權重
            if w and np.isfinite([av, ai, at]).all():  # 三個比例都有值才計入
                num += w * (at - ai)  # 分子：測試對手高於冒充者的一致率
                den += w * (av - ai)  # 分母：驗證對手高於冒充者的一致率
        r_agree = float(np.clip(num / den, 0, 1))  # 一致率的密度比估計，限制在 0 到 1
        sh_v, sh_t = (float((vband[val_group >= 0] >= 3).mean() - nominal[3:].sum()),  # 驗證與測試的高帶超額占比
            float((test_band[test_group >= 0] >= 3).mean() - nominal[3:].sum()))  # 測試側：帶 >= 3 的占比減名目值
        r = float(min(r_agree, np.clip(sh_t / sh_v, 0, 1)))  # 兩種密度比估計取較低者
        R = m83.tables(src_val, ones, cal_e, vband, val_group, m83.KAPPA) if class_cond else None  # class_cond 時的依等級證據表
        logE = np.zeros((len(test_band), 10))  # 測試查詢的對數證據，先設為 0
        for k in (0, 1, 2):  # 三組：HD0、HD1 本人執黑、HD1 本人執白
            s = test_group == k  # 屬於第 k 組的測試查詢
            aw = (r * cal_e[k]["a"] * (np.arange(len(cal_e[k]["a"])) >= floor))[test_band[s]][:, None]  # 權重乘上密度比，低於 floor 的帶歸零
            lab = src_test["opp_lab"][s]  # 這些查詢配到的對手等級
            ratio = R[k][:, lab].T if class_cond else cal_e[k]["ratio"][lab[:, None] - np.arange(10)[None, :] + 9]  # 各等級的比值：class_cond 時查依等級的表，否則查標籤差的表
            logE[s] = np.log((1 - aw) + aw * ratio)  # 每局的對數證據
        return pd.DataFrame(logE).groupby(src_test["qid"]).sum().reindex(qids).fillna(0.0).to_numpy(), r  # 依題加總成題目層證據，並回傳密度比
    sub = lambda k: pd.read_csv(ROOT / f"submission_rank_{k}.csv",  # noqa: E731  讀提交檔並對齊到 qids（ct9 機率檔）的題目順序
        dtype=str).set_index("question_id").pred_rank.reindex(qids).to_numpy()  # 以題號為索引，依 qids 的題序取等級
    c9, c28, c44 = sub("ct9"), sub("ct28"), sub("ct44")  # ct9／ct28／ct44 的答案
    lev = np.array(LEVELS)  # 等級名稱陣列，把索引轉回名稱
    locked = c28 != c9  # ct28 改過的題鎖定
    nq_t = pd.Series(test_out["5e"]["qid"]).value_counts().reindex(qids).to_numpy()  # 每個測試題的局數
    test_temp = np.array([TN[int(m)] for m in nq_t])[:, None]  # 測試題的降溫係數
    cache = {}  # 測試證據的快取

    def build(switch_combo, floor):  # 依組合 switch_combo 建立測試端的答案
        km = (IDS[switch_combo[0]], switch_combo[2], switch_combo[4], floor)  # 主來源的快取鍵
        if km not in cache:  # 尚未計算
            cache[km] = test_evidence(*km)  # 計算並快取
        L, r_main = cache[km]  # 主來源的證據與密度比
        r_enc = None  # 編碼器的密度比，沒開 enc 時為 None
        if switch_combo[1]:  # enc 開關
            ke = ("enc", 0, switch_combo[4], floor)  # 編碼器的快取鍵
            if ke not in cache:  # 尚未計算
                cache[ke] = test_evidence(*ke)  # 計算並快取
            L = L + U_ENC * cache[ke][0]  # 以權重 0.5 加上編碼器證據
            r_enc = cache[ke][1]  # 記下編碼器的密度比
        L = L * test_temp if switch_combo[3] else L  # temp 開關：依局數降溫
        return np.where(locked, c28, lev[mb.decisions(ct9_proba, L, 0.5, 3.0, 0.6)[2]]), r_main, r_enc  # 鎖定題用 ct28，其餘只在邊界區內依融合後驗改決策
    return build, c28, c44, sub  # 交回建檔函式、舊答案與讀檔函式


def main():  # 打包檢定與建檔
    ap = argparse.ArgumentParser()  # 建立命令列解析器
    add_bundle_arguments(ap)  # 定義命令列參數
    args = ap.parse_args()  # 解析命令列參數
    val_out, test_out, key_pid, IDS = sources(args.ids.split(","))  # 讀入各識別器的驗證與測試輸出
    missing = [x for x in args.require.split(",") if x and x not in IDS]  # 檢查必要的識別器是否齊全
    if missing:  # 缺少必要的識別器
        sys.exit(f"required identifier(s) missing: {missing}; nothing written")  # 停止，不寫任何檔
    pi0_options = (0, 1) if args.pi0 else (0,)  # pi0 開關的可選值，沒給 --pi0 就只有關
    COMBOS = list(itertools.product(range(len(IDS)), (0, 1), (0, 1), (0, 1), pi0_options))  # 所有組合（識別器、enc、cc、temp、pi0）
    off = COMBOS[0]  # off＝全關的組合
    rep = {"ids": IDS, "floor": args.floor}  # 報告：識別器清單與證據帶下限
    label = lambda c: "+".join(x for x in ((f"id={IDS[c[0]]}" if c[0] else ""),  # noqa: E731  組合的文字標籤
            "enc" * c[1], "cc" * c[2], "temp" * c[3], "pi0" * c[4]) if x) or "all off"  # 各開關的名稱（enc、cc、temp、pi0）；全關時為 all off
    fold_data = {}  # 各折預先算好的每題證據
    collect_fold_evidence(fold_data, IDS, val_out, pi0_options)  # 先備妥各折的每題證據
    L_of = lambda v, c: (fold_data[v]["main"][(c[0], c[2], c[4])] + c[1] * U_ENC  # noqa: E731  組合 c 在折 v 的每題證據
        * fold_data[v]["enc"][c[4]]) * (fold_data[v]["T"] if c[3] else 1.0)  # 編碼器的證據；開啟降溫時再乘溫度 T
    half = (list(FOLDS[:2]), list(FOLDS[2:]))  # 兩半：折 {1, 2} 與 {3, 4}
    picks = None  # 各折選到的組合，第一組種子時才決定
    seed_pass = []  # 各組種子是否通過
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子（第二組沿用第一組的選擇）
        combo_scores = {}  # (組合, 折) -> 每題得分
        for fold in FOLDS:  # 逐折
            base_proba = np.mean([np.load(ES / f"val{fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 基礎集成的平均機率
                    for arm in s2.STD for s in seeds], axis=0)  # 走訪標準結構與指定種子，沿成員軸平均
            for combo in COMBOS:  # 逐一組合
                L = L_of(fold, combo)  # 組合 combo 在折 fold 的每題證據
                combo_scores[(combo, fold)] = SM[  # 融合後期望分數決策的得分
                    ((base_proba * np.exp(L - L.max(axis=1, keepdims=True))) @ SM).argmax(1), fold_data[fold]["y"]]  # 機率乘證據後取期望分數最高的等級，對照正解
        fold_scores = {c: np.array([balanced_mean_over_n(combo_scores[(c, v)], fold_data[v]["y"],  # 各組合在各折的類別平衡分數
                        fold_data[v]["n"], sizes=SIZES) for v in FOLDS]) for c in COMBOS}  # 該折的局數與分段；走訪各折與各組合
        if picks is None:  # 只在種子 0-2 上選擇
            fi = {v: i for i, v in enumerate(FOLDS)}  # 折編號對應到分數陣列的位置
            best = lambda fl: max(COMBOS, key=lambda c: fold_scores[c][[fi[v] for v in fl]].mean())  # noqa: E731  在指定折上平均分數最高的組合
            picks = {**{v: best(half[1]) for v in half[0]}, **{v: best(half[0]) for v in half[1]}}  # 每折用另一半選出的組合
            final = best(list(FOLDS))  # 另取四折全體的最佳者
            print(f"scores of the {len(COMBOS)} combinations (mean over the four folds, seeds 0-2; difference to all "  # 分數表的標題
                f"off; the best 14 and the single switches):")  # 標題後半：只列最佳 14 個與單一開關
            singles = [c for c in COMBOS if sum(1 for x in c if x) == 1]  # 只開一個開關的組合
            for combo in sorted(COMBOS, key=lambda c: -fold_scores[c].mean())[:14] + singles:  # 前 14 名與各單一開關
                print(f"  {label(combo):30s} {fold_scores[combo].mean():.4f}  "  # 平均分數、對全關的差與各折差
                    f"{fold_scores[combo].mean() - fold_scores[off].mean():+.4f}   folds "  # 對全關的平均差，接各折的標題
                    + " ".join(f"{x:+.4f}" for x in fold_scores[combo] - fold_scores[off]))  # 各折對全關的差
            print(f"picked on folds {half[0]}: {label(best(half[0]))} | picked on folds {half[1]}: "  # 兩半與全體各自選到的組合
                f"{label(best(half[1]))} | on all four: {label(final)}")  # 第二半選到的組合與四折全體的選擇
            rep["table"] = {label(c): {"mean": float(fold_scores[c].mean()),  # 全部組合的分數表
                    "diff": float(fold_scores[c].mean() - fold_scores[off].mean()),  # 對全關的平均差
                    "per_fold_diff": (fold_scores[c] - fold_scores[off]).tolist()} for c in COMBOS}  # 各折對全關的差；走訪全部組合
            rep["picks"] = {"from_first_half": label(best(half[0])),  # 記下選擇
                "from_second_half": label(best(half[1])), "all_folds": label(final)}  # 後半折與全部折選到的組合
        true_levels, n_games, pid = (np.concatenate([fold_data[v][k] for v in FOLDS]) for k in ("y", "n", "pid"))  # 合併四折的標籤、局數與玩家
        new = np.concatenate([combo_scores[(picks[v], v)] for v in FOLDS])  # 交叉擬合的組合的每題得分
        old = np.concatenate([combo_scores[(off, v)] for v in FOLDS])  # 全關的每題得分
        dd = paired_diff(new, old, true_levels, pid, n_games, sizes=SIZES, n=5000)  # 交叉擬合組合對全關的配對差
        pf = [float(fold_scores[picks[v]][i] - fold_scores[off][i]) for i, v in enumerate(FOLDS)]  # 各折的類別平衡分數差
        good = (dd["ci95"][0] > 0) and (dd["diff"] >= 0.0025) and (sum(e > 0 for e in pf) >= 3)  # 判定：CI 下界 > 0、差 ≥ 0.0025、≥ 3/4 折為正
        print(f"seeds {seeds}: cross-fitted bundle vs all off {dd['diff']:+.4f} [{dd['ci95'][0]:+.4f}, "  # 記錄差、各折、各題目局數的差與改動比例
            f"{dd['ci95'][1]:+.4f}]  folds " + " ".join(f"{e:+.4f}" for e in pf) + "  by n "  # 信賴區間上界、各折的差，接「by n」標題
            + " ".join(f"{m}: {x:+.4f}" for m, x in dd["by_n"].items())  # 各題目局數的差
            + f"  changed {float((new != old).mean()):.3f} -> {'PASS' if good else 'no'}")  # 決策改動的比例與是否通過
        fb = np.concatenate([combo_scores[(final, v)] for v in FOLDS])  # 全體選出的組合的每題得分
        df = paired_diff(fb, old, true_levels, pid, n_games, sizes=SIZES, n=5000)  # 對全關的配對差（未交叉擬合，只報告）
        print(f"seeds {seeds}: (not cross-fitted, report) the all-folds pick {label(final)} vs all off "  # 印出只報告的比較
            f"{df['diff']:+.4f} [{df['ci95'][0]:+.4f}, {df['ci95'][1]:+.4f}]")  # 訊息後半：差與 95% 信賴區間
        rep[f"seeds_{seeds[0]}"] = {"bundle_vs_off": {**dd, "per_fold": pf, "pass": bool(good)},  # 收集這組種子的結果
            "final_pick_vs_off_not_crossfitted": df}  # 全折選擇對全關（未交叉擬合）的比較
        seed_pass.append(good)  # 記下這組種子是否通過
    passed = bool(all(seed_pass) and final != off)  # 兩組都過且選到的不是全關才算通過
    rep["passed_cv"] = passed  # 把 CV 判定存入報告
    print(f"PRE-REGISTERED: bundle passes: {'YES' if passed else 'NO'}")  # 印出預先登記的判定
    # ---- 測試端
    pr = pd.read_csv(ROOT / "submission_rank_ct9_proba.csv", dtype={"question_id": str})  # 讀入 ct9（基礎集成）的機率檔
    qids = pr.question_id.to_numpy()  # 測試題的題號
    build, c28, c44, sub = make_test_answer_builder(pr, test_out, val_out, key_pid, qids, IDS)  # 取得測試端建檔函式與舊檔答案
    base44, r0, _ = build(off, 3)  # 全關＋q90 建出的答案與密度比
    repro = bool((base44 == c44).all())  # 是否逐題重現 ct44
    print(f"builder with every switch off (floor q90) reproduces ct44: "  # 印出重現結果與密度比
        f"{'exact' if repro else f'FAILED, {int((base44 != c44).sum())} questions differ'} (density ratio {r0:.3f})")  # 完全相同或不同的題數，括號附密度比
    fin, r_main, r_enc = build(final, args.floor)  # 以全體選出的組合建檔
    ch = fin != c44  # 與 ct44 不同的題
    pub = np.char.startswith(qids.astype(str), "pub_")  # Public 題的標記
    jump = np.abs(np.array([RANK[x] for x in fin]) - np.array([RANK[x] for x in c44]))  # 每題與 ct44 相差的級數
    print(f"test, combination {label(final)}, bands >= index {args.floor}: density ratio main {r_main:.3f}"  # 記錄密度比與改動題數
        + (f", encoder {r_enc:.3f}" if r_enc is not None else "") + f"; {int(ch.sum())} questions differ from ct44 "  # 有編碼器時附其密度比，接與 ct44 不同的題數
        f"(public {int(ch[pub].sum())}, private {int(ch[~pub].sum())}; one level {int((jump == 1).sum())}, two or more {int((jump >= 2).sum())}); vs ct28 {int((fin != c28).sum())}")  # Public／Private 與改動級數的分布、對 ct28 的差異
    rep["test"] = {"repro_ct44": repro, "r_main": r_main, "r_enc": r_enc, "changed_vs_ct44": int(ch.sum()),  # 測試端摘要
        "public": int(ch[pub].sum()), "private": int(ch[~pub].sum()), "two_or_more": int((jump >= 2).sum())}  # Public、Private 的改動題數與跳兩級以上的題數
    rep["adopt"] = bool(passed and repro)  # CV 通過且能重現 ct44 才採用
    rep["file"] = args.out  # 記下輸出檔的名稱
    if rep["adopt"]:  # 採用時寫出候選檔
        f = ROOT / f"submission_rank_{args.out}.csv"  # 候選提交檔的路徑
        write_submission(list(zip(qids, fin)), f)  # 寫出提交檔
        rep["md5"] = hashlib.md5(f.read_bytes()).hexdigest()[:12]  # 記錄 md5（取前 12 碼）
        print(f"{args.out} written, md5 {rep['md5']}")  # 印出檔名與 md5
        for other in ("ct64", "ct70", "ct71"):  # 與先前的打包檔比較
            if other != args.out and (ROOT / f"submission_rank_{other}.csv").exists():  # 檔案存在且不是自己
                co = sub(other)  # 讀入先前打包檔的答案
                print(f"   vs {other}: {int((fin != co).sum())} questions differ (public "  # 印出不同的題數（public / private）
                    f"{int(((fin != co) & pub).sum())}, private {int(((fin != co) & ~pub).sum())})")  # 訊息後半：Public 與 Private 各自不同的題數
                rep["test"][f"changed_vs_{other}"] = int((fin != co).sum())  # 記錄不同的題數
    (RV / args.json).write_text(json.dumps(rep, indent=1, default=float))  # 寫出結果 JSON
    print("written")  # 提示已寫出
    subprocess.run([sys.executable, "-I", "scripts/m_series/m84_variant.py", "--stage", "finalize"], cwd=ROOT)  # 重寫 upload_next/ 的上傳指示


if __name__ == "__main__":  # 直接執行時
    main()  # 執行打包檢定
