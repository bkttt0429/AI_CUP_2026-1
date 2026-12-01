"""Section 4M (2026-11-10): test-side candidate from a given opponent identifier (fused five components: m73_*.npz; later the encoder).
 1 label-free density ratio r: within-one agreement of the matched label with the model's own decision, bands above the impostor q95,
   test opponents vs validation opponents, both net of the impostors (as m71_test_diag A)
 2 CV expectation at density r (weights x r): anchors on all levels / inside the boundary region only / pairwise act-at-0.6
 3 files: ct<A> = ct28 locked on the pushed questions + anchored decision inside the boundary region (bands >= q90, a = r x validation a);
          ct<B> = the same with the pairwise posterior >= 0.6 rule
  python -I scripts/m_series/m78_build_candidate.py --source fused --out 42 43
"""
import argparse  # 解析命令列參數
import hashlib  # 計算提交檔的 md5
import sys  # 調整模組搜尋路徑
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算
import pandas as pd  # 讀寫提交檔與機率檔

ROOT = Path.cwd()  # 以目前目錄當專案根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄模組可匯入
from aicup.metric import LEVELS  # noqa: E402  十個等級的順序
from aicup.qeval import SIZES, paired_diff  # noqa: E402  題目局數清單與配對 bootstrap
from aicup.submission import write_submission  # noqa: E402  寫出提交檔
import m71_cv_density as cv_density  # noqa: E402  錨點稀疏化
import m71_step2 as s2  # noqa: E402  錨點證據的校準
import m76_boundary as mb  # noqa: E402  邊界區域的決策規則
from ens_compare import ES, load_fold  # noqa: E402  折外機率與驗證折
from m43_gate import decide  # noqa: E402  期望分決策

RANK = {lv: i for i, lv in enumerate(LEVELS)}  # 等級名稱轉成索引
ap = argparse.ArgumentParser()  # 建立參數解析器
ap.add_argument("--source", choices=("fused", "encoder", "matcher", "file"), default="fused")  # 識別器來源：fused、encoder、matcher 或 file
ap.add_argument("--out", nargs=2, default=["42", "43"])  # 兩個輸出檔的編號
ap.add_argument("--val")  # file 來源的驗證檔路徑
ap.add_argument("--test")  # file 來源的測試檔路徑
ap.add_argument("--prefix", default="f_")  # file 來源的欄位前綴
ap.add_argument("--ref", default=None)  # 比較用的參考檔
a = ap.parse_args()  # 解析命令列參數
REF = a.ref or ("ct42" if a.source == "matcher" else "ct41")  # 預設的參考檔
if a.source == "file":  # M84：任一識別器、採 m82_eval.py 格式的檔案（--val、--test、--prefix）
    d = dict(np.load(a.val))  # 讀入驗證檔
    t = dict(np.load(a.test))  # 讀入測試檔
    p_ = a.prefix  # 欄位前綴
    val_queries = {**{k: d[k] for k in ("key", "pid", "fold", "y", "hd", "target_black")},  # 驗證查詢表
        "opp_lab": d[p_ + "opp_lab"], "opp_m": d[p_ + "opp_m"], "imp_lab": d[p_ + "imp_lab"], "imp_m": d[p_ + "imp_m"]}  # 加上前綴 p_ 的對手側與冒充者欄位
    T = {"qid": t["qid"], "hd": t["hd"], "target_black": t["target_black"], "opp_lab": t[p_ + "opp_lab"],  # 測試查詢表
        "opp_m": t[p_ + "opp_m"], "tgt_lab": t[p_ + "tgt_lab"], "tgt_m": t[p_ + "tgt_m"]}  # 前綴 p_ 的對手 margin 與本人側標籤、margin
elif a.source == "matcher":  # M82：五成分＋學習式條件化配對器（m82_eval.py 的檔案，前綴 f5e_）
    d = dict(np.load(ROOT / "results/r_variants/m82_val.npz"))  # 讀入 M82 的驗證輸出
    t = dict(np.load(ROOT / "results/r_variants/m82_test.npz"))  # 讀入 M82 的測試輸出
    val_queries = {**{k: d[k] for k in ("key", "pid", "fold", "y", "hd", "target_black")},  # 驗證查詢表
        "opp_lab": d["f5e_opp_lab"], "opp_m": d["f5e_opp_m"], "imp_lab": d["f5e_imp_lab"], "imp_m": d["f5e_imp_m"]}  # f5e_ 識別器的對手側與冒充者欄位
    T = {"qid": t["qid"], "hd": t["hd"], "target_black": t["target_black"], "opp_lab": t["f5e_opp_lab"],  # 測試查詢表
        "opp_m": t["f5e_opp_m"], "tgt_lab": t["f5e_tgt_lab"], "tgt_m": t["f5e_tgt_m"]}  # f5e_ 的對手 margin 與本人側標籤、margin
elif a.source == "fused":  # M73 的五成分融合
    d = dict(np.load(ROOT / "results/r_variants/m73_val.npz"))  # 讀入 M73 的驗證輸出
    t = dict(np.load(ROOT / "results/r_variants/m73_test.npz"))  # 讀入 M73 的測試輸出
    val_queries = {**{k: d[k] for k in ("key", "pid", "fold", "y", "hd", "target_black")},  # 驗證查詢表（融合欄位 f_）
        "opp_lab": d["f_opp_lab"], "opp_m": d["f_opp_m"], "imp_lab": d["f_imp_lab"], "imp_m": d["f_imp_m"]}  # f_ 融合的對手側與冒充者欄位
    T = {"qid": t["qid"], "hd": t["hd"], "target_black": t["target_black"], "opp_lab": t["f_opp_lab"],  # 測試查詢表
        "opp_m": t["f_opp_m"], "tgt_lab": t["f_tgt_lab"], "tgt_m": t["f_tgt_m"]}  # f_ 的對手 margin 與本人側標籤、margin
else:  # encoder：M77 的整局編碼器
    parts = [dict(np.load(ROOT / f"results/m77/val{f}.npz")) for f in (1, 2, 3, 4)]  # 讀入 M77 四個驗證折的檔案
    val_queries = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "opp_best"}  # 合併四折的驗證查詢（不含 opp_best 欄）
    t = dict(np.load(ROOT / "results/m77/test.npz"))  # 讀入 M77 的測試檔
    T = {k: t[k] for k in ("qid", "hd", "target_black", "opp_lab", "opp_m", "tgt_lab", "tgt_m")}  # 測試查詢表：只留需要的欄位
edges, cal, vband, val_group = s2.fit(val_queries, np.ones(len(val_queries["y"]), bool))  # 以全部驗證查詢校準，供測試端使用
band_of = lambda m, model_black: np.where(model_black,  # noqa: E731  依模型顏色把 margin 換成帶
    np.searchsorted(edges[True], m), np.searchsorted(edges[False], m))  # 執黑用黑方的分位邊界，否則用白方的
vb_imp = band_of(val_queries["imp_m"], val_queries["target_black"])  # 驗證冒充者的帶
test_band = band_of(T["opp_m"], ~T["target_black"])  # 測試對手的帶
test_group = s2.group_of(T["hd"], T["target_black"])  # 測試查詢的分組
dec = {}  # 驗證玩家 n = 20 題的模型決策
for f in (1, 2, 3, 4):  # 逐一驗證折
    y, n, pid, q = load_fold(f)  # 這一折的標籤、局數、玩家與題目資料
    base_proba = np.mean([np.load(ES / f"val{f}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 折外機率：各結構乘種子 0-2 的平均
            for arm in s2.STD for s in (0, 1, 2)], axis=0)  # 走訪標準結構與種子 0-2，沿成員軸平均
    dd = np.asarray(decide(base_proba), int)  # 種子 0-2 平均機率的期望分決策
    dec.update({p_: d_ for p_, n_, d_ in zip(pid, n, dd) if n_ == 20})  # 只記 n = 20 的題
vd = np.array([dec[p_] for p_ in val_queries["pid"]])  # 驗證查詢取所屬玩家 n = 20 題的模型決策
ct9 = pd.read_csv(ROOT / "submission_rank_ct9.csv", dtype=str).set_index("question_id").pred_rank.map(RANK)  # 讀入 ct9 檔的答案並轉成等級索引
td = ct9.reindex(T["qid"]).to_numpy()  # 測試查詢取 ct9 檔中所屬題目的答案
num = den = 0.0  # 吻合法密度比的分子與分母
for b in range(4, 9):  # 高於冒充者 q95 的各帶
    w1 = (lambda lab, bb, d_, s: float((np.abs(lab[s & (bb == b)] - d_[s & (bb == b)]) <= 1).mean())  # noqa: E731  本帶的鄰級內吻合率
        if (s & (bb == b)).any() else np.nan)  # 本帶沒有查詢時回傳 NaN
    av, ai, at = w1(val_queries["opp_lab"], vband, vd, val_group >= 0), w1(val_queries["imp_lab"],  # 本帶的鄰級內吻合率：驗證對手、驗證冒充者、測試對手
        vb_imp, vd, val_group >= 0), w1(T["opp_lab"], test_band, td, test_group >= 0)  # 冒充者的帶與遮罩，接著算測試對手側
    w = int(((test_group >= 0) & (test_band == b)).sum())  # 本帶的測試查詢數，當累加的權重
    if w and np.isfinite([av, ai, at]).all():  # 三者都有值才計入
        num += w * (at - ai)  # 分子：測試對手扣掉冒充者水準後加權累加
        den += w * (av - ai)  # 分母：驗證對手扣掉冒充者水準後加權累加
r_agree = float(np.clip(num / den, 0, 1))  # 吻合法的密度比，限制在 0 到 1
nominal = np.diff(np.concatenate([[0.0], s2.QS, [1.0]]))  # 各帶的名目占比
sh_v, sh_t = (float((vband[val_group >= 0] >= 3).mean() - nominal[3:].sum()),  # 驗證與測試在 q90 以上的超額占比
    float((test_band[test_group >= 0] >= 3).mean() - nominal[3:].sum()))  # 測試側：帶 >= 3 的占比減名目值
# 在 CV 中權重偏低幾乎沒有損失（滿密度、權重 x0.74：+0.0080，權重相符為 +0.0078），權重偏高則約損失 0.001，所以取兩個不用標籤的估計中「較低」的那一個
r = float(min(r_agree, np.clip(sh_t / sh_v, 0, 1)))  # 吻合法與占比法取較低者
print(f"source {a.source}: density ratio: agreement-based {r_agree:.3f}, share-based {sh_t / sh_v:.3f} -> used r = "  # 印出兩種密度比與採用的 density_ratio
    f"{r:.3f} (the lower one); excess above q90: test {sh_t:+.4f}, validation {sh_v:+.4f}")  # 訊息後半：採用的 r 與測試、驗證的超額
# 只報告：冒充者的虛無分布能否套用到測試端？測試題「本人」那一側對候選池（他們的玩家不在池內）
tt_b = band_of(T["tgt_m"], T["target_black"])  # 測試本人側查詢的帶
print("null check, share of own-side queries at or above the impostor q90 / q99 / q99.9 (nominal 0.100 / 0.010 / "  # 印出各分位以上的占比
    "0.001): test " + " / ".join(f"{float((tt_b[test_group >= 0] >= b).mean()):.4f}" for b in (3, 6, 8))  # 訊息後半：測試本人側在三個門檻以上的占比
                                                      + "; validation "  # 驗證冒充者與測試對手側
                                                      + " / ".join(f"{float((vb_imp[val_group >= 0] >= b).mean()):.4f}"  # 驗證冒充者在各門檻以上的占比
                                                          for b in (3, 6, 8)) + "; opponent side: test "  # 走訪三個門檻帶，接測試對手側的標題
                                                      + " / ".join(  # 以斜線串接測試對手側的占比
                                                          f"{float((test_band[test_group >= 0] >= b).mean()):.4f}"  # 測試對手側在該門檻以上的占比
                                                          for b in (3, 6, 8))  # 走訪門檻帶 3、6、8
                                                      + "; validation "  # 驗證對手側
                                                      + " / ".join(f"{float((vband[val_group >= 0] >= b).mean()):.4f}"  # 驗證對手側在各門檻以上的占比
                                                          for b in (3, 6, 8)))  # 走訪門檻帶 3、6、8，結束 print
print(f"CV expectation at density {r:.2f} with weights x{r:.2f} (three thinning draws):")  # CV 期望的標題
for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
    acc = {"all levels": [], "region only": [], "pair >= 0.6": []}  # 三種決策方式的結果
    for draw in (1, 2, 3):  # 三次稀疏抽樣
        data = mb.fold_data(val_queries, cv_density.thin(val_queries, r, draw), r, seeds)  # 密度 density_ratio、權重 × density_ratio 的各折資料
        y, n, pid = (np.concatenate([x[k] for x in data]) for k in (0, 1, 2))  # 合併各折的標籤、局數與玩家
        cols = {k: [] for k in acc}  # 三種決策方式各折的決策，稍後收集
        d0s = []  # 各折基礎集成的決策，稍後收集
        for yy, nn, pp, base_proba, question_evidence in data:  # 逐折
            d0, dA, dAr, pair_decision, _ = mb.decisions(base_proba, question_evidence, 0.5, 3.0, 0.6)  # 這一折的各種決策
            d0s.append(d0)  # 收集基礎集成的決策
            cols["all levels"].append(dA)  # 收集錨點作用在所有等級的決策
            cols["region only"].append(dAr)  # 收集只在邊界區域內的決策
            cols["pair >= 0.6"].append(pair_decision)  # 收集成對後驗 >= 0.6 才動的決策
        d0 = np.concatenate(d0s)  # 基礎集成的決策
        for k in acc:  # 逐一決策方式
            method_decision = np.concatenate(cols[k])  # 這種決策方式合併各折後的決策
            q = paired_diff(mb.S[method_decision, y], mb.S[d0, y], y, pid, n, sizes=SIZES, n=2000)  # 對基礎集成決策的配對差與信賴區間
            acc[k].append((q["diff"], q["ci95"][0], float((method_decision != d0).mean())))  # 記下差值、CI 下界與改動比例
    print(f"  seeds {seeds}: " + " | ".join(f"{k}: {np.mean(x, axis=0)[0]:+.4f} (CI lower "  # 印出三次抽樣的平均
            f"{np.mean(x, axis=0)[1]:+.4f}, changed {np.mean(x, axis=0)[2]:.3f})" for k, x in acc.items()))  # 信賴區間下界與改動比例，逐變體串接
# 測試端的證據
logE = np.zeros((len(test_band), 10))  # 測試查詢的對數證據
for k in (0, 1, 2):  # 三個分組
    s = test_group == k  # 屬於這個分組的測試查詢
    aw = r * cal[k]["a"] * (np.arange(len(cal[k]["a"])) >= 3)  # 錨點權重乘 density_ratio，且只用 >= q90 的帶
    dd = T["opp_lab"][s][:, None] - np.arange(10)[None, :]  # 對手標籤與十個等級的標籤差
    logE[s] = np.log((1 - aw[test_band[s]])[:, None] + aw[test_band[s]][:, None] * cal[k]["ratio"][dd + 9])  # 測試查詢的對數證據 log e(c)
ct9_proba = pd.read_csv(ROOT / "submission_rank_ct9_proba.csv", dtype={"question_id": str})  # 讀入 ct9 的測試機率檔
cols_ = [f"p_{lv}" for lv in LEVELS]  # 十個等級的機率欄名
question_evidence = pd.DataFrame(logE).groupby(T["qid"]).sum().reindex(ct9_proba.question_id).fillna(0.0).to_numpy()  # 依題號加總證據並對齊機率檔的題目順序
base_proba = ct9_proba[cols_].to_numpy(float)  # ct9 的機率矩陣
d0, dA, dAr, pair_decision, region = mb.decisions(base_proba, question_evidence, 0.5, 3.0, 0.6)  # 測試題的各種決策
sub = lambda k: pd.read_csv(ROOT / f"submission_rank_{k}.csv",  # noqa: E731  讀入提交檔並對齊題目順序
    dtype=str).set_index("question_id").pred_rank.reindex(ct9_proba.question_id).to_numpy()  # 以題號為索引，依 ct9_proba 的題序取等級
c9, c28, c41 = sub("ct9"), sub("ct28"), sub(REF)  # ct9、ct28 與參考檔的答案
lev = np.array(LEVELS)  # 等級名稱陣列，供索引轉回名稱
assert (lev[d0] == c9).all()  # 確認基礎集成的決策重現 ct9
locked = c28 != c9  # 鎖定 ct28 推移翻動的題
pub = ct9_proba.question_id.str.startswith("pub_").to_numpy()  # Public 題遮罩
for name, method_decision in ((a.out[0], dAr), (a.out[1], pair_decision)):  # 兩個輸出：只在區域內、成對 0.6
    final = np.where(locked, c28, lev[method_decision])  # 鎖定題用 ct28，其餘用新決策
    write_submission(list(zip(ct9_proba.question_id, final)), ROOT / f"submission_rank_ct{name}.csv")  # 寫出這個候選的提交檔
    for ref_n, ref in (("ct28", c28), (REF, c41)):  # 與 ct28 及參考檔比較
        ch = final != ref  # 答案與這個參考檔不同的題
        print(  # 印出差異題數（對 ct28 另列推移方向）
            f"ct{name} vs {ref_n}: {int(ch.sum())} differ (public {int(ch[pub].sum())}, private {int(ch[~pub].sum())})"  # 差異題數，分 Public 與 Private
            + (("; moves " + str(pd.Series([f'{x}->{y_}' for x, y_ in zip(ref[ch], final[ch])])  # 僅對 ct28：統計「舊等級->新等級」的推移
                        .value_counts().head(12).to_dict())) if ref_n == "ct28" else ""))  # 取最常見的 12 種；其他參照檔不附
    jump = np.abs(np.array([RANK[x] for x in final]) - np.array([RANK[x] for x in c28]))  # 相對於 ct28 改動的級數
    print(f"   changes vs ct28 by size: one level {int((jump == 1).sum())}, two or more {int((jump >= 2).sum())}; md5 "  # 印出改動級數的分布與檔案 md5
        f"{hashlib.md5((ROOT / f'submission_rank_ct{name}.csv').read_bytes()).hexdigest()[:12]}")  # 提交檔 md5 的前 12 碼
Pn = base_proba * np.exp(question_evidence - question_evidence.max(1, keepdims=True))  # 基礎機率乘上錨點證據（先減去每題最大值避免溢位）
Pn /= Pn.sum(1, keepdims=True)  # 重新正規化成每題總和為 1
out = ct9_proba.copy()  # 複製 ct9 的機率表當輸出
out[cols_] = Pn  # 換上加入錨點證據後的機率
out.to_csv(ROOT / f"submission_rank_ct{a.out[0]}_proba.csv", index=False)  # 寫出加入錨點證據後的機率檔
print(f"boundary region covers {float(region.mean()):.3f} of the test questions; locked {int(locked.sum())}")  # 邊界區域涵蓋率與鎖定題數
