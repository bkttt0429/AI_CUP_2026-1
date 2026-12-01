"""Section 4M M103 (2026-11-13, report only): which new changes are stable? ct75s (changes shared by two recipes) reads +1.0 point
above ct44 on the Public half while the changes of a single recipe lose points. Generalisation as stability selection: a change of
the reference recipe (bundle v5: SP2e + encoder + class-conditional tables + tempering + pi0, all bands, test-side rules, no reversal
of ct44's changes) is characterised by
  support   how many of four other recipes, built on other identifier networks, make the same change
            (SP = M88 nets + matcher, S2 = M90 seed 0 alone, S3c = seed-3 20k-step nets, S3 = the same with external players);
  loo       the share of leave-one-game-out versions of the question in which the reference recipe still makes that change;
  margin    the expected-score margin of the change under the reference posterior.
CV under the test rules (as m90_testmimic.py): precision and mean gain of the changes by each characteristic, and the scores of
composition rules against "shared with SP" (ct75s's rule). Then the same characteristics on the test set for the 20 Public
questions whose group outcome is known (A shared: +1.0 point; B: -1.26; C: -1.90) - the back-test of every rule.
  python -I scripts/m_series/m103_stability.py
"""
import json  # 寫出報告
import sys  # 調整模組搜尋路徑
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算
import pandas as pd  # 讀取提交檔與整理表格

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同資料夾的實驗模組可被匯入
from aicup.metric import LEVELS  # noqa: E402  匯入前須先設定 sys.path；10 個等級名稱
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  類別平衡分數與成對比較
import m71_step2 as s2  # noqa: E402  錨點證據的分帶與校準（M71 第 2 步）
import m76_boundary as mb  # noqa: E402  邊界區決策（M76）
import m83_classcond as m83  # noqa: E402  依等級的條件證據表（M83）
import m86_bundle as b  # noqa: E402  各識別器來源與共用常數（M86）
import m87_pi0 as m87  # noqa: E402  修正後的混合權重（M87）
from ens_compare import ES, FOLDS, load_fold  # noqa: E402  驗證折的題目與成員機率

R_ENC = 0.713  # 編碼器的測試端密度比
REC = {"v44": ("5e", 0, 0, 0, 0, 3, 0.851), "v3": ("SP", 1, 1, 1, 1, 1, 0.875), "v5": ("SP2e", 1, 1, 1, 1, 1, 0.852),  # 各配方 = (識別器, 加編碼器, 條件表, 降溫, pi0 修正, 最低分帶, 密度比)
    "s2": ("S2", 1, 1, 1, 1, 1, 0.734), "s3c": ("S3c", 1, 1, 1, 1, 1, 0.855), "s3": ("S3", 1, 1, 1, 1, 1, 0.85)}  # s2、s3c、s3 三個配方的設定
OTH = ("v3", "s2", "s3c", "s3")  # 計算支持數的四個其他配方
SM = b.SM  # 官方計分矩陣，沿用 M86 的定義
Z10 = np.zeros(10)  # 無證據時的零向量


def evidence(val_output, val_fold, class_cond, pi0, band_min, scale):  # 驗證折 val_fold 每局的錨點對數證據，以其他折校準
    tr = val_output["fold"] != val_fold  # 其他折的查詢，校準只用這些
    edges, cal, band_all, g_all = s2.fit(val_output, tr)  # 用其他折擬合分帶界線與校準，並取得每局的分帶與組別
    if pi0:  # 使用 M87 修正後的混合權重
        _, cal, _ = m87.corrected(val_output, tr)  # 取代校準結果
    cond_tables = m83.tables(val_output, tr, cal, band_all, g_all, m83.KAPPA) if class_cond else None  # 條件表（選用），不用時為 None
    query_idx = np.flatnonzero(val_output["fold"] == val_fold)  # 本折的查詢
    tb = val_output["target_black"][query_idx]  # 本折各局的目標方是否執黑
    band = np.where(tb, np.searchsorted(edges[False], val_output["opp_m"][query_idx]),  # 每局的邊際分帶，界線取對手所執顏色的那一組
        np.searchsorted(edges[True], val_output["opp_m"][query_idx]))  # 目標方執白時改用 edges[True] 那一組界線
    g = s2.group_of(val_output["hd"][query_idx], tb)  # 每局的組別（依 HD 與目標執色）
    lab = val_output["opp_lab"][query_idx]  # 每局的對手標籤
    out = np.zeros((len(query_idx), 10))  # 每局對 10 個等級的對數證據，預設為 0
    for k in (0, 1, 2):  # 三個組別（HD0、HD1 目標執黑、HD1 目標執白）
        s_ = g == k  # 屬於此組別的局
        a = (scale * cal[k]["a"][band[s_]] * (band[s_] >= band_min))[:, None]  # 混合權重乘上倍數，只用最低分帶以上
        ratio = (cond_tables[k][:, lab[s_]].T if class_cond  # 似然比：有條件表時查表，否則用校準的標籤差比值
            else cal[k]["ratio"][lab[s_][:, None] - np.arange(10)[None, :] + 9])  # 否則依標籤差查校準的比值表
        out[s_] = np.log((1 - a) + a * ratio)  # 對數證據 = log((1 - 混合權重) + 混合權重 × 似然比)
    return dict(zip(val_output["key"][query_idx], out))  # {對局鍵: 對數證據 [10]}


def test_evidence(val_outputs, test_outputs, name, class_cond, pi0, density_ratio, floor):  # 測試端每局的錨點對數證據，以全部驗證查詢校準
    v, test_output = val_outputs[name], test_outputs[name]  # 此識別器的驗證輸出與測試輸出
    ones = np.ones(len(v["y"]), bool)  # 全選的遮罩：校準使用全部驗證查詢
    edges, cal, vband, vg = s2.fit(v, ones)  # 以全部驗證查詢擬合分帶界線與校準
    cal_e = m87.corrected(v, ones)[1] if pi0 else cal  # 要 pi0 修正時改用 M87 修正後的校準
    tb = np.where(~test_output["target_black"], np.searchsorted(edges[True], test_output["opp_m"]),  # 測試局的邊際分帶，界線取對手所執顏色的那一組
        np.searchsorted(edges[False], test_output["opp_m"]))  # 目標方執黑時用 edges[False] 那一組界線
    tg = s2.group_of(test_output["hd"], test_output["target_black"])  # 測試局的組別
    R = m83.tables(v, ones, cal_e, vband, vg, m83.KAPPA) if class_cond else None  # 條件表（選用），由全部驗證查詢建立
    logE = np.zeros((len(tb), 10))  # 測試局對 10 個等級的對數證據，預設為 0
    for k in (0, 1, 2):  # 三個組別
        s = tg == k  # 屬於此組別的測試局
        aw = (density_ratio * cal_e[k]["a"] * (np.arange(len(cal_e[k]["a"])) >= floor))[tb[s]][:, None]  # 混合權重乘上測試端密度比 density_ratio，只用 floor 以上的分帶
        lab = test_output["opp_lab"][s]  # 這些測試局的對手標籤
        ratio = R[k][:, lab].T if class_cond else cal_e[k]["ratio"][lab[:, None] - np.arange(10)[None, :] + 9]  # 似然比：有條件表時查表，否則用校準的標籤差比值
        logE[s] = np.log((1 - aw) + aw * ratio)  # 對數證據 = log((1 - 權重) + 權重 × 似然比)
    return logE  # [測試局數, 10]


def loo_share(P_row, game_evidence, temperature, new):  # 去一局穩定度
    """Share of leave-one-game-out versions (evidence of one game removed) whose region decision is still `new`."""
    if len(game_evidence) < 2:  # 少於兩局無法去一局
        return 0.0  # 視為不穩定
    L = (game_evidence.sum(0)[None, :] - game_evidence) * temperature  # 每個去一局版本的證據：總和扣掉該局後乘溫度
    d = mb.decisions(np.repeat(P_row[None, :], len(game_evidence), 0), L, 0.5, 3.0, 0.6)[2]  # 每個版本的邊界區決策
    return float((d == new).mean())  # 仍做出同一改動的比例


def margin_of(base_proba, log_evidence, new, old):  # 改動在加入證據後驗下的期望分數差
    Pa = base_proba * np.exp(log_evidence - log_evidence.max(1, keepdims=True))  # 基礎機率乘上證據（先減最大值避免溢位）
    Pa /= Pa.sum(1, keepdims=True)  # 正規化成加入證據後的後驗
    E = Pa @ mb.S.T  # 各答案在後驗下的期望分數
    r = np.arange(len(base_proba))  # 題目索引，用來逐題取新舊答案的期望分數
    return E[r, new] - E[r, old]  # 新答案減舊答案


def table(title, key, gain, bins, names):  # 依某項特徵分組印出改動的得失
    print(f"  {title}:")  # 表格標題
    for bn, nm in zip(bins, names):  # 逐一分組
        s = bn(key)  # 落在此組的改動
        n = int(s.sum())  # 此組的改動個數
        if n:  # 有改動才印
            print(f"      {nm:26s} {n:6d} changes ({n / len(key):.3f}); better {float((gain[s] > 0).mean()):.3f}, "  # 改對、改錯比例與平均得失
                f"worse {float((gain[s] < 0).mean()):.3f}; mean gain {float(gain[s].mean()):+.3f}; total {float(gain[s].sum()):+.1f}")  # 訊息後半：改錯比例、平均得失與總得失


def prepare_fold_evidence(val_outputs, fold_data):  # 準備各驗證折的配方證據
    """main 的準備段：逐一驗證折算出各配方的題目總證據與參考配方的每局證據，連同標籤、局數、玩家與溫度存進 fold_data，沒有回傳值。"""
    for val_fold in FOLDS:  # 逐一驗證折準備證據
        labels, n_games, pid, q = load_fold(val_fold)  # 本折題目的真值、局數、玩家與題目表
        gk = list(q["game_keys"])  # 每題的對局鍵
        fold_temps = np.array([b.TN[int(m)] for m in n_games])[:, None]  # 每題依局數的溫度
        recipe_evidence = {}  # 各配方的題目總證據
        ref_game_evidence = None  # 參考配方的每局證據，稍後填入
        for name, (idn, enc, class_cond, temp, pi0, bmin, scale) in REC.items():  # 逐一配方
            ev = evidence(val_outputs[idn], val_fold, class_cond, pi0, bmin, scale)  # 主識別器的每局證據
            ee = evidence(val_outputs["enc"], val_fold, 0, pi0, bmin, R_ENC) if enc else {}  # 編碼器的每局證據（選用），不用時為空字典
            G = [np.array([ev.get(k, Z10) + b.U_ENC * ee.get(k, Z10) for k in g_])  # 每題每局的證據：主識別器加上編碼器的加權
                if len(g_) else np.zeros((0, 10)) for g_ in gk]  # 該題沒有局時用空的 0×10 陣列，走過每一題
            L = np.stack([g_.sum(0) if len(g_) else Z10 for g_ in G])  # 題目總證據：各局相加，沒有對局時為零向量
            recipe_evidence[name] = L * fold_temps if temp else L  # 配方要降溫時乘上溫度縮放，否則原樣存下
            if name == "v5":  # 參考配方
                ref_game_evidence = G  # 保留每局證據供去一局使用
        fold_data[val_fold] = (np.asarray(labels), np.asarray(n_games),  # 存下本折的資料
            np.asarray(pid), recipe_evidence, ref_game_evidence, fold_temps)  # 玩家 id、各配方證據、參考配方每局證據與溫度


def report_seed_group_tables(rows, labels_by_fold, n_games_by_fold, pids_by_fold, seeds, rule_scores, fold_data, rep):  # 回報一組種子的分組得失與規則比較
    """main 中每組種子的回報段：合併各折的新改動，依支持數、去一局穩定度、期望分數差與是否和 SP 相同分組印出得失，再比較各組合規則並把結果存進 rep，沒有回傳值。"""
    R = {k: np.concatenate(x) for k, x in rows.items()}  # 合併各折的新改動得失與特徵
    labels, n_games, pid = (np.concatenate(labels_by_fold),  # 合併各折的真值、局數與玩家
        np.concatenate(n_games_by_fold), np.concatenate(pids_by_fold))  # 各折的局數與玩家 id 串接
    gain = R["gain"]  # 全部新改動的得失
    print(f"seeds {seeds}: {len(gain)} new changes of the reference recipe ({len(gain) / len(labels):.4f} of the "  # 印出新改動的總覽：個數、占比與平均得失
        f"questions); mean gain {gain.mean():+.3f}")  # 訊息後半：占題目比例的單位與平均得失
    table("by support (other recipes making the same change)", R["sup"], gain,  # 依支持數分組
        [lambda k, c=c: k == c for c in range(5)], [f"support {c}" for c in range(5)])  # 支持數 0 到 4 的篩選函式與列名
    table("by leave-one-game-out share", R["loo"], gain,  # 依去一局穩定度分組
        [lambda k: k >= 1, lambda k: (k >= 0.75) & (k < 1), lambda k: (k >= 0.5) & (k < 0.75), lambda k: k < 0.5],  # 四個穩定度區間的篩選函式
        ["stable in all", "0.75 to 1", "0.5 to 0.75", "below 0.5"])  # 四個區間的列名
    qs_ = np.quantile(R["mar"], [1 / 3, 2 / 3])  # 期望分數差的三分位界線
    table("by expected-score margin (thirds)", R["mar"], gain,  # 依期望分數差三等分印出得失
        [lambda k: k <= qs_[0], lambda k: (k > qs_[0]) & (k <= qs_[1]), lambda k: k > qs_[1]],  # 以兩個三分位點切成低、中、高的篩選函式
        [f"low (<= {qs_[0]:.3f})", "middle", f"high (> {qs_[1]:.3f})"])  # 三組的列名（附界線值）
    table("shared with SP or not", R["v3"], gain, [lambda k: k, lambda k: ~k], ["shared with SP", "not shared"])  # 依是否與 SP 配方相同
    print("  composition rules, class-balanced score against the ct44 recipe and against the ct75s rule:")  # 組合規則比較的標題
    res = {}  # 各組合規則的比較結果
    for rule_name in rule_scores:  # 逐一組合規則
        if rule_name == "v44":  # ct44 配方本身是比較基準
            continue  # 略過
        A_ = np.concatenate(rule_scores[rule_name])  # 此規則跨折合併的逐題分數
        d1 = paired_diff(A_, np.concatenate(rule_scores["v44"]), labels, pid, n_games, sizes=SIZES, n=3000)  # 對 ct44 配方的成對差
        d2 = paired_diff(A_, np.concatenate(rule_scores["shared with SP (ct75s rule)"]),  # 對 ct75s 規則的成對差
            labels, pid, n_games, sizes=SIZES, n=3000)  # 標籤、玩家、局數與 3000 次 bootstrap
        pf = [balanced_mean_over_n(a_, fold_data[v][0], fold_data[v][1], sizes=SIZES)  # 各折對 ct75s 規則的類別平衡分數差
            - balanced_mean_over_n(c_, fold_data[v][0], fold_data[v][1], sizes=SIZES)  # 減去 ct75s 規則在同一折的分數
            for a_, c_, v in zip(rule_scores[rule_name], rule_scores["shared with SP (ct75s rule)"], FOLDS)]  # 逐折配對兩條規則的分數
        print(f"      {rule_name:32s} vs ct44 recipe {d1['diff']:+.4f} | vs ct75s rule {d2['diff']:+.4f} "  # 印出兩種成對差、信賴區間、各折差與改動比例
            f"[{d2['ci95'][0]:+.4f}, {d2['ci95'][1]:+.4f}] folds " + " ".join(f"{e:+.4f}" for e in pf)  # 對 ct75s 的信賴區間與各折差
            + f" | changed vs ct44 recipe {float((A_ != np.concatenate(rule_scores['v44'])).mean()):.4f}",  # 相對 ct44 配方改動的題目比例
            flush=True)  # 立即輸出
        res[rule_name] = {"vs_ct44": d1["diff"], "vs_ct75s_rule": d2["diff"], "ci": d2["ci95"]}  # 記錄此規則的結果
    rep[f"seeds_{seeds[0]}"] = res  # 依種子組存入報告


def analyse_test_new_changes(test_outputs, val_outputs):  # 分析參考配方在測試端的新改動
    """main 的測試端段：在測試題上重建各配方的決策並與既有提交檔核對，算出參考配方每個新改動的支持數、去一局穩定度與期望分數差，回測各條規則後寫出改動表，沒有回傳值。"""
    pr = pd.read_csv(ROOT / "submission_rank_ct9_proba.csv", dtype={"question_id": str})  # 讀入測試端的基礎機率檔（ct9）
    qids = pr.question_id.to_numpy()  # 測試題的題號，後續都依此順序對齊
    ct9_proba = pr[[f"p_{lv}" for lv in LEVELS]].to_numpy(float)  # ct9 對 10 個等級的基礎機率
    lev = np.array(LEVELS)  # 等級名稱陣列，決策索引轉回名稱
    rank_to_index = np.vectorize(b.RANK.get)  # 等級名稱轉索引的向量化函式
    sub = lambda k: pd.read_csv(ROOT / f"submission_rank_{k}.csv",  # noqa: E731  依題號讀取某個提交檔的答案
        dtype=str).set_index("question_id").pred_rank.reindex(qids).to_numpy()  # 以 question_id 對齊 qids 後取 pred_rank
    c9, c28, c44, c73, c75n, c75s = (sub(k) for k in ("ct9", "ct28", "ct44", "ct73", "ct75n", "ct75s"))  # 歷次提交檔的答案
    locked = c28 != c9  # ct28 相對 ct9 的推移，視為鎖定
    nq_t = pd.Series(test_outputs["5e"]["qid"]).value_counts().reindex(qids).to_numpy()  # 每題的局數
    test_temps = np.array([b.TN[int(m)] for m in nq_t])[:, None]  # 每題依局數的溫度
    enc_evidence = test_evidence(val_outputs, test_outputs, "enc", 0, 1, R_ENC, 1)  # 編碼器的每局測試證據
    Leq = pd.DataFrame(enc_evidence).groupby(test_outputs["enc"]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 編碼器證據依題加總，沒有證據的題補 0
    tdec = {}  # 各配方在測試端的決策
    G5t = {}  # 參考配方每題的每局證據
    ref_total_evidence = None  # 參考配方的題目總證據，稍後填入
    same_order = bool(np.array_equal(test_outputs["SP2e"]["qid"], test_outputs["enc"]["qid"]))  # 確認 SP2e 與編碼器的對局順序一致
    for name, (idn, enc, class_cond, temp, pi0, bmin, scale) in REC.items():  # 逐一配方在測試端重建決策
        if name == "v44":  # ct44 配方直接用 ct44 檔
            continue  # 略過
        Eg = test_evidence(val_outputs, test_outputs, idn, class_cond, pi0, scale, bmin)  # 此配方識別器的每局測試證據
        Lq = (pd.DataFrame(Eg).groupby(test_outputs[idn]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 每題總證據（含編碼器）再乘溫度
            + b.U_ENC * Leq) * test_temps  # 加上加權的編碼器證據後乘測試溫度
        decision = np.where(locked, c28, lev[mb.decisions(ct9_proba, Lq, 0.5, 3.0, 0.6)[2]])  # 鎖定的推移照舊，其餘題用邊界區決策
        tdec[name] = np.where(c44 != c28, c44, decision)  # ct44 的改動不改回
        if name == "v3":  # SP 配方
            print(f"check: the SP recipe rebuilt on the test differs from ct73 in {int((tdec[name] != c73).sum())} "  # 核對與 ct73 的差異
                f"questions")  # 訊息結尾字樣
        if name == "v5":  # 參考配方
            ref_total_evidence = Lq  # 保留參考配方的題目總證據
            assert (tdec[name] == c75n).all(), int((tdec[name] != c75n).sum())  # 重建的決策必須與 ct75n 逐題相同
            Eg5 = Eg + (b.U_ENC * enc_evidence if same_order else 0.0)  # 組出每局證據，對局順序一致時加上編碼器
            qv = test_outputs[idn]["qid"]  # 每局所屬的題號
            for q_ in np.unique(qv):  # 逐題
                G5t[q_] = Eg5[qv == q_]  # 該題的每局證據
            print(f"check: the reference recipe rebuilt on the test equals ct75n; encoder evidence aligned game by "  # 回報核對結果
                f"game: {same_order}")  # 訊息後半：編碼器證據是否逐局對齊
    ref_decision = tdec["v5"]  # 參考配方在測試端的決策
    sel = np.flatnonzero(ref_decision != c44)  # 測試端的新改動：與 ct44 不同的題
    sup = sum((tdec[k] == ref_decision).astype(int) for k in OTH)  # 支持數：四個其他配方中答案相同的個數
    mar = margin_of(ct9_proba, ref_total_evidence, rank_to_index(ref_decision), rank_to_index(c44))  # 新答案相對 ct44 答案的期望分數差
    pub = np.char.startswith(qids.astype(str), "pub_")  # Public 題的標記
    out = []  # 收集每個新改動的一列資料
    print(f"\ntest set: the reference recipe's {len(sel)} new changes (Public {int(pub[sel].sum())}, Private "  # 測試端段落的說明
        f"{int((~pub[sel]).sum())}); group of the Public ones: A = also in ct73 (8 questions, +1.0 point together), C = only in ct75n (8 questions, -1.9 points together)")  # 訊息後半：Private 題數與 A、C 兩組的說明
    for question_idx in sel:  # 逐一新改動
        loo = loo_share(ct9_proba[question_idx], G5t.get(qids[question_idx], np.zeros((0, 10))),  # 此改動的去一局穩定度
            float(test_temps[question_idx, 0]), int(rank_to_index(ref_decision[question_idx])))  # 該題的溫度與參考決策的等級索引
        grp = ("A" if c73[question_idx] == ref_decision[question_idx] else "C") if pub[question_idx] else ("a"  # 組別：與 ct73 相同為 A／a，否則 C／c（大寫 Public、小寫 Private）
            if c73[question_idx] == ref_decision[question_idx] else "c")  # Private 題依同樣條件給小寫 a 或 c
        out.append((qids[question_idx], grp, c44[question_idx], ref_decision[question_idx],  # 記下題號、組別、新舊答案、三項特徵與局數
                int(sup[question_idx]), loo, float(mar[question_idx]), int(nq_t[question_idx])))  # 支持數、去一局穩定度、期望分數差與局數
    df = pd.DataFrame(out, columns=["question", "group", "ct44", "new", "support", "loo", "margin", "games"])  # 整理成表格
    for g_ in ("A", "C", "a", "c"):  # 逐一組別
        d_ = df[df.group == g_]  # 屬於此組別的改動
        print(f"  group {g_} ({len(d_)}): support counts {dict(d_.support.value_counts().sort_index())}; loo = 1: "  # 各組的特徵摘要：支持數分布、loo = 1 的題數、平均期望分數差
            f"{int((d_.loo >= 1).sum())}; mean margin {d_.margin.mean():.3f}")  # 訊息後半：loo = 1 的題數與平均期望分數差
    print(df[df.group.isin(["A", "C"])]  # 列出 Public 已知結果的題目
        .sort_values(["group", "support"], ascending=[True, False]).to_string(index=False))  # 依組別遞增、支持數遞減排序後印出
    for name, keep in (("support >= 1", df.support >= 1), ("support >= 2", df.support >= 2),  # 回測每條規則
            ("support >= 3", df.support >= 3), ("support = 4", df.support >= 4),  # 支持數門檻 3 與 4 的規則
            ("loo = 1", df.loo >= 1), ("loo = 1 or support >= 2", (df.loo >= 1) | (df.support >= 2))):  # 去一局穩定度及其與支持數的組合
        print(f"  rule {name:26s} keeps of the Public A group {int((keep & (df.group == 'A')).sum())}/8, of C "  # 好規則應留下 A 組、丟掉 C 組
            f"{int((keep & (df.group == 'C')).sum())}/8; Private: of the shared {int((keep & (df.group == 'a')).sum())}/{int((df.group == 'a').sum())}, of the others {int((keep & (df.group == 'c')).sum())}/{int((df.group == 'c').sum())}")  # 訊息後半：C 組與 Private 兩組留下的題數
    df.to_csv(ROOT / "results/r_variants/m103_test_changes.csv", index=False)  # 寫出測試端改動表


def main():  # 命令列進入點
    val_outputs, test_outputs, key_pid, used = b.sources(["5e", "SP", "SP2e", "S2", "S3c", "S3"])  # 讀入六個識別器（另含編碼器）的驗證與測試輸出
    assert all(x[0] in val_outputs for x in REC.values()), used  # 確認配方用到的識別器都在
    fold_data = {}  # 各驗證折準備好的資料
    prepare_fold_evidence(val_outputs, fold_data)  # 先備妥各折的證據資料
    print("CV under the test rules; reference = bundle v5's recipe; new changes = questions the ct44 recipe leaves at "  # CV 段的說明
        "the base decision", flush=True)  # 說明結尾；立即輸出
    rep = {}  # 收集各種子組結果的報告
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子（主評估與複製）
        rows = {k: [] for k in ("gain", "sup", "loo", "mar", "v3")}  # 各折新改動的得失與特徵
        rule_scores = {k: [] for k in ("v44", "all v5", "shared with SP (ct75s rule)", "support >= 1", "support >= 2",  # 各組合規則的逐題分數
                "support >= 3", "support = 4", "loo = 1", "loo = 1 and support >= 1",  # 支持數與去一局穩定度的規則名稱
                "loo = 1 or support >= 2", "shared with SP or support >= 3", "majority of the five")}  # 組合條件與五者多數決的規則名稱
        labels_by_fold, n_games_by_fold, pids_by_fold = [], [], []  # 各折的真值、局數與玩家，留待合併
        for val_fold in FOLDS:  # 逐一驗證折
            labels, n_games, pid, recipe_evidence, ref_game_evidence, fold_temps = fold_data[val_fold]  # 取回本折準備好的題目、證據與溫度
            base_proba = np.mean([np.load(ES / f"val{val_fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 標準成員的基礎機率（各結構與種子的平均）
                    for arm in s2.STD for s in seeds], axis=0)  # 走過各標準結構與種子，沿成員軸平均
            dec = {}  # 各配方的決策
            for name in REC:  # 每個配方的決策
                d0, _, dec[name], _, _ = mb.decisions(base_proba, recipe_evidence[name], 0.5, 3.0, 0.6)  # 基礎決策與邊界區決策
            d44 = dec["v44"]  # ct44 配方的決策
            keep = d44 != d0  # ct44 配方已改動的題，不改回
            recipe_decisions = {k: np.where(keep, d44, dec[k]) for k in REC if k != "v44"}  # 其他配方的決策，ct44 已改動處沿用 ct44
            ref_decision = recipe_decisions["v5"]  # 參考配方的決策
            sel = ref_decision != d44  # 參考配方的新改動
            sup = sum((recipe_decisions[k] == ref_decision).astype(int) for k in OTH)  # 支持數：四個其他配方中做出相同決策的個數
            mar = margin_of(base_proba, recipe_evidence["v5"], ref_decision, d44)  # 新答案相對 ct44 答案的期望分數差
            loo = np.zeros(len(labels))  # 去一局穩定度，預設為 0
            idx = np.flatnonzero(sel)  # 只對新改動算去一局穩定度
            for question_idx in idx:  # 逐題計算
                loo[question_idx] = loo_share(base_proba[question_idx], ref_game_evidence[question_idx],  # 去一局後仍做同一改動的比例
                    float(fold_temps[question_idx, 0]), ref_decision[question_idx])  # 該題的溫度與參考配方的決策
            g = SM[ref_decision, labels] - SM[d44, labels]  # 每題的得失：新答案減 ct44 答案的官方分數
            rows["gain"].append(g[sel])  # 記下每個新改動的得失
            rows["sup"].append(sup[sel])  # 記下新改動的支持數
            rows["loo"].append(loo[sel])  # 記下新改動的去一局比例
            rows["mar"].append(mar[sel])  # 記下新改動的期望分數差
            rows["v3"].append((recipe_decisions["v3"] == ref_decision)[sel])  # 記下新改動是否與 SP 配方相同
            votes = np.stack([recipe_decisions[k] for k in ("v3", "v5", "s2", "s3c", "s3")])  # 五個配方的投票
            maj = d44.copy()  # 多數決的決策，先設為 ct44 配方的答案
            for c in range(10):  # 逐一答案
                cnt = (votes == c).sum(0)  # 投給答案 c 的配方數
                maj = np.where((cnt >= 3) & (c != d44), c, maj)  # 過半數投給不同於 ct44 的答案時改用該答案
            rule = {"v44": d44, "all v5": ref_decision,  # 各組合規則的決策：依支持數
                "shared with SP (ct75s rule)": np.where(recipe_decisions["v3"] == ref_decision, ref_decision, d44),  # ct75s 規則：v3 與參考配方一致才採參考決策
                "support >= 1": np.where(sup >= 1, ref_decision, d44),  # 至少一個其他配方支持才改
                "support >= 2": np.where(sup >= 2, ref_decision, d44),  # 至少兩個其他配方支持才改
                "support >= 3": np.where(sup >= 3, ref_decision, d44),  # 至少三個其他配方支持才改
                "support = 4": np.where(sup >= 4, ref_decision, d44),  # 四個其他配方全部支持才改
                    "loo = 1": np.where(loo >= 1, ref_decision, d44),  # 依去一局穩定度、組合條件與多數決
                    "loo = 1 and support >= 1": np.where((loo >= 1) & (sup >= 1), ref_decision, d44),  # 去一局全穩定且至少一個支持才改
                    "loo = 1 or support >= 2": np.where((loo >= 1) | (sup >= 2), ref_decision, d44),  # 去一局全穩定或至少兩個支持才改
                    "shared with SP or support >= 3": np.where((recipe_decisions["v3"] == ref_decision) | (sup >= 3),  # 與 SP 配方一致或至少三個支持的條件
                        ref_decision, d44), "majority of the five": maj}  # 條件成立採參考決策，另附五者多數決
            for rule_name, decision in rule.items():  # 每條規則
                rule_scores[rule_name].append(SM[decision, labels])  # 逐題官方分數
            labels_by_fold.append(labels)  # 本折的真值，留待跨折合併
            n_games_by_fold.append(n_games)  # 本折的局數，留待跨折合併
            pids_by_fold.append(pid)  # 本折的玩家，留待跨折合併
        report_seed_group_tables(rows, labels_by_fold, n_games_by_fold, pids_by_fold, seeds, rule_scores, fold_data,  # 印出這組種子的分組表並記入報告
                rep)  # 其餘引數
    # 測試端：對參考配方的新改動計算同樣的特徵
    analyse_test_new_changes(test_outputs, val_outputs)  # 測試端：重建決策並回測各規則
    (ROOT / "results/r_variants/m103_stability.json").write_text(json.dumps(rep, indent=1, default=float))  # 寫出 CV 報告
    print("written")  # 印出完成訊息


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
