"""Section 4M M105 (2026-11-13): ten voters and a vote threshold instead of the unanimity of five (design doc M105).
Voters = recipes with bundle v5's four switches (encoder, class-conditional tables, tempering, pi0; all bands; test-side density
ratio) on ten identifier sources: 5e, P3, S, SP, SP2e, S2, S2b, S2c, S3c, S3. Rule family on top of the ct75s rule:
 (a) questions the ct44 recipe changed: at least tr of the ten region decisions equal the same answer other than ct44's -> it;
 (b) outside the boundary region (not changed by ct44): at least to of the ten unrestricted decisions equal the same change -> it.
CV under the test rules. Thresholds picked on one half of the folds (seeds 0-2), judged on the other half against the ct75u rule
(unanimity of SP, SP2e, S2, S3c, S3); seeds 6-8 reuse the picks. Pass: CI lower bound > 0, >= 3 of 4 folds > 0, difference
>= 0.0010 on both seed sets. If it passes: ct75v with the thresholds picked on all four folds, and its Public decode table.
  python -I scripts/m_series/m105_voters.py [--build]
"""
import argparse  # 解析命令列參數
import csv  # 寫出提交檔
import hashlib  # 計算提交檔的 md5
import itertools  # 門檻組合的網格
import json  # 讀取帳本、寫出報告
import math  # 指數與對數
import sys  # 調整模組搜尋路徑
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算
import pandas as pd  # 讀取提交檔與證據彙總

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同資料夾的實驗模組可被匯入
import m103_stability as m3  # noqa: E402  匯入前須先設定 sys.path；每局證據與共用模組（M103）
import m58_decode as led  # noqa: E402  Public 帳本的解讀（M58）
from aicup.metric import LEVELS  # noqa: E402  10 個等級名稱
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  類別平衡分數與成對比較

b, s2, mb, ES, FOLDS, SM = m3.b, m3.s2, m3.mb, m3.ES, m3.FOLDS, m3.SM  # 沿用 m103 已匯入的模組與常數
SCALE = {"5e": 0.851, "P3": 0.836, "S": 0.85, "SP": 0.875, "SP2e": 0.852,  # 各投票來源記錄的測試端密度比
    "S2": 0.734, "S2b": 0.734, "S2c": 0.734, "S3c": 0.855, "S3": 0.85}  # S2 系列與 S3 系列來源的密度比
TEN = tuple(SCALE)  # 十個投票來源的名稱，取自 SCALE 的鍵
FIVE = ("SP", "SP2e", "S2", "S3c", "S3")  # ct75u 規則用的五個投票來源
GRID = (6, 7, 8, 9, 10)  # 票數門檻的網格
E1 = math.exp(-1.0)  # 差一級的分數 e^-1
NAME = "ct75v"  # 候選檔名


def density_ratio(val_out, test_out, key_pid, dec, ct9, nominal):  # 一個識別器的測試端密度比
    """Test-side density ratio of one identifier, as m86_bundle.py's test builder computes it (independent of the switches)."""
    ones = np.ones(len(val_out["y"]), bool)  # 把全部驗證查詢都納入的遮罩
    edges, cal, vband, val_group = s2.fit(val_out, ones)  # 以全部驗證查詢擬合分帶，得到界線、校準、各查詢的帶與組別
    band_of = lambda m, mb_: np.where(mb_, np.searchsorted(edges[True], m), np.searchsorted(edges[False], m))  # noqa: E731  依顏色選用分帶界線
    vb_imp = band_of(val_out["imp_m"], val_out["target_black"])  # 驗證冒充者的分帶，依本人執色選界線
    test_band = band_of(test_out["opp_m"], ~test_out["target_black"])  # 測試對手的分帶，對手執另一色
    test_group = s2.group_of(test_out["hd"], test_out["target_black"])  # 測試局的組別，依讓子數與本人執色
    vd = np.array([dec[key_pid[k]] for k in val_out["key"]])  # 每個驗證局所屬玩家的基礎決策
    td = ct9.reindex(test_out["qid"]).to_numpy()  # 每個測試局所屬題的 ct9 答案
    num = den = 0.0  # 一致率比的分子與分母，從 0 開始累計
    for q_ in range(4, 9):  # 第 4-8 帶
        w1 = (lambda lab, bb, d_, s: float((np.abs(lab[s & (bb == q_)] - d_[s & (bb == q_)]) <= 1).mean())  # noqa: E731  此帶中標籤與決策差一級以內的比例
            if (s & (bb == q_)).any() else np.nan)  # 此帶沒有樣本時回傳 nan
        av, ai, at = w1(val_out["opp_lab"], vband, vd, val_group >= 0), w1(val_out["imp_lab"],  # 此帶中驗證真對手、冒充者、測試對手的一致率
            vb_imp, vd, val_group >= 0), w1(test_out["opp_lab"], test_band, td, test_group >= 0)  # 冒充者用 vb_imp 分帶，測試端用測試的分帶與決策
        w = int(((test_group >= 0) & (test_band == q_)).sum())  # 此帶中有組別的測試局數，當作加權
        if w and np.isfinite([av, ai, at]).all():  # 三者都有值時
            num += w * (at - ai)  # 分子：測試一致率超出冒充者的部分，以測試局數加權累計
            den += w * (av - ai)  # 分母：驗證真對手一致率超出冒充者的部分，以測試局數加權累計
    r_agree = float(np.clip(num / den, 0, 1))  # 一致率比，限制在 0 到 1 之間
    sh_v, sh_t = (float((vband[val_group >= 0] >= 3).mean() - nominal[3:].sum()),  # 驗證與測試在第 3 帶以上的超額占比（扣掉名目占比）
        float((test_band[test_group >= 0] >= 3).mean() - nominal[3:].sum()))  # 測試端第 3 帶以上的超額占比
    return float(min(r_agree, np.clip(sh_t / sh_v, 0, 1)))  # 兩種估計取小，偏保守


def modal(votes, ref):  # 除了 ref 以外票數最多的答案
    """Most frequent answer other than ref among the rows of votes [m, nq], and its count."""
    alt = ref.copy()  # 每題的答案預設為 ref
    cnt = np.zeros(votes.shape[1], int)  # 每題目前的最高票數，從 0 開始
    for c in range(10):  # 逐一答案
        k = (votes == c).sum(0)  # 每題投給答案 c 的票數
        better = (c != ref) & (k > cnt)  # 答案 c 不同於 ref 且票數超過目前最高的題
        alt = np.where(better, c, alt)  # 這些題的答案換成 c
        cnt = np.where(better, k, cnt)  # 這些題的最高票數更新為 c 的票數
    return alt, cnt  # 回傳答案與票數


def rules(base_decision, d44, region_decisions, global_decisions, region, locked=None):  # 參考規則與投票規則族的材料
    """Decisions of the reference rules and the ingredients of the vote family."""
    keep = d44 != base_decision  # ct44 改過的題（答案與基礎決策不同）
    free = ~region & ~keep if locked is None else ~region & ~keep & ~locked  # 可動的區外題：不在邊界區、ct44 沒改，有鎖定表時也沒被鎖定
    r75s = np.where(keep, d44, np.where(region_decisions["SP"] == region_decisions["SP2e"],  # ct75s 規則：ct44 改過的題照 ct44，其餘 SP 與 SP2e 一致才改
            region_decisions["SP2e"], d44))  # 一致時採 SP2e 的決策，否則照 ct44
    a5, c5 = modal(np.stack([region_decisions[k] for k in FIVE]), d44)  # 五個配方的邊界區決策中，ct44 答案以外的最高票答案與票數
    o5, k5 = modal(np.stack([global_decisions[k] for k in FIVE]), base_decision)  # 五個配方的不受限決策中，基礎決策以外的最高票答案與票數
    r75u = r75s.copy()  # ct75u 規則從 ct75s 規則的答案出發
    s = keep & (c5 >= 5)  # ct44 改過、且五個配方全票要換答案的題
    r75u[s] = a5[s]  # 這些題推翻 ct44 的改動，換成全票的答案
    s = free & (k5 >= 5)  # 可動的區外題中五個配方全票做同一改動的題
    r75u[s] = o5[s]  # 這些區外題改成全票的答案
    a10, c10 = modal(np.stack([region_decisions[k] for k in TEN]), d44)  # 十個投票來源邊界區決策的多數答案（ct44 以外）與票數
    o10, k10 = modal(np.stack([global_decisions[k] for k in TEN]), base_decision)  # 十個投票來源不受限決策的多數答案（基礎決策以外）與票數
    return keep, free, r75s, r75u, (a10, c10), (o10, k10)  # 回傳規則族所需的全部材料


def family(r75s, keep, free, reversal_votes, outside_votes, reversal_threshold, outside_threshold):  # 套用門檻 (reversal_threshold, outside_threshold) 的投票規則
    d = r75s.copy()  # 從 ct75s 規則的答案出發
    s = keep & (reversal_votes[1] >= reversal_threshold)  # (a) ct44 改過、且同一其他答案的票數達門檻 reversal_threshold 的題
    d[s] = reversal_votes[0][s]  # 推翻 ct44 的改動，換成多數答案
    s = free & (outside_votes[1] >= outside_threshold)  # (b) 可動的區外題中，同一改動的票數達門檻 outside_threshold 的題
    d[s] = outside_votes[0][s]  # 區外題改成多數的那個改動
    return d  # 回傳決策


def load_sources_and_fold_evidence():  # 讀入來源並備妥各折證據
    """main 的開頭段：解析命令列、讀入十個識別器的輸出、核對各來源的密度比，並為每個驗證折備妥各配方的每題證據；回傳 args、fold_data、test_outputs、val_outputs。"""
    ap = argparse.ArgumentParser()  # 建立命令列參數解析器
    ap.add_argument("--build", action="store_true")  # --build：檢定沒過也建檔
    ap.add_argument("--s-computed", action="store_true",  # --s-computed：來源 S 改用算出的密度比，不用預設的 0.85
        help="use the computed density ratio for voter S instead of the placeholder 0.85")  # 說明：S 來源改用算出的密度比
    args = ap.parse_args()  # 解析命令列參數
    val_outputs, test_outputs, key_pid, used = b.sources(list(TEN))  # 讀入十個識別器的驗證端與測試端輸出
    assert all(k in val_outputs for k in TEN), used  # 十個來源都要讀得到，否則中止
    fold_data = {}  # 各驗證折準備好的資料
    loaded_folds = {v: m3.load_fold(v) for v in FOLDS}  # 讀入各驗證折的題目
    dec = {}  # 每位玩家的基礎決策（密度比用）
    for fold in FOLDS:  # 驗證端的基礎決策（密度比用）
        labels, n_games, pid, questions = loaded_folds[fold]  # 本折的標籤、局數、玩家與題目表
        base_proba = np.mean([np.load(ES / f"val{fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 標準成員種子 0-2 的折外機率平均
                for arm in s2.STD for s in (0, 1, 2)], axis=0)  # 走過各標準結構與種子 0-2，沿成員軸平均
        dec.update({p_: d_ for p_, n_, d_ in zip(pid, n_games, np.asarray(b.decide(base_proba), int)) if n_ == 20})  # 記下每位玩家 20 局題的基礎決策
    ct9s = pd.read_csv(ROOT / "submission_rank_ct9.csv", dtype=str).set_index("question_id").pred_rank.map(b.RANK)  # ct9 每題的答案，轉成等級索引
    nominal = np.diff(np.concatenate([[0.0], s2.QS, [1.0]]))  # 各帶的名目占比，由分位點相減得到
    for name in TEN:  # 核對每個來源的密度比
        r = density_ratio(val_outputs[name], test_outputs[name], key_pid, dec, ct9s, nominal)  # 算出此來源的測試端密度比
        new_ = name in ("S2b", "S2c") or (name == "S" and args.s_computed)  # 是否為新來源（S2b、S2c，或指定 --s-computed 時的 S）
        warn = ("" if new_ or abs(r - SCALE[name]) < 0.0015  # 舊來源算出的值與記錄值差 0.0015 以上時的警告字樣
            else "  <-- DIFFERS from the recorded value (recorded value kept)")  # 否則標示與記錄值不同、仍沿用記錄值
        if new_:  # 沒有記錄值的來源
            SCALE[name] = round(r, 3)  # 改用算出的密度比
        print(f"density ratio {name:5s}: computed {r:.3f}, used {SCALE[name]:.3f}{warn}", flush=True)  # 回報算出與採用的值
    for fold in FOLDS:  # 逐一驗證折準備證據
        labels, n_games, pid, questions = loaded_folds[fold]  # 取出本折的標籤、局數、玩家與題目表
        gk = list(questions["game_keys"])  # 各題的局鍵清單
        Tn = np.array([b.TN[int(m)] for m in n_games])[:, None]  # 依每題局數查出的溫度
        ee = m3.evidence(val_outputs["enc"], fold, 0, 1, 1, m3.R_ENC)  # 編碼器在本折的每局證據
        Le = np.stack([sum((ee.get(k, m3.Z10) for k in g_), m3.Z10) for g_ in gk])  # 編碼器的每題證據（各局加總）
        recipe_evidence = {}  # 各配方的每題證據
        for name in ("v44",) + TEN:  # ct44 配方與十個投票來源
            ev = m3.evidence(val_outputs["5e"], fold, 0, 0, 3,  # 每局證據：v44 不開任何開關，投票來源開開關並用各自的密度比
                0.851) if name == "v44" else m3.evidence(val_outputs[name], fold, 1, 1, 1, SCALE[name])  # v44 的密度比 0.851；其餘來源開開關並用 SCALE 的值
            L = np.stack([sum((ev.get(k, m3.Z10) for k in g_), m3.Z10) for g_ in gk])  # 每題加總各局的證據
            recipe_evidence[name] = L if name == "v44" else (L + b.U_ENC * Le) * Tn  # v44 直接存下；投票來源加上編碼器證據再做溫度縮放
        fold_data[fold] = (np.asarray(labels), np.asarray(n_games), np.asarray(pid), recipe_evidence)  # 存下本折的資料
    return args, fold_data, test_outputs, val_outputs  # 交回參數、各折資料與兩端輸出


def score_fold_voter_rules(fold, fold_data, seeds, rule_scores, tabR, tabO):  # 計算一折各投票規則的逐題分數
    """main 中單一驗證折的計算段：以基礎機率與各來源證據求出決策，記下兩條參考規則與全部門檻組合的逐題分數，並累積兩類改動的票數與得失；回傳本折的邊界區遮罩 region。"""
    labels, n_games, pid, recipe_evidence = fold_data[fold]  # 本折的標籤、局數、玩家與各配方的每題證據
    base_proba = np.mean([np.load(ES / f"val{fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 標準成員在本組種子的基礎機率平均
            for arm in s2.STD for s in seeds], axis=0)  # 走過各標準結構與本組種子，沿成員軸平均
    region_decisions, global_decisions = {}, {}  # 各投票來源的邊界區決策與不受限決策
    base_decision, _, d44, _, region = mb.decisions(base_proba, recipe_evidence["v44"], 0.5, 3.0, 0.6)  # 基礎決策、ct44 配方決策與邊界區
    for name in TEN:  # 每個投票來源
        _, global_decisions[name], region_decisions[name], _, _ = mb.decisions(base_proba,  # 不受限的決策與邊界區決策
            recipe_evidence[name], 0.5, 3.0, 0.6)  # 該來源的證據與 mass、rmax、tau 三個參數
    keep, free, r75s, r75u, reversal_votes, outside_votes = rules(base_decision,  # 兩條參考規則的決策與投票規則族的材料
        d44, region_decisions, global_decisions, region)  # ct44 決策、各來源的兩種決策與邊界區
    rule_scores[("75s", fold)] = SM[r75s, labels]  # ct75s 規則在本折的逐題分數
    rule_scores[("75u", fold)] = SM[r75u, labels]  # ct75u 規則在本折的逐題分數
    for tr, to in itertools.product(GRID + (99,), repeat=2):  # 全部門檻組合（99 = 從不）
        rule_scores[((tr, to), fold)] = SM[family(r75s, keep, free, reversal_votes, outside_votes, tr, to),  # 該組合的逐題分數
            labels]  # 分數表的欄索引：真實標籤
    selected = keep & (reversal_votes[1] >= 1)  # ct44 改過、且至少一票偏好其他答案的題
    tabR.append((reversal_votes[1][selected],  # 依票數記下推翻 ct44 改動相對 ct44 答案的得失
            SM[reversal_votes[0][selected], labels[selected]] - SM[d44[selected], labels[selected]]))  # 推翻後答案的分數減 ct44 答案的分數
    selected = free & (outside_votes[1] >= 1)  # 可動的區外題中至少一票要改動的題
    tabO.append((outside_votes[1][selected],  # 依票數記下區外改動相對基礎決策的得失
            SM[outside_votes[0][selected], labels[selected]] - SM[base_decision[selected], labels[selected]]))  # 區外改動後的分數減基礎決策的分數
    return region  # 交回本折的邊界區遮罩


def print_vote_count_tables(tabR, tabO, nq):  # 依票數印出兩類改動的得失表
    """main 的回報段：把推翻 ct44 改動與邊界區外改動兩類，依十個投票來源的同意票數分組，印出題數、改對與改錯比例及得失，沒有回傳值。"""
    for title, tab in (("(a) changing a ct44-recipe answer, by the number of the ten voters preferring the same "  # 兩類改動各印一張表
                "other answer", tabR),  # (a) 表標題的後半與推翻類的資料
            ("(b) outside the boundary region, by the number of the ten voters making the same change", tabO)):  # (b) 區外改動類的標題與資料
        c_ = np.concatenate([x[0] for x in tab])  # 合併各折每筆改動的票數
        g_ = np.concatenate([x[1] for x in tab])  # 合併各折每筆改動的得失
        print(f"  {title}:")  # 印出這張表的標題
        for k in range(1, 11):  # 依票數 1-10 分組
            selected = c_ == k  # 此票數的改動
            if selected.sum():  # 有改動才印
                print(f"      {k:2d} of 10: {int(selected.sum()):5d} ({selected.sum() / nq:.4f}); better "  # 改對、改錯比例與平均得失
                    f"{float((g_[selected] > 0).mean()):.3f}, worse {float((g_[selected] < 0).mean()):.3f}; mean gain {float(g_[selected].mean()):+.3f}; total {float(g_[selected].sum()):+.1f}")  # 訊息後半：改對、改錯比例、平均與總得失


def enumerate_public_readings(submission_path, c75u, fin, pub):  # 列舉新檔可行的 Public 讀數
    """main 的帳本回測段：用 Public 帳本列舉新檔相對 ct75u 所有可行的讀數，依先驗成本估出各讀數的權重並印出；回傳與 ct75u 不同的 Public 題數 k 與可行讀數清單 rows。"""
    ledger = json.load(open(led.LEDGER))  # 讀入 Public 帳本
    upload_scores = {**led.KNOWN_SCORES, **ledger}  # 帳本建立前已知的分數與帳本合併成全部上傳
    prior = led.prior_from_ct9()  # 以 ct9 的測試後驗當先驗
    qs, cand, obs = led.build(upload_scores, prior)  # 由全部上傳建立聯合解碼的問題
    ou = next(o for o in obs if o["name"] == "submission_rank_ct75u.csv")  # ct75u 那次上傳的觀測
    ct75u_score = upload_scores["submission_rank_ct75u.csv"]  # ct75u 的 Public 分數
    dnew = led.decisions(submission_path.name)  # 新檔的每題決策
    k = int(((fin != c75u) & pub).sum())  # 新檔與 ct75u 不同的 Public 題數
    rows = []  # 新檔可能的 Public 讀數清單
    for a in range(-k, k + 1):  # 完全正確題數的淨變動
        for bb in range(-k, k + 1):  # 差一級以內題數的淨變動
            if abs(a - bb) > k:  # 不可能的組合
                continue  # 略過
            qs2, cand2, obs2 = led.build(upload_scores, prior, [(dnew, ou["X"] + a, ou["Y"] + bb)])  # 假設新檔得到此讀數，加進觀測重建問題
            sol = led.solve(qs2, cand2, obs2, prior, time_limit=20)  # 求解，檢查此讀數與全部上傳是否相容
            if sol is not None and sol != "timeout":  # 可行的讀數
                rows.append({"a": a, "b": bb, "score": ct75u_score + ((1 - E1) * a + E1 * bb) / 400,  # 讀數、分數差與先驗成本
                        "points": (1 - E1) * a + E1 * bb,  # 相對 ct75u 的得分點數
                        "cost": float(sum(-math.log(max(prior[q][c], 1e-6)) for q, c in sol.items()))})  # 此解的先驗成本（負對數機率加總）
    cmin = min(r["cost"] for r in rows)  # 可行讀數中最小的先驗成本，當作相減的基準
    z = sum(math.exp(-(r["cost"] - cmin)) for r in rows)  # 正規化常數：各讀數未正規化權重的總和
    for r in rows:  # 每個可行讀數
        r["weight"] = math.exp(-(r["cost"] - cmin)) / z  # 粗估的可能性
    rows.sort(key=lambda r: -r["score"])  # 可行讀數依分數由高到低排序
    print(f"feasible Public readings of {NAME}: {len(rows)} ({k} Public questions differ from ct75u); rough "  # 印出可行讀數的個數與不低於 ct75u 的機率
        f"probability of a reading not below ct75u: {sum(r['weight'] for r in rows if r['score'] >= ct75u_score - 1e-9):.2f}")  # 訊息後半：讀數不低於 ct75u 的權重和
    for r in sorted(rows, key=lambda r: -r["weight"])[:10]:  # 可能性最高的 10 個讀數
        print(f"    reading {r['score']:.7f}  exact {r['a']:+d}, within one {r['b']:+d} ({r['points']:+.2f} points vs "  # 讀數與對應的題數變動
            f"ct75u)  weight {r['weight']:.3f}")  # 訊息後半：此讀數的權重
    return k, rows  # 交回不同題數與可行讀數清單


def main():  # 命令列進入點
    args, fold_data, test_outputs, val_outputs = load_sources_and_fold_evidence()  # 解析參數、載入來源與各折證據
    half = (list(FOLDS[:2]), list(FOLDS[2:]))  # 交叉擬合的兩半折
    picks = None  # 各折採用的門檻，等第一組種子時才選
    pass_flags = []  # 各組種子是否通過
    rep = {}  # 報告內容
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
        rule_scores = {}  # 各規則在各折的逐題分數
        tabR, tabO = [], []  # 兩類改動（推翻 ct44 的改動、區外改動）的得失表
        for fold in FOLDS:  # 逐一驗證折
            region = score_fold_voter_rules(fold, fold_data, seeds, rule_scores, tabR, tabO)  # 算出本折各規則的分數
        all_labels, all_n_games, all_players = (np.concatenate([fold_data[v][k] for v in FOLDS]) for k in (0, 1, 2))  # 合併各折的標籤、局數與玩家
        nq = len(all_labels)  # 四折合計的題數
        print(f"seeds {seeds}: {nq} questions")  # 印出本組種子與題數
        print_vote_count_tables(tabR, tabO, nq)  # 印出依票數分組的得失
        fold_index = {v: i for i, v in enumerate(FOLDS)}  # 折編號對應到陣列位置
        combos = list(itertools.product(GRID + (99,), repeat=2))  # 全部門檻組合（99 = 從不）
        fold_scores = {c: np.array([balanced_mean_over_n(rule_scores[(c, v)], fold_data[v][0],  # 每個門檻組合的各折類別平衡分數
                        fold_data[v][1], sizes=SIZES) for v in FOLDS]) for c in combos}  # 各折的局數與題目大小，走過各折與各組合
        f75u = np.array([balanced_mean_over_n(rule_scores[("75u", v)], fold_data[v][0], fold_data[v][1], sizes=SIZES)  # ct75u 規則的各折類別平衡分數
                for v in FOLDS])  # 走過各折
        if picks is None:  # 只在第一組種子上選門檻
            best = lambda fl: max(combos, key=lambda c: fold_scores[c][[fold_index[v] for v in fl]].mean())  # noqa: E731  在指定折上平均分數最高的組合
            picks = {**{v: best(half[1]) for v in half[0]}, **{v: best(half[0]) for v in half[1]}}  # 每折用另一半折選出的門檻
            final = best(list(FOLDS))  # 四折全體選出的門檻，供建檔用
            print(f"  thresholds (reversal, outside; 99 = never): picked on folds {half[0]}: {best(half[0])} | on "  # 印出兩半折與四折各自選出的門檻
                f"folds {half[1]}: {best(half[1])} | on all four: {final}")  # 訊息後半：另一半折與四折全體選出的門檻
            for c in sorted(combos, key=lambda c: -fold_scores[c].mean())[:8]:  # 列出前 8 名組合
                print(f"      {str(c):10s} mean {fold_scores[c].mean():.4f}  vs ct75u rule "  # 平均分數與對 ct75u 規則的差
                    f"{fold_scores[c].mean() - f75u.mean():+.4f}  folds "  # 平均分數對 ct75u 規則的差
                    + " ".join(f"{x:+.4f}" for x in fold_scores[c] - f75u))  # 各折對 ct75u 規則的差
        new = np.concatenate([rule_scores[(picks[v], v)] for v in FOLDS])  # 各折套用交叉擬合門檻的逐題分數
        old = np.concatenate([rule_scores[("75u", v)] for v in FOLDS])  # ct75u 規則的逐題分數
        dd = paired_diff(new, old, all_labels, all_players, all_n_games, sizes=SIZES, n=5000)  # 交叉擬合門檻對 ct75u 規則的成對差與信賴區間
        pf = [float(fold_scores[picks[v]][fold_index[v]] - f75u[fold_index[v]]) for v in FOLDS]  # 各折對 ct75u 規則的分數差
        good = (dd["ci95"][0] > 0) and (dd["diff"] >= 0.0010) and (sum(e > 0 for e in pf) >= 3)  # 判定：CI 下界 > 0、差 >= 0.0010、至少三折為正
        fb = np.concatenate([rule_scores[(final, v)] for v in FOLDS])  # 四折選擇的門檻的逐題分數（未交叉擬合）
        df = paired_diff(fb, old, all_labels, all_players, all_n_games, sizes=SIZES, n=5000)  # 只報告：四折選擇對 ct75u 規則的成對差
        d75s = paired_diff(old, np.concatenate([rule_scores[("75s", v)] for v in FOLDS]),  # 只報告：ct75u 規則對 ct75s 規則的成對差
            all_labels, all_players, all_n_games, sizes=SIZES, n=3000)  # 標籤、玩家、局數與 3000 次 bootstrap
        print(f"  seeds {seeds}: cross-fitted thresholds vs the ct75u rule {dd['diff']:+.4f} [{dd['ci95'][0]:+.4f}, "  # 印出判定結果
            f"{dd['ci95'][1]:+.4f}]  folds " + " ".join(f"{e:+.4f}" for e in pf)  # 信賴區間上界與各折差
            + f"  decisions changed {float((new != old).mean()):.4f} -> {'PASS' if good else 'no'}")  # 決策改變比例與 PASS 判定
        print(f"  seeds {seeds}: (not cross-fitted, report) the all-folds pick {final} vs the ct75u rule "  # 印出只報告的比較
            f"{df['diff']:+.4f} [{df['ci95'][0]:+.4f}, {df['ci95'][1]:+.4f}]; for reference the ct75u rule vs the ct75s rule {d75s['diff']:+.4f}",  # 差、信賴區間與 ct75u 對 ct75s 的參考差
            flush=True)  # 立即輸出
        rep[f"seeds_{seeds[0]}"] = {**dd, "per_fold": pf, "pass": bool(good)}  # 記錄此組種子的成對差、各折差與判定
        pass_flags.append(good)  # 累計此組種子是否通過
    passed = bool(all(pass_flags))  # 兩組種子都過才算通過
    rep.update(passed=passed, final=list(final))  # 報告加上判定與四折選出的門檻
    print(f"PRE-REGISTERED: the ten-voter thresholds against the ct75u rule: {'PASS' if passed else 'NO'}")  # 印出事先登錄的判定結果
    (ROOT / ("results/r_variants/m105_voters_scomp.json" if args.s_computed  # 寫出報告（用 --s-computed 時另存一個檔名）
            else "results/r_variants/m105_voters.json")).write_text(json.dumps(rep, indent=1, default=float))  # 預設檔名；報告以 JSON 寫出
    if not (passed or args.build):  # 沒通過且沒要求建檔
        return  # 到此結束
    # 測試端
    pr = pd.read_csv(ROOT / "submission_rank_ct9_proba.csv", dtype={"question_id": str})  # 讀入測試端的基礎機率（ct9）
    qids = pr.question_id.to_numpy()  # 測試題的題號
    test_base_proba = pr[[f"p_{lv}" for lv in LEVELS]].to_numpy(float)  # 各等級的基礎機率矩陣
    lev = np.array(LEVELS)  # 等級名稱陣列，把索引轉回等級
    rank_index = np.vectorize(b.RANK.get)  # 把等級名稱轉成索引的函式
    sub = lambda k: pd.read_csv(ROOT / f"submission_rank_{k}.csv",  # noqa: E731  依題號讀取某個提交檔的答案
        dtype=str).set_index("question_id").pred_rank.reindex(qids).to_numpy()  # 以 question_id 對齊 qids 後取 pred_rank
    c9, c28, c44, c75s, c75u = (sub(k) for k in ("ct9", "ct28", "ct44", "ct75s", "ct75u"))  # 歷次提交檔的每題答案
    locked = c28 != c9  # ct28 的推移鎖定：ct28 與 ct9 答案不同的題
    nq_t = pd.Series(test_outputs["5e"]["qid"]).value_counts().reindex(qids).to_numpy()  # 每題的測試局數
    Tq = np.array([b.TN[int(m)] for m in nq_t])[:, None]  # 依每題局數查出的溫度
    pub = np.char.startswith(qids.astype(str), "pub_")  # Public 題的標記
    Leq = pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, "enc", 0, 1, m3.R_ENC, 1)).groupby(  # 編碼器的測試證據（每題加總）
        test_outputs["enc"]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 依題號加總、對齊 qids，缺的補 0
    region_decisions, global_decisions = {}, {}  # 各投票來源在測試端的邊界區決策與不受限決策
    for name in TEN:  # 每個投票來源在測試端的決策
        Lq = (pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, name, 1, 1, SCALE[name], 1))  # 此來源的每題證據，加上編碼器證據再做溫度縮放
            .groupby(test_outputs[name]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy() + b.U_ENC * Leq) * Tq  # 依題號加總對齊後加編碼器證據並乘 Tq
        base_decision, da, dr, _, region = mb.decisions(test_base_proba, Lq, 0.5, 3.0, 0.6)  # 基礎決策、不受限決策、邊界區決策與邊界區
        region_decisions[name] = np.where(locked, rank_index(c28), dr)  # 邊界區決策，鎖定題維持 ct28
        global_decisions[name] = np.where(locked, rank_index(c28), da)  # 不受限決策，鎖定題維持 ct28
    keep, free, r75s, r75u, reversal_votes, outside_votes = rules(rank_index(c9),  # 在測試端重建兩條參考規則與投票材料
        rank_index(c44), region_decisions, global_decisions, region, locked)  # ct44 的等級索引、各來源決策、邊界區與鎖定題
    assert (lev[r75s] == c75s).all() and (lev[r75u] == c75u).all(), (int((lev[r75s] != c75s).sum()),  # 重建的 ct75s、ct75u 必須與檔案逐題相同
        int((lev[r75u] != c75u).sum()))  # 失敗訊息的後半：ct75u 不同的題數
    print("checks: the ct75s and ct75u rules rebuilt here equal the two files")  # 回報核對通過
    fin = lev[family(r75s, keep, free, reversal_votes, outside_votes, final[0], final[1])]  # 以四折選出的門檻產生最終答案
    for nm, o in (("ct75u", c75u), ("ct75s", c75s), ("ct44", c44), ("ct28", c28)):  # 與先前幾個檔比較
        ch = fin != o  # 與該檔答案不同的題
        j = np.abs(rank_index(fin) - rank_index(o))  # 兩檔答案相差的級數
        print(f"{NAME} vs {nm}: {int(ch.sum())} differ (Public {int((ch & pub).sum())}, Private "  # 印出不同題數（分 Public、Private）與差幾級
            f"{int((ch & ~pub).sum())}); one level {int((j == 1).sum())}, two or more {int((j >= 2).sum())}")  # 訊息後半：Private 題數、差一級與差兩級以上
    for i in np.flatnonzero(fin != c75u):  # 逐一列出與 ct75u 不同的題
        print(f"    {qids[i]} ({int(nq_t[i])} games): ct9 {c9[i]}, ct44 {c44[i]}, ct75u {c75u[i]} -> {fin[i]}  (votes "  # 各檔答案與票數
            f"for a change of ct44's answer {int(reversal_votes[1][i])}, outside the region {int(outside_votes[1][i])})"  # 訊息後半：推翻 ct44 與區外改動的票數
            )  # 結束此題明細的 print 呼叫
    submission_path = ROOT / f"submission_rank_{NAME}.csv"  # 候選提交檔路徑
    with open(submission_path, "w", newline="") as fh:  # 寫出提交檔
        w = csv.writer(fh, lineterminator="\n")  # 建立 CSV 寫入器，只用 LF 換行
        w.writerow(["question_id", "pred_rank"])  # 寫入標頭
        w.writerows(zip(qids, fin))  # 寫入每題答案
    raw = submission_path.read_bytes()  # 讀回剛寫出的提交檔內容
    md5 = hashlib.md5(raw).hexdigest()[:12]  # 計算 md5，取前 12 碼
    (ROOT / "upload_next" / submission_path.name).write_bytes(raw)  # 複製一份到待上傳資料夾 upload_next
    print(f"{submission_path.name} written, md5 {md5}; thresholds {final}")  # 回報檔名、md5 與採用的門檻
    k, rows = enumerate_public_readings(submission_path, c75u, fin, pub)  # 以帳本推估新檔可能的讀數
    L = [f"# `submission_rank_{NAME}.csv` 的 Public 讀數對照表（自動產生）", "", f"檔案 md5 `{md5}`：ct75s 的規則，加上十個配方中至少 {final[0]} "  # 解讀表的開頭
        f"個同意才改掉 ct44 的答案、至少 {final[1]} 個同意才動邊界區以外的題。與 ct75u 不同的 Public 題 {k} 題。ct75u 是 0.8101304。",  # 說明文字後半：兩個票數門檻、不同題數與 ct75u 分數
        "", "| Public 讀數 | 對 ct75u：完全正確 | 差一級以內 | 分數差 | 粗估可能性 |", "|---|---|---|---|---|"]  # 空行與表格的表頭、分隔列
    L += [f"| {r['score']:.7f} | {r['a']:+d} | {r['b']:+d} | {r['points']:+.2f} | {r['weight']:.2f} |"  # 每個讀數一列，最後附事先寫下的規則
        for r in rows] + ["", f"事先寫下的規則：讀數 ≥ 0.8101304 → 最終檔改用 {NAME}；低於 → 傳回 ct75u。"]  # 走過各讀數，並附上事先寫下的採用規則
    (ROOT / f"upload_next/{NAME}_decode.md").write_text("\n".join(L) + "\n")  # 寫出解讀表到 upload_next
    print("written")  # 回報已寫出


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
