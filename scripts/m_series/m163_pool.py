#!/usr/bin/env python
"""Section 4M M163 (2026-11-15): an identifier with the activity prior as one more source of the learned pool (design doc M163).

A copy of m143_pool.py with the look-alike reading left as it is in the ct106 rule (no new members):
  PRIMARY (the only test): pool + the anchor evidence of --new (statistic m15, test-side density ratio as in M129; one
  coefficient per question size, start 0) against the ct106 rule, the four guards relative to the ct106 rule, M37 on seeds 0-2
  and 6-8. Report only: the --also identifiers and the --control identifier, each alone as the extra source.
On a pass (unless --no-build): the test-side file --name (never overwrites, not copied to upload_next; ct28's locked answers
untouched; guards relative to ct106's answers; without the new input the builder must reproduce ct106).

  python -I scripts/m_series/m163_pool.py --new SPALm --also SPALn SPALh --control SPAL --name ct111
"""
import argparse  # 解析命令列參數
import csv  # 寫出提交檔
import hashlib  # 計算輸出檔的 md5
import json  # 讀寫結果 JSON
import sys  # 設定模組搜尋路徑與中止程式
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算
import pandas as pd  # 讀取 CSV 與依題目分組加總

ROOT = Path.cwd()  # 以目前目錄為 repo 根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄的實驗模組可匯入
import m105_voters as voters_m105  # noqa: E402  M105 的測試端密度比計算
import m137b_build as mb7  # noqa: E402  匯入 M137b 的合併擬合、防護與共用設定
import m137f_build2 as mf7  # noqa: E402  修訂後的四條防護（guard2）
import m141_opp_lookalike as m41  # noqa: E402  （含額外輸入的 L0 合併的 fit／apply）
from aicup.metric import LEVELS  # noqa: E402  十個等級的名稱
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  題目大小、類別平衡分數與成對差檢定

m3, mf, la, b, s2, ES, FOLDS, REC, SM = mb7.m3, mb7.mf, mb7.la, mb7.b, mb7.s2, mb7.ES, mb7.FOLDS, mb7.REC, mb7.SM  # 沿用 M137b 匯入的模組與設定
NAMES, FIVE, STAT, W_FIN, CACHE = mb7.NAMES, mb7.FIVE, mb7.STAT, mb7.W_FIN, mb7.CACHE  # 沿用 M137b 的來源名稱、權重與快取位置


def parse_pool_arguments():  # 定義並解析命令列參數
    """main 的開頭段：定義並解析命令列參數，並確認演練建檔時有指定專案外的輸出資料夾；回傳解析後的 args。"""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 命令列參數
    ap.add_argument("--new", required=True)  # --new：主檢定的新識別器（必填）
    ap.add_argument("--also", nargs="*", default=[])  # --also：只報告的其他識別器
    ap.add_argument("--control", default=None)  # --control：只報告的對照識別器
    ap.add_argument("--name", default="ct111")  # --name：候選檔名
    ap.add_argument("--no-build", action="store_true")  # --no-build：只檢定不建檔
    ap.add_argument("--json", default=None)  # --json：報告檔名
    ap.add_argument("--build-anyway", action="store_true",  # --build-anyway：檢定沒過也演練建檔
        help="dry run of the test-side code when the test did not pass: needs --out-dir (never the project root)")  # 說明文字：須給 --out-dir，不可用專案根目錄
    ap.add_argument("--out-dir", default=None)  # --out-dir：演練建檔時唯一寫入的資料夾
    args = ap.parse_args()  # 解析命令列參數
    assert not args.build_anyway or args.out_dir, "--build-anyway writes outside the project only: give --out-dir"  # 演練建檔必須指定專案外的輸出資料夾
    return args  # 交回解析後的參數


def main():  # 主流程：交叉驗證的合併檢定與測試端建檔
    args = parse_pool_arguments()  # 取得命令列參數
    out_json = ROOT / "results/r_variants" / (args.json or f"m163_pool_{args.new}.json")  # 報告檔路徑
    pj = json.load(open(ROOT / "results/r_variants/m129_bundle2.json"))  # 讀入 M129 的結果檔
    scale = pj["density_ratio"]  # M129 存下的密度比
    ids = [REC[k][0] for k in FIVE]  # 五個投票來源的識別器名稱
    new_idents = [args.new, *args.also, *([args.control] if args.control else [])]  # 要評估的新識別器清單
    val_outputs, test_outputs, key_pid, used = b.sources(  # 載入各識別器（含 m15 版）的驗證端與測試端輸出
        ["5e", *ids, *[f"{x}~{STAT}" for x in ids], *[f"{x}~{STAT}" for x in new_idents]])  # 5e、各識別器及其 m15 版、新識別器的 m15 版
    if f"{args.new}~{STAT}" not in used:  # 主檢定的識別器檔案不存在
        sys.exit(f"the identifier files of {args.new}~{STAT} are missing")  # 中止
    new_idents = [x for x in new_idents if f"{x}~{STAT}" in used]  # 只保留檔案齊全的識別器
    fold_questions = {v: m3.load_fold(v) for v in FOLDS}  # 各驗證折的題目
    dec = {}  # 每位玩家 20 局題的基礎決策
    for val_fold in FOLDS:  # 每個驗證折
        labels, n_games, pid, q_ = fold_questions[val_fold]  # 本折的標籤、局數、玩家與題目表
        base_proba = np.mean([np.load(ES / f"val{val_fold}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # 種子 0-2 的基礎集成機率
                for arm in s2.STD for s in (0, 1, 2)], axis=0)  # 走遍標準成員與種子 0-2 後取平均
        dec.update({p_: d_ for p_, n_, d_ in zip(pid, n_games, np.asarray(b.decide(base_proba), int)) if n_ == 20})  # 記下每位玩家 20 局題的決策
    ct9s = pd.read_csv(ROOT / "submission_rank_ct9.csv", dtype=str).set_index("question_id").pred_rank.map(b.RANK)  # ct9 的測試端答案，轉成等級索引
    nominal = np.diff(np.concatenate([[0.0], s2.QS, [1.0]]))  # 各把握帶的名目占比
    dr = lambda x: round(voters_m105.density_ratio(val_outputs[f"{x}~{STAT}"],  # noqa: E731  一個識別器的測試端密度比（M105 的算法）
            test_outputs[f"{x}~{STAT}"], key_pid, dec, ct9s, nominal), 3)  # 測試端輸出與其餘參數，四捨五入到三位
    chk = {x: dr(x) for x in ids}  # 重新算出五個投票來源的密度比
    assert all(abs(chk[x] - scale[x]) < 2e-3 for x in ids), (chk, scale)  # 必須重現 M129 存下的值（差小於 0.002）
    xscale = {x: dr(x) for x in new_idents}  # 新識別器的密度比
    print("test-side density ratio (m15): " + ", ".join(f"{x} {v:.3f}" for x, v in {**chk, **xscale}.items()),  # 印出全部識別器的測試端密度比
        flush=True)  # 立即送出輸出
    rec0, rec2 = dict(REC), dict(REC)  # 兩套配方表：原設定與五個配方改用 m15
    for k in FIVE:  # 五個投票配方
        idn, enc, class_cond, temp, pi0, bmin, _ = REC[k]  # 取出此配方原本的設定，原密度比不用
        rec2[k] = (f"{idn}~{STAT}", enc, class_cond, temp, pi0, bmin, float(scale[idn]))  # 改用 m15 來源並換上它的密度比
    xspec = {x: (f"{x}~{STAT}", 1, 1, 1, 1, 1, float(xscale[x])) for x in new_idents}  # 新識別器的配方：開關與五個投票配方相同，配上各自的密度比
    z = val_outputs["5e"]  # 5e 識別器的驗證端輸出，取它的局鍵
    row = {k: i for i, k in enumerate(z["key"])}  # 局鍵對應查詢列的索引
    queries = np.load(CACHE / "queries.npz")  # 讀入查詢表
    n_val_queries = int(queries["Q"])  # 查詢表前段的查詢數 n_val_queries
    assert np.array_equal(queries["qkey"][:n_val_queries].astype(str), z["key"])  # 確認查詢表前 n_val_queries 列與識別器輸出的局鍵順序一致
    players = queries["players"].astype(str)  # 訓練玩家的編號
    plab = queries["plab"]  # 訓練玩家的等級
    pfold = pd.read_csv(ROOT / "splits/player_folds.csv",  # 訓練玩家所屬的折
        dtype=str).set_index("player_id").fold.astype(int).reindex(players).to_numpy()  # 以玩家編號取折號並對齊 players
    v_ = np.load(CACHE / f"var_{la.VAR}.npz")  # 長得像的人讀數用的身分向量（S4e）
    cur = [(v_["qvec"], v_["protos"], m) for m in range(v_["qvec"].shape[0])]  # 每個成員：查詢向量、原型與成員索引
    MEM = {"R": cur}  # 讀數的成員維持不變，不加新成員
    print(f"look-alike members: {len(cur)} ({la.VAR}), unchanged", flush=True)  # 印出讀數的成員數

    def lookalike(mem, idx, owner, n_questions, net, cand):  # 長得像的人讀數
        """Centred log reading [n_questions, 10]: mean target-side vector of each question (queries idx, question index owner) against the prototypes of network `net`."""
        tq = np.zeros((len(mem), n_questions, 128))  # 每個成員每題的平均向量
        for j, (qv, _, m) in enumerate(mem):  # 每個成員
            np.add.at(tq[j], owner, qv[m, idx].astype(np.float64))  # 把各局向量加總到題目
        tq /= np.maximum(np.linalg.norm(tq, axis=2, keepdims=True), 1e-9)  # 正規化成單位向量
        lr_, _, _ = la.reading(tq, [(pr[m, net] if cand is None else pr[m, net][cand]).astype(np.float64)  # 對網路 net 的原型讀數（驗證端只用候選人）
                for _, pr, m in mem], plab if cand is None else plab[cand], la.BE)  # 走遍各成員，標籤同樣只取候選人，附 BE 參數
        return lr_ - lr_.mean(0, keepdims=True)  # 對各等級置中後回傳
    fold_inputs = {}  # 各折的輸入
    for val_fold in FOLDS:  # 逐一準備驗證折
        labels, n_games, pid, qd = fold_questions[val_fold]  # 本折的標籤、局數、玩家與題目表
        labels, n_games, pid = np.asarray(labels), np.asarray(n_games), np.asarray(pid)  # 標籤、局數、玩家轉成陣列
        game_keys = list(qd["game_keys"])  # 各題的局鍵
        temper_coef = np.array([b.TN[int(m)] for m in n_games])[:, None]  # 依題目局數的降溫係數
        recipe_evidence = {}  # 兩套配方表的每題證據
        cache = {}  # 相同配方的證據快取

        def ev_of(spec):  # 依配方算這一折的每題錨點證據（有快取）
            if spec not in cache:  # 相同設定只算一次
                idn, enc, cc, temp, pi0, bmin, sc = spec  # 拆開配方的來源、各開關與密度比
                ev = m3.evidence(val_outputs[idn], val_fold, cc, pi0, bmin, sc)  # 折外校準的錨點證據
                ee = m3.evidence(val_outputs["enc"], val_fold, 0, pi0, bmin, m3.R_ENC) if enc else {}  # 編碼器證據（配方沒開編碼器時為空）
                L = np.stack([sum((ev.get(k, m3.Z10) + b.U_ENC * ee.get(k, m3.Z10) for k in g_), m3.Z10)  # 每題加總各局的錨點與編碼器證據
                        for g_ in game_keys])  # 逐題走遍它的各局鍵
                cache[spec] = L * temper_coef if temp else L  # 需要時乘上降溫係數，存入快取
            return cache[spec]  # 回傳這個設定的證據
        for A, rec in ((0, rec0), (2, rec2)):  # 兩套配方表
            recipe_evidence[A] = {name: ev_of(spec) for name, spec in rec.items()}  # 各配方的證據
        new_evidence = {x: ev_of(xspec[x]) for x in new_idents}  # 新識別器的證據
        qi = np.concatenate([np.full(sum(k in row for k in g_), j) for j, g_ in enumerate(game_keys)])  # 每局所屬的題號
        gi = np.concatenate([[row[k] for k in g_ if k in row] for g_ in game_keys]).astype(int)  # 每局在查詢表中的列
        cand = np.flatnonzero(pfold != val_fold)  # 候選人排除驗證折玩家
        RD = {k: lookalike(mem, n_val_queries + gi, qi, len(labels), val_fold - 1, cand) for k, mem in MEM.items()}  # 本人側讀數：留出第 val_fold 折的網路對其他折訓練玩家的原型
        cw = np.zeros(len(labels))  # 類別平衡權重
        for s in SIZES:  # 每種題目大小
            for c in range(10):  # 每個等級
                m = (n_games == s) & (labels == c)  # 該大小該等級的題
                cw[m] = 1.0 / max(int(m.sum()), 1)  # 權重＝該大小該等級題數的倒數
        fold_inputs[val_fold] = dict(y=labels, n=n_games, pid=pid, Ls=recipe_evidence,  # 存下這一折的輸入
            Lx=new_evidence, cw=cw, wq=np.array([W_FIN[int(m)] for m in n_games]), **RD)  # 新識別器證據、類別權重、讀數權重與各成員讀數
        print(f"fold {val_fold}: inputs ready ({len(labels)} questions); look-alike reading alone, level of its "  # 回報進度與讀數單獨的準度
            f"maximum equals the truth: " + ", ".join(f"{k} {float((RD[k].argmax(1) == labels).mean()):.3f}"  # 各成員讀數最大值命中真值的比例
                for k in MEM), flush=True)  # 走遍讀數成員並立即送出
    fold_labels = [fold_inputs[v]["y"] for v in FOLDS]  # 各折的標籤，算各折分數用
    fold_n_games = [fold_inputs[v]["n"] for v in FOLDS]  # 各折的局數，算各折分數用
    labels, n_games, pid = (np.concatenate([fold_inputs[v][k] for v in FOLDS]) for k in ("y", "n", "pid"))  # 合併四折的標籤、局數與玩家
    cw_all = np.concatenate([fold_inputs[v]["cw"] for v in FOLDS])  # 合併四折的類別平衡權重
    rep = {"density_ratio": xscale}  # 報告，先放入新識別器的密度比
    seed_passes = []  # 各組種子的主檢定是否通過
    keep = {}  # 留給測試端擬合的輸入
    bal = lambda S_: float(np.mean([balanced_mean_over_n(x, yy, nn, sizes=SIZES)  # noqa: E731  四折類別平衡分數的平均
                for x, yy, nn in zip(S_, fold_labels, fold_n_games)]))  # 逐折配對得分、標籤與局數
    base_of = lambda v, seeds: np.mean([np.load(ES / f"val{v}/{arm}_s{s}.npz")["proba"].astype(np.float64)  # noqa: E731  一折的基礎集成機率（C、T 兩種結構乘種子的平均）
            for arm in s2.STD for s in seeds], axis=0)  # 走遍標準成員與指定種子後取平均

    def pool_decisions(pool_inputs, extra=()):  # 交叉擬合合併：其餘三折擬合，在留出折上決策
        out = {}  # 各折的決策與係數
        for v in FOLDS:  # 輪流留出一折
            tr = [u for u in FOLDS if u != v]  # 留出折以外的其餘三折
            Xt = {k: np.concatenate([pool_inputs[u][k] for u in tr]) for k in pool_inputs[v]}  # 其餘三折的輸入接起來當訓練資料
            coef = m41.fit(Xt, np.concatenate([fold_inputs[u]["y"] for u in tr]),  # 擬合含額外輸入的 L0 合併
                np.concatenate([fold_inputs[u]["n"] for u in tr]),  # 訓練折串接的每題局數
                np.concatenate([fold_inputs[u]["cw"] for u in tr]), extra)  # 訓練折串接的類別權重與額外輸入名稱
            out[v] = (np.asarray(b.decide(m41.apply(coef, pool_inputs[v], fold_inputs[v]["n"], extra)), int), coef)  # 以期望分數決策並保存係數
        return out  # 回傳各折結果
    VARI = [("PRIMARY: + new source", "R", (args.new,)),  # 主檢定（加 --new）與只報告的其他識別器
        *[(f"+ {x} only", "R", (x,)) for x in new_idents if x != args.new]]  # 其餘新識別器各自單獨加入（只報告）
    for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子各檢定一次
        pool_inputs = {}  # 各折的合併輸入
        for val_fold in FOLDS:  # 每個驗證折
            f = fold_inputs[val_fold]  # 本折準備好的輸入
            base_proba = base_of(val_fold, seeds)  # 本組種子的基礎集成機率
            pool_inputs[val_fold] = {"logp": np.log(np.maximum(base_proba, 1e-12)),  # 合併的輸入：基礎對數機率、讀數、六個來源與新識別器的證據
                "R": f["R"], **{k: f["Ls"][2][k] for k in NAMES}, **f["Lx"]}  # 讀數、六個來源與新識別器的證據
            base_decision, du = mf.rule75u(base_proba, f["Ls"][0])  # 原配方表下的基礎決策與 ct75u 規則答案
            _, db = mf.rule75u(la.pooled(base_proba, f["R"], f["wq"]), f["Ls"][2])  # 基礎機率併入讀數後，以 m15 配方表再套 ct75u 規則
            f["dc"] = mb7.keep_old(db, du)  # 新答案套兩條防護（違反的還原成舊答案）＝ct104b 規則的答案
        dd0 = pool_decisions(pool_inputs)  # 不加新來源的 L0 合併決策
        ref = {v: mf7.guard2(dd0[v][0], fold_inputs[v]["dc"]) for v in FOLDS}  # 加上四條防護＝ct106 規則，當參考
        S_old = [SM[ref[v], fold_inputs[v]["y"]] for v in FOLDS]  # ct106 規則在各折的逐題得分
        print(f"\nseeds {seeds}: ct104b rule "  # 印出兩個參考規則的分數
            f"{bal([SM[fold_inputs[v]['dc'], fold_inputs[v]['y']] for v in FOLDS]):.4f}, ct106 rule {bal(S_old):.4f}")  # ct104b 規則四折的分數與 ct106 規則的分數
        if seeds == (0, 1, 2):  # 提交用的種子組
            keep = {"X": pool_inputs, "ref": ref}  # 留給測試端擬合
        out = {}  # 這組種子的比較結果
        for name, rkey, extra in VARI:  # 每個版本
            Xv = {v: {**pool_inputs[v], "R": fold_inputs[v][rkey]} for v in FOLDS}  # 各折輸入換上此版本的讀數
            dd = pool_decisions(Xv, extra)  # 加入新來源後的合併決策
            new_ = [SM[mf7.guard2(dd[v][0], ref[v]), fold_inputs[v]["y"]] for v in FOLDS]  # 相對於 ct106 規則加防護後的逐題得分
            plain = [SM[dd[v][0], fold_inputs[v]["y"]] for v in FOLDS]  # 不加防護的逐題得分
            A_, B_ = np.concatenate(new_), np.concatenate(S_old)  # 四折合併的新版本得分與 ct106 規則得分
            d_ = paired_diff(A_, B_, labels, pid, n_games, sizes=SIZES, n=5000)  # 對 ct106 規則的成對差與信賴區間
            pf = [float(balanced_mean_over_n(x, yy, nn, sizes=SIZES) - balanced_mean_over_n(c, yy, nn, sizes=SIZES))  # 各折的差
                for x, c, yy, nn in zip(new_, S_old, fold_labels, fold_n_games)]  # 逐折配對新舊得分、標籤與局數
            good = (d_["ci95"][0] > 0) and (d_["diff"] >= 0.0025) and (sum(e > 0 for e in pf) >= 3)  # M37：CI 下界 > 0、差 >= 0.0025、至少三折為正
            print(  # 印出比較結果與各題目大小的差
                f"  {name:36s}: {bal(new_):.4f}  {d_['diff']:+.4f} [{d_['ci95'][0]:+.4f}, {d_['ci95'][1]:+.4f}] folds "  # 版本名稱、分數、差與 95% 信賴區間
                + " ".join(f"{e:+.4f}" for e in pf) + "  by n "  # 各折的差與局數標題
                + " ".join(f"{m}: {x:+.4f}" for m, x in d_["by_n"].items())  # 各題目局數的差
                  + f"  changed {float((A_ != B_).mean()):.3f} {'PASS' if good else 'no'}; without guards "  # 接上改動比例、不加防護的分數與係數
                  f"{bal(plain):.4f}; coefficients (mean of the four fits) " + " | ".join(  # 不加防護的分數與係數段的標題
                      f"n={s}: alpha {np.mean([dd[v][1][s][0] for v in FOLDS]):.2f}, v5 {np.mean([dd[v][1][s][3] for v in FOLDS]):.2f}, reading {np.mean([dd[v][1][s][7] for v in FOLDS]):.2f}"  # 各題目大小的係數（四次擬合的平均）
                      + (f", new {np.mean([dd[v][1][s][8] for v in FOLDS]):+.2f}" if extra else "") for s in SIZES),  # 有額外輸入時附新來源係數，走遍各題目局數
                  flush=True)  # 立即送出輸出
            if name.startswith("PRIMARY"):  # 登錄的主檢定
                seed_passes.append(bool(good))  # 記錄主檢定在此組種子是否通過
                print("        by true level: " + "  ".join(f"{LEVELS[c]} {float((A_ - B_)[labels == c].mean()):+.4f}"  # 印出依真實等級的得失
                        for c in range(10)), flush=True)  # 走遍十個等級並立即送出
            out[name] = {**d_, "per_fold": pf, "meets_m37": bool(good), "score": bal(new_), "score_plain": bal(plain)}  # 存入報告
        rep[f"seeds_{seeds[0]}"] = out  # 存入報告
    passed = all(seed_passes)  # 登錄的判定：兩組種子都要通過
    print(f"\nREGISTERED (M37 on both seed sets, the pool with the new source against the ct106 rule): "  # 印出登錄的判定結果
        f"{'PASS' if passed else 'NO'}")  # 訊息結尾：通過或不通過
    rep["passed"] = passed  # 判定寫進報告
    out_json.write_text(json.dumps(rep, indent=1, default=float))  # 寫出報告
    if args.no_build or not (passed or args.build_anyway):  # 不建檔的情況
        return  # 到此結束
    out_dir = Path(args.out_dir) if args.out_dir else ROOT  # 提交檔的位置：有 --out-dir 用它，否則專案根目錄
    post_dir = Path(args.out_dir) if args.out_dir else ROOT / "results/r_variants"  # 後驗的位置：有 --out-dir 用它，否則 results/r_variants
    if not passed:  # 只是演練
        print("DRY RUN OF THE BUILDER: the registered test did not pass, the file below is NOT a candidate")  # 標明產生的檔不是候選檔
    # ---------------------------------------------------------------- 測試端
    extra = (args.new,)  # 額外輸入只有主檢定的新識別器
    X012 = keep["X"]  # 種子 0-2 的各折輸入
    Xcur = {k: np.concatenate([X012[v][k] for v in FOLDS]) for k in X012[FOLDS[0]]}  # 四折合起來的輸入
    Xnew = Xcur  # 含新來源的擬合用同一份輸入（已含新識別器的證據）
    coef = m41.fit(Xnew, labels, n_games, cw_all, extra)  # 以四折全部擬合含新來源的合併係數
    coef[15] = (coef[10] + coef[20]) / 2  # 15 局題用 10 與 20 局係數的平均
    pr = pd.read_csv(ROOT / "submission_rank_ct9_proba.csv", dtype={"question_id": str})  # 讀入 ct9 的基礎機率檔
    qids = pr.question_id.to_numpy()  # 測試題的題號
    ct9_proba = pr[[f"p_{lv}" for lv in LEVELS]].to_numpy(float)  # 各等級的基礎機率矩陣
    lev = np.array(LEVELS)  # 等級名稱陣列，把索引轉回等級
    level_to_index = np.vectorize(b.RANK.get)  # 把等級名稱轉成索引的函式
    sub = lambda k: pd.read_csv(ROOT / f"submission_rank_{k}.csv",  # noqa: E731  讀取既有提交檔的答案
        dtype=str).set_index("question_id").pred_rank.reindex(qids).to_numpy()  # 以題號為索引取預測等級並對齊 qids
    ct9_answers, c28, c104b, c106 = (sub(k) for k in ("ct9", "ct28", "ct104b", "ct106"))  # 既有提交檔的每題答案
    locked = c28 != ct9_answers  # ct28 鎖定題：ct28 與 ct9 答案不同的題
    l28 = level_to_index(c28)  # ct28 答案的等級索引
    tqid = test_outputs["5e"]["qid"].astype(str)  # 每個測試局所屬的題號
    nq_t = pd.Series(tqid).value_counts().reindex(qids).to_numpy()  # 各題的測試局數
    Tq = np.array([b.TN[int(m)] for m in nq_t])[:, None]  # 依各題局數的降溫係數
    pub = np.char.startswith(qids.astype(str), "pub_")  # Public 題遮罩
    Leq = pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, "enc", 0, 1, m3.R_ENC, 1)).groupby(  # 測試端編碼器證據（每題加總）
        test_outputs["enc"]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 依題號加總，沒有證據的題補 0
    test_source_evidence = {}  # 各來源在測試端的每題證據
    for name, spec in [*[(k, rec2[k]) for k in NAMES], (args.new, xspec[args.new])]:  # 六個來源與新識別器
        idn, enc, class_cond, temp, pi0, bmin, sc = spec  # 拆開配方的來源、各開關與密度比
        Lq = pd.DataFrame(m3.test_evidence(val_outputs, test_outputs, idn, class_cond, pi0, sc, bmin)).groupby(  # 此來源測試端的每局證據，依題加總
            test_outputs[idn]["qid"]).sum().reindex(qids).fillna(0.0).to_numpy()  # 依題號加總，沒有證據的題補 0
        test_source_evidence[name] = ((Lq + b.U_ENC * Leq) if enc else Lq) * (Tq if temp else 1.0)  # 配方有開時加上編碼器證據、乘上降溫係數
    ti = np.flatnonzero(queries["qtest"] >= 0)  # 查詢表中屬於測試局的查詢列
    qpos = {x: i for i, x in enumerate(qids)}  # 題號對應題目位置
    gq = np.array([qpos[x] for x in tqid])  # 每個測試局所屬題目的位置
    tgt = ti[queries["side"][ti] == 0]  # 只留本人側的查詢列
    tgt = tgt[np.argsort(queries["qtest"][tgt])]  # 依測試局的順序排列
    assert len(tgt) == len(tqid) == 10000  # 本人側查詢列必須與測試局一一對應，共 10000 局
    R_t = lookalike(MEM["R"], tgt, gq, 800, 4, None)  # 測試端讀數：全體玩家網路（-1）對全部原型
    tq0 = np.zeros((800, 128))  # 成員 0 每題向量的累加陣列（800 題）
    np.add.at(tq0, gq, cur[0][0][cur[0][2], tgt].astype(np.float64))  # 各測試局的本人側向量加總到所屬題目
    tq0 /= np.maximum(np.linalg.norm(tq0, axis=1, keepdims=True), 1e-9)  # 正規化成單位向量，即每題平均向量
    own = float(((cur[0][0][cur[0][2], tgt].astype(np.float64) @ tq0.T).argmax(1) == gq).mean())  # 測試局向量最接近自己題目平均的比例
    print(f"alignment check (member 0): a test game's target-side vector is closest to its own question's mean vector "  # 印出對齊檢查的比例
        f"in {own:.3f} of the games")  # 訊息結尾：符合的局數比例
    assert own > 0.5, "test games and questions are not aligned"  # 比例不到一半表示測試局與題目沒對上，中止
    X0 = {"logp": np.log(np.maximum(ct9_proba, 1e-12)), "R": R_t, **{k: test_source_evidence[k] for k in NAMES}}  # 不含新來源的測試端輸入
    c0 = mb7.fit(Xcur, labels, n_games, cw_all, "L0")  # 四折全部擬合的 L0 係數，做法與 ct106 的建檔程式完全相同
    c0[15] = ((c0[10][0] + c0[20][0]) / 2, (c0[10][1] + c0[20][1]) / 2)  # 15 局題取 10 與 20 局兩個係數各自的平均
    base_decision = mf7.guard2(np.where(locked, l28, np.asarray(b.decide(mb7.apply(c0, X0, nq_t.astype(int))), int)),  # 不加新輸入的決策：鎖定題用 ct28，再套相對 ct104b 的防護
        level_to_index(c104b).astype(int))  # 防護的參考：ct104b 答案的等級索引
    assert (lev[base_decision] == c106).all(), int((lev[base_decision] != c106).sum())  # 檢查：必須逐題重現 ct106
    print("checks: without the new inputs the builder reproduces ct106")  # 回報重現檢查通過
    Xt = {**X0, args.new: test_source_evidence[args.new]}  # 測試端輸入加上新來源的證據
    Pl = m41.apply(coef, Xt, nq_t.astype(int), extra)  # 加新來源的合併後驗
    d_plain = np.where(locked, l28, np.asarray(b.decide(Pl), int))  # 期望分數決策，鎖定題維持 ct28
    fin = lev[mf7.guard2(d_plain, level_to_index(c106).astype(int))]  # 套上相對於 ct106 答案的防護，得到最終答案
    assert (fin[locked] == c28[locked]).all()  # 鎖定題的答案必須不變
    np.savez(post_dir / f"m163_test_posterior_{args.name}.npz", qid=qids, learned=Pl, base=ct9_proba)  # 存下測試端的後驗
    print("coefficients on all folds: " + " | ".join(f"n={s}: alpha {coef[s][0]:.2f}, v5 {coef[s][3]:.2f}, reading "  # 印出測試端用的係數
            f"{coef[s][7]:.2f}, new source {coef[s][8]:+.2f}" for s in SIZES))  # 讀數與新來源的係數，走遍各題目局數
    print("test-side evidence of the new source: share of questions with a non-zero row "  # 新來源在測試端有證據的題目比例與平均強度（對照 v5）
        + f"{float((np.abs(test_source_evidence[args.new]).sum(1) > 0).mean()):.3f} (v5: "  # 新來源有非零證據的題目比例
        f"{float((np.abs(test_source_evidence['v5']).sum(1) > 0).mean()):.3f}); mean absolute log evidence {float(np.abs(test_source_evidence[args.new]).mean()):.4f} (v5: {float(np.abs(test_source_evidence['v5']).mean()):.4f})")  # v5 的比例，以及兩者的平均絕對對數證據
    for nm, o in (("ct106", c106), ("ct104b", c104b)):  # 與既有各檔比較
        ch = fin != o  # 與該檔答案不同的題
        jj = np.abs(level_to_index(fin) - level_to_index(o))  # 兩檔答案相差的級數
        print(f"{args.name} vs {nm}: {int(ch.sum())} differ (Public {int((ch & pub).sum())}, Private "  # 印出不同的題數（分 Public、Private）與差幾級
            f"{int((ch & ~pub).sum())}); one level {int((jj == 1).sum())}, two or more {int((jj >= 2).sum())}")  # Private 題數、差一級與差兩級以上的題數
    kinds = pd.Series([f"{o}>{x}" for o, x in zip(c106[fin != c106], fin[fin != c106])]).value_counts()  # 對 ct106 的改動類別（原答案>新答案）與各類題數
    print("kinds of changes against ct106: " + ", ".join(f"{k} {v}" for k, v in kinds.items()))  # 印出各類改動的題數
    for i in np.flatnonzero(fin != c106):  # 逐題列出改動
        print(f"    {qids[i]} ({int(nq_t[i])} games): ct9 {ct9_answers[i]}, ct104b {c104b[i]}, ct106 {c106[i]} -> "  # 題號、局數與各檔答案
            f"{fin[i]}")  # 訊息結尾：新檔的答案
    f = out_dir / f"submission_rank_{args.name}.csv"  # 輸出檔路徑（演練時在 --out-dir）
    if f.exists():  # 不覆寫既有檔
        sys.exit(f"{f.name} exists already: nothing overwritten")  # 已存在就中止
    with open(f, "w", newline="") as fh:  # 寫出提交檔
        wr = csv.writer(fh, lineterminator="\n")  # 建立 CSV 寫入器，只用 LF 換行
        wr.writerow(["question_id", "pred_rank"])  # 寫入表頭
        wr.writerows(zip(qids, fin))  # 寫入每題答案
    raw = f.read_bytes()  # 讀回剛寫出的提交檔內容
    md5 = hashlib.md5(raw).hexdigest()[:12]  # 計算 md5 前 12 碼
    print(f"{f.name} written (not copied to upload_next), md5 {md5}; rows {len(fin)}, LF only {b'\\r' not in raw}, "  # 回報檔案與格式檢查
        f"levels valid {set(fin) <= set(LEVELS)}")  # 訊息結尾：等級名稱是否合法
    if not passed:  # 演練時
        return  # 不把演練的檔寫進報告
    rep["file"] = {"name": f.name, "md5": md5, "differs_from_ct106": qids[fin != c106].tolist(),  # 檔案資訊寫入報告
        "public": int(((fin != c106) & pub).sum()), "private": int(((fin != c106) & ~pub).sum())}  # Public 與 Private 各有幾題不同
    out_json.write_text(json.dumps(rep, indent=1, default=float))  # 重寫報告


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
