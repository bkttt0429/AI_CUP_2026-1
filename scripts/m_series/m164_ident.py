#!/usr/bin/env python
"""Section 4M M164 (2026-11-15): identifier builder for the by-games identity networks - any matcher sources, centre sources,
the activity prior (design doc M161q / M163).

For every --tag NAME:var[,var...] (sources fused with the cached block; every member of each variant file is used):
  per source the standardised score of every query against every candidate, averaged over the members (m84_variant's rule).
  A variant file that holds `has` [members, 5, C] (a centre source: only some candidates have a vector) is standardised over
  the candidates WITH a vector, the others score 0 there (neutral): centres and prototypes are never mixed in one matrix;
  one weight per source, fitted on the held-out own games (ident_pool.fit_weights; a damped refit if Newton diverges);
  the activity prior: fused score + beta * log n_c (n_c = the candidate's number of training games), beta fitted by the
  n_c-weighted likelihood of the held-out own games (--prior fit), a given number, or 0;
  all queries fused -> results/r_variants/m127_<NAME>.npz (m127's layout), m84_<NAME>_eval.json (weights, beta, held-out
  readings), m84_<NAME>~m15_{val,test}.npz (m127_conf_family.quick_write).
Nothing is overwritten: a NAME whose files exist is refused.

  python -I scripts/m_series/m164_ident.py --tag SQ1:S7t --tag SQ2:P,S2y,S4ft,S4Lt,S7t --prior fit
"""
import argparse  # 解析命令列參數
import json  # 寫出評估報告
import sys  # 設定模組搜尋路徑
import time  # 計時
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算
import pandas as pd  # 讀取玩家折表

ROOT = Path.cwd()  # 以目前目錄為 repo 根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series"), str(Path.home() / "BK_AICUP_2026-2/src")]  # 讓 aicup 套件、實驗模組與玩家辨識競賽的套件可匯入
import ident_pool as ident_pool_mod  # noqa: E402  來源權重的擬合（fit_weights）
import m127_conf_family as m127  # noqa: E402  把握統計量與識別器檔的寫出
import m84_variant as m84  # noqa: E402  快取位置與既有的識別器名稱

CACHE, RV = m84.CACHE, m84.RV  # 查詢快取與結果資料夾
BANDS = [(0, 30), (30, 100), (100, 300), (300, 1000), (1000, 10 ** 9)]  # 依局數分帶，用於列數加權的 top-1


def fit_w(source_scores, truth, log, l2_penalty=1e-3):  # 擬合各來源的融合權重
    """ident_pool.fit_weights; when its undamped Newton diverges, a damped Newton on the same objective."""
    weights = ident_pool_mod.fit_weights(source_scores, truth, l2=l2_penalty)  # 先用 ident_pool 的牛頓法
    if np.isfinite(weights).all() and np.abs(weights).max() < 20:  # 沒有發散就直接採用
        return weights  # 回傳權重
    log(f"   fit_weights diverged (largest |w| {np.abs(weights).max():.1f}): damped refit")  # 回報發散，改用阻尼版重新擬合
    score_stack = np.stack(source_scores).astype(np.float32)  # 各來源分數疊成 [來源, 查詢, 候選人] 的陣列
    n_sources, n_queries, _ = score_stack.shape  # 來源數與查詢數
    query_rows = np.arange(n_queries)  # 查詢的列索引，用來取出真實玩家那一格
    weights = np.ones(n_sources)  # 權重從 1 開始

    def obj(trial_weights):  # 目標函式：負的平均對數概似加 L2 懲罰
        lg = np.einsum("j,jqc->qc", trial_weights, score_stack)  # 以權重加總各來源，得到融合分數
        lg -= lg.max(1, keepdims=True)  # 每列減去最大值，避免 exp 溢位
        P = np.exp(lg)  # softmax 的分子
        s = P.sum(1, keepdims=True)  # softmax 的分母（每個查詢的總和）
        return float(-(lg[query_rows, truth] - np.log(s[:, 0])).mean() + l2_penalty * (trial_weights ** 2).sum()), P / s  # 回傳目標值與機率
    current_loss, probs = obj(weights)  # 起點的目標值
    for _ in range(100):  # 最多 100 次阻尼牛頓迭代
        EZ = np.einsum("jqc,qc->jq", score_stack, probs)  # 各來源分數在目前機率下的期望值
        grad = (EZ - score_stack[:, query_rows, truth]).mean(1) + 2 * l2_penalty * weights  # 梯度＝期望分數減真實玩家的分數，再加 L2 項
        A = (score_stack * probs[None]).reshape(n_sources, -1)  # 以機率加權的各來源分數，攤平供算二階項
        Hm = (A @ score_stack.reshape(n_sources, -1).T) / n_queries - (EZ  # 黑塞矩陣＝分數的加權共變異加上 L2 項
            @ EZ.T) / n_queries + 2 * l2_penalty * np.eye(n_sources)  # 期望分數外積的後半，再加 L2 的對角項
        step = np.linalg.solve(Hm + 1e-6 * np.eye(n_sources), grad)  # 解出牛頓步（對角加微量以求穩定）
        t = 1.0  # 步長從 1 開始，交給回溯線搜尋縮小
        while t > 1e-4:  # 回溯線搜尋
            f1, P1 = obj(weights - t * step)  # 試走這一步
            if f1 <= current_loss:  # 目標沒有變差
                break  # 接受這個步長
            t /= 2  # 步長減半
        if t <= 1e-4 or abs(current_loss - f1) < 1e-9:  # 步長太小或已收斂
            break  # 停止迭代
        weights, current_loss, probs = weights - t * step, f1, P1  # 更新權重
    return weights  # 回傳權重


def main():  # 主流程：逐一建出 --tag 指定的識別器
    import torch  # 用 GPU（若有）計算標準化分數
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 建立參數解析器，說明取模組文件的第一行
    ap.add_argument("--tag", action="append", required=True)  # --tag：識別器組成（名稱:來源變體），可重複指定
    ap.add_argument("--prior", default="fit")  # --prior：活躍度先驗的 beta，fit 表示以留出局擬合
    ap.add_argument("--stat", default="m15")  # --stat：把握統計量，預設 m15
    ap.add_argument("--heldout-only", action="store_true")  # --heldout-only：只做留出局，不算全部查詢
    args = ap.parse_args()  # 解析命令列參數
    t0 = time.time()  # 記下開始時間，供計算經過秒數
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附上經過秒數的紀錄函式
    dev = "cuda" if torch.cuda.is_available() else "cpu"  # 有 GPU 就用 cuda，否則用 cpu
    q = np.load(CACHE / "queries.npz")  # 載入查詢表快取
    players, plab, excl, net = q["players"], q["plab"], q["excl"], q["net"]  # 候選玩家、其等級標籤、各查詢的排除對象與負責的網路
    n_val_queries, n_held_queries, n_test_queries = int(q["Q"]), int(q["H"]), int(q["T"])  # 驗證、留出局、測試三段查詢的筆數 n_val_queries、n_held_queries、n_test_queries
    n_candidates = len(players)  # 候選人數
    truth = q["held_truth"].astype(np.int64)  # 留出局的真實玩家（候選人索引）
    cand_n_games = pd.read_csv(ROOT / "splits/player_folds.csv",  # 從玩家折表取每位候選人的訓練局數 n_c，依候選人順序排列
        dtype=str).set_index("player_id").n_games.astype(float).reindex(players.astype(str)).to_numpy()  # 以玩家編號取局數並對齊候選人順序
    assert np.isfinite(cand_n_games).all() and (cand_n_games >= 1).all()  # 確認每位候選人都查得到局數且至少 1 局
    logn = np.log(cand_n_games)  # log n_c，活躍度先驗用
    ln_t = torch.as_tensor(logn, device=dev, dtype=torch.float32)  # log n_c 放上裝置，供融合分數加上先驗
    band = np.array([next(k for k, (lo, hi) in enumerate(BANDS) if lo <= n < hi) for n in cand_n_games[truth]])  # 每個留出局依真實玩家的局數歸入局數帶
    share = (np.array([cand_n_games[(cand_n_games >= lo) & (cand_n_games < hi)].sum() for lo, hi in BANDS])  # 各局數帶占全部訓練局數的比例
        / cand_n_games.sum())  # 除以全部候選人的訓練局數
    row_weights = share[band] / np.bincount(band, minlength=len(BANDS))[band]  # 列數加權：各帶的占比平均分給帶內的留出局
    row_weights /= row_weights.sum()  # 列數加權的權重歸一化成總和 1
    game_count_weights = cand_n_games[truth] / cand_n_games[truth].sum()  # n_c 加權：留出局的權重與真實玩家的局數成正比
    held_rows = np.arange(2 * n_val_queries, 2 * n_val_queries + n_held_queries)  # 留出本人局的查詢列（排在驗證兩側之後）
    held_block = np.load(CACHE / "block_held.npy")  # 留出本人局的區塊分數
    assert (excl[held_rows] < 0).all()  # 確認留出局查詢沒有排除對象
    blk = idx = None  # 全部查詢的區塊分數與查詢列，用到時才載入
    for spec in args.tag:  # 每個要建的識別器
        name, vars_ = spec.split(":")  # 把 --tag 拆成識別器名稱與來源字串
        vars_ = vars_.split(",")  # 來源變體以逗號分開成清單
        assert name not in m84.TAGS and name not in m84.MULTI, f"{name} is an existing tag"  # 名稱不可與既有的識別器名稱重複
        assert args.heldout_only or not ((RV / f"m127_{name}.npz").exists()  # 結果已存在就拒絕，絕不覆寫
            or (RV / f"m84_{name}_eval.json").exists()), f"{name}: results exist already, nothing overwritten"  # 或評估檔已存在；不符時的錯誤訊息
        src = []  # 各來源的原型、查詢向量與中心遮罩
        for v in vars_:  # 每個來源變體檔
            V = np.load(CACHE / f"var_{v}.npz")  # 載入這個來源變體的快取檔
            src.append((torch.as_tensor(V["protos"], device=dev), V["qvec"],  # 原型放上裝置，查詢向量留在 CPU；含 has 的是中心來源
                    torch.as_tensor(V["has"], device=dev) if "has" in V.files else None))  # 有 has 時也放上裝置，否則為 None
        n_src = len(src) + 1  # 來源數，含區塊分數這一個
        log(f"== identifier {name}: block + " + " + ".join(  # 回報識別器的組成、各來源成員數與使用的裝置
                f"{v} ({s[0].shape[0]} member(s){', centre source' if s[2] is not None else ''})"  # 各來源的名稱、成員數與是否為中心來源
                for v, s in zip(vars_, src)) + f"; device {dev}")  # 走遍各來源，最後接上裝置名稱

        def zs(ids):  # 一批查詢對每位候選人的各來源標準化分數
            ex = torch.as_tensor(excl[ids], device=dev)  # 這批查詢各自要排除的候選人（-1 表示不排除）
            valid = torch.ones(len(ids), n_candidates, device=dev, dtype=torch.bool)  # 有效候選人遮罩，先全部設為有效
            r = torch.nonzero(ex >= 0)[:, 0]  # 有排除對象的查詢列
            valid[r, ex[r]] = False  # 排除查詢本人，不讓本人當候選人
            nj = torch.as_tensor(net[ids], device=dev).long()  # 記下各查詢由哪個網路負責
            out = []  # 收集各來源的標準化分數
            for protos, qvec, has in src:  # 每個來源
                source_score = torch.zeros(len(ids), n_candidates, device=dev)  # 這個來源的成員平均分數
                for m in range(protos.shape[0]):  # 每個成員
                    similarity = torch.zeros(len(ids), n_candidates, device=dev)  # 這個成員的相似度矩陣，先填 0
                    qv = torch.as_tensor(qvec[m, ids].astype(np.float32), device=dev)  # 這個成員對這批查詢的查詢向量，放上裝置
                    comparable = valid.clone() if has is not None else valid  # 可比較的候選人；中心來源另存一份以便再縮小
                    for j in range(5):  # 五個交叉擬合網路（1-4 與全體）
                        s = nj == j  # 由網路 j 負責的查詢
                        if s.any():  # 有這類查詢時
                            similarity[s] = qv[s] @ protos[m, j].T  # 對網路 j 原型的相似度
                            if has is not None:  # 中心來源
                                comparable[s] &= has[m, j][None]  # 只在有中心的候選人上比較
                    cnt = comparable.sum(1, keepdim=True).clamp(min=1)  # 每個查詢可比較的候選人數（至少 1）
                    mu = (similarity * comparable).sum(1, keepdim=True) / cnt  # 在可比較的候選人上求相似度的平均
                    zz = (similarity - mu) / (((similarity - mu) ** 2 * comparable).sum(1, keepdim=True)  # 減平均、除以標準差，得到標準化分數
                        / cnt).sqrt().clamp(min=1e-12)  # 除以可比較人數後開根號，並設下限避免除以 0
                    source_score += torch.where(comparable, zz, torch.zeros_like(zz)) if has is not None else zz  # 中心來源裡沒有中心的候選人記 0（中性）
                out.append(source_score / protos.shape[0])  # 成員平均
            return out, valid  # 回傳各來源分數與有效遮罩
        # ---------------------------------------------------------------- 在留出本人局上擬合權重與先驗
        held_scores = [x.cpu().numpy() for x in zs(held_rows)[0]]  # 留出局的各來源標準化分數，轉回 numpy
        weights = fit_w([held_block.astype(np.float32), *held_scores], truth, log)  # 以區塊分數加各來源，在留出局上擬合融合權重
        held_fused = weights[0] * held_block.astype(np.float32) + sum(weights[k + 1] * held_scores[k]  # 留出局的融合分數＝區塊分數與各來源分數的加權和
            for k in range(len(held_scores)))  # 走遍各來源的留出局分數
        rnk = lambda F: (F > F[np.arange(n_held_queries), truth][:, None]).sum(1)  # noqa: E731  真實玩家的名次函式（0 表示第一名）
        acc = {}  # 各來源與融合後的準度紀錄
        for reading_name, F in [(f"source{k} ({vars_[k]}) alone", held_scores[k])  # 各來源單獨與融合後
                for k in range(len(held_scores))] + [("fused", held_fused)]:  # 走遍各來源，最後加上融合分數
            true_rank = rnk(F)  # 真實玩家在這組分數中的名次
            acc[reading_name] = {"top1": float((true_rank == 0).mean()), "top5": float((true_rank < 5).mean()),  # top-1／5／20 與列數加權、n_c 加權兩種 top-1
                "top20": float((true_rank < 20).mean()), "top1_rows": float((row_weights * (true_rank == 0)).sum()),  # top-20 與列數加權的 top-1
                "top1_nc": float((game_count_weights * (true_rank == 0)).sum())}  # n_c 加權的 top-1
        Ft = torch.as_tensor(held_fused, device=dev, dtype=torch.float32)  # 留出局的融合分數放上裝置
        tr = torch.as_tensor(truth, device=dev)  # 真實玩家索引放上裝置
        wt = torch.as_tensor(game_count_weights, device=dev, dtype=torch.float32)  # n_c 權重放上裝置
        lls = {}  # 各 beta 的對數概似紀錄
        for beta in np.arange(0.0, 2.01, 0.05):  # 先驗強度 beta 的格點
            lls[round(float(beta), 2)] = float((wt  # n_c 加權的對數概似
                    * torch.log_softmax(Ft + float(beta) * ln_t[None],  # 融合分數加 beta 乘 log n_c 後取 log-softmax
                        dim=1)[torch.arange(n_held_queries, device=dev), tr]).sum())  # 取真實玩家那一欄，加權後加總
        beta = max(lls, key=lls.get) if args.prior == "fit" else float(args.prior)  # 取概似最高的 beta，--prior 給數值時用給定值
        true_rank = rnk(held_fused + beta * logn[None].astype(np.float32))  # 加上 beta x log n_c 先驗後真實玩家的名次
        acc["fused with the prior"] = {"top1": float((true_rank == 0).mean()), "top5": float((true_rank < 5).mean()),  # 記下加上先驗後的 top-1／5／20 與兩種加權 top-1
            "top20": float((true_rank < 20).mean()), "top1_rows": float((row_weights * (true_rank == 0)).sum()),  # top-20 與列數加權的 top-1
            "top1_nc": float((game_count_weights * (true_rank == 0)).sum())}  # n_c 加權的 top-1
        log(f"   weights block {weights[0]:.2f}, "  # 回報權重與 beta
            + ", ".join(f"{vars_[k]} {weights[k + 1]:.2f}" for k in range(len(held_scores))) + f"; beta {beta:.2f} "  # 各來源的權重與採用的 beta
            f"({'fitted' if args.prior == 'fit' else 'given'}; likelihood-best {max(lls, key=lls.get):.2f})")  # beta 是擬合或給定，以及概似最佳的 beta
        for reading_name, x in acc.items():  # 各讀數
            log(f"   held-out own games, {reading_name}: top-1 / top-5 / top-20 {x['top1']:.3f} / {x['top5']:.3f} / "  # 回報留出局的準度
                f"{x['top20']:.3f}; weighted by rows {x['top1_rows']:.3f}, by n_c {x['top1_nc']:.3f}")  # top-20 與列數、n_c 兩種加權的 top-1
        rep = {"sources": vars_, "weights": weights.tolist(), "beta": beta, "beta_loglik": lls, "heldout": acc}  # 評估報告
        if args.heldout_only:  # 只做留出局時
            continue  # 不算全部查詢
        # ---------------------------------------------------------------- 全部查詢
        if blk is None:  # 區塊分數只載入一次
            idx = np.concatenate([np.load(CACHE / f"idx_{k}of4.npy") for k in range(4)])  # 串接四個分片的查詢列編號
            order = np.argsort(idx)  # 查詢列由小到大的排序順序
            idx = idx[order]  # 查詢列編號排成遞增
            blk = np.concatenate([np.load(CACHE / f"block_{k}of4.npy") for k in range(4)])[order]  # 四個分片的區塊分數串接後照同樣順序排列
            log(f"   blocks loaded ({len(idx)} queries)")  # 回報區塊分數已載入與查詢數

        def run(ids, block):  # 對一組查詢做融合，留下前 20 名與各來源的讀數
            n = len(ids)  # 這組查詢的筆數
            top_scores = np.zeros((n, 20), np.float32)  # 每個查詢前 20 名的融合分數
            first_cand = np.zeros(n, np.int64)  # 每個查詢的第一名候選人
            source_ranks = np.zeros((n, n_src), np.uint8)  # 第一名候選人在各來源中的名次（uint8，上限 255）
            source_margins = np.zeros((n, n_src), np.float32)  # 第一名在各來源中領先其他人的邊際
            for batch_start in range(0, n, 2048):  # 每批 2048 個查詢
                z, valid = zs(ids[batch_start:batch_start + 2048])  # 這批 2048 個查詢的各來源標準化分數與有效遮罩
                parts = [torch.as_tensor(block[batch_start:batch_start + 2048].astype(np.float32), device=dev), *z]  # 區塊分數放上裝置並排在各來源之前
                F = (sum(float(weights[k]) * parts[k] for k in range(n_src)) + beta * ln_t[None]).masked_fill(~valid,  # 融合分數＝加權和加上 beta x log n_c，無效候選人設為負無限
                    -float("inf"))  # 填入的值：負無限
                top = F.topk(20, dim=1)  # 取融合分數的前 20 名
                top_scores[batch_start:batch_start + 2048] = top.values.cpu().numpy()  # 存下前 20 名的融合分數
                t1 = top.indices[:, :1]  # 第一名候選人的索引（保留欄維度供 gather 用）
                first_cand[batch_start:batch_start + 2048] = t1[:, 0].cpu().numpy()  # 存下第一名候選人
                for k in range(n_src):  # 每個來源
                    Sk = parts[k].masked_fill(~valid, -float("inf"))  # 這個來源的分數，無效候選人設為負無限
                    own = Sk.gather(1, t1)  # 第一名候選人在這個來源中的分數
                    source_ranks[batch_start:batch_start + 2048,  # 第一名候選人在這個來源中的名次＝分數比他高的人數
                        k] = (Sk > own).sum(1).clamp(max=255).cpu().numpy().astype(np.uint8)  # 第 k 個來源：比他高的人數，上限 255
                    rest = Sk.scatter(1, t1, -float("inf"))  # 把第一名候選人遮掉，只剩其他人的分數
                    source_margins[batch_start:batch_start + 2048, k] = (own[:, 0] - rest.max(1).values).cpu().numpy()  # 第一名在這個來源中領先其他人最高分的邊際
            return top_scores, first_cand, source_ranks, source_margins  # 回傳
        TV, best_cand, SR, SG = run(idx, blk)  # 全部查詢跑一次融合
        HV, hbest, HR, HG = run(held_rows, held_block)  # 留出局也跑一次融合
        hit = hbest == truth  # 留出局的第一名候選人是否就是真實玩家
        np.savez_compressed(RV / f"m127_{name}.npz", TV=TV, best=best_cand, lab=plab[best_cand],  # 寫出 m127 格式的融合結果
            SR=SR, SG=SG, HV=HV, hit=hit, HR=HR, HG=HG, held_truth=truth, beta=beta)  # 各來源的名次與邊際、留出局的結果、真值與 beta
        o, t_, to, tt = slice(0, n_val_queries), slice(n_val_queries, 2 * n_val_queries), slice(2 * n_val_queries,  # 驗證對手側、驗證本人側、測試對手側、測試本人側的範圍
            2 * n_val_queries + n_test_queries), slice(2 * n_val_queries + n_test_queries,  # 測試對手側的終點與測試本人側的起點
            2 * n_val_queries + 2 * n_test_queries)  # 測試本人側的終點
        st = m127.simple_stats(TV)[args.stat]  # 由前 20 名分數算出把握統計量（預設 m15）
        for reading_name, sl, null in (("validation opponent side", o, t_), ("test opponent side", to, tt)):  # 對手側對照本人側（零分布）
            ex = {qq: float((st[sl] > np.quantile(st[null], qq)).mean() - (1 - qq)) for qq in (0.90, 0.98, 0.995)}  # 超過本人側 q90／q98／q99.5 分位數的超額比例
            grid = np.quantile(st[null], np.linspace(0.5, 0.999, 500))  # 本人側統計量 0.5 到 0.999 分位的 500 個門檻
            sup = float(max((st[sl] > t).mean() - (st[null] > t).mean() for t in grid))  # 各門檻下的最大超額（不看標籤的認出比例下界）
            rep[reading_name] = {"excess": {str(k): v for k, v in ex.items()}, "largest_excess": sup,  # 存入報告
                "median_games_of_first": float(np.median(cand_n_games[best_cand[sl]]))}  # 第一名候選人訓練局數的中位數
            log(f"   {reading_name}: excess above the own-side q90 / q98 / q99.5 "  # 回報超額與第一名候選人的局數中位數
                + " / ".join(f"{ex[k]:+.3f}" for k in ex) + f", largest {sup:.3f}; median games of the first candidate "  # 三個分位的超額、最大超額與中位數的標題
                f"{np.median(cand_n_games[best_cand[sl]]):.0f}")  # 第一名候選人訓練局數的中位數
        (RV / f"m84_{name}_eval.json").write_text(json.dumps(rep, indent=1))  # 寫出評估報告 m84_<NAME>_eval.json
        m127.quick_write([name], args.stat)  # 寫出 m84_<NAME>~m15 的驗證／測試識別器檔
        log(f"   identifier {name} written (held-out first candidate right {float(hit.mean()):.3f})")  # 回報識別器已寫出與留出局第一名的正確率


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
