#!/usr/bin/env python
"""Section 4M M127 (2026-11-14): a wider family of "was the opponent recognised" statistics, chosen without labels.

M125: replacing first-minus-second by first-minus-mean(2..5) of the fused score raises the label-free share of recognised
opponents from 0.204 to 0.226 on the production identifier; M126: alone that is worth about +0.002 at recipe level (below the
adoption threshold on one seed set). Here the same fused score vector is read in more ways:
  m1k     F1 - mean(F2 .. Fk), k = 3, 4, 5, 7, 10, 20          z10, z20   (F1 - mean(F2..Fk)) / sd(F2..Fk)
  lr      a logistic model of "the first candidate is the true player", fitted on the held-out own games only (their first
          candidate is right or wrong; never on the opponent-side or impostor queries, so it cannot learn the two query
          types apart), on: m12, m15, m110, m120, z20, F2 - F3, and per source (block, matcher, sequence nets) the margin of
          the fused first candidate inside that source and whether the source ranks it first.
  --stage fuse --tags ...     one GPU pass per identifier: top-20 fused values, the first candidate, the per-source read-outs,
                              for the validation / test queries and the held-out own games -> results/r_variants/m127_<tag>.npz
  --stage report --tags ...   per tag and statistic: the label-free share (m120_diag_mass.py's definition), the reading quality
                              of the top bands, anchors against m12 and against m15 (report only); --write STAT writes
                              m84_<tag>~<STAT>_{val,test}.npz for the bundle / m121 path.
"""
import argparse  # 解析命令列參數
import json  # 讀取融合權重、寫出報告
import sys  # 調整模組搜尋路徑
import time  # 計時
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series"), str(Path.home() / "BK_AICUP_2026-2/src")]  # 本專案 src、實驗模組與競賽一儲存庫的 src
import m84_variant as m84  # noqa: E402  匯入前須先設定 sys.path；配對器變體、快取位置與錨點評分（M84）
from aicup.qeval import SIZES, balanced_mean_over_n, paired_diff  # noqa: E402  類別平衡分數與成對比較

CACHE, RV, s2 = m84.CACHE, m84.RV, m84.s2  # 配對器快取、結果資料夾、M71 第 2 步的分帶校準
K_VALUES = (3, 4, 5, 7, 10, 20)  # m1k 統計量的 k 值


def fuse(tag):  # 一個識別器的融合分數讀出（--stage fuse，需 GPU）
    import torch  # 只有這個階段需要 torch
    start_time = time.time()  # 計時起點
    dev = "cuda"  # 融合在 GPU 上進行
    queries = np.load(CACHE / "queries.npz")  # 讀入查詢檔
    players, plab, excl, net = queries["players"], queries["plab"], queries["excl"], queries["net"]  # 候選人、標籤、每個查詢要排除的玩家與負責的網路
    n_val_queries, n_heldout = int(queries["Q"]), int(queries["H"])  # 驗證查詢數與留出本人對局數
    n_candidates = len(players)  # 候選人數
    src = []  # 此識別器各向量來源的（原型, 查詢向量）
    for var, members in m84.MULTI[tag]:  # 此識別器的各個向量來源
        V = np.load(CACHE / f"var_{var}.npz")  # 讀入此來源的向量檔
        members = [m_ for m_ in members if m_ < len(V["protos"])]  # 只留向量檔中實際存在的成員
        src.append((torch.as_tensor(V["protos"][members], device=dev), V["qvec"][members]))  # 原型放到 GPU，查詢向量留在 CPU
    fusion_weights = np.array(json.loads((RV / f"m84_{tag}_eval.json").read_text())["weights"])  # 評估時擬合的融合權重
    n_src = len(src) + 1  # 來源數含五成分區塊

    def zs(ids):  # 一批查詢在各向量來源上的標準化相似度
        return m84.source_scores(ids, n_candidates, dev, excl, net, src)  # 本體在 m84_variant.py 的 source_scores（重複函式合併後的共用版本）

    def run(ids, block):  # 融合並讀出前 20 名與各來源的讀數
        n = len(ids)  # 這次要讀出的查詢數
        top_values = np.zeros((n, 20), np.float32)  # 融合分數的前 20 名
        best_candidate = np.zeros(n, np.int64)  # 融合第一名的候選人
        source_ranks = np.zeros((n, n_src), np.uint8)  # 各來源對融合第一名的名次
        source_gaps = np.zeros((n, n_src), np.float32)  # 各來源中融合第一名與其餘最佳者的差距
        for batch_start in range(0, n, 2048):  # 每批 2048 個查詢
            z, valid = zs(ids[batch_start:batch_start + 2048])  # 這批查詢在各向量來源的標準化相似度與有效候選人遮罩
            parts = [torch.as_tensor(block[batch_start:batch_start + 2048].astype(np.float32), device=dev), *z]  # 五成分區塊分數放到 GPU，與各來源並列
            F = sum(fusion_weights[k] * parts[k] for k in range(n_src))  # 五成分區塊與各來源加權融合
            F = F.masked_fill(~valid, -float("inf"))  # 排除無效候選人
            top = F.topk(20, dim=1)  # 取融合分數的前 20 名
            top_values[batch_start:batch_start + 2048] = top.values.cpu().numpy()  # 存下前 20 名的分數
            t1 = top.indices[:, :1]  # 融合第一名的候選人索引（保留直行供各來源查表）
            best_candidate[batch_start:batch_start + 2048] = t1[:, 0].cpu().numpy()  # 存下融合第一名
            for k in range(n_src):  # 逐一來源
                Sk = parts[k].masked_fill(~valid, -float("inf"))  # 此來源的分數，同樣排除無效候選人
                own = Sk.gather(1, t1)  # 融合第一名在此來源的分數
                source_ranks[batch_start:batch_start + 2048,  # 融合第一名在此來源的名次（0 = 也排第一）
                    k] = (Sk > own).sum(1).clamp(max=255).cpu().numpy().astype(np.uint8)  # 分數高於融合第一名的人數，上限 255 存成 uint8
                rest = Sk.scatter(1, t1, -float("inf"))  # 遮掉融合第一名，只留其餘候選人
                source_gaps[batch_start:batch_start + 2048, k] = (own[:, 0] - rest.max(1).values).cpu().numpy()  # 融合第一名在此來源與其餘最佳者的差距
        return top_values, best_candidate, source_ranks, source_gaps  # 回傳四種讀出
    idx = np.concatenate([np.load(CACHE / f"idx_{k}of4.npy") for k in range(4)])  # 讀入四個分片的查詢編號
    blk = np.concatenate([np.load(CACHE / f"block_{k}of4.npy") for k in range(4)])  # 讀入四個分片的五成分區塊分數
    order = np.argsort(idx)  # 依查詢編號排序的順序
    idx = idx[order]  # 查詢編號排成遞增
    TV, b, SR, SG = run(idx, blk[order])  # 驗證與測試查詢的讀出
    del blk  # 釋放區塊分數的記憶體
    o = slice(0, n_val_queries)  # 驗證對手側查詢的範圍
    ref = dict(np.load(RV / f"m84_{tag}_val.npz"))  # 已存的識別器驗證輸出
    assert np.array_equal(plab[b[o]], ref["f_opp_lab"]) and np.allclose((TV[:, 0] - TV[:, 1])[o],  # 核對：必須重現已存識別器的標籤與 m12 邊際
        ref["f_opp_m"], atol=1e-3), "the fused pass does not reproduce the stored identifier"  # 邊際容許 1e-3 的誤差；附上失敗訊息
    hq = np.arange(2 * n_val_queries, 2 * n_val_queries + n_heldout)  # 留出本人對局的查詢編號
    HV, hb, HR, HG = run(hq, np.load(CACHE / "block_held.npy"))  # 留出本人對局的讀出
    hit = hb == queries["held_truth"]  # 留出局的第一名是否為正解玩家
    np.savez_compressed(RV / f"m127_{tag}.npz", TV=TV, best=b, lab=plab[b], SR=SR,  # 寫出 m127_<tag>.npz
        SG=SG, HV=HV, hit=hit, HR=HR, HG=HG, held_truth=queries["held_truth"])  # 來源差距、留出局的各項讀出與留出真值
    print(f"tag {tag}: fused ({n_src} sources), stored identifier reproduced; held-out first candidate right "  # 回報核對結果與留出正確率
        f"{float(hit.mean()):.3f} ({time.time() - start_time:.0f} s)", flush=True)  # 訊息後半：留出正確率與經過秒數；立即輸出


def simple_stats(top_values):  # 由前 20 名分數算出各種把握統計量
    out = {"m12": top_values[:, 0] - top_values[:, 1]}  # 第一名減第二名
    for k in K_VALUES:  # 各個 k
        out[f"m1{k}"] = top_values[:, 0] - top_values[:, 1:k].mean(1)  # 第一名減第 2 到第 k 名的平均
    for k in (10, 20):  # 標準化版本
        out[f"z{k}"] = (top_values[:, 0] - top_values[:, 1:k].mean(1)) / np.maximum(top_values[:, 1:k].std(1), 1e-6)  # 再除以第 2 到第 k 名的標準差
    return out  # 回傳 {統計量名稱: 陣列}


def features(top_values, source_ranks, source_gaps):  # 邏輯迴歸 lr 的特徵
    s = simple_stats(top_values)  # 先算簡單統計量
    return np.column_stack([s["m12"], s["m15"], s["m110"], s["m120"], s["z20"], top_values[:, 1] - top_values[:, 2],  # 統計量、第二名減第三名、各來源的差距與是否也排第一
            np.clip(source_gaps, -8, 8), (source_ranks == 0).astype(np.float32)]).astype(np.float64)  # 來源差距截到正負 8，以及來源是否也排第一


def fit_logistic(X, y, l2_penalty=1.0, iters=200):  # 以牛頓法擬合 L2 正則化的邏輯迴歸
    feature_mean, feature_std = X.mean(0), X.std(0) + 1e-9  # 特徵的平均與標準差
    Z = np.column_stack([(X - feature_mean) / feature_std, np.ones(len(X))])  # 標準化特徵並加上截距欄
    coefs = np.zeros(Z.shape[1])  # 係數從 0 開始
    R = l2_penalty * np.eye(Z.shape[1])  # L2 正則化矩陣
    R[-1, -1] = 0  # 截距不做正則化
    for _ in range(iters):  # 牛頓法迭代
        p = 1 / (1 + np.exp(-Z @ coefs))  # 目前係數下的預測機率
        g = Z.T @ (p - y) + R @ coefs  # 含正則項的梯度
        Hm = (Z * (p * (1 - p))[:, None]).T @ Z + R  # 海森矩陣
        step = np.linalg.solve(Hm, g)  # 解出牛頓步
        coefs -= step  # 以牛頓步更新係數
        if np.abs(step).max() < 1e-8:  # 已收斂
            break  # 提早結束
    return lambda Xn: np.column_stack([(Xn - feature_mean) / feature_std, np.ones(len(Xn))]) @ coefs  # 回傳計算 logit 的函式


def auc(scores, y):  # 以名次計算 AUC
    o = np.argsort(scores)  # 分數由小到大的排序
    r = np.empty(len(scores))  # 名次陣列
    r[o] = np.arange(1, len(scores) + 1)  # 填入各分數的名次（從 1 起）
    n1 = y.sum()  # 正例數
    n0 = len(y) - n1  # 負例數
    return float((r[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))  # Mann-Whitney 統計量換算成 AUC


def quick_write(tags, stat):  # 不做比較，直接寫出識別器檔（--stage write）
    """Identifier files m84_<tag>~<stat>_{val,test}.npz for a simple statistic, without the comparisons."""
    q = np.load(CACHE / "queries.npz")  # 讀入查詢檔
    Q, T = int(q["Q"]), int(q["T"])  # 驗證查詢數與測試查詢數
    players = q["players"]  # 候選人的玩家 id
    o, t_, to, tt = slice(0, Q), slice(Q, 2 * Q), slice(2 * Q, 2 * Q + T), slice(2 * Q + T, 2 * Q + 2 * T)  # 讀出列的四段：驗證對手側、驗證目標方（當冒充者）、測試對手側、測試目標方
    d82 = dict(np.load(RV / "m82_val.npz"))  # M82 的驗證端檔
    t82 = dict(np.load(RV / "m82_test.npz"))  # M82 的測試端檔
    base = {x: d82[x] for x in ("key", "pid", "fold", "y", "hd", "target_black")}  # 沿用 M82 檔的查詢資訊欄位
    for tag in tags:  # 逐一識別器
        z = dict(np.load(RV / f"m127_{tag}.npz"))  # 此識別器的融合讀出
        st = simple_stats(z["TV"])  # 由前 20 名分數算出的統計量
        np.savez_compressed(RV / f"m84_{tag}~{stat}_val.npz", **base, f_opp_lab=z["lab"][o],  # 驗證端識別器檔：以統計量 stat 當邊際
            f_opp_m=st[stat][o], f_opp_best=players[z["best"][o]], f_imp_lab=z["lab"][t_], f_imp_m=st[stat][t_])  # 對手側邊際、最佳候選人與冒充者的標籤、邊際
        np.savez_compressed(RV / f"m84_{tag}~{stat}_test.npz", qid=t82["qid"], hd=t82["hd"],  # 測試端識別器檔
            target_black=t82["target_black"], f_opp_lab=z["lab"][to], f_opp_m=st[stat][to],  # 目標是否執黑、對手側的標籤與邊際
            f_opp_best=players[z["best"][to]], f_tgt_lab=z["lab"][tt], f_tgt_m=st[stat][tt])  # 對手側最佳候選人與目標方的標籤、邊際
        print(f"identifier files m84_{tag}~{stat}_{{val,test}}.npz written", flush=True)  # 回報寫出的檔案


def report(tags, write):  # 比較各統計量（--stage report），可選擇寫出其中一個
    q = np.load(CACHE / "queries.npz")  # 讀入查詢檔
    n_val_queries, T = int(q["Q"]), int(q["T"])  # 驗證查詢數與測試查詢數
    players = q["players"]  # 候選人的玩家 id
    val_opp_rows, val_imp_rows, test_opp_rows, test_tgt_rows = slice(0, n_val_queries), slice(n_val_queries,  # 讀出列的四段：驗證對手側、驗證目標方（當冒充者）、測試對手側、測試目標方
        2 * n_val_queries), slice(2 * n_val_queries,  # 驗證目標方的終點與測試對手側的起點
        2 * n_val_queries + T), slice(2 * n_val_queries + T, 2 * n_val_queries + 2 * T)  # 測試對手側的終點與測試目標方的範圍
    d82 = dict(np.load(RV / "m82_val.npz"))  # M82 的驗證端檔
    t82 = dict(np.load(RV / "m82_test.npz"))  # M82 的測試端檔（寫測試端識別器檔時取其欄位）
    base = {k: d82[k] for k in ("key", "pid", "fold", "y", "hd", "target_black")}  # M82 的查詢資訊欄位
    nominal = np.diff(np.concatenate([[0.0], s2.QS, [1.0]]))  # 各帶的名目占比
    out = {}  # 報告內容，以識別器標籤為鍵
    for tag in tags:  # 逐一識別器
        fused_readout = dict(np.load(RV / f"m127_{tag}.npz"))  # 此識別器的融合讀出
        query_stats = simple_stats(fused_readout["TV"])  # 查詢的統計量
        held_stats = simple_stats(fused_readout["HV"])  # 留出局的統計量
        held_hit = fused_readout["hit"].astype(float)  # 留出局第一名是否正確（邏輯迴歸的目標）
        out[tag] = {}  # 此識別器的報告
        Xh = features(fused_readout["HV"], fused_readout["HR"], fused_readout["HG"])  # 留出局的特徵
        half = np.array([int(str(players[t])[:8], 16) % 2 for t in fused_readout["held_truth"]])  # 依正解玩家的 id 分成兩半
        cv = np.zeros(len(held_hit))  # 留出局的交叉擬合分數，先填 0
        for h in (0, 1):  # 交叉擬合
            cv[half == h] = fit_logistic(Xh[half != h], held_hit[half != h])(Xh[half == h])  # 一半擬合、另一半評分
        query_stats["lr"] = fit_logistic(Xh, held_hit)(  # 查詢用全部留出局擬合的模型評分
            features(fused_readout["TV"], fused_readout["SR"], fused_readout["SG"])).astype(np.float32)  # 以查詢的讀出組成特徵，結果轉 float32
        held_stats["lr"] = cv  # 留出局用交叉擬合的分數
        print(f"\n=== {tag}: held-out own games, AUC of 'first candidate is right': "  # 各統計量在留出局上的 AUC
            + "  ".join(f"{k} {auc(v, held_hit):.4f}" for k, v in held_stats.items()))  # 各統計量對留出命中的 AUC
        print("  statistic: share of recognised opponents (all / even / HD1-B / HD1-W), top bands same / within one, "  # 表頭
            "anchors vs m12 and vs m15 (seeds 0-2 | 6-8)")  # 表頭後半：對 m12、m15 的比較（兩組種子）
        anchor_scores = {}  # 各統計量與種子組的錨點分數
        for stat in ("m12", "m15", *[x for x in query_stats if x not in ("m12", "m15")]):  # 先算兩個參考統計量，再算其他
            identifier = {**base, "opp_lab": fused_readout["lab"][val_opp_rows],  # 以統計量 stat 當邊際組出識別器
                "opp_m": query_stats[stat][val_opp_rows], "imp_m": query_stats[stat][val_imp_rows],  # 對手側與冒充者的邊際取該統計量
                "imp_lab": fused_readout["lab"][val_imp_rows]}  # 冒充者的標籤
            ones = np.ones(n_val_queries, bool)  # 全部驗證查詢都用來擬合
            edges, cal, band, g = s2.fit(identifier, ones)  # 擬合分帶：帶界、校準表、各查詢的帶與分組
            mass = {j: float(np.maximum(cal[j]["share"] - nominal, 0).sum()) for j in (0, 1, 2)}  # 各分組不需標籤的認出占比（同 m120_diag_mass.py）
            wg = np.array([(g == j).sum() for j in (0, 1, 2)], float)  # 各分組的查詢數
            wg /= wg.sum()  # 換成各分組的占比，當加權平均的權重
            top = (g == 0) & (band >= 5)  # HD0 組中最高幾帶的查詢
            dd = (identifier["opp_lab"] - identifier["y"])[top]  # 最高幾帶的標籤差（對手標籤減真值）
            row = {"mass": float(sum(wg[j] * mass[j] for j in (0, 1, 2))), "mass_by_group": mass,  # 此統計量的各項數字
                "top_same": float((dd == 0).mean()), "top_within1": float((np.abs(dd) <= 1).mean()),  # 最高帶中同級與差一級以內的比例
                "heldout_auc": auc(held_stats[stat], held_hit), "vs": {}}  # 留出局 AUC 與待填的比較
            line = f"  {stat:5s} {row['mass']:.4f} / {mass[0]:.4f} / {mass[1]:.4f} / {mass[2]:.4f}   {row['top_same']:.3f} / {row['top_within1']:.3f}  "  # 輸出列的前半
            for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
                anchor_scores[(stat, seeds)] = m84.anchors(identifier, seeds)  # 加入此識別器錨點證據後的各折分數
            for ref in ("m12", "m15"):  # 對兩個參考統計量比較
                if stat == ref or (ref == "m15" and stat == "m12"):  # 不和自己比，m12 也不和 m15 比
                    continue  # 略過
                for seeds in ((0, 1, 2), (6, 7, 8)):  # 兩組種子
                    a, c = anchor_scores[(stat, seeds)], anchor_scores[(ref, seeds)]  # 此統計量與參考統計量兩邊的各折結果
                    yy, n, pid = (np.concatenate([x[j] for x in a]) for j in (2, 3, 4))  # 合併各折的標籤、局數與玩家 id
                    d = paired_diff(np.concatenate([x[0] for x in a]),  # 成對差與信賴區間
                        np.concatenate([x[0] for x in c]), yy, pid, n, sizes=SIZES, n=2000)  # 對照組分數、標籤、玩家、局數與 2000 次 bootstrap
                    pf = [float(balanced_mean_over_n(u[0], u[2], u[3], sizes=SIZES)  # 各折的類別平衡分數差
                            - balanced_mean_over_n(v_[0], v_[2], v_[3], sizes=SIZES)) for u, v_ in zip(a, c)]  # 減去對照組在同一折的分數；逐折配對
                    row["vs"][f"{ref}|{seeds[0]}"] = {**d, "per_fold": pf}  # 記錄比較結果
                line += f" vs {ref}: " + " | ".join(f"{row['vs'][f'{ref}|{s_}']['diff']:+.4f} "  # 接上兩組種子的差、區間與正的折數
                    f"[{row['vs'][f'{ref}|{s_}']['ci95'][0]:+.4f}, {row['vs'][f'{ref}|{s_}']['ci95'][1]:+.4f}] ({sum(e > 0 for e in row['vs'][f'{ref}|{s_}']['per_fold'])}/4)"  # 信賴區間與四折中為正的折數
                    for s_ in (0, 6))  # 走過種子組 0 與 6
            out[tag][stat] = row  # 此統計量的數字存入報告
            print(line, flush=True)  # 印出此統計量的輸出列
            if write and stat == write:  # 要求寫出這個統計量時
                np.savez_compressed(RV / f"m84_{tag}~{stat}_val.npz", **base,  # 驗證端識別器檔
                    f_opp_lab=fused_readout["lab"][val_opp_rows], f_opp_m=query_stats[stat][val_opp_rows],  # 對手側的標籤與邊際
                    f_opp_best=players[fused_readout["best"][val_opp_rows]],  # 對手側的最佳候選人
                    f_imp_lab=fused_readout["lab"][val_imp_rows], f_imp_m=query_stats[stat][val_imp_rows])  # 冒充者的標籤與邊際
                np.savez_compressed(RV / f"m84_{tag}~{stat}_test.npz", qid=t82["qid"], hd=t82["hd"],  # 測試端識別器檔
                    target_black=t82["target_black"], f_opp_lab=fused_readout["lab"][test_opp_rows],  # 目標是否執黑與對手側標籤
                    f_opp_m=query_stats[stat][test_opp_rows], f_opp_best=players[fused_readout["best"][test_opp_rows]],  # 對手側邊際與最佳候選人
                    f_tgt_lab=fused_readout["lab"][test_tgt_rows], f_tgt_m=query_stats[stat][test_tgt_rows])  # 目標方的標籤與邊際
                print(f"    identifier files m84_{tag}~{stat}_{{val,test}}.npz written")  # 回報寫出的檔案
    (RV / f"m127_conf_family{'_' + '_'.join(tags) if len(tags) < 3 else ''}.json").write_text(  # 寫出報告（標籤少時檔名附上標籤）
        json.dumps(out, indent=1, default=float))  # 內容為 out，縮排一格、數值轉 float


if __name__ == "__main__":  # 直接執行時
    ap = argparse.ArgumentParser()  # 建立命令列參數解析器
    ap.add_argument("--stage", required=True, choices=("fuse", "report", "write"))  # --stage：要執行的階段（fuse、report、write）
    ap.add_argument("--tags", nargs="+", required=True)  # --tags：識別器標籤
    ap.add_argument("--write", default=None)  # --write：要寫出的統計量
    a_ = ap.parse_args()  # 解析命令列參數
    if a_.stage == "fuse":  # GPU 階段
        for t in a_.tags:  # 逐一識別器
            fuse(t)  # 計算融合讀出
    elif a_.stage == "write":  # 只寫檔
        quick_write(a_.tags, a_.write or "m15")  # 預設用 m15 統計量
    else:  # 報告階段
        report(a_.tags, a_.write)  # 比較各統計量，必要時寫檔
