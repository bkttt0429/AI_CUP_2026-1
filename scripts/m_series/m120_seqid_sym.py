#!/usr/bin/env python
"""Section 4M M120 (2026-11-14): the M88 / M90 sequence identity networks retrained with board-symmetry augmentation.

M112: one random board symmetry of the move coordinates per episode, full games (variant v8) lifts the all-players network's
held-out top-1 from 0.285 to 0.341 at 10,000 steps; random windows hurt. This is m88_seqid.py's stage_train (--full: all
1,000,000 games) with that one change in the training step, the same cross-fit scheme (net v never sees fold v's players,
net -1 sees everyone), the same outputs (out_<tag>.npz: prototypes of the 8,007 players, the query vectors of the network's
queries; train_<tag>.json), and m88's merge. The games are loaded once and one (net, seed) trainer is forked per GPU
(m112_idaug.py's layout). Checkpoints (resume) go to /work/u2507115/m120_ckpt and are slimmed to the best state at the end.

  sbatch -p 16gpus --gres=gpu:8 -c 96 ... run.sbatch bash scripts/m_series/m120_job.sh 1 2 3 4 all all:1 1:1
  python -I scripts/m_series/m120_seqid_sym.py --merge 0,1,2            (-> results/m84_cache/var_S4e.npz, m84_variant.py's format)
"""
import argparse  # 解析命令列參數
import json  # 讀取留出鍵、寫出訓練紀錄
import math  # 餘弦學習率排程
import os  # fork 子行程、設定 GPU 與重導輸出
import sys  # 調整模組搜尋路徑與標準輸出
import time  # 計時
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同資料夾的實驗模組可被匯入
import m88_seqid as base  # noqa: E402  載入器、模型與常數（torch 在該模組中延後匯入）
from m112_idaug import sym_table  # noqa: E402  M112 的盤面對稱對照表

WORK_ROOT = Path(os.environ.get("AICUP_WORK", "/work/u2507115"))  # 叢集上不放進儲存庫的大型檔案根目錄；可用環境變數 AICUP_WORK 覆寫

OUT, VAR, CK = ROOT / "results/m120", "S4", WORK_ROOT / "m120_ckpt"  # 輸出資料夾、變體名稱、檢查點資料夾


def train_one(v, seed, G, Tt, steps, sym, log, drop_open=0.0, mask=0.0):  # 訓練一個 (網路, 種子) 並寫出輸出
    """m88_seqid.stage_train for network v and one seed, with a random board symmetry per episode when sym is set and, with drop_open,
    the opening of that share of an episode's games hidden (first K plies, K uniform in 20..100: trunk vectors -> the mean, played
    points -> the padding point; the other session's --drop-open, its METHOD_NOTES 2.60). With mask, every game draws a share in
    0..mask and that share of its plies get the mean trunk vector (played points kept; the other session's --mask)."""
    import torch  # 子行程內才匯入 torch
    OUT.mkdir(parents=True, exist_ok=True)  # 建立輸出資料夾
    CK.mkdir(parents=True, exist_ok=True)  # 建立檢查點資料夾
    dev = "cuda"  # 訓練用的裝置
    tag = f"{v}{f'_s{seed}' if seed else ''}"  # 輸出標籤 = 網路編號（種子非 0 時加種子）
    P_EP, M_EP, D_OUT, NETS = base.P_EP, base.M_EP, base.D_OUT, base.NETS  # 沿用 m88 的 episode 玩家數、每人局數、輸出維度與網路清單
    log(f"net {v} seed {seed}: {steps} steps, symmetry per episode {bool(sym)}, opening hidden in {drop_open:g} of the "  # 記錄訓練設定
        f"games, ply mask up to {mask:g}; GPU {torch.cuda.get_device_name(0)}")  # 訊息後半：手數遮蔽上限與 GPU 名稱
    queries = np.load(base.CACHE / "queries.npz")  # 讀入查詢檔
    players = queries["players"]  # 訓練玩家清單
    pidx = {p: i for i, p in enumerate(players)}  # 玩家編號對應到清單中的位置
    n_players = len(players)  # 訓練玩家人數
    held = set(json.load(open(base.M82 / "held_keys.json")))  # M82 留出的對局鍵
    owner = np.array([pidx[p] for p in G["pid"]])  # 每局所屬玩家的索引
    is_held = np.array([k in held for k in G["key"]])  # 每局是否為留出局
    gidx = {k: i for i, k in enumerate(G["key"])}  # 對局鍵對應到列號
    use = ~is_held & (G["fold"] != v)  # 交叉擬合：只用非留出且不屬於折 v 玩家的對局
    cnt = np.bincount(owner[use], minlength=n_players)  # 每位玩家可用的局數
    eligible_players = np.flatnonzero(cnt >= base.MIN_GAMES)  # 夠局數、可被抽進 episode 的玩家
    max_games = int(cnt.max())  # 單一玩家的最多局數，當作對局表的寬度
    idx = np.flatnonzero(use)  # 可用對局的列號
    o = owner[idx]  # 這些對局各自所屬的玩家
    order = np.argsort(o, kind="stable")  # 依玩家穩定排序的順序
    idx, o = idx[order], o[order]  # 列號與玩家都排成同一玩家相連
    pos_ = np.arange(len(o)) - np.searchsorted(o, o, side="left")  # 每局在自己玩家之中的序號
    tab = np.full((n_players, max_games), -1, np.int64)  # 建表：每位玩家一列，空位填 -1
    tab[o, pos_] = idx  # 把每位玩家的對局列號填入表中
    rng = np.random.default_rng(880 + v + 1000 * seed)  # 抽玩家與對局用的亂數，種子由網路與種子編號決定
    rng2 = np.random.default_rng(120000 + 10 * (v + 1) + seed)  # 另一個亂數產生器，專供抽盤面對稱
    torch.manual_seed(880 + v + 1000 * seed)  # 固定 torch 的亂數種子
    net = base.build_model().to(dev)  # 建立模型並放到 GPU
    sample = G["GL"][rng.choice(np.flatnonzero(use), min(4000, int(use.sum())), replace=False)].astype(np.float32)  # 抽 4,000 局估計標準化統計量
    flat = sample.reshape(-1, 128)  # 抽樣的主幹向量攤平成每手一列（128 維）
    flat = flat[np.abs(flat).sum(1) > 0]  # 略過全為 0 的填充位置
    net.mu.copy_(torch.as_tensor(flat.mean(0)))  # 把各維平均寫入模型的標準化參數
    net.sd.copy_(torch.as_tensor(flat.std(0) + 1e-6))  # 把各維標準差寫入模型（加 1e-6 避免除以 0）
    del sample, flat  # 釋放抽樣資料
    opt = torch.optim.AdamW(net.parameters(), lr=base.LR, weight_decay=base.WD)  # AdamW 最佳化器，學習率與權重衰減沿用 m88
    sched = torch.optim.lr_scheduler.LambdaLR(opt,  # 學習率排程：線性暖身後餘弦衰減
        lambda s: min(1.0, (s + 1) / base.WARM) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))  # 暖身比例乘上餘弦衰減係數
    ckpt_path = CK / f"ckpt_{tag}.pt"  # 這個 (網路, 種子) 的檢查點路徑
    start = 0  # 起始步數，沒有檢查點時從 0 開始
    best = {"top1": -1.0, "step": -1}  # 目前最佳的留出局 top-1 與所在步數
    best_state = None  # 最佳狀態的權重副本
    hist = []  # 每次評估的結果紀錄
    if ckpt_path.exists():  # 有檢查點時續跑
        checkpoint = torch.load(ckpt_path, map_location=dev, weights_only=False)  # 讀入檢查點
        if "opt" in checkpoint:  # 訓練中途的完整檢查點
            net.load_state_dict(checkpoint["net"])  # 還原模型權重
            opt.load_state_dict(checkpoint["opt"])  # 還原最佳化器狀態
            sched.load_state_dict(checkpoint["sched"])  # 還原學習率排程
            start = checkpoint["step"]  # 從檢查點記下的步數續跑
            best = checkpoint["best"]  # 還原目前為止的最佳成績
            best_state = checkpoint["best_state"]  # 還原最佳狀態的權重
            hist = checkpoint.get("hist", [])  # 還原評估紀錄（舊檢查點沒有時為空）
            log(f"resumed at step {start}, best so far {best}")  # 記錄續跑的步數與最佳成績
        else:  # 已完成訓練的精簡檢查點：只重寫輸出
            start = steps  # 起始步數設為總步數，跳過訓練
            best = checkpoint["best"]  # 取用檢查點中的最佳成績
            best_state = checkpoint["best_state"]  # 直接用檢查點中的最佳狀態
            hist = checkpoint.get("hist", [])  # 取回評估紀錄（沒有時為空）
            log(f"finished checkpoint found, best {best}")  # 記錄找到已完成的檢查點
    to_tensor = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731  陣列轉成 GPU 張量
    SYM = sym_table()  # 八種盤面對稱的對照表

    def embed(src, rows, subj):  # 以評估模式計算一批對局的向量
        """Unit vectors of games `rows` of `src` (G or the test dict) with subject colours `subj` (the games as stored: no symmetry)."""
        return base.embed_games(src, rows, subj, net, to_tensor, D_OUT)  # 本體在 m88_seqid.py 的 embed_games（重複函式合併後的共用版本）

    hk = np.array([gidx[k] for k in queries["qkey"][2 * int(queries["Q"]):2 * int(queries["Q"]) + int(queries["H"])]  # 留出的本人對局（查詢檔中的 H 段）
            if k in gidx], dtype=np.int64)  # 略過不在 gidx 的鍵，轉成 int64
    if not len(hk):  # 冒煙測試的子集可能沒有任何留出對局：用幾個假查詢讓程式路徑照常執行
        hk = np.flatnonzero(~is_held)[:8]  # 取前 8 個非留出對局充數
    h_truth = owner[hk]  # 留出局的正確玩家
    seen = (G["fold"][hk] != v) | (len(hk) <= 8)  # 本網路訓練過其玩家的留出局（充數的假查詢一律算訓練過）

    def evaluate(step):  # 留出對局的認人評估
        return base.evaluate_held(step, n_players, D_OUT, G, embed, h_truth, hk, is_held, log, owner, seen)  # 本體在 m88_seqid.py 的 evaluate_held（重複函式合併後的共用版本）

    net.train()  # 模型切到訓練狀態
    player_slots = np.arange(P_EP)  # episode 內的玩家序號，用來產生分類目標
    loss_sum = acc_sum = 0.0  # 累計的損失與 episode 內準確率，從 0 開始
    t_last = time.time()  # 上次記錄的時間，用來算每步秒數
    ev_steps = set(range(base.EVAL_EVERY, steps + 1, base.EVAL_EVERY)) | {steps}  # 要評估的步數：每隔 EVAL_EVERY 步與最後一步
    for step in range(start, steps):  # 訓練迴圈（續跑時從中途開始）
        pl = rng.choice(eligible_players, P_EP, replace=False)  # 從夠局數的玩家中隨機抽 P_EP 位
        u = rng.random((P_EP, max_games))  # 每位玩家每個表格位置抽一個隨機數，用來隨機排序
        u[np.arange(max_games)[None] >= cnt[pl][:, None]] = 2.0  # 超出該玩家局數的位置設為 2.0，排到最後不會被抽到
        rows = tab[pl[:, None], np.argsort(u, axis=1)[:, :M_EP]].reshape(-1)  # 每人取隨機數最小的 M_EP 局，得到這批對局的列號
        pos = G["POS"][rows].astype(np.int64)  # 這批對局的落點
        if sym:  # 對稱擴增
            pos = SYM[int(rng2.integers(0, 8))][pos]  # 整個 episode 套用同一個隨機對稱
        trunk_vecs, pos_t = to_tensor(G["GL"][rows]), to_tensor(pos)  # 主幹向量與落點張量
        if mask > 0:  # 隨機遮手
            hit = torch.rand(len(rows), base.T_MAX, device=dev) < torch.rand(len(rows), 1, device=dev) * mask  # 每局抽一個比例，選出要遮的手
            trunk_vecs = torch.where(hit[..., None], net.mu.to(trunk_vecs.dtype)[None, None], trunk_vecs)  # 被選中的手改用平均主幹向量
        if drop_open > 0:  # 遮住開局
            cut = torch.where(torch.rand(len(rows), device=dev) < drop_open,  # 部分對局抽 K（20-100），其餘為 0
                torch.randint(20, 101, (len(rows),), device=dev), torch.zeros(len(rows), dtype=torch.long, device=dev))  # 抽中者取 20 到 100 的亂數，其餘填 0
            hide = torch.arange(base.T_MAX, device=dev)[None] < cut[:, None]  # 前 K 手的遮罩
            trunk_vecs = torch.where(hide[..., None], net.mu.to(trunk_vecs.dtype)[None, None], trunk_vecs)  # 開局被遮的手，主幹向量改為平均
            pos_t = torch.where(hide, torch.full_like(pos_t, 362), pos_t)  # 開局被遮的手，落點改為填充點 362
        with torch.autocast("cuda", dtype=torch.bfloat16):  # bf16 混合精度
            z = net(trunk_vecs, pos_t, to_tensor(G["MOV"][rows].astype(np.int64)),  # 每局的單位向量
                to_tensor(G["LEN"][rows].astype(np.int64)), to_tensor(G["SUBJ"][rows].astype(np.int64)))  # 各局手數與主角方
        z = z.float().reshape(P_EP, M_EP, D_OUT)  # 每局向量排成 [玩家, 局, 維度]
        tot = z.sum(1)  # 每位玩家各局向量的總和，作為原型
        sim_scale = net.log_scale.exp()  # 可學習的相似度縮放倍率
        logits = sim_scale * z.reshape(-1, D_OUT) @ torch.nn.functional.normalize(tot, dim=-1).T  # 每局對各玩家原型的相似度（乘上縮放）
        own = sim_scale * (z * torch.nn.functional.normalize(tot[:, None] - z, dim=-1)).sum(-1).reshape(-1)  # 對自己的原型時扣掉這一局本身再算相似度
        tgt = to_tensor(np.repeat(player_slots, M_EP))  # 每局的正確玩家序號（分類目標）
        logits = logits.scatter(1, tgt[:, None], own[:, None])  # 把正確玩家那一格換成扣掉本局後的相似度
        loss = torch.nn.functional.cross_entropy(logits, tgt)  # 認人分類的交叉熵損失
        opt.zero_grad(set_to_none=True)  # 清除上一步的梯度
        loss.backward()  # 反向傳播求梯度
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # 梯度範數裁剪到 1.0
        opt.step()  # 更新模型參數
        sched.step()  # 學習率排程前進一步
        loss_sum += float(loss.detach())  # 累計損失
        acc_sum += float((logits.argmax(1) == tgt).float().mean())  # 累計 episode 內的 top-1 準確率
        if (step + 1) % 500 == 0:  # 每 500 步記錄一次
            log(f"  step {step + 1}/{steps}: loss {loss_sum / 500:.4f}, episode top-1 {acc_sum / 500:.3f} of {P_EP}, "  # 印出近 500 步的平均損失、準確率、縮放與每步秒數
                f"scale {float(sim_scale):.1f}, {(time.time() - t_last) / 500:.2f} s/step")  # 訊息後半：縮放係數與每步秒數
            loss_sum = acc_sum = 0.0  # 累計的損失與準確率歸零
            t_last = time.time()  # 重設計時起點
        if (step + 1) in ev_steps:  # 到評估步數
            res, _ = evaluate(step + 1)  # 在留出局上做認人評估
            hist.append(res)  # 評估結果加入紀錄
            key_ = "seen" if "seen" in res else "unseen"  # 以「訓練過的玩家」那組為準，沒有時用沒訓練過的那組
            if res[key_]["top1"] > best["top1"]:  # 刷新最佳成績
                best = {"top1": res[key_]["top1"], "step": step + 1}  # 記下新的最佳 top-1 與所在步數
                best_state = {k: x.detach().cpu().clone() for k, x in net.state_dict().items()}  # 保存最佳狀態的副本（搬到 CPU）
            tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")  # 檢查點的暫存檔路徑
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),  # 先把模型、最佳化器、排程與最佳狀態寫到暫存檔
                    "step": step + 1, "best": best, "best_state": best_state, "hist": hist}, tmp)  # 目前步數、最佳成績、最佳狀態與評估紀錄
            os.replace(tmp, ckpt_path)  # 再替換成正式檔，避免中斷時檢查點損毀
            t_last = time.time()  # 重設計時起點，評估與存檔的時間不計入每步秒數
    net.load_state_dict(best_state)  # 模型改用最佳狀態
    log(f"net {v} seed {seed}: best held-out top-1 {best['top1']:.3f} at step {best['step']}")  # 記錄最佳的留出局 top-1 與所在步數
    res, prototypes = evaluate(best["step"])  # 以最佳狀態再評估一次，取得各玩家的原型
    j = NETS.index(v)  # 本網路在網路清單中的位置
    mine = np.flatnonzero(queries["net"] == j)  # 本網路負責的查詢
    query_vecs = np.zeros((len(mine), D_OUT), np.float32)  # 這些查詢的向量，先填 0
    tr = mine[queries["qtest"][mine] < 0]  # 非測試查詢（驗證題兩側與留出局）
    has_game = np.array([k in gidx for k in queries["qkey"][tr]])  # 這些查詢的對局是否在已載入的對局中
    rows = np.array([gidx[k] for k in queries["qkey"][tr][has_game]], dtype=np.int64)  # 找得到對局的查詢所對應的對局列號
    subj = np.where(queries["side"][tr][has_game] == 1, 1 - G["SUBJ"][rows], G["SUBJ"][rows])  # 主角顏色，對手側查詢換成另一方
    loc = {g_: i for i, g_ in enumerate(mine)}  # 查詢編號 -> query_vecs 的列
    if len(rows):  # 有非測試查詢時
        query_vecs[[loc[g_] for g_ in tr[has_game]]] = embed(G, rows, subj)  # 計算非測試查詢的向量
    te = mine[queries["qtest"][mine] >= 0]  # 測試端查詢
    if len(te):  # 有測試端查詢時
        rows = queries["qtest"][te].astype(np.int64)  # 測試端查詢對應的測試對局列號
        subj = np.where(queries["side"][te] == 1, 1 - Tt["SUBJ"][rows], Tt["SUBJ"][rows])  # 主角顏色，對手側查詢換成另一方
        query_vecs[[loc[g_] for g_ in te]] = embed(Tt, rows, subj)  # 以測試對局計算查詢向量並填入對應的列
    np.savez(OUT / f"out_{tag}.npz", protos=prototypes.astype(np.float32), qidx=mine, qvec=query_vecs)  # 寫出原型與查詢向量
    (OUT / f"train_{tag}.json").write_text(json.dumps(  # 寫出訓練紀錄
            {"best": best, "history": hist, "final": res, "queries": int(len(mine)),  # 最佳成績、評估歷程、最終結果與查詢數
                "queries_without_game": int((~has_game).sum()), "players_trained": int(len(eligible_players)),  # 沒有對局的查詢數與參與訓練的玩家數
                "games": int(use.sum()), "steps": steps, "sym": bool(sym),  # 局數、步數與是否用對稱
                "drop_open": float(drop_open), "mask": float(mask)}, indent=1))  # 隱藏開局與遮蔽的比例；縮排一格
    tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")  # 檢查點的暫存檔路徑
    torch.save({"best": best, "best_state": best_state, "hist": hist, "steps": steps,  # 只把最佳狀態、紀錄與訓練設定寫到暫存檔
            "sym": bool(sym), "drop_open": float(drop_open), "mask": float(mask)}, tmp)  # 對稱、隱藏開局與遮蔽三項訓練設定
    os.replace(tmp, ckpt_path)  # 替換正式檔，檢查點精簡為只留最佳狀態
    log(f"net {v} seed {seed}: outputs written ({len(mine)} queries, {int((~has_game).sum())} without a game); "  # 記錄完成
        f"checkpoint slimmed to the best state")  # 訊息後半：檢查點已瘦身成最佳狀態


def merge_variant_outputs(seeds, args):  # 合併各網路輸出成變體快取
    """main 的合併段：把各種子、五個交叉擬合網路的原型與查詢向量合併成配對器快取格式寫出，並另存各網路的最佳成績，沒有回傳值。"""
    q = np.load(base.CACHE / "queries.npz")  # 讀入查詢檔
    N, C = len(q["qkey"]), len(q["players"])  # 查詢總數與訓練玩家人數
    protos = np.zeros((len(seeds), 5, C, base.D_OUT), np.float32)  # 原型 [種子, 5 個網路, 玩家, 維度]
    qvec = np.zeros((len(seeds), N, base.D_OUT), np.float16)  # 查詢向量 [種子, 查詢, 維度]，以 float16 存
    rep = {}  # 各網路的最佳成績
    for si, sd_ in enumerate(seeds):  # 同 m88_seqid.stage_merge，但使用指定的名稱
        for j, net_id in enumerate(base.NETS):  # 五個交叉擬合網路
            t_ = f"{net_id}{f'_s{sd_}' if sd_ else ''}"  # 這個 (網路, 種子) 的輸出標籤
            z = np.load(OUT / f"out_{t_}.npz")  # 讀入該網路的輸出檔
            protos[si, j] = z["protos"]  # 填入該網路的原型
            qvec[si, z["qidx"]] = z["qvec"]  # 填入該網路負責的查詢向量
            rep[t_] = json.loads((OUT / f"train_{t_}.json").read_text())["best"]  # 從訓練紀錄取出最佳成績
    np.savez(base.CACHE / f"var_{args.merge_var}.npz", protos=protos, qvec=qvec)  # 寫出配對器快取格式的原型與查詢向量
    (base.CACHE / f"var_{args.merge_var}.json").write_text(json.dumps(rep, indent=1))  # 各網路的最佳成績另存成同名的 JSON
    print(f"var_{args.merge_var} written ({len(seeds)} seed(s)); best held-out top-1 per net: "  # 回報寫出的變體與各網路最佳的留出局 top-1
        + ", ".join(f"{k}: {x['top1']:.3f} (step {x['step']})" for k, x in rep.items()), flush=True)  # 各網路的最佳 top-1 與所在步數；立即輸出


def print_training_histories(jobs):  # 印出各工作的訓練歷程摘要
    """main 的收尾段：逐一讀取各（網路、種子）工作的訓練紀錄，印出最佳成績與每次評估的 top-1，沒有回傳值。"""
    for net_id, seed in jobs:  # 彙總每個工作的訓練紀錄
        f = OUT / f"train_{net_id}{f'_s{seed}' if seed else ''}.json"  # 該工作的紀錄檔
        if f.exists():  # 有紀錄才印
            d = json.load(open(f))  # 讀入這個工作的訓練紀錄
            print(f"  net {net_id} seed {seed}: best {d['best']}; "  # 印出最佳成績與每次評估的 top-1
                + "  ".join(f"{h['step'] // 1000}k: "  # 每次評估的步數（以千為單位）
                    + " / ".join(f"{k} {h[k]['top1']:.3f}" for k in ("seen", "unseen") if k in h)  # seen 與 unseen 兩組的 top-1（有才印）
                    for h in d["history"]))  # 走過評估歷程


def main():  # 命令列進入點
    global OUT, CK  # 冒煙測試時會改寫輸出位置
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 說明取模組說明的第一行
    ap.add_argument("--jobs", nargs="+", default=[], help="network[:seed[:o]] per GPU, e.g. 1 2 3 4 all all:1 1:2:o "  # 每張 GPU 一個訓練工作
        "(all = the all-players network -1: a token that starts with '-' and is not a plain number is taken for an option; third field: o = the opening hidden in 30%% of the games, m = random plies' trunk vectors masked, om = both)")  # 說明後半：all 的寫法與第三欄 o、m、om 的意義
    ap.add_argument("--parse-only", action="store_true", help="print the parsed jobs and stop")  # 只檢查工作清單
    ap.add_argument("--steps", type=int, default=12000)  # 訓練步數
    ap.add_argument("--no-sym", action="store_true")  # 關閉對稱擴增
    ap.add_argument("--smoke", action="store_true")  # 冒煙測試
    ap.add_argument("--merge", default=None,  # 合併已完成的網路
        help="comma-separated seeds: write results/m84_cache/var_S4[e].npz from the finished networks")  # 說明：逗號分隔的種子，寫出 var_S4[e].npz
    ap.add_argument("--merge-var", default=None, help="with --merge: the variant name to write instead "  # 合併時改用的變體名稱
        "(results/m84_cache/var_<name>.npz), e.g. S4f for seeds 0,1,2,3")  # 說明後半：輸出檔名樣式與例子
    args = ap.parse_args()  # 解析參數
    t0 = time.time()  # 主行程的計時起點
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附上經過秒數的紀錄函式
    base.FULL, base.EXT, base.OUT, base.VAR = True, None, OUT, VAR  # 設定 m88 模組：全部對局、不加外部帳號、本實驗的輸出位置與變體名稱
    if args.merge is not None:  # 合併模式
        seeds = [int(x) for x in args.merge.split(",")]  # 要合併的種子
        if args.merge_var is None:  # 沒指定名稱時
            base.stage_merge(seeds)  # 沿用 m88 的合併（var_S4 或 var_S4e）
            return  # 合併完成後結束
        merge_variant_outputs(seeds, args)  # 合併輸出並寫出變體快取檔
        return  # 合併模式到此結束
    spec = [x.split(":") for x in args.jobs]  # 把每個工作字串依冒號拆成欄位
    jobs = [(-1 if x[0] == "all" else int(x[0]), int(x[1]) if len(x) > 1 else 0) for x in spec]  # 解析成 (網路, 種子)：all 代表全體玩家網路 -1，種子預設 0
    opening = {j: (0.3 if len(x) > 2 and "o" in x[2] else 0.0) for j, x in zip(jobs, spec)}  # 第三欄含 o 時，30% 的對局遮住開局
    masking = {j: (0.3 if len(x) > 2 and "m" in x[2] else 0.0) for j, x in zip(jobs, spec)}  # 第三欄含 m 時，隨機遮手的比例上限為 0.3
    assert jobs and len(set(jobs)) == len(jobs) and all(v in base.NETS for v, _ in jobs) and all(len(x) <= 2  # 工作不可為空或重複，網路與第三欄須合法
        or (x[2] and set(x[2]) <= set("om")) for x in spec), args.jobs  # 第三欄只能由 o、m 組成；失敗時顯示 args.jobs
    if args.parse_only:  # 只檢查工作清單
        print("jobs: "  # 印出解析後的工作清單
            + ", ".join(  # 以逗號串接各工作
                f"net {v} seed {s_}{' +opening' if opening[(v, s_)] else ''}{' +mask' if masking[(v, s_)] else ''}"  # 網路、種子與是否隱藏開局、遮蔽
                for v, s_ in jobs))  # 走過所有工作
        return  # 只檢查清單，印出後結束
    if args.smoke:  # 冒煙測試不碰正式輸出
        OUT, CK = ROOT / "results/m120_smoke", WORK_ROOT / "m120_ckpt_smoke"  # 輸出與檢查點改用冒煙測試的資料夾
        base.OUT = OUT  # m88 模組的輸出位置也跟著改
    gpus = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if x.strip()]  # 可用的 GPU 清單，取自 CUDA_VISIBLE_DEVICES
    assert len(gpus) >= len(jobs), f"{len(jobs)} trainers need as many GPUs, got {gpus}"  # 每個訓練器需要一張 GPU，不夠就中止
    jid = os.environ.get("SLURM_JOB_ID", "local")  # Slurm 工作編號，用在紀錄檔名
    steps = 60 if args.smoke else args.steps  # 訓練步數，冒煙測試只跑 60 步
    if args.smoke:  # 冒煙測試
        base.EVAL_EVERY = 30  # 每 30 步評估一次
    games, test_games = base.load_games(args.smoke, log)  # 訓練與測試對局只載入一次，子行程共用
    kids = {}  # 父行程記錄的子行程：pid 對應 (網路, 種子)
    for job_index, (net_id, seed) in enumerate(jobs):  # 每個工作 fork 一個子行程
        try:  # 嘗試 fork
            pid = os.fork()  # 子行程繼承已載入的對局
        except OSError as e:  # 節點的記憶體承諾上限：以已啟動的訓練器繼續
            log(f"could not start net {net_id} seed {seed}: {e}")  # 記錄無法啟動的網路與原因
            break  # 不再啟動新的訓練器，以已啟動的繼續
        if pid == 0:  # 子行程
            code = 0  # 預設成功
            try:  # 執行訓練
                os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[job_index])  # 匯入 torch 前先指定 GPU
                out = open(ROOT / f"logs/nano4/m120_net{net_id}_s{seed}-{jid}.log", "a", buffering=1)  # 以附加模式開啟這個網路的紀錄檔
                os.dup2(out.fileno(), 1)  # 標準輸出導向紀錄檔
                os.dup2(out.fileno(), 2)  # 標準錯誤也導向紀錄檔
                sys.stdout = sys.stderr = out  # Python 層的輸出與錯誤物件也換成紀錄檔
                t1 = time.time()  # 子行程的計時起點
                train_one(net_id, seed, games, test_games, steps, not args.no_sym,  # 訓練並寫出輸出
                    lambda s: print(f"{s} ({time.time() - t1:.0f} s)", flush=True),  # 記錄函式：訊息後附經過秒數
                    drop_open=opening[(net_id, seed)], mask=masking[(net_id, seed)])  # 該工作的隱藏開局與遮蔽設定
            except BaseException:  # noqa: BLE001  任何例外都記錄後以失敗結束
                import traceback  # 印出錯誤堆疊用
                traceback.print_exc()  # 印出錯誤堆疊
                code = 1  # 標記這個訓練器失敗
            finally:  # 不論成敗
                sys.stdout.flush()  # 結束前先把輸出寫完
                os._exit(code)  # 直接結束子行程，不回到父行程的迴圈
        kids[pid] = (net_id, seed)  # 父行程記下子行程對應的 (網路, 種子)
        log(f"started net {net_id} seed {seed} on GPU {gpus[job_index]} (pid {pid})")  # 記錄已啟動的訓練器與所用的 GPU
    bad = 0  # 失敗的訓練器數
    while kids:  # 等待所有子行程
        pid, status = os.wait()  # 等待並回收一個結束的子行程
        net_id, seed = kids.pop(pid)  # 從名單取出它的網路與種子
        bad += status != 0  # 結束狀態非 0 時計入失敗數
        log(f"net {net_id} seed {seed} finished with status {status}")  # 記錄這個訓練器的結束狀態
    print_training_histories(jobs)  # 彙總印出各工作的訓練紀錄
    sys.exit(1 if bad else 0)  # 有訓練器失敗時以 1 結束


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
