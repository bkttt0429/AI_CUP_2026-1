#!/usr/bin/env python
"""Section 4M M161 production trainer (2026-11-15): the cross-fit set of identity networks with the pilot's winning recipe.

One trainer for every recipe of M161 / M161b (m161_seqid_act.py, m161b_seqid_bank.py): players drawn with probability
proportional to games ** gamma, optionally the all-player prototype loss (bank proto: prototypes of all players recomputed every
`refresh` steps after `warm_b` steps, EMA 0.95 in between, own column leave-one-out; bank param: learned centres started from the
prototypes, plain SGD), a cosine margin, the ply mask of M122 / M143. Networks 1-4 never see their fold's players, network -1
sees everyone (m120's cross-fit scheme); outputs in m120's layout and names (out_<net>_s<seed>.npz with protos / qidx / qvec,
train_<net>_s<seed>.json with best = {top1, step, ...}, a slim checkpoint with best_state) in results/m161p and
/work/u2507115/m161p_ckpt, so that m124_tta_queries.py and the merge work on them unchanged (see m161p_tta.py). Checkpoints at
every evaluation; a restarted job resumes. The best state is the one with the highest row-weighted held-out top-1 on the players
the network trained on.

  sbatch -p 8gpus --gres=gpu:5 -c 60 ... run.sbatch python -I scripts/m_series/m161p_prod.py --jobs 1 2 3 4 all --seed 20 --steps 40000 --gamma 1 --bank proto --mask 0.3
"""
import argparse  # 解析命令列參數
import json  # 讀寫訓練紀錄
import math  # 餘弦學習率排程
import os  # 分叉子程序、環境變數與檔案替換
import sys  # 設定模組搜尋路徑與結束碼
import time  # 計時
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 以目前目錄為 repo 根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄的實驗模組可匯入
import m88_seqid as base  # noqa: E402  M88 的資料載入、序列模型與常數
from m112_idaug import sym_table  # noqa: E402  八種盤面對稱的座標對照表

WORK_ROOT = Path(os.environ.get("AICUP_WORK", "/work/u2507115"))  # 叢集上不放進儲存庫的大型檔案根目錄；可用環境變數 AICUP_WORK 覆寫

OUT, CK = ROOT / "results/m161p", WORK_ROOT / "m161p_ckpt"  # 輸出資料夾與檢查點資料夾
BANDS = [(1, 30), (30, 100), (100, 300), (300, 1000), (1000, 10 ** 9)]  # 玩家局數的分帶區間，用來分帶報告 top-1
EMA = 0.95  # 原型記憶庫的 EMA 係數


def band_summary(similarity, sel, band, h_truth, held_rows, share):  # 彙整一組留出局的認人準度（M161p、M161q 的訓練函式共用）
    """similarity 是留出局對各玩家的相似度、sel 是要統計的留出局遮罩；回傳 top-1／5／20、各局數帶的 top-1 與依局數帶加權的 top-1。band、h_truth、held_rows、share 是呼叫端訓練函式內的同名變數。"""
    r = (similarity > similarity[np.arange(len(held_rows)), h_truth][:, None]).sum(1)  # 每個留出局中真實玩家的名次（0 = 第一名）
    t1 = np.array([float((r[sel & (band == k)] == 0).mean())  # 各局數帶的 top-1，該帶沒有留出局時記為 NaN
            if (sel & (band == k)).any() else np.nan for k in range(len(BANDS))])  # 該帶沒有留出局時填 NaN，走遍各局數帶
    ok = np.isfinite(t1)  # 有留出局、可以納入加權的局數帶
    return {"n": int(sel.sum()), "top1": float((r[sel] == 0).mean()), "top5": float((r[sel] < 5).mean()),  # top-1／5／20、各帶與列數加權的 top-1
        "top20": float((r[sel] < 20).mean()), "by_band": [None if not np.isfinite(x) else float(x) for x in t1],  # top-20 與各帶的 top-1（NaN 轉成 None）
        "top1w": float((share[ok] * t1[ok]).sum() / max(share[ok].sum(), 1e-12))}  # 以列數占比加權的 top-1


def train_one(v, seed, G, Tt, steps, log, gamma=1.0, bank_kind="none",  # 訓練一個網路並寫出輸出
        margin=0.0, mask=0.0, warm_b=3000, ramp_b=2000, refresh=1000):  # 間隔、遮手比例與全體玩家損失的時程參數
    import torch  # 在子程序內才匯入 torch
    nn_functional = torch.nn.functional  # torch 函式庫的簡稱，供正規化與交叉熵使用
    OUT.mkdir(parents=True, exist_ok=True)  # 建立輸出資料夾
    CK.mkdir(parents=True, exist_ok=True)  # 建立檢查點資料夾
    dev = "cuda"  # 訓練裝置固定用 GPU
    tag = f"{v}_s{seed}"  # 輸出檔名用的標記：網路編號加種子
    P_EP, M_EP, D_OUT, NETS = base.P_EP, base.M_EP, base.D_OUT, base.NETS  # 每個 episode 的玩家數與每人局數、輸出維度、網路清單
    cfg = dict(gamma=gamma, bank=bank_kind, margin=margin, mask=mask, warm_b=warm_b, ramp_b=ramp_b, refresh=refresh)  # 這次訓練的設定，之後寫進訓練紀錄與檢查點
    log(f"net {v} seed {seed} {cfg}: {steps} steps; GPU {torch.cuda.get_device_name(0)}")  # 記錄這次訓練的設定、步數與 GPU 型號
    query_table = np.load(base.CACHE / "queries.npz")  # 讀入查詢表
    players = query_table["players"]  # 候選玩家清單
    pidx = {p: i for i, p in enumerate(players)}  # 玩家 ID 到候選索引的對照
    num_players = len(players)  # 候選玩家人數
    held = set(json.load(open(base.M82 / "held_keys.json")))  # 留出局的局鍵集合
    owner = np.array([pidx[p] for p in G["pid"]])  # 每局擁有者的候選索引
    is_held = np.array([k in held for k in G["key"]])  # 每局是否為留出局
    gidx = {k: i for i, k in enumerate(G["key"])}  # 局鍵到訓練局列號的索引
    use = ~is_held & (G["fold"] != v)  # 訓練用的局：排除留出局與折 v 的玩家
    cnt = np.bincount(owner[use], minlength=num_players)  # 每位玩家的訓練局數
    train_players = np.flatnonzero(cnt >= base.MIN_GAMES)  # 局數達 MIN_GAMES、可訓練的玩家
    max_games = int(cnt.max())  # 單一玩家的最多局數，當列號表的寬度
    all_rows = np.flatnonzero(use)  # 全部訓練局的列號
    idx = np.flatnonzero(use)  # 訓練局的列號，準備依玩家分組
    o = owner[idx]  # 這些訓練局各自的擁有者
    order = np.argsort(o, kind="stable")  # 依擁有者穩定排序的順序
    idx, o = idx[order], o[order]  # 列號與擁有者都排成同一玩家相鄰
    pos_ = np.arange(len(o)) - np.searchsorted(o, o, side="left")  # 每局在自己玩家那一組內的序號
    tab = np.full((num_players, max_games), -1, np.int64)  # 每位玩家的訓練局列號表，空位填 -1
    tab[o, pos_] = idx  # 把列號填進各玩家的那一列，供抽樣
    p_pl = cnt[train_players].astype(np.float64) ** float(gamma)  # 抽人機率與局數的 gamma 次方成正比
    p_pl /= p_pl.sum()  # 正規化成總和為 1 的機率
    log(f"players trained {len(train_players)}, games {int(use.sum())}; classes with a prototype "  # 回報訓練規模與局數多的玩家所占比例
        f"{int((cnt > 0).sum())}; share of an episode's games from players with >= 300 games {float(p_pl[cnt[train_players] >= 300].sum()):.3f}")  # 有原型的類別數與 300 局以上玩家的占比
    rng = np.random.default_rng(1610 + v + 1000 * seed)  # 依網路與種子固定抽玩家、抽局的亂數
    rng2 = np.random.default_rng(161000 + 10 * (v + 1) + seed)  # 另一個固定的亂數源，專供選盤面對稱
    torch.manual_seed(1610 + v + 1000 * seed)  # 固定 torch 的亂數種子
    net = base.build_model().to(dev)  # 建立序列模型並放上 GPU
    sample = G["GL"][rng.choice(all_rows, min(4000, len(all_rows)), replace=False)].astype(np.float32)  # 抽最多 4,000 局訓練局當樣本
    flat = sample.reshape(-1, 128)  # 攤平成每手一列的 128 維向量
    flat = flat[np.abs(flat).sum(1) > 0]  # 去掉全為 0 的補齊位置
    net.mu.copy_(torch.as_tensor(flat.mean(0)))  # 以樣本平均設定網路的輸入平均
    net.sd.copy_(torch.as_tensor(flat.std(0) + 1e-6))  # 以樣本標準差設定輸入標準差，加小值避免除以 0
    del sample, flat  # 釋放樣本占用的記憶體
    opt = torch.optim.AdamW(net.parameters(), lr=base.LR, weight_decay=base.WD)  # AdamW 最佳化器，學習率與權重衰減沿用 M88 的常數
    fac = lambda s: min(1.0, (s + 1) / base.WARM) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))  # noqa: E731  學習率倍率：先線性暖身，再餘弦衰減
    sched = torch.optim.lr_scheduler.LambdaLR(opt, fac)  # 把倍率函式接成學習率排程
    best = {"top1w": -1.0, "top1": -1.0, "step": -1}  # 最佳紀錄的初值，第一次評估就會超過
    best_state = None  # 最佳狀態的權重，還沒評估前為空
    hist = []  # 各次評估結果的歷程
    to_tensor = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731  把陣列轉成 GPU 張量的函式
    SYM = sym_table()  # 八種盤面對稱的座標對照表
    cnt_t = to_tensor(cnt.astype(np.float32))  # 每位玩家訓練局數的張量，供留一時還原向量總和
    has = to_tensor(cnt > 0)  # 有訓練局、因此有原型的玩家遮罩
    bank = bnorm = learned_centres = opt_c = None  # 全體玩家損失的狀態：原型、長度、可學中心與其最佳化器
    ckpt_path = CK / f"ckpt_{tag}.pt"  # 這個網路與種子的檢查點路徑
    start = 0  # 訓練的起始步，接續時會改寫
    if ckpt_path.exists():  # 有檢查點時接續
        ckpt_data = torch.load(ckpt_path, map_location=dev, weights_only=False)  # 讀入檢查點
        if "opt" in ckpt_data:  # 訓練途中的完整檢查點
            net.load_state_dict(ckpt_data["net"])  # 還原網路權重
            opt.load_state_dict(ckpt_data["opt"])  # 還原最佳化器狀態
            sched.load_state_dict(ckpt_data["sched"])  # 還原學習率排程
            start = ckpt_data["step"]  # 從檢查點記下的步數接續
            best = ckpt_data["best"]  # 還原最佳紀錄
            best_state = ckpt_data["best_state"]  # 還原最佳狀態的權重
            hist = ckpt_data.get("hist", [])  # 還原評估歷程，檢查點沒有時給空清單
            if ckpt_data.get("Wc") is not None:  # 有可學中心時
                learned_centres = torch.nn.Parameter(ckpt_data["Wc"].to(dev))  # 還原可學中心並放上 GPU
                opt_c = torch.optim.SGD([learned_centres], lr=0.1, momentum=0.9)  # 重建中心專用的 SGD
                opt_c.load_state_dict(ckpt_data["opt_c"])  # 還原中心 SGD 的狀態
            log(f"resumed at step {start}, best so far {best}")  # 回報接續位置
        else:  # 已完成訓練的精簡檢查點：只重寫輸出
            start = steps  # 起始步設為總步數，跳過訓練
            best = ckpt_data["best"]  # 沿用檢查點的最佳紀錄
            best_state = ckpt_data["best_state"]  # 直接用檢查點的最佳狀態
            hist = ckpt_data.get("hist", [])  # 沿用評估歷程，供重寫訓練紀錄
            log(f"finished checkpoint found, best {best}")  # 回報找到已完成訓練的檢查點

    def embed(src, rows, subj):  # 對指定的局與一方算出身分向量
        return base.embed_games(src, rows, subj, net, to_tensor, D_OUT)  # 本體在 m88_seqid.py 的 embed_games（重複函式合併後的共用版本）

    def train_protos():  # 以目前的網路算出全體訓練玩家的原型
        E = embed(G, all_rows, G["SUBJ"][all_rows])  # 全部訓練局本人方的向量
        S = np.zeros((num_players, D_OUT))  # 每位玩家向量總和的累加陣列
        np.add.at(S, owner[all_rows], E)  # 依擁有者把各局向量加到所屬玩家
        S /= np.maximum(cnt, 1)[:, None]  # 除以局數，得到每位玩家訓練局向量的平均
        n = np.linalg.norm(S, axis=1)  # 平均向量的長度
        return to_tensor((S / np.maximum(n, 1e-12)[:, None]).astype(np.float32)), to_tensor(n.astype(np.float32))  # 回傳單位原型與平均向量的長度

    held_rows = np.array([gidx[k] for k in query_table["qkey"][2 * int(query_table["Q"]):2  # 留出本人局在訓練局陣列中的列號
                * int(query_table["Q"]) + int(query_table["H"])] if k in gidx], dtype=np.int64)  # 切片終點（Q 之後 H 筆），只留在索引中的鍵
    if not len(held_rows):  # 試跑時可能沒有留出局
        held_rows = np.flatnonzero(~is_held)[:8]  # 改用前 8 局代替
    h_truth = owner[held_rows]  # 留出局的真實玩家
    seen = (G["fold"][held_rows] != v) | (len(held_rows) <= 8)  # 該玩家是否被這個網路訓練過（留出局不超過 8 局時一律算有）
    band = np.array([next((k for k, (lo, hi) in enumerate(BANDS) if lo <= n < hi), 0) for n in cnt[h_truth]])  # 每個留出局所屬玩家的局數帶
    share = np.array([cnt[(cnt >= lo) & (cnt < hi)].sum() for lo, hi in BANDS]) / max(cnt.sum(), 1)  # 各局數帶的列數占比，當加權 top-1 的權重

    def summary(similarity, sel):  # 彙整一組留出局的認人準度
        return band_summary(similarity, sel, band, h_truth, held_rows, share)  # 本體在本檔的 band_summary（重複函式合併後的共用版本）

    def evaluate(step):  # 評估：留出本人局對全體玩家的原型
        rows = np.flatnonzero(~is_held & (owner < num_players))  # 非留出局的列號，用來建原型
        E = embed(G, rows, G["SUBJ"][rows])  # 這些局本人方的向量
        player_protos = np.zeros((num_players, D_OUT))  # 每位玩家原型的累加陣列
        np.add.at(player_protos, owner[rows], E)  # 依擁有者把向量加到所屬玩家
        player_protos /= np.maximum(np.linalg.norm(player_protos, axis=1, keepdims=True), 1e-12)  # 正規化成每位玩家的單位原型
        S = embed(G, held_rows, G["SUBJ"][held_rows]) @ player_protos.T  # 留出局對各玩家原型的相似度
        res = {"step": step}  # 評估結果先記下步數
        for nm, sel in (("seen", seen), ("unseen", ~seen)):  # 訓練過與沒訓練過的玩家分開報告
            if sel.any():  # 有這類留出局時
                res[nm] = summary(S, sel)  # 存入彙整
        x = res["seen"]  # 取出訓練過的玩家那一組彙整
        log(f"  step {step}: held-out own games, players trained on ({x['n']}): top-1 / top-5 / top-20 {x['top1']:.3f} "  # 回報這一步的評估結果：top-1／5／20、各局數帶與加權值
            f"/ {x['top5']:.3f} / {x['top20']:.3f}; by games "  # top-5、top-20 的數值與局數帶標題
            + "  ".join(f"{lo}+ {('-' if b is None else format(b, '.3f'))}" for (lo, hi), b in zip(BANDS, x["by_band"]))  # 各局數帶的 top-1，沒有資料時印 -
            + f"; weighted by rows {x['top1w']:.3f}"  # 列數加權的 top-1
            + (f"; unseen players ({res['unseen']['n']}) top-1 {res['unseen']['top1']:.3f}" if "unseen" in res else ""))  # 有沒看過的玩家時附上他們的 top-1
        return res, player_protos  # 回傳評估結果與原型

    net.train()  # 網路切到訓練模式
    episode_index = np.arange(P_EP)  # episode 內的玩家序號，當交叉熵的類別
    loss_sum = acc_sum = tbk = 0.0  # 累計損失、批內正確率與全體玩家正確率歸零
    aux_loss_steps = 0  # 全體玩家損失的累計步數歸零
    t_last = time.time()  # 計算每步速度的起算時間
    ev_steps = set(range(base.EVAL_EVERY, steps + 1, base.EVAL_EVERY)) | {steps}  # 排定評估的步數：每 EVAL_EVERY 步與最後一步
    for step in range(start, steps):  # 主訓練迴圈
        if bank_kind != "none" and step >= warm_b and (bank is None  # 暖身後啟用全體玩家損失；proto 模式每 refresh 步重算
                or (bank_kind == "proto" and (step - warm_b) % refresh == 0)):  # 或 proto 模式剛好到重算的步數
            t_r = time.time()  # 記下重算原型的開始時間
            bank, bnorm = train_protos()  # 重算全體玩家的原型與平均向量長度
            if bank_kind == "param" and learned_centres is None:  # param 模式第一次啟用
                learned_centres = torch.nn.Parameter(bank.clone())  # 以原型初始化可學中心
                opt_c = torch.optim.SGD([learned_centres], lr=0.1, momentum=0.9)  # 中心用自己的 SGD 更新
            log(f"  step {step}: prototypes of all players computed ({time.time() - t_r:.0f} s); mean norm of the mean "  # 回報重算原型的耗時與平均向量長度
                f"vector {float(bnorm[has].mean()):.3f}")  # 訊息後半：平均向量長度的平均值
            t_last += time.time() - t_r  # 把這段耗時從每步速度的計時中扣掉
        episode_players = rng.choice(train_players, P_EP, replace=False, p=p_pl)  # 依抽人機率選出本 episode 的玩家，不重複
        u = rng.random((P_EP, max_games))  # 每位玩家每個局位置的隨機排序鍵
        u[np.arange(max_games)[None] >= cnt[episode_players][:, None]] = 2.0  # 超出該玩家局數的空位設為 2，確保排在最後
        rows = tab[episode_players[:, None], np.argsort(u, axis=1)[:, :M_EP]].reshape(-1)  # 每位玩家取排序鍵最小的 M_EP 局，即隨機取局
        cls_t = np.repeat(episode_players, M_EP)  # 每局對應的玩家類別，供全體玩家損失使用
        pos = G["POS"][rows].astype(np.int64)  # 這批局的落點座標
        pos = SYM[int(rng2.integers(0, 8))][pos]  # 落點座標隨機套用八種對稱之一
        gl = to_tensor(G["GL"][rows])  # 這批局的主幹向量轉成 GPU 張量
        if mask > 0:  # 遮手擴增
            hit = torch.rand(len(rows), base.T_MAX, device=dev) < torch.rand(len(rows), 1, device=dev) * mask  # 每局抽一個 0 到 mask 之間的比例，逐手決定是否遮掉
            gl = torch.where(hit[..., None], net.mu.to(gl.dtype)[None, None], gl)  # 被遮的手換成輸入的平均向量
        with torch.autocast("cuda", dtype=torch.bfloat16):  # 以 bf16 前向
            game_vecs = net(gl, to_tensor(pos), to_tensor(G["MOV"][rows].astype(np.int64)),  # 每局本人方的單位向量
                to_tensor(G["LEN"][rows].astype(np.int64)), to_tensor(G["SUBJ"][rows].astype(np.int64)))  # 每局的手數長度與本人方標記
        game_vecs = game_vecs.float()  # bf16 的輸出轉回 float32 再算相似度
        player_game_vecs = game_vecs.reshape(P_EP, M_EP, D_OUT)  # 排成 [玩家, 局, 維度]，以便依玩家加總
        tot = player_game_vecs.sum(1)  # 每位玩家本批各局向量的總和，即 episode 內的原型
        sim_scale = net.log_scale.exp()  # 可學的相似度尺度
        logits = sim_scale * game_vecs @ nn_functional.normalize(tot, dim=-1).T  # 每局對 episode 內各玩家原型的相似度
        own = sim_scale * (player_game_vecs * nn_functional.normalize(tot[:, None] - player_game_vecs, dim=-1)).sum(  # 對自己原型的相似度，原型先排除本局（留一）
            -1).reshape(-1)  # 沿向量維度加總後攤平成一維
        tgt = to_tensor(np.repeat(episode_index, M_EP))  # 每局的正解：所屬玩家在 episode 內的序號
        logits = logits.scatter(1, tgt[:, None], own[:, None])  # 把自己那一欄換成留一後的相似度
        loss = nn_functional.cross_entropy(logits, tgt)  # episode 內的交叉熵損失
        acc = float((logits.argmax(1) == tgt).float().mean())  # 批內 top-1 正確率
        if bank is not None:  # 全體玩家損失已啟用
            w = min(1.0, (step - warm_b) / max(ramp_b, 1))  # 全體玩家損失的權重，在 ramp_b 步內升到 1
            ct = to_tensor(cls_t)  # 每局的玩家類別轉成 GPU 張量
            if bank_kind == "param":  # 可學中心
                cos = game_vecs @ nn_functional.normalize(learned_centres, dim=-1).T  # 每局對全部可學中心的餘弦
                own_c = cos.gather(1, ct[:, None])[:, 0]  # 取出對自己中心的餘弦
            else:  # 原型記憶庫
                cos = game_vecs @ bank.T  # 每局對全部玩家原型的餘弦
                own_c = (game_vecs * nn_functional.normalize((cnt_t[ct] * bnorm[ct])[:, None] * bank[ct] - game_vecs,  # 自己那一欄改用排除本局後的原型來算
                        dim=-1)).sum(-1)  # 正規化的維度，再沿向量維度加總
            cos = cos.scatter(1, ct[:, None], (own_c - margin)[:, None]).masked_fill(~has[None], -1e4)  # 自己那一欄減去間隔，並遮掉沒有原型的類別
            loss = loss + w * nn_functional.cross_entropy(sim_scale * cos, ct)  # 全體玩家的交叉熵依權重加進總損失
            tbk += float((cos.argmax(1) == ct).float().mean())  # 累計全體玩家分類的 top-1
            aux_loss_steps += 1  # 累計有全體玩家損失的步數
        opt.zero_grad(set_to_none=True)  # 清除網路的梯度
        if opt_c is not None:  # 有可學中心時
            opt_c.zero_grad(set_to_none=True)  # 也清除中心的梯度
        loss.backward()  # 反向傳播算出梯度
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # 梯度範數裁剪到 1.0
        opt.step()  # 更新網路權重
        sched.step()  # 學習率排程前進一步
        if opt_c is not None:  # 有可學中心時
            for g_ in opt_c.param_groups:  # 中心的學習率
                g_["lr"] = 0.1 * fac(step)  # 與網路同一個排程
            opt_c.step()  # 更新中心
        if bank is not None and bank_kind == "proto":  # 原型記憶庫模式
            with torch.no_grad():  # 不算梯度
                plt_ = to_tensor(episode_players)  # 本批玩家的索引轉成 GPU 張量
                bank[plt_] = nn_functional.normalize(EMA * bank[plt_] + (1 - EMA)  # 以 EMA 把本批的平均向量併入這些玩家的原型
                    * nn_functional.normalize(player_game_vecs.detach().mean(1), dim=-1), dim=-1)  # 本批各玩家平均向量的單位化，結果再單位化
        loss_sum += float(loss.detach())  # 累計損失，供每 500 步回報
        acc_sum += acc  # 累計批內正確率
        if (step + 1) % 500 == 0:  # 每 500 步回報一次
            log(f"  step {step + 1}/{steps}: loss {loss_sum / 500:.4f}, episode top-1 {acc_sum / 500:.3f}"  # 回報 500 步的平均損失、正確率、尺度與每步秒數
                + (f", all-player top-1 {tbk / max(aux_loss_steps, 1):.3f} (weight "  # 有全體玩家損失時附上它的 top-1
                    f"{min(1.0, (step - warm_b) / max(ramp_b, 1)):.2f})" if aux_loss_steps else "")  # 該損失目前的權重（暖身後線性升到 1）
                + f", scale {float(sim_scale):.1f}, {(time.time() - t_last) / 500:.2f} s/step")  # 相似度尺度與每步秒數
            loss_sum = acc_sum = tbk = 0.0  # 損失與正確率的累計值歸零
            aux_loss_steps = 0  # 全體玩家損失的步數歸零
            t_last = time.time()  # 重設每步速度的起算時間
        if (step + 1) in ev_steps:  # 評估步
            res, _ = evaluate(step + 1)  # 在留出局上評估目前的網路
            hist.append(res)  # 評估結果記入歷程
            if res["seen"]["top1w"] > best["top1w"]:  # 列數加權 top-1 創新高
                best = {"top1w": res["seen"]["top1w"], "top1": res["seen"]["top1"], "step": step + 1}  # 更新最佳紀錄：加權 top-1、top-1 與步數
                best_state = {k: x.detach().cpu().clone() for k, x in net.state_dict().items()}  # 把目前的權重複製到 CPU，保存為最佳狀態
            tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")  # 暫存檔路徑，避免留下寫到一半的檢查點
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step + 1,  # 完整檢查點先寫進暫存檔，含網路、最佳化器與中心
                    "best": best, "best_state": best_state, "hist": hist,  # 最佳紀錄、最佳狀態與評估歷程
                    "Wc": None if learned_centres is None else learned_centres.detach().cpu(),  # 學到的中心（沒有時為 None）
                    "opt_c": None if opt_c is None else opt_c.state_dict()}, tmp)  # 中心的最佳化器狀態，寫到暫存路徑
            os.replace(tmp, ckpt_path)  # 寫完再替換成正式的檢查點
            t_last = time.time()  # 評估與存檔的時間不計入每步速度
    net.load_state_dict(best_state)  # 載回最佳狀態的權重
    log(f"net {v} seed {seed}: best row-weighted held-out top-1 {best['top1w']:.3f} (unweighted {best['top1']:.3f}) at "  # 回報最佳的列數加權 top-1 與所在步數
        f"step {best['step']}")  # 訊息結尾：最佳值所在的步數
    res, Pm = evaluate(best["step"])  # 以最佳狀態重算評估結果與全體玩家的原型
    j = NETS.index(v)  # 這個網路在網路清單中的位置
    mine = np.flatnonzero(query_table["net"] == j)  # 由這個網路負責的查詢
    query_vecs = np.zeros((len(mine), D_OUT), np.float32)  # 查詢向量的輸出陣列，先填 0
    tr = mine[query_table["qtest"][mine] < 0]  # 訓練資料的查詢（qtest 為負，不是測試局）
    has_game = np.array([k in gidx for k in query_table["qkey"][tr]])  # 查詢的局是否在已載入的訓練局中
    rows = np.array([gidx[k] for k in query_table["qkey"][tr][has_game]], dtype=np.int64)  # 找得到的查詢對應的訓練局列號
    subj = np.where(query_table["side"][tr][has_game] == 1, 1 - G["SUBJ"][rows], G["SUBJ"][rows])  # 要辨識的一方：對手側取另一方
    loc = {g_: i for i, g_ in enumerate(mine)}  # 查詢列號到輸出位置的對照
    if len(rows):  # 有訓練資料的查詢時
        query_vecs[[loc[g_] for g_ in tr[has_game]]] = embed(G, rows, subj)  # 算出查詢向量
    te = mine[query_table["qtest"][mine] >= 0]  # 測試局的查詢
    if len(te):  # 有測試局的查詢時
        rows = query_table["qtest"][te].astype(np.int64)  # 測試局查詢對應的測試局列號
        subj = np.where(query_table["side"][te] == 1, 1 - Tt["SUBJ"][rows], Tt["SUBJ"][rows])  # 測試局要辨識的一方，對手側取另一方
        query_vecs[[loc[g_] for g_ in te]] = embed(Tt, rows, subj)  # 算出測試局的查詢向量並填入輸出位置
    np.savez(OUT / f"out_{tag}.npz", protos=Pm.astype(np.float32), qidx=mine, qvec=query_vecs)  # 輸出原型與查詢向量（m120 的格式）
    (OUT / f"train_{tag}.json").write_text(json.dumps(  # 寫出訓練紀錄
            {"config": cfg, "best": best, "history": hist, "final": res, "queries": int(len(mine)),  # 設定、最佳紀錄、歷程、最終評估與查詢數
                "queries_without_game": int((~has_game).sum()), "players_trained": int(len(train_players)),  # 沒有對局的查詢數與訓練玩家數
                "games": int(use.sum()), "steps": steps, "bands": BANDS, "share_rows": share.tolist()}, indent=1))  # 局數、步數、局數帶與各帶的列數占比
    tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")  # 精簡檢查點的暫存檔路徑
    torch.save({"best": best, "best_state": best_state, "hist": hist, "steps": steps, "config": cfg}, tmp)  # 只存最佳狀態、歷程與設定，不再存最佳化器
    os.replace(tmp, ckpt_path)  # 替換掉完整檢查點
    log(f"net {v} seed {seed}: outputs written ({len(mine)} queries, {int((~has_game).sum())} without a game); "  # 回報輸出完成
        f"checkpoint slimmed to the best state")  # 訊息後半：檢查點已精簡成最佳狀態


def main():  # 進入點：每張 GPU 分叉一個訓練子程序
    global OUT, CK  # 試跑時要改輸出位置
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 命令列參數
    parser.add_argument("--jobs", nargs="+", default=[], help="networks, one per GPU: 1 2 3 4 all")  # 要訓練的網路
    parser.add_argument("--seed", type=int, required=True,  # 種子（也決定輸出檔名）
        help="a seed number > 0 that results/m161p does not hold yet (it names the outputs: out_<net>_s<seed>.npz)")  # 說明文字：須為 results/m161p 尚未有的正整數
    parser.add_argument("--steps", type=int, default=40000)  # 訓練步數
    parser.add_argument("--gamma", type=float, default=1.0)  # 抽人指數 gamma：機率與局數的 gamma 次方成正比
    parser.add_argument("--bank", choices=("none", "proto", "param"), default="none")  # 全體玩家損失的種類：不用、原型記憶庫或可學中心
    parser.add_argument("--margin", type=float, default=0.0)  # 餘弦間隔
    parser.add_argument("--mask", type=float, default=0.3)  # 遮手比例的上限
    parser.add_argument("--warm-b", type=int, default=3000)  # 全體玩家損失啟用前的暖身步數
    parser.add_argument("--ramp-b", type=int, default=2000)  # 全體玩家損失的權重爬升步數
    parser.add_argument("--refresh", type=int, default=1000)  # 原型重算的間隔步數
    parser.add_argument("--smoke", action="store_true")  # 試跑開關
    args = parser.parse_args()  # 解析參數
    t0 = time.time()  # 主程序的起算時間
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附上經過秒數的紀錄函式
    base.FULL, base.EXT, base.OUT, base.VAR = True, None, OUT, "S6"  # 設定 m88 的載入器：含 M90 抽出的局、不加外部帳號，變體名 S6
    nets = [-1 if x == "all" else int(x) for x in args.jobs]  # 解析網路清單，all 代表看全體玩家的網路 -1
    assert nets and len(set(nets)) == len(nets) and all(v in base.NETS for v in nets) and args.seed > 0, args.jobs  # 檢查網路不重複、都在清單內，且種子大於 0
    train_kwargs = dict(gamma=args.gamma, bank_kind=args.bank, margin=args.margin,  # 傳給訓練函式的超參數
        mask=args.mask, warm_b=args.warm_b, ramp_b=args.ramp_b, refresh=args.refresh)  # 遮手比例、暖身與升權步數、原型重算間隔
    if args.smoke:  # 試跑絕不碰正式輸出
        OUT, CK = ROOT / "results/m161p_smoke", WORK_ROOT / "m161p_ckpt_smoke"  # 改用試跑的輸出資料夾與檢查點資料夾
        base.OUT = OUT  # m88 載入器的輸出位置也改成試跑資料夾
        base.EVAL_EVERY = 40  # 評估間隔縮短為 40 步
        train_kwargs.update(warm_b=20, ramp_b=20, refresh=20)  # 暖身、爬升與原型重算間隔都縮短為 20 步
    gpus = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if x.strip()]  # 這個工作可用的 GPU 編號清單
    assert len(gpus) >= len(nets), f"{len(nets)} trainers need as many GPUs, got {gpus}"  # 每個網路要一張 GPU，不夠就停止
    jid = os.environ.get("SLURM_JOB_ID", "local")  # Slurm 工作編號，用於紀錄檔名
    steps = 80 if args.smoke else args.steps  # 訓練步數，試跑時只跑 80 步
    train_games, test_games = base.load_games(args.smoke, log)  # 分叉前先載入全部訓練局與測試局，子程序共用
    kids = {}  # 子程序 pid 到網路編號的對照
    for gpu_slot, net_id in enumerate(nets):  # 每個網路分叉一個子程序
        try:  # 嘗試分叉
            pid = os.fork()  # 分叉
        except OSError as e:  # 分叉失敗
            log(f"could not start net {net_id}: {e}")  # 回報這個網路的子程序無法啟動
            break  # 停止再分叉其餘網路
        if pid == 0:  # 子程序
            code = 0  # 結束碼
            try:  # 執行訓練
                os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[gpu_slot])  # 只看得到分配給它的 GPU
                out = open(ROOT / f"logs/nano4/m161p_net{net_id}_s{args.seed}-{jid}.log", "a", buffering=1)  # 開啟這個網路自己的紀錄檔（附加、逐行寫出）
                os.dup2(out.fileno(), 1)  # 標準輸出的檔案描述元導向紀錄檔
                os.dup2(out.fileno(), 2)  # 標準錯誤的檔案描述元也導向紀錄檔
                sys.stdout = sys.stderr = out  # Python 層的輸出與錯誤物件也換成紀錄檔
                t1 = time.time()  # 這個網路的訓練起算時間
                train_one(net_id, args.seed, train_games, test_games, steps,  # 訓練這個網路，紀錄附上它自己的經過秒數
                    lambda s: print(f"{s} ({time.time() - t1:.0f} s)", flush=True), **train_kwargs)  # 紀錄函式（附經過秒數）與超參數
            except BaseException:  # noqa: BLE001  任何錯誤都記錄下來
                import traceback  # 印出錯誤堆疊用
                traceback.print_exc()  # 印出錯誤堆疊到紀錄檔
                code = 1  # 結束碼設為 1，標記這個網路失敗
            finally:  # 不論成敗
                sys.stdout.flush()  # 結束前先把紀錄寫出
                os._exit(code)  # 子程序直接結束，不執行父程序的後續程式
        kids[pid] = net_id  # 父程序記下子程序對應的網路
        log(f"started net {net_id} seed {args.seed} on GPU {gpus[gpu_slot]} (pid {pid})")  # 回報已啟動的網路、GPU 與 pid
    bad = 0  # 失敗的子程序數
    while kids:  # 等待全部子程序結束
        pid, status = os.wait()  # 等待並收回一個結束的子程序
        net_id = kids.pop(pid)  # 找出它是哪個網路，並從等待名單移除
        bad += status != 0  # 結束狀態不為 0 就計入失敗數
        log(f"net {net_id} finished with status {status}")  # 記錄這個網路的結束狀態
    for net_id in nets:  # 彙整各網路的結果
        f = OUT / f"train_{net_id}_s{args.seed}.json"  # 訓練紀錄檔
        if f.exists():  # 有寫出時
            d = json.load(open(f))  # 讀入這個網路的訓練紀錄
            print(f"  net {net_id} seed {args.seed}: best {d['best']}; "  # 印出最佳紀錄與各評估步的 top-1、加權 top-1
                + "  ".join(f"{h['step'] // 1000}k: {h['seen']['top1']:.3f} / weighted {h['seen']['top1w']:.3f}"  # 各評估步的 top-1 與加權 top-1
                    for h in d["history"]))  # 走遍訓練紀錄的評估歷程
    sys.exit(1 if bad else 0)  # 有子程序失敗就以 1 結束


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
