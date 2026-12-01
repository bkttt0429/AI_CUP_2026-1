#!/usr/bin/env python
"""Section 4M M161 production, second recipe (2026-11-15): by-games sampling + 16 games per player + the wider network + learned
class centres (design doc M161, "final recipe").

As m161p_prod.py (players drawn with probability proportional to games ** gamma, m120's cross-fit scheme and file layout), with
  the episode shape and the network size as options (--ep 128 16: only players with >= 16 games are trained; --size 512 2048),
  learned centres for the players the network trains on (--centres 1): after `warm_b` steps the centres start from the
  prototypes of the current network and are trained with plain SGD (lr 0.1 x the schedule, momentum 0.9) through one more loss,
  every game against the centres of all trained players (weight ramped over `ramp_b` steps); pilot M161b-h,
  outputs: out_<net>_s<seed>.npz with protos (prototypes, as before), centres (unit vectors, zero rows for the players without
  one) and has_centre; train_<net>_s<seed>.json; a slim checkpoint with best_state (and best_centres).
The best state is the one with the highest row-weighted held-out top-1 of the PROTOTYPE matching on the players trained on.

  sbatch -p 16gpus --gres=gpu:8 -c 96 ... run.sbatch python -I scripts/m_series/m161q_prod.py --jobs 1:30 2:30 3:30 4:30 all:30 1:31 2:31 3:31 --steps 40000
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
import m161p_prod as m61p  # noqa: E402  M161p 的分帶彙整函式 band_summary（本檔沿用）

WORK_ROOT = Path(os.environ.get("AICUP_WORK", "/work/u2507115"))  # 叢集上不放進儲存庫的大型檔案根目錄；可用環境變數 AICUP_WORK 覆寫

OUT, CK = ROOT / "results/m161q", WORK_ROOT / "m161q_ckpt"  # 輸出資料夾與檢查點資料夾
BANDS = [(1, 30), (30, 100), (100, 300), (300, 1000), (1000, 10 ** 9)]  # 依玩家局數分帶報告 top-1


def train_one(v, seed, G, Tt, steps, log, gamma=1.0, centres=True, mask=0.3, warm_b=3000, ramp_b=2000, lr_c=0.1):  # 訓練一個網路（含可學中心）並寫出輸出
    import torch  # 在子程序內才匯入 torch
    nn_functional = torch.nn.functional  # torch 函式介面的簡稱
    OUT.mkdir(parents=True, exist_ok=True)  # 建立輸出資料夾
    CK.mkdir(parents=True, exist_ok=True)  # 建立檢查點資料夾
    dev = "cuda"  # 訓練裝置固定用 GPU
    tag = f"{v}_s{seed}"  # 這個訓練的檔名標籤（網路與種子）
    P_EP, M_EP, D_OUT, NETS = base.P_EP, base.M_EP, base.D_OUT, base.NETS  # 每個 episode 的玩家數與每人局數、輸出維度、網路清單
    cfg = dict(gamma=gamma, centres=bool(centres), mask=mask, warm_b=warm_b, ramp_b=ramp_b, lr_c=lr_c,  # 這次訓練的設定（含 episode 形狀與網路大小）
        episode=[P_EP, M_EP], min_games=base.MIN_GAMES, width=base.D, ffn=base.FFN, layers=base.LAYERS)  # episode 形狀、最少局數與網路寬度、層數
    log(f"net {v} seed {seed} {cfg}: {steps} steps; GPU {torch.cuda.get_device_name(0)}")  # 記錄設定與 GPU
    query_table = np.load(base.CACHE / "queries.npz")  # 讀入查詢表
    players = query_table["players"]  # 候選玩家清單
    pidx = {p: i for i, p in enumerate(players)}  # 玩家編號到索引的對照
    num_players = len(players)  # 候選玩家數
    held = set(json.load(open(base.M82 / "held_keys.json")))  # 留出局的局鍵集合
    owner = np.array([pidx[p] for p in G["pid"]])  # 每局的擁有者（玩家索引）
    is_held = np.array([k in held for k in G["key"]])  # 每局是否為留出局
    gidx = {k: i for i, k in enumerate(G["key"])}  # 局鍵到列號的索引
    use = ~is_held & (G["fold"] != v)  # 訓練用的局：排除留出局與折 v 的玩家
    cnt = np.bincount(owner[use], minlength=num_players)  # 每位玩家的訓練局數
    train_players = np.flatnonzero(cnt >= base.MIN_GAMES)  # 可訓練的玩家：局數達到最少局數
    max_games = int(cnt.max())  # 單一玩家最多的訓練局數，當列號表的寬度
    all_rows = np.flatnonzero(use)  # 全部訓練局的列號
    idx = np.flatnonzero(use)  # 訓練局的列號
    o = owner[idx]  # 這些訓練局的擁有者
    order = np.argsort(o, kind="stable")  # 依擁有者做穩定排序的順序
    idx, o = idx[order], o[order]  # 列號與擁有者都排成同一玩家相連
    pos_ = np.arange(len(o)) - np.searchsorted(o, o, side="left")  # 每局在自己玩家之內排第幾
    tab = np.full((num_players, max_games), -1, np.int64)  # 每位玩家的訓練局列號表，空位填 -1
    tab[o, pos_] = idx  # 把各局列號填進所屬玩家那一列，供抽樣
    p_pl = cnt[train_players].astype(np.float64) ** float(gamma)  # 抽人機率：局數的 gamma 次方
    p_pl /= p_pl.sum()  # 抽人機率正規化成總和為 1
    trained = np.zeros(num_players, bool)  # 有訓練玩家的遮罩，先全部設為否
    trained[train_players] = True  # 標記有訓練（因而有中心）的玩家
    log(f"players trained {len(train_players)} (>= {base.MIN_GAMES} games; they hold "  # 回報訓練規模、所占列數與局數多的玩家比例
        f"{float(cnt[train_players].sum() / max(cnt.sum(), 1)):.3f} of the rows), games {int(use.sum())}; classes with a prototype {int((cnt > 0).sum())}; share of an episode's games from players with >= 300 games {float(p_pl[cnt[train_players] >= 300].sum()):.3f}")  # 列數占比、局數、有原型的類別數與 300 局以上玩家的占比
    rng = np.random.default_rng(1610 + v + 1000 * seed)  # 依網路與種子固定的抽樣亂數
    rng2 = np.random.default_rng(161000 + 10 * (v + 1) + seed)  # 另一組固定亂數，專供抽選盤面對稱
    torch.manual_seed(1610 + v + 1000 * seed)  # 固定 torch 的亂數種子
    net = base.build_model().to(dev)  # 建立序列模型並移到 GPU
    sample = G["GL"][rng.choice(all_rows, min(4000, len(all_rows)), replace=False)].astype(np.float32)  # 隨機抽最多 4000 局的輸入當樣本
    flat = sample.reshape(-1, 128)  # 攤平成逐手的 128 維向量
    flat = flat[np.abs(flat).sum(1) > 0]  # 去掉全為 0 的補白位置
    net.mu.copy_(torch.as_tensor(flat.mean(0)))  # 把輸入的平均寫入網路
    net.sd.copy_(torch.as_tensor(flat.std(0) + 1e-6))  # 把輸入的標準差寫入網路（加小量避免除以 0）
    del sample, flat  # 釋放樣本占用的記憶體
    opt = torch.optim.AdamW(net.parameters(), lr=base.LR, weight_decay=base.WD)  # AdamW 最佳化器
    fac = lambda s: min(1.0, (s + 1) / base.WARM) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))  # noqa: E731  學習率倍率：線性暖身後接餘弦衰減
    sched = torch.optim.lr_scheduler.LambdaLR(opt, fac)  # 依這個倍率調整學習率的排程
    best = {"top1w": -1.0, "top1": -1.0, "step": -1}  # 最佳紀錄：加權與未加權 top-1 及所在步數
    best_state = None  # 最佳狀態的網路權重，尚未取得
    best_wc = None  # 最佳中心，尚未取得
    hist = []  # 各次評估的紀錄
    to_tensor = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731  把陣列轉成 GPU 張量的函式
    SYM = sym_table()  # 八種盤面對稱的座標對照表
    trained_t = to_tensor(trained)  # 有訓練玩家的遮罩轉成 GPU 張量
    learned_centres = opt_c = None  # 可學中心與它的最佳化器，暖身結束前為空
    ckpt_path = CK / f"ckpt_{tag}.pt"  # 檢查點路徑
    start = 0  # 起始步數，沒有檢查點時從 0 開始
    if ckpt_path.exists():  # 有檢查點時接續
        ckpt_data = torch.load(ckpt_path, map_location=dev, weights_only=False)  # 讀入檢查點
        if "opt" in ckpt_data:  # 訓練途中的完整檢查點
            net.load_state_dict(ckpt_data["net"])  # 還原網路權重
            opt.load_state_dict(ckpt_data["opt"])  # 還原最佳化器狀態
            sched.load_state_dict(ckpt_data["sched"])  # 還原學習率排程
            start = ckpt_data["step"]  # 從檢查點記錄的步數接續
            best = ckpt_data["best"]  # 還原最佳紀錄
            best_state = ckpt_data["best_state"]  # 還原最佳狀態的網路權重
            best_wc = ckpt_data.get("best_wc")  # 還原最佳中心
            hist = ckpt_data.get("hist", [])  # 還原評估紀錄
            if ckpt_data.get("Wc") is not None:  # 有可學中心時
                learned_centres = torch.nn.Parameter(ckpt_data["Wc"].to(dev))  # 還原中心並設為可學參數
                opt_c = torch.optim.SGD([learned_centres], lr=lr_c, momentum=0.9)  # 重建中心的 SGD（動量 0.9）
                opt_c.load_state_dict(ckpt_data["opt_c"])  # 還原中心 SGD 的狀態
            log(f"resumed at step {start}, best so far {best}")  # 回報接續位置
        else:  # 已完成訓練的精簡檢查點：只重寫輸出
            start = steps  # 起始步數設為總步數，跳過訓練
            best = ckpt_data["best"]  # 取用檢查點中的最佳紀錄
            best_state = ckpt_data["best_state"]  # 直接用檢查點的最佳狀態
            best_wc = ckpt_data.get("best_wc")  # 直接用檢查點的最佳中心
            hist = ckpt_data.get("hist", [])  # 取回先前的評估紀錄
            log(f"finished checkpoint found, best {best}")  # 回報找到已完成的檢查點

    def embed(src, rows, subj):  # 對指定的局與一方算出身分向量
        return base.embed_games(src, rows, subj, net, to_tensor, D_OUT)  # 本體在 m88_seqid.py 的 embed_games（重複函式合併後的共用版本）

    def train_protos():  # 以目前的網路算出全體訓練玩家的單位原型
        E = embed(G, all_rows, G["SUBJ"][all_rows])  # 全部訓練局本人方的身分向量
        S = np.zeros((num_players, D_OUT))  # 每位玩家的向量和，先填 0
        np.add.at(S, owner[all_rows], E)  # 把每局向量加到擁有者那一列
        S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12)  # 正規化成單位向量，即各玩家的原型
        return to_tensor(S.astype(np.float32))  # 回傳 GPU 上的原型

    def unit_centres(centre_weights):  # 中心轉成單位向量
        """Unit centre vectors [num_players, D_OUT] (numpy), zero rows for the players without a centre."""
        Wn = nn_functional.normalize(centre_weights.detach().float(), dim=-1).cpu().numpy().astype(np.float32)  # 中心正規化成單位向量並轉成 numpy
        Wn[~trained] = 0.0  # 沒有訓練的玩家清為 0
        return Wn  # 回傳中心

    held_rows = np.array([gidx[k] for k in query_table["qkey"][2 * int(query_table["Q"]):2  # 留出本人局在訓練局陣列中的列號
                * int(query_table["Q"]) + int(query_table["H"])] if k in gidx], dtype=np.int64)  # 切片終點（Q 之後 H 筆），只留在索引中的鍵
    if not len(held_rows):  # 試跑時可能沒有留出局
        held_rows = np.flatnonzero(~is_held)[:8]  # 改用前 8 局代替
    h_truth = owner[held_rows]  # 留出局的真實玩家
    seen = (G["fold"][held_rows] != v) | (len(held_rows) <= 8)  # 該玩家是否訓練過（不在折 v）；試跑的代用局一律算訓練過
    band = np.array([next((k for k, (lo, hi) in enumerate(BANDS) if lo <= n < hi), 0) for n in cnt[h_truth]])  # 真實玩家依訓練局數所屬的局數帶
    share = np.array([cnt[(cnt >= lo) & (cnt < hi)].sum() for lo, hi in BANDS]) / max(cnt.sum(), 1)  # 各局數帶的列數占比

    def summary(similarity, sel):  # 彙整一組留出局的認人準度
        return m61p.band_summary(similarity, sel, band, h_truth, held_rows, share)  # 本體在 m161p_prod.py 的 band_summary（重複函式合併後的共用版本）

    def line(x):  # 把一組評估結果排成一行文字
        return (f"top-1 / top-5 / top-20 {x['top1']:.3f} / {x['top5']:.3f} / {x['top20']:.3f}; by games "  # top-1／5／20、各局數帶與列數加權的 top-1
            + "  ".join(f"{lo}+ {('-' if b is None else format(b, '.3f'))}" for (lo, hi), b in zip(BANDS, x["by_band"]))  # 各局數帶的 top-1，沒有資料時印 -
            + f"; weighted by rows {x['top1w']:.3f}")  # 列數加權的 top-1

    def evaluate(step, centre_weights):  # 評估：留出本人局對原型，有中心時也對中心
        rows = np.flatnonzero(~is_held & (owner < num_players))  # 全部非留出局的列號
        E = embed(G, rows, G["SUBJ"][rows])  # 這些局本人方的身分向量
        player_protos = np.zeros((num_players, D_OUT))  # 每位玩家的原型，先填 0
        np.add.at(player_protos, owner[rows], E)  # 把每局向量加到擁有者的原型
        player_protos /= np.maximum(np.linalg.norm(player_protos, axis=1, keepdims=True), 1e-12)  # 原型正規化成單位向量
        Eh = embed(G, held_rows, G["SUBJ"][held_rows])  # 留出局的身分向量
        S = Eh @ player_protos.T  # 留出局對每位玩家原型的相似度
        res = {"step": step}  # 評估結果，先記下步數
        for nm, sel in (("seen", seen), ("unseen", ~seen)):  # 訓練過與沒訓練過的玩家分開報告
            if sel.any():  # 有這類留出局時
                res[nm] = summary(S, sel)  # 存入彙整
        log(f"  step {step}: held-out own games, players trained on ({res['seen']['n']}), prototypes: "  # 回報原型比對的結果
            + line(res["seen"]) + (f"; unseen players ({res['unseen']['n']}) top-1 {res['unseen']['top1']:.3f}"  # 看過的玩家的結果，再接沒看過玩家的 top-1
                if "unseen" in res else ""))  # 只有在有沒看過的玩家時才附上
        if centre_weights is not None:  # 有中心時
            Sc = Eh @ unit_centres(centre_weights).T  # 留出局對單位中心的相似度
            Sc[:, ~trained] = -2.0  # 沒有中心的玩家設為 -2，排除在比對之外
            res["centres"] = summary(Sc, seen)  # 彙整訓練過的玩家以中心比對的準度
            log(f"  step {step}: held-out own games, players trained on ({res['centres']['n']}), learned centres: "  # 另外回報中心比對的結果
                + line(res["centres"]))  # 接上中心比對的各項數值
        return res, player_protos  # 回傳評估結果與原型

    net.train()  # 網路切到訓練模式
    episode_index = np.arange(P_EP)  # episode 內的玩家序號
    loss_sum = acc_sum = tbk = 0.0  # 損失、episode 正確率與中心正確率的累計歸零
    aux_loss_steps = 0  # 中心損失的批數歸零
    t_last = time.time()  # 計算每步速度的起算時間
    ev_steps = set(range(base.EVAL_EVERY, steps + 1, base.EVAL_EVERY)) | {steps}  # 排定評估的步數，最後一步必評
    for step in range(start, steps):  # 主訓練迴圈
        if centres and step >= warm_b and learned_centres is None:  # 暖身結束時建立可學中心
            t_r = time.time()  # 記下建立中心的開始時間
            learned_centres = torch.nn.Parameter(train_protos().clone())  # 以當下的原型初始化中心
            opt_c = torch.optim.SGD([learned_centres], lr=lr_c, momentum=0.9)  # 中心用 SGD 更新（動量 0.9）
            log(f"  step {step}: centres started from the prototypes of {int(trained.sum())} players "  # 回報中心已由原型建立與耗時
                f"({time.time() - t_r:.0f} s)")  # 訊息後半：建立中心的耗時
            t_last += time.time() - t_r  # 把這段耗時從每步速度的計時中扣掉
        pl = rng.choice(train_players, P_EP, replace=False, p=p_pl)  # 依抽人機率不重複地選出 P_EP 位玩家
        u = rng.random((P_EP, max_games))  # 每位玩家的每個局位各抽一個亂數
        u[np.arange(max_games)[None] >= cnt[pl][:, None]] = 2.0  # 超出該玩家局數的空位設為 2，確保不被選到
        rows = tab[pl[:, None], np.argsort(u, axis=1)[:, :M_EP]].reshape(-1)  # 每位取亂數最小的 M_EP 局，得到這一批的列號
        cls_t = np.repeat(pl, M_EP)  # 每局所屬玩家的索引，供中心損失當目標
        pos = G["POS"][rows].astype(np.int64)  # 這一批局的落點座標
        pos = SYM[int(rng2.integers(0, 8))][pos]  # 落點座標隨機套用八種對稱之一
        gl = to_tensor(G["GL"][rows])  # 這一批局的逐手輸入向量移到 GPU
        if mask > 0:  # 遮手擴增
            hit = torch.rand(len(rows), base.T_MAX, device=dev) < torch.rand(len(rows), 1, device=dev) * mask  # 每局抽一個不超過 mask 的比例，依此標出要遮的手
            gl = torch.where(hit[..., None], net.mu.to(gl.dtype)[None, None], gl)  # 被遮的手換成輸入的平均向量
        with torch.autocast("cuda", dtype=torch.bfloat16):  # 以 bf16 前向
            game_vecs = net(gl, to_tensor(pos), to_tensor(G["MOV"][rows].astype(np.int64)),  # 每局本人方的單位向量
                to_tensor(G["LEN"][rows].astype(np.int64)), to_tensor(G["SUBJ"][rows].astype(np.int64)))  # 每局的手數長度與本人方標記
        game_vecs = game_vecs.float()  # 轉回 float32 以計算損失
        ze = game_vecs.reshape(P_EP, M_EP, D_OUT)  # 排成（玩家、每人局數、維度）的形狀
        tot = ze.sum(1)  # 每位玩家在 episode 內的向量和
        sim_scale = net.log_scale.exp()  # 可學的相似度縮放係數
        logits = sim_scale * game_vecs @ nn_functional.normalize(tot, dim=-1).T  # 每局對 episode 內各玩家原型的相似度
        own = sim_scale * (ze * nn_functional.normalize(tot[:, None] - ze, dim=-1)).sum(-1).reshape(-1)  # 對自己原型的相似度：原型排除本局（留一）
        tgt = to_tensor(np.repeat(episode_index, M_EP))  # 每局的正解：所屬玩家在 episode 內的序號
        logits = logits.scatter(1, tgt[:, None], own[:, None])  # 把自己那一欄換成留一的相似度
        loss = nn_functional.cross_entropy(logits, tgt)  # episode 內的交叉熵
        acc = float((logits.argmax(1) == tgt).float().mean())  # 批內 top-1 正確率
        if learned_centres is not None:  # 中心已啟用
            w = min(1.0, (step - warm_b) / max(ramp_b, 1))  # 中心損失的權重，暖身後逐步升到 1
            ct = to_tensor(cls_t)  # 每局所屬玩家的索引轉成 GPU 張量
            cos = (game_vecs @ nn_functional.normalize(learned_centres, dim=-1).T).masked_fill(~trained_t[None], -1e4)  # 每局對全部中心的餘弦相似度，沒有中心的玩家遮掉
            loss = loss + w * nn_functional.cross_entropy(sim_scale * cos, ct)  # 加上每一局對全部訓練玩家中心的交叉熵
            tbk += float((cos.argmax(1) == ct).float().mean())  # 累計對全部中心的 top-1 正確率
            aux_loss_steps += 1  # 中心損失的批數加一
        opt.zero_grad(set_to_none=True)  # 清除網路的梯度
        if opt_c is not None:  # 有可學中心時
            opt_c.zero_grad(set_to_none=True)  # 也清除中心的梯度
        loss.backward()  # 反向傳播
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # 梯度裁剪到範數 1.0
        opt.step()  # 更新網路權重
        sched.step()  # 學習率排程前進一步
        if opt_c is not None:  # 有可學中心時
            for g_ in opt_c.param_groups:  # 中心的學習率
                g_["lr"] = lr_c * fac(step)  # lr_c 乘上與網路相同的排程
            opt_c.step()  # 更新中心
        loss_sum += float(loss.detach())  # 累計損失
        acc_sum += acc  # 累計批內正確率
        if (step + 1) % 500 == 0:  # 每 500 步回報一次
            log(f"  step {step + 1}/{steps}: loss {loss_sum / 500:.4f}, episode top-1 {acc_sum / 500:.3f}"  # 回報近 500 步的平均損失、正確率、縮放係數與速度
                + (f", top-1 against all centres {tbk / max(aux_loss_steps, 1):.3f} (weight "  # 有全體中心損失時附上它的 top-1
                    f"{min(1.0, (step - warm_b) / max(ramp_b, 1)):.2f})" if aux_loss_steps else "")  # 該損失目前的權重（暖身後線性升到 1）
                + f", scale {float(sim_scale):.1f}, {(time.time() - t_last) / 500:.2f} s/step")  # 相似度尺度與每步秒數
            loss_sum = acc_sum = tbk = 0.0  # 損失與兩種正確率的累計歸零
            aux_loss_steps = 0  # 中心損失的批數歸零
            t_last = time.time()  # 重設速度計時的起點
        if (step + 1) in ev_steps:  # 評估步
            res, _ = evaluate(step + 1, learned_centres)  # 以目前的網路與中心做評估
            hist.append(res)  # 把評估結果加入紀錄
            if res["seen"]["top1w"] > best["top1w"]:  # 原型比對的列數加權 top-1 創新高
                best = {"top1w": res["seen"]["top1w"], "top1": res["seen"]["top1"], "step": step + 1}  # 更新最佳紀錄（加權與未加權 top-1、步數）
                best_state = {k: x.detach().cpu().clone() for k, x in net.state_dict().items()}  # 保存這時的網路權重（複製到 CPU）
                best_wc = None if learned_centres is None else learned_centres.detach().cpu().clone()  # 保存這時的中心，沒有中心則為空
                if "centres" in res:  # 有中心的評估時
                    best["centres_top1w"] = res["centres"]["top1w"]  # 一併記下中心比對的加權 top-1
                    best["centres_top1"] = res["centres"]["top1"]  # 一併記下中心比對的未加權 top-1
            tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")  # 暫存檔路徑
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step + 1,  # 把完整檢查點（網路、最佳化器、排程、最佳狀態、中心）寫入暫存檔
                    "best": best, "best_state": best_state, "best_wc": best_wc, "hist": hist,  # 最佳紀錄、最佳狀態、最佳中心與評估歷程
                    "Wc": None if learned_centres is None else learned_centres.detach().cpu(),  # 學到的中心（沒有時為 None）
                    "opt_c": None if opt_c is None else opt_c.state_dict()}, tmp)  # 中心的最佳化器狀態，寫到暫存路徑
            os.replace(tmp, ckpt_path)  # 以暫存檔替換正式檢查點，避免寫到一半損毀
            t_last = time.time()  # 重設速度計時，不計入評估與存檔的時間
    net.load_state_dict(best_state)  # 載回最佳狀態
    log(f"net {v} seed {seed}: best row-weighted held-out top-1 {best['top1w']:.3f} (unweighted {best['top1']:.3f}) at "  # 回報最佳的留出局 top-1 與所在步數
        f"step {best['step']}")  # 訊息結尾：最佳值所在的步數
    res, Pm = evaluate(best["step"], None if best_wc is None else best_wc.to(dev))  # 以最佳狀態重新評估並重算原型
    j = NETS.index(v)  # 這個網路在網路清單中的位置
    mine = np.flatnonzero(query_table["net"] == j)  # 由這個網路負責的查詢
    query_vecs = np.zeros((len(mine), D_OUT), np.float32)  # 這些查詢的向量，先填 0
    tr = mine[query_table["qtest"][mine] < 0]  # 來自訓練資料的查詢
    has_game = np.array([k in gidx for k in query_table["qkey"][tr]])  # 查詢的局是否在已載入的訓練局中
    rows = np.array([gidx[k] for k in query_table["qkey"][tr][has_game]], dtype=np.int64)  # 查詢對應的局列號
    subj = np.where(query_table["side"][tr][has_game] == 1, 1 - G["SUBJ"][rows], G["SUBJ"][rows])  # 要辨識的一方：對手側取另一方
    loc = {g_: i for i, g_ in enumerate(mine)}  # 查詢列號到輸出位置的對照
    if len(rows):  # 有訓練資料的查詢時
        query_vecs[[loc[g_] for g_ in tr[has_game]]] = embed(G, rows, subj)  # 算出查詢向量
    te = mine[query_table["qtest"][mine] >= 0]  # 測試局的查詢
    if len(te):  # 有測試局的查詢時
        rows = query_table["qtest"][te].astype(np.int64)  # 測試局查詢對應的測試局列號
        subj = np.where(query_table["side"][te] == 1, 1 - Tt["SUBJ"][rows], Tt["SUBJ"][rows])  # 測試局中要辨識的一方（對手側取另一方）
        query_vecs[[loc[g_] for g_ in te]] = embed(Tt, rows, subj)  # 算出測試局的查詢向量並填入輸出位置
    extra = {} if best_wc is None else {"centres": unit_centres(best_wc.to(dev)), "has_centre": trained}  # 有中心時一併輸出中心與遮罩
    np.savez(OUT / f"out_{tag}.npz", protos=Pm.astype(np.float32), qidx=mine, qvec=query_vecs, **extra)  # 輸出原型、查詢向量與中心（m120 的格式）
    (OUT / f"train_{tag}.json").write_text(json.dumps(  # 寫出訓練紀錄
            {"config": cfg, "best": best, "history": hist, "final": res, "queries": int(len(mine)),  # 設定、最佳紀錄、歷程、最終評估與查詢數
                "queries_without_game": int((~has_game).sum()), "players_trained": int(len(train_players)),  # 沒有對局的查詢數與訓練玩家數
                "games": int(use.sum()), "steps": steps, "bands": BANDS, "share_rows": share.tolist()}, indent=1))  # 局數、步數、局數帶與各帶的列數占比
    tmp = ckpt_path.with_name(ckpt_path.name + ".tmp")  # 暫存檔路徑
    torch.save({"best": best, "best_state": best_state, "best_wc": best_wc,  # 精簡檢查點只含最佳狀態、最佳中心、紀錄與設定
            "hist": hist, "steps": steps, "config": cfg}, tmp)  # 評估歷程、步數與設定，寫到暫存路徑
    os.replace(tmp, ckpt_path)  # 以暫存檔替換原本的完整檢查點
    log(f"net {v} seed {seed}: outputs written ({len(mine)} queries, {int((~has_game).sum())} without a game; centres "  # 回報輸出完成
        f"{'saved' if extra else 'none'}); checkpoint slimmed to the best state")  # 中心是否已存，以及檢查點已精簡


def main():  # 進入點：每張 GPU 分叉一個訓練子程序
    global OUT, CK  # 先導試驗與試跑時要改輸出位置
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 命令列參數
    parser.add_argument("--jobs", nargs="+", required=True,  # 每張 GPU 一個訓練：網路:種子
        help="one trainer per GPU, NET:SEED with NET in 1 2 3 4 all (e.g. 1:30 all:30)")  # 說明文字：NET:SEED 的格式與例子
    parser.add_argument("--steps", type=int, default=40000)  # 訓練步數
    parser.add_argument("--gamma", type=float, default=1.0)  # 抽人指數 gamma
    parser.add_argument("--centres", type=int, default=1)  # 是否學中心（1 為是）
    parser.add_argument("--mask", type=float, default=0.3)  # 遮手比例
    parser.add_argument("--ep", type=int, nargs=2, default=[128, 16])  # episode 形狀：玩家數 x 每人局數
    parser.add_argument("--size", type=int, nargs=2, default=[512, 2048])  # 網路寬度與前饋層寬度
    parser.add_argument("--layers", type=int, default=8)  # 層數
    parser.add_argument("--warm-b", type=int, default=3000)  # 中心損失開始前的暖身步數
    parser.add_argument("--ramp-b", type=int, default=2000)  # 中心損失權重的爬升步數
    parser.add_argument("--out", default=None, help="sub-folder of results/m161q and of the checkpoint folder (pilots)")  # 先導試驗的子資料夾
    parser.add_argument("--smoke", action="store_true")  # 試跑開關
    args = parser.parse_args()  # 解析參數
    t0 = time.time()  # 程式開始的時間
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附上經過秒數的紀錄函式
    base.FULL, base.EXT, base.OUT, base.VAR = True, None, OUT, "S7"  # 設定 m88：含 M90 的局、不加外部帳號、輸出位置、變體名 S7
    base.P_EP, base.M_EP = args.ep  # 套用 episode 形狀（玩家數與每人局數）
    base.MIN_GAMES = max(base.MIN_GAMES, args.ep[1])  # 最少局數不少於每人局數
    base.D, base.FFN = args.size  # 套用網路寬度與前饋層寬度
    base.LAYERS = args.layers  # 套用層數
    jobs = [(-1 if x.split(":")[0] == "all" else int(x.split(":")[0]), int(x.split(":")[1])) for x in args.jobs]  # 解析「網路:種子」清單，all 代表全體玩家網路 -1
    assert len(set(jobs)) == len(jobs) and all(v in base.NETS and s > 0 for v, s in jobs), args.jobs  # 檢查清單沒有重複、網路存在且種子為正
    train_kwargs = dict(gamma=args.gamma, centres=bool(args.centres),  # 傳給訓練函式的超參數
        mask=args.mask, warm_b=args.warm_b, ramp_b=args.ramp_b)  # 遮手比例與全體中心損失的暖身、升權步數
    if args.out:  # 先導試驗用的子資料夾
        OUT, CK = OUT / args.out, CK / args.out  # 輸出與檢查點都放進子資料夾
    if args.smoke:  # 試跑絕不碰正式輸出
        OUT, CK = ROOT / "results/m161q_smoke", WORK_ROOT / "m161q_ckpt_smoke"  # 改用試跑的輸出與檢查點資料夾
        base.EVAL_EVERY = 40  # 評估間隔縮短為 40 步
        train_kwargs.update(warm_b=20, ramp_b=20)  # 中心的暖身與爬升步數都縮短為 20
    base.OUT = OUT  # 讓 m88 也使用同一個輸出位置
    gpus = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if x.strip()]  # 可用的 GPU 清單，取自 CUDA_VISIBLE_DEVICES
    assert len(gpus) >= len(jobs), f"{len(jobs)} trainers need as many GPUs, got {gpus}"  # 每個訓練要一張 GPU，不夠就中止
    jid = os.environ.get("SLURM_JOB_ID", "local")  # 工作編號，用於紀錄檔名
    steps = 80 if args.smoke else args.steps  # 訓練步數，試跑時只跑 80 步
    log(f"recipe: episode {base.P_EP} x {base.M_EP}, players with >= {base.MIN_GAMES} games, width {base.D} / "  # 回報這次的配方
        f"feed-forward {base.FFN}, {base.LAYERS} layers, {train_kwargs}; outputs {OUT}")  # 前饋寬度、層數、超參數與輸出資料夾
    train_games, test_games = base.load_games(args.smoke, log)  # 分叉前先載入全部訓練局與測試局，子程序共用
    kids = {}  # 子程序編號到（網路、種子）的對照
    for gpu_slot, (net_id, seed) in enumerate(jobs):  # 每個訓練分叉一個子程序
        try:  # 嘗試分叉
            pid = os.fork()  # 分叉
        except OSError as e:  # 分叉失敗
            log(f"could not start net {net_id} seed {seed}: {e}")  # 回報這個訓練分叉失敗
            break  # 停止再分叉其餘的訓練
        if pid == 0:  # 子程序
            code = 0  # 結束碼
            try:  # 執行訓練
                os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[gpu_slot])  # 只看得到分配給它的 GPU
                out = open(ROOT / f"logs/nano4/m161q{'_' + args.out if args.out else ''}_net{net_id}_s{seed}-{jid}.log",  # 開啟這個訓練自己的紀錄檔（逐行寫出）
                    "a", buffering=1)  # 以附加模式開啟並採行緩衝
                os.dup2(out.fileno(), 1)  # 標準輸出導向紀錄檔
                os.dup2(out.fileno(), 2)  # 標準錯誤也導向紀錄檔
                sys.stdout = sys.stderr = out  # Python 層的輸出與錯誤物件也換成紀錄檔
                t1 = time.time()  # 這個訓練的起算時間
                train_one(net_id, seed, train_games, test_games, steps,  # 訓練這個網路，紀錄附上經過秒數
                    lambda s: print(f"{s} ({time.time() - t1:.0f} s)", flush=True), **train_kwargs)  # 紀錄函式（附經過秒數）與超參數
            except BaseException:  # noqa: BLE001  任何錯誤都記錄下來
                import traceback  # 印出錯誤堆疊用
                traceback.print_exc()  # 印出錯誤堆疊
                code = 1  # 結束碼設為 1，標記失敗
            finally:  # 不論成敗
                sys.stdout.flush()  # 結束前先把輸出寫完
                os._exit(code)  # 子程序直接結束，不執行父程序的後續程式
        kids[pid] = (net_id, seed)  # 父程序記下子程序對應的網路與種子
        log(f"started net {net_id} seed {seed} on GPU {gpus[gpu_slot]} (pid {pid})")  # 回報已啟動的訓練與所用的 GPU
    bad = 0  # 失敗的子程序數
    while kids:  # 等待全部子程序結束
        pid, status = os.wait()  # 等待並收回一個結束的子程序
        net_id, seed = kids.pop(pid)  # 查出它是哪個網路與種子，並從待收名單移除
        bad += status != 0  # 狀態不為 0 時計入失敗數
        log(f"net {net_id} seed {seed} finished with status {status}")  # 記錄這個訓練的結束狀態
    for net_id, seed in jobs:  # 彙整各訓練的結果
        f = OUT / f"train_{net_id}_s{seed}.json"  # 訓練紀錄檔
        if f.exists():  # 有寫出時
            d = json.load(open(f))  # 讀入這個訓練的紀錄 JSON
            print(f"  net {net_id} seed {seed}: best {d['best']}; "  # 印出最佳紀錄與各評估步原型／中心的加權 top-1
                + "  ".join(f"{h['step'] // 1000}k: {h['seen']['top1w']:.3f}"  # 各評估步原型比對的加權 top-1
                    + (f" / centres {h['centres']['top1w']:.3f}" if "centres" in h else "") for h in d["history"]))  # 有中心時附中心的加權 top-1，走遍評估歷程
    sys.exit(1 if bad else 0)  # 有子程序失敗就以 1 結束


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主流程
