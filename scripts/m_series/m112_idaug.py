"""Section 4M M112 (2026-11-14): can the identity network be kept from memorising its training games? (design doc M112)
Diagnosis (logs of M90 / M101): on the training games the network reaches 92-98% in-episode accuracy while the held-out games of
the same players stop improving after 5,000-10,000 steps (top-1 0.29-0.30, top-20 even declining) - every training game is shown
40-120 times in exactly the same form, so the network learns "which game is this" instead of "whose play is this".
Here: the all-players network (-1), seed 3, 20,000 steps (the control repeats M101's S3c: 0.270 / 0.293 / 0.294 / 0.294 at
5k / 10k / 15k / 20k), one variant per GPU, all in one job (the games are loaded once, the trainers are forked):
  crop     every presentation is a random window of that many plies of the game (true ply indices kept), evaluation on full games
  pdrop    that share of the window's plies is hidden (padding mask)
  sym      a random one of the eight board symmetries is applied to the move coordinates (trunk vectors unchanged)
  strat    that share of the episodes takes all 256 players from one level (hard negatives: same strength)
  dropout / wd   stronger regularisation
Evaluation as in m88_seqid.py: held-out own games of the training players against the prototypes of all 8,007 (top-1 / 5 / 20).
  sbatch -p 16gpus --gres=gpu:8 -c 96 ... run.sbatch python -I scripts/m_series/m112_idaug.py [--steps 20000] [--smoke]
"""
import argparse  # 解析命令列參數
import json  # 讀取留出鍵、寫出評估紀錄
import math  # 餘弦學習率排程
import os  # fork 子行程、設定 GPU 與重導輸出
import sys  # 調整模組搜尋路徑與標準輸出
import time  # 計時
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同資料夾的實驗模組可被匯入
import m88_seqid as base  # noqa: E402  載入器、模型與常數（torch 在該模組中延後匯入）

RV = ROOT / "results/r_variants"  # 評估紀錄的輸出資料夾
VARIANTS = {  # 各變體的設定
    "v0_control": {},  # 對照組：原設定
    "v1_crop128": {"crop": 128},  # 隨機 128 手的視窗
    "v2_crop128_pdrop": {"crop": 128, "pdrop": 0.2},  # 再遮住兩成的手
    "v3_crop128_pdrop_sym": {"crop": 128, "pdrop": 0.2, "sym": True},  # 再加上隨機盤面對稱
    "v5_v3_strat": {"crop": 128, "pdrop": 0.2, "sym": True, "strat": 0.5},  # v3 加上一半 episode 同等級抽人
    "v6_v3_reg": {"crop": 128, "pdrop": 0.2, "sym": True, "dropout": 0.2, "wd": 0.1},  # v3 加上更強的正則化
    "v7_crop64_pdrop_sym": {"crop": 64, "pdrop": 0.2, "sym": True},  # 較短的 64 手視窗
    # 05:20 看過第一批評估後加入（視窗變體會丟掉開局，在完整對局上遠低於對照組）：
    "v8_sym_episode": {"sym": "episode"},  # 整個 episode 用同一個隨機對稱、完整對局（另一個工作階段的 --sym-aug）
    "v9_sym_game": {"sym": True},  # 每局各自隨機對稱、完整對局
    "v10_sym_episode_strat": {"sym": "episode", "strat": 0.5},  # episode 對稱加上同等級抽人
}  # 結束變體設定


def sym_table():  # 盤面對稱的點索引對照表（供其他實驗匯入）
    """[8, 363]: the eight board symmetries on the point index (x = p % 19, y = p // 19); 361 and 362 (pass / padding) stay."""
    p = np.arange(361)  # 棋盤上 361 個點的索引
    x, y = p % 19, p // 19  # 每個點的橫座標 x 與縱座標 y
    T = np.tile(np.arange(363), (8, 1))  # [8, 363] 的對照表，每列先設為恆等對應
    for k, (a, b_) in enumerate(((x, y), (18 - x, y), (x, 18 - y), (18 - x, 18 - y),  # 八種對稱（翻轉與轉置）
                (y, x), (18 - y, x), (y, 18 - x), (18 - y, 18 - x))):  # 後四種：先轉置再翻轉
        T[k, :361] = b_ * 19 + a  # 換算回點索引
    return T  # 回傳 [8, 363] 對照表


def run_variant(name, spec, games, gpu, steps, jid, smoke):  # 在子行程中訓練並評估一個變體
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)  # 匯入 torch 前先指定這個子行程的 GPU
    import torch  # 子行程內才匯入 torch
    from aicup.metric import LEVELS  # 10 個等級名稱
    out = open(ROOT / f"logs/nano4/m112_{name}-{jid}.log", "w", buffering=1)  # 開啟這個變體自己的紀錄檔（逐行寫出）
    os.dup2(out.fileno(), 1)  # 把行程層級的標準輸出導向紀錄檔
    os.dup2(out.fileno(), 2)  # 把行程層級的標準錯誤也導向紀錄檔
    sys.stdout = sys.stderr = out  # Python 的 stdout 與 stderr 一併指到紀錄檔
    t0 = time.time()  # 記下變體開始的時間
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附上經過秒數的紀錄函式
    base.DROP = spec.get("dropout", 0.1)  # dropout 比例寫回 base，建模型時使用（預設 0.1）
    weight_decay_coef = spec.get("wd", base.WD)  # 權重衰減，變體沒指定就沿用 base 的值
    crop = spec.get("crop", base.T_MAX)  # 視窗手數，預設為完整長度 T_MAX
    pdrop = spec.get("pdrop", 0.0)  # 隨機遮手的比例，預設不遮
    sym = spec.get("sym", False)  # 盤面對稱的方式（False、True 或 episode）
    strat = spec.get("strat", 0.0)  # 同等級抽人的 episode 比例，預設 0
    net_id, seed, dev = -1, 3, "cuda"  # 固定看全部玩家的網路 -1、種子 3，並在 GPU 上訓練
    P_EP, M_EP, D_OUT = base.P_EP, base.M_EP, base.D_OUT  # 每個 episode 的玩家數、每人局數與輸出向量維度
    log(f"variant {name}: {spec}; GPU {torch.cuda.get_device_name(0)}")  # 記錄變體與 GPU
    queries = np.load(base.CACHE / "queries.npz")  # 讀入查詢檔
    players = queries["players"]  # 訓練玩家清單
    pidx = {p: i for i, p in enumerate(players)}  # 玩家代號對應到索引
    n_players = len(players)  # 訓練玩家總數
    held = set(json.load(open(base.M82 / "held_keys.json")))  # M82 留出的對局鍵集合
    owner = np.array([pidx[p] for p in games["pid"]])  # 每局所屬玩家的索引
    is_held = np.array([k in held for k in games["key"]])  # 每局是否屬於留出對局
    gidx = {k: i for i, k in enumerate(games["key"])}  # 對局鍵對應到列號
    rk = {lv: i for i, lv in enumerate(LEVELS)}  # 等級名稱對應到索引
    plab = np.zeros(n_players, np.int64)  # 每位玩家的等級，先全部設為 0
    plab[owner] = np.array([rk[k.split(":")[0]] for k in games["key"]])  # 由對局鍵開頭的等級名稱填入每位玩家的等級
    use = ~is_held & (games["fold"] != net_id)  # 可訓練的對局：非留出且折不等於 net_id
    cnt = np.bincount(owner[use], minlength=n_players)  # 每位玩家可訓練的局數
    eligible_players = np.flatnonzero(cnt >= base.MIN_GAMES)  # 局數達 MIN_GAMES 的玩家，可抽進 episode
    max_games = int(cnt.max())  # 單一玩家的最多局數，當作對局表的寬度
    idx = np.flatnonzero(use)  # 可訓練對局的列號
    o = owner[idx]  # 這些對局各自的玩家
    order = np.argsort(o, kind="stable")  # 依玩家穩定排序的順序
    idx, o = idx[order], o[order]  # 列號與玩家都改成依玩家排好
    pos_ = np.arange(len(o)) - np.searchsorted(o, o, side="left")  # 每局在自己玩家內的序號
    tab = np.full((n_players, max_games), -1, np.int64)  # [n_players, max_games] 的表，空位先填 -1
    tab[o, pos_] = idx  # 建表：填入每位玩家的對局列號
    rng = np.random.default_rng(880 + net_id + 1000 * seed)  # 抽 episode 用的亂數，種子由 net_id 與 seed 固定
    rng2 = np.random.default_rng(112000 + sum(map(ord, name)))  # 變體專用的亂數（視窗、對稱、遮手等），種子由變體名稱決定
    torch.manual_seed(880 + net_id + 1000 * seed)  # 固定 torch 的亂數種子
    net = base.build_model().to(dev)  # 建立模型並放到 GPU
    sample = games["GL"][rng.choice(np.flatnonzero(use), min(4000, int(use.sum())), replace=False)].astype(np.float32)  # 隨機抽最多 4000 局可訓練對局的主幹向量
    flat = sample.reshape(-1, 128)  # 攤平成每手一列的 128 維向量
    flat = flat[np.abs(flat).sum(1) > 0]  # 去掉全為 0 的 padding 手
    net.mu.copy_(torch.as_tensor(flat.mean(0)))  # 把各維平均寫入模型的標準化參數
    net.sd.copy_(torch.as_tensor(flat.std(0) + 1e-6))  # 把各維標準差寫入模型（加小值避免除以 0）
    del sample, flat  # 釋放抽樣資料的記憶體
    opt = torch.optim.AdamW(net.parameters(), lr=base.LR, weight_decay=weight_decay_coef)  # AdamW 最佳化器，使用變體的權重衰減
    sched = torch.optim.lr_scheduler.LambdaLR(opt,  # 學習率排程：先線性暖身，再餘弦衰減
        lambda s: min(1.0, (s + 1) / base.WARM) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))  # 暖身比例乘上餘弦衰減係數
    to_tensor = lambda a, dt=None: torch.as_tensor(a,  # noqa: E731  陣列轉成 GPU 張量
        device=dev) if dt is None else torch.as_tensor(a, device=dev, dtype=dt)  # 沒指定型別時沿用原型別，否則轉成 dt
    SYM = sym_table()  # 八種盤面對稱的點索引對照表
    ar_c = np.arange(crop)  # 視窗內 0 到 crop-1 的位移

    def forward(gl, pos, mov, length, subj, t_start, hide):  # 支援視窗與遮罩的前向計算
        """As SeqID.forward, with the window's true ply indices and an optional mask of hidden plies."""
        B, T = pos.shape  # 批次大小與視窗手數
        tix = (t_start[:, None] + torch.arange(T, device=pos.device)[None]).clamp(max=base.T_MAX - 1)  # 視窗內每手在原局的手數（不超過 T_MAX - 1）
        x = (net.gl((gl.float() - net.mu) / net.sd) + net.pos(pos) + net.side((mov == subj[:, None]).long())  # 主幹向量、落點、是否主角方、顏色、手數與位移的嵌入相加
            + net.col(mov) + net.tpos(tix) + net.dprev(net.disp(pos, 1)) + net.down(net.disp(pos, 2)))  # 顏色、手數，以及相對上一手、同方上一手的位移嵌入
        x = torch.cat([net.cls.expand(B, -1, -1), net.norm(x)], dim=1)  # 嵌入正規化後，在前面加上 CLS
        pad = torch.arange(T + 1, device=pos.device)[None] > length[:, None]  # 超出實際長度的位置標為 padding 遮住
        if hide is not None:  # 有隨機遮手時
            pad[:, 1:] |= hide  # 一併遮住（CLS 不遮）
        return torch.nn.functional.normalize(net.head(net.enc(x, src_key_padding_mask=pad)[:, 0]).float(), dim=-1)  # 取 CLS 輸出並正規化成單位向量

    def embed(rows):  # 以評估模式計算一批對局的向量
        net.eval()  # 切換到評估模式
        res = np.zeros((len(rows), D_OUT), np.float32)  # 預先配置存放各局向量的陣列
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):  # 不記錄梯度、bf16 計算
            for i in range(0, len(rows), 1024):  # 每批 1024 局
                r = rows[i:i + 1024]  # 取出這一批的對局列號
                res[i:i + 1024] = net(to_tensor(games["GL"][r]), to_tensor(games["POS"][r].astype(np.int64)),  # 算出這批完整對局的向量並存入結果
                    to_tensor(games["MOV"][r].astype(np.int64)), to_tensor(games["LEN"][r].astype(np.int64)),  # 顏色序列與各局手數
                    to_tensor(games["SUBJ"][r].astype(np.int64))).float().cpu().numpy()  # 主角方；結果搬回 CPU 轉成陣列
        net.train()  # 切回訓練模式
        return res  # 回傳各局的向量
    held_rows = np.array([gidx[k] for k in queries["qkey"][2 * int(queries["Q"]):2  # 留出的本人對局（查詢檔中的 H 段）在 games 的列號
                * int(queries["Q"]) + int(queries["H"])] if k in gidx], dtype=np.int64)  # H 段的終點；略過不在 gidx 的鍵
    h_truth = owner[held_rows] if len(held_rows) else held_rows  # 留出局的正確玩家
    hist = []  # 歷次評估結果的清單

    def evaluate(step, train_acc):  # 留出對局的認人評估
        rows = np.flatnonzero(~is_held & (owner < n_players))  # 建原型用的非留出對局列號
        E = embed(rows)  # 這些對局的向量
        Pm = np.zeros((n_players, D_OUT))  # 每位玩家的原型，先全部設為 0
        np.add.at(Pm, owner[rows], E)  # 把每局向量加到所屬玩家的原型上
        Pm /= np.maximum(np.linalg.norm(Pm, axis=1, keepdims=True), 1e-12)  # 原型正規化成單位向量
        res = {"step": step, "train_episode_top1": train_acc}  # 這次評估的紀錄：步數與訓練 episode 的準確率
        if len(held_rows):  # 有留出對局時
            S = embed(held_rows) @ Pm.T  # 留出局對每位玩家原型的相似度
            r = (S > S[np.arange(len(held_rows)), h_truth][:, None]).sum(1)  # 正確玩家的名次：相似度高過它的玩家數
            res.update(n=int(len(held_rows)), top1=float((r == 0).mean()),  # 記下留出局數與 top-1/5/20
                top5=float((r < 5).mean()), top20=float((r < 20).mean()))  # 名次在前 5、前 20 的比例
            # 同一批留出對局，只在 255 位隨機的其他玩家中排名：可與訓練 episode 的準確率相比
            sub = np.stack([rng2.choice(n_players, 255, replace=False) for _ in range(len(held_rows))])  # 每個留出局各抽 255 位隨機玩家來比較
            res["held_top1_of_256"] = float((S[np.arange(len(held_rows))[:, None], sub]  # 256 人中的 top-1：抽到的玩家都沒贏過正確玩家的比例
                    > S[np.arange(len(held_rows)), h_truth][:, None]).sum(1).__eq__(0).mean())  # 與正確玩家的分數相比，沒人勝過才算對
            log(f"  step {step}: held-out own games ({len(held_rows)}) top-1 / top-5 / top-20 {res['top1']:.3f} / "  # 記錄評估結果
                f"{res['top5']:.3f} / {res['top20']:.3f}; among 256 random players {res['held_top1_of_256']:.3f} (training games in their episodes: {train_acc:.3f})")  # 訊息後半：top-5/20、256 人中的 top-1 與訓練準確率
        hist.append(res)  # 把這次評估結果加入歷史
        (RV / f"m112_{name}{'_smoke' if smoke else ''}.json").write_text(  # 寫出變體設定與全部評估紀錄的 JSON
            json.dumps({"spec": spec, "history": hist}, indent=1))  # 內容為 spec 與 hist，縮排一格
    net.train()  # 模型設為訓練模式
    player_slots = np.arange(P_EP)  # episode 內的玩家編號 0 到 P_EP-1，當分類目標
    loss_sum = acc_sum = 0.0  # 累計的損失與準確率，先歸零
    last_acc = 0.0  # 最近一次紀錄的 episode 準確率
    t_last = time.time()  # 上次紀錄的時間，用來算每步秒數
    every = 20 if smoke else 500  # 紀錄間隔：冒煙測試 20 步，否則 500 步
    eval_every = max(steps // 2, 1) if smoke else 5000  # 評估間隔：冒煙測試為步數的一半，否則 5000 步
    ev_steps = set(range(eval_every, steps + 1, eval_every)) | {steps}  # 要評估的步數集合，最後一步一定評估
    for step in range(steps):  # 訓練迴圈
        if strat and rng2.random() < strat:  # 這個 episode 同等級抽人
            c = int(rng2.integers(10))  # 隨機選一個等級
            cand = eligible_players[plab[eligible_players] == c]  # 該等級的可訓練玩家
            cand = cand if len(cand) >= P_EP else eligible_players[np.abs(plab[eligible_players] - c) <= 1]  # 人數不夠時放寬到相鄰等級
            pl = rng2.choice(cand, P_EP,  # 夠人就從候選抽 P_EP 位，仍不夠則從全部可訓練玩家抽
                replace=False) if len(cand) >= P_EP else rng.choice(eligible_players, P_EP, replace=False)  # 不重複抽樣；不足時改從 eligible_players 抽
        else:  # 一般 episode
            pl = rng.choice(eligible_players, P_EP, replace=False)  # 隨機抽玩家
        u = rng.random((P_EP, max_games))  # 每位玩家在每個表位置各給一個隨機數
        u[np.arange(max_games)[None] >= cnt[pl][:, None]] = 2.0  # 空位設成 2.0，排序時排到最後
        rows = tab[pl[:, None], np.argsort(u, axis=1)[:, :M_EP]].reshape(-1)  # 每人取隨機數最小的 M_EP 局，得到對局列號
        ln = games["LEN"][rows].astype(np.int64)  # 抽到的各局手數
        if crop < base.T_MAX:  # 視窗變體
            window_start = (rng2.random(len(rows)) * (np.maximum(ln - crop, 0) + 1)).astype(np.int64)  # 每局隨機選視窗的起點
            ix = window_start[:, None] + ar_c[None]  # 視窗內各手在原局的位置
            trunk_vecs, pos, mov = games["GL"][rows[:, None], ix], games["POS"][rows[:, None],  # 切出視窗內的主幹向量、落點與顏色
                ix].astype(np.int64), games["MOV"][rows[:, None], ix].astype(np.int64)  # 落點轉 int64，以及視窗內的顏色
            window_len = np.minimum(ln - window_start, crop)  # 視窗內的實際手數
        else:  # 完整對局
            window_start = np.zeros(len(rows), np.int64)  # 起點全為 0：從第 0 手開始
            trunk_vecs, pos, mov, window_len = (games["GL"][rows],  # 取完整對局的主幹向量、落點、顏色與原手數
                games["POS"][rows].astype(np.int64), games["MOV"][rows].astype(np.int64), ln)  # 落點、顏色轉 int64，視窗長度取原手數 ln
        if sym == "episode":  # 整個 episode 同一種對稱
            pos = SYM[int(rng2.integers(0, 8))][pos]  # 套用同一個對稱
        elif sym:  # 每局各自隨機對稱
            pos = SYM[rng2.integers(0, 8, len(rows))[:, None], pos]  # 每列套用自己的對稱
        hide = to_tensor(rng2.random(pos.shape) < pdrop) if pdrop else None  # 隨機遮手的遮罩
        with torch.autocast("cuda", dtype=torch.bfloat16):  # bf16 混合精度
            z = forward(to_tensor(trunk_vecs), to_tensor(pos), to_tensor(mov), to_tensor(window_len),  # 每局的單位向量
                to_tensor(games["SUBJ"][rows].astype(np.int64)), to_tensor(window_start), hide)  # 主角方、視窗起點與遮蔽設定 hide
        z = z.float().reshape(P_EP, M_EP, D_OUT)  # 向量整理成 [玩家, 局, 維度]
        tot = z.sum(1)  # 每位玩家的向量和（尚未正規化的原型）
        sim_scale = net.log_scale.exp()  # 可學習的相似度縮放係數
        logits = sim_scale * z.reshape(-1, D_OUT) @ torch.nn.functional.normalize(tot, dim=-1).T  # 每局對各玩家原型的相似度
        own = sim_scale * (z * torch.nn.functional.normalize(tot[:, None] - z, dim=-1)).sum(-1).reshape(-1)  # 對自己的原型時扣掉這一局本身再算相似度
        tgt = to_tensor(np.repeat(player_slots, M_EP))  # 每局的正解：所屬玩家在 episode 內的編號
        logits = logits.scatter(1, tgt[:, None], own[:, None])  # 把自己玩家那一格換成扣掉本局後的相似度
        loss = torch.nn.functional.cross_entropy(logits, tgt)  # 認人的交叉熵損失
        opt.zero_grad(set_to_none=True)  # 清掉上一步的梯度
        loss.backward()  # 反向傳播
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # 梯度範數裁剪到 1.0
        opt.step()  # 更新模型參數
        sched.step()  # 推進學習率排程
        loss_sum += float(loss.detach())  # 累計損失
        acc_sum += float((logits.argmax(1) == tgt).float().mean())  # 累計 episode 內準確率
        if (step + 1) % every == 0:  # 定期記錄
            last_acc = acc_sum / every  # 這段期間的平均 episode 準確率
            log(f"  step {step + 1}/{steps}: loss {loss_sum / every:.4f}, episode top-1 {last_acc:.3f} of {P_EP}, "  # 印出平均損失、準確率、縮放係數與每步秒數
                f"scale {float(sim_scale):.1f}, {(time.time() - t_last) / every:.2f} s/step")  # 訊息後半：縮放係數與每步秒數
            loss_sum = acc_sum = 0.0  # 累計的損失與準確率歸零
            t_last = time.time()  # 重新開始計時
        if (step + 1) in ev_steps:  # 到評估步數
            evaluate(step + 1, last_acc)  # 評估留出對局
            t_last = time.time()  # 評估時間不算進訓練速度，重設計時
    log(f"variant {name}: done")  # 變體完成


def main():  # 命令列進入點
    ap = argparse.ArgumentParser()  # 建立命令列解析器
    ap.add_argument("--steps", type=int, default=20000)  # 訓練步數，預設 20000
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))  # 要跑的變體，預設全部
    ap.add_argument("--smoke", action="store_true")  # 冒煙測試開關
    args = ap.parse_args()  # 解析命令列參數
    t0 = time.time()  # 記下主程式開始的時間
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附上經過秒數的紀錄函式
    base.FULL = True  # 使用全部對局
    base.EXT = None  # 不加外部帳號
    gpus = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if x.strip()]  # 這個作業可用的 GPU 編號清單
    names = args.variants[:2] if args.smoke else args.variants  # 冒煙測試只跑前兩個變體
    jid = os.environ.get("SLURM_JOB_ID", "local")  # Slurm 作業編號，用在紀錄檔名
    steps = 60 if args.smoke else args.steps  # 冒煙測試只跑 60 步
    assert len(gpus) >= len(names), f"{len(names)} variants need as many GPUs, got {gpus}"  # 每個變體需要一張 GPU
    games, Tt = base.load_games(args.smoke, log)  # 對局只載入一次，子行程共用
    del Tt  # 測試對局用不到，釋放掉
    kids = {}  # 子行程 pid 對應變體名稱的表
    for variant_index, name in enumerate(names):  # 每個變體 fork 一個子行程
        try:  # 嘗試 fork
            pid = os.fork()  # 子行程繼承已載入的對局
        except OSError as e:  # 節點的記憶體承諾上限：以已啟動的變體繼續
            log(f"could not start {name}: {e}")  # 記錄無法啟動的變體與原因
            break  # 不再啟動新的變體，以已啟動的繼續
        if pid == 0:  # 子行程
            code = 0  # 預設成功
            try:  # 執行變體
                run_variant(name, VARIANTS[name], games, gpus[variant_index], steps, jid, args.smoke)  # 訓練與評估
            except BaseException:  # noqa: BLE001  任何例外都記錄後以失敗結束
                import traceback  # 印出錯誤堆疊用
                traceback.print_exc()  # 印出錯誤堆疊
                code = 1  # 標記這個變體失敗
            finally:  # 不論成敗
                sys.stdout.flush()  # 先把緩衝中的輸出寫完
                os._exit(code)  # 直接結束子行程，不回到父行程的迴圈
        kids[pid] = name  # 父行程記下子行程對應的變體
        log(f"started {name} on GPU {gpus[variant_index]} (pid {pid})")  # 記錄變體啟動在哪張 GPU
    bad = 0  # 失敗的變體數
    while kids:  # 等待所有子行程
        pid, status = os.wait()  # 等待並回收一個結束的子行程
        name = kids.pop(pid)  # 取出它對應的變體名稱
        bad += status != 0  # 結束狀態不為 0 就計為失敗
        log(f"{name} finished with status {status}")  # 記錄該變體的結束狀態
    print("\nheld-out own games, top-1 / top-20 at each evaluation (and the training episodes' accuracy):")  # 彙總表的標題
    for name in names:  # 逐一變體
        f = RV / f"m112_{name}{'_smoke' if args.smoke else ''}.json"  # 該變體的評估紀錄
        if f.exists():  # 有紀錄才印
            h = json.load(open(f))["history"]  # 讀入該變體歷次評估的紀錄
            print(f"  {name:22s} " + "  ".join(f"{x['step'] // 1000}k: {x.get('top1', float('nan')):.3f} / "  # 印出每次評估的 top-1 / top-20 與訓練準確率
                    f"{x.get('top20', float('nan')):.3f} (train {x['train_episode_top1']:.2f}, held of 256 {x.get('held_top1_of_256', float('nan')):.2f})"  # top-20、訓練準確率與 256 人中的留出 top-1
                    for x in h))  # 走過每次評估紀錄
    sys.exit(1 if bad else 0)  # 有變體失敗時以 1 結束


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
