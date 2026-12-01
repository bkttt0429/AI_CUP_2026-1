"""Section 4M M82 (2026-11-10): a LEARNED conditional matcher as an identification component: each candidate is described by his own
games. One 256-dim row per game side = mean and standard deviation of that side's per-ply trunk vectors (64 pooled + 64 played point);
competition 1's B8 network and loss (aicup_pid.embed.EmbedNet): a row -> a unit vector; an episode takes 512 players, one game each as the
query and the sum of the vectors of his other games (up to 39) as his prototype; cross-entropy both ways. Cross-fitted: the queries of
validation fold v use the network trained WITHOUT fold v's players; test and the fusion weights use the all-players network.
Fusion as in M73 / M81, with the held-out own games drawn from the games that have vectors (games 21-40), and four fusions in one run:
five, six (+ tactic, M81), five + matcher, seven.
  --stage rows                 rows of both sides of every game with trunk vectors + the held-out keys -> results/m82/
  --stage embed                the five networks and their embeddings of every row (GPU)
  --stage score --shard k/K    the fusions of shard k of the queries -> results/m82/part{k}of{K}.npz (+ report, shard 0)
"""
import argparse  # 解析命令列參數
import json  # 讀寫留出局清單與報告
import multiprocessing as mp  # 平行讀取向量與評分
import re  # 從 SGF 取出讓子數 HD
import sys  # 調整模組搜尋路徑
import time  # 計時
from collections import defaultdict  # 依鍵收集清單
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算
import pandas as pd  # 讀取棋局表

ROOT = Path.cwd()  # 以目前目錄當專案根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series"), str(Path.home() / "BK_AICUP_2026-2/src")]  # 加入本專案、同目錄與競賽一 aicup_pid 的程式
import ident_pool as ident_pool_mod  # noqa: E402  五個習慣成分的向量化模型
import m81_tactic_id as m81  # noqa: E402  訓練列與測試局的載入、戰術成分
from aicup.metric import LEVELS  # noqa: E402  十個等級的順序

RANK = {lv: i for i, lv in enumerate(LEVELS)}  # 等級名稱轉成索引
COMPS = ident_pool_mod.COMPS  # 五個成分的名稱
NAMES = (*COMPS, "tactic", "matcher")  # 七個成分：五成分、戰術、配對器
FUS = {"5": [0, 1, 2, 3, 4], "6": [0, 1, 2, 3, 4, 5], "5e": [0, 1, 2, 3, 4, 6], "7": [0, 1, 2, 3, 4, 5, 6]}  # 四種融合各用哪些成分
OUT = ROOT / "results/m82"  # M82 的輸出資料夾
VEC = (("base", ROOT / "results/trunk_vec"), ("x40", ROOT / "results/trunk_vec_x40"))  # 有主幹向量的訓練局：前 20 局與第 21-40 局
TEST_VEC = ROOT / "results/ct_submission/vec"  # 測試局的主幹向量
NETS = (1, 2, 3, 4, -1)  # 網路從未看過其玩家的那一折；-1 = 全部玩家（測試與融合權重用）
OTHER = {"B": "W", "W": "B"}  # 對手的顏色
STEPS, EPISODE, SUPPORT, MIN_GAMES, SEED = 6000, 512, 40, 8, 0  # 訓練步數、每回合玩家數、每人最多局數、最少局數、種子
G = {}  # 子行程共用的全域資料（fork 後繼承）


def part_rows(csv_path):  # 一個主幹向量分段檔中每局雙方的列
    """(games table, rows [2, G, 256] (0 = the target's plies, 1 = the opponent's), ply counts [2, G]) of one trunk-vector part."""
    csv_path = Path(csv_path)  # 統一成 Path，才能推出對應的向量檔名
    tab = pd.read_csv(csv_path, dtype=str, keep_default_na=False)  # 讀入棋局表
    with np.load(csv_path.with_name(csv_path.name.replace("games_", "moves_").replace(".csv", ".npz"))) as z:  # 對應的逐手向量檔
        X = np.hstack([z["g"], z["l"]]).astype(np.float64)  # 每手 128 維向量：池化 64 維接落點 64 維
        target, row = z["target"], z["game_row"]  # 每手是否本人的手，以及所屬棋局
    n_g = len(tab)  # 這個分段檔的棋局數
    out = np.zeros((2, n_g, 256), np.float32)  # 輸出的列：雙方每局各一列 256 維
    cnt = np.zeros((2, n_g), np.int32)  # 雙方每局的手數
    for side, m in enumerate((target, ~target)):  # 0 = 本人、1 = 對手
        r = row[m]  # 這一方每手所屬的棋局
        order = np.argsort(r, kind="stable")  # 依棋局排序的順序（穩定排序）
        xs = X[m][order]  # 依棋局排好的逐手向量
        n = np.bincount(r, minlength=n_g)  # 每局這一方的手數
        nz = n > 0  # 這一方有手的棋局
        starts = (np.cumsum(n) - n)[nz]  # 每局在排序後陣列中的起點
        if not nz.any():  # 這一方沒有任何手
            continue  # 略過
        s1 = np.add.reduceat(xs, starts, axis=0)  # 每局各維的一次和
        s2 = np.add.reduceat(xs * xs, starts, axis=0)  # 每局各維的平方和
        mean = s1 / n[nz][:, None]  # 每局各維的平均
        out[side][nz] = np.hstack([mean, np.sqrt(np.maximum(s2 / n[nz][:, None] - mean * mean, 0.0))])  # 列＝平均接標準差，共 256 維
        cnt[side] = n  # 記下這一方每局的手數
    return tab, out, cnt  # 回傳棋局表、列與手數


def stage_rows():  # rows 階段：建立每局雙方的列與留出局清單
    t0 = time.time()  # rows 階段的開始時間
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附經過秒數的記錄函式
    OUT.mkdir(parents=True, exist_ok=True)  # 建立輸出資料夾
    ctx = mp.get_context("fork")  # 以 fork 方式建立工作行程
    cols = defaultdict(list)  # 各欄位的收集處
    with ctx.Pool(12) as pool:  # 12 個工作行程
        for src, d in VEC:  # 兩批訓練向量
            for fold in range(5):  # 五個折，含第 0 折
                res = pool.map(part_rows, sorted((d / f"fold{fold}").glob("games_s*_p*.csv")), chunksize=4)  # 本折各分段檔的列
                for tab, out, cnt in res:  # 逐一分段檔收集
                    cols["key"].append(tab["game_key"].to_numpy())  # 收集棋局鍵
                    cols["pid"].append(tab["player_id"].to_numpy())  # 收集玩家
                    cols["fold"].append(np.full(len(tab), fold, np.int8))  # 收集所屬的折
                    cols["x40"].append(np.full(len(tab), src == "x40"))  # 收集是否為第 21-40 局
                    cols["T"].append(out[0])  # 收集本人側的列
                    cols["O"].append(out[1])  # 收集對手側的列
                    cols["nT"].append(cnt[0])  # 收集本人的手數
                    cols["nO"].append(cnt[1])  # 收集對手的手數
                log(f"{src} fold {fold}: {sum(len(t) for t, _, _ in res)} games")  # 記錄局數
        res = pool.map(part_rows, sorted(TEST_VEC.glob("games_s*_p*.csv")), chunksize=4)  # 測試局的列
    rows_train = {k: np.concatenate(v) for k, v in cols.items()}  # 合併各分段檔的結果
    rows_train["key"] = rows_train["key"].astype(str)  # 棋局鍵轉成字串陣列
    rows_train["pid"] = rows_train["pid"].astype(str)  # 玩家代號轉成字串陣列
    assert len(np.unique(rows_train["key"])) == len(rows_train["key"]), "a game key appears in two parts"  # 每局只能出現一次
    np.savez(OUT / "rows_train.npz", **rows_train)  # 寫出訓練列
    log(f"training rows: {len(rows_train['key'])} games, {len(np.unique(rows_train['pid']))} players, "  # 記錄局數、玩家數與對手不足 2 手的局數
        f"{int((rows_train['nO'] < 2).sum())} opponent sides with < 2 plies")  # 訊息後半：對手側不足 2 手的局數
    task = np.concatenate([t["task"].to_numpy().astype(int) for t, _, _ in res])  # 各測試局的原始序號
    o = np.argsort(task)  # 依測試局的原始順序排序
    assert np.array_equal(task[o], np.arange(len(task)))  # 確認序號從 0 起連續無缺
    np.savez(OUT / "rows_test.npz", qid=np.concatenate([t["question_id"].to_numpy() for t, _, _ in res]).astype(str)[o],  # 寫出測試列
        T=np.concatenate([x[0] for _, x, _ in res])[o], O=np.concatenate([x[1] for _, x, _ in res])[o])  # 本人列 T 與對手列 O，同樣依 o 重排
    log(f"test rows: {len(task)} games")  # 記錄測試局數
    # 融合權重用的留出本人對局：每位玩家從第 21-40 局（有向量）中取 2 局，絕不使用驗證題的局
    rows = m81.load_rows()  # 讀入全部訓練對局的訓練列
    players = np.array(sorted(rows.player_id.unique()))  # 玩家清單
    hd = {k: (int(m.group(1)) if (m := re.search(r"HD\[(\d+)\]", s)) else 0)  # 從 SGF 取出每局的讓子數，沒有 HD 記 0
        for k, s in zip(rows.game_key, rows.sgf_content)}  # 走訪每局的棋局鍵與 SGF 內容
    used = set()  # 驗證題用到的棋局鍵
    for v in (1, 2, 3, 4):  # 四個驗證折
        m = json.load(open(ROOT / f"results/trunk_seq/r_val{v}.json"))["val"]  # 本折的驗證題
        for ng, gk in zip(m["n_games"], m["game_keys"]):  # 逐題
            if ng == 20:  # n = 20 的題
                used.update(gk)  # 記下它的局
    by_player = defaultdict(list)  # 每位玩家可留出的局
    for k, p_, x in zip(rows_train["key"], rows_train["pid"], rows_train["x40"]):  # 逐一有向量的局
        if x and k not in used and hd.get(k, 9) < 2:  # 第 21-40 局、不在驗證題、HD < 2
            by_player[p_].append(k)  # 列為可留出
    rng = np.random.default_rng(20261110)  # 固定種子的亂數產生器，留出局可重現
    held = []  # 留出局的棋局鍵清單
    for p_ in rng.choice(players, 2400, replace=False):  # 抽 2,400 位玩家
        cand = sorted(by_player.get(p_, []))  # 這位玩家可留出的局
        if len(cand) >= 8:  # 至少 8 局才留出
            held += rng.choice(cand, 2, replace=False).tolist()  # 每人留出 2 局
    (OUT / "held_keys.json").write_text(json.dumps(held))  # 寫出留出局清單
    log(f"held-out own games: {len(held)} of {len(held) // 2} players; validation-question games with vectors: "  # 記錄留出局數與驗證題中有向量的局數
        f"{len(used & set(rows_train['key']))} of {len(used)}")  # 訊息後半：驗證題棋局中有向量的局數


def stage_embed():  # embed 階段：訓練五個網路並輸出每列的嵌入（GPU）
    import torch  # 只有這個階段需要 PyTorch
    from aicup_pid.embed import EmbedNet  # 競賽一的 B8 嵌入網路
    t0 = time.time()  # embed 階段的開始時間
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附經過秒數的記錄函式
    dev = "cuda"  # 訓練與推論都在 GPU 上進行
    R = np.load(OUT / "rows_train.npz")  # 讀入訓練列
    key, pid, fold = R["key"], R["pid"], R["fold"]  # 每列的棋局鍵、玩家與折
    target_rows, opp_rows = R["T"], R["O"]  # 本人側與對手側的列
    rows_test = np.load(OUT / "rows_test.npz")  # 讀入測試列
    held = set(json.load(open(OUT / "held_keys.json")))  # 留出局的棋局鍵集合
    is_held = np.array([k in held for k in key])  # 每列是否為留出局的遮罩
    players = np.array(sorted(set(pid)))  # 玩家清單
    pidx = {p_: i for i, p_ in enumerate(players)}  # 玩家代號到索引的對照
    owner = np.array([pidx[p_] for p_ in pid])  # 每列所屬玩家的索引
    pfold = np.zeros(len(players), np.int8)  # 每位玩家的折，先填 0
    pfold[owner] = fold  # 由各列的折填入所屬玩家
    rep = {}  # 嵌入報告
    emb = {}  # 各網路的本人側嵌入，供報告使用
    for net_fold in NETS:  # 五個網路
        torch.manual_seed(SEED)  # 固定種子，各網路的訓練可重現
        use = ~is_held & (fold != net_fold)  # 訓練列排除留出局與折 net_fold
        n_rows = np.bincount(owner[use], minlength=len(players))  # 每位玩家的訓練局數
        train_players = np.flatnonzero(n_rows >= MIN_GAMES)  # 局數足夠（至少 MIN_GAMES 局）的玩家
        assert n_rows.max() <= SUPPORT, n_rows.max()  # 每人不超過 40 局
        tab = np.full((len(players), SUPPORT), -1, np.int64)  # 每位玩家的局索引表（-1 為空位）
        fill = np.zeros(len(players), np.int64)  # 每位玩家已填入的局數
        for g in np.flatnonzero(use):  # 逐一訓練列
            tab[owner[g], fill[owner[g]]] = g  # 把這一列填入所屬玩家的表
            fill[owner[g]] += 1  # 該玩家已填入的局數加一
        mu = target_rows[use].mean(0)  # 訓練列各維的平均
        sd = target_rows[use].std(0) + 1e-6  # 訓練列各維的標準差，加小值避免除以 0
        std = lambda A: torch.as_tensor((A - mu) / sd, dtype=torch.float32, device=dev)  # noqa: E731  以訓練列標準化並放上 GPU 的函式
        std_target_rows = std(target_rows)  # 標準化後的本人側列
        tab_t = torch.as_tensor(tab[train_players], device=dev)  # 訓練玩家的局表
        cnt_t = torch.as_tensor(fill[train_players], device=dev)  # 訓練玩家各自的局數
        episode_size = min(EPISODE, len(train_players))  # 每回合玩家數，不超過訓練玩家數
        net = EmbedNet(256, 512, 128, 0.1).to(dev)  # 嵌入網路：256 維的列轉成 128 維向量
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)  # AdamW 最佳化器
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=STEPS, pct_start=0.1)  # OneCycle 學習率排程
        ar = torch.arange(SUPPORT, device=dev)  # 局表的位置索引，用來判斷空位
        tgt = torch.arange(episode_size, device=dev)  # 對角線目標：第 i 個查詢對應第 i 位玩家
        net.train()  # 切到訓練模式
        for step in range(STEPS):  # 逐步訓練
            b = torch.randperm(len(train_players), device=dev)[:episode_size]  # 抽 episode_size 位玩家
            c = cnt_t[b]  # 這些玩家各自的局數
            u = torch.rand(episode_size, SUPPORT, device=dev).masked_fill(ar[None] >= c[:, None], 2.0)  # 空位填 2.0（大於任何亂數），排序後落在最後
            rows = tab_t[b].gather(1, u.argsort(dim=1))  # 玩家的局以隨機順序排列，空位排在最後
            zq = net(std_target_rows[rows[:, 0]])  # 第一局當查詢，算出查詢向量
            sm = ar[None, 1:] < c[:, None]  # 其餘位置中有效局的遮罩
            zs = net(std_target_rows[rows[:, 1:].clamp(min=0)].reshape(-1, 256)).reshape(episode_size,  # 其他局的向量，空位歸 0
                SUPPORT - 1, -1) * sm[..., None]  # 重排成 [回合, SUPPORT-1, 維度] 並乘遮罩 sm
            logits = net.log_scale.exp() * zq @ torch.nn.functional.normalize(zs.sum(1), dim=-1).T  # 查詢對各玩家原型的相似度
            loss = 0.5 * (torch.nn.functional.cross_entropy(logits, tgt)  # 雙向交叉熵
                + torch.nn.functional.cross_entropy(logits.T, tgt))  # 加上反方向（轉置 logits）的交叉熵
            opt.zero_grad()  # 清除上一步的梯度
            loss.backward()  # 反向傳播
            opt.step()  # 更新網路參數
            sched.step()  # 推進學習率排程
            if step % 1000 == 0 or step == STEPS - 1:  # 定期記錄
                log(f"  net {net_fold}: step {step}, loss {float(loss):.4f}, episode top-1 "  # 損失、回合內 top-1 與縮放
                    f"{float((logits.argmax(1) == tgt).float().mean()):.3f} of {episode_size}, scale {float(net.log_scale.exp()):.1f}")  # 訊息後半：回合內 top-1、回合大小與縮放值
        net.eval()  # 切到評估模式
        with torch.no_grad():  # 推論不需梯度
            enc = lambda A: np.concatenate([net(std(A[i:i + 65536])).cpu().numpy() for i in range(0, len(A), 65536)])  # noqa: E731  分批計算嵌入
            eT, eO = enc(target_rows), enc(opp_rows)  # 每列本人側與對手側的嵌入
            np.save(OUT / f"emb_T_{net_fold}.npy", eT)  # 存下本人側嵌入
            np.save(OUT / f"emb_O_{net_fold}.npy", eO)  # 存下對手側嵌入
            if net_fold == -1:  # 全部玩家的網路
                np.save(OUT / "emb_test_T.npy", enc(rows_test["T"]))  # 另外輸出測試局本人側的嵌入
                np.save(OUT / "emb_test_O.npy", enc(rows_test["O"]))  # 另外輸出測試局對手側的嵌入
        emb[net_fold] = eT  # 保留本人側嵌入供報告
        rep[f"net_{net_fold}"] = {"players_trained": int(len(train_players)),  # 記錄訓練規模與最後的損失
            "rows": int(use.sum()), "final_loss": float(loss)}  # 使用的列數與最後一步的損失
        log(f"net {net_fold}: {len(train_players)} players, {int(use.sum())} rows; embeddings written")  # 記錄完成
    # 報告：留出的本人對局對所有候選人的原型（不含留出列）：樣本內的玩家（網路 -1），以及每個折 net_fold，
    # 折 net_fold 玩家的同一批查詢在網路 net_fold 下的結果（網路從未看過的玩家）
    held_idx = np.flatnonzero(is_held)  # 留出列的索引
    truth = owner[held_idx]  # 留出列真正的玩家

    def ident(net_fold, sel):  # 以網路 net_fold 認出留出局的準度
        Pm = np.zeros((len(players), 128))  # 每位玩家的原型，先填 0
        np.add.at(Pm, owner[~is_held], emb[net_fold][~is_held])  # 加總各玩家非留出列的嵌入
        Pm /= np.maximum(np.linalg.norm(Pm, axis=1, keepdims=True), 1e-12)  # 正規化成單位向量
        S = emb[net_fold][held_idx[sel]] @ Pm.T  # 選中的留出查詢對各玩家原型的相似度
        r = (S > S[np.arange(sel.sum()), truth[sel]][:, None]).sum(1)  # 真正玩家的名次（0 為第一名）
        return {"queries": int(sel.sum()), "top1": float((r == 0).mean()),  # 查詢數與 top-1／5／20
            "top5": float((r < 5).mean()), "top20": float((r < 20).mean())}  # top-5 與 top-20 的比例
    rep["heldout_all_net"] = ident(-1, np.ones(len(held_idx), bool))  # 全部玩家網路認出留出局的準度
    log(f"held-out own games, all-players net: top-1 / top-5 / top-20 {rep['heldout_all_net']['top1']:.3f} / "  # 記錄全部玩家網路的 top-1／5／20
        f"{rep['heldout_all_net']['top5']:.3f} / {rep['heldout_all_net']['top20']:.3f} ({len(held_idx)} queries, {len(players)} candidates)")  # 訊息後半：top-5、top-20、查詢數與候選人數
    for net_fold in (1, 2, 3, 4):  # 逐折比較沒看過與看過
        sel = pfold[truth] == net_fold  # 留出查詢中屬於折 net_fold 玩家的
        a, b = ident(net_fold, sel), ident(-1, sel)  # 網路 net_fold（沒看過）與網路 -1（看過）的準度
        rep[f"unseen_fold{net_fold}"] = {"unseen": a, "seen": b}  # 兩者一起存入報告
        log(f"  fold {net_fold} players' held-out games ({a['queries']}): network that never saw them top-1 "  # 記錄兩者的準度
            f"{a['top1']:.3f} / top-20 {a['top20']:.3f}; all-players network {b['top1']:.3f} / {b['top20']:.3f}")  # 訊息後半：沒看過的網路與全部玩家網路的準度
    (OUT / "embed_report.json").write_text(json.dumps(rep, indent=1))  # 寫出嵌入報告
    log("written")  # 回報已寫出


def raw_scores(query_index):  # 第 query_index 個查詢的七成分原始分數
    v = G["qviews"][query_index]  # 這個查詢的視角
    sc = G["pools"][v[0]].scores([v])  # 在對應視角的候選池算五成分分數
    u, cnt = np.unique(G["qtac"][query_index], return_counts=True)  # 查詢的戰術 token 與出現次數
    tac = cnt.astype(np.float64) @ G["logpT"][u] if len(u) else np.zeros(G["C"])  # 戰術成分（M81）
    return np.vstack([np.stack([sc[c] for c in COMPS]), tac[None],  # 形狀 [7, C]：五成分、戰術、配對器
            (G["protos"][G["qnet"][query_index]] @ G["qvec"][query_index]).astype(np.float64)[None]])  # 配對器：所屬網路的原型與查詢向量的內積


def score_chunk(idx):  # 一批查詢在四種融合下的 top-1
    out = []  # 這批查詢的輸出
    C = G["C"]  # 候選人數
    for i in idx:  # 逐一查詢
        S = raw_scores(i)  # 七成分的原始分數
        ex = G["excl"][i]  # 要排除的候選人（-1 表示不排除）
        valid = np.ones(C, bool)  # 參與標準化的候選人遮罩，先全部有效
        if ex >= 0:  # 驗證查詢要排除本人
            valid[ex] = False  # 本人不參與標準化
        Z = (S - S[:, valid].mean(1, keepdims=True)) / np.maximum(S[:, valid].std(1, keepdims=True), 1e-12)  # 每個成分對有效候選人標準化
        out.append((i, *[x for name, sel in FUS.items() for x in m81.top2(G["w"][name] @ Z[sel], ex)]))  # 每種融合的 top-1 與 margin
    return out  # 回傳這批結果


def full_chunk(idx):  # 一批留出查詢的完整原始分數，供擬合權重
    return [(i, raw_scores(i).astype(np.float32)) for i in idx]  # 以 float32 節省記憶體


def stage_score(shard, n_shards):  # score 階段：第 shard 個分片的融合評分
    t0 = time.time()  # score 階段的開始時間
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附經過秒數的記錄函式
    rows = m81.load_rows()  # 讀入訓練列
    players = np.array(sorted(rows.player_id.unique()))  # 候選人（訓練玩家）清單
    pidx = {p: i for i, p in enumerate(players)}  # 玩家代號到候選人索引的對照
    n_candidates = len(players)  # 候選人數
    plab = rows.drop_duplicates("player_id").set_index("player_id")["rank"].reindex(players).map(RANK).to_numpy()  # 每位候選人的等級標籤
    row_player = rows.player_id.map(pidx).to_numpy(dtype=np.int64)  # 每列的玩家索引
    keys = rows.game_key.tolist()  # 每列的棋局鍵
    key_index = {k_: i for i, k_ in enumerate(keys)}  # 棋局鍵到列號的索引
    sgf = rows.sgf_content.tolist()  # 每列的棋譜
    col = rows.color.tolist()  # 每列本人的執色
    ctx = mp.get_context("fork")  # 以 fork 讓子行程共用資料
    with ctx.Pool(12) as pool:  # 12 個工作行程
        views = list(pool.imap(ident_pool_mod.game_view, zip(sgf, col), chunksize=512))  # 每列以本人為主體的視角
    marks = np.array([v[0] for v in views])  # 視角標記（B 或 W 候選池）
    log(f"{len(rows)} rows, {n_candidates} players; target-side views built")  # 記錄列數與玩家數，本人側視角已建好
    qrow, qfold, qpid = [], [], []  # 查詢列、折與玩家
    for net_fold in (1, 2, 3, 4):  # 四個驗證折
        m = json.load(open(ROOT / f"results/trunk_seq/r_val{net_fold}.json"))["val"]  # 本折的驗證題
        for pid, ng, gk in zip(m["player_id"], m["n_games"], m["game_keys"]):  # 逐題
            if ng == 20:  # 只用 n = 20 的題
                for k_ in gk:  # 這題的 20 局
                    qrow.append(key_index[k_])  # 這個查詢在訓練列中的列號
                    qfold.append(net_fold)  # 這個查詢所屬的驗證折
                    qpid.append(pid)  # 這個查詢的玩家，稍後用來排除本人
    qrow = np.array(qrow)  # 查詢列轉成陣列
    qfold = np.array(qfold)  # 查詢的折轉成陣列
    n_val = len(qrow)  # 驗證查詢數
    with ctx.Pool(12) as pool:  # 平行建對手側視角
        opp_views = list(pool.imap(ident_pool_mod.game_view, [(sgf[r], OTHER[col[r]]) for r in qrow], chunksize=512))  # 以對手為主體的視角
    held_keys = json.load(open(OUT / "held_keys.json"))  # 讀入 rows 階段選出的留出局清單
    held = np.array([key_index[k_] for k_ in held_keys])  # 留出局在訓練列中的列號
    n_held = len(held)  # 留出局數
    include = np.ones(len(rows), bool)  # 進候選池的列遮罩，先全部納入
    include[held] = False  # 留出局不進候選池
    test_games = m81.load_tests()  # 讀入測試局
    n_test = len(test_games)  # 測試局數
    with ctx.Pool(12) as pool:  # 平行建測試局視角
        t_tgt = list(pool.imap(ident_pool_mod.game_view, [g for _, g in test_games], chunksize=256))  # 測試局本人側的視角
        t_opp = list(pool.imap(ident_pool_mod.game_view, [(g[0], OTHER[g[1]]) for _, g in test_games], chunksize=256))  # 測試局對手側的視角
    log(f"query views: validation {n_val} x 2, held-out {n_held}, test {n_test} x 2")  # 記錄各類查詢數
    qviews = opp_views + [views[r] for r in qrow] + [views[r] for r in held] + t_opp + t_tgt  # 順序：驗證對手側、驗證本人側、留出局、測試對手側、測試本人側
    excl = [pidx[p_] for p_ in qpid] * 2 + [-1] * n_held + [-1] * (2 * n_test)  # 驗證查詢排除本人，其餘不排除
    need = [np.unique(np.concatenate([v[1][:, j] for v in qviews])) for j in range(4)]  # 查詢用到的開局鍵，只為這些建表
    pools = ident_pool_mod.fit_scenario(views, marks, row_player, include, need, n_candidates, log)  # 擬合 B、W 兩個視角的候選池
    # 戰術成分（M81）
    train, test = m81.Flat("tac_train"), m81.Flat("tac_test")  # 讀入訓練與測試的戰術 token
    V = m81.V_TAC  # 戰術 token 值的種類數
    idx = np.flatnonzero(include)  # 候選池的列（不含留出局）
    ids = np.concatenate([train.get(2 * r) for r in idx]).astype(np.int64)  # 這些列本人側的 token
    ptok = np.repeat(row_player[idx], train.off[2 * idx + 1] - train.off[2 * idx])  # 每個 token 所屬的玩家
    counts = np.bincount(ptok * V + ids, minlength=n_candidates * V).reshape(n_candidates, V).astype(np.float64)  # 每位玩家各 token 值的次數
    del ids, ptok  # 釋放不再需要的 token 陣列
    bg = counts.sum(0)  # 候選池全體各 token 值的總次數
    p_bg = (bg + 5.0 / V) / (bg.sum() + 5.0)  # 平滑後的背景分布
    precision = m81.eb_precision(counts, p_bg)  # 以背景分布估計的 Dirichlet 精度
    logpT = np.ascontiguousarray(np.log((counts + precision * p_bg) / (counts.sum(1, keepdims=True) + precision))  # 向背景收縮後的對數機率 [V, n_candidates]
        .T.astype(np.float32))  # 轉置並轉成 float32
    del counts  # 釋放次數表的記憶體
    qtac = [train.get(2 * r + 1) for r in qrow] + [train.get(2 * r) for r in qrow] + [train.get(2 * r)  # 各查詢的 token，順序同 qviews
        for r in held] + [test.get(2 * j + 1) for j in range(n_test)] + [test.get(2 * j) for j in range(n_test)]  # 走訪留出局；接測試局的對手側與本人側 token
    log(f"tactic pool fitted (Dirichlet precision {precision:.1f})")  # 記錄精度
    # 配對器成分：每個網路一組原型，每個查詢一個向量
    R = np.load(OUT / "rows_train.npz")  # 讀入 rows 階段寫出的訓練列
    rkey = R["key"]  # 訓練列的棋局鍵
    rkey_index = {k_: i for i, k_ in enumerate(rkey)}  # 棋局鍵到訓練列列號的索引
    heldset = set(held_keys)  # 留出局的鍵集合
    keep = np.array([k_ not in heldset for k_ in rkey])  # 非留出局的遮罩
    cand = np.array([pidx[p_] for p_ in R["pid"]])  # 每列所屬的候選人
    Rt = np.load(OUT / "rows_test.npz")  # 讀入測試列
    assert np.array_equal(Rt["qid"], np.array([q  # 測試列必須與測試局同序
                for q, _ in test_games])), "test rows are not in the order of the test games"  # 走訪測試局的題號；不符時的錯誤訊息
    protos = np.zeros((len(NETS), n_candidates, 128), np.float32)  # 各網路的候選人原型
    qvec = np.zeros((len(qviews), 128), np.float32)  # 每個查詢的向量
    qnet = np.zeros(len(qviews), np.int8)  # 每個查詢所用的網路
    missing = 0  # 沒有向量的驗證查詢局計數
    for j, net_fold in enumerate(NETS):  # 逐一網路
        target_emb = np.load(OUT / f"emb_T_{net_fold}.npy")  # 讀入網路 net_fold 的本人側嵌入
        Pm = np.zeros((n_candidates, 128))  # 候選人原型，先填 0
        np.add.at(Pm, cand[keep], target_emb[keep])  # 加總各候選人非留出局的本人側嵌入
        protos[j] = Pm / np.maximum(np.linalg.norm(Pm, axis=1, keepdims=True), 1e-12)  # 正規化後存成這個網路的原型
        if net_fold > 0:  # 排除一折的網路：給該折的驗證查詢用
            eO = np.load(OUT / f"emb_O_{net_fold}.npy")  # 讀入網路 net_fold 的對手側嵌入
            sel = np.flatnonzero(qfold == net_fold)  # 折 net_fold 的驗證查詢
            g_ = np.array([rkey_index.get(keys[r], -1) for r in qrow[sel]])  # 這些查詢對應的訓練列，沒有向量記 -1
            ok = g_ >= 0  # 有向量的查詢
            missing += int((~ok).sum())  # 累計沒有向量的局數
            qvec[sel[ok]] = eO[g_[ok]]  # 對手側查詢用對手嵌入
            qvec[n_val + sel[ok]] = target_emb[g_[ok]]  # 本人側查詢用本人嵌入
            qnet[sel] = qnet[n_val + sel] = j  # 兩側查詢都標記使用這個網路
        else:  # 全部玩家的網路：留出局與測試查詢
            qvec[2 * n_val:2 * n_val + n_held] = target_emb[[rkey_index[k_] for k_ in held_keys]]  # 留出局查詢用本人側嵌入
            qvec[2 * n_val + n_held:2 * n_val + n_held + n_test] = np.load(OUT / "emb_test_O.npy")  # 測試對手側查詢的嵌入
            qvec[2 * n_val + n_held + n_test:] = np.load(OUT / "emb_test_T.npy")  # 測試本人側查詢的嵌入
            qnet[2 * n_val:] = j  # 留出局與測試查詢都用全部玩家的網路
    log(f"matcher: prototypes of {int((np.linalg.norm(protos[-1], axis=1) > 0).sum())} of {n_candidates} candidates; "  # 記錄原型數與缺向量的查詢
        f"validation query games without vectors: {missing}")  # 訊息後半：缺向量的驗證查詢局
    G.update(qviews=qviews, pools=pools, excl=excl, C=n_candidates,  # 放進全域給子行程使用
        qtac=qtac, logpT=logpT, protos=protos, qvec=qvec, qnet=qnet)  # 戰術 token、對數機率、原型、查詢向量與所屬網路
    held_start = 2 * n_val  # 留出查詢排在 2Q 個驗證查詢之後
    hidx = np.arange(held_start, held_start + n_held)  # 留出查詢的索引
    truth = row_player[held]  # 留出查詢真正的玩家
    with ctx.Pool(12) as pool:  # 平行評分
        full = [x for part in pool.map(full_chunk, np.array_split(hidx, 48)) for x in part]  # 留出查詢的完整原始分數
    full.sort(key=lambda x: x[0])  # 依查詢索引排序
    held_scores = np.stack([x[1] for x in full]).transpose(1, 0, 2)  # 疊成 [7, n_held, n_candidates]：成分、留出查詢、候選人
    std_scores = [ident_pool_mod.standardise(held_scores[j]) for j in range(7)]  # 七個成分各自標準化
    fusion_weights = {name: ident_pool_mod.fit_weights([std_scores[j] for j in sel], truth)  # 為四種融合各擬合權重
        for name, sel in FUS.items()}  # 走訪 FUS 的每種融合與其成分索引
    rk = lambda F: (F > F[np.arange(len(truth)), truth][:, None]).sum(1)  # noqa: E731  真正玩家的名次（0 = 第一名）
    acc = {}  # 各成分與融合的認人準度
    for name, F in [(c, std_scores[j]) for j, c in enumerate(NAMES)] + [  # 七個成分各自與四種融合
            (f"fused{name}", np.einsum("j,jqc->qc", fusion_weights[name], np.stack([std_scores[j] for j in sel])))  # 融合分數：以擬合的權重加權所選成分
            for name, sel in FUS.items()]:  # 走訪 FUS 的每種融合
        r = rk(F)  # 真正玩家在這個成分或融合下的名次
        acc[name] = {"top1": float((r == 0).mean()), "top5": float((r < 5).mean()),  # top-1／5／20 與名次中位數
            "top20": float((r < 20).mean()), "median_rank": float(np.median(r) + 1)}  # top-20 比例與名次中位數（從 1 起算）
    for name, sel in FUS.items():  # 逐一融合
        log(f"weights ({name}) " + " ".join(f"{NAMES[j]} {x:.2f}" for j, x in zip(sel, fusion_weights[name])))  # 記錄權重
    log("held-out own games, top-1 / top-5 / top-20: "  # 記錄認人準度
        + "; ".join(f"{k_} {v['top1']:.3f}/{v['top5']:.3f}/{v['top20']:.3f}" for k_, v in acc.items()))  # 各成分與融合的三項準度，以分號串接
    del full, held_scores, std_scores  # 釋放記憶體
    G.update(w=fusion_weights)  # 融合權重給子行程使用
    if shard == 0:  # 只有分片 0 寫報告
        Path(OUT / "report.json").write_text(json.dumps(  # 寫出權重、準度與精度
                {"weights": {name: {NAMES[j]: float(x) for j, x in zip(sel, fusion_weights[name])}  # 各融合的權重，以成分名稱為鍵
                        for name, sel in FUS.items()}, "held_queries": int(n_held),  # 走訪各融合；另記留出查詢數
                    "heldout_accuracy": acc, "dirichlet_precision": precision}, indent=1))  # 認人準度與 Dirichlet 精度；結束寫檔
        np.savez_compressed(OUT / "meta.npz", players=players, plab=plab, Q=n_val, H=n_held, T=n_test)  # 候選人、標籤與各類查詢數
    rest = np.concatenate([np.arange(held_start), np.arange(held_start + n_held, len(qviews))])  # 留出局以外的查詢（驗證與測試）
    mine = np.array_split(rest, n_shards)[shard]  # 切成 n_shards 份後取本分片
    with ctx.Pool(12) as pool:  # 平行評分
        res = [x for part in pool.map(score_chunk, np.array_split(mine, 240)) for x in part]  # 本分片的融合結果
    res.sort(key=lambda x: x[0])  # 結果依查詢索引排序
    a = np.array([x[0] for x in res])  # 結果中的查詢索引
    assert np.array_equal(a, mine)  # 確認本分片的查詢都有結果
    out = {"idx": a}  # 輸出欄位
    for j, name in enumerate(FUS):  # 每種融合兩欄
        out[f"b{name}"] = np.array([x[1 + 2 * j] for x in res])  # 這種融合的 top-1 候選人
        out[f"m{name}"] = np.array([x[2 + 2 * j] for x in res])  # 這種融合的 margin
    np.savez_compressed(OUT / f"part{shard}of{n_shards}.npz", **out)  # 寫出本分片
    log(f"shard {shard} of {n_shards}: {len(mine)} queries scored and written")  # 記錄本分片評分的查詢數


if __name__ == "__main__":  # 直接執行時
    ap = argparse.ArgumentParser()  # 建立參數解析器
    ap.add_argument("--stage", required=True, choices=("rows", "embed", "score"))  # 參數：要執行的階段
    ap.add_argument("--shard", default="0/1")  # 參數：分片 k/K
    a_ = ap.parse_args()  # 解析命令列參數
    if a_.stage == "rows":  # 建立列
        stage_rows()  # 執行 rows 階段
    elif a_.stage == "embed":  # 訓練網路與嵌入
        stage_embed()  # 執行 embed 階段
    else:  # 融合評分
        stage_score(*map(int, a_.shard.split("/")))  # 解析 k/K 後執行 score 階段
