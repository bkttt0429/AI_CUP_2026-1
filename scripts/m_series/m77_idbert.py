"""Section 4M M77 (2026-11-10): whole-game bidirectional encoder that recognises WHICH training player one side of a game is.
Input: the first 256 plies as tokens (point, side relative to the subject, absolute colour, ply index, offset to the previous ply,
offset to the subject side's previous ply) + [CLS]; pre-norm Transformer encoder; closed-set classification over the training players.
--exclude-fold v (1-4): every row of fold v's players is left out (cross-fitting: their games are never seen, so recognising the
opponents in them is as on the test set); -1: all rows (the test model). One held-out game per player (>= 8 games) measures the
identification itself. Outputs under results/m77/: val<v>.npz (the validation players' 20-game questions: opponent side and target
side = impostor) or test.npz, heldout_<v>.json, model_<v>.pt.
  python -I scripts/m_series/m77_idbert.py --exclude-fold 1
"""
import argparse  # 解析命令列參數
import json  # 讀取驗證題、寫出留出準度紀錄
import math  # 學習率排程用的 cos
import time  # 計時
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算
import torch  # 深度學習框架
from torch import nn  # 神經網路模組

ROOT = Path.cwd()  # 以目前目錄當專案根目錄
OUT = ROOT / "results/m77"  # M77 的輸入與輸出資料夾


class Enc(nn.Module):  # 整局身分編碼器
    def __init__(self, n_classes, d_model=256, layers=6, heads=8, drop=0.1):  # 建立各層
        super().__init__()  # 初始化 nn.Module
        self.pos, self.side, self.col, self.t = nn.Embedding(363, d_model), nn.Embedding(3,  # 落點（含 pass 與 padding）、本方／對方、顏色、手數的嵌入
            d_model), nn.Embedding(3, d_model), nn.Embedding(256, d_model)  # 補完本方／對方的維度，接顏色與手數嵌入
        self.o1, self.o2 = nn.Embedding(1370, d_model), nn.Embedding(1370, d_model)  # 對上一手、對同方上一手的位移嵌入（37×37 加無效值）
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))  # 可學習的 [CLS] 向量，初值為 0
        self.ln = nn.LayerNorm(d_model)  # 輸入端的 LayerNorm
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model,  # pre-norm 的編碼器層
            drop, batch_first=True, norm_first=True, activation="gelu")  # dropout、batch 在前、pre-norm 與 GELU
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)  # 疊成 layers 層
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_classes))  # [CLS] 輸出對應到訓練玩家類別

    @staticmethod  # 不需要實例的工具函式
    def offset(pos, moves_back):  # 與 moves_back 手前落點的相對位移編號
        prev = torch.roll(pos, moves_back, 1)  # moves_back 手前的落點（序列沿手數方向平移 moves_back）
        ok = (pos < 361) & (prev < 361)  # 兩手都在盤上才有效
        ok[:, :moves_back] = False  # 最前面 moves_back 手沒有 moves_back 手前的落點，設為無效
        return torch.where(ok, (pos % 19 - prev % 19 + 18) * 37 + (pos // 19 - prev // 19 + 18),  # (dx, dy) 編成 0..1368，無效為 1369
            torch.full_like(pos, 1369))  # 無效位置一律填 1369

    def forward(self, pos, col, subj):  # 前向計算
        pad = pos == 362  # padding 的位置
        side = torch.where(pad, torch.full_like(col, 2), (col != subj[:, None]).long())  # 0 = 主體方、1 = 對方、2 = padding
        h = (self.pos(pos) + self.side(side) + self.col(col)  # 各嵌入相加成 token 表示
            + self.t(torch.arange(pos.shape[1], device=pos.device))[None]  # 加上手數位置嵌入（對 batch 廣播）
            + self.o1(self.offset(pos, 1)) + self.o2(self.offset(pos, 2)))  # 加上與前一手、前兩手的相對位移嵌入
        h = torch.cat([self.cls.expand(len(pos), -1, -1), h], 1)  # 在序列最前面前置 [CLS]
        mask = torch.cat([torch.zeros(len(pos), 1, dtype=torch.bool, device=pos.device), pad], 1)  # 建立 padding 遮罩，[CLS] 的位置不遮
        return self.out(self.enc(self.ln(h), src_key_padding_mask=mask)[:, 0])  # 取 [CLS] 的輸出做分類


def infer(model, POS, COL, subj, idx, batch=1024):  # 批次推論前 20 名類別
    """top-20 (class index, logit) of every row in idx with the given subject colours."""
    model.eval()  # 切到評估模式，關閉 dropout
    tops, vals = [], []  # 收集各批次的類別索引與 logit
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):  # 不算梯度，以 bf16 推論
        for i in range(0, len(idx), batch):  # 逐批次
            j = torch.as_tensor(idx[i:i + batch], device="cuda")  # 本批次的列
            lg = model(POS[j].long(), COL[j].long(), torch.as_tensor(subj[i:i + batch], device="cuda").long()).float()  # 各類別的 logit
            v, k = lg.topk(20, dim=1)  # 取 logit 最高的前 20 名
            tops.append(k.cpu().numpy())  # 前 20 名的類別索引搬回 CPU 收集
            vals.append(v.cpu().numpy())  # 前 20 名的 logit 搬回 CPU 收集
    return np.concatenate(tops), np.concatenate(vals)  # 回傳類別索引與 logit


def add_training_arguments(ap):  # 註冊訓練用的命令列參數
    """main 的參數定義段：把排除的折、epoch 數、批次大小、學習率、模型寬度、層數與訓練局數上限等參數加到解析器，沒有回傳值。"""
    ap.add_argument("--exclude-fold", type=int, required=True)  # 排除的折（1-4；-1 = 用全部列的測試模型）
    ap.add_argument("--epochs", type=int, default=8)  # epoch 數，預設 8
    ap.add_argument("--batch", type=int, default=512)  # 批次大小，預設 512
    ap.add_argument("--lr", type=float, default=4e-4)  # 學習率的峰值
    ap.add_argument("--d", type=int, default=256)  # 模型寬度（嵌入維度）
    ap.add_argument("--layers", type=int, default=6)  # 編碼器層數
    ap.add_argument("--limit", type=int, default=0)  # 訓練局數上限，0 表示不限


def write_test_queries(prep_data, model, cls_players, plab, start_time):  # 推論測試局並寫出查詢檔
    """main 的測試端段：以模型對全部測試局分別從對手側與本人側推論，取得最佳候選人的標籤與 margin 後寫出 test.npz，沒有回傳值。"""
    TPOS, TCOL = torch.as_tensor(prep_data["TPOS"].astype(np.int16),  # 測試局的落點與顏色序列放上 GPU
        device="cuda"), torch.as_tensor(prep_data["TCOL"], device="cuda")  # 指定放 GPU，並轉入測試顏色序列 TCOL
    ts = prep_data["tsubj"]  # 測試局的本人顏色
    idx = np.arange(len(ts))  # 全部測試局的索引
    def tp(subject):  # 測試局版本的 side_pack
        tk, vl = infer(model, TPOS, TCOL, subject, idx)  # 測試局在指定主體顏色下的前 20 名類別與 logit
        bp = cls_players[tk[:, 0]]  # 第一名類別轉回玩家索引
        return plab[bp], (vl[:, 0] - vl[:, 1]).astype(np.float32), bp  # 回傳標籤、margin（與第二名的 logit 差）與玩家
    opp_label, opp_margin, opp_player = tp(1 - ts)  # 對手側：以對手顏色為主體
    tl, tm, tb = tp(ts)  # 本人側：以本人顏色為主體
    np.savez_compressed(OUT / "test.npz", qid=prep_data["tqid"], hd=prep_data["thd"], target_black=ts == 0,  # 寫出測試查詢
        opp_lab=opp_label, opp_m=opp_margin, opp_best=prep_data["players"][opp_player],  # 對手側的標籤、margin 與最佳候選人
        tgt_lab=tl, tgt_m=tm, tgt_best=prep_data["players"][tb])  # 本人側的標籤、margin 與最佳候選人
    print(f"test: {len(idx)} games written ({time.time() - start_time:.0f} s)")  # 印出完成訊息


def main():  # 訓練並輸出查詢結果
    ap = argparse.ArgumentParser()  # 建立命令列參數解析器
    add_training_arguments(ap)  # 定義訓練用的參數
    args = ap.parse_args()  # 解析命令列參數
    exclude_fold = args.exclude_fold  # 排除的折，後面當作種子與檔名的一部分
    start_time = time.time()  # 記下開始時間
    torch.manual_seed(20261110 + exclude_fold)  # 依排除的折固定 torch 的種子
    rng = np.random.default_rng(20261110 + exclude_fold)  # 依排除的折固定 numpy 的亂數產生器
    prep_data = np.load(OUT / "data.npz", allow_pickle=False)  # m77_prep.py 準備的資料
    player, fold, handicaps, subj, plab = (prep_data["player"],  # 每列的玩家、折、讓子數與主體顏色（0 黑、1 白）；玩家標籤
        prep_data["fold"], prep_data["hd"], prep_data["subj"], prep_data["plab"])  # 依序取折、讓子數、主體顏色與玩家標籤
    POS, COL = torch.as_tensor(prep_data["POS"].astype(np.int16),  # 落點與顏色序列放上 GPU
        device="cuda"), torch.as_tensor(prep_data["COL"], device="cuda")  # 指定放 GPU，並轉入顏色序列 COL
    allowed = (handicaps < 2) & (fold != exclude_fold)  # 不用 HD >= 2 的局與折 exclude_fold 的玩家
    by = {}  # 每位玩家可用的列
    for r in np.flatnonzero(allowed):  # 逐一可用列
        by.setdefault(int(player[r]), []).append(r)  # 依玩家分組
    cls_players = np.array(sorted(by))  # 類別＝有可用列的玩家
    cmap = np.full(len(prep_data["players"]), -1)  # 玩家索引轉類別的對照表，預設 -1 表示不是類別
    cmap[cls_players] = np.arange(len(cls_players))  # 填入每位類別玩家的類別編號
    held = np.array([rng.choice(rs) for rs in by.values() if len(rs) >= 8])  # 每位 >= 8 局的玩家隨機留出一局
    is_held = np.zeros(len(player), bool)  # 留出局的旗標，預設全為否
    is_held[held] = True  # 標出留出局，之後不進訓練列
    train = np.flatnonzero(allowed & ~is_held)  # 訓練列
    if args.limit:  # 有設定局數上限
        train = rng.choice(train, args.limit, replace=False)  # 隨機取子集
    y_all = torch.as_tensor(cmap[player], device="cuda")  # 每列的類別標籤
    model = Enc(len(cls_players), args.d, args.layers).cuda()  # 建立編碼器模型並放上 GPU
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)  # AdamW 最佳化器，weight decay 0.05
    steps = args.epochs * (len(train) // args.batch)  # 總步數 = epoch 數 × 每個 epoch 的完整批次數
    warm = 1000  # warmup 步數
    sched = torch.optim.lr_scheduler.LambdaLR(opt,  # 線性 warmup 後 cosine 衰減
        lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(steps, 1)))))  # 係數：warmup 比例乘上 cosine 衰減值
    print(f"exclude fold {exclude_fold}: {len(train)} training games, {len(cls_players)} classes, {len(held)} held-out "  # 印出訓練規模
        f"games; {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)  # 訊息後半：留出局數與參數量（百萬）
    best, best_state, hist = -1.0, None, []  # 最佳 top-1、權重與歷程
    for epoch in range(args.epochs):  # 逐 epoch
        model.train()  # 切回訓練模式（推論時曾切到評估模式）
        perm = torch.as_tensor(rng.permutation(train), device="cuda")  # 打亂訓練列
        tot, n_batches = 0.0, 0  # 本 epoch 的損失累計與批次數
        for i in range(0, len(perm) - args.batch + 1, args.batch):  # 逐一完整批次
            j = perm[i:i + args.batch]  # 本批次的列
            with torch.autocast("cuda", dtype=torch.bfloat16):  # 以 bf16 前向計算
                lg = model(POS[j].long(), COL[j].long(), torch.as_tensor(subj, device="cuda")[j].long())  # 以本人為主體的 logit
            loss = nn.functional.cross_entropy(lg.float(), y_all[j], label_smoothing=0.1)  # label smoothing 0.1 的交叉熵
            opt.zero_grad(set_to_none=True)  # 清除上一步的梯度
            loss.backward()  # 反向傳播
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 梯度裁剪，範數上限 1.0
            opt.step()  # 更新權重
            sched.step()  # 學習率排程前進一步
            tot += float(loss.detach())  # 累加本批次的損失
            n_batches += 1  # 批次數加 1
        tk, _ = infer(model, POS, COL, subj[held], held)  # 留出局以本人為主體的前 20 名類別
        truth = cmap[player[held]]  # 留出局的真正類別
        acc = {k: float((tk[:, :k] == truth[:, None]).any(1).mean()) for k in (1, 5, 20)}  # 留出局的 top-1／5／20 正確率
        hist.append({"epoch": epoch + 1, "loss": tot / max(n_batches, 1), **{f"top{k}": x for k, x in acc.items()}})  # 本 epoch 的損失與正確率記入歷程
        print(f"  epoch {epoch + 1}: loss {tot / max(n_batches, 1):.3f}; held-out own games top-1 {acc[1]:.3f} top-5 "  # 印出本 epoch 的結果
            f"{acc[5]:.3f} top-20 {acc[20]:.3f} ({time.time() - start_time:.0f} s)", flush=True)  # 訊息後半：top-5、top-20 與經過秒數
        if acc[1] > best:  # 留出局 top-1 進步
            best, best_state = acc[1], {k: x.detach().clone() for k, x in model.state_dict().items()}  # 保存最佳權重
    model.load_state_dict(best_state)  # 載回留出局 top-1 最佳的權重
    torch.save({"state": best_state, "classes": cls_players, "args": vars(args)}, OUT / f"model_{exclude_fold}.pt")  # 存下最佳模型、類別玩家清單與參數
    json.dump({"exclude_fold": exclude_fold, "classes": int(len(cls_players)), "held": int(len(held)),  # 寫出留出準度紀錄
            "best_top1": best, "history": hist}, open(OUT / f"heldout_{exclude_fold}.json", "w"), indent=1)  # 最佳 top-1、歷程，以及輸出檔與縮排

    def side_pack(idx, subject):  # 指定主體顏色時的 top-1 標籤、margin 與玩家
        tk, vl = infer(model, POS, COL, subject, idx)  # 指定主體顏色下的前 20 名類別與 logit
        best_p = cls_players[tk[:, 0]]  # 第一名類別轉回玩家索引
        return plab[best_p], (vl[:, 0] - vl[:, 1]).astype(np.float32), best_p  # 標籤、與第二名的 logit 差、玩家
    if exclude_fold > 0:  # 折 exclude_fold 驗證玩家的 n = 20 題
        key_row = {k: i for i, k in enumerate(prep_data["key"])}  # 棋局鍵對應列
        m = json.load(open(ROOT / f"results/trunk_seq/r_val{exclude_fold}.json"))["val"]  # 本折的驗證題
        rows, pids, query_truths = [], [], []  # 收集查詢列、玩家與真值
        for pid, rk, ng, gk in zip(m["player_id"], m["rank"], m["n_games"], m["game_keys"]):  # 逐題
            if ng == 20:  # 只用 n = 20 的題
                for k in gk:  # 這題的 20 局
                    rows.append(key_row[k])  # 這一局的查詢列
                    pids.append(pid)  # 這一局所屬題目的玩家
                    query_truths.append(int(plab[player[key_row[k]]]))  # 真值：這一局本人的等級標籤
        rows = np.array(rows)  # 查詢列轉成陣列
        opp_label, opp_margin, opp_player = side_pack(rows, 1 - subj[rows])  # 對手側：以對手為主體的標籤、margin 與玩家
        il, im, _ = side_pack(rows, subj[rows])  # 本人側（冒充者）：以本人為主體的標籤與 margin
        np.savez_compressed(OUT / f"val{exclude_fold}.npz", key=prep_data["key"][rows], pid=np.array(pids),  # 寫出驗證查詢
            fold=np.full(len(rows), exclude_fold), y=np.array(query_truths),  # 折別（全填 exclude_fold）與查詢真值
            hd=handicaps[rows], target_black=subj[rows] == 0,  # 讓子數與目標是否執黑
                            opp_lab=opp_label, opp_m=opp_margin,  # 對手側與冒充者的標籤、margin
                            opp_best=prep_data["players"][opp_player], imp_lab=il, imp_m=im)  # 對手側最佳候選人、冒充者標籤與 margin
        print(f"validation fold {exclude_fold}: {len(rows)} queries written ({time.time() - start_time:.0f} s)")  # 印出完成訊息
    else:  # 測試局
        write_test_queries(prep_data, model, cls_players, plab, start_time)  # 寫出測試局兩側的查詢結果


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
