"""Section 4M M43 (2026-11-07; user: 「把錯的 30% 再 train 一個模型去修正，然後用類似貝氏的方式選相信誰」): an error gate and an
error-only corrector on top of the pc ensemble's out-of-fold probabilities, cross-fitted over the four validation folds.

For seed set S (0 1 2 = ct9, or 3 4 5): P = mean of C/T-pc-f0-x40-oh seeds S on each validation fold; y-hat = the expected-score decision.
Features X: log P (10), entropy, top-2 margin, n_games, and the 64 R columns of r_val{v}_f0_x40 (X_va, the validation questions' order).
Trained on three folds' validation questions, scored on the fourth:
  gate      g = P(y-hat != y | X), MLP h32, class-balanced;
  corrector q(y | X, y-hat wrong), MLP h32 on the wrong questions only; at prediction q(y-hat) = 0, renormalised;
  bayes     P'(y) = (1 - g) 1[y = y-hat] + g q(y), then the expected-score decision;
  stack     (control) a 10-class MLP h32 on all questions, expected-score decision.
Against ct9's decision: paired player bootstrap (class-balanced official score) and the plain average; the new rule (CI lower > 0,
>= 3 of 4 folds > 0, diff >= 0.0025) must hold for both seed sets.
  python -I scripts/m_series/m43_gate.py --seeds 0 1 2 --out results/trunk_seq/es/m43_s012.json
"""
import argparse  # 解析命令列參數
import json  # 寫出 JSON 報告
import sys  # 調整模組搜尋路徑
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算
import torch  # 訓練閘門與修正用的 MLP

ROOT = Path.cwd()  # 以目前目錄當專案根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄模組可匯入
from aicup.qeval import balanced_mean_over_n, paired_diff  # noqa: E402  類別平衡分數與配對 bootstrap
from ens_compare import ES, load_fold  # noqa: E402  折外機率目錄與驗證折載入

E1 = float(np.exp(-1.0))  # 差一級時的官方得分 e^-1
FOLDS = (1, 2, 3, 4)  # 四個驗證折


def decide(proba):  # 期望分決策（多支腳本共用）
    es = proba.copy()  # 每級期望分先放本級機率
    es[:, 1:] += E1 * proba[:, :-1]  # 加上 e^-1×低一級的機率
    es[:, :-1] += E1 * proba[:, 1:]  # 加上 e^-1×高一級的機率
    return es.argmax(1)  # 取期望分最高的等級


def qscore(decision, y):  # 每題的官方得分
    k = np.abs(decision - y)  # 決策與真值差幾級
    return np.where(k == 0, 1.0, np.where(k == 1, E1, 0.0))  # 答對 1、差一級 e^-1、其餘 0


def features(proba, n_games, r_features):  # 組出閘門與修正模型的輸入 X
    lp = np.log(np.clip(proba, 1e-9, 1))  # 對數機率，先截到 1e-9 以上避免 log 0
    ent = -(proba * lp).sum(1, keepdims=True)  # 機率分布的熵
    s = np.sort(proba, 1)  # 每題的機率由小到大排序，供算前兩名的差
    return np.hstack(  # 共 77 欄：10＋熵＋前兩名差＋局數＋64
        [lp, ent, (s[:, -1] - s[:, -2])[:, None], n_games[:, None].astype(float), r_features]).astype(np.float32)  # 對數機率、熵、前兩名差、局數與 64 維特徵


def train_mlp(X, y, n_out, groups, seed, hidden=32, epochs=80, learn_rate=1e-3, decay=1e-4, batch=512, patience=6):  # 訓練 MLP 並回傳預測函式
    torch.manual_seed(seed)  # 固定 torch 的種子以便重現
    rng = np.random.RandomState(seed)  # 固定種子的亂數，用來抽留出玩家
    players = np.unique(groups)  # 訓練資料中不重複的玩家
    held = set(rng.permutation(players)[:len(players) // 10])  # 隨機留出一成玩家做提早停止
    h = np.array([g in held for g in groups])  # 每題是否屬於留出玩家
    feat_mean, feat_std = X[~h].mean(0), X[~h].std(0) + 1e-6  # 只用訓練部分估標準化參數
    x_train, x_held = torch.as_tensor((X[~h] - feat_mean) / feat_std), torch.as_tensor((X[h] - feat_mean) / feat_std)  # 標準化後轉成張量
    y_train, y_held = torch.as_tensor(y[~h]).long(), torch.as_tensor(y[h]).long()  # 訓練與留出部分的標籤
    cnt = np.bincount(y[~h], minlength=n_out).astype(float)  # 訓練部分各類別的題數
    class_weights = torch.as_tensor(np.where(cnt > 0, cnt.sum() / (n_out * np.maximum(cnt, 1)), 0.0),  # 類別平衡權重，沒出現的類別給 0
        dtype=torch.float32)  # 張量型別用 float32
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden),  # 單一隱藏層的 MLP
        torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(hidden, n_out))  # ReLU、dropout 0.1 與輸出層
    opt = torch.optim.Adam(net.parameters(), lr=learn_rate, weight_decay=decay)  # Adam 最佳化器
    best, best_state, since = float("inf"), None, 0  # 提早停止的狀態
    for ep in range(epochs):  # 逐 epoch 訓練
        net.train()  # 切到訓練模式，啟用 dropout
        perm = torch.randperm(len(x_train))  # 每個 epoch 打亂訓練題的順序
        for i in range(0, len(x_train), batch):  # 逐批次
            j = perm[i:i + batch]  # 本批次的索引
            loss = torch.nn.functional.cross_entropy(net(x_train[j]), y_train[j], weight=class_weights)  # 類別加權的交叉熵
            opt.zero_grad()  # 清除上一批的梯度
            loss.backward()  # 反向傳播算出梯度
            opt.step()  # 更新權重
        net.eval()  # 切到評估模式
        with torch.no_grad():  # 留出損失不需要梯度
            vl = float(torch.nn.functional.cross_entropy(net(x_held), y_held, weight=class_weights))  # 留出玩家的損失
        if vl < best - 1e-5:  # 損失有明顯改善
            best, best_state, since = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0  # 記下目前最佳的權重
        else:  # 沒有改善
            since += 1  # 累計未改善的 epoch 數
            if since >= patience:  # 達到耐心上限
                break  # 提早停止
    net.load_state_dict(best_state)  # 載回留出損失最低時的最佳權重
    net.eval()  # 切到評估模式，預測時不用 dropout
    return lambda Z: torch.softmax(net(torch.as_tensor((Z - feat_mean) / feat_std)), 1).detach().numpy()  # 以相同標準化輸出各類機率


def auc(score, label):  # 以排名計算 AUC
    import pandas as pd  # 只在這裡用到 pandas 的排名
    r = pd.Series(score).rank().to_numpy()  # 分數的排名（同分取平均名次）
    n1 = label.sum()  # 正例數
    n0 = len(label) - n1  # 負例數
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))  # Mann-Whitney 形式的 AUC


def main():  # 命令列進入點
    ap = argparse.ArgumentParser()  # 建立命令列解析器
    ap.add_argument("--seeds", type=int, nargs="+", required=True)  # 種子組：要平均折外機率的種子
    ap.add_argument("--out", required=True)  # 報告的輸出路徑
    args = ap.parse_args()  # 解析參數
    fold_data = {}  # 各折的資料
    for val_fold in FOLDS:  # 逐一驗證折
        truth, n_games, pid, q = load_fold(val_fold)  # 真值、局數、玩家 ID 與題目表
        P = np.mean([np.load(ES / f"val{val_fold}/{t}_s{s}.npz")["proba"].astype(np.float64)  # C、T 兩臂各種子的折外機率平均
                for t in ("C-pc-f0-x40-oh", "T-pc-f0-x40-oh") for s in args.seeds], axis=0)  # 走遍 C、T 兩臂與指定種子後取平均
        R = np.load(ROOT / f"results/trunk_seq/r_val{val_fold}_f0_x40.npz")["X_va"].astype(np.float32)  # 64 個 R 欄，與驗證題同序
        assert len(R) == len(truth), f"fold {val_fold}: R rows {len(R)} != {len(truth)} questions"  # 確認 R 與題目對齊
        decision = decide(P)  # 主模型的期望分決策
        fold_data[val_fold] = {"y": truth, "n": n_games, "pid": pid,  # 存下本折所需的資料
            "P": P, "X": features(P, n_games, R), "d": decision}  # 機率、閘門特徵與主模型決策
    yall = np.concatenate([fold_data[v]["y"] for v in FOLDS])  # 四折合併的真值
    dall = np.concatenate([fold_data[v]["d"] for v in FOLDS])  # 四折合併的主模型決策
    k = np.abs(dall - yall)  # 決策與真值的差距（差幾級）
    rep = {"seeds": args.seeds, "main": {"exact": float((k == 0).mean()),  # 主模型猜中、差一級、差兩級以上的比例
            "adjacent": float((k == 1).mean()), "two_plus": float((k >= 2).mean())}, "folds": {}}  # 差一級、差兩級以上的比例與各折的空表
    print(f"seeds {args.seeds}: main decision exact {rep['main']['exact']:.3f}, adjacent "  # 印出主模型的命中分布
        f"{rep['main']['adjacent']:.3f}, two or more off {rep['main']['two_plus']:.3f}", flush=True)  # 差一級與差兩級以上的比例，立即送出
    method_scores = {"main": {}, "bayes": {}, "stack": {}}  # 各做法在每折的逐題得分
    gates, wrongs = [], []  # 收集閘門輸出與實際對錯
    for val_fold in FOLDS:  # 交叉擬合：輪流留出第 val_fold 折
        tr = [u for u in FOLDS if u != val_fold]  # 其餘三折當訓練
        X = np.concatenate([fold_data[u]["X"] for u in tr])  # 三個訓練折合併的特徵
        truth = np.concatenate([fold_data[u]["y"] for u in tr])  # 訓練折的真值
        decision = np.concatenate([fold_data[u]["d"] for u in tr])  # 訓練折的主模型決策
        groups = np.concatenate([fold_data[u]["pid"] for u in tr])  # 訓練題的玩家分組，供依玩家留出
        wrong = (decision != truth).astype(int)  # 主模型是否答錯，當閘門的標籤
        gate = train_mlp(X, wrong, 2, groups, seed=val_fold)  # 閘門：預測主模型是否答錯
        corr = train_mlp(X[wrong == 1], truth[wrong == 1], 10, groups[wrong == 1], seed=10 + val_fold)  # 修正模型：只用答錯的題
        stack = train_mlp(X, truth, 10, groups, seed=20 + val_fold)  # 對照組：全部題目的 10 類疊加器
        Xv, val_truth, val_decision = fold_data[val_fold]["X"], fold_data[val_fold]["y"], fold_data[val_fold]["d"]  # 留出折的特徵、真值與決策
        gate_prob = gate(Xv)[:, 1]  # 閘門給的答錯機率 gate_prob
        qv = corr(Xv)  # 修正模型在留出折的修正分布 q
        qv[np.arange(len(val_decision)), val_decision] = 0.0  # 去掉 y-hat：主模型答案的機率設為 0
        qv /= qv.sum(1, keepdims=True)  # 重新正規化成總和為 1
        Pb = gate_prob[:, None] * qv  # 貝氏合併的後半：gate_prob·q
        Pb[np.arange(len(val_decision)), val_decision] += 1.0 - gate_prob  # 加上前半：y-hat 那一級加 (1 - gate_prob)
        method_scores["main"][val_fold] = qscore(val_decision, val_truth)  # 主模型決策的逐題得分
        method_scores["bayes"][val_fold] = qscore(decide(Pb), val_truth)  # 貝氏合併後決策的逐題得分
        method_scores["stack"][val_fold] = qscore(decide(stack(Xv)), val_truth)  # 對照組疊加器決策的逐題得分
        gates.append(gate_prob)  # 留下閘門輸出給 AUC 計算
        wrongs.append((val_decision != val_truth).astype(int))  # 留下主模型實際對錯，當 AUC 的標籤
        print(f"fold {val_fold}: gate mean {gate_prob.mean():.3f} vs wrong rate "  # 閘門平均、實際錯誤率與改動比例
            f"{(val_decision != val_truth).mean():.3f}; bayes changes {(decide(Pb) != val_decision).mean():.3f} of the decisions",  # 實際錯誤率與 bayes 改動決策的比例
            flush=True)  # 立即送出輸出
    g_all, w_all = np.concatenate(gates), np.concatenate(wrongs)  # 合併四折的閘門輸出與對錯
    pmax = np.concatenate([fold_data[v]["P"].max(1) for v in FOLDS])  # 主模型自己的最大機率
    rep["gate"] = {"auc": auc(g_all, w_all), "auc_of_1_minus_pmax": auc(1 - pmax, w_all),  # 閘門 AUC 與主模型信心的對照
        "mean_g": float(g_all.mean()), "wrong_rate": float(w_all.mean())}  # 閘門平均值與實際錯誤率
    print(  # 印出兩個 AUC
        f"gate AUC {rep['gate']['auc']:.4f} (the main model's own 1 - max p: {rep['gate']['auc_of_1_minus_pmax']:.4f})",  # 閘門 AUC 與主模型 1 減最大機率的 AUC
        flush=True)  # 立即送出輸出
    truth, n_games, pid = (np.concatenate([fold_data[v][k] for v in FOLDS]) for k in ("y", "n", "pid"))  # 四折合併的真值、局數與玩家
    for arm in ("bayes", "stack"):  # 逐一比較兩種做法
        s_new, s_old = (np.concatenate([method_scores[arm][v] for v in FOLDS]),  # 新做法與主模型決策（種子 0 1 2 時即 ct9）的逐題得分
            np.concatenate([method_scores["main"][v] for v in FOLDS]))  # 主模型決策在各折的逐題得分
        dd = paired_diff(s_new, s_old, truth, pid, n_games, n=5000)  # 玩家層配對 bootstrap
        pf = [balanced_mean_over_n(method_scores[arm][v], fold_data[v]["y"], fold_data[v]["n"])  # 各折的類別平衡分數差
            - balanced_mean_over_n(method_scores["main"][v], fold_data[v]["y"], fold_data[v]["n"]) for v in FOLDS]  # 減去主模型決策的分數，走遍各折
        ok = dd["ci95"][0] > 0 and sum(e > 0 for e in pf) >= 3 and dd["diff"] >= 0.0025  # 新規則：CI 下界 > 0、至少 3 折為正、差 >= 0.0025
        rep["folds"][arm] = {**dd, "per_fold_diff": pf,  # 記錄比較結果
            "plain_diff": float((s_new - s_old).mean()), "pass_new_rule": bool(ok)}  # 直接平均的差與是否通過新規則
        print(f"{arm} vs ct9 decision: {dd['diff']:+.4f} [{dd['ci95'][0]:+.4f}, {dd['ci95'][1]:+.4f}]  folds "  # 印出差值、信賴區間與各折
            + " ".join(f"{e:+.4f}" for e in pf)  # 各折的差
              + f"  plain {rep['folds'][arm]['plain_diff']:+.4f}" + ("  -> PASS (new rule)" if ok else "  -> no"),  # 再印直接平均與判定
              flush=True)  # 立即送出輸出
    Path(args.out).write_text(json.dumps(rep, indent=1, default=float))  # 寫出 JSON 報告
    print("written", args.out)  # 印出報告的路徑


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
