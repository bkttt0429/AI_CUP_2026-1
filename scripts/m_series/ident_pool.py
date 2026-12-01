"""Question-level identification of a rank-prediction question's player among the training players (M24, 2026-11-06).
Five habit components of competition 1 (aicup_pid: opening repertoire, raw style statistics, local-shape tokens, board
orientation, HD class), each a per-player model fitted on the player's games in the view where the target's stones are "B"
(a game whose target mark is W is colour-swapped; separate pools per view, summed per question), fused with one weight per
component (per-question standardisation over the candidates, multinomial likelihood, Newton's method). Three fits:
  A  in-pool gate: the 4,000 inner held-out questions' games (prod_heldout.P.npz) leave the pool, their 788 players stay with
     their other games -> top-1 by component / fused, margin, correct; weights cross-fitted on two halves of the players;
     posterior over labels (softmax over the candidates summed by label)
  B  out-of-pool gate: the 788 players leave entirely -> the margin distribution of a question whose player is NOT in the
     pool (false-accept rates), and whether confident matches land on same-label players (duplicate ids in training?)
  C  test: all games -> the 800 test questions' fused scores, margins, label posteriors; mixture estimate of the share of
     test questions whose player is in the pool, per n (A margins = in-pool reference, B margins = out-of-pool reference)
Outputs: --out JSON, <out>.gate.npz and <out>.test.npz (read by ident_ct8.py). Portable: numpy + pandas only, CPU, fork or
spawn multiprocessing; data under --root (data/training/train_*.csv, data/tests/rank_prediction_test_{public,private}.csv);
the gate file and ct7 submission are looked up under --root (results/r_variants, project root) or next to this script (inputs/).
  python -I scripts/m_series/ident_pool.py --out results/r_variants/ident_pool.json [--limit-players 1200] [--workers 30] [--root DIR]
"""
import argparse  # 解析命令列參數
import json  # 讀取 gate 題目的對局鍵、寫出報告
import multiprocessing as mp  # 多行程平行解析棋譜
import os  # 查詢 CPU 數與是否支援 fork
import sys  # 讀取 --root 與調整模組搜尋路徑
import time  # 記錄經過時間
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算
import pandas as pd  # 讀取訓練與測試 CSV

HERE = Path(__file__).resolve().parent  # 本程式所在資料夾（找 inputs/ 用）
ROOT = Path(next((sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == "--root"), Path.cwd())).resolve()  # 在 argparse 之前先取 --root，才能設定匯入路徑
for _p in (HERE, ROOT / "src", Path.home() / "BK_AICUP_2026-2/src"):  # 本資料夾、本專案 src、競賽一儲存庫的 src（aicup_pid）
    if str(_p) not in sys.path:  # 避免重複加入
        sys.path.insert(0, str(_p))  # 放到搜尋路徑最前面
from aicup.metric import LEVELS  # noqa: E402  匯入前須先設定 sys.path；10 個等級名稱
from aicup.sgf import handicap, parse_moves  # noqa: E402  讀讓子數與著手序列
from aicup_pid.hd import hd_class  # noqa: E402  競賽一的 HD 類別成分
from aicup_pid.local import tokens as local_tokens  # noqa: E402  競賽一的局部棋形 token
from aicup_pid.opening import tokens as opening_tokens  # noqa: E402  競賽一的開局 token
from aicup_pid.orient import orient_tokens  # noqa: E402  競賽一的盤面方位 token
from aicup_pid.style import FEATURE_NAMES, game_features  # noqa: E402  競賽一的風格統計特徵

COMPS = ("opening", "style", "local", "orient", "hd")  # 五個習慣成分的名稱
RANK = {lv: i for i, lv in enumerate(LEVELS)}  # 等級名稱轉成索引 0-9
NGROUP = {5: range(5, 8), 10: range(8, 13), 15: range(13, 18), 20: range(18, 21)}  # gate 題依局數歸到最接近的測試題目局數（5、10、15、20）
DEPTH, ALPHA, BETA, ALPHA_FULL, N_POINTS = 12, 2.0, 5.0, 1.0, 362  # 開局深度、退讓模型的平滑常數、點數（361 點＋虛手）
_DCLS = {(-1, -1): 0, (4, 4): 1}  # 位移類別編號：無前一手、距離遠
for _hi in range(4):  # 其餘的位移類別 (大, 小)，各分量截在 3
    for _lo in range(_hi + 1):  # 小分量不超過大分量
        _DCLS[(_hi, _lo)] = len(_DCLS)  # 依序編號，共 12 類
V_LOCAL, V_ORIENT, V_HD = 12 * 12 * 5 * 3, 8 + 361, 3  # 詞彙大小：局部棋形、方位（8 種對稱＋首著座標）、HD 類別
D_STYLE = len(FEATURE_NAMES)  # 風格特徵的維度
MOD = (1 << 61) - 1  # 雜湊用的梅森質數模數


def find_input(root, rel, name):  # 依序在幾個位置尋找輸入檔
    for p in (Path(root) / rel / name, Path(root) / name, HERE / "inputs" / name, HERE / name):  # 依序找 --root/rel、--root、本程式旁的 inputs/ 與本程式資料夾
        if p.exists():  # 找到就用
            return p  # 回傳第一個存在的路徑
    raise FileNotFoundError(f"{name}: not under {root}/{rel}, {root}, or {HERE}/inputs")  # 都找不到時中止


def swap(moves):  # 交換全部著手的顏色
    return [("W" if c == "B" else "B", x, y) for c, x, y in moves]  # B 與 W 互換，座標不變


def target_mark(sgf, color):  # 目標方在棋譜中的記號
    """The record mark of the target's stones: the actual colour, except that HD >= 2 records mark the first mover (actual White) as B."""
    return color if (handicap(sgf) or 0) < 2 else ("W" if color == "B" else "B")  # 讓 2 子以上的棋譜記號與實際顏色相反


def _h(vals, seed):  # 整數序列的多項式雜湊
    h = seed  # 以種子區分不同用途的雜湊
    for v in vals:  # 逐一併入每個值
        h = (h * 1000003 + v + 7) % MOD  # 滾動雜湊
    return h  # 回傳雜湊值


def _pt(coord):  # 座標轉成單一點編號
    return coord[0] * 20 + coord[1]  # 以 20 為底，虛手 (19, 19) 也有編號


def opening_keys(toks):  # 開局 token 轉成雜湊鍵
    """[t, 4] int64 hashes per Black opening move: (full ctx, mv), (Black ctx, mv), full ctx, Black ctx."""
    out = np.empty((len(toks), 4), dtype=np.int64)  # 每個 token 四個鍵
    for i, (fctx, bctx, mv) in enumerate(toks):  # 逐一處理開局 token
        hf = _h([_pt(c) for c in fctx], 1)  # 完整脈絡（雙方已下的著手）的雜湊編碼
        hb = _h([_pt(c) for c in bctx], 2)  # 黑方脈絡的雜湊編碼，用不同種子與完整脈絡區分
        m = _pt(mv)  # 這一手著手的點編號
        out[i] = (_h([hf, m], 3), _h([hb, m], 4), hf, hb)  # 計數用的分子鍵與分母鍵
    return out  # 回傳 [t, 4] 陣列


def local_ids(toks):  # 局部棋形 token 轉成整數 id
    return np.fromiter((((_DCLS[a] * 12 + _DCLS[b]) * 5 + (ln - 1)) * 3 + ph for a, b, ln, ph in toks),  # 兩個位移類別、線位、階段合成一個 id
        dtype=np.int16, count=len(toks))  # 輸出 int16，長度預先給定


def orient_ids(toks):  # 方位 token 轉成整數 id
    out = []  # 收集 id
    for t in toks:  # 逐一處理 token
        if t[0] == "sym":  # 對稱指標 token
            out.append(t[1])  # 對稱指標，id 0-7
        elif t[0] == "first":  # 首著原座標 token
            out.append(8 + t[1][0] * 19 + t[1][1])  # id 8 起，對應 361 個點
    return np.array(out, dtype=np.int16)  # 回傳 id 陣列


def best_margin(x, exclude_index):  # 取最高分的候選人與領先第二名的差
    if exclude_index >= 0:  # 有要排除的候選人（本人）
        x = x.copy()  # 先複製一份，避免改到呼叫端的分數
        x[exclude_index] = -np.inf  # 本人的分數設為負無限大，不會被選為第一名
    o = np.argpartition(-x, 1)[:2]  # 取出分數最高的前兩名（此時尚未排序）
    o = o[np.argsort(-x[o])]  # 前兩名依分數由高到低排序
    return int(o[0]), float(x[o[0]] - x[o[1]])  # 第一名索引與 margin


def game_view(args):  # 從目標方的視角萃取一局的成分輸入（多行程工作函式）
    """(mark, opening keys [t,4], style features [31], local ids, orient ids, hd class) of one game seen from the target (target = B)."""
    sgf, color = args  # 棋譜與目標方實際顏色
    m = parse_moves(sgf)  # 解析棋譜得到著手序列
    mark = target_mark(sgf, color)  # 目標方在棋譜中的記號（讓 2 子以上時與實際顏色相反）
    mo = m if mark == "B" else swap(m)  # 目標記號為 W 時交換顏色，讓目標方一律是 B
    return (mark, opening_keys(opening_tokens(mo, DEPTH)), game_features(mo).astype(np.float32),  # 目標方記號與五個成分所需的輸入
        local_ids(local_tokens(mo, 12)), orient_ids(orient_tokens(mo, 12, 1)), int(hd_class(sgf)))  # 局部與方向記號的 id，以及讓子類別


class PoolModel:  # 開局成分：一次算全部候選玩家的退讓模型，只為查詢用到的鍵建表
    """Competition 1's opening back-off model over all players, built only for the keys the queries need:
    p(mv | full) = (n(full, mv) + a_full p(mv | black)) / (n(full) + a_full); p(mv | black) = (n(black, mv) + alpha p_bg) / (n(black) + alpha)."""

    def __init__(self, n_candidates):  # 建立模型
        self.C = n_candidates  # 候選玩家數

    def fit(self, player_of_key, keys, need):  # 統計每個鍵在各玩家的次數
        self.tabs = []  # 四種鍵各一張稀疏表
        for key_kind in range(4):  # 逐一處理四種鍵
            kind_keys = keys[:, key_kind]  # 取出第 key_kind 種鍵的整欄
            keep = np.isin(kind_keys, need[key_kind])  # 標出查詢會用到的鍵
            kind_keys, p = kind_keys[keep], player_of_key[keep]  # 只保留查詢會用到的鍵與其對應的玩家
            order = np.lexsort((p, kind_keys))  # 依（鍵, 玩家）排序的順序，鍵為主、玩家為次
            ks, ps = kind_keys[order], p[order]  # 排序後的鍵與玩家，相同組合會連在一起
            new = np.ones(len(ks), bool)  # 起點旗標，第一筆必為某個組合的起點
            new[1:] = (ks[1:] != ks[:-1]) | (ps[1:] != ps[:-1])  # 鍵或玩家與前一筆不同處，標為新（鍵, 玩家）組合的起點
            starts = np.flatnonzero(new)  # 每個（鍵, 玩家）組合的起點位置
            cnt = np.diff(np.append(starts, len(ks))).astype(np.float64)  # 相鄰起點的間距就是每個組合的次數
            uk, up = ks[starts], ps[starts]  # 每個組合的鍵與玩家
            knew = np.ones(len(uk), bool)  # 鍵的起點旗標，第一個組合必為某個鍵的起點
            knew[1:] = uk[1:] != uk[:-1]  # 鍵與前一個組合不同處，標為新鍵的起點
            kstarts = np.flatnonzero(knew)  # 每個鍵在組合陣列中的起點位置
            kends = np.append(kstarts[1:], len(uk))  # 每個鍵的終點：下一個鍵的起點，最後一個到陣列尾
            self.tabs.append(({int(kv): (int(s), int(e)) for kv, s, e in zip(uk[kstarts], kstarts, kends)}, up, cnt))  # 鍵 -> 範圍、玩家、次數
        self.bg, self.bgT = {}, {}  # 全部玩家合計的背景次數
        for key_kind, d in ((1, self.bg), (3, self.bgT)):  # 黑方脈絡＋著手、黑方脈絡
            kind_keys = keys[:, key_kind]  # 取出這種鍵的整欄（黑方脈絡＋著手，或黑方脈絡）
            keep = np.isin(kind_keys, need[key_kind])  # 標出查詢會用到的鍵，其餘不計
            u, c = np.unique(kind_keys[keep], return_counts=True)  # 每個鍵在全部玩家合計的出現次數
            d.update(zip(u.tolist(), c.tolist()))  # 把背景次數存進對應的字典
        return self  # 方便串接呼叫

    def _dense(self, key_kind, key):  # 取出一個鍵在全部玩家的次數向量
        v = np.zeros(self.C)  # 全部玩家的次數向量，預設全為 0
        idx, up, cnt = self.tabs[key_kind]  # 取出第 key_kind 種鍵的稀疏表：鍵的範圍、玩家、次數
        se = idx.get(key)  # 此鍵在表中的起訖範圍，沒有玩家出現過時為 None
        if se is not None:  # 有玩家出現過此鍵時
            v[up[se[0]:se[1]]] = cnt[se[0]:se[1]]  # 填入這些玩家的次數
        return v  # 回傳 [C] 向量

    def scores(self, keys):  # 一組開局著手對每位玩家的對數似然
        out = np.zeros(self.C)  # 每位玩家的累計分數
        for fk, bk, fc, bc in keys.tolist():  # 逐一處理每個開局著手
            pb = (self.bg.get(bk, 0) + BETA / N_POINTS) / (self.bgT.get(bc, 0) + BETA)  # 背景機率，向均勻分布平滑
            p_black = (self._dense(1, bk) + ALPHA * pb) / (self._dense(3, bc) + ALPHA)  # 只看黑方脈絡的逐玩家機率
            p_full = (self._dense(0, fk) + ALPHA_FULL * p_black) / (self._dense(2, fc) + ALPHA_FULL)  # 完整脈絡的機率，退讓到黑方脈絡
            out += np.log(p_full)  # 累加對數機率
        return out  # 回傳 [C] 分數


class Multi:  # 局部棋形、方位、HD 共用的多項分布成分
    """Per-player multinomial with a fixed vocabulary, shrunk towards the pool background (aicup_pid.local's form)."""

    def __init__(self, n_candidates, vocab_size, alpha=2.0, beta=5.0):  # 設定玩家數、詞彙數與平滑常數
        self.C, self.V, self.alpha, self.beta = n_candidates, vocab_size, alpha, beta  # 保存設定

    def fit(self, pl_tok, ids):  # 由每個 token 的玩家與 id 擬合
        counts = np.bincount(pl_tok.astype(np.int64) * self.V + ids.astype(np.int64),  # 玩家 × 詞彙的次數表
            minlength=self.C * self.V).reshape(self.C, self.V).astype(np.float64)  # 補足長度後整形成玩家 × 詞彙的浮點表
        bg = counts.sum(0)  # 全部候選玩家合計的各詞彙次數
        p_bg = (bg + self.beta / self.V) / (bg.sum() + self.beta)  # 合計次數向均勻分布平滑後的背景分布
        self.logp = np.log((counts + self.alpha * p_bg) / (counts.sum(1, keepdims=True) + self.alpha))  # 每位玩家向背景收縮後的對數機率
        return self  # 方便串接呼叫

    def scores(self, ids_list):  # 查詢的 token 對每位玩家的對數似然
        if not ids_list:  # 沒有任何局時
            return np.zeros(self.C)  # 全部玩家同分
        return self.logp @ np.bincount(np.concatenate(ids_list).astype(np.int64), minlength=self.V)  # 次數向量乘上對數機率表


class Gauss:  # 風格成分：逐玩家的高斯模型
    """aicup_pid.style.StyleModel vectorised over players, means shrunk towards the pool mean with kappa pseudo-games."""

    def __init__(self, n_candidates, kappa=2.0, shrink=0.1):  # 設定玩家數與收縮強度
        self.C, self.kappa, self.shrink = n_candidates, kappa, shrink  # 保存設定

    def fit(self, player_of_game, style_features):  # 由每局的玩家與風格特徵擬合
        style_features = np.asarray(style_features, dtype=np.float64)  # 特徵矩陣轉成 float64，避免累加時精度不足
        D = style_features.shape[1]  # 風格特徵的維度
        n = np.bincount(player_of_game, minlength=self.C).astype(float)  # 每位玩家的局數
        S1 = np.stack([np.bincount(player_of_game, weights=style_features[:, j], minlength=self.C) for j in range(D)],  # 每位玩家的特徵總和
            axis=1)  # 各特徵欄疊成玩家 × 特徵
        mu = S1 / np.maximum(n, 1)[:, None]  # 每位玩家的平均
        cov = (style_features.T @ style_features - (mu * n[:, None]).T  # 合併的玩家內共變異數
            @ mu) / max(len(style_features) - int((n > 0).sum()), 1)  # 除以自由度（局數減有資料的玩家數，至少 1）
        cov = (1 - self.shrink) * cov + self.shrink * np.diag(np.diag(cov))  # 共變異數向對角收縮，降低估計雜訊
        cov += np.eye(D) * 1e-9 * max(np.trace(cov) / D, 1e-12)  # 再加微小嶺值，確保可逆
        self.prec = np.linalg.inv(cov)  # 精度矩陣（共變異數的反矩陣），計分時使用
        mu_bg = style_features.mean(0) if len(style_features) else np.zeros(D)  # 全部對局的平均，沒有對局時取 0
        self.mu = (S1 + self.kappa * mu_bg) / (n + self.kappa)[:, None]  # 每位玩家的平均向池平均收縮，相當於加 kappa 局虛擬局
        self.n = n + self.kappa  # 局數加上虛擬局，計分時用來算平均的變異
        return self  # 方便串接呼叫

    def scores(self, Q):  # 查詢局的平均與每位玩家平均的馬氏距離分數
        if len(Q) == 0:  # 沒有任何局時
            return np.zeros(self.C)  # 全部玩家同分
        Q = np.asarray(Q, dtype=np.float64)  # 查詢局的風格特徵轉成 float64 陣列
        m = len(Q)  # 查詢的局數
        d = self.mu - Q.mean(0)  # 每位玩家的平均與查詢平均之差
        scale = 1.0 / m + 1.0 / self.n  # 平均之差的變異倍數：1/查詢局數 + 1/玩家局數
        return -0.5 * np.einsum("cd,de,ce->c", d, self.prec, d) / scale  # 高斯對數似然（省略常數）


class ViewPool:  # 一個視角下五個成分的集合
    """All five components for one view (target = B first mover, or target = B second mover after the swap)."""

    def __init__(self, n_candidates):  # 建立視角池
        self.C = n_candidates  # 候選玩家數

    def fit(self, views, idx, player_of_game, need):  # 以選定的對局擬合五個成分
        player_of_game = player_of_game[idx]  # 選定對局的玩家索引
        okeys = np.concatenate([views[i][1] for i in idx]) if len(idx) else np.zeros((0, 4), np.int64)  # 串接選定對局的開局鍵，沒有對局時給空陣列
        opl = np.repeat(player_of_game, [len(views[i][1]) for i in idx])  # 每個開局鍵所屬的玩家（依各局鍵數重複）
        self.open = PoolModel(self.C).fit(opl, okeys, need)  # 擬合開局成分的退讓模型
        del okeys, opl  # 開局鍵與玩家陣列用完即釋放記憶體
        self.style = Gauss(self.C).fit(player_of_game,  # 擬合風格成分
            np.stack([views[i][2] for i in idx]) if len(idx) else np.zeros((0, D_STYLE)))  # 取所選對局的風格特徵，沒有局時用空陣列
        for name, V, col in (("local", V_LOCAL, 3), ("orient", V_ORIENT, 4)):  # 局部棋形與方位兩個 token 成分
            ids = np.concatenate([views[i][col] for i in idx]) if len(idx) else np.zeros(0, np.int16)  # 串接選定對局的 token id，沒有對局時給空陣列
            ptok = np.repeat(player_of_game, [len(views[i][col]) for i in idx])  # 每個 token 所屬的玩家（依各局 token 數重複）
            setattr(self, name, Multi(self.C, V).fit(ptok, ids))  # 擬合並存成同名屬性
        self.hd = Multi(self.C, V_HD).fit(player_of_game, np.array([views[i][5] for i in idx], dtype=np.int64))  # HD 類別成分，每局一個 token
        return self  # 方便串接呼叫

    def scores(self, vs):  # 一題中此視角的對局對每位玩家的五個成分分數
        out = {c: np.zeros(self.C) for c in COMPS}  # 每個成分一個 [C] 向量
        if not vs:  # 此視角沒有對局時
            return out  # 回傳全 0
        for v in vs:  # 開局成分逐局累加
            out["opening"] += self.open.scores(v[1])  # 加上該局開局的對數似然
        out["style"] = self.style.scores(np.stack([v[2] for v in vs]))  # 風格成分：整題各局的特徵一起計算
        out["local"] = self.local.scores([v[3] for v in vs])  # 局部棋形成分：整題各局的 token 合併計算
        out["orient"] = self.orient.scores([v[4] for v in vs])  # 方位成分：整題各局的方位 token 合併計算
        out["hd"] = self.hd.scores([np.array([v[5]], dtype=np.int16) for v in vs])  # HD 類別成分：每局一個類別 token
        return out  # 回傳各成分分數


def fit_scenario(views, marks, player_of_game, include, need, n_candidates, log):  # 在一個情境（納入的對局）下擬合 B、W 兩個視角池
    t0 = time.time()  # 記下開始時間，用來回報擬合耗時
    pools = {}  # 收集 B、W 兩個視角的池
    for mark in ("B", "W"):  # 兩個視角分開擬合
        idx = np.flatnonzero(include & (marks == mark))  # 只取納入且目標記號為此視角的對局
        pools[mark] = ViewPool(n_candidates).fit(views, idx, player_of_game, need)  # 以這些對局擬合此視角的池
        log(f"   {mark}-view pool fitted on {len(idx)} games")  # 回報擬合的局數
    log(f"   scenario fitted in {time.time() - t0:.0f} s")  # 回報耗時
    return pools  # 回傳 {記號: ViewPool}


def score_questions(pools, qviews, n_candidates):  # 每題對每位候選人的五個成分分數
    S = {c: np.zeros((len(qviews), n_candidates)) for c in COMPS}  # 每個成分一個 [題數, n_candidates] 矩陣
    for qi, vs in enumerate(qviews):  # 逐題處理
        for mark in ("B", "W"):  # 兩個視角
            sub = [v for v in vs if v[0] == mark]  # 題內屬於此視角的對局
            if sub:  # 有對局才評分
                sc = pools[mark].scores(sub)  # 用對應視角的池評分
                for c in COMPS:  # 逐一成分
                    S[c][qi] += sc[c]  # 兩個視角的分數相加
    return S  # 回傳各成分分數


def standardise(scores):  # 每題對候選人做標準化
    scores = np.asarray(scores, dtype=np.float64)  # 轉成 float64 陣列再計算
    mu = scores.mean(1, keepdims=True)  # 每列（每題）對候選人的平均
    sd = scores.std(1, keepdims=True)  # 每列對候選人的標準差
    sd[sd < 1e-12] = 1.0  # 標準差近 0 時改為 1，避免除以 0
    return (scores - mu) / sd  # 回傳 z 分數


def fit_weights(component_z_scores, truth, l2=1e-3, iters=60):  # 擬合融合權重（供其他實驗匯入）
    """One weight per component: maximise the multinomial log-likelihood of the true candidate under softmax(sum_j w_j Z_j) (Newton)."""
    z_scores = np.stack(component_z_scores).astype(np.float32)  # 各成分的 z 分數疊成 [成分, 題, 候選人]
    n_comps, n_questions, _ = z_scores.shape  # 成分數與題數
    weights = np.ones(n_comps)  # 每個成分一個權重，初值為 1
    qi = np.arange(n_questions)  # 題目索引，用來取出真實候選人的 z_scores
    for _ in range(iters):  # 牛頓法迭代
        logits = np.einsum("j,jqc->qc", weights, z_scores)  # 目前權重下各候選人的加權分數
        logits -= logits.max(1, keepdims=True)  # 減去每題的最大值，避免取指數時溢位
        P = np.exp(logits)  # 取指數得到未正規化的機率
        P /= P.sum(1, keepdims=True)  # 正規化成候選人上的 softmax
        EZ = np.einsum("jqc,qc->jq", z_scores, P)  # 各成分的 z_scores 在 softmax 下的期望值 [成分, 題]
        Zt = z_scores[:, qi, truth]  # 真實候選人的 z_scores
        grad = (EZ - Zt).mean(1) + 2 * l2 * weights  # 負對數似然的梯度加 L2
        A = (z_scores * P[None]).reshape(n_comps, -1)  # z_scores 乘上 softmax 機率後攤平，用來算二階動差
        H = (A @ z_scores.reshape(n_comps, -1).T) / n_questions - (EZ @ EZ.T) / n_questions + 2 * l2 * np.eye(n_comps)  # 海森矩陣：z_scores 在 softmax 下的共變異數加 L2
        step = np.linalg.solve(H, grad)  # 解線性方程得到牛頓步
        weights = weights - step  # 依牛頓步更新權重
        if np.abs(step).max() < 1e-7:  # 已收斂
            break  # 提早結束
    return weights  # 回傳 [n_comps] 權重


def fuse(component_scores, valid, weights):  # 依權重融合標準化後的成分分數
    return np.einsum("j,jqc->qc", np.asarray(weights),  # 只在有效候選人上標準化後加權相加
        np.stack([standardise(component_scores[c][:, valid]) for c in COMPS]))  # 各成分分數在有效候選人上標準化後堆疊


def top2(fused_scores):  # 每題分數最高的兩位候選人與其差距
    o = np.argpartition(-fused_scores, 1, axis=1)[:, :2]  # 每題分數最高的兩位候選人（此時尚未排序）
    a = np.take_along_axis(fused_scores, o, 1)  # 這兩位候選人的分數
    sw = a[:, 1] > a[:, 0]  # 標出第二欄分數較高、順序顛倒的題
    o[sw] = o[sw][:, ::-1]  # 順序顛倒的題交換候選人索引，讓第一欄為最高分
    a[sw] = a[sw][:, ::-1]  # 分數也同步交換，與候選人索引對齊
    return o[:, 0], o[:, 1], a[:, 0] - a[:, 1]  # 第一名、第二名、邊際


def label_post(fused_scores, lab_valid, n_levels=len(LEVELS)):  # 由候選人分數得到標籤後驗
    Z = fused_scores - fused_scores.max(1, keepdims=True)  # 減去每題的最高分，避免取指數時溢位
    P = np.exp(Z)  # 取指數得到未正規化的機率
    P /= P.sum(1, keepdims=True)  # 正規化成候選人上的 softmax
    return np.stack([np.bincount(lab_valid, weights=P[q], minlength=n_levels) for q in range(len(fused_scores))])  # 依候選人的標籤加總機率


def fit_p(obs, f_true, f_imp):  # 混合模型估計觀測邊際中「玩家在池內」的占比
    ts = np.quantile(f_imp, [0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995])  # 以池外邊際的九個分位當門檻
    A, y = [], []  # 每個門檻一條方程式的係數與觀測值
    for t in ts:  # 每個門檻一個方程式
        A.append((f_true > t).mean() - (f_imp > t).mean())  # 係數：池內參考超過門檻的比例減池外參考
        y.append((obs > t).mean() - (f_imp > t).mean())  # 觀測值：觀測邊際超過門檻的比例減池外參考
    A, y = np.array(A), np.array(y)  # 轉成陣列
    return float(np.clip((A @ y) / max(A @ A, 1e-12), 0, 1))  # 最小平方解，截在 [0, 1]


def read_tests(paths):  # 讀取測試題的對局
    qs = []  # 收集題目
    for p in paths:  # Public 與 Private 兩個檔
        df = pd.read_csv(p, dtype=str, keep_default_na=False)  # 全部欄位以字串讀入
        for d in df.to_dict("records"):  # 逐題處理
            n = int(d["num_games"])  # 該題的局數
            games = [(d.get(f"sgf_{i}", ""), d.get(f"color_{i}", "")) for i in range(1, n + 1)]  # 每局的棋譜與顏色，缺欄位時為空字串
            qs.append({"question_id": d["question_id"], "n": n,  # 只保留有棋譜且顏色有效的對局
                    "games": [(s, c) for s, c in games if s and c in ("B", "W")]})  # 篩掉缺棋譜或顏色不是 B、W 的局
    return qs  # 回傳題目清單


def add_pool_cli_arguments(ap):  # 註冊池內辨識分析的命令列參數
    """main 的參數定義段：把輸出路徑、工作行程數、資料根目錄、gate 與 ct7 檔路徑及試跑的玩家上限等參數加到解析器，沒有回傳值。"""
    ap.add_argument("--out", required=True)  # 輸出 JSON 報告的路徑（必填）
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))  # 工作行程數，預設為 CPU 數減 2
    ap.add_argument("--root", default=str(ROOT))  # 資料根目錄，預設為先前取得的 ROOT
    ap.add_argument("--gate", default=None)  # gate 檔的路徑，未給時自動尋找
    ap.add_argument("--ct7", default=None)  # ct7 提交檔的路徑，未給時自動尋找
    ap.add_argument("--limit-players", type=int, default=0)  # 快速試跑時其他玩家的抽樣數上限，0 表示不限


def log_scenario_b_summary(log, rep):  # 記錄情境 B 的摘要訊息
    """main 的回報段：把情境 B（池外題）的邊際分位、同級率與各局數組在 q99 門檻的精確率、召回率寫進紀錄，沒有回傳值。"""
    log("B: margin q50/q90/q99 {:.2f}/{:.2f}/{:.2f}; top-1% matches label-equal {:.3f} within-1 {:.3f} (all B: "  # 回報情境 B 的結果
        "{:.3f}/{:.3f}); A (precision, recall) above B q99 by n group {}".format(  # 訊息後半：全部 B 的同級率與各局數組的 A 精確率、召回率
        rep["B"]["margin_quantiles"]["0.5"], rep["B"]["margin_quantiles"]["0.9"], rep["B"]["margin_quantiles"]["0.99"],  # 邊際分位與同級率
        rep["B"]["top1pct_label_equal"], rep["B"]["top1pct_label_within1"],  # 邊際最高 1% 的同級與差一級以內比例
        rep["B"]["label_equal_all"], rep["B"]["label_within1_all"],  # 全部池外題的同級與差一級以內比例
        json.dumps({g: (None if d["0.99"]["A_precision_above"] is None else round(d["0.99"]["A_precision_above"], 3),  # 各局數組在 q99 門檻的精確率與召回率
                    round(d["0.99"]["A_recall"], 3)) for g, d in rep["thresholds"].items()})))  # 召回率取三位小數，走過各局數組


def log_scenario_c_summary(log, rep):  # 記錄情境 C 的摘要訊息
    """main 的回報段：把情境 C（測試端）的池內占比、超過 B q99 門檻的占比與邊際最高、最低十分位對 ct7 的吻合度寫進紀錄，沒有回傳值。"""
    log("C: mixture in-pool share by n {}; share above B q99 by n {}; label(top-1) = ct7 in the top margin decile "  # 回報情境 C 的結果
        "{:.3f} vs bottom {:.3f}".format(  # 訊息後半：最高與最低十分位的吻合度
        json.dumps({k: (None if v is None else round(v, 3))  # 池內占比與超過門檻占比
                for k, v in rep["test"]["mixture_in_pool_share_by_n"].items()}),  # 走過各局數組的池內占比
        json.dumps({g: rep["test"][f"n{g}_share_above_B_q99"] for g in NGROUP}),  # 各局數組超過 B q99 門檻的占比
        rep["test"]["ct7_agreement_top1_label_by_margin_decile"]["0"]["label_equal_ct7"],  # 最高與最低十分位的吻合度
        rep["test"]["ct7_agreement_top1_label_by_margin_decile"]["9"]["label_equal_ct7"]))  # 邊際最低十分位（編號 9）的吻合度


def main():  # 命令列進入點
    ap = argparse.ArgumentParser()  # 建立命令列參數解析器
    add_pool_cli_arguments(ap)  # 定義命令列參數
    args = ap.parse_args()  # 解析命令列參數
    t0 = time.time()  # 記下開始時間，供紀錄函式計時
    rng = np.random.default_rng(0)  # 固定亂數種子為 0，抽樣玩家時可重現
    root = Path(args.root)  # 資料根目錄轉成 Path
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附上經過秒數的紀錄函式
    gate_path = Path(args.gate) if args.gate else find_input(root, "results/r_variants", "prod_heldout.P.npz")  # gate 題的檔案：用 --gate，否則找 prod_heldout.P.npz
    ct7_path = Path(args.ct7) if args.ct7 else find_input(root, ".", "submission_rank_ct7.csv")  # ct7 提交檔：用 --ct7，否則在根目錄或 inputs/ 尋找
    train_files = sorted((root / "data/training").glob("train_*.csv"))  # 訓練集 CSV
    if not train_files:  # 沒有訓練資料時
        raise SystemExit(f"no data/training/train_*.csv under {root}")  # 中止並說明
    rows = pd.concat([pd.read_csv(p, usecols=["player_id", "game_id", "rank", "color", "sgf_content"], dtype=str)  # 讀入全部訓練對局
            for p in train_files], ignore_index=True)  # 走過各訓練檔並重新編號列索引
    rows["game_key"] = rows["rank"] + ":" + rows["game_id"]  # 對局的唯一鍵（與 gate 檔相同格式）
    z = np.load(gate_path, allow_pickle=True)  # 載入 gate 檔
    gate_keys = [json.loads(k) for k in z["keys"]]  # 每個 gate 題的對局鍵清單
    gate_labels, gate_n_games, gpid = z["y"].astype(int), z["n"].astype(int), z["pid"]  # gate 題的標籤、局數與玩家
    gate_games = frozenset(k for ks in gate_keys for k in ks)  # gate 題用到的全部對局，情境 A 會扣掉
    gate_players = frozenset(gpid.tolist())  # gate 題的玩家，情境 B 會整個扣掉
    if args.limit_players:  # 快速試跑：只取部分玩家
        others = np.array(sorted(set(rows.player_id) - gate_players))  # gate 玩家以外的其他玩家
        keep = set(rng.choice(others, min(args.limit_players, len(others)), replace=False).tolist()) | gate_players  # 抽樣其他玩家並保留全部 gate 玩家
        rows = rows[rows.player_id.isin(keep)].reset_index(drop=True)  # 只留這些玩家的對局
    players = np.array(sorted(rows.player_id.unique()))  # 候選玩家清單（依玩家 id 排序）
    pidx = {p: i for i, p in enumerate(players)}  # 玩家 id 轉成候選人索引
    n_candidates = len(players)  # 候選玩家數
    plabel = rows.drop_duplicates("player_id").set_index("player_id")["rank"].reindex(players).map(RANK).to_numpy()  # 每位候選玩家的等級索引
    player_of_game = rows.player_id.map(pidx).to_numpy(dtype=np.int64)  # 每局的玩家索引
    keys = rows.game_key.tolist()  # 每局的對局鍵
    key_index = {k: i for i, k in enumerate(keys)}  # 對局鍵對應到列的位置
    log(f"{len(rows)} rows, {n_candidates} players; gate: {len(gate_keys)} questions, {len(gate_players)} players, "  # 回報資料規模
        f"{len(gate_games)} games; workers {args.workers}")  # 訊息後半：gate 的局數與工作行程數
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")  # 可用 fork 時用 fork，否則 spawn
    with ctx.Pool(args.workers) as pool:  # 平行萃取訓練對局的視角
        views = list(pool.imap(game_view, zip(rows.sgf_content.tolist(), rows.color.tolist()), chunksize=512))  # 每局的成分輸入
    rows = rows.drop(columns=["sgf_content"])  # 丟掉棋譜文字省記憶體
    marks = np.array([v[0] for v in views])  # 取出每局的目標方記號，用來分 B、W 視角
    log(f"views for {len(views)} games")  # 回報已萃取視角的局數
    questions = read_tests([root / "data/tests/rank_prediction_test_public.csv",  # 讀入 800 個測試題
            root / "data/tests/rank_prediction_test_private.csv"])  # Private 測試題檔
    with ctx.Pool(args.workers) as pool:  # 平行萃取測試對局的視角
        tviews = list(pool.imap(game_view, [g for q in questions for g in q["games"]], chunksize=256))  # 全部測試對局攤平後處理
    test_views, pos = [], 0  # 依題目切回
    for q in questions:  # 逐題取回自己的對局
        test_views.append(tviews[pos:pos + len(q["games"])])  # 依局數切出這一題的對局視角
        pos += len(q["games"])  # 位置移到下一題的起點
    test_n = np.array([q["n"] for q in questions])  # 每個測試題的局數
    test_qid = np.array([q["question_id"] for q in questions])  # 每個測試題的題號
    log(f"test views: {len(tviews)} games, {len(questions)} questions")  # 回報測試對局數與題數
    gate_views = [[views[key_index[k]] for k in ks] for ks in gate_keys]  # 每個 gate 題的對局視角
    truth = np.array([pidx[p] for p in gpid])  # gate 題的正確玩家索引
    need = [np.unique(np.concatenate([v[1][:, j] for vs in gate_views + test_views for v in vs])) for j in range(4)]  # 查詢會用到的開局鍵，只為這些鍵建表
    rep = {"players": n_candidates, "rows": int(len(rows)), "gate_questions": len(gate_keys),  # 報告的基本資訊
        "gate_players": len(gate_players), "comps": list(COMPS)}  # gate 玩家數與成分名稱清單
    # ---- A：池內
    log("A: fitting without the gate questions' games")  # 情境 A 開始
    pools = fit_scenario(views, marks, player_of_game,  # 只扣掉 gate 題本身的對局
        ~rows.game_key.isin(gate_games).to_numpy(), need, n_candidates, log)  # 可用對局遮罩（排除 gate 對局）與其餘設定
    in_pool_scores = score_questions(pools, gate_views, n_candidates)  # 情境 A 下 gate 題的成分分數
    del pools  # 分數算完後釋放情境 A 的池
    log("A: scored")  # 回報情境 A 評分完成
    valid = np.ones(n_candidates, bool)  # 全部候選人都有效
    half = np.array([int(p[-1], 16) % 2 if p[-1] in "0123456789abcdef" else len(p) % 2 for p in gpid])  # 依玩家 id 末碼把 gate 玩家分成兩半
    ws, in_pool_fused = [], np.zeros((len(gate_keys), n_candidates))  # 兩半的權重與交叉擬合的融合分數
    for h in (0, 1):  # 交叉擬合：一半擬合、另一半套用
        fit_q = np.flatnonzero(half == h)  # 這一半的題目，用來擬合權重
        app_q = np.flatnonzero(half != h)  # 另一半的題目，套用擬合出的權重
        w = fit_weights([standardise(in_pool_scores[c][fit_q]) for c in COMPS], truth[fit_q])  # 在這一半上擬合融合權重
        ws.append(w.tolist())  # 記下這一半的權重
        in_pool_fused[app_q] = fuse({c: in_pool_scores[c][app_q] for c in COMPS}, valid, w)  # 套用到另一半
    w_mean = np.mean(ws, axis=0)  # 兩半權重的平均，供 B、C 使用
    rep["fusion_weights_halves"] = ws  # 兩半各自的權重寫入報告
    rep["fusion_weights_mean"] = w_mean.tolist()  # 平均權重寫入報告
    in_pool_top1, in_pool_top2, in_pool_margin = top2(in_pool_fused)  # 池內題的前兩名與邊際
    A_correct = in_pool_top1 == truth  # 第一名是否認對（等於正確玩家）
    A_post = label_post(in_pool_fused, plabel)  # 池內題的標籤後驗
    comp_top1 = {c: float((np.argmax(in_pool_scores[c], 1) == truth).mean()) for c in COMPS}  # 各成分單獨的 top-1 正確率
    rep["A"] = {"top1_by_component": comp_top1, "fused_top1": float(A_correct.mean()),  # 各成分與融合的 top-1、融合的 top-5
        "fused_top5": float(np.mean([(in_pool_fused[q] > in_pool_fused[q, truth[q]]).sum() < 5  # 融合 top-5：分數高於本人的候選人少於 5 位
                    for q in range(len(truth))])),  # 走過每個 gate 題
                "fused_top1_by_n_group": {str(g): float(A_correct[np.isin(gate_n_games, list(r))].mean())  # 各局數組的融合 top-1
                    for g, r in NGROUP.items()},  # 走過各局數組
                "median_margin_correct": float(np.median(in_pool_margin[A_correct])) if A_correct.any() else None,  # 認對與認錯時的邊際中位數
                "median_margin_wrong": float(np.median(in_pool_margin[~A_correct])) if (~A_correct).any() else None,  # 認錯時的邊際中位數，沒有認錯則為 None
                "wrong_match_label_equal": float((plabel[in_pool_top1[~A_correct]] == gate_labels[~A_correct]).mean())  # 認錯時配到同級玩家的比例
                if (~A_correct).any() else None,  # 沒有認錯的題時為 None
                "wrong_match_label_within1": float(  # 認錯時配到差一級以內的比例
                    (np.abs(plabel[in_pool_top1[~A_correct]] - gate_labels[~A_correct]) <= 1).mean())  # 第一名與題目玩家的等級差不超過 1
                if (~A_correct).any() else None}  # 沒有認錯的題時為 None
    log(f"A: top-1 by component {json.dumps({k: round(v, 3) for k, v in comp_top1.items()})}; fused top-1 "  # 回報情境 A 的結果
        f"{A_correct.mean():.3f}, by n group {json.dumps({k: round(v, 3) for k, v in rep['A']['fused_top1_by_n_group'].items()})}; weights {np.round(w_mean, 2).tolist()}")  # 訊息後半：融合 top-1、各局數組與權重
    # ---- B：池外
    log("B: fitting without the gate players")  # 情境 B 開始
    pools = fit_scenario(views, marks, player_of_game,  # gate 玩家的全部對局都扣掉
        ~rows.player_id.isin(gate_players).to_numpy(), need, n_candidates, log)  # 可用對局遮罩（排除 gate 玩家）與其餘設定
    SB = score_questions(pools, gate_views, n_candidates)  # 情境 B 下 gate 題的成分分數（玩家不在池內）
    del pools  # 分數算完後釋放情境 B 的池
    validB = ~np.isin(players, list(gate_players))  # 有效候選人的遮罩：只剩非 gate 玩家
    vB = np.flatnonzero(validB)  # 有效候選人的全域索引
    FB = fuse(SB, validB, w_mean)  # 以平均權重在有效候選人上融合
    B1v, _, out_pool_margin = top2(FB)  # 第一名（有效候選人內的索引）與邊際
    out_pool_top1 = vB[B1v]  # 第一名換回全域索引
    B_post = label_post(FB, plabel[validB])  # 池外題的標籤後驗，只含有效候選人的標籤
    rep["B"] = {"candidates": int(validB.sum()),  # 候選人數與池外邊際的分位數
        "margin_quantiles": {str(q): float(np.quantile(out_pool_margin, q)) for q in (0.5, 0.9, 0.95, 0.99, 0.999)},  # 池外邊際在五個分位點的值
                "label_equal_all": float((plabel[out_pool_top1] == gate_labels).mean()),  # 池外題的第一名（必為他人）與題目玩家同級、差一級以內的比例
                "label_within1_all": float((np.abs(plabel[out_pool_top1] - gate_labels) <= 1).mean())}  # 與題目玩家差一級以內的比例
    for share in (0.01, 0.02, 0.05, 0.1):  # 只看邊際最高的一小部分
        top = out_pool_margin >= np.quantile(out_pool_margin, 1 - share)  # 邊際在前 share 的題目
        rep["B"][f"top{int(share * 100)}pct_label_equal"] = float(  # 有把握的誤配落在同級玩家的比例
            (plabel[out_pool_top1[top]] == gate_labels[top]).mean())  # 邊際最高那一批的第一名與題目玩家同級
        rep["B"][f"top{int(share * 100)}pct_label_within1"] = float(  # 有把握的誤配落在差一級以內的比例
            (np.abs(plabel[out_pool_top1[top]] - gate_labels[top]) <= 1).mean())  # 邊際最高那一批的等級差不超過 1
    rep["thresholds"] = {}  # 各局數組的接受門檻
    for n_games_group, n_games_range in NGROUP.items():  # 逐一局數組
        sel = np.isin(gate_n_games, list(n_games_range))  # 屬於此局數組的 gate 題
        d = {}  # 此組各分位門檻的結果
        for q in (0.9, 0.95, 0.99, 0.995):  # 以池外邊際的分位數當門檻
            t = float(np.quantile(out_pool_margin[sel], q))  # 門檻：此組池外邊際的 q 分位
            above = in_pool_margin[sel] > t  # 池內題的邊際超過門檻者
            d[str(q)] = {"t": t, "A_share_above": float(above.mean()),  # 超過比例、精確率與召回率
                "A_precision_above": float(A_correct[sel][above].mean()) if above.any() else None,  # 超過門檻者的精確率，沒有時為 None
                "A_recall": float((above & A_correct[sel]).mean())}  # 超過門檻且認對的比例（召回率）
        rep["thresholds"][str(n_games_group)] = d  # 存入報告
    log_scenario_b_summary(log, rep)  # 回報情境 B 的邊際與同級率
    out = Path(args.out)  # 輸出 JSON 報告的路徑
    out.parent.mkdir(parents=True, exist_ok=True)  # 建立輸出資料夾，已存在也不報錯
    np.savez_compressed(out.with_suffix(".gate.npz"), y=gate_labels, n=gate_n_games,  # 寫出 gate 結果：題目資訊與候選人
        pid=gpid, half=half, players=players, plabel=plabel, truth=truth,  # 題目玩家、half 分組、候選人與其等級、真值
                        A_top1=in_pool_top1, A_top2=in_pool_top2, A_margin=in_pool_margin,  # 情境 A 的配對結果
                        A_correct=A_correct, A_post=A_post, A_top1_label=plabel[in_pool_top1],  # 是否認對、後驗與第一名的等級
                        B_top1=out_pool_top1, B_margin=out_pool_margin,  # 情境 B 的配對結果與權重
                        B_post=B_post, B_top1_label=plabel[out_pool_top1], w=w_mean)  # 後驗、第一名的等級與融合權重
    # ---- C：測試
    log("C: fitting on all games")  # 情境 C 開始
    pools = fit_scenario(views, marks, player_of_game, np.ones(len(rows), bool), need, n_candidates, log)  # 以全部訓練對局擬合
    ST = score_questions(pools, test_views, n_candidates)  # 情境 C 下測試題的成分分數
    del pools  # 分數算完後釋放情境 C 的池
    FT = fuse(ST, valid, w_mean)  # 以平均權重融合測試題的成分分數
    test_top1, test_top2, test_margin = top2(FT)  # 測試題的前兩名與邊際
    T_post = label_post(FT, plabel)  # 測試題的標籤後驗
    ct7 = pd.read_csv(ct7_path, dtype=str).set_index("question_id")["pred_rank"].reindex(test_qid).map(RANK).to_numpy()  # ct7 提交檔的答案（對照用）
    rep["test"] = {"questions": int(len(test_views)), "games": int(len(tviews)),  # 測試端報告
        "mixture_in_pool_share_by_n": {}, "ct7_agreement_top1_label_by_margin_decile": {}}  # 待填的池內占比與 ct7 吻合度
    for n_games_group, n_games_range in NGROUP.items():  # 逐一局數組
        sel = np.isin(gate_n_games, list(n_games_range))  # 對應此局數組的 gate 題，當池內與池外參考
        obs = test_margin[test_n == n_games_group]  # 該局數測試題的邊際，當觀測值
        rep["test"]["mixture_in_pool_share_by_n"][str(n_games_group)] = fit_p(obs,  # 估計測試題玩家在池內的占比
            in_pool_margin[sel], out_pool_margin[sel]) if len(obs) else None  # 該組的池內、池外邊際；沒有觀測時為 None
    order = np.argsort(-test_margin)  # 依邊際由高到低排序
    for i, idx in enumerate(np.array_split(order, 10)):  # 分成十等分
        rep["test"]["ct7_agreement_top1_label_by_margin_decile"][str(i)] = {"margin_min": float(test_margin[idx].min()),  # 第一名的標籤與 ct7 答案的吻合度
            "label_equal_ct7": float((plabel[test_top1[idx]] == ct7[idx]).mean()),  # 第一名等級與 ct7 答案相同的比例
            "within1": float((np.abs(plabel[test_top1[idx]] - ct7[idx]) <= 1).mean())}  # 與 ct7 差一級以內的比例
    for n_games_group in NGROUP:  # 逐一局數組
        tB = rep["thresholds"][str(n_games_group)]["0.99"]["t"]  # 此局數組的池外 q99 門檻
        sel = test_n == n_games_group  # 該局數的測試題
        rep["test"][f"n{n_games_group}_share_above_B_q99"] = (float((test_margin[sel] > tB).mean())  # 超過門檻的測試題占比
            if sel.any() else None)  # 該組沒有題目時為 None
    log_scenario_c_summary(log, rep)  # 回報情境 C 的占比與吻合度
    np.savez_compressed(out.with_suffix(".test.npz"), qid=test_qid, n=test_n, top1=test_top1, top2=test_top2,  # 寫出測試端結果（ident_ct8.py 讀取）
        margin=test_margin, post=T_post, top1_label=plabel[test_top1],  # 邊際、後驗與第一名的等級
        top1_player=players[test_top1], players=players, plabel=plabel, w=w_mean)  # 第一名的玩家、候選人清單、等級與權重
    out.write_text(json.dumps(rep, indent=1, default=float))  # 寫出 JSON 報告
    log(f"written {out}")  # 回報報告已寫出與路徑


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
