"""Section 4M M90 (2026-11-12): per-ply trunk vectors of the 595,379 training games that have none, in a compact form, so that the
sequence identity model (M88) can train on, and build prototypes from, all 1,000,000 games. Same network, projection and replay as
scripts/trunk_extract.py; kept per ply (t < 256): the 128 values quantised to int8 (round((x - mu) / sd * 20), clipped to +-127; mu, sd
per dimension from stored parts, results/m90/glstats.npz), the played point, the mover; per game: length, the owner's colour.
  --stats                               writes results/m90/glstats.npz from stored parts (CPU)
  sbatch --gres=gpu:8 -c 96 ... bash scripts/nano4/shards.sh 8 python -I scripts/m_series/m90_ply_extract.py --job 0 --njobs 3 --workers 10
"""
import argparse  # 解析命令列參數
import multiprocessing as mp  # 平行重放棋譜
import os  # 以改名的方式換上寫完的檔案
import sys  # 設定匯入路徑
import time  # 計時
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算
import pandas as pd  # 讀取既有分段檔的局鍵
import torch  # 在 GPU 上跑 Human SL 主幹

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"),  # 加入本專案 src、scripts、實驗腳本與競賽一（aicup_pid）的 src
    str(ROOT / "scripts/m_series"), str(Path.home() / "BK_AICUP_2026-2/src")]  # 同目錄 m_series 與競賽一的 src
import m81_tactic_id as m81  # noqa: E402  讀取全部訓練對局
import trunk_extract as te  # noqa: E402  沿用相同的網路、投影與重放
from aicup.humansl import load_humansl  # noqa: E402  載入 Human SL 網路
from aicup.l1b import neutral_rows, trunk_features  # noqa: E402  中性的中繼資料列與主幹特徵
STATS = ROOT / "results/m90/glstats.npz"  # 量化用的統計量檔
OUTS = {0: ROOT / "results/m90_ply0", 1: ROOT / "results/m90_ply1", 2: ROOT / "results/m90_ply2"}  # 三個工作各自的輸出資料夾
VEC = [ROOT / "results/trunk_vec", ROOT / "results/trunk_vec_x40", ROOT / "results/trunk_vec_x80"]  # 已有逐手向量的資料夾
T_MAX, QUANT_SCALE = 256, 20.0  # 每局保留 256 手、量化倍率 20


def safe_replay(task):  # 重放一局，失敗時不中斷整批
    try:  # 嘗試重放
        return te.replay(task)  # 每手的輸入特徵
    except Exception as e:  # 重放無法處理的棋譜：略過
        return (task[0], None, repr(e)[:80])  # 回傳局鍵與錯誤摘要


def main():  # 補算逐手向量，或只計算量化統計量
    parser = argparse.ArgumentParser()  # 建立參數解析器
    parser.add_argument("--stats", action="store_true")  # 統計量模式：只計算量化用的統計量
    parser.add_argument("--job", type=int, default=0)  # 本次執行是第幾個工作
    parser.add_argument("--njobs", type=int, default=3)  # 工作的總數
    parser.add_argument("--shard", type=int, default=0)  # 本次執行是第幾個分片
    parser.add_argument("--nshards", type=int, default=1)  # 分片的總數
    parser.add_argument("--workers", type=int, default=10)  # 重放用的行程數
    parser.add_argument("--part", type=int, default=200)  # 每個分段檔的局數
    parser.add_argument("--batch", type=int, default=256)  # 網路推論的批次大小
    parser.add_argument("--sub", type=int, default=0)  # 修補用：本副本負責的餘數
    parser.add_argument("--nsub", type=int, default=1,  # 修補用：子切分的份數
        help="repair runs: this copy takes the parts k with k %% nsub == sub")  # 說明文字：本份只取 k 除以 nsub 餘 sub 的分段
    args = parser.parse_args()  # 解析命令列參數
    start_time = time.time()  # 開始時間，用來回報耗時
    if args.stats:  # --stats：只計算量化用的統計量
        s1 = np.zeros(128)  # 各維的一次和
        s2 = np.zeros(128)  # 各維的二次和
        n_plies = 0  # 累計的手數
        for f in sorted((VEC[0] / "fold1").glob("moves_s*_p*.npz"))[::3]:  # 折 1 的逐手向量檔，每 3 個取 1 個
            with np.load(f) as z:  # 開啟向量檔
                X = np.hstack([z["g"], z["l"]]).astype(np.float64)  # 每手 128 維（盤面 64＋落點 64）
            s1 += X.sum(0)  # 累加各維的一次和
            s2 += (X * X).sum(0)  # 累加各維的二次和
            n_plies += len(X)  # 累加手數
        dim_mean = s1 / n_plies  # 各維的平均
        dim_std = np.sqrt(np.maximum(s2 / n_plies - dim_mean * dim_mean, 1e-12))  # 各維的標準差，變異數下限 1e-12
        STATS.parent.mkdir(parents=True, exist_ok=True)  # 建立統計量檔的資料夾
        np.savez(STATS, mu=dim_mean.astype(np.float32), sd=dim_std.astype(np.float32))  # 平均與標準差寫入 glstats.npz
        print(f"stats from {n_plies} plies written", flush=True)  # 回報用了多少手
        return  # 統計量模式到此結束
    st = np.load(STATS)  # 讀入量化統計量
    dim_mean, dim_std = st["mu"], st["sd"]  # 量化用的各維平均與標準差
    out_dir = OUTS[args.job]  # 本工作的輸出資料夾
    out_dir.mkdir(parents=True, exist_ok=True)  # 建立輸出資料夾
    rows = m81.load_rows()  # 讀入全部訓練對局
    have = set()  # 已有向量的局鍵集合，稍後填入
    for d in VEC:  # 已有逐手向量的資料夾
        for p in d.glob("fold*/games_s*_p*.csv"):  # 逐一分段檔
            have.update(pd.read_csv(p, usecols=["game_key"], dtype=str)["game_key"])  # 記下已有向量的局鍵
    todo = np.array(sorted(set(rows.game_key) - have))  # 待補算的對局：還沒有向量的局鍵
    mine = todo[args.job::args.njobs][args.shard::args.nshards]  # 依工作與分片切出本份
    sgf = dict(zip(rows.game_key, zip(rows.sgf_content, rows.color)))  # 局鍵→（棋譜、顏色）
    del rows  # 釋放訓練對局表的記憶體
    print(f"{len(todo)} games without stored vectors; this shard: {len(mine)} ({time.time() - start_time:.0f} s)",  # 記錄待補算與本份的局數
        flush=True)  # 立即輸出不緩衝
    config = torch.load(te.CKPT, map_location="cpu", weights_only=True)["config"]  # 從檢查點取出網路設定
    pool = mp.get_context("fork").Pool(args.workers, initializer=te.init_worker, initargs=(config,))  # 以網路設定初始化重放用的行程池
    try:  # 確保最後會關閉行程池
        model, _ = load_humansl(str(te.CKPT), "cuda")  # 載入 Human SL 主幹到 GPU
        model.eval()  # 切到評估模式
        nrows = neutral_rows()  # 中性的中繼資料列
        proj = None  # 投影延後到第一次需要時建立
        plies = 0  # 已處理手數的計數
        skipped = 0  # 略過局數的計數
        infer_start = time.time()  # 推論開始時間，用來算速度
        for part_index, start in enumerate(range(0, len(mine), args.part)):  # 每 --part 局寫成一個分段檔
            path = out_dir / f"ply_j{args.job}of{args.njobs}_s{args.shard}of{args.nshards}_p{part_index:05d}.npz"  # 分段檔名含工作、分片與序號
            if path.exists() or part_index % args.nsub != args.sub:  # 已經完成，或屬於其他修補副本
                continue  # 略過
            keys = mine[start:start + args.part]  # 這個分段檔的局鍵
            res = list(pool.map(safe_replay, [(q, *sgf[q]) for q in keys], chunksize=2))  # 平行重放這些棋譜
            done = [d for d in res if d[1] is not None and len(d[3]) > 0]  # 剔除失敗與沒有著手的棋譜
            skipped += len(res) - len(done)  # 累計略過的局數
            if not done:  # 這一段沒有任何可用的對局：不寫檔
                continue  # 略過
            if proj is None:  # 第一次需要時才建立投影
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):  # 不需梯度，以 bf16 計算
                    trunk, _, _, _ = trunk_features(model, torch.as_tensor(done[0][1][:1]).cuda(),  # 跑一個局面以取得主幹的通道數
                        torch.as_tensor(done[0][2][:1]).cuda(), torch.as_tensor(done[0][4][:1]).cuda().long(), nrows)  # 其餘輸入張量（各取第一筆）與列數 nrows
                proj = te.projections(trunk.shape[1], trunk.device)  # 與 trunk_extract.py 相同的固定隨機投影
            lens = np.array([len(d[3]) for d in done])  # 每局手數
            bins = np.concatenate([d[1] for d in done])  # 串接各局的盤面特徵
            globs = np.concatenate([d[2] for d in done])  # 串接各局的全域特徵
            pos = np.concatenate([d[3] for d in done])  # 串接各局的落點
            mover = np.concatenate([d[4] for d in done])  # 串接各局的下子方
            g, l = te.vectors(model, bins, globs, pos, mover, proj[0], proj[1], nrows, args.batch)  # 每手兩個 64 維向量：池化向量與落點向量
            t = np.concatenate([np.arange(n) for n in lens])  # 每一手在所屬對局中的手數
            keep = t < T_MAX  # 只保留前 256 手
            q = np.clip(np.rint((np.hstack([g, l])[keep].astype(np.float32) - dim_mean) / dim_std * QUANT_SCALE),  # 標準化後乘 20 量化成 int8（截到 ±127）
                -127, 127).astype(np.int8)  # 截到 ±127 後轉成 int8
            subj = np.array([int(d[4][d[5]][0]) if d[5].any() else 0 for d in done], np.int8)  # 主人的顏色：取本人第一手的下子方，沒有則記 0
            tmp = path.with_name(path.name + ".tmp.npz")  # 暫存檔的檔名
            np.savez(tmp, key=np.array([d[0] for d in done]), LEN=np.minimum(lens, T_MAX).astype(np.int16),  # 先把這一段的資料寫入暫存檔
                SUBJ=subj, POS=pos[keep].astype(np.int16), MOV=mover[keep].astype(np.int8), GLQ=q)  # 主體顏色、保留手的落點與執子方、量化向量 GLQ
            os.replace(tmp, path)  # 改名成正式檔，避免留下不完整的分段檔
            plies += int(lens.sum())  # 累計已處理的手數
            if part_index % 20 == 0:  # 分段檔序號為 20 的倍數時記錄進度
                print(f"part {part_index + 1}/{(len(mine) + args.part - 1) // args.part}: {plies} plies, "  # 手數、速度與略過的局數
                    f"{plies / (time.time() - infer_start):.0f} plies/s, skipped {skipped}", flush=True)  # 訊息後半：每秒手數與略過局數
        print(f"done: {len(mine)} games, {plies} plies, skipped {skipped}, {(time.time() - start_time) / 60:.1f} min",  # 本份完成的摘要
            flush=True)  # 立即輸出不緩衝
    finally:  # 不論成功或失敗
        pool.close()  # 關閉行程池，不再接新工作
        pool.join()  # 等所有工作行程結束


if __name__ == "__main__":  # 直接執行時
    main()  # 執行補算
