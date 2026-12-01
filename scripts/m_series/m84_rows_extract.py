"""Section 4M M84 (2026-11-11): the per-game-side trunk rows (mean and standard deviation of the 64 + 64 per-ply trunk vectors, as
m82_cond_id.py's rows stage) of every training row that has NO stored trunk vectors yet (results/trunk_vec, _x40, _x80 hold about 405k of
the 1,000,000 games). Same network, projection, replay and fp16 rounding as scripts/trunk_extract.py; the per-ply vectors are not kept
(disk), only the two 256-dim rows per game. Resumes per part.
  sbatch --gres=gpu:8 -c 96 ... bash scripts/nano4/shards.sh 8 python -I scripts/m_series/m84_rows_extract.py --job 0 --njobs 3 --workers 10
"""
import argparse  # 解析命令列參數
import multiprocessing as mp  # 平行重放棋譜
import os  # 以 os.replace 完成寫檔
import sys  # 調整模組搜尋路徑
import time  # 計時
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 陣列運算
import pandas as pd  # 讀取已有向量的棋局表
import torch  # 主幹網路推論

ROOT = Path.cwd()  # 以目前目錄當專案根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"),  # 加入本專案、scripts、同目錄與競賽一的程式
    str(ROOT / "scripts/m_series"), str(Path.home() / "BK_AICUP_2026-2/src")]  # 同目錄 m_series 與競賽一的 src
import m81_tactic_id as m81  # noqa: E402  訓練列的載入
import trunk_extract as te  # noqa: E402  與 scripts/trunk_extract.py 相同的重放、投影與向量計算
from aicup.humansl import load_humansl  # noqa: E402  載入 KataGo Human SL 網路（humanv0）
from aicup.l1b import neutral_rows, trunk_features  # noqa: E402  中性的後設資料列與主幹特徵

OUT = ROOT / "results/m84_rowsp"  # 第二次執行：另外存各階段的平均（第一次執行的部分檔案留在 results/m84_rows，未使用）
VEC = [ROOT / "results/trunk_vec", ROOT / "results/trunk_vec_x40", ROOT / "results/trunk_vec_x80"]  # 已存有主幹向量的三批對局


def safe_replay(task):  # 重放失敗時不中斷整批
    try:  # 嘗試重放
        return te.replay(task)  # 回傳每手的輸入
    except Exception as e:  # 重放無法處理的棋譜：這局不產生列
        return (task[0], None, repr(e)[:80])  # 回傳棋局鍵與錯誤摘要


def side_rows(ply_vecs, row, target, ply_index, n_g):  # 每局雙方的列與分階段平均（AI_CUP_2026-2 的 experiments/pid_v2_phase_rows.py 也匯入此函式）
    """Per game and side (0 = the target's plies, 1 = the opponent's): the 256-dim row (mean, std over the side's plies), the ply
    count, and the phase means [384] = the mean vector over the side's plies with ply_index < 60, 60 <= ply_index < 150, ply_index >= 150 (zeros if none)."""
    out = np.zeros((2, n_g, 256), np.float32)  # 每局雙方的列（平均接標準差，256 維）
    phase_means = np.zeros((2, n_g, 384), np.float16)  # 每局雙方三個階段的平均（384 維）
    cnt = np.zeros((2, n_g), np.int32)  # 每局雙方的手數
    for side, side_mask in enumerate((target, ~target)):  # 0 = 本人、1 = 對手
        ply_game = row[side_mask]  # 這一方每手所屬的棋局
        order = np.argsort(ply_game, kind="stable")  # 依棋局穩定排序的順序
        xs = ply_vecs[side_mask][order]  # 這一方的向量，排成同局相連
        ply_counts = np.bincount(ply_game, minlength=n_g)  # 每局這一方的手數
        has_plies = ply_counts > 0  # 這一方有手的棋局
        if not has_plies.any():  # 這一方沒有任何手
            continue  # 略過
        starts = (np.cumsum(ply_counts) - ply_counts)[has_plies]  # 各局在排序後向量中的起點
        s1 = np.add.reduceat(xs, starts, axis=0)  # 每局的一次和
        s2 = np.add.reduceat(xs * xs, starts, axis=0)  # 每局的平方和
        mean = s1 / ply_counts[has_plies][:, None]  # 每局的平均
        out[side][has_plies] = np.hstack([mean, np.sqrt(  # 列＝平均接標準差，共 256 維
                    np.maximum(s2 / ply_counts[has_plies][:, None] - mean * mean, 0.0))])  # 標準差：平方平均減平均平方，下限 0
        cnt[side] = ply_counts  # 記下這一方每局的手數
        for k, pm in enumerate((ply_index < 60, (ply_index >= 60) & (ply_index < 150), ply_index >= 150)):  # 三個階段：手數索引 ply_index（0 起算）< 60、60-149、>= 150
            mm = side_mask & pm  # 這一方在本階段的手
            ply_game = row[mm]  # 這些手所屬的棋局
            ply_counts = np.bincount(ply_game, minlength=n_g)  # 每局在本階段的手數
            has_plies = ply_counts > 0  # 本階段有手的棋局
            if has_plies.any():  # 有手才計算
                order = np.argsort(ply_game, kind="stable")  # 本階段的手依棋局穩定排序
                phase_means[side][has_plies, 128 * k:128 * (k + 1)] = np.add.reduceat(ply_vecs[mm][order],  # 本階段的平均向量（128 維），填入對應的區段
                    (np.cumsum(ply_counts) - ply_counts)[has_plies], axis=0) / ply_counts[has_plies][:, None]  # 各局起點分段加總，再除以該局手數
    return out, phase_means, cnt  # 回傳列、階段平均與手數


def main():  # 主流程
    ap = argparse.ArgumentParser()  # 建立命令列參數解析器
    ap.add_argument("--job", type=int, default=0)  # --job：這個工作的編號
    ap.add_argument("--njobs", type=int, default=1)  # --njobs：工作總數
    ap.add_argument("--shard", type=int, default=0)  # --shard：這個分片的編號
    ap.add_argument("--nshards", type=int, default=1)  # --nshards：分片總數
    ap.add_argument("--workers", type=int, default=10)  # --workers：重放用的工作行程數
    ap.add_argument("--part", type=int, default=200)  # --part：每段的局數
    ap.add_argument("--batch", type=int, default=256)  # --batch：推論的批次大小
    ap.add_argument("--limit", type=int, default=0)  # --limit：局數上限，0 表示不限
    args = ap.parse_args()  # 解析命令列參數
    start_time = time.time()  # 計時起點
    OUT.mkdir(parents=True, exist_ok=True)  # 建立輸出資料夾
    rows = m81.load_rows()  # 讀入訓練列
    have = set()  # 已有主幹向量的棋局鍵
    for d in VEC:  # 三批已有向量的資料夾
        for p in d.glob("fold*/games_s*_p*.csv"):  # 各分段檔的棋局表
            have.update(pd.read_csv(p, usecols=["game_key"], dtype=str)["game_key"])  # 記下已有向量的棋局
    todo = np.array(sorted(set(rows.game_key) - have))  # 尚無向量的局，排序後固定順序
    mine = todo[args.job::args.njobs][args.shard::args.nshards]  # 依工作與分片取出本分片的局
    mine = mine[:args.limit] if args.limit else mine  # 有設局數上限時只取前幾局
    sgf = dict(zip(rows.game_key, zip(rows.sgf_content, rows.color)))  # 棋局鍵對應（棋譜, 執色）
    del rows  # 釋放訓練表
    print(f"{len(have)} games have vectors, {len(todo)} do not; this shard: {len(mine)} "  # 印出待算局數
        f"({time.time() - start_time:.0f} s)", flush=True)  # 訊息後半：經過秒數，立即輸出
    config = torch.load(te.CKPT, map_location="cpu", weights_only=True)["config"]  # 讀出網路設定，給工作行程建特徵
    pool = mp.get_context("fork").Pool(args.workers, initializer=te.init_worker, initargs=(config,))  # 重放用的工作行程池
    try:  # 確保最後關閉行程池
        model, _ = load_humansl(str(te.CKPT), "cuda")  # 載入 Human SL 網路到 GPU
        model.eval()  # 切到評估模式
        nrows = neutral_rows()  # 中性的後設資料列
        proj = None  # 隨機投影，第一次需要時才建立
        plies = 0  # 已處理的手數
        skipped = 0  # 略過的局數
        infer_start = time.time()  # 推論的計時起點
        for part_index, start in enumerate(range(0, len(mine), args.part)):  # 逐段處理，每段 args.part 局
            path = OUT / f"rows_j{args.job}of{args.njobs}_s{args.shard}of{args.nshards}_p{part_index:05d}.npz"  # 本段的輸出檔
            if path.exists():  # 已完成的段（續跑）
                continue  # 略過
            keys = mine[start:start + args.part]  # 本段要處理的棋局鍵
            res = list(pool.imap(safe_replay, [(q, *sgf[q]) for q in keys], chunksize=2))  # 平行重放各局棋譜
            done = [d for d in res if d[1] is not None and len(d[3]) > 0]  # 保留重放成功且有手的局
            skipped += len(res) - len(done)  # 累計略過的局數
            if not done:  # 本段沒有可用的局
                continue  # 略過
            if proj is None:  # 第一次需要建立投影
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):  # 不算梯度，以 bf16 推論
                    trunk, _, _, _ = trunk_features(model, torch.as_tensor(done[0][1][:1]).cuda(),  # 試算一個局面以取得主幹通道數
                        torch.as_tensor(done[0][2][:1]).cuda(), torch.as_tensor(done[0][4][:1]).cuda().long(), nrows)  # 其餘輸入張量（各取第一筆）與列數 nrows
                proj = te.projections(trunk.shape[1], trunk.device)  # 與 trunk_extract.py 同一種子的隨機投影
            lens = np.array([len(d[3]) for d in done])  # 各局手數
            bins = np.concatenate([d[1] for d in done])  # 合併各局每手的盤面輸入
            globs = np.concatenate([d[2] for d in done])  # 合併各局每手的全域輸入
            pos = np.concatenate([d[3] for d in done])  # 合併各局每手的落點
            mover = np.concatenate([d[4] for d in done])  # 合併各局每手的落子方
            target = np.concatenate([d[5] for d in done])  # 合併各局每手是否為本人所下的標記
            g, l = te.vectors(model, bins, globs, pos, mover, proj[0], proj[1], nrows, args.batch)  # 每手的盤面平均與落點向量
            out, ph, cnt = side_rows(np.hstack([g, l]).astype(np.float64), np.repeat(np.arange(len(done)), lens),  # 每局雙方的列與階段平均
                target, np.concatenate([np.arange(n) for n in lens]), len(done))  # 主體側、局內手序與局數
            tmp = path.with_name(path.name + ".tmp.npz")  # 暫存檔路徑
            np.savez(tmp, key=np.array([d[0] for d in done]), T=out[0],  # 把雙方的列、階段平均與手數寫到暫存檔
                O=out[1], PT=ph[0], PO=ph[1], nT=cnt[0], nO=cnt[1])  # 對手列、雙方階段平均與雙方手數
            os.replace(tmp, path)  # 再改名成正式檔，避免留下不完整的檔
            plies += int(lens.sum())  # 累計已處理的手數
            if part_index % 20 == 0:  # 每 20 段報告一次
                print(f"part {part_index + 1}/{(len(mine) + args.part - 1) // args.part}: {plies} plies, "  # 印出進度與速度
                    f"{plies / (time.time() - infer_start):.0f} plies/s, skipped {skipped}", flush=True)  # 訊息後半：每秒手數與略過局數
        print(f"done: {len(mine)} games, {plies} plies, skipped {skipped}, {(time.time() - start_time) / 60:.1f} min",  # 印出完成摘要
            flush=True)  # 立即輸出不緩衝
    finally:  # 無論成功與否
        pool.close()  # 不再接受新工作
        pool.join()  # 等工作行程結束，關閉工作行程池


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
