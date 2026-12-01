#!/usr/bin/env python
"""Section 4M M124 (2026-11-14): test-time symmetry averaging of the QUERY vectors of the symmetry-augmented identity networks.

M120's preview: the anchors follow the share of opponents recognised with a clear margin, and that share reacts to averaging
(several seeds) much more than to one network's held-out accuracy. A network trained with a random board symmetry per episode is
roughly, not exactly, invariant to the orientation of a game; the mean of its vectors over the eight orientations of the query
game is a free average of eight correlated readings. Here every finished network of results/m120 re-embeds its queries (the
opponent and target sides of its validation games, the held-out games, the test games) under the eight symmetries of the move
coordinates (trunk vectors unchanged, as in training), the unit vectors are averaged and renormalised; prototypes unchanged.
Output: results/m84_cache/var_<name>.npz in m84_variant.py's format (protos from results/m120, the averaged query vectors), and a
report (the identity orientation must reproduce the stored vectors; cosine between orientations; held-out top-1 of the plain and
the averaged queries per network).

  sbatch -p 16gpus --gres=gpu:8 -c 96 ... run.sbatch python -I scripts/m_series/m124_tta_queries.py --seeds 0 --name S4t
"""
import argparse  # 解析命令列參數
import json  # 寫出並在合併時讀回每個網路的報告
import os  # fork 子行程、設定 GPU
import sys  # 調整模組搜尋路徑與錯誤結束
import time  # 計時
from pathlib import Path  # 路徑處理

import numpy as np  # 陣列運算

ROOT = Path.cwd()  # 專案根目錄（須在根目錄執行）
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同資料夾的實驗模組可被匯入
import m88_seqid as base  # noqa: E402  匯入前須先設定 sys.path；序列身分網路的載入器與模型
from m112_idaug import sym_table  # noqa: E402  八種盤面對稱的對照表

WORK_ROOT = Path(os.environ.get("AICUP_WORK", "/work/u2507115"))  # 叢集上不放進儲存庫的大型檔案根目錄；可用環境變數 AICUP_WORK 覆寫

OUT, CK, TMP = ROOT / "results/m120", WORK_ROOT / "m120_ckpt", ROOT / "results/m124_parts"  # M120 的輸出與檢查點、本程式的中間檔資料夾


def one(net_name, seed, games, test_games, log):  # 一個網路的查詢在八個方位下重新嵌入並平均
    import torch  # 子行程內才匯入 torch
    dev = "cuda"  # 在 GPU 上計算
    tag = f"{net_name}{f'_s{seed}' if seed else ''}"  # 網路標籤（種子非 0 時加上 _s 種子）
    D_OUT = base.D_OUT  # 身分向量的輸出維度
    SYM = sym_table()  # 八種盤面對稱的落點對照表
    st = torch.load(CK / f"ckpt_{tag}.pt", map_location=dev, weights_only=False)  # 載入此網路的檢查點
    assert "opt" not in st, f"{tag}: the network is still training"  # 只用訓練完成後的精簡檢查點：還帶 opt 表示仍在訓練，中止
    net = base.build_model().to(dev)  # 建立模型並放到 GPU
    net.load_state_dict(st["best_state"])  # 載入最佳狀態的權重
    net.eval()  # 切到評估模式
    queries = np.load(base.CACHE / "queries.npz")  # 讀入查詢檔
    n_val_queries, n_heldout = int(queries["Q"]), int(queries["H"])  # 查詢檔的 Q 與 H，用來定位留出本人對局那一段
    gidx = {k: i for i, k in enumerate(games["key"])}  # 局鍵對應已載入對局的列號
    j = base.NETS.index(net_name)  # 本網路在 NETS 中的序號
    mine = np.flatnonzero(queries["net"] == j)  # 本網路負責的查詢
    tb = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731  陣列轉成 GPU 張量

    def embed(src, rows, subj, orientation):  # 在第 orientation 個方位下計算對局向量
        out = np.zeros((len(rows), D_OUT), np.float32)  # 輸出向量
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):  # 不記錄梯度、bf16 計算
            for i in range(0, len(rows), 1024):  # 每批 1024 局
                r = rows[i:i + 1024]  # 這一批的對局列號
                out[i:i + 1024] = net(tb(src["GL"][r]), tb(SYM[orientation][src["POS"][r].astype(np.int64)]),  # 落點套用對稱 orientation、主幹向量不變（同訓練時），算出這批向量
                    tb(src["MOV"][r].astype(np.int64)), tb(src["LEN"][r].astype(np.int64)),  # 顏色序列與各局手數
                    tb(subj[i:i + 1024].astype(np.int64))).float().cpu().numpy()  # 這批的主角方；結果搬回 CPU 轉成陣列
        return out  # 回傳向量
    tr = mine[queries["qtest"][mine] < 0]  # 本網路查詢中的驗證端與留出查詢（非測試局）
    ok = np.array([k in gidx for k in queries["qkey"][tr]])  # 局鍵在已載入對局中找得到的查詢
    rows = np.array([gidx[k] for k in queries["qkey"][tr][ok]], dtype=np.int64)  # 這些查詢的對局列號
    subj = np.where(queries["side"][tr][ok] == 1, 1 - games["SUBJ"][rows], games["SUBJ"][rows])  # 主角顏色；對手側查詢換成另一方
    test_queries = mine[queries["qtest"][mine] >= 0]  # 本網路的測試端查詢
    rows_t = queries["qtest"][test_queries].astype(np.int64)  # 測試端查詢對應的測試對局列號
    subj_t = np.where(queries["side"][test_queries] == 1, 1 - test_games["SUBJ"][rows_t],  # 測試端的主角顏色（對手側換另一方）；沒有查詢時給空陣列
        test_games["SUBJ"][rows_t]) if len(test_queries) else np.zeros(0, np.int64)  # 目標側沿用原主角；沒有查詢時為空陣列
    loc = {g_: i for i, g_ in enumerate(mine)}  # 查詢編號對應輸出陣列的位置
    pos_tr = np.array([loc[g_] for g_ in tr[ok]], dtype=np.int64)  # 驗證端與留出查詢在輸出陣列中的位置
    pos_te = np.array([loc[g_] for g_ in test_queries], dtype=np.int64)  # 測試端查詢在輸出陣列中的位置
    acc = np.zeros((len(mine), D_OUT), np.float64)  # 八個方位查詢向量的累加
    first = None  # 恆等方位的向量，第一個方位算完才填入
    cos = []  # 其他方位與恆等方位的餘弦
    for orientation in range(8):  # 八種盤面對稱
        E = np.zeros((len(mine), D_OUT), np.float32)  # 此方位的查詢向量
        if len(rows):  # 有驗證端或留出查詢時
            E[pos_tr] = embed(games, rows, subj, orientation)  # 嵌入驗證端與留出查詢
        if len(test_queries):  # 有測試端查詢時
            E[pos_te] = embed(test_games, rows_t, subj_t, orientation)  # 嵌入測試端查詢
        if orientation == 0:  # 恆等方位
            first = E.copy()  # 保留作為原始查詢向量
        else:  # 其他方位
            cos.append(float((E * first).sum(1)[np.abs(first).sum(1) > 0].mean()))  # 與恆等方位的平均餘弦（略過全零列）
        acc += E  # 累加各方位
        log(f"  net {tag}: orientation {orientation} done")  # 記錄進度
    averaged_vecs = (acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)).astype(np.float32)  # 八個方位平均後重新正規化
    z = np.load(OUT / f"out_{tag}.npz")  # 讀入 M120 存下的此網路輸出
    assert np.array_equal(z["qidx"], mine)  # 查詢編號必須與 M120 存下的一致
    dmax = float(np.abs(z["qvec"] - first).max())  # 恆等方位與 M120 查詢向量的最大絕對差（應重現）
    rep = {"queries": int(len(mine)), "identity_vs_stored_max_abs_diff": dmax,  # 本網路的報告
        "cos_between_orientations": cos, "mean_cos": float(np.mean(cos))}  # 各方位間的餘弦與其平均
    held = (mine >= 2 * n_val_queries) & (mine < 2 * n_val_queries + n_heldout)  # 查詢檔中留出本人對局那一段
    if held.any():  # 本網路查詢中的留出本人對局（網路 -1 擁有全部）
        truth = queries["held_truth"][mine[held] - 2 * n_val_queries]  # 留出局的正確玩家
        P = z["protos"]  # M120 存下的原型
        for nm, X in (("plain", first), ("averaged", averaged_vecs)):  # 原始與平均後的查詢向量
            S = X[held] @ P.T  # 留出局查詢向量對全部原型的相似度
            r = (S > S[np.arange(len(truth)), truth][:, None]).sum(1)  # 相似度高於正確玩家的原型數，即名次
            rep[f"heldout_top1_{nm}"] = float((r == 0).mean())  # 留出局的 top-1 命中率
            rep[f"heldout_top20_{nm}"] = float((r < 20).mean())  # 留出局的 top-20 命中率
    TMP.mkdir(parents=True, exist_ok=True)  # 建立中間檔資料夾
    np.savez(TMP / f"tta_{tag}.npz", qidx=mine, qvec=averaged_vecs)  # 寫出中間檔：查詢編號與平均後的查詢向量
    (TMP / f"tta_{tag}.json").write_text(json.dumps(rep, indent=1))  # 寫出本網路的報告
    log(f"net {tag}: {len(mine)} queries; identity orientation vs stored vectors max |diff| {dmax:.4f}; mean cosine "  # 回報核對結果與成績變化
        f"between orientations {rep['mean_cos']:.4f}"  # 訊息續：各方位間的平均餘弦
        + (f"; held-out top-1 plain {rep['heldout_top1_plain']:.3f} -> averaged {rep['heldout_top1_averaged']:.3f}"  # 留出 top-1 在平均前後的變化
            if held.any() else ""))  # 有留出局時才附上


def main():  # 命令列進入點
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # 說明取模組說明的第一行
    ap.add_argument("--seeds", default="0")  # 要處理的種子（以逗號分隔）
    ap.add_argument("--name", default="S4t")  # 輸出的變體名稱
    ap.add_argument("--merge-only", action="store_true")  # 只合併已存在的中間檔
    args = ap.parse_args()  # 解析參數
    t0 = time.time()  # 起始時間
    log = lambda s: print(f"{s} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731  附上經過秒數的紀錄函式
    seeds = [int(x) for x in args.seeds.split(",")]  # 解析以逗號分隔的種子
    jobs = [(v, s) for s in seeds for v in base.NETS]  # 工作清單：每個種子的五個網路
    base.FULL, base.EXT = True, None  # 載入器設定：全部對局、不加外部帳號
    if not args.merge_only:  # 需要重新嵌入時
        gpus = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if x.strip()]  # 可用的 GPU
        games, test_games = base.load_games(False, log)  # 對局只載入一次，供各子行程共用
        kids = {}  # 執行中的子行程與其占用的 GPU
        queue = list(jobs)  # 待處理的工作佇列
        free = list(gpus)  # 空閒的 GPU
        bad = 0  # 失敗的網路數
        while queue or kids:  # 直到全部工作完成
            while queue and free:  # 有工作也有空閒 GPU 時
                net_name, seed = queue.pop(0)  # 取出下一個網路
                if (TMP / f"tta_{net_name}{f'_s{seed}' if seed else ''}.npz").exists():  # 先前的執行已完成
                    continue  # 略過
                gpu = free.pop(0)  # 占用一張空閒的 GPU
                pid = os.fork()  # fork 子行程來處理此網路
                if pid == 0:  # 子行程
                    code = 0  # 預設成功
                    try:  # 處理此網路
                        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)  # 匯入 torch 前先指定只用這張 GPU
                        t1 = time.time()  # 此網路的起始時間
                        one(net_name, seed, games, test_games,  # 計算八個方位的平均查詢向量
                            lambda m: print(f"{m} ({time.time() - t1:.0f} s)", flush=True))  # 記錄函式：訊息後附經過秒數
                    except BaseException:  # noqa: BLE001  任何例外都記錄後以失敗結束
                        import traceback  # 印出錯誤堆疊用
                        traceback.print_exc()  # 印出錯誤堆疊
                        code = 1  # 標記此子行程失敗
                    finally:  # 不論成敗
                        sys.stdout.flush()  # 先把標準輸出的緩衝寫出
                        os._exit(code)  # 直接結束子行程，不回到父行程的迴圈
                kids[pid] = gpu  # 父行程記下子行程占用的 GPU
            if not kids:  # 沒有執行中的子行程
                continue  # 回到迴圈開頭重新檢查
            pid, status = os.wait()  # 等一個子行程結束
            free.append(kids.pop(pid))  # 釋放它占用的 GPU
            bad += status != 0  # 結束狀態非 0 就計入失敗數
        if bad:  # 有網路失敗
            sys.exit(f"{bad} networks failed")  # 不合併，以錯誤結束
    q = np.load(base.CACHE / "queries.npz")  # 讀入查詢檔
    N, C = len(q["qkey"]), len(q["players"])  # 查詢總數與玩家數
    protos = np.zeros((len(seeds), 5, C, base.D_OUT), np.float32)  # 配對器快取格式的原型陣列（種子 x 五個網路 x 玩家）
    qvec = np.zeros((len(seeds), N, base.D_OUT), np.float16)  # 配對器快取格式的查詢向量陣列（種子 x 查詢）
    rep = {}  # 各網路的報告
    for si, seed in enumerate(seeds):  # 逐一種子
        for j, net_name in enumerate(base.NETS):  # 五個交叉擬合網路
            tag = f"{net_name}{f'_s{seed}' if seed else ''}"  # 網路標籤（種子非 0 時加上 _s 種子）
            z = np.load(OUT / f"out_{tag}.npz")  # 讀入 M120 的輸出
            t = np.load(TMP / f"tta_{tag}.npz")  # 讀入本程式的中間檔
            assert np.array_equal(z["qidx"], t["qidx"])  # 兩邊的查詢編號必須一致
            protos[si, j] = z["protos"]  # 原型沿用 M120
            qvec[si, t["qidx"]] = t["qvec"]  # 查詢向量換成八個方位平均後的
            rep[tag] = json.loads((TMP / f"tta_{tag}.json").read_text())  # 讀回此網路的報告
    np.savez(base.CACHE / f"var_{args.name}.npz", protos=protos, qvec=qvec)  # 寫出 var_<name>.npz（原型與查詢向量）
    (base.CACHE / f"var_{args.name}.json").write_text(json.dumps(rep, indent=1))  # 寫出各網路報告的 JSON
    log(f"var_{args.name} written ({len(seeds)} seed(s))")  # 回報完成
    for tag, r in rep.items():  # 彙總每個網路
        print(f"  net {tag}: mean cosine between orientations {r['mean_cos']:.4f}" + (f"; held-out top-1 "  # 方位間餘弦與留出成績的變化
                f"{r['heldout_top1_plain']:.3f} -> {r['heldout_top1_averaged']:.3f}, top-20 {r['heldout_top20_plain']:.3f} -> {r['heldout_top20_averaged']:.3f}"  # 留出 top-1 與 top-20 在平均前後的變化
                if "heldout_top1_plain" in r else ""))  # 報告中有留出成績時才附上


if __name__ == "__main__":  # 直接執行時
    main()  # 執行主程式
