#!/usr/bin/env python
"""Section 4M M161q: orientation-averaged queries (m124_tta_queries.py, unchanged) for the networks of m161q_prod.py, and the
learned centres as a second source.

  python -I scripts/m_series/m161q_tta.py --seeds 30,31,32 --name S7t
      reads results/m161q and /work/u2507115/m161q_ckpt (width 512 / feed-forward 2,048), parts in results/m161q_tta, writes
      results/m84_cache/var_S7t.npz (prototypes; m84_variant's format) and var_S7tc.npz (protos = the learned centres,
      has = the players with a centre [members, 5, C], the same query vectors) for m164_ident.py.
"""
import argparse  # 解析命令列參數
import sys  # 設定模組搜尋路徑
from pathlib import Path  # 處理檔案路徑

import numpy as np  # 讀寫 npz 與陣列運算

ROOT = Path.cwd()  # 以目前目錄為 repo 根目錄
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/m_series")]  # 讓 aicup 套件與同目錄的實驗模組可匯入
import m124_tta_queries as t  # noqa: E402  M124 的八向平均查詢程式
import os  # 讀取環境變數（叢集路徑的覆寫）

WORK_ROOT = Path(os.environ.get("AICUP_WORK", "/work/u2507115"))  # 叢集上不放進儲存庫的大型檔案根目錄；可用環境變數 AICUP_WORK 覆寫

base = t.base  # M124 使用的 m88 模組（模型結構與常數）
t.OUT, t.CK, t.TMP = ROOT / "results/m161q", WORK_ROOT / "m161q_ckpt", ROOT / "results/m161q_tta"  # 改讀 M161q 的網路與檢查點，中間分段檔放到 results/m161q_tta
base.D, base.FFN = 512, 2048  # M161q 是加寬的網路：寬度 512、前饋 2,048

if __name__ == "__main__":  # 直接執行時
    ap = argparse.ArgumentParser()  # 建立只讀本檔兩個參數的解析器
    ap.add_argument("--seeds", default="0")  # 種子清單，以逗號分隔
    ap.add_argument("--name", default="S4t")  # 變體名，決定讀寫的 var 檔名
    args, _ = ap.parse_known_args()  # 只解析認得的參數，其餘留給 M124 的 main
    seeds = [int(x) for x in args.seeds.split(",")]  # 種子字串拆成整數清單
    t.main()  # 執行 M124 的八向平均，寫出 var_<name>.npz
    V = np.load(base.CACHE / f"var_{args.name}.npz")  # 讀回剛寫的變體檔
    C = V["protos"].shape[2]  # 候選玩家人數，取自原型陣列的第三維
    cen = np.zeros_like(V["protos"])  # 中心陣列，形狀與原型相同，先填 0
    has = np.zeros((len(seeds), 5, C), bool)  # 各種子、各網路哪些玩家有中心的遮罩
    for si, s in enumerate(seeds):  # 每個種子
        for j, v in enumerate(base.NETS):  # 每個網路（1-4 與全體）
            z = np.load(t.OUT / f"out_{v}_s{s}.npz")  # 讀入這個網路與種子的輸出檔
            assert "centres" in z.files, f"net {v} seed {s} has no centres"  # 確認輸出檔含學到的中心，沒有就停止
            cen[si, j] = z["centres"]  # 取出學到的中心
            has[si, j] = z["has_centre"]  # 取出哪些玩家有中心
    np.savez(base.CACHE / f"var_{args.name}c.npz", protos=cen, qvec=V["qvec"], has=has)  # 寫出以中心當原型的第二個來源
    print(f"var_{args.name}c written: centres of {len(seeds)} seed(s); players with a centre per network "  # 回報各網路有中心的玩家數
        + ", ".join(str(int(has[0, j].sum())) for j in range(5)), flush=True)  # 五個網路各自有中心的玩家數，立即送出
