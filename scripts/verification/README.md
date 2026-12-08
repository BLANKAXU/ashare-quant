# 研究结论校验套件

第二路径复核：核对相似日 / KDJ 回测报告是否与本地 `DataStore` 和明细 CSV 一致。
**不是投资建议**；`PASS` 只表示账本可复现，不表示策略有效，更不表示可实盘。

## 校验什么

| 检查 | 默认 | 通过标准 |
|------|------|----------|
| 指标重算 KDJ | 离线 | 独立 numpy 递推 vs `kdj_series.csv`，\|Δ\|≤1e-9；J 下穿信号集合一致 |
| 交易账本重放 | 离线 | 用 store 开/收盘重算 vs `trades_primary_cross_5d_close.csv` + `report.json` |
| 相似日账本重放 | 离线 | 301191 冲高回落主规则 + 603226 ±0.5% 主规则，次日统计一致 |
| 行情抽样外验 | 仅 `VERIFY_ONLINE=1` | OHLC 绝对误差 ≤1e-4；网络失败 → `SKIP`（不假装通过） |

缺研究 CSV、缺 dataset 4/5、或未开在线外验时记 **`SKIP`**，**不是 PASS**。

## 不校验什么

- 不证明策略未来有效。
- 不覆盖费用、滑点、涨跌停无法成交。
- 不替代 `make test`。
- 不自动 push / commit / 实盘下单。

## 如何跑

```bash
# 默认离线三项（+ 外验 SKIP）
make verify-research

# 显式指定研究产物根目录（默认 /workspace/ashare-quant-realdata-work）
ASHARE_RESEARCH_WORK=/path/to/realdata-work make verify-research

# 打开行情外验
VERIFY_ONLINE=1 make verify-research
```

等价：

```bash
python scripts/verification/run_verification.py
echo $?   # 任一 FAIL → 非零；全 SKIP/PASS 无 FAIL → 0（全 SKIP 会打印提示）
```

可选环境变量：`VERIFY_KDJ_DIR`、`VERIFY_SIM_301191`、`VERIFY_SIM_603226`、`VERIFY_OUT`。

研究本身在仓内重跑，见 `docs/research.md`（`python -m ashare_quant.cli research`）。把 `--out` 指到上面的目录后，本套件可以复核新产物。

## 退出码

- **FAIL 存在** → 非 0
- **无 FAIL**（含全部 SKIP）→ 0；全部 SKIP 时打印「不是通过」提示，避免 CI 把缺产物当成成功验收
