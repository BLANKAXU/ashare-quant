# 单票研究：KDJ 与相似日

只读本地 `DataStore`，不抓行情，不下单，也不调用选股回测引擎。数字是价格比的样本统计。

不构成投资建议。历史胜率不是未来表现，不能作为买卖依据。

## 怎么跑

先把日线放进本地库（见 README 的入库一节）。然后：

```bash
python -m ashare_quant.cli research kdj \
  --dataset-id 5 \
  --symbol 301191.SZ \
  --hold-days 5

python -m ashare_quant.cli research similar-day \
  --dataset-id 4 \
  --symbol 603226.SH \
  --rule pm05

python -m ashare_quant.cli research similar-day \
  --dataset-id 5 \
  --symbol 301191.SZ \
  --rule rally_fade
```

`python -m ashare_quant.research` 接同样的子命令。`--symbol` 可以不带交易所后缀，按代码前缀补成 `.SH` / `.SZ` / `.BJ`。

默认写到 `runs/research/<study>_<代码>_<规则>/`。要用校验脚本对账时，把目录指到它认识的位置：

```bash
python -m ashare_quant.cli research kdj \
  --dataset-id 5 --symbol 301191.SZ --hold-days 5 \
  --out runs/research/kdj_j_lt0_301191

python -m ashare_quant.cli research similar-day \
  --dataset-id 5 --symbol 301191.SZ --rule rally_fade \
  --out runs/research/similar_day_301191

python -m ashare_quant.cli research similar-day \
  --dataset-id 4 --symbol 603226.SH --rule pm05 \
  --out runs/research/similar_day_603226

VERIFY_KDJ_DIR=runs/research/kdj_j_lt0_301191 \
VERIFY_SIM_301191=runs/research/similar_day_301191 \
VERIFY_SIM_603226=runs/research/similar_day_603226 \
  make verify-research
```

校验只说明账本能对上本地行情，不说明规则有效。缺数据集时对应检查是 SKIP。

## 报告里必有的四项

`report.md` 和 `report.json` 每次都写：

| 项 | 字段 | 内容 |
| --- | --- | --- |
| 样本数 | `n`，同时等于 `sample_size` | 计入胜率或次日统计的条数。没有样本时是 0，不是省略 |
| 费用与滑点 | `fees_modeled=false`，`slippage_modeled=false`，`fees_slippage` | 未计入佣金、印花税、过户费和滑点 |
| 复权 | `adjustment` | 来源为 `akshare` 时：未复权 OHLC（入库 `adjust` 为空）。其他来源：库内 OHLC 原值，不把它说成 AKShare 未复权。两种都不乘 `adj_factor` |
| 免责声明 | `disclaimer` | 不构成投资建议 |

终端最后打印的 JSON 里也有这四句，避免只看 stdout 时漏掉。

另外会写明：不检查涨跌停、停牌、流动性和 T+1 能否成交。样本互相独立，不合成一条净值。

## KDJ

通达信递推，默认 N=9，M1=3，M2=3，K/D 初值 50。只在未停牌且成交量大于 0 的 K 线上计算。

- RSV = (收盘 − N 日最低) / (N 日最高 − N 日最低) × 100。最高等于最低时沿用上一根有效 RSV。
- K = 前 K × (M1−1)/M1 + RSV/M1，D 同理。
- J = 3K − 2D。
- 信号：J 从大于等于 0 下穿到小于 0。信号用当日收盘，收盘之后才知道。
- 主规则 `cross_5d_close`：下一根可成交 K 线的开盘买入；买入日是第 1 日，第 5 日收盘卖出。卖出日超出样本的信号不计入 n。
- 收益 = 卖出收盘 / 买入开盘 − 1。胜 = 收益 > 0。

文件：

- `kdj_series.csv`：`date, open, high, low, close, volume, rsv, k, d, j`
- `trades_primary_cross_5d_close.csv`：`signal_date, buy_date, sell_date, buy_open, sell_price, ret`
- `report.json` 的 `primary.stats` 含 `n` 和 `win_rate_pct`

这与 `scripts/verification/run_verification.py` 的 KDJ 重算和交易账本重放使用同一列名。

## 相似日

两条规则都只用未停牌、有量的 K 线。次日是序列里的下一根，不是自然日的下一天。次日收益 = 下一根收盘 / 当日收盘 − 1。最后一根没有次日，不计入 n。

### `pm05`

不给 `--anchor-date` 时，保留 `|收盘/前收 − 1| <= --band` 的日子。`--band` 默认 `0.005`，即相对前收 ±0.5%。

给了锚定日时，改为与锚定日的日收益率相差不超过 band，并且锚定日本身不进样本。

### `rally_fade`（冲高回落）

同时满足：

- 最高 / 前收 − 1 >= `--rally-min`（默认 0.03）
- 收盘 / 前收 − 1 <= `--close-max`（默认 0.01）
- 最高 > 最低，且 (最高 − 收盘) / (最高 − 最低) >= `--fade-pos`（默认 0.5）

文件：

- `similar_primary_pm05.csv` 或 `similar_primary_rally_fade.csv`
- 列：`date, next_date, next_ret, close, next_close, day_ret`
- `report.json` 的 `primary.stats` 与 `primary.next_day_stats` 都有 `n, up, down, flat, mean, median`
- 为了让现成校验脚本能读，`pm05` 另写 `primary_pm05.next_day_stats`，`rally_fade` 另写 `PRIMARY_rally_fade.next_day_stats`。正式字段是 `primary`

这些阈值写在命令和报告的 `parameters` 里。以前仓库外的一次性脚本没有进版本库，这里用上面的定义作为可以重跑的口径；要对照旧数字，用同一 `--out` 再跑校验。

## 和回测引擎的差别

`backtest` / `demo` 会扣默认佣金、印花税和过户费，并按涨跌停、停牌、T+1 和成交量参与率拒单。这一节的研究命令不算这些。两边的收益率不能直接比。
