# 研究：KDJ、相似日与 J 截面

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

## J 水平截面（`j-screen`）

在已经入库的数据集上做截面，不抓行情，不下单。它和上面的 `kdj` **不是同一件事**：`kdj` 统计 J 下穿 0 之后持有 N 日的收益；`j-screen` 只看每只证券**自己最新一根**可成交 K 线上的 J 是否低于阈值。

```bash
python -m ashare_quant.cli research j-screen \
  --dataset-id 5 \
  --threshold 13
```

`--threshold` 默认 `13`，条件是 **J < 阈值**（等于 13 不进入名单）。KDJ 仍是通达信口径，默认 N=9，M1=3，M2=3，J = 3K − 2D，只在未停牌且成交量大于 0 的 K 线上计算。价格用库内 OHLC 原值，不乘 `adj_factor`；来源为 `akshare` 时即未复权价。

「当前」指该证券自己的最后一根可成交 K 线，**还不是**全市场对齐到同一个交易日。停牌更久的证券，日期可以比别人早。

默认过滤：

- 非 ST：`symbols.is_st` 为真的剔除。这个标志是入库时的当前快照，不是时点历史。标志缺失的证券也不进名单。
- 非北交所：代码以 `.BJ` 结尾，或 `exchange` 为 `BJ` / `BSE` / 北京，都剔除。`--include-bj` 可保留。
- 非 ETF：`asset_type=etf` 剔除。`--include-etf` 可保留。

不传 `--out` 时写到 `runs/research/j_screen_j_lt_13/`（阈值不是 13 时，目录名里的数字跟着变）。

文件：

- `j_below.csv`：`symbol, name, exchange, asset_type, is_st, date, close, k, d, j`
- `report.json` / `report.md`：`n` 是名单上的证券只数，不是交易笔数。同时写明未计入费用与滑点、复权口径，以及不构成投资建议。

`make verify-research` 对的是单票 J 下穿 0 的账本，不覆盖这个截面。

全市场名单怎么入库见 README 的 `--universe all`。

## 通达信日线交叉校验（`cross-check`）

可选。用来核对一只股票最近若干根日线，尤其是最新一根的收盘，不写库，不下单，也不参与 `ingest`。

依赖 PyPI 包 `tdxdata`（通达信 2026-09 新协议的第三方客户端）。安装：

```bash
python -m pip install -e ".[tdx]"
```

不安装时，`make test` 和默认入库照常。官方 TdxAiData 要商城 Key，这里不用。老的 pytdx / mootdx 协议本机取不到数，也不走那条。

```bash
python -m ashare_quant.cli research cross-check \
  --symbol 688286.SH \
  --dataset-id 6 \
  --bars 10 \
  --timeout 30
```

`--dataset-id` 对照本地库里该证券的全部 K 线（含成交量为 0 的占位行，这样能看出「收盘等于前收、量为 0」并不是当日真实行情）。`--akshare` 再拉同一窗口的 akshare 日线，顺序仍是新浪 → 腾讯 → 东财。两个都给就会各比一次。至少要有一个对照。

stdout 是一份 JSON：

| 字段 | 含义 |
| --- | --- |
| `status` | `ok` 重叠日期在容差内；`mismatch` 有字段超出容差；`unavailable` 没装包、超时、连不上、北交所、或没有有效日线 |
| `exit_code` | `mismatch` 为 1，其余为 0 |
| `latest_close` | 通达信最新一根的日期和收盘，以及每个对照在这一天的收盘、`placeholder`、`absent` |
| `bars` | 通达信日线，成交量已是股 |
| `volume_scale` | 固定 100（手 → 股） |

容差：开高低收绝对差默认 0.02 元（`--price-tol`）；成交量允许最多 150 股或对照成交量的 0.2%（手取整）；成交额允许最多 500 元或 0.1%。

`unavailable` 是软失败：进程退出码 0，不写库，也不因为通达信失败再去请求 akshare。对照里还没有最新交易日时，`latest_close.by_source.<源>.absent` 为 true，只要重叠的那些天对得上，`status` 仍是 `ok`。占位行如果价格或量和通达信不一致，则是 `mismatch`。

局限：非官方接口，只适合研究；协议会变，单次常常要数秒到十几秒；北交所不支持；不要用它扫全市场；成交量一律按手换算，若将来某类证券不是手，会在成交量上对不上而报 mismatch，不会静默改入库。

## 和回测引擎的差别

`backtest` / `demo` 会扣默认佣金、印花税和过户费，并按涨跌停、停牌、T+1 和成交量参与率拒单。这一节的研究命令不算这些。两边的收益率不能直接比。
