# A 股日频量化研究

本地研究工具：把日线行情放进库里，计算因子并选股，再按 A 股规则做保守的日频回测，给出可解释的绩效报告和本机界面。

这是研究回测，不是交易系统。它不连接券商，不能下单，也不承诺收益。示例策略和夹具行情只用来把流水线跑通。

## 免责声明

历史回测不是未来表现。报告里的收益、回撤和夏普都依赖你喂进去的数据和参数。合成夹具上的数字没有经济含义，不能当成股票推荐。

## 这个版本做什么

- 股票和 ETF 的日线。不含债券、期货、期权、加密资产和美股。
- 用 AKShare 抓行情，也可以完全离线使用仓库里的合成夹具。
- 行情进按年分区的 Parquet，日历、证券、成分和实验进 SQLite。
- 几个价量因子，外加一个用公告日或保守滞后期对齐的基本面因子。
- 等权选股、单票上限、单边换手限制、下一交易日成交。
- 中文报告：收益、回撤、换手、敞口、费用和未成交原因。
- 每次运行记下数据哈希、参数、种子、代码版本和 Git 提交。
- Streamlit 本机界面，不需要登录。

## 明确不做

- 实盘、仿真报单、券商柜台。`ResearchOnlyGateway.submit_order` 会直接拒绝。
- Level-2、逐笔和高频撮合。
- 把 AKShare 或 Tushare 当成可商用的正式数据授权。
- 使用 RQAlpha（非商业许可）或 vectorbt（Apache-2.0 加 Commons Clause）。
- 把某套因子写成“推荐持仓”。

## 架构

```text
行情提供者                存储                     研究
FixtureProvider           Parquet 日线             价量 / 基本面因子
AkshareProvider     →     SQLite 元数据      →     时点成分上的截面打分
（以后可换商业源）         实验记录                  等权 + 换手约束
                                                        │
                                                        ▼
                                              事件驱动日频回测（本仓库规则层）
                                                        │
                                          ┌─────────────┴────────────┐
                                          ▼                          ▼
                                    中文报告 / CSV              可选 Qlib
                                    Streamlit 界面              表达式与风险分析
```

成交不交给 Qlib 自带执行器。Qlib 的涨跌停是一个比例阈值，没有把一字板、当日可卖股数、印花税和成交量参与率做成这里这组测试所要求的行为。本仓库的规则层负责这些，并且有离线测试。Qlib 留作研究和以后替换因子引擎的接口。

默认研究路径是 pandas。`pyqlib` 是可选依赖。

## 安装

需要 Python 3.11 或以上。本仓库在 Python 3.12 上跑通。Debian/Ubuntu 如果没有 venv，先安装 `python3-venv`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev,ingest]"
```

`ingest` 额外安装 AKShare（`>=1.16.51`），用来抓真实行情。1.16.51 起风险警示板会分页取全，更早的版本可能只返回 100 只 ST。只跑测试和夹具演示时，`.[dev]` 也够。这是免费的 AKShare 路径，不接入付费数据源。

可选的 Qlib 研究接口很重（含 MLflow、Jupyter、以及已停止维护的 Gym），不要装进默认环境，除非你需要它：

```bash
python -m pip install -e ".[qlib]"
```

通达信新协议对照（`research cross-check`）另装可选依赖，**不要**装进默认环境，入库和 `make test` 都不导入它：

```bash
python -m pip install -e ".[tdx]"
```

这是 PyPI 上的 `tdxdata`（第三方逆向客户端），不是通达信商城的 TdxAiData，也不需要数据服务 Key。

## 测试、演示、界面

```bash
make test             # 离线 pytest，不访问 AKShare
make demo             # 用合成夹具跑完选股、回测并写报告
make ui               # 打开本机界面 http://127.0.0.1:8501
make verify-research  # 研究结论第二路径复核（缺产物则 SKIP，不假装通过）
```

等价命令：

```bash
python -m pytest
python -m ashare_quant.cli demo
streamlit run src/ashare_quant/ui/app.py --server.address 127.0.0.1 --server.port 8501
```

`make demo` 会在 `runs/<运行编号>/` 写下 `report.md`、`metrics.json`、`nav.csv`、`fills.csv`、`rejects.csv`。界面可以加载这次运行，也可以自己改参数再跑夹具。

演示结束时打印的收益率只说明流水线跑完了。夹具价格是随机走出来的，不是历史真实行情。

## 用 AKShare 抓数

```bash
# 单票：默认不附带 ETF，也不拉指数成分快照
python -m ashare_quant.cli ingest \
  --source akshare \
  --symbols 301191.SZ \
  --start 2022-01-01 \
  --end 2026-12-07 \
  --name akshare-301191-full

# 需要 ETF 或成分时请显式传入
python -m ashare_quant.cli ingest \
  --source akshare \
  --symbols 000001.SZ \
  --etfs 510300.SH,510500.SH \
  --index-code 000300.SH \
  --start 2024-01-01 \
  --end 2024-06-28

# 增量：已覆盖区间会 already_covered（不改 hash）；可用 --as-new-dataset 强制写新 id
python -m ashare_quant.cli ingest \
  --source akshare \
  --symbols 301191.SZ \
  --start 2022-01-01 \
  --end 2026-12-08 \
  --append-dataset-id 5
```

`--etfs` **默认空**，仅 `--symbols` / `--append-dataset-id` 时不会静默并入 ETF。
`--index-code` **默认空**（单票不拉成分）；`--universe hs300` 且未传时自动用 `000300.SH`。

全部 A 股（筛选用的股票池，不是 ETF）用 `--universe all`。名单来自免费接口 `stock_info_a_code_name`：上交所主板 A 股、科创板、深交所 A 股列表里**当前在市**的股票。

- 不含 ETF，也不含 B 股。代码前缀 `15/16/18/51/56/58` 即使混进来也会按 ETF 丢掉。
- 不含已退市。退市公司在 `stock_info_sh_delist` / `stock_info_sz_delist`，这条路径不调用。
- 默认不含北交所（`.BJ`，或 `exchange` 为 `BJ` / `BSE` / 北京）。要纳入时加 `--include-bj`。
- 随后按名单抓日线。默认 `--workers 1`，逐只串行，和以前一样。要加快全 A 时再加大线程数；新浪、腾讯、东财各自限速（默认大约 10 / 10 / 8 次每秒），429、空表和瞬时断线在同一源最多尝试 3 次（含第一次），然后仍按新浪 → 腾讯 → 东财降级。风险警示板只在开始时拉一次，不放进并行。研究筛选可以加 `--no-fundamentals --no-splits`。抓失败的代码不会进库，所以库里的证券数可能少于交易所挂牌数。

```bash
python -m ashare_quant.cli ingest \
  --source akshare \
  --universe all \
  --start 2024-01-01 \
  --end 2024-06-28 \
  --no-fundamentals \
  --no-splits \
  --name a-share-screening

# 全 A 并行。省略 --workers 时是 1。QPS 不写就用默认值。
python -m ashare_quant.cli ingest \
  --source akshare \
  --universe all \
  --workers 8 \
  --sina-qps 10 \
  --tx-qps 10 \
  --em-qps 8 \
  --start 2024-01-01 \
  --end 2024-06-28 \
  --no-fundamentals \
  --no-splits \
  --name a-share-screening-parallel
```

asof 日的全市场日线用 `daily-refresh`。它只补这一天，以及 `DataStore.missing_range` 认定的缺口（通常是覆盖末日的下一天到 asof），不会把已经入库的多年历史再拉一遍。已有的 volume=0 densify 占位会被当天真实行情 upsert 盖掉。每批 `store.extend` 落盘，中断后用同一条命令重跑，只补还没写上的代码。

没写 `--symbols` / `--universe` 时宇宙与 `--universe all` 相同：当前在市沪深 A 股，默认不含北交所，要含北交所再加 `--include-bj`。线上只拉未复权日线，走已经合入的 `--workers` 和分源限速；不拉后复权、财务和公司行为。省略 `--workers` 时日更用 8 条线程，显式 `--workers 1` 仍是串行。full 入库省略 `--workers` 时仍是 1。

本机有通达信 vipdoc 时设 `ASHARE_TDX_VIPDOC`（或 `--vipdoc`）走本地主读。云上通常没有这份目录，会打印 `daily_refresh_degraded=no_vipdoc` 再走上面的线上日更。抽样默认 20 只，用腾讯/新浪对照 asof 的 OHLC，装了可选 `tdxdata` 时再抽一笔；对不上只写进报告，不回滚入库。

```bash
python -m ashare_quant.cli ingest \
  --source akshare \
  --mode daily-refresh \
  --asof 2026-12-08 \
  --append-dataset-id 5 \
  --workers 8 \
  --no-cross-check
```

审计 JSON 打在 stdout，进度和 `daily_refresh_degraded=...` 打在 stderr，同一份 JSON 写入 `runs/daily-refresh-<asof>-ds<id>.json`。验收看墙钟、覆盖、asof 日 volume=0（停牌/未上市和待核实占位分开）、失败名单，以及是否降级。有 vipdoc 的目标是 5 分钟内；没有本地目录时打降级日志，目标 15 分钟内。这是增量日更，不是冷启动全历史。`store.extend` 会重写该数据集的行情文件，所以 `--batch-size`（默认 200）是在中断后能续跑和少几次整库重写之间取的数。

每次 AKShare 入库都会拉当前风险警示板 `stock_zh_a_st_em`，写入 `symbols.is_st`（在名单上为 1，否则为 0）。这是**抓取当天的快照**，不是逐日时点 ST；接口失败会中止，不会把全部 `is_st` 写成 0。空名单会在警告里说明。这张表是沪深风险警示，不含北交所。`is_st` **不改写**历史涨跌停，涨跌幅仍只按板块。日更路径不刷新这张 ST 快照。

每次写入会更新 `data/store/manifests.json`（id、hash、symbols、n_bars）。

股票日线按 **新浪 → 腾讯 → 东财** 降级，不把东财当首选。空表、429 和瞬时网络错误会在该源最多尝试 3 次（含第一次）；仍空，或表缺开高低收或成交额、收盘没有有效数字，或腾讯成交量单位无法识别时，这一源作废，改试下一个，避免把坏表写进库。有行但列坏了不会当成瞬时故障反复打。腾讯侧只在**未复权**请求上用 `成交额 / (成交量 × 收盘)` 区分四种情况：手+元、股+元、手+万元、股+万元。手乘 100 成股，万元乘 10000 成元；已经是股和元的不再乘。识别不了就跳过腾讯。后复权收盘只用来算复权因子，不再按这个比值改成交量。未复权若不是新浪，入库警告里会写上来源（`tx` 或 `em`）。这些都是网页上的非官方接口，只适合研究抓取。

抓取需要网络，而且上游接口会变。失败时命令会退出并写出原因，测试不会走这条路径。

入库位置是 `data/store/`：`meta.sqlite` 加 `bars/dataset_id=*/year=*/bars.parquet`。

研究结论复核见 `docs/verify-research.md` 与 `scripts/verification/`。

## 研究：KDJ、相似日与 J 截面

KDJ、相似日和 J 截面只读已经入库的日线，不访问网络，也不走下面的选股回测引擎。输出是样本统计或一份名单，不是持仓建议。`cross-check` 是例外：它会联网对照通达信，但不写库。

```bash
# J 下穿 0：下一交易日开盘买入，买入日为第 1 日，第 5 日收盘卖出
python -m ashare_quant.cli research kdj \
  --dataset-id 5 \
  --symbol 301191.SZ \
  --hold-days 5

# 窄幅日：|收盘/前收-1| <= 0.5%，看下一根 K 线收盘收益
python -m ashare_quant.cli research similar-day \
  --dataset-id 4 \
  --symbol 603226.SH \
  --rule pm05

# 冲高回落：盘中较前收至少 +3%，收盘较前收不超过 +1%，收盘落在日内区间下半
python -m ashare_quant.cli research similar-day \
  --dataset-id 5 \
  --symbol 301191.SZ \
  --rule rally_fade

# J 水平截面：每只证券用自己最新一根可成交 K 线的 J，保留 J < 13
# 不是上面的「J 下穿 0 再持有」；默认去掉 ST、北交所和 ETF
python -m ashare_quant.cli research j-screen \
  --dataset-id 5 \
  --threshold 13
```

用已入库的行情，或再拉一次 akshare，对照通达信新协议最近日线（尤其是最新一根的收盘）。需要可选依赖 `tdxdata`。没装、超时或连不上时打印 `status=unavailable`，退出码 0，**不写库**，也不会因此去请求行情源。重叠日期对不上时退出码 1。

```bash
python -m pip install -e ".[tdx]"

python -m ashare_quant.cli research cross-check \
  --symbol 688286.SH \
  --dataset-id 6 \
  --bars 10 \
  --timeout 30

# 不读本地库，改用 akshare 日线（仍是新浪 → 腾讯 → 东财）对照同一窗口
python -m ashare_quant.cli research cross-check \
  --symbol 000001.SZ \
  --akshare \
  --bars 10
```

成交量按手 ×100 换成股后再比；成交额按元。北交所不支持。这不是全市场任务，也不调用东财风险警示板。详情和局限见 `docs/research.md`。

等价入口：`python -m ashare_quant.research kdj ...`，截面是 `python -m ashare_quant.research j-screen ...`，对照是 `python -m ashare_quant.research cross-check ...`。

单票研究写到 `runs/research/<研究>_<代码>_<规则>/`。J 截面默认写到 `runs/research/j_screen_j_lt_13/`，里面有 `j_below.csv`。报告里固定有四项：样本数 n（截面里 n 是名单只数，不是交易笔数）、未计入费用与滑点、复权口径（AKShare 来源为未复权 OHLC，其他来源只写库内原值）、以及「不构成投资建议」。规则、阈值和输出字段见 `docs/research.md`。

## A 股假设

这些都是代码里的行为，不是注释。

| 规则 | 行为 |
| --- | --- |
| T+1 | 今天买入的股份今天不能卖。昨天及更早的股份今天可以卖，即使今天又买入。股票和 ETF 都按 T+1，偏保守。同一个交易日只撮合一次，重复的日历日期不会再开一盘把当天买入的股份卖掉。 |
| 一字板 | 最高价和最低价都等于涨停价时，买单不成交。跌停对称，卖单不成交。有成交量也不假定能成交。 |
| 贴在涨跌停价上 | 下一根 K 线的成交价如果已经顶到涨停，买单不成交；顶到跌停，卖单不成交。开盘价模型下，开盘涨停买不进。 |
| 停牌、无量 | 不成交。停牌日沿用昨收，方便日历对齐，但不参与打分。 |
| 退市 | 退市日（含）起不可交易。证券主数据仍保留该代码，避免幸存者偏差。持仓按最后收盘价冻结，不自动归零。这可能低估退市损失。 |
| 复权 | 因子和收益用后复权价（未复权价 × 当日复权因子）。涨跌停用未复权价。前复权和后复权的收益率一致。 |
| 现金红利 | 复权因子跳变带来的价差记入现金，使持仓财富连续。 |
| 送转 | 必须有 `split_ratio`。不能只靠复权因子反推股数，否则会把送转错记成现金、之后的股票敞口会偏小。AKShare 路径默认 `split_ratio=1`，正式研究要另附公司行为表。 |
| 交易日历 | 只在日历上的交易日循环。周五信号在下一交易日成交，周末不会成交。 |
| 指数成分 | `out_date` 当天起不再属于指数。历史日期不会改用样本期末成分。 |
| 费用 | 默认佣金万 2.5、单笔最低 5 元；股票卖出印花税万 5（2023-08-28 之后的常见标准）；双边过户费十万分之一。ETF 卖出不收印花税。这是研究默认值，不是某一家券商的价目。 |
| 成交价 | 默认下一交易日开盘。也可以选收盘，或成交额/成交量。 |
| 流动性 | 默认单日成交不超过该日成交量的 10%，余量取消，不假设能吃完整本委托。 |
| 换手 | 单边换手 = max(买入权重, 卖出权重)。默认单次调仓不超过 50%。 |
| 整手 | 买入向下取整到手（科创板夹具按 200 股整数倍，比真实的“首笔 200、之后 1 股”更粗）。清仓可以卖零股。 |
| 无前视 | t 日因子只用 t 及以前的行情。有公告日的财务数据从公告日起可用。没有公告日时，不早于报告期结束后第 N 个交易日（默认 60），标准报告期还要晚于法定披露截止日的下一交易日：年报为次年 4 月 30 日，一季报为当年 4 月 30 日，半年报为 8 月 31 日，三季报为 10 月 31 日。日历覆盖不到这个日期，这份财报就不用。非标准报告期只使用滞后期。t 日信号在 t+1 才尝试成交。某一天如果所有因子都没有有效值，就不产生信号。缺失的基本面在已有截面上记为中性 0，不用未来财报填充。 |

信号日停牌的证券不参与打分。成分调整在下一次调仓日生效。

板块涨跌幅按代码前缀：主板 10%，创业板/科创板 20%，北交所 30%，ETF 10%。**不用当前 `is_st` 或名称里的 ST 去改写历史涨跌停**，因为那不是时点信息。`is_st` 只记录入库时的风险警示板快照。历史 ST 需要单独的时点表；夹具里的 ST 样本是显式写入 5% 涨跌停的。

除权除息日的涨跌停用未复权除权参考价。复权因子不变时，参考价是前一交易日的未复权收盘价；因子跳变时，参考价是前收乘以前因子再除以当因子，并四舍五入到分。涨跌停价缺失时不成交。送转股数仍然必须有 `split_ratio`。AKShare 路径默认 `split_ratio=1`，除权日的股数不会自动改对。

多头、无融资融券。仓位之外是现金。

## 因子

默认组合是说明性的，权重可以改：

- `reversal_5`：5 日反转
- `momentum_20`：20 日动量
- `volatility_20`：20 日波动，权重为负
- `amount_ratio_20`：成交额相对 20 日均值，权重为负
- `book_to_price`：已公告每股净资产 / 当日未复权收盘价

截面标准化只用当天、当时指数里、已上市且未停牌的证券。某个因子当天没有任何有效值时不参与打分；所有因子都没有有效值时，当天不交易。这不是一套被验证过的 alpha。

## 数据许可

AKShare 是从公开网页整理行情的开源库，**不是**交易所、中证指数或万得这类商业数据的再许可。用它做个人研究可以，不要把它写进对外发布的生产数据服务，也不要假设字段和单位长期不变。

东方财富日线的成交量经常是“手”。接入层用成交额 /（成交量 × 价格）判断要不要乘 100，引擎内部只接受“股”。

中证网站拉下来的成分股是**当前快照**。系统把纳入日记成快照日期，**不会回填到更早的交易日**。要用历史成分做研究，请自备时点成分表（`index_code,symbol,in_date,out_date`），否则早期回测的股票池是空的或是错的。

夹具在 `fixtures/`。代码像真的 A 股代码，只为了带上交易所后缀和板块规则；名称以“合成”开头，价格是固定种子的随机路径。里面故意放了停牌、一字涨停、一字跌停、现金红利、送转、退市、中途上市和成分调整。

重写夹具：

```bash
python -m ashare_quant.cli build-fixtures
```

## Qlib

在本环境（Python 3.12）里 `pyqlib==0.9.7` 可以装上，`qlib.contrib.evaluate.risk_analysis` 能算，导出的日线也能被 `D.features` 读到：`$close` 和 `Ref($close, 1)` 与 pandas 里的收盘价一致。

尽管如此，默认安装不包括它。依赖树包含 MLflow、Jupyter 和已停止维护的 Gym，不适合作为这个 MVP 的必装项。另外不能把 A 股成交规则藏进 Qlib 执行器里，否则一字板和 T+1 无法按本仓库的测试被固定下来。

装上之后，报告会多一节 Qlib 风险分析。注意它默认按一年约 238 个交易日年化，和本仓库用的 252 不是同一套数字，报告里会标明。

导出目录的函数是 `ashare_quant.qlib_adapter.export_qlib_bundle`。它写 `calendars/day.txt`、`instruments/all.txt` 和 `features/<代码>/*.day.bin`。`$factor` 是后复权因子。对应表达式在 `QLIB_EXPRESSIONS`。

vn.py 没有作为依赖。以后如果要做交易网关，应从 `BrokerGateway` 另起实现，并先处理合规和数据授权。本仓库不会提供可用的报单函数。

## 实验如何复现

每次运行写入：

- 数据集名称、来源和文件哈希
- 完整参数，含费用、成交价、换手、种子
- 包版本和 `git rev-parse HEAD`
- 净值、成交、拒单和因子

同一夹具、同一参数、同一种子得到同一组成交。种子只用于分数完全相同时的次序。

## 目录

```text
src/ashare_quant/
  data/            提供者与 Parquet/SQLite
  factors.py       价量与基本面
  portfolio.py     打分、等权、换手
  backtest/        规则、引擎、独立复核
  report.py        指标与中文报告
  qlib_adapter.py  可选 Qlib 导出
  gateway.py       拒绝报单的未来接口
  experiment.py    把一次运行钉死
  research/        KDJ、相似日，以及 J 水平截面（统一报告）
  sample_data.py   合成夹具
  ui/app.py        Streamlit
scripts/verification/  研究结论第二路径复核（make verify-research）
fixtures/          离线 CSV
tests/             不访问网络
docs/              补充说明，含 research.md
```

## 已知限制

- `symbols.is_st` 是入库当日 AKShare 风险警示板的快照，没有逐日时点 ST，也不含北交所 ST。除权日涨跌停会随复权因子跳变重算，但 AKShare 不提供送转比例，股数仍可能不准。停牌原因和完整公司行为仍然没有。
- 退市持仓冻结在最后收盘价，可能偏乐观。
- 科创板买入被简化成 200 股的整数倍。
- 回测没有盘口队列，只有日线高低价和成交量上限。
- 等权参照不含费用、也不模拟涨跌停，不能当成可交易基准或超额收益。
- 单票 KDJ / 相似日不走回测引擎：不扣费用、不模拟滑点，也不把涨跌停和 T+1 成交失败算进去。报告里的 n 是价格比样本数。
- `j-screen` 的 n 是 J 低于阈值的证券只数。每只证券用自己最后一根可成交 K 线，日期还没有对齐到同一天。费用和滑点不建模。
- 夹具日历去掉了周末和 2023 年一部分节假日，不是交易所官方日历。实盘研究应换数据源的交易日历。

## 许可

本仓库采用 MIT 许可，见 `LICENSE`。第三方包仍适用它们自己的许可。本仓库不包含 RQAlpha 或 vectorbt。
