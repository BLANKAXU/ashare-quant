"""本地研究界面：选择参数或加载已有回测，查看净值和中文报告。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
SRC = Path(__file__).resolve().parents[2]
for path in (str(ROOT), str(SRC)):
    if path not in sys.path:
        sys.path.insert(0, path)

from ashare_quant.config import BacktestConfig, FeeConfig
from ashare_quant.data.store import DataStore
from ashare_quant.experiment import list_runs, load_run, run_demo, run_from_dataset
from ashare_quant.paths import store_dir


st.set_page_config(page_title="A股量化研究", layout="wide")
st.title("A股量化研究台")
st.warning(
    "仅供研究回测。不连接券商，不能下单，不构成投资建议，也不承诺收益。"
    "选股与回测只读本地 `data/store/`；夹具是合成数据，真实行情也不是业绩承诺。"
)


def _list_local_datasets() -> list[dict]:
    store = DataStore(store_dir())
    try:
        rows = []
        for item in store.list_datasets():
            cov = store.coverage(int(item["id"]))
            rows.append(
                {
                    "id": int(item["id"]),
                    "label": (
                        f"#{item['id']} {item['name']} [{item['source']}] "
                        f"{cov.get('start')}~{cov.get('end')} "
                        f"{cov.get('n_symbols')}标的/{cov.get('n_bars')}条"
                    ),
                    "source": item["source"],
                    "coverage": cov,
                }
            )
        return rows
    finally:
        store.close()


with st.sidebar:
    st.header("参数")
    datasets = _list_local_datasets()
    dataset_labels = ["（合成夹具）"] + [row["label"] for row in datasets]
    choice = st.selectbox("本地数据集", dataset_labels, help="研究只读已入库数据，不会当场请求网络")
    top_n = st.number_input("持股数量", min_value=1, max_value=50, value=5)
    rebalance_every = st.number_input("调仓间隔（交易日）", min_value=1, max_value=60, value=5)
    gross = st.slider("总仓位", min_value=0.1, max_value=1.0, value=0.95)
    max_weight = st.slider("单票上限", min_value=0.05, max_value=1.0, value=0.25)
    max_turnover = st.slider("单边换手上限", min_value=0.05, max_value=1.0, value=0.5)
    participation = st.slider("成交量参与率", min_value=0.01, max_value=1.0, value=0.1)
    fill_price = st.selectbox(
        "成交价",
        ["next_open", "next_close", "next_vwap"],
        format_func=lambda item: {
            "next_open": "下一交易日开盘",
            "next_close": "下一交易日收盘",
            "next_vwap": "下一交易日成交额/成交量",
        }[item],
    )
    seed = st.number_input("随机种子", min_value=0, max_value=10_000, value=7)
    cash = st.number_input("初始资金", min_value=100_000, value=1_000_000, step=100_000)
    run_clicked = st.button("运行回测（只读本地）", type="primary")

runs = list_runs()
options = [path.name for path in runs] or ["（尚未运行）"]
if st.session_state.get("experiment_choice") not in options:
    st.session_state["experiment_choice"] = options[0]

if run_clicked:
    config = BacktestConfig(
        initial_cash=float(cash),
        top_n=int(top_n),
        gross_exposure=float(gross),
        max_weight=float(max_weight),
        max_one_way_turnover=float(max_turnover),
        rebalance_every=int(rebalance_every),
        participation_rate=float(participation),
        fill_price=fill_price,
        seed=int(seed),
        fees=FeeConfig(),
    )
    if choice == "（合成夹具）":
        with st.spinner("正在用合成夹具回测…"):
            outcome = run_demo(config)
        msg = f"夹具回测已写入 {outcome['run_dir'].name}"
    else:
        selected = next(row for row in datasets if row["label"] == choice)
        with st.spinner(f"正在用本地数据集 #{selected['id']} 回测（不访问网络）…"):
            outcome = run_from_dataset(selected["id"], config)
        msg = f"本地数据回测已写入 {outcome['run_dir'].name}（source={selected['source']}）"
    st.session_state["experiment_choice"] = outcome["run_dir"].name
    st.session_state["last_message"] = msg
    st.rerun()

picked = st.selectbox("已有实验", options, key="experiment_choice")
if st.session_state.get("last_message"):
    st.success(st.session_state.pop("last_message"))
run_dir = None if picked == "（尚未运行）" else str(next(path for path in runs if path.name == picked))

if datasets:
    with st.expander("本地数据覆盖", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "id": row["id"],
                        "source": row["source"],
                        "start": row["coverage"].get("start"),
                        "end": row["coverage"].get("end"),
                        "symbols": row["coverage"].get("n_symbols"),
                        "bars": row["coverage"].get("n_bars"),
                        "note": (row["coverage"].get("note") or "")[:120],
                    }
                    for row in datasets
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
else:
    st.info("本地库还没有真实数据集。可先在终端执行 ingest 写入 `data/store/`。")

if not run_dir:
    st.info("左侧选择本地数据集或夹具后点击“运行回测”，或先在终端执行 `python -m ashare_quant.cli demo`。")
    st.stop()

loaded = load_run(Path(run_dir))
metrics = loaded["metrics"]
meta = loaded["meta"]
nav = loaded["nav"]
nav["date"] = pd.to_datetime(nav["date"])

columns = st.columns(4)
columns[0].metric("累计收益", f"{metrics['total_return'] * 100:.2f}%")
columns[1].metric("最大回撤", f"{metrics['max_drawdown'] * 100:.2f}%")
sharpe = metrics["sharpe"]
columns[2].metric("夏普", "—" if sharpe != sharpe else f"{sharpe:.2f}")
columns[3].metric("费用", f"{metrics['total_cost']:.2f} 元")

normalized = nav["nav"] / nav["nav"].iloc[0]
figure = go.Figure()
figure.add_trace(go.Scatter(x=nav["date"], y=normalized, name="策略净值"))
if "benchmark_nav" in nav.columns:
    bench = nav["benchmark_nav"] / nav["benchmark_nav"].iloc[0]
    figure.add_trace(go.Scatter(x=nav["date"], y=bench, name="等权参照（不含费用）"))
figure.update_layout(height=420, margin=dict(l=20, r=20, t=30, b=20), legend=dict(orientation="h"))
st.plotly_chart(figure, use_container_width=True)

peak = nav["nav"].cummax()
drawdown = nav["nav"] / peak - 1
dd_fig = go.Figure(go.Scatter(x=nav["date"], y=drawdown, name="回撤", fill="tozeroy"))
dd_fig.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=20), yaxis_tickformat=".1%")
st.plotly_chart(dd_fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("实验快照")
    st.write(
        {
            "数据版本": meta.get("dataset_name"),
            "数据来源": meta.get("dataset_source"),
            "数据说明": meta.get("dataset_note"),
            "数据哈希": meta.get("dataset_hash"),
            "代码版本": meta.get("code_version"),
            "Git": meta.get("git_commit"),
            "种子": meta.get("seed"),
            "区间": f"{meta.get('start')} 至 {meta.get('end')}",
        }
    )
    st.subheader("未成交")
    rejects = loaded["rejects"]
    if rejects.empty:
        st.write("没有拒单。")
    else:
        st.dataframe(rejects, use_container_width=True, hide_index=True)
with right:
    st.subheader("最近成交")
    fills = loaded["fills"]
    if fills.empty:
        st.write("没有成交。")
    else:
        st.dataframe(fills.tail(30), use_container_width=True, hide_index=True)

st.subheader("报告")
st.markdown(loaded["report"])
