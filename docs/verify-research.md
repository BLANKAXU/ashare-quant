# `make verify-research`

把研究台结论（相似日、KDJ 回测）用第二路径再算一遍。详见 `scripts/verification/README.md`。

```bash
make verify-research                 # 离线；缺 CSV → SKIP
VERIFY_ONLINE=1 make verify-research # 额外用 AKShare 抽验 OHLC
```

研究工具，非投资建议。仓内可以用 `python -m ashare_quant.cli research` 重跑 KDJ 与相似日，不必再依赖仓库外的一次性脚本。产物字段与校验脚本兼容，用法见 `docs/research.md`。
