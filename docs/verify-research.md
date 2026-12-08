# `make verify-research`

把研究台结论（相似日、KDJ 回测）用第二路径再算一遍。详见 `scripts/verification/README.md`。

```bash
make verify-research                 # 离线；缺 CSV → SKIP
VERIFY_ONLINE=1 make verify-research # 额外用 AKShare 抽验 OHLC
```

研究工具，非投资建议。
