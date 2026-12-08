"""`python -m ashare_quant.research kdj|similar-day|j-screen|cross-check ...`"""

from __future__ import annotations

import sys

from ashare_quant.cli import main

if __name__ == "__main__":
    sys.argv = ["ashare-quant", "research", *sys.argv[1:]]
    main()
