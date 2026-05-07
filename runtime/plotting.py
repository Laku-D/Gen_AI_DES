from __future__ import annotations

import os
import re
import time
from pathlib import Path

from matplotlib import pyplot as plt


def _safe_name(s: str) -> str:
    s = s.strip() if s else "figure"
    s = re.sub(r'[\\/:*?"<>|]+', "_", s)
    s = re.sub(r"\s+", "_", s)
    return s[:80]


def patch_matplotlib_show_for_autosave() -> None:
    orig_show = plt.show

    def patched_show(*args, **kwargs):
        fig_dir = os.getenv("GENAI_DES_FIG_DIR", "").strip()
        ts = os.getenv("GENAI_DES_RUN_TS", time.strftime("%Y%m%d_%H%M%S"))

        if fig_dir:
            Path(fig_dir).mkdir(parents=True, exist_ok=True)

            for num in plt.get_fignums():
                fig = plt.figure(num)

                title = ""
                if getattr(fig, "_suptitle", None) is not None and fig._suptitle is not None:
                    title = fig._suptitle.get_text() or ""

                if not title and fig.axes:
                    title = fig.axes[0].get_title() or ""

                out = Path(fig_dir) / f"{_safe_name(title or f'fig_{num}')}_{ts}.png"

                try:
                    fig.savefig(out, dpi=200, bbox_inches="tight")
                except Exception:
                    pass

        return orig_show(*args, **kwargs)

    plt.show = patched_show