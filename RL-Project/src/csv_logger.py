"""Logger extension that also saves evaluation success rates to CSV."""
import numpy as np
import pandas as pd

from common.logger import Logger


class EvalCSVLogger(Logger):
    """Extends upstream Logger to record step, episode_reward, and episode_success."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self._eval_full = []

    def log(self, d, category="train"):
        super().log(d, category)
        if category == "eval" and self._save_csv:
            self._eval_full.append([
                float(d["step"]),
                float(d["episode_reward"]),
                float(d.get("episode_success", float("nan"))),
            ])
            pd.DataFrame(
                np.asarray(self._eval_full),
                columns=["step", "episode_reward", "episode_success"],
            ).to_csv(self._log_dir / "eval_metrics.csv", index=False)
