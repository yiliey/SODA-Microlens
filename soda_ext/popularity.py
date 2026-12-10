"""Real-time popularity features (project addition).

HourlyPop.counts(ts, W) -> clicks per item in the W full hours BEFORE the hour of ts.
The window ends at the start of the query's hour, so the query's own click (and anything later)
is never counted: no leakage.

Only hours from `start_ms - pad_hours` onward are stored densely (all eval queries are after start_ms);
everything earlier is folded into one "before" count vector used by total_before().
"""
import numpy as np
import pandas as pd
import torch

HOUR = 3_600_000


class HourlyPop:
    def __init__(self, pairs_csv, item_map_path, n_items, start_ms, pad_hours=48):
        pairs = pd.read_csv(pairs_csv)
        imap = pd.read_parquet(item_map_path)
        df = pairs.merge(imap, left_on='item', right_on='orig_item')[['item_id', 'timestamp']]
        hour = (df.timestamp.values // HOUR).astype(np.int64)
        self.h0 = int(start_ms // HOUR) - pad_hours
        nh = int(hour.max()) - self.h0 + 2
        early = hour < self.h0
        self.before = torch.bincount(torch.tensor(df.item_id.values[early]), minlength=n_items).float()
        rel = hour[~early] - self.h0
        flat = torch.tensor(rel * n_items + df.item_id.values[~early])
        hourly = torch.bincount(flat, minlength=nh * n_items).reshape(nh, n_items).float()
        # cum[k] = clicks in relative hours [0, k)
        self.cum = torch.cat([torch.zeros(1, n_items), hourly.cumsum(0)])
        self.nh = nh
        # first time each item was clicked (for "age" features)
        self.first_ms = torch.full((n_items,), float('inf'), dtype=torch.float64)
        first = df.groupby('item_id').timestamp.min()
        self.first_ms[torch.tensor(first.index.values)] = torch.tensor(first.values, dtype=torch.float64)

    def _hour_idx(self, ts):
        b = torch.as_tensor(ts, dtype=torch.long).cpu() // HOUR - self.h0
        assert (b >= 0).all(), 'query before stored range; increase pad_hours'
        return b.clamp(max=self.nh)

    def counts(self, ts, W):
        """(B,) ms -> (B, n_items) clicks in hours [hour(ts)-W, hour(ts))."""
        b = self._hour_idx(ts)
        return self.cum[b] - self.cum[(b - W).clamp(min=0)]

    def total_before(self, ts):
        """(B,) ms -> (B, n_items) all clicks before hour(ts)."""
        return self.before[None, :] + self.cum[self._hour_idx(ts)]

    def age_hours(self, ts):
        """(B,) ms -> (B, n_items) hours since the item's first click, -1 if no click before hour(ts)."""
        start = (torch.as_tensor(ts, dtype=torch.long).cpu() // HOUR * HOUR).double()[:, None]
        age = (start - self.first_ms[None, :]) / HOUR
        return torch.where(self.first_ms[None, :] < start, age, torch.full_like(age, -1.0)).float()
