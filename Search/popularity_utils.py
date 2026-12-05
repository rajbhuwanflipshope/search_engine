from datetime import date, datetime, timedelta
from typing import Any, Optional


def compute_data_popularity(data_dict: Any, today: Optional[date] = None) -> float:
    """
    Compute product popularity in [0.0, 1.0] from price_graph.data:
    - Count date entries in the last 365 days (cutoff = today - 365 days).
    - Divide by product age in days clamped to [30, 365].
    """
    if not isinstance(data_dict, dict) or not data_dict:
        return 0.0

    if today is None:
        today = date.today()
    cutoff = today - timedelta(days=365)

    earliest: Optional[date] = None
    recent_count = 0

    for key in data_dict.keys():
        if not isinstance(key, str) or len(key) < 10:
            continue
        try:
            d = datetime.strptime(key[:10], "%Y-%m-%d").date()
        except ValueError:
            continue

        if earliest is None or d < earliest:
            earliest = d
        if cutoff <= d <= today:
            recent_count += 1

    if earliest is None or recent_count == 0:
        return 0.0

    age_days = (today - earliest).days
    denom = min(365, max(30, age_days))
    return round(min(1.0, recent_count / float(denom)), 4)

