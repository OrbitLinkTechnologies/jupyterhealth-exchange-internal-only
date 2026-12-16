from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any

from jhe_mcp.fhir.capabilities import preflight_observation_dates
from jhe_mcp.fhir.client import JheClient
from jhe_mcp.fhir.models import extract_value_unit
from jhe_mcp.fhir.observation_query import collect_observations, resolve_observation_params

DEFAULT_DATA_TYPES = ["heart-rate", "sleep-duration"]
MIN_BASELINE_DAYS = 7


def _daily_values(observations) -> tuple[dict[str, float], str | None]:
    """One value per calendar day: the mean of that day's readings."""
    by_day: dict[str, list[float]] = defaultdict(list)
    unit = None
    for obs in observations:
        if not obs.effective_at:
            continue
        value, obs_unit = extract_value_unit(obs.omh_body)
        if not isinstance(value, (int, float)):
            continue
        unit = unit or obs_unit
        by_day[obs.effective_at[:10]].append(float(value))
    return {day: statistics.fmean(values) for day, values in by_day.items()}, unit


def compute_baseline(
    daily: dict[str, float], recent_days: int, sd_multiplier: float, include_daily: bool
) -> dict[str, Any]:
    days = sorted(daily)
    baseline_days, recent = days[:-recent_days], days[-recent_days:]
    if len(baseline_days) < MIN_BASELINE_DAYS:
        return {"error": f"Need at least {MIN_BASELINE_DAYS} baseline days, have {len(baseline_days)}."}
    baseline_values = [daily[d] for d in baseline_days]
    mean = statistics.fmean(baseline_values)
    sd = statistics.stdev(baseline_values)
    low, high = mean - sd_multiplier * sd, mean + sd_multiplier * sd
    outside = [
        {
            "date": d,
            "value": round(daily[d], 1),
            "direction": "above" if daily[d] > high else "below",
        }
        for d in recent
        if not low <= daily[d] <= high
    ]
    recent_mean = statistics.fmean(daily[d] for d in recent)
    result: dict[str, Any] = {
        "baseline": {
            "from": baseline_days[0],
            "to": baseline_days[-1],
            "days": len(baseline_days),
            "mean": round(mean, 1),
            "sd": round(sd, 1),
            "band_low": round(low, 1),
            "band_high": round(high, 1),
        },
        "recent": {
            "from": recent[0],
            "to": recent[-1],
            "days": len(recent),
            "mean": round(recent_mean, 1),
            "change_vs_baseline_mean": round(recent_mean - mean, 1),
            "days_outside_band": len(outside),
        },
        "outside_band_days": outside,
    }
    if include_daily:
        result["daily"] = [{"date": d, "value": round(daily[d], 1)} for d in days]
    return result


async def get_patient_baseline_deviation(
    *,
    patient_id: str,
    data_types: list[str] | None = None,
    recent_days: int = 14,
    sd_multiplier: float = 2.0,
    include_daily: bool = False,
    start: str | None = None,
    end: str | None = None,
    base_url: str,
) -> dict[str, Any]:
    if recent_days < 1:
        raise ValueError("recent_days must be at least 1")
    if sd_multiplier <= 0:
        raise ValueError("sd_multiplier must be positive")
    await preflight_observation_dates(base_url, start, end)
    metrics: dict[str, Any] = {}
    truncated_any = False
    async with JheClient(base_url) as client:
        for data_type in data_types or DEFAULT_DATA_TYPES:
            params = await resolve_observation_params(
                client, patient_id=patient_id, data_type=data_type, start=start, end=end
            )
            observations, truncated = await collect_observations(client, params)
            truncated_any = truncated_any or truncated
            daily, unit = _daily_values(observations)
            metric = compute_baseline(daily, recent_days, sd_multiplier, include_daily) if daily else {
                "error": "No readings found."
            }
            metric["unit"] = unit
            metrics[data_type] = metric
    return {
        "method": (
            f"Baseline = mean of all days before the last {recent_days}. Normal band = baseline mean "
            f"± {sd_multiplier} standard deviations. A day outside the band is a deviation."
        ),
        "truncated": truncated_any,
        "metrics": metrics,
    }
