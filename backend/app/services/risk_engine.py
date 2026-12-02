"""Deterministic flood risk classification and preventive action engine."""

from dataclasses import dataclass
from typing import List
from app.config import FloodThresholds, settings


@dataclass(frozen=True)
class RiskAssessment:
    trend: str
    risk_level: str
    alert_status: str
    response_priority: str
    recommended_actions: List[str]


_RECOMMENDATIONS = {
    "CRITICAL": [
        "Activate emergency flood response protocol immediately",
        "Issue evacuation warnings for low-lying Godavari floodplains",
        "Deploy NDRF/SDRF emergency response and rescue teams",
        "Open designated flood relief shelters and medical posts",
        "Restrict traffic across vulnerable bridges and causeways",
    ],
    "HIGH": [
        "Issue flood warning to vulnerable downstream communities",
        "Stage evacuation teams, boats, and emergency shelters",
        "Switch station telemetry to continuous high-frequency polling",
        "Coordinate reservoir gate operations with dam authorities",
    ],
    "MODERATE": [
        "Increase water-level monitoring and upstream rainfall checks",
        "Notify district disaster management authorities",
        "Pre-position emergency response equipment and crews",
        "Alert downstream riverfront settlements to stay vigilant",
    ],
    "LOW": [
        "Maintain continuous water-level and inflow monitoring",
        "Track upstream catchment rainfall and tributary discharges",
        "Keep emergency response teams on standby",
    ],
    "NORMAL": [
        "Continue routine hourly telemetry monitoring",
        "Maintain automated sensor health and data pipeline checks",
        "Re-evaluate forecasts as new station observations arrive",
    ],
}


def classify_trend(change_3h: float) -> str:
    """Classify 3-hour water-level trajectory."""
    if change_3h >= 0.50:
        return "RISING RAPIDLY"
    if change_3h >= 0.08:
        return "RISING"
    if change_3h <= -0.50:
        return "FALLING RAPIDLY"
    if change_3h <= -0.08:
        return "FALLING"
    return "STABLE"


def assess_flood_risk(
    current_level: float,
    pred_1h: float,
    pred_3h: float,
    thresholds: FloodThresholds = settings.thresholds,
) -> RiskAssessment:
    """Assess flood risk from peak projected water level and rate of rise."""
    change_3h = pred_3h - current_level
    trend = classify_trend(change_3h)
    peak_level = max(current_level, pred_1h, pred_3h)

    if peak_level >= thresholds.critical:
        risk = "CRITICAL"
        alert = "FLOOD EMERGENCY"
        priority = "IMMEDIATE ACTION REQUIRED"
    elif peak_level >= thresholds.high:
        risk = "HIGH"
        alert = "FLOOD WARNING"
        priority = "HIGH PRIORITY"
    elif peak_level >= thresholds.moderate:
        risk = "MODERATE"
        alert = "FLOOD ALERT"
        priority = "INCREASED MONITORING"
    elif peak_level >= thresholds.low:
        risk = "LOW"
        alert = "CAUTION"
        priority = "CONTINUOUS MONITORING"
    elif change_3h >= thresholds.surge_rise_3h:
        risk = "MODERATE"
        alert = "RAPID SURGE ALERT"
        priority = "INCREASED MONITORING"
    elif change_3h >= thresholds.rapid_rise_3h:
        risk = "LOW"
        alert = "RISING WATER CAUTION"
        priority = "CONTINUOUS MONITORING"
    else:
        risk = "NORMAL"
        alert = "NO IMMEDIATE FLOOD THREAT"
        priority = "ROUTINE MONITORING"

    return RiskAssessment(
        trend=trend,
        risk_level=risk,
        alert_status=alert,
        response_priority=priority,
        recommended_actions=list(_RECOMMENDATIONS[risk]),
    )
