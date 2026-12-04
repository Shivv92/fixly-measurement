"""Sensor capability selection and uncertainty-aware fusion.

This code combines independent scale/depth observations; it does not invent unavailable depth.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SensorCapabilities:
    rgb: bool = True
    lidar: bool = False
    tof: bool = False
    imu: bool = False
    external_depth: bool = False


@dataclass(frozen=True)
class Observation:
    value_cm: float
    standard_deviation_cm: float
    source: str


@dataclass(frozen=True)
class FusedObservation:
    value_cm: float
    standard_deviation_cm: float
    sources: list[str]


def choose_pipeline(capabilities: SensorCapabilities) -> str:
    if capabilities.lidar or capabilities.tof or capabilities.external_depth:
        return "enhanced_depth"
    if capabilities.rgb:
        return "universal_rgb"
    raise ValueError("A usable RGB or depth sensor is required.")


def fuse_observations(observations: list[Observation]) -> FusedObservation:
    if not observations or any(item.standard_deviation_cm <= 0 for item in observations):
        raise ValueError("One or more valid, positive-uncertainty observations are required.")
    weights = [1 / item.standard_deviation_cm**2 for item in observations]
    total_weight = sum(weights)
    return FusedObservation(
        value_cm=sum(item.value_cm * weight for item, weight in zip(observations, weights)) / total_weight,
        standard_deviation_cm=(1 / total_weight) ** 0.5,
        sources=[item.source for item in observations],
    )
