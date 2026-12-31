"""Published stiffness changes for stress-testing simulated RF measurements."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PortalScenario:
    source: str
    source_location: str
    cohort_size: int
    mean_stiffness_kpa: tuple[float, float]
    pressure_measure: str | None = None
    mean_pressure_gradient_mmhg: tuple[float, float] | None = None


PORTAL_SCENARIOS = {
    "tips-immediate": PortalScenario(
        "https://doi.org/10.1152/ajpgi.00239.2017", "Table 1, TIPS cohort", 14,
        (53.1, 43.8), "hepatic venous pressure gradient (HVPG)", (19.5, 6.3),
    ),
    "tips-early": PortalScenario(
        "https://www.wjgnet.com/1948-9366/full/v18/i5/118030.htm", "Results, Figures 2–3", 39,
        (27.6, 24.4), "portocaval pressure gradient (PPG)", (17.6, 7.0),
    ),
    "variceal-ligation": PortalScenario(
        "https://doi.org/10.1152/ajpgi.00239.2017", "Table 1, ligation cohort", 11,
        (40.3, 56.0),
    ),
}


def portal_visit_settings(name, visit):
    scenario = PORTAL_SCENARIOS[name]
    index = ("before", "after").index(visit)
    gradient = scenario.mean_pressure_gradient_mmhg
    stiffness = scenario.mean_stiffness_kpa[index]
    return stiffness, {
        "scenario": name,
        "visit": visit,
        "source": scenario.source,
        "source_location": scenario.source_location,
        "cohort_size": scenario.cohort_size,
        "published_mean_stiffness_kpa": stiffness,
        "published_pressure_measure": scenario.pressure_measure,
        "published_mean_pressure_gradient_mmhg": gradient[index] if gradient is not None else None,
        "scope": "Cohort means used as nominal simulation inputs. Pressure is metadata only.",
    }
