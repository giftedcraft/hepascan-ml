"""Published liver stiffness changes used as inputs for confounder simulations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LiverScenario:
    source: str
    source_location: str
    statistic: str
    stiffness_kpa: tuple[float, float]
    visits: tuple[str, str]


LIVER_SCENARIOS = {
    "hepatitis-b-flare": LiverScenario(
        "https://doi.org/10.1007/s12072-010-9189-z", "Results, 3–6 month follow-up",
        "cohort median", (16.8, 7.9), ("during severe flare", "3–6 months after flare"),
    ),
    "bile-duct-obstruction": LiverScenario(
        "https://doi.org/10.1002/hep.22577", "Table 1, case 1",
        "published single case", (15.6, 6.0), ("before common bile duct stone extraction", "three days after extraction"),
    ),
    "hepatic-congestion": LiverScenario(
        "https://pubmed.ncbi.nlm.nih.gov/30721735/", "Results, admission and discharge",
        "cohort median", (12.2, 8.7), ("admission with acute decompensated heart failure", "hospital discharge"),
    ),
}


def liver_visit_settings(name, visit):
    scenario = LIVER_SCENARIOS[name]
    index = ("before", "after").index(visit)
    stiffness = scenario.stiffness_kpa[index]
    return stiffness, {
        "scenario": name,
        "visit": visit,
        "published_visit": scenario.visits[index],
        "source": scenario.source,
        "source_location": scenario.source_location,
        "statistic": scenario.statistic,
        "published_stiffness_kpa": stiffness,
        "scope": "Published stiffness used as a nominal RF simulation input. No diagnostic label is generated.",
    }
