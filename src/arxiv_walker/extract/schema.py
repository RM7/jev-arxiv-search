"""What is extracted from a paper: Claude's free-text fields and Jev's categories."""

from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, Field

# Bump when the prompt or schema changes; results keep the version they were made with.
PROMPT_VERSION = "v3.7"

Provenance = Literal["stated in paper", "inferred", "not applicable"]


class BiomarkerFinding(BaseModel):
    # First in the schema: a local model writes the fields in this order, so it settles on
    # one band and region before naming the entry (otherwise it merges bands into one entry).
    band_or_component: str = Field(
        description=(
            "Exactly one frequency band (e.g. 'alpha', 'theta', '4 Hz') or ERP component "
            "(e.g. 'P300') this entry is about; never several. '-' if the measure is not tied "
            "to one band or component (e.g. sample entropy of the broadband signal)."
        )
    )
    region: str = Field(
        description=(
            "The brain region this entry's result refers to, followed by the electrodes the "
            "paper names (e.g. 'frontal (F3, F4)', 'parietal (Pz)', 'whole scalp'). One entry "
            "per region, not per electrode. '-' if the paper reports no region or electrodes."
        )
    )
    biomarker: str = Field(description=(
        "The measure as the paper names it, short (e.g. 'energy', 'alpha asymmetry', "
        "'P300 amplitude'). Without region, condition, what it is computed on, population, "
        "comparison or result: these have their own fields."))
    computed_on: str = Field(description=(
        "What the measure is computed on when that is not the EEG signal itself, e.g. "
        "'coherence adjacency matrix', 'IMF components', 'multiscale entropy curve', "
        "'Poincaré plot'. '-' if it is computed directly on the EEG signal (e.g. theta power, "
        "P300 amplitude)."))
    aliases: list[str] = Field(
        description="Other names and abbreviations of this biomarker used in the paper."
    )
    calculation: str = Field(
        description=(
            "Only how the biomarker value itself is computed (formula or rule), e.g. "
            "'ln(right alpha power) - ln(left alpha power)'. No preprocessing, no electrodes "
            "or regions. Empty string if the text does not state it."
        )
    )
    biomarker_property: str = Field(
        description=(
            "How the value is summarized over time or windows, e.g. 'relative alpha power "
            "per 4-s window, mean and SD across 5 min'. Empty string if not stated."
        )
    )
    use_case: str = Field(description="One sentence: what the biomarker is used for, in whom.")
    effect_size_performance: str = Field(
        description=(
            "Effect sizes or classification performance as reported, e.g. 'd = 0.62', "
            "'AUC = 0.81'. Empty string if none reported."
        )
    )
    physiological_interpretation: str = Field(
        description=(
            "Physiological interpretation of the finding (direction + signal property), "
            "e.g. 'attenuated fronto-parietal connectivity'."
        )
    )
    physiological_interpretation_provenance: Provenance
    higher_order_physiological_process: str = Field(
        description=(
            "The broader process the physiological interpretation belongs to, e.g. "
            "'large-scale network integration'."
        )
    )
    cognitive_process: str = Field(
        description="Cognitive process the biomarker reflects, e.g. 'reward anticipation'."
    )
    cognitive_process_provenance: Provenance
    higher_order_cognitive_process: str = Field(
        description=(
            "The broader process the cognitive process belongs to, e.g. "
            "'reward processing' for 'reward anticipation'."
        )
    )
    associated_symptoms: list[str] = Field(
        description="Symptoms the biomarker is linked to, e.g. 'anhedonia'."
    )
    associated_symptoms_provenance: Provenance
    evidence_quote: str = Field(
        description=("Verbatim sentence from the text that supports this biomarker entry, "
                     "copied character for character including punctuation.")
    )
    # Last in the schema: right before the name, it made a local model shorten the names
    # ("energy" instead of "energy of the adjacency matrix").
    condition: str = Field(
        description=(
            "The condition, task, state or sleep stage this entry's result refers to, as the "
            "paper states it (e.g. 'eyes-closed rest', 'N3 sleep', 'oddball task'). '-' if the "
            "paper names none."
        )
    )
    confidence: Literal["high", "medium", "low"]


BAND_NAMES = ("delta", "theta", "alpha", "beta", "gamma", "sigma", "mu", "spindle", "smr")


def _given(value: str | None) -> str:
    value = (value or "").strip()
    return "" if value == "-" else value


def display_name(finding: dict[str, Any]) -> str:
    """A readable name built from the short name and the fields around it.

    E.g. "alpha energy of coherence adjacency matrix [whole scalp; eyes-closed rest]".
    The band is put in front only if the name does not already hold a band or it.
    """
    name = _given(finding.get("biomarker"))
    band = _given(finding.get("band_or_component"))
    lower = name.lower()
    if band and band.lower() not in lower and not any(b in lower for b in BAND_NAMES):
        name = f"{band} {name}"
    basis = _given(finding.get("computed_on"))
    if basis and basis.lower() not in lower:
        name = f"{name} of {basis}"
    where = [v for v in (_given(finding.get("region")), _given(finding.get("condition"))) if v]
    return f"{name} [{'; '.join(where)}]" if where else name


def unique_findings(findings: list[BiomarkerFinding]) -> list[BiomarkerFinding]:
    """Findings without exact repeats; a local model sometimes writes an entry twice."""
    seen: set[str] = set()
    out = []
    for f in findings:
        key = f.model_dump_json()
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


class PaperExtraction(BaseModel):
    covariates: list[str] = Field(
        description=(
            "All covariates the study controlled for or checked, in standard English terms "
            "(e.g. 'age', 'sex', 'medication', 'education', 'IQ'). Empty if none mentioned."
        )
    )
    # Right before the entries: listing them first keeps a local model from closing the
    # list after the first entry, and lets the code check that each item got its entry.
    # Only in the schema of backends with `list_first` (see `json_schema`).
    found_biomarkers: list[str] = Field(
        default_factory=list,
        description=(
            "Every entry you will create in `biomarkers`, one short label each, with band, "
            "region and condition where they apply (e.g. 'relative delta power', "
            "'AvgEnt, left frontal', 'spindle density, NREM sleep'). Empty if none."
        )
    )
    biomarkers: list[BiomarkerFinding]


def json_schema(list_first: bool = False) -> dict[str, Any]:
    """The extraction schema; `found_biomarkers` only for a model that lists first."""
    schema = inline_schema(PaperExtraction)
    if list_first:
        schema["required"] = [*schema["required"], "found_biomarkers"]
    else:
        del schema["properties"]["found_biomarkers"]
    return schema


def inline_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema for `claude --json-schema`, with $refs inlined."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)


# Jev categories: key -> description shown to Jev as `criteria`.
PARADIGMS = {
    "resting eyes closed": "resting-state EEG with eyes closed",
    "resting eyes open": "resting-state EEG with eyes open",
    "resting (unspecified)": "resting-state EEG, eye state not specified or both",
    "task": "EEG recorded during a cognitive, emotional or motor task",
    "sleep": "sleep or overnight EEG",
    "stimulation-evoked": "EEG response to sensory stimulation or brain stimulation (TMS, tES)",
    "mixed": "several of these paradigms",
    "not reported": "the paradigm cannot be determined from the text",
}

SIGNAL_DOMAINS = {
    "spectral": "band power, spectral ratios, peak frequency",
    "time-domain-ERP": "event-related potentials, amplitudes and latencies of components",
    "time-domain statistics": "statistics of the raw signal: mean, variance, kurtosis, Hjorth",
    "time-frequency": "event-related oscillations, ERSP, ITC, wavelet power over time",
    "connectivity": "coherence, phase synchrony, PLV, PLI, Granger, correlation between signals",
    "network-graph": "graph-theoretical measures of brain networks",
    "nonlinear-complexity": "entropy, fractal dimension, complexity, criticality measures",
    "microstates": "EEG microstate parameters",
    "aperiodic": "aperiodic 1/f exponent or offset",
    "source-space": "measures computed on reconstructed cortical sources",
    "machine-learning-derived": "features learned by a model or a classifier output",
    "sleep-architecture": "sleep stages, spindles, slow waves, sleep macro/microstructure",
}

CONDITIONS = {
    "depression": "major depression or depressive symptoms",
    "bipolar": "bipolar disorder",
    "schizophrenia-psychosis": "schizophrenia, psychosis, clinical high risk for psychosis",
    "anxiety": "anxiety disorders, panic, phobia",
    "PTSD": "post-traumatic stress disorder",
    "OCD": "obsessive-compulsive disorder",
    "ADHD": "attention-deficit/hyperactivity disorder",
    "autism": "autism spectrum disorder",
    "addiction": "substance use, alcohol use, behavioural addictions",
    "eating disorder": "anorexia, bulimia, binge eating",
    "personality disorder": "borderline or other personality disorders",
    "sleep-insomnia": "insomnia or other sleep disorders",
    "transdiagnostic": "several disorders or a dimensional, cross-diagnostic approach",
    "healthy-nonclinical": "healthy or non-clinical participants only",
    "other": "another condition",
}

DIRECTIONS = {
    "increased": "the biomarker is higher than in controls or baseline",
    "decreased": "the biomarker is lower than in controls or baseline",
    "no difference": "no difference was found",
    "mixed": "increases and decreases, or results differ between conditions",
    "not reported": "no direction given, e.g. the measure is only used as a classifier feature",
}

ROLES = {
    "diagnostic": "distinguishes a condition from controls or other conditions",
    "prognostic": "predicts the future course or outcome",
    "treatment response": "predicts or tracks response to a treatment",
    "monitoring": "tracks change over time or during treatment",
    "risk-endophenotype": "marks risk or a heritable endophenotype",
    "state marker": "reflects a current mental or brain state",
}
