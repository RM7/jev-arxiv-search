"""What is extracted from a paper: Claude's free-text fields and Jev's categories."""

from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, Field

# Bump when the prompt or schema changes; results keep the version they were made with.
PROMPT_VERSION = "v1"

Provenance = Literal["stated in paper", "inferred", "not applicable"]


class BiomarkerFinding(BaseModel):
    biomarker: str = Field(description="Name of the biomarker as used in the paper.")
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
        description="Verbatim sentence from the text that supports this biomarker entry."
    )
    confidence: Literal["high", "medium", "low"]


class PaperExtraction(BaseModel):
    covariates: list[str] = Field(
        description=(
            "All covariates the study controlled for or checked, in standard English terms "
            "(e.g. 'age', 'sex', 'medication', 'education', 'IQ'). Empty if none mentioned."
        )
    )
    biomarkers: list[BiomarkerFinding]


def json_schema() -> dict[str, Any]:
    return inline_schema(PaperExtraction)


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
