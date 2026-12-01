"""Jev questions: triage of papers and the categorical fields of the export."""

from __future__ import annotations

from typing import Any

from arxiv_walker.decision.base import DecisionEngine
from arxiv_walker.extract.schema import CONDITIONS, DIRECTIONS, PARADIGMS, ROLES, SIGNAL_DOMAINS

TRIAGE_TOPIC = (
    "an EEG-derived biomarker (a measure computed from scalp EEG or ERPs) that is related to "
    "a mental disorder, symptoms, emotion, cognition, regulation, brain states or neural "
    "dynamics, in patients or healthy people. Answer no for intracranial or invasive "
    "recordings (ECoG, SEEG, depth electrodes), studies in animals only, and studies whose "
    "EEG measure only serves seizure detection or monitoring of neurological disease"
)

# Findings per Jev call; each finding adds about ten questions.
FINDINGS_PER_CALL = 5


def _paper_text(paper: dict[str, Any]) -> str:
    abstract = paper.get("abstract") or "(no abstract available)"
    return f"Title: {paper.get('title', '')}. Abstract: {abstract}"


def _noul(answer: Any) -> float:
    return float(answer.get("noul", 0.0)) if isinstance(answer, dict) else 0.0


def _choice(answer: Any, criteria: dict[str, str]) -> tuple[str, float]:
    """Chosen key and its probability; unknown answers become ('', 0)."""
    if not isinstance(answer, dict) or answer.get("choice") not in criteria:
        return "", 0.0
    choice = answer["choice"]
    prob = (answer.get("probabilities") or {}).get(choice, answer.get("confidence", 0.0))
    return choice, float(prob or 0.0)


# Jev answers keys like "a_b" safely; category labels contain spaces and slashes.
def _keyed(criteria: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    keys = {f"c{i}": label for i, label in enumerate(criteria)}
    return {k: f"{label}: {criteria[label]}" for k, label in keys.items()}, keys


async def triage(engine: DecisionEngine, papers: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """(p_relevant, p_review) per paper, in input order."""
    questions: dict[str, dict] = {}
    for i, paper in enumerate(papers):
        text = _paper_text(paper)
        questions[f"relevant_{i}"] = {
            "type": "noul",
            "instructions": f"Does this paper report {TRIAGE_TOPIC}? {text}",
        }
        questions[f"review_{i}"] = {
            "type": "noul",
            "instructions": f"Is this paper a review, systematic review or meta-analysis? {text}",
        }
    answers = await engine.decide(state={"task": "triage"}, questions=questions)
    return [
        (_noul(answers.get(f"relevant_{i}")), _noul(answers.get(f"review_{i}")))
        for i in range(len(papers))
    ]


async def paper_fields(
    engine: DecisionEngine, paper: dict[str, Any], covariates: list[str]
) -> dict[str, Any]:
    text = _paper_text(paper)
    criteria, keys = _keyed(PARADIGMS)
    cov = ", ".join(covariates) if covariates else "none extracted"
    questions = {
        "paradigm": {
            "type": "choice",
            "instructions": f"Which EEG recording paradigm does the study use? {text}",
            "criteria": criteria,
        },
        "covariates": {
            "type": "noul",
            "instructions": (
                "Did the study control for or check covariates (e.g. age, sex, medication)? "
                f"Covariates found by a reader: {cov}. {text}"
            ),
        },
    }
    answers = await engine.decide(state={"task": "paper fields"}, questions=questions)
    choice, prob = _choice(answers.get("paradigm"), criteria)
    return {
        "paradigm": keys.get(choice, ""),
        "paradigm_conf": prob,
        "covariates_checked_p": _noul(answers.get("covariates")),
    }


def _finding_text(finding: dict[str, Any]) -> str:
    return (
        f"Biomarker: {finding['biomarker']}. Calculation: {finding['calculation'] or 'n/a'}. "
        f"Use: {finding['use_case']}. Interpretation: {finding['physiological_interpretation']}. "
        f"Evidence: {finding['evidence_quote']}"
    )


async def finding_fields(
    engine: DecisionEngine, paper: dict[str, Any], findings: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """signal_domain, condition_category, direction and roles per finding."""
    domain_c, domain_k = _keyed(SIGNAL_DOMAINS)
    cond_c, cond_k = _keyed(CONDITIONS)
    dir_c, dir_k = _keyed(DIRECTIONS)
    results: list[dict[str, Any]] = []
    for start in range(0, len(findings), FINDINGS_PER_CALL):
        chunk = findings[start : start + FINDINGS_PER_CALL]
        questions: dict[str, dict] = {}
        for i, f in enumerate(chunk):
            ft = _finding_text(f)
            questions[f"domain_{i}"] = {
                "type": "choice",
                "instructions": (
                    f"Which signal-processing domain does this EEG biomarker belong to? {ft}"
                ),
                "criteria": domain_c,
            }
            questions[f"condition_{i}"] = {
                "type": "choice",
                "instructions": f"For which condition or population is this biomarker used? {ft}",
                "criteria": cond_c,
            }
            questions[f"direction_{i}"] = {
                "type": "choice",
                "instructions": (
                    "What is the direction of the finding compared with controls or baseline? "
                    f"{ft}"
                ),
                "criteria": dir_c,
            }
            for r, (role, desc) in enumerate(ROLES.items()):
                questions[f"role{r}_{i}"] = {
                    "type": "noul",
                    "instructions": f"Is this biomarker used as a {role} marker ({desc})? {ft}",
                }
        answers = await engine.decide(
            state={"task": "biomarker fields", "paper": _paper_text(paper)}, questions=questions
        )
        for i in range(len(chunk)):
            domain, domain_p = _choice(answers.get(f"domain_{i}"), domain_c)
            cond, cond_p = _choice(answers.get(f"condition_{i}"), cond_c)
            direction, dir_p = _choice(answers.get(f"direction_{i}"), dir_c)
            roles = {
                role: _noul(answers.get(f"role{r}_{i}")) for r, role in enumerate(ROLES)
            }
            results.append({
                "signal_domain": domain_k.get(domain, ""),
                "signal_domain_conf": domain_p,
                "condition_category": cond_k.get(cond, ""),
                "condition_conf": cond_p,
                "direction": dir_k.get(direction, ""),
                "direction_conf": dir_p,
                "roles": roles,
            })
    return results
