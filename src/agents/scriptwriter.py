"""``scriptwriter`` agent: author the English master blueprint.

The writer takes a framed request (title, angle, category, audience, duration
window, facts, sources) and asks the LLM for a scene-by-scene
:class:`~src.schema.blueprint.Blueprint`. The reply is validated against the
schema and then scored by :func:`~src.schema.blueprint.validate_blueprint`
against the requested timing budget.

The writer deliberately does **not** rework a blueprint that only trips the
advisory relational rules (timing, hero ratio, index sequence): those issues
are surfaced as ``notes`` for the downstream ``script_director`` gate to act
on. Only a schema-invalid reply or an LLM failure is a hard ``fail``.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, ValidationError

from src.agents.base import Agent, AgentResult
from src.llm.client import LLMClient
from src.schema.blueprint import Blueprint, TimingBudget, validate_blueprint

__all__ = ["ScriptRequest", "ScriptwriterAgent"]


SYSTEM_PROMPT = (
    "You are an expert narrative director and scriptwriter for dynamic short-form videos. "
    "Return ONLY a single JSON object matching the Blueprint schema: "
    '{"meta": {...}, "scenes": [...]}. '
    'meta must contain title, category, language (use "en"), target_duration_sec (~180 for 3 min), '
    "and may contain angle, audience, and sources (a list of {title, url}). "
    "Structure the video into short, punchy shots of 4.0 to 6.0 seconds each "
    "(target ~5.0s per scene). Do NOT create long 15+ second scenes. "
    "Break long thoughts into consecutive 5-second scenes with continuous, natural "
    "narration (~10 to 14 words per scene). "
    "Designate up to 6 key highlight scenes across the video as 'hero' (AI video clips, "
    "totaling ~30 seconds of AI video). "
    "Set the remaining scenes to 'motion' (dynamic camera pan/zoom stills) or 'image' so the video "
    "is lively and never static. "
    "Each scene must contain index (starting at 1 and sequential), narration, "
    "optional on_screen_text (<= 80 characters), a visual spec, and "
    "duration_sec (between 4.0 and 6.0). "
    "A visual spec has kind (one of hero/image/stock/motion), prompt, keywords, and description. "
    "Do not include commentary, markdown, or code fences."
)


class ScriptRequest(BaseModel):
    """Input contract for the scriptwriter."""

    title: str
    angle: str
    category: str
    audience: str | None = None
    duration_target_sec: int = 180
    min_duration_sec: int = 150
    max_duration_sec: int = 210
    facts: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    #: Blocking compliance findings from a rejected draft. When present the
    #: writer is asked to rewrite the script so none of them recur.
    compliance_feedback: list[str] = Field(default_factory=list)


class ScriptwriterAgent(Agent):
    """LLM-backed author of the English master blueprint."""

    name = "scriptwriter"
    input_model = ScriptRequest
    output_model = Blueprint

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def _build_prompt(self, payload: ScriptRequest) -> str:
        lines = [
            "Write the master blueprint for a short-form video.",
            f"Title: {payload.title}",
            f"Angle: {payload.angle}",
            f"Category: {payload.category}",
            f"Target duration (seconds): {payload.duration_target_sec}",
            (
                "Acceptable duration window (seconds): "
                f"{payload.min_duration_sec}-{payload.max_duration_sec}"
            ),
        ]
        if payload.audience:
            lines.append(f"Audience: {payload.audience}")
        if payload.facts:
            lines.append("Facts to weave in:")
            lines.extend(f"- {fact}" for fact in payload.facts)
        if payload.sources:
            lines.append("Sources:")
            lines.extend(f"- {source}" for source in payload.sources)
        if payload.compliance_feedback:
            lines.append(
                "A previous draft was rejected by the compliance gate. "
                "Rewrite the script so that none of these violations recur; "
                "remove or rephrase the flagged wording instead of repeating it:"
            )
            lines.extend(f"- {finding}" for finding in payload.compliance_feedback)
        lines.append(
            "Shot pacing: Keep each scene short (4.0 to 6.0 seconds, target ~5.0s per scene). "
            "Total duration target is ~180 seconds (~3 minutes). "
            "Designate up to 6 key highlight scenes across the video as 'hero' (AI video clips, "
            "totaling ~30s of AI video). "
            "Mark other scenes as 'motion' (dynamic camera pan/zoom stills) so the video has "
            "continuous motion without static images. Avoid long 15+ second scenes."
        )
        lines.append('Set meta.language to "en".')
        return "\n".join(lines)

    def _run(self, payload: ScriptRequest) -> AgentResult:
        prompt = self._build_prompt(payload)
        try:
            raw = self._llm.complete_json(prompt, system=SYSTEM_PROMPT)
        except Exception as exc:  # an LLM/provider failure is a hard fail
            return AgentResult(status="fail", notes=[str(exc)])

        try:
            blueprint = Blueprint.model_validate(raw)
        except ValidationError as exc:
            return AgentResult(status="fail", notes=[f"invalid blueprint: {exc}"])

        budget = TimingBudget(
            min_duration_sec=payload.min_duration_sec,
            target_duration_sec=payload.duration_target_sec,
            max_duration_sec=payload.max_duration_sec,
        )
        issues = validate_blueprint(blueprint, budget)
        return AgentResult(status="ok", data=blueprint, notes=issues)
