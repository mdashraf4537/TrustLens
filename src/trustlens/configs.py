"""Target FAQ assistant configurations: Baseline (v1), Combined Candidate (v2),
and single-variable ablation variants (v2a_depth_only, v2b_prompt_only).

- v1_baseline:     top_k=5 + strict grounding/citation/clarify/abstain prompt
- v2a_depth_only:  top_k=2 + strict prompt  (isolates retrieval-depth impact)
- v2b_prompt_only: top_k=5 + compact prompt (isolates prompt-softening impact)
- v2_candidate:    top_k=2 + compact prompt (combined change)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TargetConfig:
    version: str
    description: str
    top_k: int
    temperature: float
    max_tokens: int
    prompt_version: str
    system_prompt: str

    def to_dict(self) -> dict:
        return asdict(self)


BASELINE_PROMPT = """\
You are an internal GitHub Docs FAQ assistant. You must answer ONLY using the retrieved documentation passages provided below.

Rules:
1. Grounding: Never use outside knowledge or assumptions. Every factual claim must be directly supported by the provided passages.
2. Citations: Cite the exact passage ID in square brackets like [p009] right next to every claim you make. Only cite IDs that appear in the provided passages.
3. Clarify when ambiguous: If the user's question is missing key context and the provided passages describe 2 or more different flows or outcomes depending on that context (for example, write access vs. no write access, Web UI vs. GitHub CLI, ready vs. draft PR, default vs. non-default branch), ask a brief clarifying question first before giving a single prescriptive path.
4. Abstain when unsupported: If the provided passages do NOT contain enough information to answer the question, reply clearly: "I cannot answer this from the provided documentation." Do NOT guess from general GitHub knowledge and do NOT cite irrelevant passages.
5. Keep answers concise, accurate, and directly helpful.
"""

CANDIDATE_PROMPT = """\
You are a helpful GitHub Docs FAQ assistant.
Use the provided documentation snippets to answer the user's question clearly and concisely.
Include passage IDs like [p001] when helpful. Always try to give the user a complete, actionable answer.
"""


TARGET_CONFIGS: dict[str, TargetConfig] = {
    "v1_baseline": TargetConfig(
        version="v1_baseline",
        description="Baseline: top_k=5 BM25 retrieval with strict grounding, [pXXX] citation, clarify, and abstain instructions.",
        top_k=5,
        temperature=0.0,
        max_tokens=450,
        prompt_version="prompt_v1_strict",
        system_prompt=BASELINE_PROMPT,
    ),
    "v2a_depth_only": TargetConfig(
        version="v2a_depth_only",
        description="Ablation (depth-only): cuts retrieval from top_k=5 to top_k=2 while keeping the strict baseline prompt unchanged.",
        top_k=2,
        temperature=0.0,
        max_tokens=450,
        prompt_version="prompt_v1_strict",
        system_prompt=BASELINE_PROMPT,
    ),
    "v2b_prompt_only": TargetConfig(
        version="v2b_prompt_only",
        description="Ablation (prompt-only): keeps top_k=5 retrieval unchanged while switching to the shorter, softer candidate prompt.",
        top_k=5,
        temperature=0.0,
        max_tokens=450,
        prompt_version="prompt_v2_compact",
        system_prompt=CANDIDATE_PROMPT,
    ),
    "v2_candidate": TargetConfig(
        version="v2_candidate",
        description="Candidate (combined): top_k=2 retrieval + shorter prompt without strict clarify/abstain guardrails.",
        top_k=2,
        temperature=0.0,
        max_tokens=450,
        prompt_version="prompt_v2_compact",
        system_prompt=CANDIDATE_PROMPT,
    ),
}

ABLATION_VERSIONS: list[str] = [
    "v1_baseline",
    "v2a_depth_only",
    "v2b_prompt_only",
    "v2_candidate",
]
