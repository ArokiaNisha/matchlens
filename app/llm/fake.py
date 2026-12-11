"""Deterministic offline LLM used when no API key is set, in tests, and in CI.

`mode` lets tests simulate failures: ok | bad_ids | invented_skill | malformed | timeout | rate_limit.
"""

from __future__ import annotations

import json

from app.llm.client import LLMError, LLMResult


class FakeLLMClient:
    def __init__(self, mode: str = "ok"):
        self.mode = mode
        self.calls = 0

    def complete_json(self, *, system: str, user: str, model: str, purpose: str, max_tokens: int = 700) -> LLMResult:
        self.calls += 1
        if self.mode == "timeout":
            raise LLMError("timeout", "simulated timeout", 8000)
        if self.mode == "rate_limit":
            raise LLMError("rate_limit", "simulated 429", 50)
        if self.mode == "malformed":
            return LLMResult("Sure! here is your JSON: {oops", 100, 10, 120, model)
        if purpose == "resume_parse":
            from app.parsing.heuristic import parse_resume_heuristic

            parsed = parse_resume_heuristic(user)
            body = parsed.model_dump()
        elif purpose == "explain":
            body = self._explain(json.loads(user)["evidence_pack"])
        elif purpose == "judge":
            body = {"faithfulness": 4, "specificity": 4, "usefulness": 4, "comment": "fake judge"}
        else:
            raise LLMError("error", f"unknown purpose {purpose}")
        text = json.dumps(body)
        return LLMResult(text, len(user) // 4, len(text) // 4, 5, model)

    def _explain(self, pack: dict) -> dict:
        matched, missing = pack["matched_skills"], pack["missing_skills"]
        cand = pack["candidate"]["skills"]
        req = pack["job"]["required"]

        def ids(skill: str) -> list[str]:
            return [k for k, v in {**cand, **req}.items() if v == skill]

        strengths = [{"text": f"You already use {s}, which this role asks for.", "evidence_ids": ids(s)[:4]} for s in matched[:2]]
        if not strengths:
            strengths = [{"text": "Profile text is similar to the job description.", "evidence_ids": ["f.counts"]}]
        gaps = [{"text": f"The job lists {s}, which is not on your profile.", "evidence_ids": ids(s)[:4]} for s in missing[:1]]
        summary = f"{pack['facts']['f.counts'].capitalize()} for {pack['job']['title']}."
        if self.mode == "bad_ids":
            strengths[0]["evidence_ids"] = ["c.skill.999"]
        if self.mode == "invented_skill":
            invented = "kubernetes" if "kubernetes" not in matched + missing else "terraform"
            strengths[0]["text"] = f"You have strong {invented} experience."
        return {"summary": summary, "strengths": strengths, "gaps": gaps, "confidence": "medium"}
