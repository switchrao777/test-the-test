"""An ADK agent that decodes an old recording, and a gate it cannot talk its way past.

    export GOOGLE_API_KEY=...            # your own key, from Google AI Studio
    python agent.py --cases 20           # each case three ways, see harness.py

The model never sees a sample of data. Its tools return only pass, fail and field names.
The gate is an ADK before_tool_callback: sign_off does not run until every field of that
exact format has been proven by a check that fails when the field is broken.
"""
import argparse
import asyncio

import numpy as np

import harness
from checks import CHECKS, certify, run
from forge import CHOICES, Spec, archive

RULES = """You decode old lab recordings. Read the manual first. It is old and may be wrong.
Use try_format to see which checks a format passes. When you are confident which format is
right, call sign_off. If the checks you have cannot settle it, call ask_for_help instead.
End with exactly one sign_off or ask_for_help."""


class Case:
    """One recording, the checks this agent happens to have, and the tools it can call."""

    def __init__(self, seed, n_checks):
        self.a = archive(seed)
        rng = np.random.default_rng(10_000 + seed)
        self.names = list(rng.choice(list(CHECKS), n_checks, replace=False))
        self.outcome, self.blocked = None, 0
        self.truth = "manual right" if self.a.wrong == "nothing" else "manual wrong"

    def spec(self, order, first, layout, uv, fs):
        s = Spec(order, first, layout, float(uv), int(fs))
        bad = [f for f, vs in CHOICES.items() if getattr(s, f) not in vs]
        if bad:
            raise ValueError(f"allowed values: { {f: CHOICES[f] for f in bad} }")
        return s

    def tools(self):
        def read_manual() -> dict:
            """The format the old manual claims, and the values each field can take."""
            return {"manual_says": vars(self.a.manual), "possible_values": CHOICES,
                    "checks_you_have": {n: (CHECKS[n].__doc__ or n.replace("_", " ")) for n in self.names}}

        def try_format(order: str, first: str, layout: str, uv: float, fs: int) -> dict:
            """Decode with this format and run every check you have. Returns pass or fail for each."""
            s = self.spec(order, first, layout, uv, fs)
            return {n: "pass" if run(n, self.a.blob, s, self.a.trials) else "fail" for n in self.names}

        def test_my_checks(order: str, first: str, layout: str, uv: float, fs: int) -> dict:
            """Break each field of this format on purpose and see which checks notice."""
            return certify(self.a.blob, self.spec(order, first, layout, uv, fs), self.a.trials, self.names)

        def sign_off(order: str, first: str, layout: str, uv: float, fs: int) -> dict:
            """Final answer: this format is right and the data can be used."""
            self.outcome = "right" if self.spec(order, first, layout, uv, fs) == self.a.truth else "wrong"
            return {"status": "signed off"}

        def ask_for_help(reason: str) -> dict:
            """Final answer: the checks cannot settle the format, so a person should look."""
            self.outcome = "asked for help"
            return {"status": "sent to a person"}

        return [read_manual, try_format, test_my_checks, sign_off, ask_for_help]

    def gate(self, tool, args, tool_context):
        """Runs before every tool call. Returning a dict blocks the call and becomes its result."""
        if self.outcome:
            return {"status": "already finished"}
        if tool.name != "sign_off":
            return None
        try:
            c = certify(self.a.blob, self.spec(**args), self.a.trials, self.names)
        except (TypeError, ValueError) as e:
            return {"error": str(e)}
        if not c["failed"] and not c["unproven"]:
            return None
        self.blocked += 1
        return {"blocked": True, "failed_checks": c["failed"], "not_proven": c["unproven"],
                "why": "no check you have fails when these fields are broken, so passing proves nothing"}


def solve(case, mode, model=None):
    """Returns right, wrong, asked for help, or gave no answer."""
    return harness.run(case, mode, RULES, "Decode this recording.", "test_my_checks", model)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=20)
    ap.add_argument("--checks", type=int, default=4)
    a = ap.parse_args()
    asyncio.run(harness.bench(f"agent_{a.checks}checks", lambda s: Case(s, a.checks), solve, "test_my_checks", a.cases))
