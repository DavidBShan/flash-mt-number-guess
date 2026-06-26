"""Multi-turn number-guessing environment (Freesolo SDK).

A small, self-contained agentic task that is NOT in the environment hub. The model
plays a guessing game: a hidden secret integer lives in ``[low, high]``. Each turn
the model emits a guess wrapped in ``<guess>N</guess>``; the environment replies
``"higher"``, ``"lower"``, or ``"correct"``. The episode ends when the model guesses
the secret or exhausts its turn budget.

Authored against ``freesolo.environments.EnvironmentMultiTurn`` so the Flash worker
can drive the turn loop (``start_episode`` -> ``step_episode`` ...) and score the full
transcript (``score_episode``). SFT learns the optimal binary-search trajectory via
``sft_completion``; GRPO refines it against the episode reward.

The secret is carried in each row's ``metadata`` (never shown to the model), so the
environment is deterministic per example while the model only ever sees range +
higher/lower feedback.
"""

from __future__ import annotations

import math
import random
import re

from freesolo.environments import (
    EnvironmentMultiTurn,
    EnvironmentStepResult,
    RewardResult,
)

SYSTEM_PROMPT = (
    "You are playing a number-guessing game. I am thinking of a secret integer "
    "between {low} and {high} (inclusive). Each turn, make one guess. After every "
    "guess I reply with exactly one of: 'higher' (the secret is larger), 'lower' "
    "(the secret is smaller), or 'correct'. You have at most {n} guesses. Use the "
    "feedback to narrow the range efficiently (binary search). Reply with ONLY your "
    "next guess wrapped in tags, like <guess>42</guess>, and nothing else."
)

_GUESS_RE = re.compile(r"<guess>\s*(-?\d+)\s*</guess>", re.IGNORECASE)


def _extract_guess(text: str | None) -> int | None:
    """Parse the model's integer guess: prefer a <guess>N</guess> tag, else last bare int."""
    if not text:
        return None
    m = _GUESS_RE.search(text)
    if m:
        return int(m.group(1))
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


def _bounds(example) -> tuple[int, int, int]:
    """Return (secret, low, high) from the row's hidden metadata."""
    md = getattr(example, "metadata", None) or {}
    low = int(md.get("low", 1))
    high = int(md.get("high", 100))
    secret = int(md.get("secret", (low + high) // 2))
    return secret, low, high


class NumberGuessEnv(EnvironmentMultiTurn):
    def __init__(self, max_turns: int = 10, dataset: list[dict] | None = None):
        self.max_turns = int(max_turns)
        # Flash reads ``env.dataset`` when no [environment.params] dataset_path is given.
        self.dataset = dataset or []

    # --- prompt -------------------------------------------------------------
    def start_episode(self, example, prompt_text):  # noqa: ARG002 (contract text unused)
        _, low, high = _bounds(example)
        return [
            {"role": "system", "content": SYSTEM_PROMPT.format(low=low, high=high, n=self.max_turns)},
            {
                "role": "user",
                "content": (
                    f"I'm thinking of a secret integer between {low} and {high}. "
                    "Make your first guess."
                ),
            },
        ]

    def max_episode_turns(self, example) -> int:  # noqa: ARG002
        return self.max_turns

    # --- turn loop ----------------------------------------------------------
    def step_episode(self, example, messages, assistant_response) -> EnvironmentStepResult:  # noqa: ARG002
        secret, _low, _high = _bounds(example)
        guess = _extract_guess(assistant_response)
        if guess is None:
            return EnvironmentStepResult(
                done=False,
                messages=(
                    {
                        "role": "user",
                        "content": "I couldn't find a guess. Reply with ONLY <guess>N</guess>.",
                    },
                ),
            )
        if guess == secret:
            return EnvironmentStepResult(
                done=True,
                messages=({"role": "user", "content": "correct"},),
                final_response_text=assistant_response,
            )
        reply = "higher" if guess < secret else "lower"
        return EnvironmentStepResult(
            done=False,
            messages=({"role": "user", "content": reply},),
        )

    # --- reward -------------------------------------------------------------
    def score_episode(self, example, episode) -> RewardResult:
        secret, low, high = _bounds(example)
        assistant_msgs = [m for m in episode.messages if m.get("role") == "assistant"]
        guesses = [
            g for g in (_extract_guess(m.get("content", "")) for m in assistant_msgs) if g is not None
        ]
        solved = any(g == secret for g in guesses)
        # how many guesses did it take to solve (or total tries if never solved)
        if solved:
            n_to_solve = next(i for i, g in enumerate(guesses, start=1) if g == secret)
        else:
            n_to_solve = len(guesses)
        # fraction of assistant turns that used the required <guess> format
        if assistant_msgs:
            fmt = sum(1 for m in assistant_msgs if _GUESS_RE.search(m.get("content", "") or "")) / len(
                assistant_msgs
            )
        else:
            fmt = 0.0

        if solved:
            span = high - low + 1
            optimal = max(1, math.ceil(math.log2(span)))  # ~7 for [1,100]
            efficiency = max(0.0, 1.0 - max(0, n_to_solve - optimal) / float(self.max_turns))
            score = 0.8 + 0.2 * efficiency  # 0.8..1.0, best for binary-search-optimal play
        else:
            score = 0.1 * fmt  # small credit for at least using the format

        return RewardResult(
            score=float(score),
            success=bool(solved),
            threshold=1.0,
            metadata={"solved": solved, "num_guesses": n_to_solve, "format": round(fmt, 3)},
        )

    # --- SFT gold trajectory (optimal binary search, interleaved) -----------
    def sft_completion(self, example):
        secret, low, high = _bounds(example)
        msgs: list[dict] = []
        lo, hi = low, high
        for _ in range(self.max_turns):
            g = (lo + hi) // 2
            msgs.append({"role": "assistant", "content": f"<guess>{g}</guess>"})
            if g == secret:
                break  # end on the winning assistant turn (env "correct" is implicit)
            if g < secret:
                msgs.append({"role": "user", "content": "higher"})
                lo = g + 1
            else:
                msgs.append({"role": "user", "content": "lower"})
                hi = g - 1
        return msgs


def _gen_rows(num_examples: int, low: int, high: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for _ in range(num_examples):
        secret = rng.randint(low, high)
        rows.append(
            {
                "input": f"Guess the secret integer between {low} and {high}.",
                "metadata": {"secret": secret, "low": low, "high": high},
            }
        )
    return rows


def load_environment(
    max_turns: int = 10,
    num_examples: int = 256,
    low: int = 1,
    high: int = 100,
    seed: int = 0,
    **kwargs,
) -> NumberGuessEnv:
    """Factory Flash/Freesolo call to build the environment.

    Generates the training dataset in-code (deterministic via ``seed``) so the env is
    fully self-contained — no external dataset file required.
    """
    return NumberGuessEnv(
        max_turns=max_turns,
        dataset=_gen_rows(num_examples, low, high, seed),
    )
