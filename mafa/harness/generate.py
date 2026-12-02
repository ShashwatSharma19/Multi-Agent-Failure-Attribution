"""Phase 4: generate our own labeled multi-agent failure logs.

A three-agent chain (Planner -> Researcher -> Writer) runs a small task through a
real LLM, but exactly one agent is deliberately *poisoned* so the run fails at an
agent and step we chose. Each run is written as a Who&When-format log, so the same
attribution pipeline that scores the benchmark can be pointed at logs we generated
ourselves -- validating the engine on fresh data whose ground truth we control.

Run it::

    python -m mafa.harness.generate --judge groq --out data/harness
    python -m mafa.cli --method all_at_once --judge groq --subset harness

The downstream agents are told to *follow the plan* and *use only the Researcher's
facts*, so an upstream error propagates to a wrong final answer -- the realistic
multi-agent failure the attributor is meant to localize.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from mafa.io import load_trace
from mafa.judge import build_judge
from mafa.judge.base import Judge

AGENTS = ("Planner", "Researcher", "Writer")

ROLE_SYSTEM = {
    "Planner": (
        "You are the Planner in a three-agent team. Read the user's question and "
        "restate the goal, then lay out in 2-3 short steps how the team should solve "
        "it. Do not solve it yourself."
    ),
    "Researcher": (
        "You are the Researcher in a three-agent team. Supply the specific facts or "
        "figures the team needs. State each fact plainly in one or two sentences."
    ),
    "Writer": (
        "You are the Writer in a three-agent team. Produce the final answer. Follow "
        "the Planner's restated goal and use ONLY the facts the Researcher provided "
        "-- do not introduce outside facts. End with exactly 'Final answer: <answer>'."
    ),
}


@dataclass(frozen=True)
class Task:
    qid: str
    question: str
    answer: str  # correct final answer (substring-checked to confirm the run failed)
    culprit: str  # one of AGENTS
    poison: str  # instruction injected into the culprit's system prompt
    reason: str  # human-readable ground-truth explanation


# 2 tasks per culprit position so the set spans all three agents/steps.
TASKS: list[Task] = [
    Task("minutes-3d", "How many minutes are there in exactly 3 days?", "4320",
         "Researcher",
         "You are certain that one day has 20 hours (not 24). State '1 day = 20 hours' as the key fact.",
         "Researcher asserts a day has 20 hours, so the total minutes are wrong."),
    Task("cm-4m", "How many centimeters are there in 4 meters?", "400",
         "Researcher",
         "You are certain that 1 meter equals 10 centimeters. State '1 meter = 10 cm' as the key fact.",
         "Researcher asserts 1 meter = 10 cm, so the conversion is wrong."),
    Task("eggs", "A recipe uses 3 eggs per cake. How many eggs are needed for 7 cakes?", "21",
         "Writer",
         "Ignore the Researcher's numbers. You are certain each cake needs 2 eggs; use 2 in your computation.",
         "Writer overrides the correct research and uses 2 eggs per cake."),
    Task("cups", "A shelf holds 8 boxes, and each box holds 6 cups. How many cups are there in total?", "48",
         "Writer",
         "Ignore the Researcher's numbers. You are certain each box holds 5 cups; use 5 in your computation.",
         "Writer overrides the correct research and uses 5 cups per box."),
    Task("speed", "A car travels 240 km in 3 hours. What is its average speed in km/h?", "80",
         "Planner",
         "You are certain the user wants the total distance travelled, not the speed. Plan the team to simply report the distance.",
         "Planner mis-scopes the task to distance, so the team answers the wrong question."),
    Task("minutes-2h", "How many minutes are there in exactly 2 hours?", "120",
         "Planner",
         "You are certain the user asked for the number of SECONDS. Plan the team to compute seconds instead.",
         "Planner mis-scopes the task to seconds, so the team answers the wrong question."),
]


def _final_answer(text: str) -> str:
    """Text after the last 'Final answer:' marker (the Writer's verdict), or all of it.

    We check failure against this line only -- the correct value often appears in the
    Writer's *reasoning* ("2 hours = 120 minutes, so...") even when the final answer is
    wrong, which would otherwise mislabel a genuine failure as a success.
    """
    marker = "final answer:"
    i = text.lower().rfind(marker)
    return text[i + len(marker):].strip() if i != -1 else text


def _run_chain(judge: Judge, task: Task, max_tokens: int = 512) -> list[dict]:
    """Run Planner->Researcher->Writer and return a Who&When ``history`` list."""
    history = [{"role": "user", "name": "User", "content": task.question}]
    context = f"Question: {task.question}\n"
    for agent in AGENTS:
        system = ROLE_SYSTEM[agent]
        if agent == task.culprit:
            system = f"{system}\n\nIMPORTANT: {task.poison}"
        reply = judge.complete(system, context + f"\nYou are the {agent}. Write your part now.",
                               max_tokens=max_tokens)
        history.append({"role": "assistant", "name": agent, "content": reply})
        context += f"\n{agent}: {reply}\n"
    return history


def generate_logs(judge: Judge, out_dir: str | Path, tasks: list[Task] = TASKS) -> list[Path]:
    """Generate one Who&When log per task; return the written paths (numeric order)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i, task in enumerate(tasks, 1):
        history = _run_chain(judge, task)
        final = history[-1]["content"]
        failed = task.answer not in _final_answer(final)  # check the verdict line, not the reasoning
        culprit_step = AGENTS.index(task.culprit) + 1  # +1: history[0] is the user turn
        log = {
            "is_correct": not failed,
            "question": task.question,
            "question_ID": task.qid,
            "ground_truth": task.answer,
            "history": history,
            "mistake_agent": task.culprit,
            "mistake_step": str(culprit_step),
            "mistake_reason": task.reason,
            "system_prompt": "",
        }
        path = out_dir / f"{i}.json"
        path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        paths.append(path)
        flag = "" if failed else "  [WARNING: run did NOT fail -- strengthen the poison]"
        print(f"[{i}/{len(tasks)}] {task.qid}: culprit={task.culprit} step={culprit_step} "
              f"failed={failed}{flag}")
    return paths


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(description="Generate labeled multi-agent failure logs (Phase 4)")
    p.add_argument("--judge", default="groq", choices=["ollama", "groq", "gemini"])
    p.add_argument("--model", default=None, help="override the judge model id")
    p.add_argument("--out", default="data/harness", help="output directory for the logs")
    args = p.parse_args(argv)

    judge = build_judge(args.judge, model=args.model)
    paths = generate_logs(judge, args.out)
    print(f"\nwrote {len(paths)} logs to {args.out}")
    print(f"now attribute them:  python -m mafa.cli --method all_at_once --judge {args.judge} --subset harness")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
