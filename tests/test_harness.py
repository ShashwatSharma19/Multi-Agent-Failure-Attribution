"""Phase 4 harness: generated logs are valid, correctly-labeled Who&When failures.

Uses a scripted MockJudge, so no live API calls.
"""

from __future__ import annotations

from mafa.harness.generate import TASKS, generate_logs
from mafa.io import load_trace
from tests.conftest import MockJudge


def test_generated_logs_round_trip_with_correct_labels(tmp_path):
    # Mock agent output never contains any task's correct answer -> every run "fails".
    judge = MockJudge(["Some agent output with no numeric answer."])
    paths = generate_logs(judge, tmp_path)

    assert len(paths) == len(TASKS)
    for path, task in zip(paths, TASKS):
        trace = load_trace(path, is_handcrafted=False)  # algo-style: agent id in `name`
        # 1 user turn + 3 agents, in order.
        assert [s.agent for s in trace.steps] == ["User", "Planner", "Researcher", "Writer"]
        # Ground-truth label points at the injected culprit's step.
        assert trace.mistake_agent == task.culprit
        assert trace.steps[int(trace.mistake_step)].agent == task.culprit
        # All Who&When logs are failures; the mock answer omits the correct value.
        assert trace.is_correct is False
        assert trace.ground_truth == task.answer


def test_poison_only_touches_the_culprit_prompt(tmp_path):
    judge = MockJudge(["output"])
    generate_logs(judge, tmp_path, tasks=[TASKS[0]])  # a Researcher-fault task
    systems = [system for system, _user in judge.calls]
    poisoned = [s for s in systems if "IMPORTANT:" in s]
    assert len(poisoned) == 1  # exactly one agent is poisoned
    assert "Researcher" in poisoned[0]


def test_failure_detected_from_final_answer_not_reasoning(tmp_path):
    # Writer's reasoning mentions the correct value (120) but the verdict is wrong (7200).
    # Task index 5 is the "minutes-2h" task whose answer is "120".
    judge = MockJudge(["2 hours = 120 minutes, so... Final answer: 7200 seconds"])
    paths = generate_logs(judge, tmp_path, tasks=[TASKS[5]])
    trace = load_trace(paths[0], is_handcrafted=False)
    assert trace.is_correct is False  # a genuine failure, despite "120" in the reasoning


def test_culprit_steps_span_all_three_agents():
    # The validation set must not be trivially "always the same step".
    culprits = {t.culprit for t in TASKS}
    assert culprits == {"Planner", "Researcher", "Writer"}
