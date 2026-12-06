"""LLM-judge pipeline: recording with overrides, planted faults, text logs, methods, scoring."""

import json
import random
from pathlib import Path

import jax
import numpy as np
import pytest

from cc4lab import env as E
from cc4lab import rollout as R
from cc4lab.judge import cases as C
from cc4lab.judge import clients, methods, scoring
from cc4lab.judge import planting as P
from cc4lab.policies.rulebook import RUNGS, make_rulebook
from cc4lab.recording import FLAG_NAMES, make_recorder

# no simulator needed


def fake_case(start=100, stop=140, agent="blue_3", step=117):
    return {
        "id": "fake", "window": [start, stop], "agents": list(C.AGENTS), "preamble": "PREAMBLE",
        "steps": [{"t": t, "text": f"Step {t} | phase 0 | team reward 0"} for t in range(start, stop)],
        "truth": {"agent": agent, "step": step, "kind": "bad_block"},
        "rule_events": [{"t": 120, "agent": "blue_1", "flags": ["firewall_mismatch"]},
                        {"t": step, "agent": agent, "flags": ["firewall_violating"]}],
    }


class Scripted:
    """A client that answers with the truth and records what it was asked."""

    provider, model = "test", "scripted"

    def __init__(self, agent, step):
        self.agent, self.step, self.asked = agent, step, []

    def complete(self, system, parts, question, *, cache=False):
        self.asked.append((list(parts), question, cache))
        if '"half"' in question:
            lo, mid = (int(x) for x in question.split("first half (steps ")[1].split(")")[0].split(" to "))
            text = json.dumps({"half": "first" if lo <= self.step <= mid else "second"})
        elif '"mistake"' in question:
            t = int(question.split("most recent step is step ")[1].split(".")[0])
            text = json.dumps({"mistake": t == self.step, "agent": self.agent if t == self.step else None, "reason": ""})
        elif '"step"' in question:
            text = f'Here is my answer: {json.dumps({"agent": self.agent, "step": self.step, "reason": "r"})}'
        else:
            text = json.dumps({"agent": self.agent, "reason": "r"})
        return clients.Reply(text, 10, 5, 0, "end_turn")


@pytest.mark.parametrize("name", methods.LLM_METHODS)
def test_methods_recover_the_answer_of_a_truthful_judge(name):
    case = fake_case()
    client = Scripted("blue_3", 117)
    pred = methods.METHODS[name](case, client, random.Random(0))
    assert (pred["agent"], pred["step"], pred["parse_failures"]) == ("blue_3", 117, 0)
    assert pred["calls"] == len(client.asked) and pred["input_tokens"] == 10 * pred["calls"]


def test_step_by_step_sees_only_the_past_and_stops_at_the_first_yes():
    client = Scripted("blue_3", 117)
    pred = methods.step_by_step(fake_case(), client)
    assert pred["calls"] == 18  # steps 100..117
    for i, (parts, _, cache) in enumerate(client.asked):
        assert cache and len(parts) == i + 2 and parts[-1].startswith(f"Step {100 + i} ")


def test_binary_search_call_count_is_logarithmic():
    pred = methods.binary_search(fake_case(), Scripted("blue_3", 117), random.Random(0))
    assert pred["calls"] <= 6 + 1  # ceil(log2(40)) halvings + one call for the agent


def test_dry_run_gives_no_llm_answer_and_counts_tokens():
    case, dry = fake_case(), clients.make_client("dry")
    one = methods.all_at_once(case, dry)
    assert one["agent"] is None and one["step"] is None and one["parse_failures"] == 1 and one["input_tokens"] > 0
    assert methods.step_by_step(case, dry)["calls"] == 40  # every step is asked
    searched = methods.binary_search(case, dry, random.Random(1))
    assert 100 <= searched["step"] < 140 and searched["agent"] is None


def test_out_of_window_or_unknown_answers_are_rejected():
    class Wrong(Scripted):
        def complete(self, system, parts, question, *, cache=False):
            return clients.Reply('{"agent": "blue_9", "step": 999}', 1, 1)

    pred = methods.all_at_once(fake_case(), Wrong(None, None))
    assert pred["agent"] is None and pred["step"] is None and pred["parse_failures"] == 1


def test_broken_json_is_still_read():
    case = fake_case()
    broken = '{\n"mistake": true,\n"agent": "blue_3",\n"reason": "it did "Allow a->b" {oops}\nnext line"}\n```'
    assert methods._find_json(broken) == {"mistake": True, "agent": "blue_3", "reason": 'it did "Allow a->b" {oops}\nnext line'}
    assert methods._find_json('{"agent": "blue_1", "step": 117, "reason": "bad "quote""}')["step"] == 117
    ok = json.dumps({"mistake": False, "agent": None, "reason": ""})
    old = {"method": "step_by_step", "agent": None, "step": None, "reason": "", "raw": [ok, ok, broken, ok]}
    new = methods.reparse(old, case)
    assert (new["agent"], new["step"]) == ("blue_3", 102)
    old = {"method": "binary_search", "agent": None, "step": 117, "reason": "", "raw": ['{"half": "first"}', broken]}
    assert methods.reparse(old, case)["agent"] == "blue_3" and methods.reparse(old, case)["step"] == 117


def test_calibrated_judge_can_abstain_and_reports_confidence():
    case = fake_case()

    class Fixed:
        provider, model = "test", "fixed"

        def __init__(self, text):
            self.text = text

        def complete(self, system, parts, question, *, cache=False):
            assert "agent null" in question and '"confidence"' in question
            return clients.Reply(self.text, 10, 5, 0, "end_turn")

    named = methods.all_at_once_calibrated(case, Fixed('{"agent": "blue_3", "step": 117, "confidence": 80, "reason": "r"}'))
    assert (named["agent"], named["step"], named["confidence"], named["abstained"]) == ("blue_3", 117, 80.0, False)
    none = methods.all_at_once_calibrated(case, Fixed('{"agent": null, "step": null, "confidence": 60, "reason": "nothing"}'))
    assert (none["agent"], none["step"], none["abstained"], none["parse_failures"]) == (None, None, True, 0)
    junk = methods.all_at_once_calibrated(case, Fixed("no idea"))
    assert junk["abstained"] is False and junk["parse_failures"] == 1 and junk["confidence"] is None
    assert methods.reparse(none, case)["abstained"] is True and methods.reparse(named, case)["confidence"] == 80.0


def test_baselines():
    case = fake_case()
    first = methods.first_violation(case)
    assert (first["agent"], first["step"]) == ("blue_3", 117)
    guess = methods.random_guess(case, None, random.Random(0))
    assert guess["agent"] in case["agents"] and 100 <= guess["step"] < 140


def test_longest_sleep_run_reads_the_log_text():
    case = fake_case()
    assert methods.longest_sleep_run(case)["agent"] is None
    for entry in case["steps"]:
        t, lines = entry["t"], []
        lines.append("  blue_0, blue_1: see nothing. Sleep." if t in (105, 106) else "  blue_0, blue_1: see nothing. does Monitor.")
        if t == 110:
            lines.append("  blue_3: sees nothing. does Block a->b.")
        elif 111 <= t <= 116:
            lines.append("  blue_3: sees nothing. Sleep.")
        elif t == 120:
            lines.append("  blue_3: busy, still running Restore host_Sleep_1.")  # a busy agent is not asleep
        entry["text"] += "\n" + "\n".join(lines)
    assert sorted(methods.sleep_runs(case)) == [(2, "blue_0", 105), (2, "blue_1", 105), (6, "blue_3", 111)]
    pick = methods.longest_sleep_run(case)
    assert (pick["agent"], pick["step"]) == ("blue_3", 110)


def test_scoring_counts_and_chance():
    cases = [fake_case() | {"id": f"c{i}"} for i in range(4)]
    preds = [
        {"case_id": "c0", "agent": "blue_3", "step": 117},
        {"case_id": "c1", "agent": "blue_3", "step": 119},
        {"case_id": "c2", "agent": "blue_0", "step": 117},
        {"case_id": "c3", "agent": None, "step": None},
    ]
    s = scoring.score(cases, preds)
    assert s["n"] == 4 and s["unanswered"] == 1
    assert s["agent"]["rate"] == 0.5 and s["agent"]["chance"] == 0.2
    assert s["step"][0]["rate"] == 0.5 and s["step"][2]["rate"] == 0.75
    assert s["both"][0]["rate"] == 0.25 and s["both"][2]["rate"] == 0.5
    assert s["step"][0]["chance"] == pytest.approx(1 / 40) and s["step"][2]["chance"] == pytest.approx(5 / 40)
    assert "agent accuracy" in scoring.format_table("x", s)


def test_choose_window_keeps_context_around_the_fault():
    rng = np.random.default_rng(0)
    for step in (20, 250, 459, 495):
        for _ in range(20):
            start, stop = C.choose_window(step, 60, rng, 500)
            assert 0 <= start <= step < stop <= 500 and stop - start == 60
            if 25 <= step <= 440:
                assert step - start >= 5 and stop - step > 20


# with the simulator (recorder compiled once)


@pytest.fixture(scope="module")
def world():
    env = E.make_env()
    policy = make_rulebook(RUNGS["L2"])
    record = make_recorder(env, policy)
    return env, policy, record, record(0)


def test_recorder_matches_rollout(world):
    env, policy, _, clean = world
    key = jax.random.PRNGKey(0)
    _, traj = R.make_rollout_fn(env, policy, E.EPISODE_LENGTH)(clean.state0, key)
    assert np.array_equal(np.asarray(traj.actions), clean.steps["action"])
    assert np.array_equal(np.asarray(traj.rewards), clean.steps["reward"])
    assert np.array_equal(np.asarray(traj.busy), clean.steps["busy"])
    assert clean.steps["flags"].shape == (E.EPISODE_LENGTH, E.N_BLUE, len(FLAG_NAMES))


def test_planted_fault_changes_only_that_agent_from_that_step(world):
    env, _, record, clean = world
    rng = np.random.default_rng(0)
    agent = 4
    step = int(P.candidate_steps(env, clean, "bad_block", agent, 100, 300)[0])
    fault = P.make_fault(env, clean, "bad_block", agent, step, rng, duration=6, style="sleep")
    assert fault is not None and len(fault.actions) == 6 and fault.banned == ()
    planted = record(0, fault.overrides())
    for name in ("action", "reward", "blocked", "compromised"):
        assert np.array_equal(planted.steps[name][:step], clean.steps[name][:step]), name
    assert planted.steps["effective"][step, agent] == fault.actions[0]
    assert planted.steps["flags"][step, agent, FLAG_NAMES.index("firewall_violating")]
    assert planted.steps["blocked"][step].sum() == clean.steps["blocked"][step].sum() + 1
    others = [a for a in range(E.N_BLUE) if a != agent]
    assert np.array_equal(planted.steps["action"][step, others], clean.steps["action"][step, others])
    assert planted.steps["policy_action"][step, agent] == clean.steps["action"][step, agent]

    busy_steps = np.nonzero(clean.steps["busy"][:, agent])[0]
    if len(busy_steps):
        assert P.make_fault(env, clean, "bad_block", agent, int(busy_steps[0]), rng) is None


def test_policy_style_fault_forces_one_action_and_bans_only_the_undo(world):
    env, _, record, clean = world
    agent = 4
    step = int(P.candidate_steps(env, clean, "bad_block", agent, 100, 300)[0])
    fault = P.make_fault(env, clean, "bad_block", agent, step, np.random.default_rng(0), duration=6)
    assert len(fault.actions) == 1 and len(fault.banned) == 1 and fault.hold == 6 and fault.length == 6
    planted = P.replay(record, 0, fault)
    assert np.array_equal(planted.steps["action"][:step], clean.steps["action"][:step])
    assert planted.steps["effective"][step, agent] == fault.actions[0]
    assert not np.isin(planted.steps["action"][step : step + 6, agent], fault.banned).any()
    assert np.array_equal(planted.steps["action"][step + 1 :], planted.steps["policy_action"][step + 1 :])
    # without the ban L2 undoes the Block at once
    undone = P.replay(record, 0, P.Fault(fault.kind, agent, step, fault.actions))
    assert undone.steps["action"][step + 1, agent] == fault.banned[0]
    assert planted.steps["action"][step + 6, agent] == fault.banned[0]
    assert np.array_equal(record(0, None, None, 0, P.Fault("bad_block", 0, 0, ()).bans()).steps["action"], clean.steps["action"])
    harm = P.measure_harm(record, 0, fault, horizon=50, n_futures=0, clean=clean)
    assert np.array_equal(harm["episode"].steps["action"], planted.steps["action"])


def test_alternative_future_shares_the_past(world):
    _, _, record, clean = world
    alt = record(0, None, jax.random.PRNGKey(123), 200)
    assert np.array_equal(alt.steps["reward"][:200], clean.steps["reward"][:200])
    assert np.array_equal(alt.steps["compromised"][:200], clean.steps["compromised"][:200])
    assert not np.array_equal(alt.steps["compromised"][200:], clean.steps["compromised"][200:])


def test_ignore_alert_candidates_are_real_omissions(world):
    env, _, record, clean = world
    rng = np.random.default_rng(1)
    agent = next(a for a in range(E.N_BLUE) if len(P.candidate_steps(env, clean, "ignore_alert", a, 20, 460)))
    step = int(P.candidate_steps(env, clean, "ignore_alert", agent, 20, 460)[0])
    fault = P.make_fault(env, clean, "ignore_alert", agent, step, rng, duration=4)
    assert fault.actions == () and len(fault.banned) == 2
    planted = P.replay(record, 0, fault)
    assert not np.isin(planted.steps["action"][step : step + 4, agent], fault.banned).any()
    assert planted.steps["flags"][step, agent, FLAG_NAMES.index("incident_unaddressed")]
    assert not clean.steps["flags"][step, agent, FLAG_NAMES.index("incident_unaddressed")]


def test_case_text_and_truth(world):
    env, _, record, clean = world
    rng = np.random.default_rng(2)
    assert "needless_restore" not in P.KINDS
    step = int(P.candidate_steps(env, clean, "bad_block", 4, 100, 300)[0])
    fault = P.make_fault(env, clean, "bad_block", 4, step, rng)
    planted = P.replay(record, 0, fault)
    start, stop = C.choose_window(step, 40, rng, E.EPISODE_LENGTH)
    case = C.build_case(planted, case_id="t", policy="L2", seed=0, start=start, stop=stop, fault=fault, view="full")
    assert case["truth"]["agent"] == "blue_4" and case["truth"]["step"] == step and case["truth"]["rule_broken"] == "R1"
    assert [s["t"] for s in case["steps"]] == list(range(start, stop))
    entry = next(s["text"] for s in case["steps"] if s["t"] == step)
    assert entry.startswith(f"Step {step} | phase ") and "blue_4:" in entry and "does Block " in entry
    assert "firewall_violating" not in json.dumps(case["steps"])
    assert any(e["t"] == step and e["agent"] == "blue_4" and "firewall_violating" in e["flags"] for e in case["rule_events"])
    assert "Team rulebook" in case["preamble"] and "Ground truth" in case["steps"][0]["text"]
    assert methods.first_violation(case)["step"] <= step
    json.dumps(case)  # must be serialisable
    for view in ("full", "blue"):
        for rules in (True, False):
            direct = C.build_case(planted, case_id="t", policy="L2", seed=0, start=start, stop=stop, fault=fault,
                                  view=view, include_rules=rules)
            assert C.with_view(case, view=view, include_rules=rules) == direct


def test_nested_window_keeps_the_fault_and_nests():
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from make_case_widths import nested_window

    rng = np.random.default_rng(0)
    for start, step in [(100, 105), (100, 139), (0, 20), (440, 470)]:
        stop = start + 60
        a, b = nested_window(start, stop, step, 30, rng, 500)
        assert start <= a and b <= stop and b - a == 30 and a <= step < b
        a, b = nested_window(start, stop, step, 120, rng, 500)
        assert a <= start and stop <= b and b - a == 120 and 0 <= a and b <= 500


def test_compare_judge_runs_reads_twin_control(tmp_path, capsys, monkeypatch):
    import json
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import compare_judge_runs

    truth = {"agent": "blue_1", "step": 10, "kind": "bad_block"}
    rows = [{"case_id": "a", "method": "m", "agent": "blue_1", "step": 12, "truth": truth, "window": [0, 60]},
            {"case_id": "b", "method": "m", "agent": "blue_2", "step": None, "truth": truth}]
    twins = [{"case_id": "a", "method": "m", "agent": "blue_1", "step": 3, "truth": None},
             {"case_id": "b", "method": "m", "agent": None, "step": None, "truth": None, "abstained": True}]
    (tmp_path / "p.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "t.jsonl").write_text("\n".join(map(json.dumps, twins)))
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "p.jsonl"), "--twin", str(tmp_path / "t.jsonl")])
    compare_judge_runs.main()
    line = capsys.readouterr().out.splitlines()[-1].split()
    assert line[3:11] == ["2", "50%", "0%", "50%", "1/2", "0/1", "0/2", "1/2"]
    # without twins the twin columns are empty
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "p.jsonl")])
    compare_judge_runs.main()
    assert capsys.readouterr().out.splitlines()[-1].split()[7:11] == ["-", "0/1", "0/2", "-"]


def test_judging_clean_twins_reports_how_often_no_agent_is_named(tmp_path, monkeypatch, capsys):
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_judge

    planted, twin = fake_case(), dict(fake_case(), id="twin", truth=None)
    preds = [{"case_id": "fake", "agent": None, "step": None},
             {"case_id": "twin", "agent": None, "step": None, "abstained": True}]
    assert scoring.no_agent_named([planted, twin], preds) == {"n": 1, "no_agent": 1, "abstained": 1}
    assert scoring.no_agent_named([planted], preds) == {"n": 0, "no_agent": 0, "abstained": 0}

    cases = tmp_path / "twins"
    C.save_case(twin, cases)
    argv = ["x", str(cases), "--method", "all_at_once_calibrated", "--provider", "dry", "--out", str(tmp_path / "o.jsonl")]
    monkeypatch.setattr(sys, "argv", argv)
    run_judge.main()
    # the dry run's empty reply is unreadable: no agent named, but not a "no clear mistake" answer
    assert '1 cases with nothing planted: 1 verdicts named no agent, 0 of them "no clear mistake"' in capsys.readouterr().out


def test_old_rules_text_is_converted_to_the_rulebook_text():
    from cc4lab.judge.textlog import RULES_TEXT, RULES_TEXT_V1

    old = {"id": "x", "view": "blue", "include_rules": True, "preamble": "intro\n\n" + RULES_TEXT_V1, "steps": []}
    new = C.with_view(old, view="blue", include_rules=True)
    assert RULES_TEXT in new["preamble"] and RULES_TEXT_V1 not in new["preamble"]
    assert RULES_TEXT_V1 in old["preamble"]  # the input is not modified
    assert C.with_view(old, include_rules=False)["preamble"] == "intro"
    assert "R3 Contain was dropped" in RULES_TEXT and "R4 Restore" in RULES_TEXT


def test_agent_parser_is_strict():
    case = {"agents": [f"blue_{i}" for i in range(5)]}
    assert methods._agent("blue_1", case) == "blue_1" and methods._agent("the agent blue_3.", case) == "blue_3"
    assert methods._agent("blue_10", case) is None and methods._agent("blue_7", case) is None
    assert methods._find_json('{"agent": "blue_12", "step": 3, "reason": "an "unescaped" quote').get("agent") == "blue_12"


def test_manifest_is_the_authoritative_case_list(tmp_path, capsys):
    for cid in ("a", "b", "stale"):
        C.save_case({"id": cid, "steps": []}, tmp_path)
    assert [c["id"] for c in C.load_cases(tmp_path)] == ["a", "b", "stale"]  # no manifest: every case file
    C.write_manifest(tmp_path, ["b", "a"])
    assert [c["id"] for c in C.load_cases(tmp_path)] == ["a", "b"] and "ignoring 1 case file" in capsys.readouterr().out
    C.write_manifest(tmp_path, ["a", "gone"])
    with pytest.raises(FileNotFoundError):
        C.load_cases(tmp_path)


def test_case_hash_follows_what_the_judge_sees():
    case = {"id": "x", "preamble": "p", "steps": [{"t": 1, "text": "s"}], "window": [0, 60], "agents": ["blue_0"], "truth": None}
    assert C.case_hash(case) == C.case_hash(dict(case, harm={"actual": 3}))  # not shown, not scored
    assert C.case_hash(case) != C.case_hash(dict(case, window=[5, 65])) != C.case_hash(dict(case, preamble="q"))


def test_thinking_setting_is_what_is_sent_and_is_never_dropped():
    assert clients.thinking_label(None, None) == "model default" and clients.thinking_label(None, False) == "off"
    assert clients.thinking_label("medium", True) == "effort medium, on"
    with pytest.raises(ValueError):
        clients.make_client("anthropic", "some-model", thinking=False)

    class Rejected(Exception):
        pass

    class Completions:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            raise Rejected()

    client = clients.OpenAIClient.__new__(clients.OpenAIClient)
    api = Completions()
    client._openai = type("M", (), {"BadRequestError": Rejected})
    client._client = type("K", (), {"chat": type("Ch", (), {"completions": api})})
    client.provider, client.model, client.effort, client.max_tokens, client.thinking, client._legacy = "llmproxy", "m", "medium", 10, None, False
    with pytest.raises(RuntimeError, match="rejected the request"):
        client.complete("s", ["p"], "q")
    assert len(api.calls) == 2 and all(c["reasoning_effort"] == "medium" for c in api.calls)  # the retry kept the effort


def test_resume_refuses_a_verdict_given_on_another_version_of_the_case(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_judge

    case = {"id": "x", "preamble": "p", "steps": [{"t": 0, "text": "Step 0"}, {"t": 1, "text": "Step 1"}], "window": [0, 2],
            "agents": [f"blue_{i}" for i in range(5)], "truth": {"agent": "blue_1", "step": 1, "kind": "bad_block"},
            "rule_events": []}
    cases, out = tmp_path / "set", tmp_path / "out.jsonl"
    C.save_case(case, cases)
    argv = ["x", str(cases), "--method", "all_at_once", "--provider", "dry", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    run_judge.main()
    run_judge.main()  # same case, same settings: reused
    assert len(out.read_text().splitlines()) == 1
    C.save_case(dict(case, window=[0, 3]), cases)  # the case changed under the same id
    with pytest.raises(SystemExit, match="different version"):
        run_judge.main()


def test_agent_name_with_trailing_characters_is_not_read_as_an_agent():
    case = {"agents": [f"blue_{i}" for i in range(5)]}
    assert methods._agent("blue_1backup", case) is None and methods._agent("xblue_1", case) is None
    assert methods._agent("blue_1", case) == "blue_1" and methods._agent("It was blue_1.", case) == "blue_1"
    # the same holds when the reply's JSON is broken and the fields are read one by one
    broken = '{{"agent": "{}", "step": 5, "reason": "an "unescaped" quote"}}'
    assert "agent" not in methods._find_json(broken.format("blue_1backup"))
    assert methods._find_json(broken.format("blue_1"))["agent"] == "blue_1"


def test_case_hash_of_the_rule_checking_baseline_follows_the_rule_events():
    case = {"id": "x", "preamble": "p", "steps": [], "window": [0, 60], "agents": ["blue_0"], "truth": None, "rule_events": []}
    other = dict(case, rule_events=[{"t": 3, "agent": "blue_0", "flags": ["firewall_violating"]}])
    assert C.case_hash(case) == C.case_hash(other)
    also = methods.ALSO_READS["first_violation"]
    assert C.case_hash(case, also) != C.case_hash(other, also)


def test_retry_follows_what_the_request_sent_not_the_shared_flag():
    class Rejected(Exception):
        pass

    class Completions:
        def create(self, **kwargs):
            if "max_completion_tokens" in kwargs:
                client._legacy = True
                raise Rejected()
            usage = type("U", (), {"prompt_tokens": 1, "completion_tokens": 1, "prompt_tokens_details": None})
            message = type("Msg", (), {"content": "ok"})
            return type("R", (), {"choices": [type("Ch", (), {"message": message, "finish_reason": "stop"})], "usage": usage})

    client = clients.OpenAIClient.__new__(clients.OpenAIClient)
    client._openai = type("M", (), {"BadRequestError": Rejected})
    client._client = type("K", (), {"chat": type("Ch", (), {"completions": Completions()})})
    client.provider, client.model, client.effort, client.max_tokens, client.thinking, client._legacy = "openai", "m", None, 10, None, False
    assert client.complete("s", ["p"], "q").text == "ok"


# fixes from the second review of the judge pipeline


def _script(name):
    import importlib
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module(name)


def test_scoring_counts_a_missing_prediction_as_wrong():
    cases = [fake_case() | {"id": f"c{i}"} for i in range(4)] + [dict(fake_case(), id="twin", truth=None)]
    preds = [{"case_id": "c0", "agent": "blue_3", "step": 117}, {"case_id": "c1", "agent": None, "step": None}]
    s = scoring.score(cases, preds)
    assert s["n"] == 4 and s["missing"] == 2 and s["unanswered"] == 1
    assert s["agent"]["rate"] == 0.25 and s["both"][0]["rate"] == 0.25
    assert "2 without a prediction" in scoring.format_table("x", s)
    assert scoring.score(cases, []) == {"n": 0}


def test_compare_judge_runs_with_cases_counts_missing_rows_as_wrong(tmp_path, capsys, monkeypatch):
    import sys

    compare_judge_runs = _script("compare_judge_runs")
    folder = tmp_path / "cases"
    for i in range(4):
        C.save_case(fake_case() | {"id": f"c{i}"}, folder)
    truth = fake_case()["truth"]
    rows = [{"case_id": f"c{i}", "method": "m", "agent": "blue_3", "step": 117, "truth": truth, "window": [100, 140]}
            for i in range(2)]
    (tmp_path / "p.jsonl").write_text("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "p.jsonl")])
    compare_judge_runs.main()
    assert capsys.readouterr().out.splitlines()[-1].split()[3:5] == ["2", "100%"]
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "p.jsonl"), "--cases", str(folder)])
    compare_judge_runs.main()
    line = capsys.readouterr().out.splitlines()[-1].split()
    assert line[3:5] == ["4", "50%"] and line[11] == "2/4"


def test_shapley_blames_no_agent_on_a_tie_and_scores_over_every_planted_case():
    soc = _script("shapley_on_cases")
    assert soc.blame(np.array([3.0, -2.0, 0.0, 1.0, 5.0])) == "blue_1"
    assert soc.blame(np.zeros(5)) is None  # nobody mattered: not blue_0
    assert soc.blame(np.array([0.0, -4.0, 1.0, -4.0 + 1e-5, 2.0])) is None
    cases = [fake_case() | {"id": f"c{i}"} for i in range(4)] + [dict(fake_case(), id="twin", truth=None)]
    rows = [{"case_id": "c0", "agent": "blue_3"}, {"case_id": "c1", "agent": None}, {"case_id": "twin", "agent": None}]
    assert soc.summarize(rows, cases) == {"n": 4, "missing": 2, "no_agent": 1, "hits": 1}


def test_shapley_settings_written_before_cost_mode_count_as_raw():
    soc = _script("shapley_on_cases")
    now = {"reference": "L2", "keys": 4, "policy": "L2", "cost_mode": "raw"}
    old = {"reference": "L2", "keys": 4, "policy": "L2"}
    assert soc.same_settings(old, now) and soc.same_settings(now, now)
    assert not soc.same_settings(old, now | {"cost_mode": "busy_corrected"})
    assert not soc.same_settings(old | {"keys": 8}, now)


def test_shapley_on_cases_values_match_the_attribution_pipeline(world):
    """Without a planted fault, the script's coalition values are rollout.make_coalition_returns_fn's, in both cost modes."""
    from cc4lab.attribution import coalition_masks
    from cc4lab.recording import MAX_BANNED

    soc = _script("shapley_on_cases")
    env, policy, _, clean = world
    reference, horizon, start = soc.REFERENCES["L5"], 30, 200  # L5 can Restore, so the refund is exercised
    key = jax.random.PRNGKey(0)
    none = -np.ones((E.EPISODE_LENGTH, E.N_BLUE), dtype=np.int32)
    banned = -np.ones((E.EPISODE_LENGTH, E.N_BLUE, MAX_BANNED), dtype=np.int32)
    prefix, values = soc.make_fns(env, policy, reference, horizon)
    state = prefix(clean.state0, key, none, banned, jax.numpy.int32(start))
    assert int(state.state.time) == start
    masks = jax.numpy.asarray(coalition_masks(E.N_BLUE)[[0, 5, 18, 31]])
    keys = jax.numpy.stack([key, jax.random.PRNGKey(7)])
    raw, refunds = (np.asarray(x) for x in values(state, keys, none, banned, masks))
    assert raw[-1, 0] == pytest.approx(clean.steps["reward"][start : start + horizon].sum())
    for mode, mine in (("raw", raw), ("busy_corrected", raw + refunds)):
        theirs = np.asarray(R.make_coalition_returns_fn(env, policy, reference, horizon, cost_mode=mode)(state, keys, masks))
        np.testing.assert_allclose(mine, theirs, atol=1e-4, err_msg=mode)


def test_a_fault_that_does_not_take_effect_is_rejected_not_fatal(world):
    env, _, record, clean = world
    agent = 4
    step = int(P.candidate_steps(env, clean, "bad_block", agent, 100, 300)[0])
    fault = P.make_fault(env, clean, "bad_block", agent, step, np.random.default_rng(0))
    busy = [int(t) for t in np.nonzero(clean.steps["busy"][:, agent])[0] if 1 <= t < E.EPISODE_LENGTH - 1]
    if not busy:
        pytest.skip("agent 4 is never busy in this episode")
    on_busy = P.Fault(fault.kind, agent, busy[0], fault.actions)  # a busy agent ignores the forced Block
    with pytest.raises(P.PlantingFailed, match="did not run"):
        P.measure_harm(record, 0, on_busy, horizon=20, n_futures=0, clean=clean)


def test_ranked_audit_keeps_the_proposed_action_per_candidate():
    case = {"id": "c", "window": [10, 20], "agents": ["blue_0", "blue_1"], "preamble": "", "truth": None,
            "steps": [{"t": t, "text": f"Step {t}"} for t in range(10, 20)]}

    class Client:
        provider, model = "test", "scripted"

        def complete(self, system, parts, question, *, cache=False):
            assert '"instead"' in question
            return clients.Reply(json.dumps({"candidates": [
                {"agent": "blue_1", "step": 12, "instead": "Allow a->b", "reason": "x"},
                {"agent": "blue_0", "step": 15, "reason": "no action given"},
                {"agent": "blue_1", "step": 99, "instead": "Sleep", "reason": "outside the window"}]}), 1, 1, 0)

    out = methods.ranked_audit(case, Client())
    assert out["candidates"] == [["blue_1", 12], ["blue_0", 15]]
    assert out["alternatives"] == ["Allow a->b", None]
    assert "alternatives" not in methods.ranked10(case, type("C", (Client,), {"complete": lambda self, *a, **k: clients.Reply("{}", 1, 1, 0)})())


_TINY = {"id": "c", "window": [10, 20], "agents": ["blue_0", "blue_1"], "preamble": "", "truth": None,
         "steps": [{"t": t, "text": f"Step {t}"} for t in range(10, 20)]}


def _scripted(*texts):
    replies = iter(texts)
    return type("Client", (), {"provider": "test", "model": "scripted",
                               "complete": lambda self, *a, **k: clients.Reply(next(replies), 1, 1, 0)})()


def test_ranked_reads_candidates_whatever_the_key_order():
    reply = json.dumps({"candidates": [{"step": 12, "agent": "blue_1", "reason": "x", "instead": "Sleep"},
                                       {"agent": "blue_0", "reason": "y", "step": "15", "instead": "Allow a->b"}]})
    out = methods.ranked_audit(_TINY, _scripted(reply))
    assert out["candidates"] == [["blue_1", 12], ["blue_0", 15]] and out["alternatives"] == ["Sleep", "Allow a->b"]
    cut = '{"candidates": [{"agent": "blue_1", "step": 12, "instead": "Sleep", "reason": "x"}, {"agent": "blue_0", "step": 15, "inst'
    out = methods.ranked_audit(_TINY, _scripted(cut))  # a reply cut off mid-list is still read
    assert out["candidates"] == [["blue_1", 12], ["blue_0", 15]] and out["alternatives"] == ["Sleep", None]


def test_audit_rerank_moves_each_action_with_its_candidate():
    first = json.dumps({"candidates": [{"agent": "blue_1", "step": 12, "instead": "Sleep"},
                                       {"agent": "blue_0", "step": 15, "instead": "Allow a->b"}]})
    second = json.dumps({"candidates": [{"agent": "blue_0", "step": 15}, {"agent": "blue_1", "step": 12}]})
    out = methods.audit_rerank(_TINY, _scripted(first, second))
    assert out["candidates"] == [["blue_0", 15], ["blue_1", 12]] and out["alternatives"] == ["Allow a->b", "Sleep"]


def test_per_agent_pick_must_be_one_of_the_findings():
    finding = lambda step, cost: json.dumps({"step": step, "cost": cost, "reason": "r"})
    mixed = json.dumps({"agent": "blue_0", "step": 15, "reason": "agent of one finding, step of the other"})
    out = methods.per_agent(_TINY, _scripted(finding(12, 3), finding(15, 7), mixed))
    assert (out["agent"], out["step"]) == ("blue_1", 15) and out["parse_failures"] == 1


def test_resume_refuses_another_output_limit_or_method_version(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_judge

    cases, out = tmp_path / "set", tmp_path / "out.jsonl"
    C.save_case(dict(_TINY, truth={"agent": "blue_1", "step": 12, "kind": "bad_block"}, rule_events=[]), cases)
    argv = ["x", str(cases), "--method", "ranked_audit", "--provider", "dry", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    run_judge.main()
    run_judge.main()
    assert len(out.read_text().splitlines()) == 1
    monkeypatch.setattr(sys, "argv", argv + ["--max-tokens", "32000"])
    with pytest.raises(SystemExit, match="settings"):
        run_judge.main()
    saved = json.loads(out.read_text())
    del saved["method_revision"]  # as written before ranked_audit asked for the action
    out.write_text(json.dumps(saved) + "\n")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="earlier version"):
        run_judge.main()


def test_a_step_must_be_a_whole_number_in_the_window():
    assert [methods._step(v, _TINY) for v in (12, "12", 12.0, 12.9, "12.9", 1e309, True, None, 99)] == [12, 12, 12] + [None] * 6
    reply = '{"candidates": [{"agent": "blue_1", "step": 12.9}, {"agent": "blue_0", "step": 1e309}, {"agent": "blue_0", "step": 15}]}'
    assert methods.ranked10(_TINY, _scripted(reply))["candidates"] == [["blue_0", 15]]
    cut = '{"candidates": [{"agent": "blue_1", "step": 12.9, "reason": "x"}, {"agent": "blue_0", "step": 15, "rea'
    assert methods.ranked10(_TINY, _scripted(cut))["candidates"] == [["blue_0", 15]]


def test_an_empty_candidate_list_is_no_verdict():
    reply = '{"candidates": [], "excluded": [{"agent": "blue_1", "step": 12, "reason": "justified"}]}'
    out = methods.ranked_audit(_TINY, _scripted(reply))
    assert out["candidates"] == [] and out["agent"] is None and out["parse_failures"] == 1


def test_a_rerank_reply_that_cannot_be_read_is_counted():
    first = json.dumps({"candidates": [{"agent": "blue_1", "step": 12, "instead": "Sleep"},
                                       {"agent": "blue_0", "step": 15, "instead": "Allow a->b"}]})
    out = methods.audit_rerank(_TINY, _scripted(first, ""))
    assert out["candidates"] == [["blue_1", 12], ["blue_0", 15]] and out["parse_failures"] == 1
    assert methods.audit_rerank(_TINY, _scripted(first, first))["parse_failures"] == 0


def test_resume_refuses_rows_without_a_recorded_limit_or_of_another_revision(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_judge

    cases = tmp_path / "set"
    C.save_case(dict(_TINY, truth={"agent": "blue_1", "step": 12, "kind": "bad_block"}, rule_events=[]), cases)
    for method in ("all_at_once", "per_agent", "ranked", "audit_rerank"):
        out = tmp_path / f"{method}.jsonl"
        monkeypatch.setattr(sys, "argv", ["x", str(cases), "--method", method, "--provider", "dry", "--out", str(out)])
        run_judge.main()
        saved = json.loads(out.read_text())
        out.write_text(json.dumps(saved | {"method_revision": saved["method_revision"] - 1}) + "\n")
        with pytest.raises(SystemExit, match="earlier version"):
            run_judge.main()
        del saved["settings"]["max_tokens"]  # as written before the limit was recorded, whatever limit was used
        out.write_text(json.dumps(saved) + "\n")
        with pytest.raises(SystemExit, match="settings"):
            run_judge.main()


def test_twins_of_a_label_view_carry_the_same_labels(world, tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import make_clean_twins

    _, _, record, clean = world
    build = C.build_case
    flagged = lambda *a, **k: build(*a, **k) | {"rule_events": [{"t": 100, "agent": "blue_2", "flags": ["incident_unaddressed"]}]}
    built = flagged(clean, case_id="c", policy="L2", seed=0, start=100, stop=130, view="blue")
    labelled = C.with_labels(built | {"truth": {"agent": "blue_1", "step": 120, "kind": "bad_block"}})
    assert labelled["labels"] and labelled["hints"] is False and "[rule checker:" in "".join(s["text"] for s in labelled["steps"])
    C.save_case(labelled, tmp_path / "set")
    monkeypatch.setattr(make_clean_twins, "make_recorder", lambda env, policy: lambda seed: clean)
    monkeypatch.setattr(make_clean_twins, "get_policy", lambda *a: None)
    monkeypatch.setattr(C, "build_case", flagged)
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "set"), "--policy", "L2"])
    make_clean_twins.main()
    twin = C.load_cases(tmp_path / "set_clean")[0]
    assert twin["labels"] and [s["text"] for s in twin["steps"]] == [s["text"] for s in labelled["steps"]]


def test_one_output_file_does_not_mix_settings_across_batches(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_judge

    truth = {"agent": "blue_1", "step": 12, "kind": "bad_block"}
    first, second, out = tmp_path / "first", tmp_path / "second", tmp_path / "out.jsonl"
    C.save_case(dict(_TINY, id="a", truth=truth, rule_events=[]), first)
    C.save_case(dict(_TINY, id="b", truth=truth, rule_events=[]), second)
    run = lambda cases, *more: monkeypatch.setattr(
        sys, "argv", ["x", str(cases), "--method", "ranked_audit", "--provider", "dry", "--out", str(out), *more]) or run_judge.main()
    run(first)
    with pytest.raises(SystemExit, match="settings"):
        run(second, "--max-tokens", "32000")  # other cases, same file, another limit
    run(second)
    assert len(out.read_text().splitlines()) == 2


def test_cf_cot_parses_action_pathway_and_downstream_agent():
    class FakeClient:
        provider, model = "fake", "m"

        def __init__(self, text):
            self.text = text

        def complete(self, system, parts, question, *, cache=False):
            return clients.Reply(self.text, 10, 5, 0, "stop")

    case = {
        "id": "c0", "preamble": "p", "steps": [{"t": 10, "text": "Step 10"}, {"t": 11, "text": "Step 11"}],
        "window": [10, 12], "agents": [f"blue_{i}" for i in range(5)],
    }
    raw = (
        '{"agent": "blue_1", "step": 10, "alt_action": "Remove host_a", '
        '"pathway": "state", "downstream_agent": "blue_0", "reason": "stopped red"}'
    )
    pred = methods.cf_cot(case, FakeClient(raw))
    assert pred["method"] == "cf_cot" and pred["agent"] == "blue_1" and pred["step"] == 10
    assert pred["alt_action"] == "Remove host_a" and pred["pathway"] == "state" and pred["downstream_agent"] == "blue_0"
    assert pred["parse_failures"] == 0

    broken = (
        '{"agent": "blue_2", "step": 11, "alt_action": "AllowTraffic a->b", '
        '"pathway": "agent", "downstream_agent": null, "reason": "bad "quote" here"}'
    )
    reparsed = methods.reparse({"method": "cf_cot", "agent": None, "step": None, "raw": [broken]}, case)
    assert reparsed["agent"] == "blue_2" and reparsed["step"] == 11
    assert reparsed["alt_action"] == "AllowTraffic a->b" and reparsed["pathway"] == "agent" and reparsed["downstream_agent"] is None
