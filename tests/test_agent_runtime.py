"""验证工具选择、委派、共享预算与持久恢复。"""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rcpp_core.agent_runtime import (
    AgentBudgetExceeded, AgentRunner, AgentSpec, AgentTool, CallBudget, ToolInput, summarize_sessions,
)
from rcpp_core.run_store import RunStore, StageCoordinator
from rcpp_core.planning_metrics import evaluate_plan, ranked_plan
from rcpp_core.planning_search import PlanningPolicy, optimize_plan, optimize_policy
from test_planning_optimization import fixture


def tool_response(name, arguments, call_id="call-1"):
    return {"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]},
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost_usd": None}}


def final_response(**values):
    return {"message": {"role": "assistant", "content": json.dumps(values)},
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost_usd": None}}


class Explanation(ToolInput):
    reason: str


class NumberInput(ToolInput):
    number: int


class ScriptedModel:
    model = "scripted-tool-model"
    provider = "local-test"

    def __init__(self, respond):
        self.respond, self.calls = respond, []

    def complete(self, messages, tools):
        self.calls.append({"messages": json.loads(json.dumps(messages)), "tools": tools})
        return self.respond(messages, tools)


class AgentRuntimeTests(unittest.TestCase):
    def test_old_diagnostics_are_compacted_without_mutating_the_audit_history(self):
        from rcpp_core.context_compaction import planning_request

        messages = [{"role": "system", "content": "固定规则"},
                    {"role": "user", "content": "阶段配额 235、471、235"}]
        events = []
        for call_id in ("old", "recent"):
            call = tool_response("inspect_demand", {"stage": 1}, call_id)["message"]
            result = {"stage": 1, "zones": [{"zone": "z", "detail": "旧诊断详情" * 500}]}
            messages.extend([call, {"role": "tool", "tool_call_id": call_id,
                                    "content": json.dumps(result, ensure_ascii=False)}])
            events.append({"tool": "inspect_demand", "call_id": call_id,
                           "arguments": call["tool_calls"][0]["function"]["arguments"], "result": result})
        state = {"messages": messages, "events": events}
        sent, _ = planning_request(state, [], object(), lambda: {"scenario": "efficiency"})
        old = next(m for m in sent if m.get("tool_call_id") == "old")
        self.assertLess(len(old["content"]), len(messages[3]["content"]))
        self.assertEqual(sent[-1], messages[-1])
        self.assertIn("旧诊断详情", messages[3]["content"])

    def test_repeated_invalid_output_stops_without_consuming_the_full_budget(self):
        model = ScriptedModel(lambda *_: final_response(unexpected="same"))
        with RunStore() as store:
            with self.assertRaisesRegex(RuntimeError, "连续"):
                AgentRunner(model, store).run(AgentSpec("Planner", "继续", Explanation, max_calls=20,
                                                         compact_evidence=True), {}, [], "run/retry")
            self.assertEqual(store.load("agent", "run/retry")["status"], "stalled")
        self.assertLess(len(model.calls), 20)

    def test_window_rebuild_keeps_fixed_task_progress_and_latest_tool_pair(self):
        from rcpp_core.context_compaction import planning_request

        class TokenModel:
            input_token_budget = 300

            @staticmethod
            def count_input_tokens(messages, _):
                return sum(len(m.get("content") or "") for m in messages)

        latest = [tool_response("evaluate_candidate", {}, "live")["message"],
                  {"role": "tool", "tool_call_id": "live", "content": "得分为0.25"}]
        state = {"messages": [{"role": "system", "content": "遵守规则"},
                              {"role": "user", "content": "固定配额235"},
                              {"role": "assistant", "content": "历史理由" * 500}, *latest],
                 "events": []}
        sent, tokens = planning_request(state, [], TokenModel(),
                                        lambda: {"scenario": "efficiency", "attempt": 10})
        self.assertEqual(sent[-2:], latest)
        task = json.loads(sent[1]["content"])
        self.assertEqual(task["fixed_task"], "固定配额235")
        self.assertEqual(task["current_progress"]["attempt"], 10)
        self.assertLess(tokens, TokenModel.input_token_budget)

    def test_tool_schema_errors_are_returned_for_model_correction(self):
        outputs = [tool_response("double", {"number": "2"}), tool_response("double", {"number": 2}, "call-2"),
                   final_response(reason="结果为4")]
        model = ScriptedModel(lambda *_: outputs.pop(0))
        values = []
        with RunStore() as store:
            result = AgentRunner(model, store).run(AgentSpec("Planner", "选择工具", Explanation), {},
                [AgentTool("double", "计算两倍", NumberInput, lambda number: values.append(number) or number * 2)], "run/root")
            events = store.load("agent", "run/root")["events"]
        self.assertEqual(values, [2])
        self.assertIn("error", events[0]["result"])
        self.assertEqual(events[1]["result"], 4)
        self.assertEqual(result["reason"], "结果为4")

    def test_saved_model_tool_request_survives_process_interruption(self):
        outputs = [tool_response("double", {"number": 3}), final_response(reason="完成")]
        model = ScriptedModel(lambda *_: outputs.pop(0))
        spec = AgentSpec("Planner", "执行计算", Explanation)
        interrupted = [False]
        def calculate(number):
            if not interrupted[0]:
                interrupted[0] = True
                raise SystemExit(73)
            return number * 2
        tools = [AgentTool("double", "计算两倍", NumberInput, calculate)]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sessions.sqlite"
            with RunStore(path) as store:
                with self.assertRaises(SystemExit):
                    AgentRunner(model, store).run(spec, {}, tools, "run/root")
                self.assertEqual(1, len(store.load("agent", "run/root")["pending"]))
            with RunStore(path) as store:
                result = AgentRunner(model, store).run(spec, {}, tools, "run/root")
                self.assertEqual(result, AgentRunner(model, store).run(spec, {}, tools, "run/root"))
                self.assertEqual(1, len(store.load("agent", "run/root")["events"]))
        self.assertEqual(2, len(model.calls))

    def test_delegates_use_independent_context_and_shared_budget(self):
        class Empty(ToolInput):
            pass
        def respond(messages, tools):
            if messages[0]["content"].startswith("子Agent"):
                self.assertNotIn("parent-private-note", json.dumps(messages))
                return final_response(reason="子任务结果")
            return final_response(reason="完成") if messages[-1]["role"] == "tool" else tool_response("delegate", {})
        model = ScriptedModel(respond)
        with RunStore() as store:
            runner = AgentRunner(model, store)
            budget = CallBudget(max_model_calls=3)
            delegate = AgentTool("delegate", "委派子任务", Empty, lambda: runner.run(
                AgentSpec("Review", "子Agent独立分析", Explanation), {"question": "检查覆盖"}, [],
                "run/review", budget=budget, parent="run/planner"))
            result = runner.run(AgentSpec("Planner", "父Agent", Explanation),
                {"note": "parent-private-note"}, [delegate], "run/planner", budget=budget)
            usage = summarize_sessions(store.entries("agent", "run/"))
            self.assertEqual(result["reason"], "完成")
            self.assertEqual(usage["model_calls"], 3)
            self.assertIsNone(usage["cost_usd"])
            self.assertEqual(store.load("agent", "run/review")["parent"], "run/planner")
        with RunStore() as store:
            budget = CallBudget(max_model_calls=2)
            runner = AgentRunner(model, store)
            delegate = AgentTool("delegate", "委派子任务", Empty, lambda: runner.run(
                AgentSpec("Review", "子Agent", Explanation), {}, [], "next/review", budget=budget))
            with self.assertRaises(AgentBudgetExceeded):
                runner.run(AgentSpec("Planner", "父Agent", Explanation), {}, [delegate], "next/planner", budget=budget)

    def test_changed_task_definition_rejects_resume(self):
        with RunStore() as store:
            model = ScriptedModel(lambda *_: final_response(reason="完成"))
            runner = AgentRunner(model, store)
            spec = AgentSpec("Planner", "分析", Explanation)
            runner.run(spec, {"policy": "v1"}, [], "run/root")
            with self.assertRaises(ValueError):
                runner.run(spec, {"policy": "v2"}, [], "run/root")

    def test_provider_sends_native_tool_protocol_and_records_usage(self):
        from types import SimpleNamespace
        from rcpp_core.planning_model import PlanningModel
        message = SimpleNamespace(content=None, tool_calls=[SimpleNamespace(id="provider-call",
            function=SimpleNamespace(name="double", arguments='{"number":2}'))])
        response = SimpleNamespace(choices=[SimpleNamespace(message=message)],
                                   usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))
        with patch("configs.config.get_provider_api_key", return_value="test-key"), patch("openai.OpenAI") as client:
            client.return_value.chat.completions.create.return_value = response
            model = PlanningModel("tool-model", "siliconflow", 1, 2)
            schema = AgentTool("double", "计算两倍", NumberInput, lambda number: number * 2).schema()
            result = model.complete([{"role": "user", "content": "计算"}], [schema])
            request = client.return_value.chat.completions.create.call_args.kwargs
            self.assertEqual(request["tools"], [schema])
            self.assertEqual(request["tool_choice"], "auto")
            self.assertNotIn("response_format", request)
            self.assertEqual(result["message"]["tool_calls"][0]["function"]["name"], "double")
            self.assertAlmostEqual(result["usage"]["cost_usd"], .00014)

    def test_suitability_dataclasses_are_saved_as_structured_state(self):
        from types import SimpleNamespace
        from src.suitability_assessment_agent import SuitabilityEvaluationResult
        from rcpp_core.runtime import _make_suitability_assessment_node
        evaluation = SuitabilityEvaluationResult("A", True, .8, {}, [], [118., 32.])
        agent = SimpleNamespace(assess_suitability=lambda _: ([{"id": "A"}], [evaluation]))
        repository = SimpleNamespace(append_decisions=lambda *args: None)
        node = _make_suitability_assessment_node(agent, repository)
        with RunStore() as store, patch("rcpp_core.runtime._load_progressive_memory", return_value={}), \
                patch("src.suitability_assessment_agent.load_rps_gdf_for_export", return_value=None):
            workflow = StageCoordinator({"Suitability": node}, {"Suitability": None}, "Suitability", store)
            result = workflow.run("suitability", {"spatialite_context": {"area": "test"},
                                   "global_instruction": {"run_id": "suitability"}})["state"]
            self.assertEqual(result["suitability_evaluations"][0]["rps_id"], "A")
            self.assertIsInstance(result["suitability_evaluations"][0]["timestamp"], str)
            reference = result["suitability_reference"]
            self.assertEqual((reference["run_id"], reference["area"]), ("suitability", "test"))
            self.assertEqual(reference["candidate_count"], 1)
            self.assertTrue(result["suitability_evaluations"][0]["decision_id"].startswith("decision-"))


class PlanningToolTests(unittest.TestCase):
    def test_repeated_rejected_weights_finish_without_scoring_a_duplicate(self):
        context = fixture()
        initial = PlanningPolicy().weights
        requests = []

        def respond(messages, tools):
            requests.append({tool["function"]["name"] for tool in tools})
            self.assertLessEqual(len(requests), 4)
            return tool_response("adjust_weights", {"weights": initial}, f"repeated-{len(requests)}")

        result = optimize_plan(context, proposer=ScriptedModel(respond), max_evaluations=2)
        self.assertEqual("repeated_weight_proposal", result["stop_reason"])
        self.assertEqual(0, result["evaluations"])
        self.assertIn("adjust_weights", requests[1])
        self.assertNotIn("adjust_weights", requests[2])
        self.assertIn("replace_candidate", requests[2])
        self.assertEqual(ranked_plan(context, initial), tuple(map(tuple, result["plan"])))

    def test_unchanged_weights_leave_round_open_for_legal_replacement(self):
        context = fixture()
        initial = PlanningPolicy().weights
        second = [[0.21, 0.19, 0.2, 0.2, 0.2], *initial[1:]]
        self.assertEqual(ranked_plan(context, initial), ranked_plan(context, second))
        stage = 1

        def respond(messages, tools):
            if messages[-1]["role"] == "user":
                self.assertNotIn("evaluate_candidate", {tool["function"]["name"] for tool in tools})
                return tool_response("adjust_weights", {"weights": initial}, "unchanged")
            last = messages[-1]
            if last["tool_call_id"] == "unchanged":
                self.assertIn("布局未变化", json.loads(last["content"])["error"])
                return tool_response("adjust_weights", {"weights": second}, "also_unchanged")
            if last["tool_call_id"] == "also_unchanged":
                self.assertIn("改用车位替换", json.loads(last["content"])["error"])
                task = json.loads(messages[1]["content"])
                self.assertIn(stage, task["swappable_stages"])
                evidence = task["stages"][stage - 1]["stall_evidence"]
                return tool_response("replace_candidate", {"stage": stage,
                    "selected_id": evidence["selected"][0]["rps_id"],
                    "candidate_id": evidence["available"][-1]["rps_id"]}, "replace")
            self.fail("提交候选后应直接完成评分")

        result = optimize_plan(context, proposer=ScriptedModel(respond), max_evaluations=1)
        self.assertEqual(1, result["attempts"])
        self.assertEqual(1, result["evaluations"])
        self.assertEqual("replace", result["trace"][0]["operator"])
        self.assertEqual(3, result["trace"][0]["usage"]["tool_calls"])

    def test_next_round_can_reweight_after_unchanged_layout_feedback(self):
        context = fixture()
        initial = PlanningPolicy().weights
        revised = [[0, 0, 1, 0, 0], *initial[1:]]

        def respond(messages, tools):
            names = {tool["function"]["name"] for tool in tools}
            if messages[-1]["role"] == "user":
                task = json.loads(messages[1]["content"])
                if task["attempt"] == 1:
                    return tool_response("adjust_weights", {"weights": initial}, "same")
                self.assertIn("adjust_weights", names)
                self.assertEqual("unchanged_layout", task["last_weight_feedback"]["status"])
                self.assertEqual([list(row) for row in initial], task["current_weights"])
                return tool_response("adjust_weights", {"weights": revised}, "revised")
            return final_response(reason="完成当轮")

        from rcpp_core.planning_search import layout_diagnostics

        with patch("rcpp_core.planning_search.layout_diagnostics", wraps=layout_diagnostics) as diagnostics:
            result = optimize_plan(context, proposer=ScriptedModel(respond), max_evaluations=1)
        diagnostics.assert_called_once()
        self.assertEqual(2, result["attempts"])
        self.assertEqual(1, result["evaluations"])
        self.assertEqual([False, True], [row["evaluated"] for row in result["trace"]])

    def test_scored_weight_feedback_reaches_next_model_attempt(self):
        context, policy = fixture(), PlanningPolicy()
        revised = [[0, 0, 1, 0, 0], *policy.weights[1:]]
        baseline = evaluate_plan(context, ranked_plan(context, policy.weights))
        candidate = evaluate_plan(context, ranked_plan(context, revised))
        expected_delta = candidate["utility"] - baseline["utility"]

        def respond(messages, tools):
            last = messages[-1]
            if last["role"] == "user":
                task = json.loads(messages[1]["content"])
                if task["attempt"] == 1:
                    return tool_response("adjust_weights", {"weights": revised}, "adjust")
                feedback = task["last_candidate_feedback"]
                self.assertEqual("weights", feedback["operator"])
                self.assertEqual("accepted" if expected_delta > 1e-4 else "rejected", feedback["status"])
                self.assertAlmostEqual(expected_delta, feedback["utility_delta"])
                self.assertEqual(3, len(feedback["stage_deltas"]))
                self.assertAlmostEqual(candidate["stages"][0]["metrics"]["dcr"] - baseline["stages"][0]["metrics"]["dcr"],
                                       feedback["stage_deltas"][0]["metrics"]["dcr"])
                self.assertEqual([1], [item["stage"] for item in feedback["weight_changes"]])
                return tool_response("finish_search", {}, "finish")
            self.fail("有效调权或提交当前方案后应结束本次会话")

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "planning.sqlite"
            options = {"max_evaluations": 2, "checkpoint_path": path, "thread_id": "feedback"}
            paused = optimize_plan(context, proposer=ScriptedModel(respond), max_steps=2, **options)
            self.assertEqual(paused["last_candidate_feedback"], paused["last_weight_feedback"])
            result = optimize_plan(context, proposer=ScriptedModel(respond), **options)
        self.assertEqual("agent_finished", result["stop_reason"])
        self.assertEqual(1, result["evaluations"])
        self.assertEqual(result["trace"][0]["feedback"], result["last_weight_feedback"])

    def test_evidence_is_independent_of_duplicate_layout_validation(self):
        from rcpp_core.planning_metrics import layout_key
        from rcpp_core.planning_tools import PlanningTools

        context, policy = fixture(), PlanningPolicy()
        initial = ranked_plan(context, policy.weights)
        state = {"best_plan": initial, "best_weights": policy.weights, "evaluated_layouts": []}
        with RunStore() as store:
            tools = PlanningTools(context, policy, "balance_oriented", state, None, store, "options")
            evidence = tools.list_replacement_options(1)
            selected = evidence["selected"][0]["rps_id"]
            available = evidence["available"][-1]["rps_id"]
            self.assertIn(selected, initial[0])
            self.assertNotIn(available, set(sum(initial, ())))
            replacement = [list(stage) for stage in initial]
            replacement[0][replacement[0].index(selected)] = available
            state["evaluated_layouts"].append(layout_key(replacement))
            self.assertEqual(evidence, tools.list_replacement_options(1))
            with self.assertRaisesRegex(ValueError, "已评价"):
                tools.replace_candidate(1, selected, available)

    def test_evidence_read_uses_the_assessment_bound_to_the_candidate(self):
        from rcpp_core.planning_tools import PlanningTools

        context = fixture()
        policy = PlanningPolicy()
        rid = context.candidates[0].rps_id
        with RunStore() as store, patch("rcpp_core.postgis_memory.memory_repository") as repository:
            tools = PlanningTools(context, policy, "balance_oriented",
                                  {"best_plan": ranked_plan(context, policy.weights)}, None, store,
                                  "planning/attempt-001", ("test", "assessment-run", {rid: "original"}))
            tools.read_evidence(rid, "scene", ["source_image"])
            repository.return_value.read_planning_evidence.assert_called_once_with(
                "test", "assessment-run", rid, "scene", ["source_image"], trace=False, decision_id="original")
            with self.assertRaisesRegex(ValueError, "评价版本"):
                tools.read_evidence(rid, "scene", ["source_image"], decision_id="later")

    def test_model_selects_replacement_delegates_and_evaluates_once(self):
        context = fixture()
        initial = ranked_plan(context, PlanningPolicy().weights)
        selected = set(r for row in initial for r in row)
        replacement = next(c.rps_id for c in context.candidates if c.rps_id not in selected)
        root_step = [0]
        def respond(messages, tools):
            if messages[0]["content"].startswith("使用已给出的阶段摘要"):
                if messages[-1]["role"] == "user":
                    task = json.loads(messages[1]["content"])
                    self.assertEqual(1, task["stage"])
                    self.assertEqual("tools/attempt-001", task["plan_reference"])
                    self.assertEqual(1, len(task["stages"]))
                    self.assertTrue(task["stages"][0]["largest_demand_gaps"])
                    return tool_response("inspect_demand", {"stage": 1}, "review-1")
                return final_response(summary="根据分区未满足需求选择候选", suggested_operation="replace")
            actions = [
                ("inspect_coverage", {"stage": 1}),
                ("consult_review", {"question": "结合分区需求分析替换方向", "stage": 1}),
                ("replace_candidate", {"stage": 1, "selected_id": initial[0][0], "candidate_id": replacement,
                    "reason": "补足分区需求"}),
            ]
            if root_step[0] < len(actions):
                name, args = actions[root_step[0]]
                root_step[0] += 1
                return tool_response(name, args, f"planner-{root_step[0]}")
            self.fail("模型在候选提交后被再次调用")
        model = ScriptedModel(respond)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "planning.sqlite"
            with patch("rcpp_core.planning_tools.evaluate_plan", wraps=evaluate_plan) as evaluator:
                result = optimize_plan(context, proposer=model, max_evaluations=1, checkpoint_path=path, thread_id="tools")
                self.assertEqual(1, evaluator.call_count)
            trace = result["trace"][0]
            self.assertEqual(trace["operator"], "replace")
            self.assertEqual(trace["reason"], "补足分区需求")
            self.assertEqual(result["model_calls"], len(model.calls))
            self.assertEqual(result["usage"]["prompt_tokens"], len(model.calls) * 10)
            self.assertIsNone(result["usage"]["cost_usd"])
            self.assertIn("Review", {s["agent"] for s in trace["agent_trace"]})
            parent = next(session for session in trace["agent_trace"] if session["agent"] == "PhasedDecisionMaking")
            consultation = next(event["result"] for event in parent["events"] if event["tool"] == "consult_review")
            self.assertEqual(["review-1"], [item["call_id"] for item in consultation["evidence"]])
            with RunStore(path) as store:
                self.assertTrue(any(s["parent"] for s in store.entries("agent")))
            before = len(model.calls)
            resumed = optimize_plan(context, proposer=model, max_evaluations=1, checkpoint_path=path, thread_id="tools")
            self.assertEqual(result["trace"], resumed["trace"])
            self.assertEqual(before, len(model.calls))

    def test_ablation_hides_disabled_tools_and_finish_preserves_best(self):
        def respond(messages, tools):
            names = {t["function"]["name"] for t in tools}
            self.assertNotIn("adjust_weights", names)
            return final_response(reason="提交最佳方案") if messages[-1]["role"] == "tool" else tool_response("finish_search", {})
        policy = PlanningPolicy(operators=("swap", "replace"))
        result = optimize_plan(fixture(), policy=policy, proposer=ScriptedModel(respond), max_evaluations=4)
        self.assertEqual("agent_finished", result["stop_reason"])
        self.assertEqual(0, result["delta_utility"])
        self.assertEqual(1, result["attempts"])

    def test_exhausted_agent_budget_consumes_one_candidate_attempt(self):
        model = ScriptedModel(lambda *_: tool_response("inspect_coverage", {"stage": 1}))
        with tempfile.TemporaryDirectory() as temporary:
            result = optimize_plan(fixture(), proposer=model, max_evaluations=1, max_steps=2,
                                   checkpoint_path=Path(temporary) / "planning.sqlite")
        self.assertEqual(1, result["attempts"])
        self.assertEqual(0, result["evaluations"])
        self.assertEqual(8, result["model_calls"])
        self.assertEqual("proposal_failed", result["trace"][0]["operator"])
        self.assertIn("预算用尽", result["trace"][0]["error"])
        self.assertEqual(0, result["delta_utility"])

    def test_unknown_price_does_not_discard_valid_policy_candidates(self):
        def respond(messages, tools):
            return final_response(reason="结束") if messages[-1]["role"] == "tool" else tool_response("finish_search", {})
        dev, val = fixture("dev", 3), fixture("val", 3)
        result = optimize_policy({"dev": (dev, "balance_oriented")}, {"val": (val, "balance_oriented")},
                                 rounds=1, max_evaluations=1, proposer=ScriptedModel(respond))
        self.assertTrue(all("validation_score" in row for row in result["history"][0]["candidates"]))
        self.assertTrue(all(row["usage"]["cost_usd"] is None for row in result["history"][0]["candidates"]))

    def test_agent_trace_cli_reads_saved_sessions(self):
        from rcpp_cli.app import main
        def respond(messages, tools):
            return final_response(reason="结束") if messages[-1]["role"] == "tool" else tool_response("finish_search", {})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "planning.sqlite"
            optimize_plan(fixture(), proposer=ScriptedModel(respond), max_evaluations=1,
                          checkpoint_path=path, thread_id="trace")
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(0, main(["agents", "trace", "trace", "--database", str(path)]))
            result = json.loads(output.getvalue())
            self.assertEqual(result["usage"]["model_calls"], 1)
            self.assertEqual(result["sessions"][0]["agent"], "PhasedDecisionMaking")

    def test_policy_tool_guidance_is_present_in_model_tool_schema(self):
        policy = PlanningPolicy(tool_guidance={"inspect_grid": "先检查长距离接网点"})
        def respond(messages, tools):
            grid = next(tool for tool in tools if tool["function"]["name"] == "inspect_grid")
            self.assertIn("先检查长距离接网点", grid["function"]["description"])
            return final_response(reason="结束") if messages[-1]["role"] == "tool" else tool_response("finish_search", {})
        optimize_plan(fixture(), policy=policy, proposer=ScriptedModel(respond), max_evaluations=1)
        self.assertEqual(policy.to_dict(), PlanningPolicy.from_dict(policy.to_dict()).to_dict())

    def test_trace_rejects_unrelated_database_without_creating_tables(self):
        import sqlite3
        from argparse import Namespace
        from rcpp_cli.app import command_agents_trace
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "domain.sqlite"
            connection = sqlite3.connect(path)
            connection.execute("CREATE TABLE city_facts (value TEXT)")
            connection.close()
            with self.assertRaises(ValueError):
                command_agents_trace(Namespace(run_id="run", database=str(path)))
            connection = sqlite3.connect(path)
            names = connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            connection.close()
            self.assertEqual(names, [("city_facts",)])

    def test_selected_replacement_is_rejected_and_best_is_retained(self):
        context = fixture()
        initial = ranked_plan(context, PlanningPolicy().weights)
        actions = [tool_response("replace_candidate", {"stage": 1, "selected_id": initial[0][0],
                   "candidate_id": initial[1][0]}), tool_response("finish_search", {}, "stop"),
                   final_response(reason="保持当前可行方案")]
        model = ScriptedModel(lambda *_: actions.pop(0))
        result = optimize_plan(context, proposer=model, max_evaluations=1)
        self.assertEqual(result["plan"], [list(row) for row in initial])
        events = result["trace"][0]["agent_trace"][0]["events"]
        self.assertIn("error", events[0]["result"])

    def test_ahp_model_retry_uses_fixed_consistency_check(self):
        from types import SimpleNamespace
        from tools.llm_ahp_tool import LLMAHPTool
        responses = [SimpleNamespace(content="invalid"), SimpleNamespace(content=json.dumps(
            {"pairwise_matrix": [[1] * 5 for _ in range(5)], "reasoning": "等权判断"}))]
        with patch("tools.llm_ahp_tool.build_chat_openai") as client:
            client.return_value.invoke.side_effect = responses
            result = LLMAHPTool().run(kind="scenario", scenario="balance_oriented", weight_source="llm")
            self.assertEqual(client.return_value.invoke.call_count, 2)
            self.assertAlmostEqual(sum(result["weights"].values()), 1)
            self.assertLessEqual(result["consistency_ratio"], .1)

    def test_interrupted_scoring_resumes_with_committed_candidate(self):
        context = fixture()
        initial = ranked_plan(context, PlanningPolicy().weights)
        selected = set(r for row in initial for r in row)
        replacement = next(c.rps_id for c in context.candidates if c.rps_id not in selected)
        replies = [tool_response("replace_candidate", {"stage": 1, "selected_id": initial[0][0],
                    "candidate_id": replacement})]
        model = ScriptedModel(lambda *_: replies.pop())
        with tempfile.TemporaryDirectory() as temporary:
            options = {"proposer": model, "max_evaluations": 1,
                       "checkpoint_path": Path(temporary) / "planning.sqlite"}
            with patch("rcpp_core.planning_tools.evaluate_plan", side_effect=SystemExit):
                with self.assertRaises(SystemExit):
                    optimize_plan(context, **options)
            with patch("rcpp_core.planning_tools.evaluate_plan", wraps=evaluate_plan) as evaluator:
                result = optimize_plan(context, **options)
                evaluator.assert_called_once()
        self.assertEqual(1, len(model.calls))
        row = result["trace"][0]
        self.assertEqual(row["operator"], "replace")
        self.assertIn("candidate_plan", row)
        self.assertAlmostEqual(result["evaluation"]["utility"], max(row["utility"], result["baseline"]["utility"]))


if __name__ == "__main__":
    unittest.main()
