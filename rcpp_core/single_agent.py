"""单控制器负责全流程，复用业务阶段和分阶段搜索工具。"""
from __future__ import annotations

from rcpp_core.agent_runtime import AgentRunner, AgentSpec, AgentTool, CallBudget
from pathlib import Path

from rcpp_core.execution_journal import run_directory
from rcpp_core.planning_agent_adapter import _initialize_weights, _phase_weights, _save_weights, decision_result
from rcpp_core.planning_metrics import FrozenPlanningContext, evaluate_plan, layout_key
from rcpp_core.planning_repair import scenario_evidence
from rcpp_core.planning_search import PlanningPolicy, decision_evidence, retained_changes
from rcpp_core.planning_model import create_planning_model
from rcpp_core.planning_tasks import prepare_search, quality_gaps
from rcpp_core.task_usage import current_task_usage, usage_section
from rcpp_core.planning_tools import (EmptyInput, PlanExplanation, PlanningTools, ReplaceInput,
                                      ReplacementOptionsInput, StageInput, SwapInput, WeightInput,
                                      EvidenceInput)


class SingleTask:
    def __init__(self, runtime, run_id, initial, review_response=None):
        self.runtime, self.run_id = runtime, run_id
        self.workflow, self.store = runtime.workflow, runtime._store
        self.snapshot = self.workflow.snapshot(run_id)
        self.initial = initial
        self.review_response = review_response
        saved_search = (self.snapshot.get("state") or {}).get("single_search")
        self.search = None if saved_search is None else {
            **saved_search, "context": FrozenPlanningContext.from_dict(saved_search["context"]),
            "policy": PlanningPolicy.from_dict(saved_search["policy"]),
            "weights_path": Path(saved_search["weights_path"]),
        }

    def _save_search(self):
        search = self.search
        self.snapshot["state"]["single_search"] = {
            **search, "context": search["context"].to_dict(), "policy": search["policy"].to_dict(),
            "weights_path": str(search["weights_path"]),
        }
        self.store.save(self.workflow.namespace, self.run_id, self.snapshot)

    @property
    def next_stage(self):
        return self.snapshot["next_step"] if self.snapshot else "TaskOrchestration"

    def advance(self):
        if self.snapshot.get("pending_review") and self.review_response is None:
            return {"status": "awaiting_review"}
        if self.next_stage == "PhasedDecisionMaking":
            raise ValueError("先用 begin_search 和规划工具搜索，然后用 finish_search 提交")
        return self._advance()

    def _advance(self):
        stage = self.next_stage
        self.snapshot = self.workflow.run(self.run_id, self.initial,
                                          review_response=self.review_response, max_steps=1)
        self.review_response = None
        state = self.snapshot["state"]
        result = {"stage": stage, "next_stage": self.next_stage, "status": self.snapshot["status"],
                  "scenario": state.get("scenario"), "scenarios_completed": list(state.get("scenario_results", {}))}
        if stage == "EnvironmentPerception":
            result["evidence"] = state.get("retrieval_summary")
        if stage == "SuitabilityAssessment":
            result["eligible_count"] = len(state.get("suitable_rps") or [])
        if stage == "MultiScenarioEvaluation":
            result["weights"] = state.get("scenario_mcda_weights")
        if stage == "Review":
            result["feedback"] = state.get("review_feedback")
            result["disposition"] = state.get("workflow_status")
        return result

    def begin_search(self):
        from rcpp_core.runtime import fixed_planning_context

        if self.next_stage != "PhasedDecisionMaking":
            raise ValueError("当前阶段还未进入规划")
        state = self.snapshot["state"]
        instruction = state["global_instruction"]
        context = fixed_planning_context(state, self.runtime._memory_repository)
        scenario = state["scenario"]
        task = (instruction.get("planning_tasks") or {}).get(scenario)
        if self.search is not None:
            return self.search_summary()
        weights_path = run_directory(instruction.get("run_id", self.run_id)) / f"single_weights_{scenario}_{state.get('iteration_count', 0)}.json"
        policy, initialization = _initialize_weights(
            self.runtime.phased_decision_making_agent, scenario, state["scenario_mcda_weights"],
            state.get("scenario_weighting", {}), instruction, state.get("time_horizon"), weights_path, context)
        context, initial_plan, event = prepare_search(context, task, policy.weights)
        initial_result = evaluate_plan(context, initial_plan, scenario)
        self.search = {"context": context, "scenario": scenario, "policy": policy,
                       "initialization": initialization, "weights_path": weights_path,
                       "quality_targets": (task or {}).get("targets", []), "event": event, "initial_plan": initial_plan,
                       "baseline": initial_result, "scenario_evidence": scenario_evidence(state.get("scenario_results", {})),
                       "max_evaluations": int(instruction.get("planning_evaluations", 50)), "trace": [],
                       "round_prefix": f"{self.run_id}/{scenario}/decision-{state.get('iteration_count', 0)}",
                       "best_plan": initial_plan, "best_weights": policy.weights,
                       "best_result": initial_result, "attempt": 0, "stalled": 0, "layout_revision": 0,
                       "evaluated_layouts": [layout_key(initial_plan)]}
        self._save_search()
        return self.search_summary()

    def search_summary(self):
        search = self.search
        context, policy = search["context"], search["policy"]
        gaps = quality_gaps(self.search["best_result"], self.search["quality_targets"])
        if search["quality_targets"] and not gaps and (meter := current_task_usage()):
            meter.target_reached(search["scenario"])
        tools = self._round()
        return {**tools.feedback_context(), "quotas": context.quotas, "initial_weights": policy.weights,
                "event": {key: value for key, value in search["event"].items() if key != "reference_plan"},
                "quality_gaps": gaps, "stages": tools.proposal_stages, "swappable_stages": tools.swappable_stages,
                "planning_experiences": tools.offered_experiences,
                "utility": self.search["best_result"]["utility"], "operators": policy.operators,
                "evaluations_left": self.search["max_evaluations"] - self.search["attempt"]}

    def _round(self):
        if self.search is None:
            raise ValueError("先调用 begin_search")
        from rcpp_core.runtime import planning_memory_scope
        search = self.search
        scope = planning_memory_scope(self.snapshot["state"], self.runtime._memory_repository, search["context"])
        revision = search.get("layout_revision", sum(row["accepted"] for row in search["trace"]))
        return PlanningTools(search["context"], search["policy"], search["scenario"], search,
                             None, self.store, f"{search['round_prefix']}/{search['attempt'] + 1}", scope,
                             layout_session=f"{search['round_prefix']}/layout-{revision}"
                             if search.get("quality_targets") or search["policy"].scenarios else None)

    def modify(self, operator, **kwargs):
        round_tools = self._round()
        search = self.search
        if operator not in search["policy"].operators:
            raise ValueError("该操作不在冻结策略中")
        if search["attempt"] >= search["max_evaluations"] or search["stalled"] >= search["policy"].stop_after:
            raise ValueError("搜索已达到停止条件，请提交最佳方案")
        methods = {"weights": round_tools.adjust_weights, "swap": round_tools.swap_stages,
                   "replace": round_tools.replace_candidate}
        candidate = methods[operator](**kwargs)
        if "plan" not in candidate:
            if operator == "weights" and "feedback" in candidate:
                search["last_weight_feedback"] = candidate["feedback"]
                self._save_search()
            if candidate.get("finish"):
                stop_reason = candidate["stop_reason"]
                return {**self.finish_search(stop_reason=stop_reason), "search_stop_reason": stop_reason}
            return candidate
        return self.evaluate_candidate()

    def list_replacement_options(self, **kwargs):
        tools = self._round()
        if not tools._has_layout_operations():
            raise ValueError("当前阶段无可用的车位调整操作")
        return tools.list_replacement_options(**kwargs)

    def evaluate_candidate(self):
        round_tools = self._round()
        learning = self.search
        if "candidate" not in round_tools.work and "last_evaluation" in learning:
            return learning["last_evaluation"]
        result = round_tools.evaluate_candidate()
        candidate, outcome = round_tools.work["candidate"], round_tools.work["evaluation"]
        feedback = result["feedback"]
        revision = learning.get("layout_revision", sum(row["accepted"] for row in learning["trace"]))
        conditions = round_tools.conditions if learning["quality_targets"] else []
        offered = [row["key"] for row in round_tools.offered_experiences]
        evidence = {**round_tools.applied_evidence(),
                    **decision_evidence(learning["best_plan"], candidate["plan"], learning["best_result"], outcome)}
        accepted = feedback["status"] == "accepted"
        learning["evaluated_layouts"].append(layout_key(candidate["plan"]))
        learning["last_candidate_feedback"] = feedback
        if candidate["operator"] == "weights":
            learning["last_weight_feedback"] = feedback
        if accepted:
            learning.update(best_plan=candidate["plan"], best_weights=candidate["weights"], best_result=outcome,
                            layout_revision=revision + 1)
        if accepted and feedback.get("target_met") and (meter := current_task_usage()):
            meter.target_reached(learning["scenario"])
        learning["stalled"] = 0 if accepted else learning["stalled"] + 1
        learning["attempt"] += 1
        summary = {"operator": candidate["operator"], "accepted": accepted, "utility": result["utility"],
                   "delta": result["delta"], "attempt": learning["attempt"],
                   "best_utility": learning["best_result"]["utility"], "feedback": feedback,
                   "layout_revision": revision, "reason": round_tools.work.get("decision_reason", ""), **evidence,
                   "matched_experiences": offered, "conditions_before": conditions, "evaluated": True,
                   "duplicate_layout_proposals": round_tools.work.get("duplicate_layout_proposals", 0)}
        learning["trace"].append(summary)
        learning["last_evaluation"] = {**summary, "stages": [
            stage["metrics"] for stage in result["stages"]]}
        if (learning["quality_targets"] and not feedback["target_met"]
                and learning["attempt"] < learning["max_evaluations"]
                and learning["stalled"] < learning["policy"].stop_after):
            next_round = self._round()
            learning["last_evaluation"]["stage_evidence"] = next_round.proposal_stages
            learning["last_evaluation"]["swappable_stages"] = next_round.swappable_stages
            learning["last_evaluation"]["planning_experiences"] = next_round.offered_experiences
        self._save_search()
        return learning["last_evaluation"]

    def finish_search(self, *, stop_reason="agent_finished"):
        search = self.search
        if search is None:
            raise ValueError("先调用 begin_search")
        if "candidate" in self._round().work:
            raise ValueError("先评价待提交的候选")
        state = self.snapshot["state"]
        context, policy = search["context"], search["policy"]
        result = {"plan": search["best_plan"], "weights": search["best_weights"],
                  "initial_weights": policy.weights, "policy_version": policy.version,
                  "trace": retained_changes(search["trace"], search["best_plan"]),
                  "stop_reason": search.get("stop_reason", stop_reason),
                  "attempts": search["attempt"], "evaluations": search["attempt"],
                  "utility": search["best_result"]["utility"],
                  "last_candidate_feedback": search.get("last_candidate_feedback"),
                  "last_weight_feedback": search.get("last_weight_feedback")}
        if search.get("quality_targets"):
            result.update(quality_targets=search["quality_targets"], task_event=search["event"], initial_plan=search["initial_plan"],
                          baseline=search["baseline"], evaluation=search["best_result"],
                          quality_gaps=quality_gaps(search["best_result"], search["quality_targets"]))
        initialization = search["initialization"]
        initialization["phase_final_weights"] = _phase_weights(result["weights"])
        _save_weights(search["weights_path"], initialization)
        state["planning_context"] = context.to_dict()
        state["single_decision"] = decision_result(
            context, result, search["scenario"], int(state.get("year", 2025)),
            scenario_weights=state["scenario_mcda_weights"], weight_initialization=initialization)
        state.pop("single_search", None)
        self.store.save(self.workflow.namespace, self.run_id, self.snapshot)
        self.search = None
        return self._advance()

    def tools(self):
        begin_tool = AgentTool("begin_search", "进入分阶段搜索并评分共同起点", EmptyInput, self.begin_search)
        return [
            AgentTool("advance_stage", "执行当前的任务准备、感知、筛查、赋权、证据写入或复核", EmptyInput, self.advance),
            begin_tool,
            AgentTool("inspect_coverage", "检查覆盖与可替换车位", StageInput,
                      lambda stage: self._round().inspect_coverage(stage)),
            AgentTool("inspect_demand", "检查 OD 分区需求缺口", StageInput,
                      lambda stage: self._round().inspect_demand(stage)),
            AgentTool("inspect_grid", "检查接网距离", StageInput,
                      lambda stage: self._round().inspect_grid(stage)),
            AgentTool("read_planning_evidence", "读取本轮绑定的车位评价证据", EvidenceInput,
                      lambda **kw: self._round().read_evidence(**kw)),
            AgentTool("list_replacement_options", "按阶段、分区和 offset 分页查看已选及可用车位的空间特征和服务贡献", ReplacementOptionsInput,
                      self.list_replacement_options),
            AgentTool("adjust_weights", "调整三个阶段的五维权重；仅形成新的布局时提交候选", WeightInput,
                      lambda **kw: self.modify("weights", **kw)),
            AgentTool("swap_stages", "交换两个已选车位的阶段", SwapInput,
                      lambda **kw: self.modify("swap", **kw)),
            AgentTool("replace_candidate", "同阶段换点，可用 additional 再给一对不同车位共同提交一次评价", ReplaceInput,
                      lambda **kw: self.modify("replace", **kw)),
            AgentTool("evaluate_candidate", "评价候选并保留表现更好的方案", EmptyInput, self.evaluate_candidate),
            AgentTool("finish_search", "提交最佳方案，随后继续到复核", EmptyInput, self.finish_search),
        ]


def run_single(runtime, run_id, initial=None, review_response=None, model=None):
    task = SingleTask(runtime, run_id, initial, review_response)
    if task.snapshot and task.snapshot["status"] == "completed":
        return task.snapshot
    if task.snapshot.get("pending_review") and review_response is None:
        return task.snapshot
    instruction = (task.snapshot.get("state") or initial)["global_instruction"]
    if instruction.get("planning_method") != "optimize":
        raise ValueError("单 Agent 使用分阶段搜索入口")
    model = model or create_planning_model(instruction.get("planning_model"), instruction.get("planning_provider"))

    def section():
        return "planning" if task.next_stage in {"MultiScenarioEvaluation", "PhasedDecisionMaking", "MemoryUpdate", "Review"} else "workflow"

    class ControllerModel:
        def __getattr__(self, name):
            return getattr(model, name)

        def complete(self, messages, tools):
            search = task.search
            active = bool(search and task.next_stage == "PhasedDecisionMaking")
            if active and search.get("quality_targets"):
                used = search.setdefault("proposal_usage", {"calls": 0, "input_tokens": 0})
                counter = getattr(model, "count_input_tokens", None)
                estimate = counter(messages, tools) if callable(counter) else 0
                cap_calls = instruction.get("planning_max_model_calls")
                cap_tokens = instruction.get("planning_max_input_tokens")
                reached = not quality_gaps(search["best_result"], search["quality_targets"])
                exhausted = ((cap_calls is not None and used["calls"] >= cap_calls) or
                             (cap_tokens is not None and (used["input_tokens"] >= cap_tokens or
                                                        used["input_tokens"] + estimate > cap_tokens)))
                if reached or exhausted:
                    search["stop_reason"] = "quality_target_met" if reached else "planning_budget_exhausted"
                    task._save_search()
                    return {"message": {"role": "assistant", "content": None, "tool_calls": [{
                        "id": f"close-{search['scenario']}-{search['attempt']}", "type": "function",
                        "function": {"name": "finish_search", "arguments": "{}"}}]}}
            with usage_section(section()):
                response = model.complete(messages, tools)
            if active and search.get("quality_targets"):
                used["calls"] += 1
                used["input_tokens"] += response.get("usage", {}).get("prompt_tokens") or 0
                task._save_search()
            return response
    session_id = f"{run_id}/single-controller/{len(task.snapshot.get('events', []))}"
    model_limit = instruction.get("max_model_calls") or 600
    tool_limit = instruction.get("max_tool_calls") or 1000
    # 一次完整任务使用一个控制会话。
    spec = AgentSpec(
        "SingleAgent",
        "你是本次规划唯一控制者。只调用给出的业务工具。"
        "连续调用 advance_stage，按返回的 next_stage 推进。"
        "遇到 PhasedDecisionMaking 时调用 begin_search，"
        "用诊断工具选择候选，合法修改后由工具自动评价，用 finish_search 提交。"
        "根据当前权重和最近候选的逐阶段分项差值自主提出下一组权重。"
        "increase 表示需提高，decrease 表示需降低。车位按编号分列，已选和可用车位之间没有配对关系。当前贡献按累计布局分摊，服务系数只描述车位到目标分区的距离衰减。参考已评分操作，勿重复已否决动作。"
        "在修改工具的reason中简述理由。采纳经验时填写experience_id。"
        "调权首次未形成新布局时，可根据反馈用不同权重重试。当前候选轮暂停调权时，"
        "结合历史经验和评价反馈自主选择交换或换点的车位，可调用 list_replacement_options 查看车位事实。"
        "提交后继续推进到 Review。每次复核后按 next_stage 继续；有下一个情景就重新赋权和搜索。"
        "只在 completed 或 awaiting_review 时输出最终 reason。"
        "工具参数严格按结构填写，一次只调用一个工具。",
        PlanExplanation, max_calls=model_limit, compact_evidence=True)
    def validate_complete(output):
        if not task.snapshot or task.snapshot["status"] not in {"completed", "awaiting_review"}:
            action = "begin_search 或后续规划工具" if task.next_stage == "PhasedDecisionMaking" else "advance_stage"
            raise ValueError(f"流程进行中，下一阶段为 {task.next_stage}，请调用 {action} 继续")

    def context_progress():
        state = (task.snapshot or {}).get("state") or {}
        search = task.search
        progress = {"next_stage": task.next_stage, "scenario": state.get("scenario"),
                    "scenarios_completed": list(state.get("scenario_results", {}))}
        if search is not None:
            tools = task._round()
            proposal = tools.work
            finished = ((search.get("quality_targets") and not quality_gaps(search["best_result"], search["quality_targets"]))
                        or search["attempt"] >= search["max_evaluations"]
                        or search["stalled"] >= search["policy"].stop_after)
            if search.get("quality_targets") and not finished:
                progress.update(quality_gaps=quality_gaps(search["best_result"], search["quality_targets"]),
                                stages=tools.proposal_stages, swappable_stages=tools.swappable_stages)
            progress.update(quotas=search["context"].quotas,
                            eligible_count=len(search["context"].candidates),
                            best_utility=search["best_result"]["utility"], attempt=search["attempt"],
                            evaluations_left=search["max_evaluations"] - search["attempt"],
                            consecutive_no_improvement=search["stalled"],
                            weights_blocked=tools.weights_blocked(),
                            planning_experiences=tools.offered_experiences if not finished else [],
                            pending_operation=(proposal.get("candidate") or {}).get("operator"),
                            next_action=("evaluate_candidate" if proposal.get("candidate") else
                                         "finish_search" if finished else "inspect_or_modify"),
                            **tools.feedback_context())
        else:
            progress["next_action"] = "begin_search" if task.next_stage == "PhasedDecisionMaking" else "advance_stage"
        return progress

    tools = task.tools()
    tool_names = {tool.name for tool in tools}

    def omit_unavailable_tools():
        if task.snapshot and task.snapshot["status"] in {"completed", "awaiting_review"}:
            return tool_names
        if task.next_stage != "PhasedDecisionMaking":
            return tool_names - {"advance_stage"}
        if task.search is None:
            return tool_names - {"begin_search"}
        round_tools = task._round()
        if round_tools.work.get("candidate") is not None:
            return tool_names - {"evaluate_candidate"}
        if ((task.search.get("quality_targets") and not quality_gaps(task.search["best_result"], task.search["quality_targets"]))
                or task.search["attempt"] >= task.search["max_evaluations"]
                or task.search["stalled"] >= task.search["policy"].stop_after):
            return tool_names - {"finish_search"}
        omitted = {"advance_stage", "begin_search", "evaluate_candidate", *round_tools.omitted_search_tools()}
        if not round_tools.swappable_stages:
            omitted.add("swap_stages")
        if not round_tools.can_replace:
            omitted.add("replace_candidate")
        if not round_tools._has_layout_operations():
            omitted.add("list_replacement_options")
        return omitted

    AgentRunner(ControllerModel(), task.store).run(
        spec, {"scenarios": instruction.get("scenarios") or [instruction["scenario"]], "next_stage": task.next_stage},
        tools, session_id, budget=CallBudget(max_model_calls=model_limit, max_tool_calls=tool_limit),
        accept_output=validate_complete, context_progress=context_progress, omit_tools=omit_unavailable_tools,
        tool_section=section)
    return task.snapshot
