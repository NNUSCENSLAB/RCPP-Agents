"""使用已配置的模型生成规划权重与可审查策略。"""
from __future__ import annotations
import json
import os
from pathlib import Path
from time import perf_counter


class PlanningModel:
    def __init__(self, model=None, provider=None, input_usd_per_million=None, output_usd_per_million=None, ledger_path=None):
        from configs.config import get_provider_api_key
        from openai import OpenAI
        self.model = model or os.getenv("RCPP_GENERAL_MODEL")
        self.provider = provider or os.getenv("RCPP_GENERAL_PROVIDER", "siliconflow")
        if not self.model:
            raise ValueError("模型规划须通过--model或RCPP_GENERAL_MODEL明确模型名称")
        key = get_provider_api_key(self.provider)
        if not key:
            raise ValueError("指定Provider的API凭据未配置")
        urls = {"siliconflow": "https://api.siliconflow.cn/v1", "openai": "https://api.openai.com/v1",
                "deepseek": "https://api.deepseek.com/v1"}
        url = os.getenv("RCPP_GENERAL_BASE_URL") or urls.get(self.provider)
        if not url:
            raise ValueError("自定义Provider须配置RCPP_GENERAL_BASE_URL")
        self.client = OpenAI(api_key=key, base_url=url, timeout=60, max_retries=0)
        self.prices = (input_usd_per_million, output_usd_per_million)
        if any(p is not None and p < 0 for p in self.prices):
            raise ValueError("模型单价须非负")
        self.calls = []
        self.ledger_path = Path(ledger_path) if ledger_path else None

    def __call__(self, request):
        kind = request["kind"]
        contract = {
            "plan": "返回weights（三阶段、每阶段五维权重）或plan（三阶段泊位标识数组），以及reason。weights顺序为social,traffic,technical,economic,policy。遵守指定operator，swap仅交换两个阶段各一个泊位，replace仅替换一个阶段一个泊位。",
            "policy": "返回可改策略字段：weights、operators、switch_after、stop_after、weight_step、guidance、hypothesis、tool_guidance。tool_guidance使用工具名称映射文本指导。switch_after在1至5，stop_after大于switch_after且不超过10。禁止写入任务标识、泊位标识或评价参数。",
            "scenario_policy": ("返回 {\"scenarios\": {情景名: 提议}}。提议遵循用户请求中的proposal_schema。"
                                "transfers 是该情景拟采用的完整分阶段权重转移列表，省略沿用现行转移。"
                                "experience 最多一条，描述同起始布局上两种操作的顺序，并使用给定条件字段。"
                                "根据逐阶段候选反馈提出修改，避免复述已评分的布局，省略没有依据的情景。"
                                "只描述可跨分区复用的做法，禁止写入具体车位标识、评价权重或配额。"),
            "ahp": "返回matrices（三阶段、每阶段5乘5的Saaty成对比较矩阵）与reason。指标顺序social,traffic,technical,economic,policy。矩阵正值、对角线1、互为倒数、判断范围1/9至9。",
        }[kind]
        response = self._request([
            {"role": "system", "content": "你负责城市路侧充电设施分阶段规划。仅输出JSON。评价标准与建设名额保持固定。" + contract},
            {"role": "user", "content": json.dumps(request, ensure_ascii=False)}], kind=kind, structured=True)
        data = response["data"]
        if kind in {"policy", "scenario_policy"}:
            return data
        return {**data, "usage": response["usage"]}

    def complete(self, messages, tools):
        """使用模型原生工具调用协议返回下一步行动。"""
        return self._request(messages, tools=tools, kind="agent")

    def _request(self, messages, *, kind, tools=None, structured=False):
        row = {"kind": kind, "model": self.model, "provider": self.provider,
               "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": None, "status": "failed"}
        start = perf_counter()
        try:
            kwargs = {"model": self.model, "temperature": 0, "messages": messages}
            if tools:
                kwargs.update(tools=tools, tool_choice="auto")
            if structured:
                kwargs["response_format"] = {"type": "json_object"}
            from rcpp_core.task_usage import model_call
            with model_call("planning_" + kind) as usage:
                response = self.client.chat.completions.create(**kwargs)
                if response.usage:
                    usage.update(input_tokens=response.usage.prompt_tokens, output_tokens=response.usage.completion_tokens)
            if response.usage:
                row.update(prompt_tokens=response.usage.prompt_tokens, completion_tokens=response.usage.completion_tokens)
                if all(p is not None for p in self.prices):
                    row["cost_usd"] = sum(row[k] * p for k, p in zip(("prompt_tokens", "completion_tokens"), self.prices)) / 1e6
            message = response.choices[0].message
            assistant = {"role": "assistant", "content": message.content}
            tool_calls = getattr(message, "tool_calls", None)
            if tool_calls:
                assistant["tool_calls"] = [{"id": call.id, "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments}}
                    for call in tool_calls]
            data = json.loads(message.content) if structured else None
            row["status"] = "completed"
            return {"message": assistant, "data": data,
                    "usage": {k: row[k] for k in ("prompt_tokens", "completion_tokens", "cost_usd")}}
        finally:
            row["elapsed_ms"] = (perf_counter() - start) * 1000
            self.calls.append(row)
            if self.ledger_path:
                self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with self.ledger_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def summary(self, start=0):
        calls = self.calls[start:]
        return {"model_calls": len(calls), "failed_calls": sum(c["status"] != "completed" for c in calls),
                "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                "completion_tokens": sum(c["completion_tokens"] for c in calls),
                "cost_usd": sum(c["cost_usd"] for c in calls) if all(c["cost_usd"] is not None for c in calls) else None,
                "pricing": "configured" if all(p is not None for p in self.prices) else "not_configured"}


class LocalQwenPlanningModel:
    """在同一块 GPU 上为两个规划控制器提供原生工具调用。"""

    provider = "local-qwen3"
    prices = (None, None)

    def __init__(self, model, ledger_path=None):
        self.model = model or os.environ["RCPP_SEMANTIC_QWEN3_BASE"]
        self.ledger_path = ledger_path
        self.calls = []
        self._bundle = None
        self._tokenizer = None
        self.max_output_tokens = 640
        config = json.loads((Path(self.model) / "config.json").read_text(encoding="utf-8"))
        self.input_token_budget = int(config["max_position_embeddings"]) - self.max_output_tokens

    def _get_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model, local_files_only=True)
        return self._tokenizer

    def _prompt(self, messages, tools):
        native = []
        for message in messages:
            row = {k: v for k, v in message.items() if k != "tool_calls"}
            if message.get("tool_calls"):
                row["tool_calls"] = [{"type": "function", "function": {
                    "name": call["function"]["name"], "arguments": json.loads(call["function"]["arguments"])}}
                    for call in message["tool_calls"]]
            native.append(row)
        return self._get_tokenizer().apply_chat_template(native, tools=tools, tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)

    def count_input_tokens(self, messages, tools):
        return len(self._get_tokenizer()(self._prompt(messages, tools)).input_ids)

    def complete(self, messages, tools):
        import re
        import torch
        from rcpp_core.task_usage import model_call

        tokenizer = self._get_tokenizer()
        if self._bundle is None:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(
                self.model, local_files_only=True, torch_dtype=torch.bfloat16, device_map="cuda:0")
            self._bundle = tokenizer, model.eval()
        _, model = self._bundle
        prompt = self._prompt(messages, tools)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        count = inputs.input_ids.shape[-1]
        with model_call("local_qwen_planning", count) as usage, torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=self.max_output_tokens,
                                    pad_token_id=tokenizer.eos_token_id)
            ids = output[0, count:]
            usage["output_tokens"] = len(ids)
        raw = tokenizer.decode(ids, skip_special_tokens=True).strip()
        if "</think>" in raw:
            raw = raw.rsplit("</think>", 1)[1].strip()
        message = {"role": "assistant", "content": raw}
        calls = []
        for i, body in enumerate(re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", raw, re.DOTALL)):
            value = json.loads(body)
            calls.append({"id": f"local-{len(self.calls)}-{i}", "type": "function", "function": {
                "name": value["name"], "arguments": json.dumps(value.get("arguments", {}), ensure_ascii=False)}})
        if calls:
            message.update(content=None, tool_calls=calls)
        self.calls.append((count, len(ids)))
        return {"message": message, "usage": {"prompt_tokens": count, "completion_tokens": len(ids), "cost_usd": None}}

    def summary(self):
        return {"model_calls": len(self.calls), "prompt_tokens": sum(item[0] for item in self.calls),
                "completion_tokens": sum(item[1] for item in self.calls), "cost_usd": None}


def create_planning_model(model=None, provider=None, *, ledger_path=None):
    if provider == "local-qwen3":
        return LocalQwenPlanningModel(model, ledger_path)
    return PlanningModel(model, provider, ledger_path=ledger_path)
