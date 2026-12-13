# -*- coding: utf-8 -*-
"""
Scene and semantic memory inference package.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

from rcpp_core.memory_schema import (
    build_memory_metadata,
    quality_score,
    validate_scene_memory,
    validate_semantic_memory,
)
from rcpp_core.model_registry import ModelDeployment, SEMANTIC_REASONING_MODEL
from rcpp_core.prompts import SCENE_SYSTEM_PROMPT, SEMANTIC_SYSTEM_PROMPT
from rcpp_core.semantic_rules import (
    deterministic_semantic_memory,
    derive_semantic_facts,
    extract_statistical_summary,
    validate_semantic_against_rules,
)

logger = logging.getLogger(__name__)


def _start_runtime_measurement() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass
    return time.perf_counter()


def _finish_runtime_measurement(started_at: float) -> Dict[str, Any]:
    result: Dict[str, Any] = {"latency_ms": round((time.perf_counter() - started_at) * 1000, 3)}
    try:
        import torch

        if torch.cuda.is_available():
            result["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 3)
    except Exception:
        pass
    return result


def _load_records(path: str) -> List[Dict[str, Any]]:
    source = Path(path)
    if source.suffix.lower() == ".jsonl":
        with source.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with source.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError(f"Inference dataset must be a JSON array or JSONL: {path}")
    return value


def _first_user_content(item: Dict[str, Any]) -> str:
    messages = item.get("messages") or item.get("conversations") or []
    for message in messages:
        if (message.get("role") or message.get("from")) in {"user", "human"}:
            return str(message.get("content", message.get("value", "")))
    raise ValueError("Inference record has no user message")


def _complete_records(records, predict):
    results = [None] * len(records)
    prompts = {}
    for i, record in enumerate(records):
        try:
            prompts[i] = next(record)
        except StopIteration as done:
            results[i] = done.value
    while prompts:
        responses = predict(list(prompts.values()))
        if len(responses) != len(prompts):
            raise ValueError("The model returned a different number of results than inputs.")
        for i, response in zip(list(prompts), responses):
            try:
                prompts[i] = (records[i].throw(response) if isinstance(response, Exception)
                              else records[i].send(response))
            except StopIteration as done:
                results[i] = done.value
                del prompts[i]
    return results


def _generated_lengths(rows, eos, pad):
    endings = set(eos if isinstance(eos, (list, tuple)) else [eos])
    lengths = []
    for row in rows.tolist():
        end = next((i + 1 for i, token in enumerate(row) if token in endings), None)
        lengths.append(end if end is not None else sum(token != pad for token in row))
    return lengths


def _generate_batch(model, inputs, kind, *, tokenizer, max_new_tokens, **generation_options):
    import torch
    from rcpp_core.task_usage import model_call

    input_tokens = int(inputs["attention_mask"].sum().item())
    with model_call(kind, input_tokens) as usage, torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            **generation_options,
        )
        generated = output[:, inputs["input_ids"].shape[-1]:]
        usage["output_tokens"] = sum(_generated_lengths(generated, tokenizer.eos_token_id, tokenizer.pad_token_id))
        usage["batch_size"] = int(inputs["input_ids"].shape[0])
    return generated


def _scene_predict_many(prompts, model, processor, tokenizer):
    from qwen_vl_utils import process_vision_info

    processor.tokenizer.padding_side = "left"
    texts, images, videos, positions = [], [], [], []
    responses = [None] * len(prompts)
    for i, messages in enumerate(prompts):
        try:
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
        except (OSError, ValueError) as exc:
            responses[i] = exc
            continue
        positions.append(i)
        texts.append(text)
        images.extend(image_inputs or [])
        videos.extend(video_inputs or [])
    if positions:
        inputs = processor(text=texts, images=images or None, videos=videos or None,
                           padding=True, return_tensors="pt").to("cuda")
        generated = _generate_batch(model, inputs, "scene", tokenizer=tokenizer,
                                    max_new_tokens=512, repetition_penalty=1.2)
        decoded = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for i, text in zip(positions, decoded):
            responses[i] = text.strip()
    return responses


def _semantic_predict_many(prompts, model, tokenizer, max_new_tokens, max_length, *,
                           system_prompt=SEMANTIC_SYSTEM_PROMPT):
    import torch

    tokenizer.padding_side = "left"
    messages = [[{"role": "system", "content": system_prompt},
                 {"role": "user", "content": prompt}] for prompt in prompts]
    texts = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = {key: value.to(device) for key, value in inputs.items()}
    generated = _generate_batch(model, inputs, "semantic", tokenizer=tokenizer, max_new_tokens=max_new_tokens)
    return [value.strip() for value in tokenizer.batch_decode(generated, skip_special_tokens=True)]


def _scene_predict(messages: List[Dict], model, processor, tokenizer) -> str:
    """
    Run one vision-language decode and return the generated text string only.
    """
    import torch
    from qwen_vl_utils import process_vision_info

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = cast(
        Tuple[Any, Any],
        process_vision_info(messages),
    )
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")
    from rcpp_core.task_usage import model_call
    with model_call("scene", inputs.input_ids.shape[-1]) as usage, torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            repetition_penalty=1.2,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        usage["output_tokens"] = int(generated_ids.shape[-1] - inputs.input_ids.shape[-1])
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return output_text[0].strip()


def _extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """
    Locate the first balanced brace block in text and load it as JSON or return None.
    """
    start_idx = text.find("{")
    if start_idx == -1:
        return None
    brace_count = 0
    end_idx = start_idx
    for i in range(start_idx, len(text)):
        if text[i] == "{":
            brace_count += 1
        elif text[i] == "}":
            brace_count -= 1
            if brace_count == 0:
                end_idx = i
                break
    if brace_count != 0:
        return None
    json_str = text[start_idx: end_idx + 1]
    try:
        value = json.loads(json_str)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def _repair_semantic_with_general_provider(
    facts: Dict[str, Any], fallback: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """Optionally ask the configured text model to rewrite prose, never facts."""
    enabled = os.getenv(
        "RCPP_SEMANTIC_REPAIR_WITH_GENERAL",
        os.getenv("RCPP_SEMANTIC_REPAIR_WITH_DEEPSEEK", "false"),
    )
    if enabled.lower() not in {"1", "true", "yes"}:
        return None
    from configs.config import get_provider_api_key, provider_for_model

    model = os.getenv("RCPP_GENERAL_MODEL", "deepseek-chat")
    provider = provider_for_model(model)
    api_key = get_provider_api_key(provider)
    if not api_key:
        logger.warning("Semantic repair requested but the %s API key is not set", provider)
        return None
    try:
        import httpx

        response = httpx.post(
            os.getenv(
                "RCPP_GENERAL_BASE_URL",
                "https://api.deepseek.com/chat/completions"
                if provider == "deepseek"
                else "https://api.openai.com/v1/chat/completions",
            ),
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "temperature": 0,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Rewrite the four semantic-memory explanation strings. Return JSON only. "
                            "Copy rule_facts, rps_id, bsv_image and all numeric evidence exactly."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"rule_facts": facts, "safe_template": fallback}, ensure_ascii=False
                        ),
                    },
                ],
            },
            timeout=30.0,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        repaired = _extract_json_from_text(content)
        if repaired is None:
            return None
        repaired.setdefault("rps_id", fallback["rps_id"])
        repaired.setdefault("bsv_image", fallback.get("bsv_image"))
        return repaired
    except Exception as exc:
        logger.warning("General-provider semantic repair failed; using deterministic fallback: %s", exc)
        return None


def _parse_and_validate_scene_json(
    text: str, sample_id: int
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """
    Try strict JSON on the full string, else extract the first object for logging by sample_id.
    """
    try:
        value = json.loads(text)
        return (value, True) if isinstance(value, dict) else (None, False)
    except json.JSONDecodeError:
        obj = _extract_json_from_text(text)
        if obj is not None:
            logger.warning("Sample %s: JSON extracted from mixed content", sample_id)
            return obj, True
        logger.error("Sample %s: Failed to parse JSON; raw head: %r", sample_id, text[:200])
        return None, False


def _semantic_generate_one(
    model, tokenizer, user_content: str, max_new_tokens: int, max_length: int
) -> str:
    """
    Generate one assistant reply from user_content using the semantic system prompt.
    """
    import torch

    messages = [
        {"role": "system", "content": SEMANTIC_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=max_length)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = {k: v.to(device) for k, v in inputs.items()}
    from rcpp_core.task_usage import model_call
    with model_call("semantic", inputs["input_ids"].shape[-1]) as usage, torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        usage["output_tokens"] = int(outputs.shape[-1] - inputs["input_ids"].shape[-1])
    gen_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def _pretrained_location_kwargs(path: str) -> Dict[str, Any]:
    return {"local_files_only": True} if Path(path).expanduser().exists() else {}


def _load_scene_bundle(base_path: str, adapter_path: str, family: str = "auto"):
    """
    Load the fine-tuned MLLM along with image processor and tokenizer for multimodal scene understanding tasks.
    """
    import torch
    from peft.peft_model import PeftModel
    import transformers
    from transformers import AutoProcessor, AutoTokenizer, GenerationConfig

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    logger.info("Loading scene VL base: %s", base_path)
    location_kwargs = _pretrained_location_kwargs(base_path)
    tokenizer = AutoTokenizer.from_pretrained(
        base_path, use_fast=False, trust_remote_code=True, **location_kwargs
    )
    processor = AutoProcessor.from_pretrained(base_path, trust_remote_code=True, **location_kwargs)
    if family == "qwen2_5_vl":
        model_class = transformers.Qwen2_5_VLForConditionalGeneration
    else:
        model_class = getattr(transformers, "AutoModelForImageTextToText", None)
        if model_class is None:
            model_class = getattr(transformers, "Qwen3VLForConditionalGeneration", None)
        if model_class is None:
            raise RuntimeError("Qwen3-VL requires transformers>=4.57")
    base_model = model_class.from_pretrained(
        base_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        **location_kwargs,
    )
    model = base_model
    if adapter_path:
        logger.info("Loading scene adapter: %s", adapter_path)
        model = PeftModel.from_pretrained(
            base_model,
            adapter_path,
            torch_dtype=torch.bfloat16,
            **_pretrained_location_kwargs(adapter_path),
        )
    model.eval()
    gen_cfg = cast(GenerationConfig, model.generation_config)
    gen_cfg.do_sample = False
    gen_cfg.temperature = 0.2
    gen_cfg.top_p = 0.8
    gen_cfg.num_beams = 2
    return model, processor, tokenizer


def _load_semantic_bundle(base_path: str, adapter_path: str):
    """Load a text model and its tokenizer, with an adapter when selected."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    logger.info("Loading semantic LM base: %s", base_path)
    location_kwargs = _pretrained_location_kwargs(base_path)
    tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True, **location_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        base_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        **location_kwargs,
    )
    model = base_model
    if adapter_path:
        from peft.peft_model import PeftModel

        logger.info("Loading semantic adapter: %s", adapter_path)
        model = PeftModel.from_pretrained(
            base_model,
            adapter_path,
            torch_dtype=torch.bfloat16,
            **_pretrained_location_kwargs(adapter_path),
        )
    model.eval()
    return model, tokenizer


def run_scene_inference_file(
    input_file: str,
    output_file: str,
    base_path: str,
    adapter_path: str,
    bundle_cache: Dict[Tuple[str, str], Tuple[Any, Any, Any]],
    deployment: Optional[ModelDeployment] = None,
    *, batch_size: int = 1,
) -> None:
    """
    Loop a JSON array of image and conversation items through the MLLM for scene memory inference.
    Append parsed scene JSON or an error string per item, reuse bundle_cache for model load, write output_file.
    """
    key = (base_path, adapter_path)
    if key not in bundle_cache:
        bundle_cache[key] = _load_scene_bundle(
            base_path, adapter_path, deployment.family if deployment else "auto"
        )
    model, processor, tokenizer = bundle_cache[key]

    test_dataset = _load_records(input_file)

    def scene_record(i, item):
        try:
            runtime_started = _start_runtime_measurement()
            images = item.get("images") or []
            image_path = item.get("image") or (images[0] if images else "")
            if not image_path:
                raise ValueError("Scene inference record has no image")
            input_conversations = item.get("conversations") or [
                {"from": "human", "value": _first_user_content(item)}
            ]
            user_prompt_raw = _first_user_content(item)
            user_text = user_prompt_raw.replace("<image>", "").strip()
            messages = [
                {"role": "system", "content": [{"type": "text", "text": SCENE_SYSTEM_PROMPT}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text", "text": user_text},
                    ],
                },
            ]
            response = ""
            pred_json: Optional[Dict[str, Any]] = None
            validation_errors: list[str] = []
            for attempt in range(2):
                response = yield messages
                pred_json, is_valid = _parse_and_validate_scene_json(response, i + 1)
                validation_errors = (
                    validate_scene_memory(pred_json) if is_valid and pred_json is not None else ["invalid JSON"]
                )
                if not validation_errors:
                    break
                if attempt == 0:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": response}],
                        }
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": [{
                                "type": "text",
                                "text": "Return corrected JSON only. Validation errors: "
                                + "; ".join(validation_errors),
                            }],
                        }
                    )
            # Do not copy a gold assistant label from ms-swift test JSONL.
            result_item = {
                "image": image_path,
                "conversations": [dict(input_conversations[0])],
                "metadata": dict(item.get("metadata") or {}),
            }
            if pred_json is not None and not validation_errors:
                model_info = deployment or ModelDeployment(
                    key="custom_scene", kind="scene", base_model=base_path, adapter_path=adapter_path
                )
                pred_json["_meta"] = build_memory_metadata(
                    base_model=model_info.base_model,
                    adapter_version=model_info.adapter_version,
                    quality=quality_score("scene", [], pred_json),
                    evidence_source=model_info.evidence_source,
                )
                pred_json["_meta"]["runtime"] = _finish_runtime_measurement(runtime_started)
                result_item["conversations"].append(
                    {"from": "gpt", "value": json.dumps(pred_json, ensure_ascii=False)}
                )
            else:
                err = json.dumps(
                    {
                        "error": "Scene output failed validation after retry",
                        "validation_errors": validation_errors,
                        "requires_human_review": True,
                        "raw_output": response[:500] if response else "",
                    },
                    ensure_ascii=False,
                )
                result_item["conversations"].append({"from": "gpt", "value": err})
            return result_item
        except Exception as e:
            logger.exception("Scene sample %s failed: %s", i + 1, e)
            return {
                "image": item.get("image", ""),
                "metadata": dict(item.get("metadata") or {}),
                "conversations": item.get("conversations", [])[:1]
                + [{"from": "gpt", "value": json.dumps({"error": str(e)}, ensure_ascii=False)}],
            }

    def predict(prompts):
        if batch_size == 1:
            try:
                return [_scene_predict(prompts[0], model, processor, tokenizer)]
            except Exception as exc:
                return [exc]
        return _scene_predict_many(prompts, model, processor, tokenizer)

    inference_results = []
    for start in range(0, len(test_dataset), batch_size):
        records = [scene_record(i, test_dataset[i]) for i in range(start, min(start + batch_size, len(test_dataset)))]
        inference_results.extend(_complete_records(records, predict))

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(inference_results, f, indent=2, ensure_ascii=False)
    logger.info("Scene inference saved: %s (%s items)", output_file, len(inference_results))


def run_semantic_inference_file(
    input_file: str,
    output_file: str,
    base_path: str,
    adapter_path: str,
    bundle_cache: Dict[Tuple[str, str], Tuple[Any, Any]],
    max_new_tokens: int = 256,
    max_length: int = 1024,
    deployment: Optional[ModelDeployment] = None,
    evaluation_mode: bool = False,
    *, batch_size: int = 1,
) -> None:
    """
    Loop a JSON array of records with a first user message through the LLM for semantic memory inference.
    """
    key = (base_path, adapter_path)
    if key not in bundle_cache:
        bundle_cache[key] = _load_semantic_bundle(base_path, adapter_path)
    model, tokenizer = bundle_cache[key]

    from rcpp_core.semantic_rules import SEMANTIC_REASONING_SYSTEM_PROMPT, semantic_reasoning_prompt
    reasoning_only = deployment is not None and deployment.key == SEMANTIC_REASONING_MODEL
    data = _load_records(input_file)

    def reasoning_record(item):
        started = _start_runtime_measurement()
        user_msg = _first_user_content(item)
        summary = extract_statistical_summary(user_msg)
        memory = deterministic_semantic_memory(summary)
        facts = memory["rule_facts"]
        response = yield semantic_reasoning_prompt(facts["labels"], facts["evidence"].get("employment_activity_score"))
        decoded = _extract_json_from_text(response)
        reasoning = decoded.get("semantic_reasoning") if decoded else None
        valid = isinstance(reasoning, str) and bool(reasoning.strip())
        memory["semantic_reasoning"] = reasoning.strip() if valid else None
        memory["_meta"] = build_memory_metadata(
            base_model=deployment.base_model,
            adapter_version=deployment.adapter_version,
            quality=quality_score("semantic", [], memory),
            evidence_source="rules_with_model_reasoning" if valid else "deterministic_rules",
        )
        memory["_meta"]["runtime"] = _finish_runtime_measurement(started)
        return {
            "metadata": dict(item.get("metadata") or {}),
            "messages": [{"role": "user", "content": user_msg},
                         {"role": "assistant", "content": json.dumps(memory, ensure_ascii=False)}],
        }

    def semantic_record(idx, item):
        runtime_started = _start_runtime_measurement()
        user_msg = _first_user_content(item)
        summary = extract_statistical_summary(user_msg)
        facts = derive_semantic_facts(summary)
        base_user_msg = user_msg.split("【Rule Facts", 1)[0].rstrip()
        grounded_user_msg = (
            f"{base_user_msg}\n\n【Rule Facts - copy exactly】\n"
            f"{json.dumps(facts, ensure_ascii=False, indent=2)}\n\n/no_think"
        )
        response = ""
        parsed: Optional[Dict[str, Any]] = None
        validation_errors: list[str] = []
        for attempt in range(2):
            prompt = grounded_user_msg
            if attempt:
                prompt += (
                    "\n\nPrevious response was invalid. Return corrected JSON only. Errors: "
                    + "; ".join(validation_errors)
                )
            response = yield prompt
            parsed = _extract_json_from_text(response)
            if parsed is not None:
                parsed.setdefault("rps_id", str(summary.get("rps_id") or ""))
                parsed.setdefault("bsv_image", summary.get("bsv_image"))
            validation_errors = (
                validate_semantic_memory(parsed) + validate_semantic_against_rules(parsed, summary)
                if parsed is not None
                else ["invalid JSON"]
            )
            if not validation_errors:
                break

        used_fallback = bool(validation_errors or parsed is None)
        used_general_repair = False
        if used_fallback and evaluation_mode:
            parsed = parsed or {
                "error": "Semantic output failed validation after retry",
                "raw_output": response[:500],
            }
            parsed["validation_errors"] = validation_errors
        elif used_fallback:
            logger.warning("Semantic sample %s used deterministic fallback: %s", idx + 1, validation_errors)
            safe_fallback = deterministic_semantic_memory(summary)
            repaired = _repair_semantic_with_general_provider(facts, safe_fallback)
            if repaired is not None:
                repair_errors = validate_semantic_memory(repaired) + validate_semantic_against_rules(
                    repaired, summary
                )
                parsed = repaired if not repair_errors else safe_fallback
                used_general_repair = not repair_errors
            else:
                parsed = safe_fallback
        model_info = deployment or ModelDeployment(
            key="custom_semantic", kind="semantic", base_model=base_path, adapter_path=adapter_path
        )
        parsed["_meta"] = build_memory_metadata(
            base_model=model_info.base_model,
            adapter_version=model_info.adapter_version,
            quality=quality_score("semantic", validation_errors if used_fallback else [], parsed),
            evidence_source=(
                "raw_model_invalid"
                if evaluation_mode and used_fallback
                else "deterministic_rules+general_provider_repair"
                if used_general_repair
                else "deterministic_rules"
                if used_fallback
                else model_info.evidence_source
            ),
        )
        parsed["_meta"]["runtime"] = _finish_runtime_measurement(runtime_started)
        pred = json.dumps(parsed, ensure_ascii=False)
        return {
            "metadata": dict(item.get("metadata") or {}),
            "messages": [{"role": "user", "content": user_msg}, {"role": "assistant", "content": pred}],
        }

    def predict(prompts):
        if reasoning_only:
            return _semantic_predict_many(
                prompts, model, tokenizer, max_new_tokens, max_length,
                system_prompt=SEMANTIC_REASONING_SYSTEM_PROMPT,
            )
        if batch_size == 1:
            return [_semantic_generate_one(model, tokenizer, prompts[0], max_new_tokens, max_length)]
        return _semantic_predict_many(prompts, model, tokenizer, max_new_tokens, max_length)

    out_items = []
    for start in range(0, len(data), batch_size):
        items = data[start:start + batch_size]
        records = (
            [reasoning_record(item) for item in items] if reasoning_only
            else [semantic_record(start + i, item) for i, item in enumerate(items)]
        )
        out_items.extend(_complete_records(records, predict))

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_items, f, indent=2, ensure_ascii=False)
    logger.info("Semantic inference saved: %s (%s items)", output_file, len(out_items))
