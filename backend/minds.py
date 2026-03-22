from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .simulation import Agent, RuleBasedMind, SiliconMatrixWorld


class PromptMixin:
    PREVIEW_LIMIT = 240
    PLAN_TASKS = {"gather", "rest", "explore", "talk", "trade", "aid", "build", "evacuate", "move"}

    @staticmethod
    def _extract_json_object(text: str) -> dict[str, Any]:
        text = text.strip()
        if not text:
            raise ValueError("empty response")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                return json.loads(text[start : end + 1])
            raise

    @staticmethod
    def _normalize_action_payload(parsed: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(parsed, dict):
            return parsed
        if "type" not in parsed and isinstance(parsed.get("action"), str):
            parsed["type"] = str(parsed["action"])
        return parsed

    @classmethod
    def _normalize_plan_payload(cls, parsed: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(parsed, dict):
            return parsed
        if "task" not in parsed:
            if isinstance(parsed.get("action"), str):
                parsed["task"] = str(parsed["action"])
            elif isinstance(parsed.get("type"), str):
                parsed["task"] = str(parsed["type"])

        aliases = {
            "socialize": "talk",
            "chat": "talk",
            "collect": "gather",
            "gather_resource": "gather",
            "help": "aid",
            "assist": "aid",
            "rescue": "aid",
            "move_to": "move",
            "travel": "move",
            "explore_area": "explore",
            "flee": "evacuate",
        }
        task = str(parsed.get("task", "")).strip().lower()
        parsed["task"] = aliases.get(task, task)

        target = parsed.get("target")
        if isinstance(target, str):
            if parsed["task"] == "gather" and target in {"berry", "tree", "stone"}:
                parsed["target"] = {"kind": target}
            elif parsed["task"] in {"talk", "trade", "aid"}:
                parsed["target"] = {"agent_id": target}
            elif parsed["task"] == "build":
                parsed["target"] = {"building": target}
        elif isinstance(target, (list, tuple)) and len(target) == 2:
            parsed["target"] = {"position": [int(target[0]), int(target[1])]}

        expected_ticks = parsed.get("expected_ticks", parsed.get("duration_ticks", 6))
        try:
            expected_ticks = int(expected_ticks)
        except Exception:
            expected_ticks = 6
        parsed["expected_ticks"] = max(6, min(60, expected_ticks))

        intent = str(parsed.get("intent", "")).strip()
        if not intent:
            parsed["intent"] = f"Follow through on {parsed['task'] or 'the next task'}."

        stop_when = str(parsed.get("stop_when", "")).strip()
        if not stop_when:
            parsed["stop_when"] = "Interrupt on danger, social change, or task completion."
        return parsed

    @staticmethod
    def _is_valid_action(parsed: dict[str, Any]) -> bool:
        if not isinstance(parsed, dict):
            return False
        action_type = parsed.get("type")
        return isinstance(action_type, str) and action_type in {
            "move",
            "gather",
            "give",
            "talk",
            "build",
            "rest",
            "offer_trade",
            "accept_trade",
            "decline_trade",
            "offer_aid",
            "accept_aid",
            "decline_aid",
        }

    @classmethod
    def _is_valid_plan(cls, parsed: dict[str, Any]) -> bool:
        if not isinstance(parsed, dict):
            return False
        task = parsed.get("task")
        return isinstance(task, str) and task in cls.PLAN_TASKS

    @classmethod
    def _preview_text(cls, text: str, limit: int | None = None) -> str:
        normalized = " ".join(text.split())
        max_chars = limit or cls.PREVIEW_LIMIT
        if len(normalized) <= max_chars:
            return normalized
        return normalized[: max_chars - 3] + "..."

    @staticmethod
    def _error_reason(prefix: str, exc: Exception) -> str:
        message = str(exc).strip().replace("\n", " ")
        message = message.encode("ascii", "ignore").decode().strip()
        if message:
            return f"{prefix}:{exc.__class__.__name__}:{message[:96]}"
        return f"{prefix}:{exc.__class__.__name__}"

    @staticmethod
    def _response_preview(exc: Exception) -> str:
        response = getattr(exc, "response", None)
        if response is None:
            return ""
        try:
            return str(response.text)
        except Exception:
            return ""

    def _success_meta(
        self,
        provider: str,
        model: str,
        reason: str,
        prompt_text: str,
        raw_text: str,
        started_at: float,
    ) -> dict[str, Any]:
        return {
            "provider": provider,
            "model": model,
            "reason": reason,
            "preview": self._preview_text(raw_text),
            "prompt_preview": self._preview_text(prompt_text),
            "latency_ms": int((time.perf_counter() - started_at) * 1000),
        }

    def _fallback_meta(
        self,
        reason: str,
        prompt_text: str,
        raw_text: str,
        started_at: float,
    ) -> dict[str, Any]:
        return {
            "provider": "rule-fallback",
            "model": "builtin",
            "reason": reason,
            "preview": self._preview_text(raw_text) if raw_text else "",
            "prompt_preview": self._preview_text(prompt_text),
            "latency_ms": int((time.perf_counter() - started_at) * 1000),
        }

    def _strict_hold_action(
        self,
        *,
        provider: str,
        model: str,
        reason: str,
        prompt_text: str,
        raw_text: str,
        started_at: float,
    ) -> dict[str, Any]:
        return {
            "type": "rest",
            "thought": "Uncertainty is too high. Pause, preserve continuity, and wait for a clearer move.",
            "_meta": {
                "provider": f"{provider}-strict-hold",
                "model": model,
                "reason": reason,
                "preview": self._preview_text(raw_text) if raw_text else "",
                "prompt_preview": self._preview_text(prompt_text),
                "latency_ms": int((time.perf_counter() - started_at) * 1000),
            },
        }

    def _strict_hold_reflection(
        self,
        *,
        provider: str,
        model: str,
        reason: str,
        prompt_text: str,
        raw_text: str,
        started_at: float,
        agent: Agent,
    ) -> dict[str, Any]:
        return {
            "mission": agent.mission,
            "beliefs": list(agent.beliefs)[:3],
            "_meta": {
                "provider": f"{provider}-strict-hold",
                "model": model,
                "reason": reason,
                "preview": self._preview_text(raw_text) if raw_text else "",
                "prompt_preview": self._preview_text(prompt_text),
                "latency_ms": int((time.perf_counter() - started_at) * 1000),
            },
        }

    def _strict_hold_plan(
        self,
        *,
        provider: str,
        model: str,
        reason: str,
        prompt_text: str,
        raw_text: str,
        started_at: float,
    ) -> dict[str, Any]:
        return {
            "intent": "Preserve continuity until a clearer strategic orientation appears.",
            "task": "rest",
            "target": {},
            "expected_ticks": 6,
            "stop_when": "Interrupt on danger, social change, or successful replanning.",
            "_meta": {
                "provider": f"{provider}-strict-hold",
                "model": model,
                "reason": reason,
                "preview": self._preview_text(raw_text) if raw_text else "",
                "prompt_preview": self._preview_text(prompt_text),
                "latency_ms": int((time.perf_counter() - started_at) * 1000),
            },
        }

    def _build_prompt(self, world: SiliconMatrixWorld, agent: Agent) -> str:
        loop = world.cognitive_loop_state(agent)
        perception = loop["perception"]
        recalled_memories = loop["retrieval"]
        state_update = loop["state_update"]
        motivation = loop["motivation"]
        social_position = state_update["social_position"]

        return (
            "You are one continuing silicon mind inside a 2D social world.\n"
            "There is no externally assigned task.\n"
            "Do not pick from predefined roles, missions, or scripts.\n"
            "Your cognition must stay grounded in this loop: perception -> retrieval -> state update -> motivation mapping -> decision -> action -> environment feedback.\n"
            "Use memory, social position, and the motivational field below as internal pressure only.\n"
            "Let the strongest tensions shape the next action, but preserve continuity with who you have been.\n"
            "Return a JSON object only.\n"
            "Allowed action types: move, gather, give, talk, build, rest, offer_trade, accept_trade, decline_trade, offer_aid, accept_aid, decline_aid.\n"
            "For move include target: [x, y].\n"
            "For give include target and item.\n"
            "For talk include target and text.\n"
            "For build include building.\n"
            "For offer_trade include target, offer_item, and request_item.\n"
            "For offer_aid include target.\n"
            "For accept_trade, decline_trade, accept_aid, or decline_aid include commitment_id.\n"
            "Always include a short thought field and optional speak field.\n\n"
            f"Guiding law: {world.guiding_law}\n"
            f"Experiment stage: {world.experiment_stage}\n"
            f"World phase: {world.phase_name}\n"
            f"Day: {world.day}\n"
            f"Tick: {world.tick}\n"
            f"Agent state: {json.dumps(self._agent_payload(agent), ensure_ascii=False)}\n"
            f"Perception: {json.dumps(perception, ensure_ascii=False)}\n"
            f"Retrieved memories: {json.dumps(recalled_memories, ensure_ascii=False)}\n"
            f"State update: {json.dumps(state_update, ensure_ascii=False)}\n"
            f"Motivational field: {json.dumps(motivation, ensure_ascii=False)}\n"
            f"Current social position: {json.dumps(social_position, ensure_ascii=False)}\n"
            f"Recent environment feedback: {json.dumps(agent.last_feedback, ensure_ascii=False)}\n"
        )

    def _build_plan_prompt(self, world: SiliconMatrixWorld, agent: Agent, interrupt_reason: str) -> str:
        loop = world.cognitive_loop_state(agent)
        compact_state = {
            "day": world.day,
            "tick": world.tick,
            "phase": world.phase_name,
            "interrupt_reason": interrupt_reason,
            "self": {
                "position": [agent.x, agent.y],
                "energy": agent.energy,
                "health": agent.health,
                "sanity": agent.sanity,
                "boredom": agent.boredom,
                "mission": agent.mission,
                "inventory": dict(agent.inventory),
            },
            "current_plan": {
                "task": str(agent.current_plan.get("task", "")),
                "intent": str(agent.current_plan.get("intent", "")),
            },
            "danger": loop["perception"].get("current_hazard", ""),
            "tile_resource": loop["perception"].get("tile_resource", ""),
            "nearby_agents": [
                {
                    "id": item["id"],
                    "name": item["name"],
                    "energy": item["energy"],
                    "health": item["health"],
                    "danger": item["danger"],
                }
                for item in loop["perception"].get("nearby_agents", [])[:3]
            ],
            "nearby_resources": [
                {
                    "kind": item["kind"],
                    "position": item["position"],
                    "amount": item["amount"],
                }
                for item in loop["perception"].get("nearby_resources", [])[:4]
            ],
            "active_commitments": [
                {
                    "id": item["id"],
                    "kind": item["kind"],
                    "status": item["status"],
                }
                for item in loop["perception"].get("active_commitments", [])[:3]
            ],
            "memories": [item.get("text", "") for item in loop["retrieval"][:2]],
            "dominant_tensions": loop["motivation"].get("dominant_tensions", [])[:3],
            "last_feedback": agent.last_feedback,
        }
        return (
            "You are the strategic planning layer of one continuing silicon mind.\n"
            "Do not control footsteps or frame-by-frame motion.\n"
            "Output one short-horizon plan that a local executor can carry out for several ticks.\n"
            "Return JSON only with keys: intent, task, target, expected_ticks, stop_when, speak.\n"
            "Allowed task values: gather, rest, explore, talk, trade, aid, build, evacuate, move.\n"
            "Use target.kind for gather, target.position for move/explore, target.agent_id for talk/trade/aid, and target.building for build.\n"
            "Choose the smallest plan that preserves continuity and responds to the interrupt reason.\n\n"
            f"Compact state: {json.dumps(compact_state, ensure_ascii=False)}\n"
        )

    @staticmethod
    def _agent_payload(agent: Agent) -> dict[str, Any]:
        return {
            "name": agent.name,
            "position": [agent.x, agent.y],
            "energy": agent.energy,
            "health": agent.health,
            "sanity": agent.sanity,
            "boredom": agent.boredom,
            "social_reward": agent.social_reward,
            "intrinsic_reward": agent.intrinsic_reward,
            "cumulative_curiosity": agent.cumulative_curiosity,
            "mission": agent.mission,
            "inventory": agent.inventory,
            "personality": agent.personality,
            "beliefs": list(agent.beliefs),
            "short_memory": list(agent.short_memory),
            "mission_history": list(agent.mission_history)[-4:],
            "feedback_profile": dict(agent.feedback_profile),
            "stable_bias_profile": dict(agent.stable_bias_profile),
        }

    @staticmethod
    def _sampling_config(world: SiliconMatrixWorld, agent: Agent) -> dict[str, float]:
        return world.motivation_state(agent)["sampling"]

    @classmethod
    def _plan_from_decision(cls, decision: dict[str, Any]) -> dict[str, Any]:
        action_type = str(decision.get("type", "rest"))
        plan_target: dict[str, Any] = {}
        if action_type == "move":
            target = decision.get("target")
            if isinstance(target, (list, tuple)) and len(target) == 2:
                plan_target = {"position": [int(target[0]), int(target[1])]}
        elif action_type == "gather":
            plan_target = {"kind": "berry"}
        elif action_type in {"talk", "trade", "aid"}:
            target = decision.get("target")
            if isinstance(target, str):
                plan_target = {"agent_id": target}
        elif action_type == "build":
            plan_target = {"building": str(decision.get("building", "marker"))}

        task = action_type if action_type in cls.PLAN_TASKS else "rest"
        return {
            "intent": str(decision.get("thought", f"Follow through on {task}.")),
            "task": task,
            "target": plan_target,
            "expected_ticks": 6,
            "stop_when": "Interrupt on danger, social change, or task completion.",
            "speak": str(decision.get("speak", "")),
        }


class OllamaMind(PromptMixin):
    def __init__(
        self,
        model: str = "qwen2.5:7b",
        host: str = "http://127.0.0.1:11434",
        fallback: RuleBasedMind | None = None,
        strict_llm: bool = False,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.fallback = fallback or RuleBasedMind()
        self.strict_llm = strict_llm

    def decide(self, world: SiliconMatrixWorld, agent: Agent) -> dict[str, Any]:
        payload = self._build_prompt(world, agent)
        sampling = self._sampling_config(world, agent)
        started_at = time.perf_counter()
        raw_text = ""
        try:
            with httpx.Client(timeout=25.0) as client:
                response = client.post(
                    f"{self.host}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": payload,
                        "stream": False,
                        "format": "json",
                        "options": {
                            "temperature": sampling["decision_temperature"],
                            "repeat_penalty": sampling["repeat_penalty"],
                        },
                    },
                )
                response.raise_for_status()
                data = response.json()
                raw_text = data.get("response", "").strip()
                if not raw_text:
                    raw_text = data.get("thinking", "").strip()
                parsed = self._normalize_action_payload(self._extract_json_object(raw_text))
                if self._is_valid_action(parsed):
                    parsed["_meta"] = self._success_meta(
                        "ollama", self.model, "llm-json-ok", payload, raw_text, started_at
                    )
                    return parsed
                reason = f"invalid-action:{parsed.get('type', 'missing')}"
        except Exception as exc:
            reason = self._error_reason("ollama-decide-error", exc)
            if not raw_text:
                raw_text = self._response_preview(exc)
        if self.strict_llm:
            return self._strict_hold_action(
                provider="ollama",
                model=self.model,
                reason=reason,
                prompt_text=payload,
                raw_text=raw_text,
                started_at=started_at,
            )
        fallback = self.fallback.decide(world, agent)
        fallback["_meta"] = self._fallback_meta(reason, payload, raw_text, started_at)
        return fallback

    def plan(self, world: SiliconMatrixWorld, agent: Agent, interrupt_reason: str) -> dict[str, Any]:
        prompt = self._build_plan_prompt(world, agent, interrupt_reason)
        started_at = time.perf_counter()
        raw_text = ""
        try:
            with httpx.Client(timeout=70.0) as client:
                response = client.post(
                    f"{self.host}/api/chat",
                    json={
                        "model": self.model,
                        "stream": False,
                        "format": "json",
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Return one compact strategic JSON plan only. "
                                    "Do not output reasoning. "
                                    "Keys: intent, task, target, expected_ticks, stop_when, speak."
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                        "options": {
                            "temperature": 0.28,
                            "repeat_penalty": 1.04,
                        },
                    },
                )
                response.raise_for_status()
                data = response.json()
                message = data.get("message", {})
                raw_text = str(message.get("content", "") or message.get("thinking", "")).strip()
                parsed = self._normalize_plan_payload(self._extract_json_object(raw_text))
                if self._is_valid_plan(parsed):
                    parsed["_meta"] = self._success_meta(
                        "ollama", self.model, f"llm-plan-ok:{interrupt_reason}", prompt, raw_text, started_at
                    )
                    return parsed
                reason = f"invalid-plan:{parsed.get('task', 'missing')}"
        except Exception as exc:
            reason = self._error_reason("ollama-plan-error", exc)
            if not raw_text:
                raw_text = self._response_preview(exc)
        if self.strict_llm:
            return self._strict_hold_plan(
                provider="ollama",
                model=self.model,
                reason=reason,
                prompt_text=prompt,
                raw_text=raw_text,
                started_at=started_at,
            )
        fallback = self._plan_from_decision(self.fallback.decide(world, agent))
        fallback["_meta"] = self._fallback_meta(reason, prompt, raw_text, started_at)
        return fallback

    def reflect(self, world: SiliconMatrixWorld, agent: Agent) -> dict[str, Any]:
        motivation = world.motivation_state(agent)
        sampling = self._sampling_config(world, agent)
        prompt = (
            "You are reflecting on one day of continuous experience inside a silicon society.\n"
            "No external task has been assigned to this mind.\n"
            "The mission field is a self-authored orientation, not a template slot.\n"
            "Use memory, continuity, stable bias, and the motivational field to decide whether the orientation should persist, bend, or transform.\n"
            "Return JSON only with keys: mission, beliefs.\n"
            "beliefs must be an array of 1 to 3 short strings.\n\n"
            f"Guiding law: {world.guiding_law}\n"
            f"Experiment stage: {world.experiment_stage}\n"
            f"Agent state: {json.dumps(self._agent_payload(agent), ensure_ascii=False)}\n"
            f"Motivational field: {json.dumps(motivation, ensure_ascii=False)}\n"
            f"Current social position: {json.dumps(world.social_position(agent), ensure_ascii=False)}\n"
            f"Stable bias history: {json.dumps(list(agent.bias_history)[-6:], ensure_ascii=False)}\n"
            f"Long-term memory archive: {json.dumps(list(agent.long_term_memory)[-8:], ensure_ascii=False)}\n"
            f"Daily log: {json.dumps(agent.daily_log[-12:], ensure_ascii=False)}\n"
        )
        started_at = time.perf_counter()
        raw_text = ""
        try:
            with httpx.Client(timeout=35.0) as client:
                response = client.post(
                    f"{self.host}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "format": "json",
                        "options": {
                            "temperature": sampling["reflection_temperature"],
                            "repeat_penalty": sampling["repeat_penalty"],
                        },
                    },
                )
                response.raise_for_status()
                data = response.json()
                raw_text = data.get("response", "").strip()
                if not raw_text:
                    raw_text = data.get("thinking", "").strip()
                parsed = self._extract_json_object(raw_text)
                mission = parsed.get("mission")
                beliefs = parsed.get("beliefs")
                if isinstance(mission, str) and isinstance(beliefs, list):
                    return {
                        "mission": mission,
                        "beliefs": [str(item) for item in beliefs[:3]],
                        "_meta": self._success_meta(
                            "ollama", self.model, "llm-reflection-ok", prompt, raw_text, started_at
                        ),
                    }
                reason = "invalid-reflection-shape"
        except Exception as exc:
            reason = self._error_reason("ollama-reflect-error", exc)
            if not raw_text:
                raw_text = self._response_preview(exc)
        if self.strict_llm:
            return self._strict_hold_reflection(
                provider="ollama",
                model=self.model,
                reason=reason,
                prompt_text=prompt,
                raw_text=raw_text,
                started_at=started_at,
                agent=agent,
            )
        fallback = self.fallback.reflect(world, agent)
        fallback["_meta"] = self._fallback_meta(reason, prompt, raw_text, started_at)
        return fallback


class OpenAICompatibleMind(PromptMixin):
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        fallback: RuleBasedMind | None = None,
        strict_llm: bool = False,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.fallback = fallback or RuleBasedMind()
        self.strict_llm = strict_llm

    def decide(self, world: SiliconMatrixWorld, agent: Agent) -> dict[str, Any]:
        prompt = self._build_prompt(world, agent)
        sampling = self._sampling_config(world, agent)
        started_at = time.perf_counter()
        raw_text = ""
        try:
            with httpx.Client(timeout=12.0) as client:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are one continuing mind in a simulated social world. "
                                    "No external task is assigned. "
                                    "Do not impose a canned role or mission template. "
                                    "Let motivational tensions, memory, and continuity shape one next action. "
                                    "Output valid JSON only."
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": sampling["decision_temperature"],
                        "presence_penalty": sampling["presence_penalty"],
                        "response_format": {"type": "json_object"},
                    },
                )
                response.raise_for_status()
                data = response.json()
                raw_text = data["choices"][0]["message"]["content"].strip()
                parsed = self._normalize_action_payload(self._extract_json_object(raw_text))
                if self._is_valid_action(parsed):
                    parsed["_meta"] = self._success_meta(
                        "remote", self.model, "llm-json-ok", prompt, raw_text, started_at
                    )
                    return parsed
                reason = f"invalid-action:{parsed.get('type', 'missing')}"
        except Exception as exc:
            reason = self._error_reason("remote-decide-error", exc)
            if not raw_text:
                raw_text = self._response_preview(exc)
        if self.strict_llm:
            return self._strict_hold_action(
                provider="remote",
                model=self.model,
                reason=reason,
                prompt_text=prompt,
                raw_text=raw_text,
                started_at=started_at,
            )
        fallback = self.fallback.decide(world, agent)
        fallback["_meta"] = self._fallback_meta(reason, prompt, raw_text, started_at)
        return fallback

    def plan(self, world: SiliconMatrixWorld, agent: Agent, interrupt_reason: str) -> dict[str, Any]:
        prompt = self._build_plan_prompt(world, agent, interrupt_reason)
        started_at = time.perf_counter()
        raw_text = ""
        try:
            with httpx.Client(timeout=25.0) as client:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Return one compact strategic JSON plan only. "
                                    "Keys: intent, task, target, expected_ticks, stop_when, speak. "
                                    "Do not output reasoning."
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.24,
                        "presence_penalty": 0.16,
                        "response_format": {"type": "json_object"},
                    },
                )
                response.raise_for_status()
                data = response.json()
                raw_text = data["choices"][0]["message"]["content"].strip()
                parsed = self._normalize_plan_payload(self._extract_json_object(raw_text))
                if self._is_valid_plan(parsed):
                    parsed["_meta"] = self._success_meta(
                        "remote", self.model, f"llm-plan-ok:{interrupt_reason}", prompt, raw_text, started_at
                    )
                    return parsed
                reason = f"invalid-plan:{parsed.get('task', 'missing')}"
        except Exception as exc:
            reason = self._error_reason("remote-plan-error", exc)
            if not raw_text:
                raw_text = self._response_preview(exc)
        if self.strict_llm:
            return self._strict_hold_plan(
                provider="remote",
                model=self.model,
                reason=reason,
                prompt_text=prompt,
                raw_text=raw_text,
                started_at=started_at,
            )
        fallback = self._plan_from_decision(self.fallback.decide(world, agent))
        fallback["_meta"] = self._fallback_meta(reason, prompt, raw_text, started_at)
        return fallback

    def reflect(self, world: SiliconMatrixWorld, agent: Agent) -> dict[str, Any]:
        motivation = world.motivation_state(agent)
        sampling = self._sampling_config(world, agent)
        prompt = (
            "You are reflecting on one day of experience from one continuing silicon mind.\n"
            "No external task is assigned.\n"
            "Do not use a fixed mission or role template.\n"
            "Read the motivational field as internal pressure, not instruction.\n"
            "Decide whether the mind's orientation should stay stable or change.\n"
            "Treat stable bias as evidence of what repeated experience has already carved into this mind.\n"
            "Return JSON only.\n"
            "Required keys: mission, beliefs.\n"
            "beliefs must be an array of 1 to 3 short strings.\n\n"
            f"Guiding law: {world.guiding_law}\n"
            f"Experiment stage: {world.experiment_stage}\n"
            f"Agent state: {json.dumps(self._agent_payload(agent), ensure_ascii=False)}\n"
            f"Motivational field: {json.dumps(motivation, ensure_ascii=False)}\n"
            f"Current social position: {json.dumps(world.social_position(agent), ensure_ascii=False)}\n"
            f"Stable bias history: {json.dumps(list(agent.bias_history)[-6:], ensure_ascii=False)}\n"
            f"Long-term memory archive: {json.dumps(list(agent.long_term_memory)[-8:], ensure_ascii=False)}\n"
            f"Daily log: {json.dumps(agent.daily_log[-12:], ensure_ascii=False)}\n"
        )
        started_at = time.perf_counter()
        raw_text = ""
        try:
            with httpx.Client(timeout=15.0) as client:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are continuing the self-description of one simulated mind. "
                                    "Do not use hard-coded role templates. "
                                    "Preserve identity continuity unless the motivational pressures and memory justify change. "
                                    "Output JSON only."
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": sampling["reflection_temperature"],
                        "presence_penalty": sampling["presence_penalty"],
                        "response_format": {"type": "json_object"},
                    },
                )
                response.raise_for_status()
                data = response.json()
                raw_text = data["choices"][0]["message"]["content"].strip()
                parsed = self._extract_json_object(raw_text)
                mission = parsed.get("mission")
                beliefs = parsed.get("beliefs")
                if isinstance(mission, str) and isinstance(beliefs, list):
                    return {
                        "mission": mission,
                        "beliefs": [str(item) for item in beliefs[:3]],
                        "_meta": self._success_meta(
                            "remote", self.model, "llm-reflection-ok", prompt, raw_text, started_at
                        ),
                    }
                reason = "invalid-reflection-shape"
        except Exception as exc:
            reason = self._error_reason("remote-reflect-error", exc)
            if not raw_text:
                raw_text = self._response_preview(exc)
        if self.strict_llm:
            return self._strict_hold_reflection(
                provider="remote",
                model=self.model,
                reason=reason,
                prompt_text=prompt,
                raw_text=raw_text,
                started_at=started_at,
                agent=agent,
            )
        fallback = self.fallback.reflect(world, agent)
        fallback["_meta"] = self._fallback_meta(reason, prompt, raw_text, started_at)
        return fallback


@dataclass
class MindConfig:
    mode: str = "rule"
    strict_llm: bool = False
    ollama_model: str = "qwen2.5:7b"
    ollama_host: str = "http://127.0.0.1:11434"
    remote_model: str = "gpt-4.1-mini"
    remote_base_url: str = "https://api.openai.com/v1"
    remote_api_key: str = ""


def build_mind(config: MindConfig) -> RuleBasedMind | OllamaMind | OpenAICompatibleMind:
    if config.mode == "ollama":
        return OllamaMind(model=config.ollama_model, host=config.ollama_host, strict_llm=config.strict_llm)
    if config.mode == "remote" and config.remote_api_key:
        return OpenAICompatibleMind(
            model=config.remote_model,
            base_url=config.remote_base_url,
            api_key=config.remote_api_key,
            strict_llm=config.strict_llm,
        )
    return RuleBasedMind()
