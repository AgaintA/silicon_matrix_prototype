from __future__ import annotations

from typing import Any

from .simulation import Agent, RuleBasedMind, SiliconMatrixWorld


class EventDrivenCognitionController:
    def __init__(self, *, world: SiliconMatrixWorld, mind: Any, mode: str, decision_cadence: int = 3) -> None:
        self.world = world
        self.mind = mind
        self.mode = mode
        self.decision_cadence = max(1, int(decision_cadence or 1))
        self.reflex = RuleBasedMind()

    def decide(self, agent: Agent, loop_state: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.mode == "rule" or not hasattr(self.mind, "plan"):
            return self.mind.decide(self.world, agent)

        loop_state = loop_state or self.world.cognitive_loop_state(agent)
        refresh, interrupt_reason = self._should_refresh_plan(agent, loop_state)
        if refresh:
            plan = self.mind.plan(self.world, agent, interrupt_reason)
            meta = dict(plan.get("_meta", {}))
            agent.current_plan = {
                "intent": str(plan.get("intent", "")),
                "task": str(plan.get("task", "rest")),
                "target": plan.get("target", {}),
                "expected_ticks": int(plan.get("expected_ticks", 4) or 4),
                "stop_when": str(plan.get("stop_when", "")),
                "speak": str(plan.get("speak", "")),
                "created_tick": self.world.tick,
                "refresh_reason": interrupt_reason,
                "provider": str(meta.get("provider", self.mode)),
                "model": str(meta.get("model", "")),
                "plan_reason": str(meta.get("reason", "")),
                "plan_preview": str(meta.get("preview", "")),
                "plan_prompt_preview": str(meta.get("prompt_preview", "")),
                "plan_latency_ms": int(meta.get("latency_ms", 0) or 0),
            }
            agent.last_interrupt_reason = interrupt_reason
            agent.current_plan_status = "active"

        decision = self._execute_current_plan(agent)
        return decision

    def _signal(self, agent: Agent, loop_state: dict[str, Any]) -> dict[str, Any]:
        perception = loop_state["perception"]
        nearby_agents = tuple(item["id"] for item in perception.get("nearby_agents", [])[:3])
        commitments = tuple(
            sorted(f"{item['id']}:{item['status']}" for item in perception.get("active_commitments", []))
        )
        direct_speech = any(
            speech.target == agent.name and speech.tick >= self.world.tick - 1
            for speech in list(self.world.speeches)[:6]
        )
        novel_resource = any(
            item["kind"] not in agent.seen_resource_kinds for item in perception.get("nearby_resources", [])[:5]
        )
        return {
            "danger": perception.get("current_hazard", ""),
            "nearby_agents": nearby_agents,
            "commitments": commitments,
            "low_energy": agent.energy <= 28,
            "low_health": agent.health <= 68,
            "low_sanity": agent.sanity <= 60,
            "direct_speech": direct_speech,
            "novel_resource": novel_resource,
        }

    def _should_refresh_plan(self, agent: Agent, loop_state: dict[str, Any]) -> tuple[bool, str]:
        signal = self._signal(agent, loop_state)
        previous = dict(agent.plan_interrupt_signal)

        if not agent.current_plan:
            agent.plan_interrupt_signal = signal
            return True, "boot"
        if self._plan_completed(agent):
            agent.plan_interrupt_signal = signal
            return True, "task-complete"
        created_tick = int(agent.current_plan.get("created_tick", self.world.tick))
        if self.world.tick - created_tick >= self.decision_cadence:
            agent.plan_interrupt_signal = signal
            return True, "cadence"
        if signal["danger"] != previous.get("danger", ""):
            agent.plan_interrupt_signal = signal
            return True, "danger-shift"
        if signal["direct_speech"] and not previous.get("direct_speech", False):
            agent.plan_interrupt_signal = signal
            return True, "social-speech"
        if signal["commitments"] != tuple(previous.get("commitments", ())):
            agent.plan_interrupt_signal = signal
            return True, "commitment-shift"
        if not previous.get("nearby_agents") and signal["nearby_agents"]:
            agent.plan_interrupt_signal = signal
            return True, "social-arrival"
        if signal["low_energy"] and not previous.get("low_energy", False):
            agent.plan_interrupt_signal = signal
            return True, "energy-threshold"
        if signal["low_health"] and not previous.get("low_health", False):
            agent.plan_interrupt_signal = signal
            return True, "health-threshold"
        if signal["low_sanity"] and not previous.get("low_sanity", False):
            agent.plan_interrupt_signal = signal
            return True, "sanity-threshold"
        if signal["novel_resource"] and not previous.get("novel_resource", False):
            agent.plan_interrupt_signal = signal
            return True, "novelty-shift"

        agent.plan_interrupt_signal = signal
        return False, "cached-plan"

    def _plan_completed(self, agent: Agent) -> bool:
        if not agent.current_plan:
            return True
        task = str(agent.current_plan.get("task", "rest"))
        age = self.world.tick - int(agent.current_plan.get("created_tick", self.world.tick))
        expected_ticks = int(agent.current_plan.get("expected_ticks", 4) or 4)
        if age >= expected_ticks:
            return True
        if task == "rest":
            return agent.energy >= 82 and agent.sanity >= 80
        if task == "evacuate":
            return self.world.hazard_at(agent.x, agent.y) is None
        if task == "gather":
            kind = str(agent.current_plan.get("target", {}).get("kind", ""))
            if kind == "berry":
                return agent.inventory["berry"] >= 2
            if kind == "tree":
                return agent.inventory["wood"] >= 3
            if kind == "stone":
                return agent.inventory["stone"] >= 2
        if task in {"talk", "trade", "aid", "build"}:
            return agent.last_action in {"talk", "offer_trade", "offer_aid", "give", "build"}
        if task in {"move", "explore"}:
            target = agent.current_plan.get("target", {})
            position = target.get("position") if isinstance(target, dict) else None
            return isinstance(position, list) and len(position) == 2 and [agent.x, agent.y] == position
        return False

    def _execute_current_plan(self, agent: Agent) -> dict[str, Any]:
        plan = dict(agent.current_plan)
        if not plan:
            decision = self.reflex.decide(self.world, agent)
            decision["_meta"] = {
                "provider": "rule-executor",
                "model": "builtin",
                "reason": "missing-plan",
                "preview": "",
                "prompt_preview": "",
                "latency_ms": 0,
            }
            return decision

        task = str(plan.get("task", "rest"))
        speak = str(plan.get("speak", ""))
        target = plan.get("target", {}) if isinstance(plan.get("target", {}), dict) else {}

        if task == "evacuate":
            safe_target = self.world.nearest_safe_target(agent.x, agent.y)
            if safe_target != (agent.x, agent.y):
                return self._with_plan_meta(
                    plan,
                    {
                        "type": "move",
                        "target": safe_target,
                        "thought": str(plan.get("intent", "Leave the danger zone.")),
                        "speak": speak,
                    },
                    "execute-plan",
                )
            return self._with_plan_meta(plan, {"type": "rest", "thought": "Stay steady in the safer zone."}, "execute-plan")

        if task == "gather":
            kind = str(target.get("kind", "berry"))
            resource = self.world.resource_at(agent.x, agent.y)
            if resource is not None and resource.kind == kind:
                return self._with_plan_meta(plan, {"type": "gather", "thought": str(plan.get("intent", "Gather resources."))}, "execute-plan")
            desired = self.world.find_nearest_resource(agent.x, agent.y, kind)
            if desired is not None:
                return self._with_plan_meta(
                    plan,
                    {
                        "type": "move",
                        "target": (desired.x, desired.y),
                        "thought": str(plan.get("intent", f"Move toward {kind}.")),
                        "speak": speak,
                    },
                    "execute-plan",
                )

        if task == "rest":
            return self._with_plan_meta(
                plan,
                {"type": "rest", "thought": str(plan.get("intent", "Recover and stabilize.")), "speak": speak},
                "execute-plan",
            )

        if task in {"move", "explore"}:
            position = target.get("position")
            if not (isinstance(position, list) and len(position) == 2):
                destination = self.world.random_walk_target(agent.x, agent.y)
                agent.current_plan["target"] = {"position": [destination[0], destination[1]]}
                position = [destination[0], destination[1]]
            return self._with_plan_meta(
                plan,
                {
                    "type": "move",
                    "target": (int(position[0]), int(position[1])),
                    "thought": str(plan.get("intent", "Explore the next area.")),
                    "speak": speak,
                },
                "execute-plan",
            )

        if task in {"talk", "trade", "aid"}:
            target_agent = self.world.get_agent(str(target.get("agent_id", "")))
            if target_agent is not None:
                distance = self.world._distance(agent.x, agent.y, target_agent.x, target_agent.y)
                if distance > 1:
                    return self._with_plan_meta(
                        plan,
                        {
                            "type": "move",
                            "target": (target_agent.x, target_agent.y),
                            "thought": str(plan.get("intent", f"Reach {target_agent.name}.")),
                            "speak": speak,
                        },
                        "execute-plan",
                    )
                if task == "talk":
                    return self._with_plan_meta(
                        plan,
                        {
                            "type": "talk",
                            "target": target_agent.agent_id,
                            "text": speak or "What changed around us?",
                            "thought": str(plan.get("intent", "Open a social exchange.")),
                        },
                        "execute-plan",
                    )
                if task == "aid":
                    if agent.inventory["berry"] > 0 and target_agent.energy <= 44:
                        return self._with_plan_meta(
                            plan,
                            {
                                "type": "give",
                                "target": target_agent.agent_id,
                                "item": "berry",
                                "thought": str(plan.get("intent", "Offer material aid.")),
                                "speak": speak or "Take this and recover.",
                            },
                            "execute-plan",
                        )
                    return self._with_plan_meta(
                        plan,
                        {
                            "type": "offer_aid",
                            "target": target_agent.agent_id,
                            "thought": str(plan.get("intent", "Offer direct aid.")),
                            "speak": speak or "I can help you through this.",
                        },
                        "execute-plan",
                    )
                if task == "trade":
                    request_item = self.world._inventory_item_name(self.world.choose_resource_need(target_agent))
                    offer_item = next(
                        (
                            item
                            for item, threshold in (("wood", 3), ("stone", 2), ("berry", 2))
                            if agent.inventory.get(item, 0) >= threshold and request_item != item
                        ),
                        None,
                    )
                    if offer_item is not None:
                        return self._with_plan_meta(
                            plan,
                            {
                                "type": "offer_trade",
                                "target": target_agent.agent_id,
                                "offer_item": offer_item,
                                "request_item": request_item,
                                "thought": str(plan.get("intent", "Attempt a mutually useful trade.")),
                                "speak": speak or f"I can trade {offer_item} for {request_item}.",
                            },
                            "execute-plan",
                        )
                    return self._with_plan_meta(
                        plan,
                        {
                            "type": "talk",
                            "target": target_agent.agent_id,
                            "text": speak or "I do not have a clean trade yet, but I am still listening.",
                            "thought": "Stay socially engaged until a trade becomes viable.",
                        },
                        "execute-plan",
                    )

        if task == "build":
            building_kind = str(target.get("building", "marker"))
            if agent.inventory["wood"] >= 2 and agent.inventory["stone"] >= 1 and self.world.can_build_at(agent.x, agent.y):
                return self._with_plan_meta(
                    plan,
                    {
                        "type": "build",
                        "building": building_kind,
                        "thought": str(plan.get("intent", "Turn resources into lasting structure.")),
                        "speak": speak,
                    },
                    "execute-plan",
                )
            needed_kind = "tree" if agent.inventory["wood"] < 2 else "stone"
            desired = self.world.find_nearest_resource(agent.x, agent.y, needed_kind)
            if desired is not None:
                return self._with_plan_meta(
                    plan,
                    {
                        "type": "move",
                        "target": (desired.x, desired.y),
                        "thought": f"Gather {needed_kind} before construction.",
                    },
                    "execute-plan",
                )

        fallback = self.reflex.decide(self.world, agent)
        fallback["_meta"] = {
            "provider": "rule-executor",
            "model": "builtin",
            "reason": "plan-executor-fallback",
            "preview": "",
            "prompt_preview": "",
            "latency_ms": 0,
        }
        return fallback

    @staticmethod
    def _with_plan_meta(plan: dict[str, Any], decision: dict[str, Any], reason: str) -> dict[str, Any]:
        decision["_meta"] = {
            "provider": str(plan.get("provider", "strategic-plan")),
            "model": str(plan.get("model", "")),
            "reason": f"{reason}:{plan.get('refresh_reason', '')}".strip(":"),
            "preview": str(plan.get("plan_preview", plan.get("intent", ""))),
            "prompt_preview": str(plan.get("plan_prompt_preview", plan.get("stop_when", ""))),
            "latency_ms": int(plan.get("plan_latency_ms", 0) or 0),
        }
        return decision
