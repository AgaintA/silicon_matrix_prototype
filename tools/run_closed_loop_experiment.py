from __future__ import annotations

import argparse
import json
import sys
import os
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.minds import MindConfig, PromptMixin, build_mind
from backend.simulation import CYCLE_LENGTH, RuleBasedMind, SiliconMatrixWorld


REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "closed_loop"

REUSABLE_ACTIONS = {"move", "gather", "rest", "build"}


def append_model_event(world: SiliconMatrixWorld, agent, event: dict[str, Any]) -> None:
    agent.recent_model_events.appendleft(
        {
            "kind": str(event.get("kind", "decision")),
            "provider": str(event.get("provider", "rule")),
            "model": str(event.get("model", "builtin")),
            "reason": str(event.get("reason", "")),
            "latency_ms": int(event.get("latency_ms", 0) or 0),
            "tick": int(event.get("tick", world.tick)),
            "day": int(event.get("day", world.day)),
            "phase": str(event.get("phase", world.phase_name)),
        }
    )


def average_tensions(agents: list[dict[str, Any]]) -> dict[str, float]:
    keys = (
        "safety_pressure",
        "resource_pressure",
        "social_pull",
        "novelty_hunger",
        "continuity_pressure",
        "ambition_pull",
        "uncertainty",
    )
    return {
        key: round(mean(float(agent["motivation"]["tensions"].get(key, 0.0)) for agent in agents), 3)
        for key in keys
    }


def average_biases(agents: list[dict[str, Any]]) -> dict[str, float]:
    keys = (
        "safety_bias",
        "resource_bias",
        "social_bias",
        "novelty_bias",
        "continuity_bias",
        "ambition_bias",
        "uncertainty_bias",
    )
    return {
        key: round(mean(float(agent["stable_bias_profile"].get(key, 0.0)) for agent in agents), 3)
        for key in keys
    }


def summarize_world(world: SiliconMatrixWorld, completed_day: int) -> dict[str, Any]:
    snapshot = world.snapshot()
    agents = snapshot["agents"]
    commitments = snapshot["commitments"]
    mission_counts = Counter(agent["mission"] for agent in agents)
    drift_counts = Counter(agent["identity_drift"]["label"] for agent in agents)
    dominant_tension_counts = Counter(
        agent["motivation"]["dominant_tensions"][0]["name"]
        for agent in agents
        if agent["motivation"]["dominant_tensions"]
    )
    commitment_status_counts = Counter(commitment["status"] for commitment in commitments)

    return {
        "day": completed_day,
        "avg_energy": round(mean(agent["energy"] for agent in agents), 2),
        "avg_health": round(mean(agent["health"] for agent in agents), 2),
        "avg_sanity": round(mean(agent["sanity"] for agent in agents), 2),
        "avg_boredom": round(mean(agent["boredom"] for agent in agents), 2),
        "avg_trust": round(mean(float(agent["trust_score"]) for agent in agents), 2),
        "mission_diversity": len(mission_counts),
        "top_missions": mission_counts.most_common(3),
        "drift_counts": dict(drift_counts),
        "dominant_tension_counts": dict(dominant_tension_counts),
        "avg_tensions": average_tensions(agents),
        "avg_stable_biases": average_biases(agents),
        "fulfilled_commitments_total": int(sum(agent["fulfilled_commitments"] for agent in agents)),
        "broken_commitments_total": int(sum(agent["broken_commitments"] for agent in agents)),
        "active_commitments_total": int(sum(len(agent["active_commitments"]) for agent in agents)),
        "commitment_status_counts": dict(commitment_status_counts),
    }


def final_agent_summaries(world: SiliconMatrixWorld) -> list[dict[str, Any]]:
    snapshot = world.snapshot()
    summaries: list[dict[str, Any]] = []
    for agent in snapshot["agents"]:
        dominant_tensions = agent["motivation"]["dominant_tensions"]
        dominant_tension = dominant_tensions[0]["name"] if dominant_tensions else ""
        stable_bias = max(
            agent["stable_bias_profile"].items(),
            key=lambda item: abs(float(item[1])),
        )[0]
        summaries.append(
            {
                "name": agent["name"],
                "mission": agent["mission"],
                "trust_score": round(float(agent["trust_score"]), 2),
                "identity_drift": agent["identity_drift"],
                "fulfilled_commitments": agent["fulfilled_commitments"],
                "broken_commitments": agent["broken_commitments"],
                "dominant_tension": dominant_tension,
                "dominant_stable_bias": stable_bias,
            }
        )
    return summaries


def local_decision_signal(world: SiliconMatrixWorld, agent, loop_state: dict[str, Any]) -> dict[str, Any]:
    perception = loop_state["perception"]
    commitments = perception.get("active_commitments", [])
    nearby_agents = perception.get("nearby_agents", [])
    return {
        "danger": perception.get("current_hazard", ""),
        "tile_resource": perception.get("tile_resource", ""),
        "nearby_agents": tuple(item["id"] for item in nearby_agents[:3]),
        "commitments": tuple(
            sorted(
                f"{item['id']}:{item['status']}"
                for item in commitments
            )
        ),
        "low_energy": agent.energy <= 30,
        "low_berry": agent.inventory["berry"] == 0,
    }


def is_structurally_complete_action(parsed: dict[str, Any]) -> bool:
    if not PromptMixin._is_valid_action(parsed):
        return False
    action_type = str(parsed.get("type", ""))
    if action_type == "move":
        target = parsed.get("target")
        return isinstance(target, (list, tuple)) and len(target) == 2
    if action_type == "give":
        return "target" in parsed and "item" in parsed
    if action_type == "talk":
        return "target" in parsed and "text" in parsed
    if action_type == "build":
        return "building" in parsed
    if action_type == "offer_trade":
        return "target" in parsed and "offer_item" in parsed and "request_item" in parsed
    if action_type == "offer_aid":
        return "target" in parsed
    if action_type in {"accept_trade", "decline_trade", "accept_aid", "decline_aid"}:
        return "commitment_id" in parsed
    return True


def should_refresh_local_decision(
    *,
    world: SiliconMatrixWorld,
    agent,
    cadence: int,
    cached_decision: dict[str, Any] | None,
    last_llm_tick: int,
    previous_signal: dict[str, Any] | None,
    current_signal: dict[str, Any],
) -> tuple[bool, str]:
    if cached_decision is None:
        return True, "no-cached-plan"
    if cadence > 0 and world.tick - last_llm_tick >= cadence:
        return True, "cadence"
    if previous_signal is None:
        return True, "first-signal"
    if current_signal["danger"] != previous_signal["danger"]:
        return True, "danger-shift"
    if current_signal["nearby_agents"] != previous_signal["nearby_agents"]:
        return True, "social-shift"
    if current_signal["commitments"] != previous_signal["commitments"]:
        return True, "commitment-shift"
    if current_signal["low_energy"] != previous_signal["low_energy"]:
        return True, "energy-threshold"
    if current_signal["low_berry"] != previous_signal["low_berry"]:
        return True, "berry-threshold"
    return False, "cached"


def summarize_local_loop(loop_state: dict[str, Any], agent, world: SiliconMatrixWorld) -> str:
    perception = loop_state["perception"]
    nearby_resources = perception.get("nearby_resources", [])[:4]
    nearby_agents = perception.get("nearby_agents", [])[:3]
    dominant = loop_state["motivation"].get("dominant_tensions", [])[:3]
    commitments = perception.get("active_commitments", [])[:3]
    summary = {
        "day": world.day,
        "tick": world.tick,
        "phase": world.phase_name,
        "position": perception.get("position", [agent.x, agent.y]),
        "stats": {
            "energy": agent.energy,
            "health": agent.health,
            "sanity": agent.sanity,
            "boredom": agent.boredom,
        },
        "inventory": dict(agent.inventory),
        "tile_resource": perception.get("tile_resource", ""),
        "danger": perception.get("current_hazard", ""),
        "nearby_resources": [
            {"kind": item["kind"], "position": item["position"], "amount": item["amount"]}
            for item in nearby_resources
        ],
        "nearby_agents": [
            {
                "id": item["id"],
                "name": item["name"],
                "position": item["position"],
                "energy": item["energy"],
                "health": item["health"],
                "danger": item["danger"],
            }
            for item in nearby_agents
        ],
        "dominant_tensions": dominant,
        "memory_hints": [item.get("text", "") for item in loop_state["retrieval"][:3]],
        "open_commitments": commitments,
        "mission": agent.mission,
        "last_feedback": agent.last_feedback,
    }
    return json.dumps(summary, ensure_ascii=False)


def call_local_ollama_decision(
    *,
    world: SiliconMatrixWorld,
    agent,
    loop_state: dict[str, Any],
    model: str,
    host: str,
    refresh_reason: str,
) -> dict[str, Any]:
    prompt = summarize_local_loop(loop_state, agent, world)
    started_at = time.perf_counter()
    raw_text = ""
    try:
        with httpx.Client(timeout=45.0) as client:
            response = client.post(
                f"{host.rstrip('/')}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "format": "json",
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Return one compact JSON action only. "
                                "Allowed type values: move, gather, give, talk, build, rest, "
                                "offer_trade, accept_trade, decline_trade, offer_aid, accept_aid, decline_aid. "
                                "Use type, thought, and any required fields only. "
                                "For gather do not include a target field."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                "Choose the next action from this compact world state. "
                                f"Refresh reason: {refresh_reason}. "
                                f"State JSON: {prompt}"
                            ),
                        },
                    ],
                    "options": {
                        "temperature": 0.28,
                        "repeat_penalty": 1.04,
                    },
                },
            )
            response.raise_for_status()
            payload = response.json()
            message = payload.get("message", {})
            raw_text = str(message.get("content", "") or message.get("thinking", "")).strip()
            parsed = PromptMixin._normalize_action_payload(PromptMixin._extract_json_object(raw_text))
            if is_structurally_complete_action(parsed):
                parsed["_meta"] = {
                    "provider": "ollama-cadenced",
                    "model": model,
                    "reason": f"llm-json-ok:{refresh_reason}",
                    "preview": PromptMixin._preview_text(raw_text),
                    "prompt_preview": PromptMixin._preview_text(prompt),
                    "latency_ms": int((time.perf_counter() - started_at) * 1000),
                }
                return parsed
            reason = f"invalid-action-shape:{parsed.get('type', 'missing')}"
    except Exception as exc:
        reason = PromptMixin._error_reason("ollama-cadenced-decide-error", exc)
    return {
        "type": "rest",
        "thought": "Local model output was unusable. Pause and preserve continuity.",
        "_meta": {
            "provider": "ollama-cadenced-hold",
            "model": model,
            "reason": reason,
            "preview": PromptMixin._preview_text(raw_text) if raw_text else "",
            "prompt_preview": PromptMixin._preview_text(prompt),
            "latency_ms": int((time.perf_counter() - started_at) * 1000),
        },
    }


def replay_or_fallback_decision(
    *,
    cached_decision: dict[str, Any] | None,
    world: SiliconMatrixWorld,
    agent,
    rule_fallback: RuleBasedMind,
) -> dict[str, Any]:
    if cached_decision is not None:
        action_type = str(cached_decision.get("type", ""))
        if action_type in REUSABLE_ACTIONS:
            if action_type == "move" and "target" in cached_decision:
                return {
                    **cached_decision,
                    "_meta": {
                        "provider": "ollama-cached",
                        "model": str(cached_decision.get("_meta", {}).get("model", "builtin")),
                        "reason": "reuse-cached-plan",
                        "preview": str(cached_decision.get("_meta", {}).get("preview", "")),
                        "prompt_preview": str(cached_decision.get("_meta", {}).get("prompt_preview", "")),
                        "latency_ms": 0,
                    },
                }
            if action_type == "gather" and world.resource_at(agent.x, agent.y) is not None:
                return {
                    **cached_decision,
                    "_meta": {
                        "provider": "ollama-cached",
                        "model": str(cached_decision.get("_meta", {}).get("model", "builtin")),
                        "reason": "reuse-cached-plan",
                        "preview": str(cached_decision.get("_meta", {}).get("preview", "")),
                        "prompt_preview": str(cached_decision.get("_meta", {}).get("prompt_preview", "")),
                        "latency_ms": 0,
                    },
                }
            if action_type == "rest":
                return {
                    **cached_decision,
                    "_meta": {
                        "provider": "ollama-cached",
                        "model": str(cached_decision.get("_meta", {}).get("model", "builtin")),
                        "reason": "reuse-cached-plan",
                        "preview": str(cached_decision.get("_meta", {}).get("preview", "")),
                        "prompt_preview": str(cached_decision.get("_meta", {}).get("prompt_preview", "")),
                        "latency_ms": 0,
                    },
                }

    fallback = rule_fallback.decide(world, agent)
    fallback["_meta"] = {
        "provider": "rule-executor",
        "model": "builtin",
        "reason": "local-skip-fallback",
        "preview": "",
        "prompt_preview": "",
        "latency_ms": 0,
    }
    return fallback


def run_experiment(
    days: int,
    *,
    mode: str,
    seed: int,
    strict_llm: bool,
    remote_model: str,
    remote_base_url: str,
    remote_api_key: str,
    ollama_model: str,
    ollama_host: str,
    decision_cadence: int,
) -> dict[str, Any]:
    world = SiliconMatrixWorld(rng_seed=seed)
    mind = build_mind(
        MindConfig(
            mode=mode,
            strict_llm=strict_llm,
            remote_model=remote_model,
            remote_base_url=remote_base_url,
            remote_api_key=remote_api_key,
            ollama_model=ollama_model,
            ollama_host=ollama_host,
        )
    )
    total_ticks = days * CYCLE_LENGTH
    daily_summaries: list[dict[str, Any]] = []
    rule_fallback = RuleBasedMind()
    cached_decisions: dict[str, dict[str, Any] | None] = {agent.agent_id: None for agent in world.agents}
    last_llm_tick: dict[str, int] = {agent.agent_id: -10_000 for agent in world.agents}
    last_signals: dict[str, dict[str, Any] | None] = {agent.agent_id: None for agent in world.agents}
    llm_decision_calls = 0
    cached_decision_reuses = 0

    for _ in range(total_ticks):
        previous_phase = world.is_night
        world.tick += 1
        if not previous_phase and world.is_night:
            world.log("Night falls. Agents begin reflection mode.")
        if previous_phase and not world.is_night:
            completed_day = world.day
            world.day += 1
            for agent in world.agents:
                world.archive_daily_memories(agent)
                world.consolidate_feedback_profile(agent)
                agent.note_motivation(world.motivation_snapshot(agent))
                reflection = mind.reflect(world, agent)
                agent.mission = str(reflection["mission"])
                agent.note_mission(agent.mission)
                agent.beliefs.clear()
                for belief in reflection["beliefs"]:
                    agent.beliefs.append(str(belief))
                meta = reflection.get("_meta", {})
                agent.last_reflection_source = str(meta.get("provider", "rule"))
                agent.last_reflection_reason = str(meta.get("reason", "builtin-reflection"))
                agent.last_reflection_preview = str(meta.get("preview", ""))
                agent.last_reflection_prompt_preview = str(meta.get("prompt_preview", ""))
                agent.last_reflection_latency_ms = int(meta.get("latency_ms", 0) or 0)
                append_model_event(
                    world,
                    agent,
                    {
                        "kind": "reflection",
                        "provider": agent.last_reflection_source,
                        "model": str(meta.get("model", "builtin")),
                        "reason": agent.last_reflection_reason,
                        "latency_ms": agent.last_reflection_latency_ms,
                    },
                )
                agent.remember(f"Night reflection updated mission: {agent.mission}")
                agent.daily_log.clear()
                agent.boredom = max(0, agent.boredom - 6)
                agent.social_reward = max(0, agent.social_reward - 2)
            world.log("Night reflection complete. Every agent updated its mission.")
            daily_summaries.append(summarize_world(world, completed_day))

        for agent in world.agents:
            world.apply_decay(agent)
            loop_state = world.cognitive_loop_state(agent)
            if mode == "ollama" and decision_cadence > 1:
                current_signal = local_decision_signal(world, agent, loop_state)
                refresh, refresh_reason = should_refresh_local_decision(
                    world=world,
                    agent=agent,
                    cadence=decision_cadence,
                    cached_decision=cached_decisions[agent.agent_id],
                    last_llm_tick=last_llm_tick[agent.agent_id],
                    previous_signal=last_signals[agent.agent_id],
                    current_signal=current_signal,
                )
                if refresh:
                    decision = call_local_ollama_decision(
                        world=world,
                        agent=agent,
                        loop_state=loop_state,
                        model=ollama_model,
                        host=ollama_host,
                        refresh_reason=refresh_reason,
                    )
                    cached_decisions[agent.agent_id] = decision
                    last_llm_tick[agent.agent_id] = world.tick
                    llm_decision_calls += 1
                else:
                    decision = replay_or_fallback_decision(
                        cached_decision=cached_decisions[agent.agent_id],
                        world=world,
                        agent=agent,
                        rule_fallback=rule_fallback,
                    )
                    if decision.get("_meta", {}).get("provider") == "ollama-cached":
                        cached_decision_reuses += 1
                last_signals[agent.agent_id] = current_signal
            else:
                decision = mind.decide(world, agent)
            meta = decision.get("_meta", {})
            agent.last_provider = str(meta.get("provider", "rule"))
            agent.last_model = str(meta.get("model", "builtin"))
            agent.last_decision_reason = str(meta.get("reason", "builtin-heuristic"))
            agent.last_decision_preview = str(meta.get("preview", ""))
            agent.last_decision_prompt_preview = str(meta.get("prompt_preview", ""))
            agent.last_decision_latency_ms = int(meta.get("latency_ms", 0) or 0)
            append_model_event(
                world,
                agent,
                {
                    "kind": "decision",
                    "provider": agent.last_provider,
                    "model": agent.last_model,
                    "reason": agent.last_decision_reason,
                    "latency_ms": agent.last_decision_latency_ms,
                },
            )

            before_state = {
                "position": (agent.x, agent.y),
                "energy": agent.energy,
                "health": agent.health,
                "sanity": agent.sanity,
                "social_reward": agent.social_reward,
                "intrinsic_reward": agent.intrinsic_reward,
                "inventory": dict(agent.inventory),
                "danger": world.hazard_at(agent.x, agent.y).label if world.hazard_at(agent.x, agent.y) else "",
            }
            world.apply_action(agent, decision)
            after_state = {
                "position": (agent.x, agent.y),
                "energy": agent.energy,
                "health": agent.health,
                "sanity": agent.sanity,
                "social_reward": agent.social_reward,
                "intrinsic_reward": agent.intrinsic_reward,
                "inventory": dict(agent.inventory),
                "danger": world.hazard_at(agent.x, agent.y).label if world.hazard_at(agent.x, agent.y) else "",
            }
            feedback = world.summarize_feedback(
                before=before_state,
                after=after_state,
                decision=decision,
                agent=agent,
            )
            world.apply_feedback_adaptation(
                agent=agent,
                before=before_state,
                after=after_state,
                decision=decision,
            )
            agent.note_cycle(
                {
                    "day": world.day,
                    "tick": world.tick,
                    "phase": world.phase_name,
                    "perception": loop_state["perception"],
                    "retrieval_count": len(loop_state["retrieval"]),
                    "dominant_tensions": loop_state["motivation"]["dominant_tensions"],
                    "decision_type": decision.get("type", "unknown"),
                    "feedback": feedback,
                }
            )

        world.process_commitments()
        world.respawn_resources()

    final_snapshot = world.snapshot()
    return {
        "meta": {
            "mode": mode,
            "seed": seed,
            "strict_llm": strict_llm,
            "decision_cadence": decision_cadence,
            "days_requested": days,
            "ticks_simulated": total_ticks,
            "final_day": world.day,
            "final_tick": world.tick,
        },
        "daily_summaries": daily_summaries,
        "final_provider_health": final_snapshot["meta"]["provider_health"],
        "execution_profile": {
            "llm_decision_calls": llm_decision_calls,
            "cached_decision_reuses": cached_decision_reuses,
        },
        "final_agents": final_agent_summaries(world),
        "final_world": {
            "resource_count": len(final_snapshot["resources"]),
            "building_count": len(final_snapshot["buildings"]),
            "commitment_count": len(final_snapshot["commitments"]),
        },
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def top_tension_line(summary: dict[str, Any]) -> str:
    dominant = Counter(summary["dominant_tension_counts"]).most_common(1)
    if not dominant:
        return "n/a"
    return f"{dominant[0][0]} ({dominant[0][1]})"


def report_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    final_agents = report["final_agents"]
    lines = [
        f"# Closed-Loop Experiment Report - {meta['days_requested']} Days",
        "",
        f"- mode: `{meta['mode']}`",
        f"- strict_llm: `{meta['strict_llm']}`",
        f"- decision_cadence: `{meta.get('decision_cadence', 1)}`",
        f"- seed: `{meta['seed']}`",
        f"- ticks_simulated: `{meta['ticks_simulated']}`",
        f"- final_day_counter: `{meta['final_day']}`",
        "",
        "## Execution Profile",
        "",
        f"- llm_decision_calls: `{report.get('execution_profile', {}).get('llm_decision_calls', 0)}`",
        f"- cached_decision_reuses: `{report.get('execution_profile', {}).get('cached_decision_reuses', 0)}`",
        "",
        "## Daily Summary",
        "",
        "| Day | Avg Energy | Avg Health | Avg Sanity | Mission Diversity | Avg Trust | Top Tension | Fulfilled | Broken |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for summary in report["daily_summaries"]:
        lines.append(
            f"| {summary['day']} | {summary['avg_energy']:.2f} | {summary['avg_health']:.2f} | {summary['avg_sanity']:.2f} | "
            f"{summary['mission_diversity']} | {summary['avg_trust']:.2f} | {top_tension_line(summary)} | "
            f"{summary['fulfilled_commitments_total']} | {summary['broken_commitments_total']} |"
        )

    lines.extend(
        [
            "",
            "## Final Agents",
            "",
            "| Agent | Drift | Trust | Fulfilled | Broken | Dominant Tension | Stable Bias | Mission |",
            "| --- | --- | ---: | ---: | ---: | --- | --- | --- |",
        ]
    )
    for agent in final_agents:
        lines.append(
            f"| {agent['name']} | {agent['identity_drift']['label']} ({agent['identity_drift']['score']:.2f}) | "
            f"{agent['trust_score']:.2f} | {agent['fulfilled_commitments']} | {agent['broken_commitments']} | "
            f"{agent['dominant_tension']} | {agent['dominant_stable_bias']} | {agent['mission']} |"
        )

    return "\n".join(lines) + "\n"


def comparison_markdown(reports: list[dict[str, Any]]) -> str:
    lines = [
        "# Closed-Loop Experiment Comparison",
        "",
        "| Horizon | Avg Energy (final day) | Avg Trust (final day) | Mission Diversity (final day) | Fulfilled | Broken | Top Tension |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for report in reports:
        last = report["daily_summaries"][-1]
        lines.append(
            f"| {report['meta']['days_requested']} days | {last['avg_energy']:.2f} | {last['avg_trust']:.2f} | "
            f"{last['mission_diversity']} | {last['fulfilled_commitments_total']} | {last['broken_commitments_total']} | "
            f"{top_tension_line(last)} |"
        )

    if len(reports) >= 2:
        short = reports[0]["daily_summaries"][-1]
        long = reports[1]["daily_summaries"][-1]
        lines.extend(
            [
                "",
                "## Difference Snapshot",
                "",
                f"- mission diversity delta: `{long['mission_diversity'] - short['mission_diversity']}`",
                f"- avg trust delta: `{round(long['avg_trust'] - short['avg_trust'], 2)}`",
                f"- fulfilled commitments delta: `{long['fulfilled_commitments_total'] - short['fulfilled_commitments_total']}`",
                f"- broken commitments delta: `{long['broken_commitments_total'] - short['broken_commitments_total']}`",
                f"- final top tension (short): `{top_tension_line(short)}`",
                f"- final top tension (long): `{top_tension_line(long)}`",
            ]
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop Silicon Matrix experiments and export reports.")
    parser.add_argument("--days", type=int, nargs="+", default=[15, 30], help="Experiment horizons to run.")
    parser.add_argument("--mode", type=str, default="rule", choices=["rule", "ollama", "remote"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--strict-llm", action="store_true", help="Enable strict_llm when mode is remote or ollama.")
    parser.add_argument("--decision-cadence", type=int, default=1, help="When >1 and mode=ollama, reuse local plans between model calls.")
    parser.add_argument("--remote-model", type=str, default=os.getenv("SILICON_MATRIX_REMOTE_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--remote-base-url", type=str, default=os.getenv("SILICON_MATRIX_REMOTE_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--remote-api-key", type=str, default=os.getenv("SILICON_MATRIX_REMOTE_API_KEY", ""))
    parser.add_argument("--ollama-model", type=str, default=os.getenv("SILICON_MATRIX_OLLAMA_MODEL", "qwen2.5:7b"))
    parser.add_argument("--ollama-host", type=str, default=os.getenv("SILICON_MATRIX_OLLAMA_HOST", "http://127.0.0.1:11434"))
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []

    if args.mode == "remote" and not args.remote_api_key:
        raise SystemExit("remote mode requires --remote-api-key or SILICON_MATRIX_REMOTE_API_KEY")

    for days in args.days:
        report = run_experiment(
            days,
            mode=args.mode,
            seed=args.seed,
            strict_llm=args.strict_llm,
            remote_model=args.remote_model,
            remote_base_url=args.remote_base_url,
            remote_api_key=args.remote_api_key,
            ollama_model=args.ollama_model,
            ollama_host=args.ollama_host,
            decision_cadence=args.decision_cadence,
        )
        reports.append(report)
        stem = f"{args.mode}_{days}d_seed{args.seed}"
        write_json(REPORT_DIR / f"{stem}.json", report)
        (REPORT_DIR / f"{stem}.md").write_text(report_markdown(report), encoding="utf-8")

    comparison_path = REPORT_DIR / f"{args.mode}_{args.days[0]}d_vs_{args.days[-1]}d_seed{args.seed}_comparison.md"
    comparison_path.write_text(comparison_markdown(reports), encoding="utf-8")

    print(
        json.dumps(
            {
                "report_dir": str(REPORT_DIR),
                "generated": [f"{args.mode}_{days}d_seed{args.seed}" for days in args.days],
                "comparison": comparison_path.name,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
