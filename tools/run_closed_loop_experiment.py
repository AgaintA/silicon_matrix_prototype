from __future__ import annotations

import argparse
import json
import sys
import os
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.minds import MindConfig, build_mind
from backend.simulation import CYCLE_LENGTH, SiliconMatrixWorld


REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "closed_loop"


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
            "days_requested": days,
            "ticks_simulated": total_ticks,
            "final_day": world.day,
            "final_tick": world.tick,
        },
        "daily_summaries": daily_summaries,
        "final_provider_health": final_snapshot["meta"]["provider_health"],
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
        f"- seed: `{meta['seed']}`",
        f"- ticks_simulated: `{meta['ticks_simulated']}`",
        f"- final_day_counter: `{meta['final_day']}`",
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
