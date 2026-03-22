from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .controller import EventDrivenCognitionController
from .memory import JsonMemoryStore
from .minds import MindConfig, build_mind
from .simulation import build_world


BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data" / "memory"


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        os.environ.setdefault(key, value)


load_dotenv(BASE_DIR / ".env")

MIND_MODE = os.getenv("SILICON_MATRIX_MIND", "rule").strip().lower()
STRICT_LLM = os.getenv("SILICON_MATRIX_STRICT_LLM", "").strip().lower() in {"1", "true", "yes", "on"}
DECISION_CADENCE = int(os.getenv("SILICON_MATRIX_DECISION_CADENCE", "3") or "3")

app = FastAPI(title="Silicon Matrix Prototype")
world = build_world()
memory_store = JsonMemoryStore(DATA_DIR)
mind = build_mind(
    MindConfig(
        mode=MIND_MODE,
        strict_llm=STRICT_LLM,
        ollama_model=os.getenv("SILICON_MATRIX_OLLAMA_MODEL", "qwen2.5:7b"),
        ollama_host=os.getenv("SILICON_MATRIX_OLLAMA_HOST", "http://127.0.0.1:11434"),
        remote_model=os.getenv("SILICON_MATRIX_REMOTE_MODEL", "gpt-4.1-mini"),
        remote_base_url=os.getenv("SILICON_MATRIX_REMOTE_BASE_URL", "https://api.openai.com/v1"),
        remote_api_key=os.getenv("SILICON_MATRIX_REMOTE_API_KEY", ""),
    )
)
controller = EventDrivenCognitionController(
    world=world,
    mind=mind,
    mode=MIND_MODE,
    decision_cadence=DECISION_CADENCE,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


async def simulation_loop() -> None:
    while True:
        advance_world()
        await asyncio.sleep(0.45)


def append_model_event(agent, event: dict) -> None:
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


def advance_world() -> None:
    with world.lock:
        previous_phase = world.is_night
        world.tick += 1
        if not previous_phase and world.is_night:
            world.log("Night falls. Agents begin reflection mode.")
        if previous_phase and not world.is_night:
            world.day += 1
            for agent in world.agents:
                world.archive_daily_memories(agent)
                world.consolidate_feedback_profile(agent)
                agent.note_motivation(world.motivation_snapshot(agent))
                reflection = mind.reflect(world, agent)
                agent.mission = reflection["mission"]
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

        for agent in world.agents:
            world.apply_decay(agent)
            loop_state = world.cognitive_loop_state(agent)
            decision = controller.decide(agent, loop_state)
            meta = decision.get("_meta", {})
            agent.last_provider = str(meta.get("provider", "rule"))
            agent.last_model = str(meta.get("model", "builtin"))
            agent.last_decision_reason = str(meta.get("reason", "builtin-heuristic"))
            agent.last_decision_preview = str(meta.get("preview", ""))
            agent.last_decision_prompt_preview = str(meta.get("prompt_preview", ""))
            agent.last_decision_latency_ms = int(meta.get("latency_ms", 0) or 0)
            append_model_event(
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
            memory_store.save_agent(
                {
                    "id": agent.agent_id,
                    "name": agent.name,
                    "day": world.day,
                    "tick": world.tick,
                    "mission": agent.mission,
                    "beliefs": list(agent.beliefs),
                    "short_memory": list(agent.short_memory),
                    "inventory": agent.inventory,
                    "stats": {
                        "energy": agent.energy,
                        "health": agent.health,
                        "sanity": agent.sanity,
                        "boredom": agent.boredom,
                        "social_reward": agent.social_reward,
                        "intrinsic_reward": agent.intrinsic_reward,
                        "cumulative_curiosity": agent.cumulative_curiosity,
                        "trade_cooldown": agent.trade_cooldown,
                    },
                    "personality": agent.personality,
                    "feedback_profile": dict(agent.feedback_profile),
                    "stable_bias_profile": dict(agent.stable_bias_profile),
                    "mission_history": list(agent.mission_history),
                    "motivation_history": list(agent.motivation_history),
                    "bias_history": list(agent.bias_history),
                    "long_term_memory": list(agent.long_term_memory),
                    "known_agents_count": len(agent.known_agents),
                    "visited_tiles_count": len(agent.visited_tiles),
                    "cooperative_actions": agent.cooperative_actions,
                    "fulfilled_commitments": agent.fulfilled_commitments,
                    "broken_commitments": agent.broken_commitments,
                    "active_commitments": [
                        world._commitment_summary(commitment)
                        for commitment in world.commitments_for_agent(agent.agent_id)
                    ],
                    "curiosity_events": agent.curiosity_events,
                    "last_provider": agent.last_provider,
                    "last_model": agent.last_model,
                    "last_decision_reason": agent.last_decision_reason,
                    "last_decision_preview": agent.last_decision_preview,
                    "last_decision_prompt_preview": agent.last_decision_prompt_preview,
                    "last_decision_latency_ms": agent.last_decision_latency_ms,
                    "current_plan": agent.current_plan,
                    "current_plan_status": agent.current_plan_status,
                    "last_interrupt_reason": agent.last_interrupt_reason,
                    "last_reflection_source": agent.last_reflection_source,
                    "last_reflection_reason": agent.last_reflection_reason,
                    "last_reflection_preview": agent.last_reflection_preview,
                    "last_reflection_prompt_preview": agent.last_reflection_prompt_preview,
                    "last_reflection_latency_ms": agent.last_reflection_latency_ms,
                    "last_feedback": agent.last_feedback,
                    "cycle_history": list(agent.cycle_history),
                    "recent_model_events": list(agent.recent_model_events),
                }
            )

        world.process_commitments()
        world.respawn_resources()
        memory_store.save_world_summary(
            {
                "day": world.day,
                "tick": world.tick,
                "phase": world.phase_name,
                "agents": [agent.name for agent in world.agents],
                "commitments": [
                    world._commitment_summary(commitment)
                    for commitment in world.commitments[-12:]
                ],
                "log_head": list(world.logs)[:10],
            }
        )


def metrics_snapshot() -> dict:
    snapshot = world.snapshot()
    health = snapshot["meta"]["provider_health"]
    agent_summaries = [
        {
            "id": agent["id"],
            "name": agent["name"],
            "mission": agent["mission"],
            "provider": agent["last_provider"],
            "model": agent["last_model"],
            "decision_reason": agent["last_decision_reason"],
            "decision_latency_ms": agent["last_decision_latency_ms"],
            "reflection_reason": agent["last_reflection_reason"],
            "reflection_latency_ms": agent["last_reflection_latency_ms"],
            "intrinsic_reward": agent["intrinsic_reward"],
            "cumulative_curiosity": agent["cumulative_curiosity"],
            "personality": agent["personality"],
            "feedback_profile": agent["feedback_profile"],
            "stable_bias_profile": agent["stable_bias_profile"],
            "mission_history": agent["mission_history"],
            "motivation_history": agent["motivation_history"],
            "bias_history": agent["bias_history"],
            "motivation": agent["motivation"],
            "identity_drift": agent["identity_drift"],
            "last_feedback": agent["last_feedback"],
            "current_plan": agent["current_plan"],
            "current_plan_status": agent["current_plan_status"],
            "last_interrupt_reason": agent["last_interrupt_reason"],
            "long_term_memory_size": len(agent["long_term_memory"]),
            "known_agents_count": agent["known_agents_count"],
            "visited_tiles_count": agent["visited_tiles_count"],
            "cooperative_actions": agent["cooperative_actions"],
            "fulfilled_commitments": agent["fulfilled_commitments"],
            "broken_commitments": agent["broken_commitments"],
            "active_commitments": len(agent["active_commitments"]),
            "current_danger": agent["current_danger"],
            "trust_score": agent["trust_score"],
            "recent_event_count": len(agent["recent_model_events"]),
        }
        for agent in snapshot["agents"]
    ]
    return {
        "world": {
            "day": snapshot["meta"]["day"],
            "tick": snapshot["meta"]["tick"],
            "phase": snapshot["meta"]["phase"],
            "experiment_stage": snapshot["meta"]["experiment_stage"],
        },
        "provider_health": health,
        "identity_drift_counts": {
            label: sum(1 for agent in snapshot["agents"] if agent["identity_drift"]["label"] == label)
            for label in ("stable", "emerging", "shifting", "rupture")
        },
        "agents": agent_summaries,
    }


@app.on_event("startup")
async def startup_event() -> None:
    app.state.loop_task = asyncio.create_task(simulation_loop())


@app.on_event("shutdown")
async def shutdown_event() -> None:
    task = getattr(app.state, "loop_task", None)
    if task:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
async def state() -> dict:
    return world.snapshot()


@app.get("/api/config")
async def config() -> dict[str, str]:
    return {
        "mind_mode": MIND_MODE,
        "strict_llm": str(STRICT_LLM).lower(),
        "decision_cadence": str(DECISION_CADENCE),
        "ollama_model": os.getenv("SILICON_MATRIX_OLLAMA_MODEL", "qwen2.5:7b"),
        "ollama_host": os.getenv("SILICON_MATRIX_OLLAMA_HOST", "http://127.0.0.1:11434"),
        "remote_model": os.getenv("SILICON_MATRIX_REMOTE_MODEL", "gpt-4.1-mini"),
        "remote_base_url": os.getenv("SILICON_MATRIX_REMOTE_BASE_URL", "https://api.openai.com/v1"),
        "memory_dir": str(DATA_DIR),
    }


@app.get("/api/metrics")
async def metrics() -> dict:
    return metrics_snapshot()


@app.post("/api/reset")
async def reset() -> dict[str, str]:
    world.reset()
    return {"status": "ok"}
