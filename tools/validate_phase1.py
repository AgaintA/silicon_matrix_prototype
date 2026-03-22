from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.minds import MindConfig, build_mind
from backend.simulation import AGENT_NAMES, CYCLE_LENGTH, WORLD_HEIGHT, WORLD_WIDTH, build_world


ALLOWED_ACTIONS = {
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
    "spawn",
}

EXPECTED_AGENT_COUNT = len(AGENT_NAMES)


def validate_phase1(days: int, mode: str) -> dict[str, Any]:
    world = build_world()
    mind = build_mind(MindConfig(mode=mode))
    total_ticks = CYCLE_LENGTH * days
    errors: list[dict[str, Any]] = []
    reflections = 0
    action_counts: dict[str, int] = {}
    previous_positions = {agent.agent_id: (agent.x, agent.y) for agent in world.agents}

    for step in range(total_ticks):
        previous_phase = world.is_night
        world.tick += 1

        if previous_phase and not world.is_night:
            world.day += 1
            reflections += len(world.agents)
            for agent in world.agents:
                world.archive_daily_memories(agent)
                reflection = mind.reflect(world, agent)
                if "mission" not in reflection or "beliefs" not in reflection:
                    errors.append(
                        {
                            "step": step,
                            "type": "invalid_reflection_payload",
                            "agent": agent.name,
                            "payload": reflection,
                        }
                    )
                    continue
                agent.mission = str(reflection["mission"])
                agent.note_mission(agent.mission)
                agent.beliefs.clear()
                for belief in reflection["beliefs"]:
                    agent.beliefs.append(str(belief))
                agent.daily_log.clear()
                agent.boredom = max(0, agent.boredom - 6)
                agent.social_reward = max(0, agent.social_reward - 2)

        for agent in world.agents:
            world.apply_decay(agent)
            decision = mind.decide(world, agent)
            action_type = str(decision.get("type", "missing"))
            action_counts[action_type] = action_counts.get(action_type, 0) + 1
            if action_type not in ALLOWED_ACTIONS:
                errors.append(
                    {
                        "step": step,
                        "type": "invalid_action",
                        "agent": agent.name,
                        "action": action_type,
                        "decision": decision,
                    }
                )
                continue

            old_position = (agent.x, agent.y)
            world.apply_action(agent, decision)
            new_position = (agent.x, agent.y)

            if abs(new_position[0] - old_position[0]) > 1 or abs(new_position[1] - old_position[1]) > 1:
                errors.append(
                    {
                        "step": step,
                        "type": "movement_jump",
                        "agent": agent.name,
                        "old_position": old_position,
                        "new_position": new_position,
                        "decision": decision,
                    }
                )

            previous_positions[agent.agent_id] = new_position

            if not (0 <= agent.x < WORLD_WIDTH and 0 <= agent.y < WORLD_HEIGHT):
                errors.append(
                    {
                        "step": step,
                        "type": "agent_out_of_bounds",
                        "agent": agent.name,
                        "position": [agent.x, agent.y],
                    }
                )

            for stat_name in ("energy", "health", "sanity"):
                stat_value = getattr(agent, stat_name)
                if not (0 <= stat_value <= 100):
                    errors.append(
                        {
                            "step": step,
                            "type": "stat_out_of_range",
                            "agent": agent.name,
                            "stat": stat_name,
                            "value": stat_value,
                        }
                    )

            if any(amount < 0 for amount in agent.inventory.values()):
                errors.append(
                    {
                        "step": step,
                        "type": "negative_inventory",
                        "agent": agent.name,
                        "inventory": dict(agent.inventory),
                    }
                )

        occupied_buildings: set[tuple[int, int]] = set()
        for building in world.buildings:
            if not (0 <= building.x < WORLD_WIDTH and 0 <= building.y < WORLD_HEIGHT):
                errors.append(
                    {
                        "step": step,
                        "type": "building_out_of_bounds",
                        "building": building.kind,
                        "position": [building.x, building.y],
                    }
                )
            position = (building.x, building.y)
            if position in occupied_buildings:
                errors.append(
                    {
                        "step": step,
                        "type": "duplicate_building_tile",
                        "position": [building.x, building.y],
                    }
                )
            occupied_buildings.add(position)

        for resource in world.resources:
            if not (0 <= resource.x < WORLD_WIDTH and 0 <= resource.y < WORLD_HEIGHT):
                errors.append(
                    {
                        "step": step,
                        "type": "resource_out_of_bounds",
                        "resource": resource.kind,
                        "position": [resource.x, resource.y],
                    }
                )
            if resource.amount < 0:
                errors.append(
                    {
                        "step": step,
                        "type": "negative_resource_amount",
                        "resource": resource.kind,
                        "position": [resource.x, resource.y],
                        "amount": resource.amount,
                    }
                )

        for hazard in world.hazards:
            if not (0 <= hazard.x < WORLD_WIDTH and 0 <= hazard.y < WORLD_HEIGHT):
                errors.append(
                    {
                        "step": step,
                        "type": "hazard_out_of_bounds",
                        "label": hazard.label,
                        "position": [hazard.x, hazard.y],
                    }
                )
            if hazard.radius < 0 or hazard.intensity < 1:
                errors.append(
                    {
                        "step": step,
                        "type": "hazard_invalid_config",
                        "label": hazard.label,
                        "radius": hazard.radius,
                        "intensity": hazard.intensity,
                    }
                )

        if len(world.agents) != EXPECTED_AGENT_COUNT:
            errors.append({"step": step, "type": "agent_count_changed", "count": len(world.agents)})

        world.process_commitments()
        world.respawn_resources()

        if len(errors) >= 20:
            break

    return {
        "days_requested": days,
        "ticks_simulated": min(total_ticks, step + 1),
        "final_day": world.day,
        "final_tick": world.tick,
        "reflections_observed": reflections,
        "action_counts": action_counts,
        "building_count": len(world.buildings),
        "resource_count": len([resource for resource in world.resources if resource.amount > 0]),
        "errors": errors,
        "passed": not errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Silicon Matrix Phase 1 base loop and physics invariants.")
    parser.add_argument("--days", type=int, default=3, help="Number of in-world days to simulate.")
    parser.add_argument(
        "--mode",
        type=str,
        default="rule",
        choices=["rule"],
        help="Mind mode used for deterministic validation.",
    )
    args = parser.parse_args()

    result = validate_phase1(days=args.days, mode=args.mode)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
