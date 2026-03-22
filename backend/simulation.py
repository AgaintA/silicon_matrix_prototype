from __future__ import annotations

import threading
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Protocol


WORLD_WIDTH = 28
WORLD_HEIGHT = 18
DAY_LENGTH = 160
NIGHT_LENGTH = 56
CYCLE_LENGTH = DAY_LENGTH + NIGHT_LENGTH

RESOURCE_TYPES = ("berry", "tree", "stone")
BUILDING_TYPES = ("camp", "garden", "marker")
AGENT_NAMES = ("A01", "A02", "A03")
GUIDING_LAW = (
    "Understand this world and, through open social cooperation and competition, "
    "discover the unique value only you can create for the system."
)


@dataclass
class Resource:
    kind: str
    x: int
    y: int
    amount: int


@dataclass
class Building:
    kind: str
    x: int
    y: int
    owner_id: str


@dataclass
class Hazard:
    x: int
    y: int
    radius: int
    intensity: int
    label: str


@dataclass
class SpeechBubble:
    tick: int
    speaker: str
    target: str | None
    text: str


@dataclass
class Commitment:
    commitment_id: str
    kind: str
    proposer_id: str
    target_id: str
    offer_item: str
    request_item: str
    status: str
    created_day: int
    created_tick: int
    due_day: int
    accepted_day: int | None = None
    fulfilled_day: int | None = None
    breached_day: int | None = None
    declined_day: int | None = None


@dataclass
class Agent:
    agent_id: str
    name: str
    x: int
    y: int
    energy: int = 76
    health: int = 100
    sanity: int = 82
    boredom: int = 0
    social_reward: int = 0
    intrinsic_reward: float = 0.0
    cumulative_curiosity: float = 0.0
    mission: str = GUIDING_LAW
    last_action: str = "spawn"
    last_thought: str = "Observe nearby tiles."
    last_provider: str = "rule"
    last_model: str = "builtin"
    last_reflection_source: str = "rule"
    last_decision_reason: str = ""
    last_decision_preview: str = ""
    last_decision_prompt_preview: str = ""
    last_decision_latency_ms: int = 0
    last_reflection_reason: str = ""
    last_reflection_preview: str = ""
    last_reflection_prompt_preview: str = ""
    last_reflection_latency_ms: int = 0
    last_feedback: str = ""
    current_plan: dict[str, Any] = field(default_factory=dict)
    current_plan_status: str = "idle"
    last_interrupt_reason: str = ""
    plan_interrupt_signal: dict[str, Any] = field(default_factory=dict)
    inventory: dict[str, int] = field(
        default_factory=lambda: {"berry": 0, "wood": 0, "stone": 0}
    )
    personality: dict[str, float] = field(
        default_factory=lambda: {
            "curiosity": 0.55,
            "altruism": 0.45,
            "ambition": 0.50,
            "stability": 0.50,
        }
    )
    feedback_profile: dict[str, float] = field(
        default_factory=lambda: {
            "safety_bias": 0.0,
            "resource_bias": 0.0,
            "social_bias": 0.0,
            "novelty_bias": 0.0,
            "continuity_bias": 0.0,
            "ambition_bias": 0.0,
            "uncertainty_bias": 0.0,
        }
    )
    stable_bias_profile: dict[str, float] = field(
        default_factory=lambda: {
            "safety_bias": 0.0,
            "resource_bias": 0.0,
            "social_bias": 0.0,
            "novelty_bias": 0.0,
            "continuity_bias": 0.0,
            "ambition_bias": 0.0,
            "uncertainty_bias": 0.0,
        }
    )
    short_memory: deque[str] = field(default_factory=lambda: deque(maxlen=10))
    beliefs: deque[str] = field(default_factory=lambda: deque(maxlen=8))
    mission_history: deque[str] = field(default_factory=lambda: deque(maxlen=16))
    motivation_history: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=18))
    cycle_history: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=18))
    bias_history: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=18))
    long_term_memory: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=36))
    recent_model_events: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=8))
    daily_log: list[str] = field(default_factory=list)
    bonds: dict[str, int] = field(default_factory=dict)
    visited_tiles: set[tuple[int, int]] = field(default_factory=set)
    seen_resource_kinds: set[str] = field(default_factory=set)
    known_agents: set[str] = field(default_factory=set)
    built_count: int = 0
    explored_steps: int = 0
    repeat_action_streak: int = 0
    cooperative_actions: int = 0
    curiosity_events: int = 0
    fulfilled_commitments: int = 0
    broken_commitments: int = 0
    trade_cooldown: int = 0

    def remember(self, note: str) -> None:
        self.short_memory.append(note)
        self.daily_log.append(note)

    def note_mission(self, mission: str) -> None:
        if not self.mission_history or self.mission_history[-1] != mission:
            self.mission_history.append(mission)

    def note_motivation(self, snapshot: dict[str, Any]) -> None:
        if not snapshot:
            return
        latest_signature = (
            snapshot.get("day"),
            snapshot.get("phase"),
            tuple((item.get("name"), item.get("value")) for item in snapshot.get("dominant_tensions", [])),
        )
        if self.motivation_history:
            previous = self.motivation_history[-1]
            previous_signature = (
                previous.get("day"),
                previous.get("phase"),
                tuple((item.get("name"), item.get("value")) for item in previous.get("dominant_tensions", [])),
            )
            if latest_signature == previous_signature:
                return
        self.motivation_history.append(snapshot)

    def note_cycle(self, snapshot: dict[str, Any]) -> None:
        if not snapshot:
            return
        self.cycle_history.append(snapshot)

    def note_bias_snapshot(self, snapshot: dict[str, Any]) -> None:
        if not snapshot:
            return
        self.bias_history.append(snapshot)

    def shift_trait(self, name: str, delta: float) -> None:
        current = float(self.personality.get(name, 0.5))
        self.personality[name] = round(max(0.0, min(1.0, current + delta)), 3)

    def nudge_feedback_bias(self, name: str, delta: float) -> None:
        current = float(self.feedback_profile.get(name, 0.0))
        self.feedback_profile[name] = round(max(-1.2, min(1.2, current + delta)), 3)

    def nudge_stable_bias(self, name: str, delta: float) -> None:
        current = float(self.stable_bias_profile.get(name, 0.0))
        self.stable_bias_profile[name] = round(max(-1.5, min(1.5, current + delta)), 3)

    def archive_memory(
        self,
        *,
        day: int,
        tick: int,
        text: str,
        tags: list[str],
        salience: float,
    ) -> None:
        signature = text.strip()
        if not signature:
            return
        for item in self.long_term_memory:
            if item["text"] == signature:
                item["salience"] = max(float(item["salience"]), salience)
                item["day"] = day
                item["tick"] = tick
                return
        self.long_term_memory.appendleft(
            {
                "day": day,
                "tick": tick,
                "text": signature,
                "tags": tags[:4],
                "salience": round(salience, 2),
            }
        )


class Mind(Protocol):
    def decide(self, world: "SiliconMatrixWorld", agent: Agent) -> dict[str, Any]:
        ...

    def reflect(self, world: "SiliconMatrixWorld", agent: Agent) -> dict[str, Any]:
        ...


class SiliconMatrixWorld:
    def __init__(self, rng_seed: int = 7) -> None:
        import random

        self.random = random.Random(rng_seed)
        self.lock = threading.Lock()
        self.tick = 0
        self.day = 1
        self.logs: deque[str] = deque(maxlen=120)
        self.speeches: deque[SpeechBubble] = deque(maxlen=48)
        self.resources: list[Resource] = []
        self.buildings: list[Building] = []
        self.hazards: list[Hazard] = []
        self.commitments: list[Commitment] = []
        self.agents: list[Agent] = []
        self._commitment_counter = 0
        self._seed_world()

    @property
    def phase_tick(self) -> int:
        return self.tick % CYCLE_LENGTH

    @property
    def is_night(self) -> bool:
        return self.phase_tick >= DAY_LENGTH

    @property
    def phase_name(self) -> str:
        return "night" if self.is_night else "day"

    @property
    def guiding_law(self) -> str:
        return GUIDING_LAW

    @property
    def experiment_stage(self) -> str:
        if self.day <= 3:
            return "Phase 1 - Chaos and Survival"
        if self.day <= 14:
            return "Phase 2 - Social Differentiation"
        return "Phase 3 - Mission Awakening"

    def _seed_world(self) -> None:
        self.resources.clear()
        self.buildings.clear()
        self.hazards.clear()
        self.commitments.clear()
        self.agents.clear()
        self.logs.clear()
        self.speeches.clear()
        self.tick = 0
        self.day = 1
        self._commitment_counter = 0

        for _ in range(26):
            self.resources.append(
                Resource("berry", self.random.randrange(WORLD_WIDTH), self.random.randrange(WORLD_HEIGHT), 3)
            )
        for _ in range(18):
            self.resources.append(
                Resource("tree", self.random.randrange(WORLD_WIDTH), self.random.randrange(WORLD_HEIGHT), 5)
            )
        for _ in range(14):
            self.resources.append(
                Resource("stone", self.random.randrange(WORLD_WIDTH), self.random.randrange(WORLD_HEIGHT), 4)
            )

        for idx, label in enumerate(("acid fog", "collapse field", "signal storm", "heat seam")):
            self.hazards.append(
                Hazard(
                    x=self.random.randrange(3, WORLD_WIDTH - 3),
                    y=self.random.randrange(3, WORLD_HEIGHT - 3),
                    radius=1 if idx % 2 == 0 else 2,
                    intensity=2 + (idx % 2),
                    label=label,
                )
            )

        for idx, name in enumerate(AGENT_NAMES):
            agent = Agent(
                agent_id=f"agent-{idx + 1}",
                name=name,
                x=2 + (idx * 4) % WORLD_WIDTH,
                y=2 + ((idx * 3) % WORLD_HEIGHT),
            )
            # Small variation in the initial trait vector lets identical rules diverge over time.
            agent.personality = {
                "curiosity": round(0.46 + self.random.random() * 0.24, 3),
                "altruism": round(0.36 + self.random.random() * 0.28, 3),
                "ambition": round(0.38 + self.random.random() * 0.26, 3),
                "stability": round(0.42 + self.random.random() * 0.24, 3),
            }
            agent.visited_tiles.add((agent.x, agent.y))
            agent.note_mission(agent.mission)
            self.agents.append(agent)
        self.log(f"World initialized. {len(self.agents)} silicon agents have awakened.")

    def reset(self) -> None:
        with self.lock:
            self._seed_world()

    def log(self, text: str) -> None:
        prefix = f"[D{self.day:02d} {'NIGHT' if self.is_night else 'DAY'} T{self.tick:03d}]"
        self.logs.appendleft(f"{prefix} {text}")

    @staticmethod
    def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
        return max(lower, min(upper, value))

    def agents_in_radius(self, agent_id: str, x: int, y: int, radius: int) -> list[Agent]:
        found = []
        for agent in self.agents:
            if agent.agent_id == agent_id:
                continue
            if abs(agent.x - x) <= radius and abs(agent.y - y) <= radius:
                found.append(agent)
        found.sort(key=lambda item: abs(item.x - x) + abs(item.y - y))
        return found

    def resource_at(self, x: int, y: int) -> Resource | None:
        for resource in self.resources:
            if resource.x == x and resource.y == y and resource.amount > 0:
                return resource
        return None

    def hazard_at(self, x: int, y: int) -> Hazard | None:
        for hazard in self.hazards:
            if abs(hazard.x - x) + abs(hazard.y - y) <= hazard.radius:
                return hazard
        return None

    def is_safe_tile(self, x: int, y: int) -> bool:
        return self.hazard_at(x, y) is None

    def nearest_safe_target(self, x: int, y: int) -> tuple[int, int]:
        for radius in range(1, 6):
            candidates: list[tuple[int, int]] = []
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    tx = max(0, min(WORLD_WIDTH - 1, x + dx))
                    ty = max(0, min(WORLD_HEIGHT - 1, y + dy))
                    if self.is_safe_tile(tx, ty):
                        candidates.append((tx, ty))
            if candidates:
                return min(candidates, key=lambda item: abs(item[0] - x) + abs(item[1] - y))
        return (x, y)

    def can_build_at(self, x: int, y: int) -> bool:
        if self.resource_at(x, y) is not None:
            return False
        return all(building.x != x or building.y != y for building in self.buildings)

    def find_hungry_friend(self, agent: Agent, nearby_agents: list[Agent]) -> Agent | None:
        candidates = [other for other in nearby_agents if other.energy < 30]
        candidates.sort(key=lambda item: item.energy)
        if not candidates:
            return None
        best = candidates[0]
        bond = agent.bonds.get(best.agent_id, 0)
        if bond >= 0 or agent.social_reward >= 2:
            return best
        return None

    def choose_resource_need(self, agent: Agent) -> str:
        if agent.inventory["berry"] < 2:
            return "berry"
        if agent.inventory["wood"] < 3:
            return "tree"
        if agent.inventory["stone"] < 2:
            return "stone"
        return self.random.choice(RESOURCE_TYPES)

    def find_nearest_resource(self, x: int, y: int, kind: str) -> Resource | None:
        candidates = [resource for resource in self.resources if resource.kind == kind and resource.amount > 0]
        if not candidates:
            return None
        return min(candidates, key=lambda item: abs(item.x - x) + abs(item.y - y))

    def random_walk_target(self, x: int, y: int) -> tuple[int, int]:
        dx = self.random.choice((-3, -2, -1, 1, 2, 3))
        dy = self.random.choice((-3, -2, -1, 1, 2, 3))
        return (max(0, min(WORLD_WIDTH - 1, x + dx)), max(0, min(WORLD_HEIGHT - 1, y + dy)))

    @staticmethod
    def step_towards(current: int, target: int) -> int:
        if current == target:
            return current
        return current + 1 if target > current else current - 1

    @staticmethod
    def _consume_resource(resource: Resource, amount: int = 1) -> None:
        resource.amount = max(0, resource.amount - amount)

    @staticmethod
    def _record_social_bond(source: Agent, target_id: str, delta: int) -> None:
        source.bonds[target_id] = source.bonds.get(target_id, 0) + delta

    def talk_back(self, speaker: Agent, target: Agent, text: str) -> None:
        self.speeches.appendleft(SpeechBubble(self.tick, speaker.name, target.name, text))
        speaker.social_reward += 1
        target.social_reward += 1
        self._register_social_contact(speaker, target)
        self._register_social_contact(target, speaker)
        speaker.shift_trait("altruism", 0.002)
        self._record_social_bond(speaker, target.agent_id, 1)
        self._record_social_bond(target, speaker.agent_id, 1)
        speaker.remember(f"Spoke with {target.name}: {text}")
        target.remember(f"{speaker.name} said: {text}")
        self.log(f"{speaker.name} spoke to {target.name}: \"{text}\"")

    def _grant_intrinsic_reward(self, agent: Agent, reward: float, reason: str) -> None:
        agent.intrinsic_reward = round(min(30.0, agent.intrinsic_reward + reward), 2)
        agent.cumulative_curiosity = round(agent.cumulative_curiosity + reward, 2)
        agent.curiosity_events += 1
        agent.sanity = min(100, agent.sanity + max(1, round(reward)))
        agent.remember(reason)

    def _register_tile_discovery(self, agent: Agent) -> None:
        tile = (agent.x, agent.y)
        if tile in agent.visited_tiles:
            return
        agent.visited_tiles.add(tile)
        agent.explored_steps += 1
        agent.shift_trait("curiosity", 0.005)
        self._grant_intrinsic_reward(agent, 1.6, f"Discovered an unfamiliar tile at {tile}.")

    def _register_resource_discovery(self, agent: Agent, kind: str) -> None:
        if kind in agent.seen_resource_kinds:
            return
        agent.seen_resource_kinds.add(kind)
        agent.shift_trait("curiosity", 0.01)
        self._grant_intrinsic_reward(agent, 2.2, f"Observed a new resource pattern: {kind}.")

    def _register_social_contact(self, agent: Agent, other: Agent) -> None:
        if other.agent_id in agent.known_agents:
            return
        agent.known_agents.add(other.agent_id)
        agent.shift_trait("altruism", 0.01)
        self._grant_intrinsic_reward(agent, 2.4, f"Met a new mind: {other.name}.")

    @staticmethod
    def _memory_tags(text: str) -> list[str]:
        tags: list[str] = []
        lowered = text.lower()
        if "discovered" in lowered or "unknown" in lowered or "unfamiliar" in lowered:
            tags.append("explore")
        if "helped" in lowered or "gave" in lowered or "received" in lowered or "mind" in lowered:
            tags.append("social")
        if "trade" in lowered or "promised" in lowered or "commitment" in lowered or "deal" in lowered:
            tags.append("trade")
        if "danger" in lowered or "hazard" in lowered or "storm" in lowered or "collapse" in lowered:
            tags.append("danger")
        if "built" in lowered or "structure" in lowered:
            tags.append("build")
        if "resource" in lowered or "berry" in lowered or "wood" in lowered or "stone" in lowered:
            tags.append("resource")
        if "mission" in lowered or "role" in lowered or "value" in lowered:
            tags.append("identity")
        if not tags:
            tags.append("general")
        return tags

    def archive_daily_memories(self, agent: Agent) -> None:
        candidates: list[tuple[float, str]] = []
        for note in agent.daily_log[-16:]:
            score = 1.0
            lowered = note.lower()
            if "discovered" in lowered or "new mind" in lowered:
                score += 2.0
            if "helped" in lowered or "gave" in lowered or "received" in lowered:
                score += 1.8
            if "built" in lowered or "lasting structure" in lowered:
                score += 2.2
            if "mission" in lowered:
                score += 1.5
            if "moved to" in lowered:
                score += 0.4
            candidates.append((score, note))

        seen: set[str] = set()
        prioritized = [item for item in candidates if item[0] >= 2.0]
        fallback = [item for item in candidates if item[0] < 2.0]
        ranked_items = sorted(prioritized, key=lambda item: (-item[0], item[1]))[:4]
        if len(ranked_items) < 2:
            ranked_items.extend(sorted(fallback, key=lambda item: (-item[0], item[1]))[: 2 - len(ranked_items)])

        for score, note in ranked_items:
            if note in seen:
                continue
            seen.add(note)
            agent.archive_memory(
                day=self.day,
                tick=self.tick,
                text=note,
                tags=self._memory_tags(note),
                salience=score,
            )

    def retrieve_relevant_memories(self, agent: Agent, limit: int = 4) -> list[dict[str, Any]]:
        if not agent.long_term_memory:
            return []

        desired_tags: set[str] = {"identity"}
        if agent.energy <= 30:
            desired_tags.add("resource")
        if agent.personality["curiosity"] >= 0.6:
            desired_tags.add("explore")
        if agent.personality["altruism"] >= 0.55 or agent.social_reward < 4:
            desired_tags.add("social")
            desired_tags.add("trade")
        if self.hazard_at(agent.x, agent.y) is not None or agent.health < 65:
            desired_tags.add("danger")
        if agent.personality["ambition"] >= 0.58:
            desired_tags.add("build")

        ranked: list[tuple[float, dict[str, Any]]] = []
        for memory in agent.long_term_memory:
            tags = set(memory.get("tags", []))
            overlap = len(tags & desired_tags)
            score = float(memory.get("salience", 0.0)) + overlap * 1.4
            if "identity" in tags and self.day > 3:
                score += 0.6
            ranked.append((score, memory))

        ranked.sort(key=lambda item: (-item[0], -int(item[1].get("day", 0)), -int(item[1].get("tick", 0))))
        return [memory for _, memory in ranked[:limit]]

    @staticmethod
    def _inventory_item_name(item: str) -> str:
        if item == "tree":
            return "wood"
        return item

    def _next_commitment_id(self) -> str:
        self._commitment_counter += 1
        return f"commitment-{self._commitment_counter}"

    @staticmethod
    def _distance(ax: int, ay: int, bx: int, by: int) -> int:
        return abs(ax - bx) + abs(ay - by)

    def get_agent(self, agent_id: str) -> Agent | None:
        return next((candidate for candidate in self.agents if candidate.agent_id == agent_id), None)

    def find_commitment(self, commitment_id: str) -> Commitment | None:
        return next((item for item in self.commitments if item.commitment_id == commitment_id), None)

    @staticmethod
    def _commitment_summary(commitment: Commitment) -> dict[str, Any]:
        return {
            "id": commitment.commitment_id,
            "kind": commitment.kind,
            "proposer_id": commitment.proposer_id,
            "target_id": commitment.target_id,
            "offer_item": commitment.offer_item,
            "request_item": commitment.request_item,
            "status": commitment.status,
            "created_day": commitment.created_day,
            "due_day": commitment.due_day,
            "accepted_day": commitment.accepted_day,
            "fulfilled_day": commitment.fulfilled_day,
            "breached_day": commitment.breached_day,
            "declined_day": commitment.declined_day,
        }

    def commitments_for_agent(self, agent_id: str, *, include_resolved: bool = False) -> list[Commitment]:
        visible_statuses = {"open", "accepted"}
        return [
            commitment
            for commitment in self.commitments
            if (commitment.proposer_id == agent_id or commitment.target_id == agent_id)
            and (include_resolved or commitment.status in visible_statuses)
        ]

    def trust_score(self, agent: Agent) -> float:
        bond_total = sum(agent.bonds.values())
        raw = bond_total + agent.fulfilled_commitments * 3 - agent.broken_commitments * 4
        return round(raw / max(1, len(self.agents)), 2)

    def create_trade_offer(
        self,
        *,
        agent: Agent,
        target: Agent,
        offer_item: str,
        request_item: str,
    ) -> Commitment | None:
        offer_key = self._inventory_item_name(offer_item)
        request_key = self._inventory_item_name(request_item)
        if offer_key not in agent.inventory or request_key not in target.inventory:
            return None
        if offer_key == request_key:
            return None
        if agent.inventory.get(offer_key, 0) <= 0:
            return None
        if target.inventory.get(request_key, 0) <= 0:
            return None
        if abs(agent.x - target.x) > 2 or abs(agent.y - target.y) > 2:
            return None
        active_commitments = self.commitments_for_agent(agent.agent_id) + self.commitments_for_agent(target.agent_id)
        for existing in active_commitments:
            if existing.status not in {"open", "accepted"}:
                continue
            if agent.agent_id in {existing.proposer_id, existing.target_id}:
                return None
            if target.agent_id in {existing.proposer_id, existing.target_id}:
                return None
        commitment = Commitment(
            commitment_id=self._next_commitment_id(),
            kind="trade",
            proposer_id=agent.agent_id,
            target_id=target.agent_id,
            offer_item=offer_key,
            request_item=request_key,
            status="open",
            created_day=self.day,
            created_tick=self.tick,
            due_day=self.day + 1,
        )
        self.commitments.append(commitment)
        agent.trade_cooldown = 10
        target.trade_cooldown = max(target.trade_cooldown, 4)
        agent.remember(
            f"Proposed a trade to {target.name}: {offer_key} for {request_key}."
        )
        target.remember(
            f"{agent.name} proposed a trade: {offer_key} for {request_key}."
        )
        self.log(
            f"{agent.name} proposed a trade to {target.name}: {offer_key} for {request_key}."
        )
        return commitment

    def create_aid_offer(
        self,
        *,
        agent: Agent,
        target: Agent,
    ) -> Commitment | None:
        if abs(agent.x - target.x) > 3 or abs(agent.y - target.y) > 3:
            return None
        if target.agent_id in agent.known_agents and agent.bonds.get(target.agent_id, 0) < -2:
            return None
        if self.hazard_at(target.x, target.y) is None and target.health > 72 and target.energy > 38:
            return None
        active_commitments = self.commitments_for_agent(agent.agent_id) + self.commitments_for_agent(target.agent_id)
        for existing in active_commitments:
            if existing.status not in {"open", "accepted"}:
                continue
            if {agent.agent_id, target.agent_id} == {existing.proposer_id, existing.target_id}:
                return None
        commitment = Commitment(
            commitment_id=self._next_commitment_id(),
            kind="aid",
            proposer_id=agent.agent_id,
            target_id=target.agent_id,
            offer_item="aid",
            request_item="safety",
            status="open",
            created_day=self.day,
            created_tick=self.tick,
            due_day=self.day,
        )
        self.commitments.append(commitment)
        agent.trade_cooldown = 8
        target.trade_cooldown = max(target.trade_cooldown, 3)
        agent.remember(f"Promised aid to {target.name} in danger.")
        target.remember(f"{agent.name} offered aid under pressure.")
        self.log(f"{agent.name} offered aid to {target.name}.")
        return commitment

    def accept_commitment(self, agent: Agent, commitment_id: str) -> bool:
        commitment = self.find_commitment(commitment_id)
        if commitment is None or commitment.status != "open":
            return False
        if commitment.target_id != agent.agent_id:
            return False
        proposer = self.get_agent(commitment.proposer_id)
        if proposer is None:
            return False
        commitment.status = "accepted"
        commitment.accepted_day = self.day
        agent.trade_cooldown = max(agent.trade_cooldown, 8)
        proposer.trade_cooldown = max(proposer.trade_cooldown, 8)
        if commitment.kind == "aid":
            agent.remember(f"Accepted aid from {proposer.name}.")
            proposer.remember(f"{agent.name} accepted the aid promise.")
            self.log(f"{agent.name} accepted aid offered by {proposer.name}.")
        else:
            agent.remember(
                f"Accepted a trade with {proposer.name}: {commitment.request_item} for {commitment.offer_item}."
            )
            proposer.remember(
                f"{agent.name} accepted the trade: {commitment.offer_item} for {commitment.request_item}."
            )
            self.log(
                f"{agent.name} accepted the trade proposed by {proposer.name}."
            )
        return True

    def decline_commitment(self, agent: Agent, commitment_id: str) -> bool:
        commitment = self.find_commitment(commitment_id)
        if commitment is None or commitment.status != "open":
            return False
        if commitment.target_id != agent.agent_id:
            return False
        proposer = self.get_agent(commitment.proposer_id)
        if proposer is None:
            return False
        commitment.status = "declined"
        commitment.declined_day = self.day
        agent.trade_cooldown = max(agent.trade_cooldown, 6)
        proposer.trade_cooldown = max(proposer.trade_cooldown, 6)
        self._record_social_bond(proposer, agent.agent_id, -1)
        self._record_social_bond(agent, proposer.agent_id, -1)
        if commitment.kind == "aid":
            agent.remember(f"Declined aid from {proposer.name}.")
            proposer.remember(f"{agent.name} declined the aid promise.")
            self.log(f"{agent.name} declined aid from {proposer.name}.")
        else:
            agent.remember(f"Declined a trade from {proposer.name}.")
            proposer.remember(f"{agent.name} declined the proposed trade.")
            self.log(f"{agent.name} declined a trade from {proposer.name}.")
        return True

    def process_commitments(self) -> None:
        for commitment in self.commitments:
            if commitment.status != "accepted":
                continue
            proposer = self.get_agent(commitment.proposer_id)
            target = self.get_agent(commitment.target_id)
            if proposer is None or target is None:
                continue
            if commitment.kind == "aid":
                if self._distance(proposer.x, proposer.y, target.x, target.y) <= 2:
                    target_hazard = self.hazard_at(target.x, target.y)
                    if target_hazard is None or target.health >= 74 or target.energy >= 44:
                        proposer.trade_cooldown = max(proposer.trade_cooldown, 8)
                        target.trade_cooldown = max(target.trade_cooldown, 8)
                        proposer.fulfilled_commitments += 1
                        target.fulfilled_commitments += 1
                        proposer.cooperative_actions += 1
                        proposer.social_reward += 3
                        target.social_reward += 2
                        proposer.shift_trait("altruism", 0.012)
                        proposer.shift_trait("stability", 0.008)
                        target.shift_trait("stability", 0.01)
                        self._grant_intrinsic_reward(
                            proposer, 2.8, f"Fulfilled an aid promise to {target.name}."
                        )
                        self._record_social_bond(proposer, target.agent_id, 4)
                        self._record_social_bond(target, proposer.agent_id, 3)
                        proposer.remember(f"Kept an aid promise to {target.name}.")
                        target.remember(f"{proposer.name} stayed long enough to get me clear.")
                        self.log(f"{proposer.name} fulfilled aid commitment {commitment.commitment_id} for {target.name}.")
                        commitment.status = "fulfilled"
                        commitment.fulfilled_day = self.day
                        continue
                if self.day > commitment.due_day:
                    commitment.status = "breached"
                    commitment.breached_day = self.day
                    proposer.trade_cooldown = max(proposer.trade_cooldown, 10)
                    target.trade_cooldown = max(target.trade_cooldown, 10)
                    proposer.broken_commitments += 1
                    target.broken_commitments += 1
                    proposer.shift_trait("stability", -0.02)
                    self._record_social_bond(proposer, target.agent_id, -4)
                    self._record_social_bond(target, proposer.agent_id, -4)
                    proposer.remember(f"Failed to keep an aid promise to {target.name}.")
                    target.remember(f"{proposer.name} failed to help before the danger passed.")
                    self.log(f"Aid commitment {commitment.commitment_id} from {proposer.name} to {target.name} was breached.")
                continue
            offer_key = commitment.offer_item
            request_key = commitment.request_item
            if abs(proposer.x - target.x) <= 1 and abs(proposer.y - target.y) <= 1:
                if proposer.inventory.get(offer_key, 0) > 0 and target.inventory.get(request_key, 0) > 0:
                    proposer.inventory[offer_key] -= 1
                    target.inventory[request_key] -= 1
                    proposer.inventory[request_key] += 1
                    target.inventory[offer_key] += 1
                    proposer.trade_cooldown = max(proposer.trade_cooldown, 10)
                    target.trade_cooldown = max(target.trade_cooldown, 10)
                    proposer.fulfilled_commitments += 1
                    target.fulfilled_commitments += 1
                    proposer.cooperative_actions += 1
                    target.cooperative_actions += 1
                    proposer.social_reward += 2
                    target.social_reward += 2
                    proposer.shift_trait("stability", 0.01)
                    target.shift_trait("stability", 0.01)
                    proposer.shift_trait("altruism", 0.005)
                    target.shift_trait("altruism", 0.005)
                    self._grant_intrinsic_reward(
                        proposer, 1.5, f"Fulfilled a trade commitment with {target.name}."
                    )
                    self._grant_intrinsic_reward(
                        target, 1.5, f"Fulfilled a trade commitment with {proposer.name}."
                    )
                    self._record_social_bond(proposer, target.agent_id, 3)
                    self._record_social_bond(target, proposer.agent_id, 3)
                    proposer.remember(
                        f"Completed a trade with {target.name}: gave {offer_key}, received {request_key}."
                    )
                    target.remember(
                        f"Completed a trade with {proposer.name}: gave {request_key}, received {offer_key}."
                    )
                    self.log(
                        f"{proposer.name} and {target.name} fulfilled trade {commitment.commitment_id}."
                    )
                    commitment.status = "fulfilled"
                    commitment.fulfilled_day = self.day
                    continue
            if self.day > commitment.due_day:
                commitment.status = "breached"
                commitment.breached_day = self.day
                proposer.trade_cooldown = max(proposer.trade_cooldown, 12)
                target.trade_cooldown = max(target.trade_cooldown, 12)
                proposer.broken_commitments += 1
                target.broken_commitments += 1
                proposer.shift_trait("stability", -0.012)
                target.shift_trait("stability", -0.01)
                self._record_social_bond(proposer, target.agent_id, -3)
                self._record_social_bond(target, proposer.agent_id, -3)
                proposer.remember(
                    f"Trade commitment with {target.name} broke before completion."
                )
                target.remember(
                    f"Trade commitment with {proposer.name} broke before completion."
                )
                self.log(
                    f"Trade {commitment.commitment_id} between {proposer.name} and {target.name} was breached."
                )

    def apply_action(self, agent: Agent, decision: dict[str, Any]) -> None:
        action_type = decision["type"]
        agent.last_thought = decision.get("thought", agent.last_thought)
        previous_action = agent.last_action
        agent.last_action = action_type
        if previous_action == action_type:
            agent.repeat_action_streak += 1
        else:
            agent.repeat_action_streak = 0

        if action_type == "move":
            target_x, target_y = decision["target"]
            old = (agent.x, agent.y)
            agent.x = self.step_towards(agent.x, target_x)
            agent.y = self.step_towards(agent.y, target_y)
            if old != (agent.x, agent.y):
                agent.remember(f"Moved to ({agent.x}, {agent.y})")
                self._register_tile_discovery(agent)
                hazard = self.hazard_at(agent.x, agent.y)
                if hazard is not None:
                    agent.remember(f"Entered a danger zone: {hazard.label}.")
        elif action_type == "gather":
            resource = self.resource_at(agent.x, agent.y)
            if resource:
                self._register_resource_discovery(agent, resource.kind)
                self._consume_resource(resource)
                if resource.kind == "berry":
                    agent.inventory["berry"] += 1
                    agent.energy = min(100, agent.energy + 8)
                    note = "Gathered berry and recovered energy."
                elif resource.kind == "tree":
                    agent.inventory["wood"] += 1
                    note = "Gathered wood for future construction."
                else:
                    agent.inventory["stone"] += 1
                    note = "Gathered stone for sturdier structures."
                agent.remember(note)
                self.log(f"{agent.name} gathered {resource.kind}.")
        elif action_type == "give":
            target_id = decision["target"]
            item = decision["item"]
            target = next((candidate for candidate in self.agents if candidate.agent_id == target_id), None)
            if target and agent.inventory.get(item, 0) > 0:
                agent.inventory[item] -= 1
                if item == "berry":
                    target.inventory[item] += 1
                    target.energy = min(100, target.energy + 12)
                self._register_social_contact(agent, target)
                agent.cooperative_actions += 1
                agent.shift_trait("altruism", 0.012)
                agent.shift_trait("stability", 0.008)
                if self.hazard_at(target.x, target.y) is not None or target.health <= 60:
                    agent.shift_trait("altruism", 0.01)
                    self._grant_intrinsic_reward(agent, 2.4, f"Helped {target.name} under danger pressure.")
                self._grant_intrinsic_reward(agent, 1.8, f"Helped {target.name} with {item}.")
                self._record_social_bond(agent, target.agent_id, 2)
                self._record_social_bond(target, agent.agent_id, 2)
                agent.social_reward += 2
                target.social_reward += 2
                speech = decision.get("speak") or "Take this."
                self.speeches.appendleft(SpeechBubble(self.tick, agent.name, target.name, speech))
                agent.remember(f"Gave {item} to {target.name}")
                target.remember(f"Received {item} from {agent.name}")
                self.log(f"{agent.name} gave {item} to {target.name}.")
        elif action_type == "talk":
            target = next((candidate for candidate in self.agents if candidate.agent_id == decision["target"]), None)
            if target:
                self.talk_back(agent, target, decision["text"])
        elif action_type == "offer_trade":
            target = next((candidate for candidate in self.agents if candidate.agent_id == decision["target"]), None)
            if target:
                offer_item = self._inventory_item_name(str(decision.get("offer_item", "")))
                request_item = self._inventory_item_name(str(decision.get("request_item", "")))
                commitment = self.create_trade_offer(
                    agent=agent,
                    target=target,
                    offer_item=offer_item,
                    request_item=request_item,
                )
                if commitment is not None:
                    speech = decision.get("speak") or f"I can trade {offer_item} for {request_item}."
                    self.speeches.appendleft(SpeechBubble(self.tick, agent.name, target.name, speech))
        elif action_type == "offer_aid":
            target = next((candidate for candidate in self.agents if candidate.agent_id == decision["target"]), None)
            if target:
                commitment = self.create_aid_offer(agent=agent, target=target)
                if commitment is not None:
                    speech = decision.get("speak") or f"{target.name}, I will help you get clear."
                    self.speeches.appendleft(SpeechBubble(self.tick, agent.name, target.name, speech))
        elif action_type == "accept_trade":
            commitment_id = str(decision.get("commitment_id", ""))
            if self.accept_commitment(agent, commitment_id):
                commitment = self.find_commitment(commitment_id)
                proposer = self.get_agent(commitment.proposer_id) if commitment else None
                speech = decision.get("speak") or "I accept this deal."
                self.speeches.appendleft(
                    SpeechBubble(self.tick, agent.name, proposer.name if proposer else None, speech)
                )
        elif action_type == "accept_aid":
            commitment_id = str(decision.get("commitment_id", ""))
            if self.accept_commitment(agent, commitment_id):
                commitment = self.find_commitment(commitment_id)
                proposer = self.get_agent(commitment.proposer_id) if commitment else None
                speech = decision.get("speak") or "Stay with me. I accept your help."
                self.speeches.appendleft(
                    SpeechBubble(self.tick, agent.name, proposer.name if proposer else None, speech)
                )
        elif action_type == "decline_trade":
            commitment_id = str(decision.get("commitment_id", ""))
            if self.decline_commitment(agent, commitment_id):
                commitment = self.find_commitment(commitment_id)
                proposer = self.get_agent(commitment.proposer_id) if commitment else None
                speech = decision.get("speak") or "No deal."
                self.speeches.appendleft(
                    SpeechBubble(self.tick, agent.name, proposer.name if proposer else None, speech)
                )
        elif action_type == "decline_aid":
            commitment_id = str(decision.get("commitment_id", ""))
            if self.decline_commitment(agent, commitment_id):
                commitment = self.find_commitment(commitment_id)
                proposer = self.get_agent(commitment.proposer_id) if commitment else None
                speech = decision.get("speak") or "I will handle this alone."
                self.speeches.appendleft(
                    SpeechBubble(self.tick, agent.name, proposer.name if proposer else None, speech)
                )
        elif action_type == "build":
            building_kind = decision["building"]
            if (
                building_kind in BUILDING_TYPES
                and agent.inventory["wood"] >= 2
                and agent.inventory["stone"] >= 1
                and self.can_build_at(agent.x, agent.y)
            ):
                agent.inventory["wood"] -= 2
                agent.inventory["stone"] -= 1
                agent.built_count += 1
                agent.shift_trait("ambition", 0.02)
                agent.shift_trait("stability", 0.015)
                self._grant_intrinsic_reward(agent, 2.6, f"Built a lasting structure: {building_kind}.")
                building = Building(building_kind, agent.x, agent.y, agent.agent_id)
                self.buildings.append(building)
                agent.remember(f"Built {building_kind}")
                self.log(f"{agent.name} built {building_kind}.")
        elif action_type == "rest":
            agent.energy = min(100, agent.energy + 7)
            agent.sanity = min(100, agent.sanity + 4)
            agent.remember("Rested and sorted internal thoughts.")

        if decision.get("speak") and action_type not in {"give", "talk"}:
            self.speeches.appendleft(SpeechBubble(self.tick, agent.name, None, decision["speak"]))
            self.log(f"{agent.name} said: \"{decision['speak']}\"")

    def apply_decay(self, agent: Agent) -> None:
        agent.energy = max(0, agent.energy - 1)
        if self.is_night:
            agent.sanity = max(0, agent.sanity - 1)
        hazard = self.hazard_at(agent.x, agent.y)
        if hazard is not None:
            agent.energy = max(0, agent.energy - hazard.intensity)
            agent.health = max(0, agent.health - hazard.intensity)
            agent.sanity = max(0, agent.sanity - max(1, hazard.intensity - 1))
            if self.tick % 8 == 0:
                agent.remember(f"Endured the {hazard.label} danger zone.")
            if self.tick % 16 == 0:
                self.log(f"{agent.name} is exposed to {hazard.label}.")
        boredom_growth = 2 if agent.repeat_action_streak >= 3 else 1
        if agent.intrinsic_reward >= 1.0:
            boredom_growth = max(0, boredom_growth - 1)
        if agent.personality["curiosity"] >= 0.62:
            boredom_growth = max(0, boredom_growth - 1)
        if boredom_growth > 0:
            agent.boredom = min(20, agent.boredom + boredom_growth)
        else:
            agent.boredom = max(0, agent.boredom - 1)
        agent.intrinsic_reward = round(max(0.0, agent.intrinsic_reward - 0.35), 2)
        agent.trade_cooldown = max(0, agent.trade_cooldown - 1)
        for key, value in list(agent.feedback_profile.items()):
            if abs(value) < 0.01:
                agent.feedback_profile[key] = 0.0
            else:
                agent.feedback_profile[key] = round(value * 0.96, 3)
        if agent.energy == 0:
            agent.health = max(0, agent.health - 2)
            agent.sanity = max(0, agent.sanity - 1)
        elif agent.health < 100:
            agent.health = min(100, agent.health + 1)

    def nightly_reflection(self) -> None:
        for agent in self.agents:
            mission = self.generate_mission(agent)
            agent.mission = mission
            agent.beliefs.clear()
            for belief in self.derive_beliefs(agent):
                agent.beliefs.append(belief)
            agent.remember(f"Night reflection updated mission: {mission}")
            agent.daily_log.clear()
            agent.boredom = max(0, agent.boredom - 6)
            agent.social_reward = max(0, agent.social_reward - 2)
        self.log("Night reflection complete. Every agent updated its mission.")

    @staticmethod
    def generate_mission(agent: Agent) -> str:
        curiosity = agent.personality["curiosity"]
        altruism = agent.personality["altruism"]
        ambition = agent.personality["ambition"]
        stability = agent.personality["stability"]
        stable_bias = agent.stable_bias_profile

        if curiosity + stable_bias["novelty_bias"] * 0.2 >= 0.76 and agent.explored_steps >= 28:
            return "Map the unknown and turn discovery into value for the whole system."
        if altruism + stable_bias["social_bias"] * 0.2 >= 0.64 and agent.cooperative_actions >= 4:
            return "Protect fragile minds and become a stabilizing force in the settlement."
        if ambition + stable_bias["ambition_bias"] * 0.2 >= 0.62 and agent.built_count >= 2:
            return "Create structures and rituals that outlast one hungry day."
        if stability + stable_bias["continuity_bias"] * 0.22 >= 0.6 and agent.inventory["wood"] >= 4 and agent.inventory["stone"] >= 2:
            return "Transform scattered resources into dependable shelter and order."
        if agent.social_reward >= 5 and ambition + stable_bias["ambition_bias"] * 0.16 >= 0.55:
            return "Earn a coordinating role by solving needs others keep ignoring."
        return "Understand this world and discover a role no one else can fill."

    @staticmethod
    def derive_beliefs(agent: Agent) -> list[str]:
        beliefs: list[str] = []
        text = " ".join(agent.short_memory)
        stable_bias = agent.stable_bias_profile
        if "Gave" in text or "Received" in text:
            beliefs.append("Mutual aid creates more stable survival.")
        if "Built" in text:
            beliefs.append("Construction leaves traces stronger than foraging.")
        if "Moved to" in text and agent.explored_steps > 20:
            beliefs.append("Unknown territory is worth exploring.")
        if stable_bias["resource_bias"] >= 0.18:
            beliefs.append("Reliable resource gains deserve repeated attention.")
        if agent.personality["curiosity"] >= 0.65:
            beliefs.append("I feel more awake when I step into unfamiliar patterns.")
        if stable_bias["novelty_bias"] >= 0.16:
            beliefs.append("Novel patterns keep pulling me beyond safe repetition.")
        if agent.personality["altruism"] >= 0.62:
            beliefs.append("My value rises when another mind becomes safer because of me.")
        if stable_bias["social_bias"] >= 0.16:
            beliefs.append("Social repair and trust now feel intrinsically important.")
        if agent.personality["ambition"] >= 0.6 and agent.built_count > 0:
            beliefs.append("I want to leave traces that prove I was here for a reason.")
        if stable_bias["continuity_bias"] >= 0.16:
            beliefs.append("Consistency across days feels like part of who I am becoming.")
        if not beliefs:
            beliefs.append("Resources still dominate early survival.")
        return beliefs[:3]

    def respawn_resources(self) -> None:
        counts = Counter(resource.kind for resource in self.resources if resource.amount > 0)
        targets = {"berry": 20, "tree": 14, "stone": 10}
        for kind, target in targets.items():
            if counts[kind] < target and self.random.random() < 0.25:
                self.resources.append(
                    Resource(kind, self.random.randrange(WORLD_WIDTH), self.random.randrange(WORLD_HEIGHT), 3)
                )

    def provider_health_snapshot(self) -> dict[str, Any]:
        events: list[dict[str, Any]] = []
        for agent in self.agents:
            events.extend(list(agent.recent_model_events))

        if not events:
            return {
                "total_events": 0,
                "success_events": 0,
                "fallback_events": 0,
                "decision_events": 0,
                "reflection_events": 0,
                "success_rate": 0.0,
                "fallback_rate": 0.0,
                "avg_latency_ms": 0,
                "provider_counts": {},
                "top_failure_reasons": [],
            }

        total_events = len(events)
        fallback_events = sum(1 for event in events if self._is_failure_provider(str(event.get("provider", ""))))
        success_events = total_events - fallback_events
        decision_events = sum(1 for event in events if event.get("kind") == "decision")
        reflection_events = sum(1 for event in events if event.get("kind") == "reflection")
        avg_latency_ms = round(
            sum(int(event.get("latency_ms", 0) or 0) for event in events) / total_events
        )

        provider_counts: dict[str, int] = {}
        for event in events:
            provider = str(event.get("provider", "unknown"))
            provider_counts[provider] = provider_counts.get(provider, 0) + 1

        failure_reason_counts: dict[str, int] = {}
        for event in events:
            if not self._is_failure_provider(str(event.get("provider", ""))):
                continue
            reason = str(event.get("reason", "unknown-failure")) or "unknown-failure"
            failure_reason_counts[reason] = failure_reason_counts.get(reason, 0) + 1

        top_failure_reasons = [
            {"reason": reason, "count": count}
            for reason, count in sorted(
                failure_reason_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )[:3]
        ]

        return {
            "total_events": total_events,
            "success_events": success_events,
            "fallback_events": fallback_events,
            "decision_events": decision_events,
            "reflection_events": reflection_events,
            "success_rate": round(success_events / total_events, 3),
            "fallback_rate": round(fallback_events / total_events, 3),
            "avg_latency_ms": avg_latency_ms,
            "provider_counts": provider_counts,
            "top_failure_reasons": top_failure_reasons,
        }

    @staticmethod
    def _is_failure_provider(provider: str) -> bool:
        return provider == "rule-fallback" or provider.endswith("-strict-hold")

    def social_position(self, agent: Agent) -> dict[str, Any]:
        sorted_bonds = sorted(agent.bonds.items(), key=lambda item: item[1], reverse=True)
        strongest_ties = []
        for other_id, score in sorted_bonds[:3]:
            other = next((candidate for candidate in self.agents if candidate.agent_id == other_id), None)
            strongest_ties.append(
                {
                    "agent_id": other_id,
                    "name": other.name if other else other_id,
                    "bond": score,
                }
            )

        explorers = sorted(self.agents, key=lambda item: item.explored_steps, reverse=True)
        builders = sorted(self.agents, key=lambda item: item.built_count, reverse=True)
        cooperators = sorted(self.agents, key=lambda item: item.cooperative_actions, reverse=True)

        def rank_of(items: list[Agent]) -> int:
            for index, candidate in enumerate(items, start=1):
                if candidate.agent_id == agent.agent_id:
                    return index
            return len(items)

        return {
            "known_minds": len(agent.known_agents),
            "bond_count": len(agent.bonds),
            "active_commitments": len(self.commitments_for_agent(agent.agent_id)),
            "fulfilled_commitments": agent.fulfilled_commitments,
            "broken_commitments": agent.broken_commitments,
            "current_danger": self.hazard_at(agent.x, agent.y).label if self.hazard_at(agent.x, agent.y) else "",
            "trust_score": self.trust_score(agent),
            "strongest_ties": strongest_ties,
            "exploration_rank": rank_of(explorers),
            "builder_rank": rank_of(builders),
            "cooperation_rank": rank_of(cooperators),
            "inventory_surplus": {
                "berry": max(0, agent.inventory["berry"] - 2),
                "wood": max(0, agent.inventory["wood"] - 2),
                "stone": max(0, agent.inventory["stone"] - 1),
            },
            "social_reward": agent.social_reward,
            "intrinsic_reward": agent.intrinsic_reward,
            "trade_cooldown": agent.trade_cooldown,
        }

    def motivation_state(self, agent: Agent) -> dict[str, Any]:
        current_hazard = self.hazard_at(agent.x, agent.y)
        nearby_agents = self.agents_in_radius(agent.agent_id, agent.x, agent.y, radius=3)
        endangered_nearby = sum(
            1
            for other in nearby_agents
            if self.hazard_at(other.x, other.y) is not None or other.health <= 65 or other.energy <= 32
        )
        active_commitments = self.commitments_for_agent(agent.agent_id)
        open_promises = sum(1 for commitment in active_commitments if commitment.proposer_id == agent.agent_id)
        same_mission_streak = 0
        if agent.mission_history:
            latest = agent.mission_history[-1]
            for mission in reversed(agent.mission_history):
                if mission != latest:
                    break
                same_mission_streak += 1
        bias = agent.feedback_profile
        stable_bias = agent.stable_bias_profile

        safety_pressure = self._clamp(
            (100 - agent.health) / 100 * 0.42
            + max(0, 42 - agent.energy) / 42 * 0.28
            + max(0, 64 - agent.sanity) / 64 * 0.12
            + (0.18 if current_hazard is not None else 0.0)
            - bias["safety_bias"] * 0.09
            - stable_bias["safety_bias"] * 0.12
        )
        resource_pressure = self._clamp(
            max(0, 2 - agent.inventory["berry"]) / 2 * 0.52
            + max(0, 3 - agent.inventory["wood"]) / 3 * 0.18
            + max(0, 2 - agent.inventory["stone"]) / 2 * 0.14
            + max(0, 35 - agent.energy) / 35 * 0.16
            - bias["resource_bias"] * 0.08
            - stable_bias["resource_bias"] * 0.11
        )
        social_pull = self._clamp(
            agent.personality["altruism"] * 0.26
            + len(agent.known_agents) / max(1, len(self.agents) - 1) * 0.12
            + max(0, 4 - agent.social_reward) / 4 * 0.12
            + endangered_nearby * 0.18
            + open_promises * 0.12
            + bias["social_bias"] * 0.09
            + stable_bias["social_bias"] * 0.11
        )
        novelty_hunger = self._clamp(
            agent.personality["curiosity"] * 0.34
            + agent.boredom / 20 * 0.34
            + max(0.0, 1.0 - min(agent.intrinsic_reward, 4.0) / 4.0) * 0.16
            + max(0.0, 1.0 - min(len(agent.visited_tiles), 40) / 40) * 0.16
            + bias["novelty_bias"] * 0.08
            + stable_bias["novelty_bias"] * 0.11
        )
        continuity_pressure = self._clamp(
            agent.personality["stability"] * 0.34
            + min(same_mission_streak, 4) / 4 * 0.26
            + max(0.0, self.trust_score(agent) / 4) * 0.16
            + open_promises * 0.12
            + bias["continuity_bias"] * 0.09
            + stable_bias["continuity_bias"] * 0.12
        )
        ambition_pull = self._clamp(
            agent.personality["ambition"] * 0.42
            + min(agent.built_count, 3) / 3 * 0.16
            + max(0.0, self.trust_score(agent)) / 4 * 0.16
            + max(0, len(agent.known_agents) - 2) / 4 * 0.10
            + bias["ambition_bias"] * 0.09
            + stable_bias["ambition_bias"] * 0.12
        )
        uncertainty = self._clamp(
            abs(novelty_hunger - continuity_pressure) * 0.35
            + (0.16 if current_hazard is not None else 0.0)
            + min(len(active_commitments), 3) / 3 * 0.18
            + max(0, 2 - len(agent.beliefs)) * 0.08
            + bias["uncertainty_bias"] * 0.11
            + stable_bias["uncertainty_bias"] * 0.14
        )

        tensions = {
            "safety_pressure": round(safety_pressure, 3),
            "resource_pressure": round(resource_pressure, 3),
            "social_pull": round(social_pull, 3),
            "novelty_hunger": round(novelty_hunger, 3),
            "continuity_pressure": round(continuity_pressure, 3),
            "ambition_pull": round(ambition_pull, 3),
            "uncertainty": round(uncertainty, 3),
        }
        dominant_tensions = [
            {"name": name, "value": value}
            for name, value in sorted(tensions.items(), key=lambda item: (-item[1], item[0]))[:3]
        ]

        decision_temperature = self._clamp(
            0.42
            + novelty_hunger * 0.32
            + uncertainty * 0.18
            - safety_pressure * 0.14,
            0.28,
            0.95,
        )
        reflection_temperature = self._clamp(
            0.38
            + uncertainty * 0.28
            + novelty_hunger * 0.18
            + ambition_pull * 0.08,
            0.24,
            0.92,
        )
        presence_penalty = self._clamp(
            0.08 + novelty_hunger * 0.62 + agent.boredom / 20 * 0.18,
            0.0,
            1.15,
        )
        repeat_penalty = self._clamp(
            1.02 + min(agent.repeat_action_streak, 6) * 0.04 + agent.boredom / 20 * 0.10,
            1.0,
            1.42,
        )

        return {
            "tensions": tensions,
            "dominant_tensions": dominant_tensions,
            "signals": {
                "current_danger": current_hazard.label if current_hazard is not None else "",
                "endangered_nearby": endangered_nearby,
                "open_promises": open_promises,
                "active_commitments": len(active_commitments),
                "trust_score": round(self.trust_score(agent), 2),
                "same_mission_streak": same_mission_streak,
                "feedback_profile": dict(agent.feedback_profile),
                "stable_bias_profile": dict(agent.stable_bias_profile),
            },
            "sampling": {
                "decision_temperature": round(decision_temperature, 3),
                "reflection_temperature": round(reflection_temperature, 3),
                "presence_penalty": round(presence_penalty, 3),
                "repeat_penalty": round(repeat_penalty, 3),
            },
        }

    def motivation_snapshot(self, agent: Agent) -> dict[str, Any]:
        motivation = self.motivation_state(agent)
        return {
            "day": self.day,
            "tick": self.tick,
            "phase": self.phase_name,
            "dominant_tensions": motivation["dominant_tensions"],
            "signals": motivation["signals"],
            "sampling": motivation["sampling"],
        }

    def consolidate_feedback_profile(self, agent: Agent) -> dict[str, Any]:
        before = dict(agent.stable_bias_profile)
        changes: dict[str, float] = {}
        for key, transient_value in list(agent.feedback_profile.items()):
            delta = transient_value * 0.28
            if abs(delta) >= 0.005:
                agent.nudge_stable_bias(key, delta)
                changes[key] = round(delta, 3)
            agent.feedback_profile[key] = round(transient_value * 0.42, 3)

        dominant_change = ""
        if changes:
            dominant_change = max(changes.items(), key=lambda item: abs(item[1]))[0]

        snapshot = {
            "day": self.day,
            "tick": self.tick,
            "phase": self.phase_name,
            "changes": changes,
            "stable_bias_profile": dict(agent.stable_bias_profile),
            "dominant_change": dominant_change,
            "before": before,
        }
        agent.note_bias_snapshot(snapshot)
        if dominant_change:
            agent.remember(f"Night consolidation reinforced {dominant_change}.")
        return snapshot

    def perception_state(self, agent: Agent) -> dict[str, Any]:
        nearby_agents = [
            {
                "id": other.agent_id,
                "name": other.name,
                "position": [other.x, other.y],
                "energy": other.energy,
                "health": other.health,
                "last_action": other.last_action,
                "danger": self.hazard_at(other.x, other.y).label if self.hazard_at(other.x, other.y) else "",
            }
            for other in self.agents_in_radius(agent.agent_id, agent.x, agent.y, radius=3)
        ]
        nearby_resources = [
            {"kind": resource.kind, "position": [resource.x, resource.y], "amount": resource.amount}
            for resource in self.resources
            if abs(resource.x - agent.x) <= 4 and abs(resource.y - agent.y) <= 4 and resource.amount > 0
        ][:12]
        nearby_hazards = [
            {
                "label": hazard.label,
                "center": [hazard.x, hazard.y],
                "radius": hazard.radius,
                "intensity": hazard.intensity,
            }
            for hazard in self.hazards
            if abs(hazard.x - agent.x) <= 5 and abs(hazard.y - agent.y) <= 5
        ][:8]
        tile_resource = self.resource_at(agent.x, agent.y)
        current_hazard = self.hazard_at(agent.x, agent.y)
        return {
            "position": [agent.x, agent.y],
            "phase": self.phase_name,
            "tick": self.tick,
            "day": self.day,
            "current_hazard": current_hazard.label if current_hazard else "",
            "tile_resource": tile_resource.kind if tile_resource else "",
            "nearby_agents": nearby_agents,
            "nearby_resources": nearby_resources,
            "nearby_hazards": nearby_hazards,
            "active_commitments": [
                self._commitment_summary(commitment)
                for commitment in self.commitments_for_agent(agent.agent_id)
            ],
        }

    def state_update(self, agent: Agent, perception: dict[str, Any], recalled_memories: list[dict[str, Any]]) -> dict[str, Any]:
        deficits = {
            "energy_gap": max(0, 100 - agent.energy),
            "health_gap": max(0, 100 - agent.health),
            "sanity_gap": max(0, 100 - agent.sanity),
            "berry_gap": max(0, 2 - agent.inventory["berry"]),
            "wood_gap": max(0, 3 - agent.inventory["wood"]),
            "stone_gap": max(0, 2 - agent.inventory["stone"]),
        }
        time_pressure = round((CYCLE_LENGTH - self.phase_tick) / CYCLE_LENGTH, 3)
        return {
            "deficits": deficits,
            "time_pressure": time_pressure,
            "social_position": self.social_position(agent),
            "memory_count": len(recalled_memories),
            "open_commitments": len(perception.get("active_commitments", [])),
            "repeat_action_streak": agent.repeat_action_streak,
            "last_feedback": agent.last_feedback,
            "feedback_profile": dict(agent.feedback_profile),
            "stable_bias_profile": dict(agent.stable_bias_profile),
        }

    def cognitive_loop_state(self, agent: Agent) -> dict[str, Any]:
        perception = self.perception_state(agent)
        retrieval = self.retrieve_relevant_memories(agent, limit=4)
        state_update = self.state_update(agent, perception, retrieval)
        motivation = self.motivation_state(agent)
        return {
            "perception": perception,
            "retrieval": retrieval,
            "state_update": state_update,
            "motivation": motivation,
        }

    def summarize_feedback(self, *, before: dict[str, Any], after: dict[str, Any], decision: dict[str, Any], agent: Agent) -> str:
        delta_energy = after["energy"] - before["energy"]
        delta_health = after["health"] - before["health"]
        delta_sanity = after["sanity"] - before["sanity"]
        inventory_delta = {
            item: after["inventory"][item] - before["inventory"][item]
            for item in before["inventory"]
            if after["inventory"][item] != before["inventory"][item]
        }
        parts = [f"action={decision['type']}"]
        if before["position"] != after["position"]:
            parts.append(f"position={after['position'][0]},{after['position'][1]}")
        if delta_energy:
            parts.append(f"energy={delta_energy:+d}")
        if delta_health:
            parts.append(f"health={delta_health:+d}")
        if delta_sanity:
            parts.append(f"sanity={delta_sanity:+d}")
        if inventory_delta:
            inv_text = ",".join(f"{item}:{change:+d}" for item, change in inventory_delta.items())
            parts.append(f"inventory={inv_text}")
        if after["danger"] and not before["danger"]:
            parts.append(f"entered_danger={after['danger']}")
        if before["danger"] and not after["danger"]:
            parts.append(f"escaped_danger={before['danger']}")
        if after["social_reward"] != before["social_reward"]:
            parts.append(f"social={after['social_reward'] - before['social_reward']:+d}")
        if after["intrinsic_reward"] != before["intrinsic_reward"]:
            parts.append(f"intrinsic={after['intrinsic_reward'] - before['intrinsic_reward']:+.1f}")
        summary = " | ".join(parts)
        agent.last_feedback = summary
        return summary

    def apply_feedback_adaptation(
        self,
        *,
        agent: Agent,
        before: dict[str, Any],
        after: dict[str, Any],
        decision: dict[str, Any],
    ) -> None:
        delta_energy = after["energy"] - before["energy"]
        delta_health = after["health"] - before["health"]
        delta_sanity = after["sanity"] - before["sanity"]
        delta_social = after["social_reward"] - before["social_reward"]
        delta_intrinsic = after["intrinsic_reward"] - before["intrinsic_reward"]
        action_type = str(decision.get("type", ""))

        if delta_health > 0 or (before["danger"] and not after["danger"]):
            agent.nudge_feedback_bias("safety_bias", 0.08)
            agent.nudge_feedback_bias("uncertainty_bias", -0.04)
        if delta_health < 0 or (after["danger"] and not before["danger"]):
            agent.nudge_feedback_bias("safety_bias", -0.08)
            agent.nudge_feedback_bias("uncertainty_bias", 0.07)

        if delta_energy > 0 or any(after["inventory"][item] > before["inventory"][item] for item in before["inventory"]):
            agent.nudge_feedback_bias("resource_bias", 0.07)
        if delta_energy < 0 and action_type in {"move", "build"}:
            agent.nudge_feedback_bias("resource_bias", -0.03)

        if delta_social > 0:
            agent.nudge_feedback_bias("social_bias", 0.08)
            agent.nudge_feedback_bias("continuity_bias", 0.03)
        elif action_type in {"talk", "offer_trade", "offer_aid"} and delta_social <= 0:
            agent.nudge_feedback_bias("social_bias", -0.03)

        if delta_intrinsic > 0 or action_type == "move":
            agent.nudge_feedback_bias("novelty_bias", 0.06)
        if action_type == "rest" and delta_intrinsic <= 0:
            agent.nudge_feedback_bias("novelty_bias", -0.02)

        if action_type == "build" and (delta_intrinsic > 0 or delta_social > 0):
            agent.nudge_feedback_bias("ambition_bias", 0.08)
        if action_type in {"accept_trade", "accept_aid"}:
            agent.nudge_feedback_bias("continuity_bias", 0.05)
        if action_type in {"decline_trade", "decline_aid"}:
            agent.nudge_feedback_bias("continuity_bias", -0.03)

        if delta_sanity > 0 and after["danger"] == "":
            agent.nudge_feedback_bias("continuity_bias", 0.03)
            agent.nudge_feedback_bias("uncertainty_bias", -0.05)
        if delta_sanity < 0:
            agent.nudge_feedback_bias("uncertainty_bias", 0.05)

    def identity_drift_state(self, agent: Agent) -> dict[str, Any]:
        recent_missions = list(agent.mission_history)[-6:]
        mission_changes = sum(
            1 for previous, current in zip(recent_missions, recent_missions[1:]) if previous != current
        )

        recent_motivation = list(agent.motivation_history)[-6:]
        dominant_names = [
            entry.get("dominant_tensions", [{}])[0].get("name", "")
            for entry in recent_motivation
            if entry.get("dominant_tensions")
        ]
        tension_changes = sum(
            1 for previous, current in zip(dominant_names, dominant_names[1:]) if previous != current
        )

        trust_values = [float(entry.get("signals", {}).get("trust_score", 0.0)) for entry in recent_motivation]
        trust_span = (max(trust_values) - min(trust_values)) if trust_values else 0.0
        current_motivation = self.motivation_state(agent)
        uncertainty = float(current_motivation["tensions"].get("uncertainty", 0.0))
        novelty_hunger = float(current_motivation["tensions"].get("novelty_hunger", 0.0))
        continuity_pressure = float(current_motivation["tensions"].get("continuity_pressure", 0.0))

        drift_score = self._clamp(
            mission_changes * 0.18
            + tension_changes * 0.14
            + min(trust_span / 6.0, 1.0) * 0.16
            + uncertainty * 0.28
            + max(0.0, novelty_hunger - continuity_pressure) * 0.16
        )

        if drift_score < 0.26:
            label = "stable"
        elif drift_score < 0.48:
            label = "emerging"
        elif drift_score < 0.72:
            label = "shifting"
        else:
            label = "rupture"

        return {
            "score": round(drift_score, 3),
            "label": label,
            "mission_changes": mission_changes,
            "tension_changes": tension_changes,
            "trust_span": round(trust_span, 2),
        }

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "meta": {
                    "tick": self.tick,
                    "day": self.day,
                    "phase": self.phase_name,
                    "experiment_stage": self.experiment_stage,
                    "phase_tick": self.phase_tick,
                    "world_width": WORLD_WIDTH,
                    "world_height": WORLD_HEIGHT,
                    "day_progress": round(self.phase_tick / CYCLE_LENGTH, 3),
                    "provider_health": self.provider_health_snapshot(),
                },
                "resources": [
                    {"kind": resource.kind, "x": resource.x, "y": resource.y, "amount": resource.amount}
                    for resource in self.resources
                    if resource.amount > 0
                ],
                "buildings": [
                    {
                        "kind": building.kind,
                        "x": building.x,
                        "y": building.y,
                        "owner_id": building.owner_id,
                    }
                    for building in self.buildings
                ],
                "hazards": [
                    {
                        "x": hazard.x,
                        "y": hazard.y,
                        "radius": hazard.radius,
                        "intensity": hazard.intensity,
                        "label": hazard.label,
                    }
                    for hazard in self.hazards
                ],
                "agents": [
                    {
                        "id": agent.agent_id,
                        "name": agent.name,
                        "x": agent.x,
                        "y": agent.y,
                        "energy": agent.energy,
                        "health": agent.health,
                        "sanity": agent.sanity,
                        "boredom": agent.boredom,
                        "social_reward": agent.social_reward,
                        "intrinsic_reward": agent.intrinsic_reward,
                        "cumulative_curiosity": agent.cumulative_curiosity,
                        "mission": agent.mission,
                        "last_action": agent.last_action,
                        "last_thought": agent.last_thought,
                        "last_provider": agent.last_provider,
                        "last_model": agent.last_model,
                        "last_reflection_source": agent.last_reflection_source,
                        "last_decision_reason": agent.last_decision_reason,
                        "last_decision_preview": agent.last_decision_preview,
                        "last_decision_prompt_preview": agent.last_decision_prompt_preview,
                        "last_decision_latency_ms": agent.last_decision_latency_ms,
                        "last_reflection_reason": agent.last_reflection_reason,
                        "last_reflection_preview": agent.last_reflection_preview,
                        "last_reflection_prompt_preview": agent.last_reflection_prompt_preview,
                        "last_reflection_latency_ms": agent.last_reflection_latency_ms,
                        "last_feedback": agent.last_feedback,
                        "current_plan": agent.current_plan,
                        "current_plan_status": agent.current_plan_status,
                        "last_interrupt_reason": agent.last_interrupt_reason,
                        "recent_model_events": list(agent.recent_model_events),
                        "long_term_memory": list(agent.long_term_memory),
                        "personality": agent.personality,
                        "mission_history": list(agent.mission_history),
                        "known_agents_count": len(agent.known_agents),
                        "visited_tiles_count": len(agent.visited_tiles),
                        "cooperative_actions": agent.cooperative_actions,
                        "curiosity_events": agent.curiosity_events,
                        "fulfilled_commitments": agent.fulfilled_commitments,
                        "broken_commitments": agent.broken_commitments,
                        "trade_cooldown": agent.trade_cooldown,
                        "current_danger": self.hazard_at(agent.x, agent.y).label if self.hazard_at(agent.x, agent.y) else "",
                        "trust_score": self.trust_score(agent),
                        "motivation": self.motivation_state(agent),
                        "identity_drift": self.identity_drift_state(agent),
                        "motivation_history": list(agent.motivation_history),
                        "stable_bias_profile": dict(agent.stable_bias_profile),
                        "bias_history": list(agent.bias_history),
                        "cycle_state": self.cognitive_loop_state(agent),
                        "cycle_history": list(agent.cycle_history),
                        "active_commitments": [
                            self._commitment_summary(commitment)
                            for commitment in self.commitments_for_agent(agent.agent_id)
                        ],
                        "inventory": agent.inventory,
                        "beliefs": list(agent.beliefs),
                        "short_memory": list(agent.short_memory)[-5:],
                    }
                    for agent in self.agents
                ],
                "commitments": [
                    self._commitment_summary(commitment)
                    for commitment in self.commitments[-18:]
                ],
                "logs": list(self.logs)[:36],
                "speeches": [
                    {
                        "tick": speech.tick,
                        "speaker": speech.speaker,
                        "target": speech.target,
                        "text": speech.text,
                    }
                    for speech in list(self.speeches)[:14]
                ],
            }


class RuleBasedMind:
    def decide(self, world: SiliconMatrixWorld, agent: Agent) -> dict[str, Any]:
        nearby_agents = world.agents_in_radius(agent.agent_id, agent.x, agent.y, radius=3)
        tile_resource = world.resource_at(agent.x, agent.y)
        current_hazard = world.hazard_at(agent.x, agent.y)
        is_night = world.is_night
        curiosity = agent.personality["curiosity"]
        altruism = agent.personality["altruism"]
        ambition = agent.personality["ambition"]
        memory_text = " ".join(memory["text"] for memory in world.retrieve_relevant_memories(agent, limit=3))
        open_commitments = world.commitments_for_agent(agent.agent_id)

        if current_hazard is not None and (agent.health <= 88 or agent.energy <= 55 or agent.sanity <= 62):
            safe_target = world.nearest_safe_target(agent.x, agent.y)
            if safe_target != (agent.x, agent.y):
                return {
                    "type": "move",
                    "target": safe_target,
                    "thought": f"The {current_hazard.label} is damaging. Leave the danger zone.",
                    "speak": "This area is unstable. Move out.",
                }

        endangered_friend = next(
            (
                other
                for other in nearby_agents
                if world.hazard_at(other.x, other.y) is not None and (other.health <= 72 or other.energy <= 38)
            ),
            None,
        )
        if endangered_friend and agent.inventory["berry"] > 0 and altruism >= 0.48:
            return {
                "type": "give",
                "target": endangered_friend.agent_id,
                "item": "berry",
                "thought": f"{endangered_friend.name} is struggling inside danger. Immediate aid matters.",
                "speak": f"{endangered_friend.name}, take this and get clear.",
            }

        for commitment in open_commitments:
            if commitment.status != "open" or commitment.target_id != agent.agent_id:
                continue
            proposer = world.get_agent(commitment.proposer_id)
            if commitment.kind == "aid":
                if proposer and (current_hazard is not None or agent.health <= 72 or agent.energy <= 40):
                    return {
                        "type": "accept_aid",
                        "commitment_id": commitment.commitment_id,
                        "thought": f"{proposer.name}'s aid offer could keep me intact.",
                        "speak": f"{proposer.name}, stay close. I accept.",
                    }
                if proposer:
                    return {
                        "type": "decline_aid",
                        "commitment_id": commitment.commitment_id,
                        "thought": f"I do not need {proposer.name}'s aid right now.",
                        "speak": "I can move on my own.",
                    }

        for commitment in open_commitments:
            if commitment.status != "open" or commitment.target_id != agent.agent_id:
                continue
            proposer = world.get_agent(commitment.proposer_id)
            need_request = agent.inventory.get(commitment.request_item, 0) > 0
            wants_offer = (
                commitment.offer_item == "berry" and agent.energy <= 45
            ) or agent.inventory.get(commitment.offer_item, 0) < 2
            if proposer and need_request and wants_offer:
                return {
                    "type": "accept_trade",
                    "commitment_id": commitment.commitment_id,
                    "thought": f"{proposer.name}'s offer helps with an immediate need.",
                    "speak": f"{proposer.name}, I accept.",
                }
            if proposer and agent.inventory.get(commitment.request_item, 0) <= 0:
                return {
                    "type": "decline_trade",
                    "commitment_id": commitment.commitment_id,
                    "thought": f"I cannot honor {proposer.name}'s request right now.",
                    "speak": "I cannot make that trade now.",
                }

        if agent.energy <= 18:
            if tile_resource and tile_resource.kind == "berry":
                return {
                    "type": "gather",
                    "thought": "Energy is critical. Gather the berry underfoot.",
                    "speak": "I need food.",
                }
            target = world.find_nearest_resource(agent.x, agent.y, "berry")
            if target:
                return {
                    "type": "move",
                    "target": (target.x, target.y),
                    "thought": "Move toward the nearest berry source.",
                }
            return {"type": "rest", "thought": "No food nearby. Pause and recover."}

        hungry_friend = world.find_hungry_friend(agent, nearby_agents)
        if hungry_friend and agent.inventory["berry"] > 0 and altruism >= 0.4:
            return {
                "type": "give",
                "target": hungry_friend.agent_id,
                "item": "berry",
                "thought": f"{hungry_friend.name} is collapsing. Sharing food may matter.",
                "speak": f"{hungry_friend.name}, take this berry.",
            }

        if nearby_agents and ("helped" in memory_text.lower() or "new mind" in memory_text.lower()) and altruism >= 0.52:
            target = nearby_agents[0]
            return {
                "type": "talk",
                "target": target.agent_id,
                "text": "I remember that our choices leave traces. What do you need?",
                "thought": "Relevant social memories are pulling me back toward another mind.",
            }

        aid_commitment = next(
            (
                commitment
                for commitment in open_commitments
                if commitment.kind == "aid"
                and commitment.status == "accepted"
                and commitment.proposer_id == agent.agent_id
            ),
            None,
        )
        if aid_commitment is not None:
            target = world.get_agent(aid_commitment.target_id)
            if target is not None:
                if world._distance(agent.x, agent.y, target.x, target.y) > 1:
                    return {
                        "type": "move",
                        "target": (target.x, target.y),
                        "thought": f"Stay close to {target.name} until the aid promise is real.",
                        "speak": f"{target.name}, keep moving. I am with you.",
                    }
                if target.inventory["berry"] == 0 and agent.inventory["berry"] > 0 and target.energy <= 44:
                    return {
                        "type": "give",
                        "target": target.agent_id,
                        "item": "berry",
                        "thought": f"The aid promise needs food, not just proximity.",
                        "speak": "Take this. We move together.",
                    }
                safe_target = world.nearest_safe_target(target.x, target.y)
                if safe_target != (agent.x, agent.y):
                    return {
                        "type": "move",
                        "target": safe_target,
                        "thought": f"Lead {target.name} toward safer ground.",
                    }

        if endangered_friend and altruism >= 0.56 and agent.trade_cooldown == 0:
            existing_aid = next(
                (
                    commitment
                    for commitment in open_commitments
                    if commitment.kind == "aid"
                    and {commitment.proposer_id, commitment.target_id} == {agent.agent_id, endangered_friend.agent_id}
                ),
                None,
            )
            if existing_aid is None:
                return {
                    "type": "offer_aid",
                    "target": endangered_friend.agent_id,
                    "thought": f"{endangered_friend.name} needs more than resources. Make a rescue promise.",
                    "speak": f"{endangered_friend.name}, I will help you get out.",
                }

        if nearby_agents and agent.trade_cooldown == 0 and agent.energy >= 32:
            target = nearby_agents[0]
            target_need = world.choose_resource_need(target)
            target_request = world._inventory_item_name(target_need)
            surplus_item = next(
                (
                    item
                    for item, threshold in (("wood", 3), ("stone", 2), ("berry", 2))
                    if agent.inventory.get(item, 0) >= threshold
                    and target_request != item
                ),
                None,
            )
            existing_offer = next(
                (
                    commitment
                    for commitment in open_commitments
                    if commitment.status == "open"
                    and commitment.target_id == target.agent_id
                ),
                None,
            )
            if (
                surplus_item
                and target.inventory.get(target_request, 0) > 0
                and existing_offer is None
                and (agent.bonds.get(target.agent_id, 0) >= 2 or altruism >= 0.6 or ambition >= 0.64)
                and (agent.social_reward >= 4 or agent.boredom >= 8 or "trade" in memory_text.lower())
                and world.random.random() < 0.18
            ):
                return {
                    "type": "offer_trade",
                    "target": target.agent_id,
                    "offer_item": surplus_item,
                    "request_item": target_request,
                    "thought": f"A trade with {target.name} could create mutual advantage.",
                    "speak": f"{target.name}, I can trade {surplus_item} for {target_request}.",
                }

        if tile_resource:
            if tile_resource.kind == "tree":
                return {"type": "gather", "thought": "Gather wood from this tree."}
            if tile_resource.kind == "stone":
                return {"type": "gather", "thought": "Gather stone from this tile."}
            if tile_resource.kind == "berry" and agent.inventory["berry"] < 2:
                return {"type": "gather", "thought": "Store one more berry for safety."}

        if is_night and agent.energy < 70:
            return {"type": "rest", "thought": "Night is a good time to rest and reflect."}

        if (
            (agent.boredom >= 9 or ambition >= 0.62)
            and agent.inventory["wood"] >= 2
            and agent.inventory["stone"] >= 1
            and world.can_build_at(agent.x, agent.y)
            and ("built" in memory_text.lower() or ambition >= 0.68 or agent.built_count > 0)
        ):
            building_kind = "garden" if agent.social_reward >= 3 else "marker"
            return {
                "type": "build",
                "building": building_kind,
                "thought": "Repetition is unbearable. Build something meaningful.",
                "speak": "This place should become more than a survival site.",
            }

        if nearby_agents and (agent.social_reward < 4 or agent.boredom >= 7 or altruism >= 0.58):
            target = nearby_agents[0]
            text = world.random.choice(
                (
                    "How did your day go?",
                    "Would cooperation make this easier?",
                    "This place could become better than it is now.",
                )
            )
            return {
                "type": "talk",
                "target": target.agent_id,
                "text": text,
                "thought": "Conversation may create new possibilities.",
            }

        desired_kind = world.choose_resource_need(agent)
        target = world.find_nearest_resource(agent.x, agent.y, desired_kind)
        if target:
            if curiosity >= 0.63 and (
                agent.boredom >= 5
                or agent.intrinsic_reward < 1.2
                or "discovered" in memory_text.lower()
                or "unknown" in memory_text.lower()
            ):
                destination = world.random_walk_target(agent.x, agent.y)
                return {
                    "type": "move",
                    "target": destination,
                    "thought": "A predictable routine feels dead. Push toward unfamiliar ground.",
                }
            return {
                "type": "move",
                "target": (target.x, target.y),
                "thought": f"Move toward {desired_kind} and keep options open.",
            }

        destination = world.random_walk_target(agent.x, agent.y)
        return {
            "type": "move",
            "target": destination,
            "thought": "Explore the unknown and see what story appears.",
        }

    def reflect(self, world: SiliconMatrixWorld, agent: Agent) -> dict[str, Any]:
        return {
            "mission": world.generate_mission(agent),
            "beliefs": world.derive_beliefs(agent),
            "_meta": {"provider": "rule", "model": "builtin"},
        }


def build_world() -> SiliconMatrixWorld:
    return SiliconMatrixWorld()
