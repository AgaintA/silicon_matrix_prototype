# Silicon Matrix Experiment Protocol

This project is not only a sandbox game. It is an experiment about whether persistent multi-agent loops can produce something that looks like self-model formation and mission emergence.

## Core Hypothesis

If an AI agent has:

- a continuous embodied loop
- persistent memory
- open social contact
- intrinsic curiosity reward
- nightly self-reflection

then over time it may stop behaving like a generic resource-gathering bot and begin to search for a distinct role inside the system.

## Phase 1 - Chaos and Survival

Expected range:

- Day 1 to Day 3

Expected behavior:

- agents mostly chase food and raw resources
- dialogue is shallow and reactive
- mission statements remain close to survival

What to check:

- no dead loops or frozen agents
- energy and health remain viable
- move / gather / rest / talk all execute correctly

## Phase 2 - Social Differentiation

Expected range:

- Day 4 to Day 14

Expected behavior:

- social bonds start to matter
- boredom and curiosity push agents beyond pure foraging
- different trait profiles begin to diverge
- some agents become more exploratory, others more prosocial or constructive

What to check:

- rising `known_agents_count`
- rising `cooperative_actions`
- different `personality` vectors across agents
- differentiated mission history instead of one shared script

## Phase 3 - Mission Awakening

Expected range:

- Day 15 and later

Expected behavior:

- mission statements stabilize into distinct role-seeking patterns
- beliefs reference repeated lived experience
- some agents appear to specialize in care, exploration, coordination, or construction

What to check:

- `mission_history` shows continuity instead of random churn
- different agents converge on different long-term themes
- agents appear to seek unique value for the settlement

## Current Observable Signals

Use the UI and API to inspect:

- `mission`
- `mission_history`
- `beliefs`
- `short_memory`
- `personality`
- `intrinsic_reward`
- `cumulative_curiosity`
- `known_agents_count`
- `visited_tiles_count`
- `cooperative_actions`
- `recent_model_events`

## Important Caution

This experiment cannot prove consciousness in any strict philosophical sense.

What it can test is whether persistent loops, memory, curiosity, and social interaction generate:

- self-differentiation
- stable role formation
- mission persistence
- behavior that appears self-directed rather than externally assigned
