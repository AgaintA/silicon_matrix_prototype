const canvas = document.getElementById("worldCanvas");
const ctx = canvas.getContext("2d");

const phaseBadge = document.getElementById("phaseBadge");
const worldMeta = document.getElementById("worldMeta");
const configMeta = document.getElementById("configMeta");
const providerHealth = document.getElementById("providerHealth");
const experimentIntegrity = document.getElementById("experimentIntegrity");
const missionAtlas = document.getElementById("missionAtlas");
const motivationHeatmap = document.getElementById("motivationHeatmap");
const heatmapMeta = document.getElementById("heatmapMeta");
const agentCount = document.getElementById("agentCount");
const agentDetails = document.getElementById("agentDetails");
const logList = document.getElementById("logList");
const resetButton = document.getElementById("resetButton");

const CELL = 30;
let latestState = null;
let selectedAgentId = null;
let configLoaded = false;
let latestConfig = null;

const colors = {
  berry: "#ff5d73",
  tree: "#5fa86a",
  stone: "#a9b0ba",
  hazard: "rgba(255, 159, 67, 0.22)",
  hazardStroke: "rgba(255, 159, 67, 0.68)",
  camp: "#d28f56",
  garden: "#7fcf8f",
  marker: "#d7c18c",
  dayTile: "#15222b",
  nightTile: "#101720",
  grid: "rgba(255,255,255,0.06)",
  agent: "#fff6d5",
  agentSelected: "#ffd166",
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function statColor(name) {
  if (name === "energy") return "#f6c86b";
  if (name === "health") return "#74d27d";
  if (name === "sanity") return "#7dc7ff";
  if (name === "boredom") return "#ff8a5b";
  return "#d2bafc";
}

function traitColor(name) {
  if (name === "curiosity") return "#7dc7ff";
  if (name === "altruism") return "#74d27d";
  if (name === "ambition") return "#f6c86b";
  return "#d2bafc";
}

function renderModelEventHistory(events) {
  if (!events || !events.length) {
    return "<li>No model events yet.</li>";
  }
  return events
    .map(
      (event) => `
        <li>
          <strong>${escapeHtml(event.kind)}</strong>
          D${Number(event.day)} T${Number(event.tick)} ${escapeHtml(event.phase)}
          - ${escapeHtml(event.provider)} / ${escapeHtml(event.model)}
          - ${Number(event.latency_ms || 0)} ms
          - ${escapeHtml(event.reason || "ok")}
        </li>
      `
    )
    .join("");
}

function renderProviderHealth(health) {
  if (!health || !providerHealth) return;
  const counts = Object.entries(health.provider_counts || {})
    .sort((a, b) => b[1] - a[1])
    .map(([provider, count]) => `${escapeHtml(provider)}: ${count}`)
    .join(" | ");
  const failureText = (health.top_failure_reasons || [])
    .map((item) => `${escapeHtml(item.reason)} (${Number(item.count)})`)
    .join("\n");

  providerHealth.innerHTML = `
    <div class="health-card">
      <span class="health-label">Recent Events</span>
      <strong>${Number(health.total_events || 0)}</strong>
      <div class="health-subtext">decision ${Number(health.decision_events || 0)} | reflection ${Number(health.reflection_events || 0)}</div>
    </div>
    <div class="health-card">
      <span class="health-label">Success Rate</span>
      <strong>${Math.round(Number(health.success_rate || 0) * 100)}%</strong>
      <div class="health-subtext">fallback ${Math.round(Number(health.fallback_rate || 0) * 100)}%</div>
    </div>
    <div class="health-card">
      <span class="health-label">Average Latency</span>
      <strong>${Number(health.avg_latency_ms || 0)} ms</strong>
      <div class="health-subtext">across the recent event window</div>
    </div>
    <div class="health-card">
      <span class="health-label">Provider Mix</span>
      <strong>${Object.keys(health.provider_counts || {}).length}</strong>
      <div class="health-subtext">${counts || "No provider data yet."}</div>
    </div>
    <div class="health-card">
      <span class="health-label">Top Failures</span>
      <strong>${Number(health.fallback_events || 0)}</strong>
      <div class="health-subtext multiline">${failureText || "No recent fallback reasons."}</div>
    </div>
  `;
}

function renderExperimentIntegrity(state, config) {
  if (!experimentIntegrity || !state) return;
  const mode = config?.mind_mode || "unknown";
  const strict = String(config?.strict_llm || "false") === "true";
  const fallbackEvents = Number(state.meta?.provider_health?.fallback_events || 0);
  const fallbackRate = Number(state.meta?.provider_health?.fallback_rate || 0);
  const cleanStrictRun = mode !== "rule" && strict && fallbackEvents === 0;
  const integrityLabel =
    mode === "rule"
      ? "Baseline only"
      : cleanStrictRun
        ? "Strict run intact"
        : strict
          ? "Strict run degraded"
          : "Loose run";
  const recommendation =
    mode === "rule"
      ? "This is not an emergence-grade run. Switch to remote or ollama."
      : strict
        ? (fallbackEvents === 0
            ? "No recent fallback or strict-hold contamination detected."
            : "Strict mode is enabled, but recent fallback or strict-hold events were observed.")
        : "Strict LLM is off. This run can drift back toward scaffolding behavior.";

  experimentIntegrity.innerHTML = `
    <div class="health-card">
      <span class="health-label">Integrity Status</span>
      <strong>${escapeHtml(integrityLabel)}</strong>
      <div class="health-subtext">${escapeHtml(recommendation)}</div>
    </div>
    <div class="health-card">
      <span class="health-label">Runtime</span>
      <strong>${escapeHtml(mode)}</strong>
      <div class="health-subtext">strict ${strict} | fallback ${Math.round(fallbackRate * 100)}%</div>
    </div>
  `;
}

function renderTraitRows(personality) {
  if (!personality) {
    return "<div>No personality profile yet.</div>";
  }
  return Object.entries(personality)
    .map(
      ([name, value]) => `
        <div class="stat-row">
          <span>${escapeHtml(name)}</span>
          <div class="bar"><span style="width:${Math.round(Number(value) * 100)}%; background:${traitColor(name)}"></span></div>
          <span>${Math.round(Number(value) * 100)}</span>
        </div>
      `
    )
    .join("");
}

function renderMissionTimeline(history) {
  if (!history || !history.length) {
    return "<li>No mission history yet.</li>";
  }
  return history
    .map((mission, index) => `<li><strong>${index + 1}.</strong> ${escapeHtml(mission)}</li>`)
    .join("");
}

function renderMotivationTimeline(history) {
  if (!history || !history.length) {
    return "<li>No motivation history yet.</li>";
  }
  return history
    .map((entry) => {
      const tensions = (entry.dominant_tensions || [])
        .map((item) => `${item.name}:${Number(item.value || 0).toFixed(2)}`)
        .join(" | ");
      return `<li><strong>D${Number(entry.day || 0)} ${escapeHtml(entry.phase || "")}</strong> ${escapeHtml(tensions || "no tensions")}</li>`;
    })
    .join("");
}

function renderBiasTimeline(history) {
  if (!history || !history.length) {
    return "<li>No bias consolidation yet.</li>";
  }
  return history
    .map((entry) => {
      const changes = Object.entries(entry.changes || {})
        .map(([name, value]) => `${name}:${Number(value).toFixed(2)}`)
        .join(" | ");
      return `<li><strong>D${Number(entry.day || 0)} ${escapeHtml(entry.phase || "")}</strong> ${escapeHtml(entry.dominant_change || "none")} | ${escapeHtml(changes || "no change")}</li>`;
    })
    .join("");
}

function renderCycleHistory(history) {
  if (!history || !history.length) {
    return "<li>No loop history yet.</li>";
  }
  return history
    .map((entry) => {
      const dominant = (entry.dominant_tensions || [])
        .map((item) => `${item.name}:${Number(item.value || 0).toFixed(2)}`)
        .join(" | ");
      return `<li><strong>D${Number(entry.day || 0)} T${Number(entry.tick || 0)}</strong> ${escapeHtml(entry.decision_type || "unknown")} | ${escapeHtml(dominant || "no tensions")} | ${escapeHtml(entry.feedback || "")}</li>`;
    })
    .join("");
}

function renderCommitmentList(commitments, state) {
  if (!commitments || !commitments.length) {
    return "<li>No active commitments.</li>";
  }
  const names = Object.fromEntries((state?.agents || []).map((agent) => [agent.id, agent.name]));
  return commitments
    .map((commitment) => {
      const proposer = names[commitment.proposer_id] || commitment.proposer_id;
      const target = names[commitment.target_id] || commitment.target_id;
      return `<li>${escapeHtml(commitment.kind)} / ${escapeHtml(commitment.status)}: ${escapeHtml(proposer)} -> ${escapeHtml(target)} | ${escapeHtml(commitment.offer_item)} for ${escapeHtml(commitment.request_item)} | due day ${Number(commitment.due_day || 0)}</li>`;
    })
    .join("");
}

function renderMotivation(agent) {
  const motivation = agent?.motivation;
  if (!motivation) {
    return "<li>No motivation state yet.</li>";
  }
  const tensions = Object.entries(motivation.tensions || {})
    .sort((a, b) => Number(b[1]) - Number(a[1]))
    .map(([name, value]) => `<li>${escapeHtml(name)}: ${Number(value).toFixed(2)}</li>`)
    .join("");
  const sampling = Object.entries(motivation.sampling || {})
    .map(([name, value]) => `<li>${escapeHtml(name)}: ${Number(value).toFixed(2)}</li>`)
    .join("");
  const feedbackProfile = Object.entries(motivation.signals?.feedback_profile || {})
    .map(([name, value]) => `<li>${escapeHtml(name)}: ${Number(value).toFixed(2)}</li>`)
    .join("");
  const stableBias = Object.entries(motivation.signals?.stable_bias_profile || {})
    .map(([name, value]) => `<li>${escapeHtml(name)}: ${Number(value).toFixed(2)}</li>`)
    .join("");
  return `
    <div class="inventory">
      <strong>Motivation Engine</strong>
      <ul>${tensions || "<li>No tensions yet.</li>"}</ul>
      <strong>Feedback Shaping</strong>
      <ul>${feedbackProfile || "<li>No feedback shaping yet.</li>"}</ul>
      <strong>Stable Bias</strong>
      <ul>${stableBias || "<li>No stable bias yet.</li>"}</ul>
      <strong>Sampling</strong>
      <ul>${sampling || "<li>No sampling data yet.</li>"}</ul>
    </div>
  `;
}

function renderMotivationHeatmap(state) {
  if (!motivationHeatmap) return;
  const keys = [
    "safety_pressure",
    "resource_pressure",
    "social_pull",
    "novelty_hunger",
    "continuity_pressure",
    "ambition_pull",
    "uncertainty",
  ];
  const averages = Object.fromEntries(
    keys.map((key) => [
      key,
      state.agents.reduce((sum, agent) => sum + Number(agent.motivation?.tensions?.[key] || 0), 0) / Math.max(1, state.agents.length),
    ]),
  );
  const driftCounts = state.agents.reduce((acc, agent) => {
    const label = agent.identity_drift?.label || "unknown";
    acc[label] = (acc[label] || 0) + 1;
    return acc;
  }, {});
  heatmapMeta.textContent = `drift stable ${driftCounts.stable || 0} | emerging ${driftCounts.emerging || 0} | shifting ${driftCounts.shifting || 0} | rupture ${driftCounts.rupture || 0}`;
  motivationHeatmap.innerHTML = keys
    .map((key) => {
      const value = Number(averages[key] || 0);
      const leader = [...state.agents]
        .sort((a, b) => Number(b.motivation?.tensions?.[key] || 0) - Number(a.motivation?.tensions?.[key] || 0))[0];
      return `
        <article class="heatmap-card">
          <strong>${escapeHtml(key)}</strong>
          <div>${value.toFixed(2)}</div>
          <div class="mini-bar"><span style="width:${Math.round(value * 100)}%"></span></div>
          <div class="health-subtext">highest: ${escapeHtml(leader?.name || "n/a")}</div>
        </article>
      `;
    })
    .join("");
}

function renderAtlas(state) {
  if (!missionAtlas) return;
  missionAtlas.innerHTML = state.agents
    .map((agent) => {
      const memoryPreview = (agent.long_term_memory || [])
        .slice(0, 3)
        .map((memory) => `<li>${escapeHtml(memory.text)}</li>`)
        .join("");
      return `
        <article class="atlas-card">
          <h3>${escapeHtml(agent.name)}</h3>
          <p><strong>Mission</strong><br>${escapeHtml(agent.mission)}</p>
          <div class="atlas-traits">
            curiosity ${Math.round(Number(agent.personality.curiosity || 0) * 100)} |
            altruism ${Math.round(Number(agent.personality.altruism || 0) * 100)} |
            ambition ${Math.round(Number(agent.personality.ambition || 0) * 100)} |
            stability ${Math.round(Number(agent.personality.stability || 0) * 100)}
          </div>
          <div class="atlas-traits">
            commitments ${Number(agent.fulfilled_commitments || 0)} fulfilled / ${Number(agent.broken_commitments || 0)} broken
          </div>
          <div class="atlas-traits">
            danger ${escapeHtml(agent.current_danger || "none")} | trust ${Number(agent.trust_score || 0).toFixed(2)}
          </div>
          <div class="atlas-traits">
            drift ${escapeHtml(agent.identity_drift?.label || "unknown")} (${Number(agent.identity_drift?.score || 0).toFixed(2)})
          </div>
          <ul class="timeline-list">${renderMissionTimeline(agent.mission_history || []).slice(0)}</ul>
          <p><strong>Motivation timeline</strong></p>
          <ul class="timeline-list">${renderMotivationTimeline(agent.motivation_history || [])}</ul>
          <p><strong>Long-term memory highlights</strong></p>
          <ul>${memoryPreview || "<li>No archived memories yet.</li>"}</ul>
        </article>
      `;
    })
    .join("");
}

function renderWorld(state) {
  const { world_width: width, world_height: height } = state.meta;
  canvas.width = width * CELL;
  canvas.height = height * CELL;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = state.meta.phase === "day" ? colors.dayTile : colors.nightTile;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      ctx.strokeStyle = colors.grid;
      ctx.strokeRect(x * CELL, y * CELL, CELL, CELL);
    }
  }

  for (const hazard of state.hazards || []) {
    ctx.fillStyle = colors.hazard;
    ctx.strokeStyle = colors.hazardStroke;
    const radius = (Number(hazard.radius || 1) + 0.45) * CELL;
    const cx = hazard.x * CELL + CELL / 2;
    const cy = hazard.y * CELL + CELL / 2;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  for (const resource of state.resources) {
    const cx = resource.x * CELL + CELL / 2;
    const cy = resource.y * CELL + CELL / 2;
    ctx.fillStyle = colors[resource.kind];
    ctx.beginPath();
    const radius = resource.kind === "tree" ? 8 : 6;
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fill();
  }

  for (const building of state.buildings) {
    ctx.fillStyle = colors[building.kind] || colors.camp;
    ctx.fillRect(building.x * CELL + 6, building.y * CELL + 6, CELL - 12, CELL - 12);
  }

  for (const agent of state.agents) {
    const cx = agent.x * CELL + CELL / 2;
    const cy = agent.y * CELL + CELL / 2;
    ctx.fillStyle = agent.id === selectedAgentId ? colors.agentSelected : colors.agent;
    ctx.beginPath();
    ctx.arc(cx, cy, 9, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#0b1116";
    ctx.font = "12px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText(agent.name, cx, cy - 14);
  }
}

function renderAgentDetails(agent) {
  if (!agent) {
    agentDetails.className = "agent-details empty";
    agentDetails.innerHTML = "Click an agent on the map to inspect its internal state.";
    return;
  }

  agentDetails.className = "agent-details";
  const stats = [
    ["energy", agent.energy],
    ["health", agent.health],
    ["sanity", agent.sanity],
    ["boredom", Math.min(agent.boredom * 5, 100)],
    ["social", Math.min(agent.social_reward * 12, 100)],
  ];
  const currentPlan = agent.current_plan || {};
  const planTarget = currentPlan.target ? JSON.stringify(currentPlan.target) : "{}";

  agentDetails.innerHTML = `
    <div class="agent-header">
      <div>
        <h3>${escapeHtml(agent.name)}</h3>
        <div>${escapeHtml(agent.last_action)} - ${escapeHtml(agent.last_thought)}</div>
      </div>
      <div>${agent.x}, ${agent.y}</div>
    </div>
    <div class="stats">
      ${stats
        .map(
          ([name, value]) => `
            <div class="stat-row">
              <span>${name}</span>
              <div class="bar"><span style="width:${value}%; background:${statColor(name)}"></span></div>
              <span>${Math.round(value)}</span>
            </div>
          `
        )
        .join("")}
    </div>
    <div class="mission">
      <strong>Current mission</strong>
      <p>${escapeHtml(agent.mission)}</p>
    </div>
    <div class="inventory">
      <strong>Current plan</strong>
      <ul>
        <li>status: ${escapeHtml(agent.current_plan_status || "idle")}</li>
        <li>interrupt: ${escapeHtml(agent.last_interrupt_reason || "none")}</li>
        <li>task: ${escapeHtml(currentPlan.task || "none")}</li>
        <li>intent: ${escapeHtml(currentPlan.intent || "none")}</li>
        <li>target: ${escapeHtml(planTarget)}</li>
        <li>expected ticks: ${Number(currentPlan.expected_ticks || 0)}</li>
        <li>stop when: ${escapeHtml(currentPlan.stop_when || "none")}</li>
      </ul>
    </div>
    <div class="beliefs">
      <strong>Long-term beliefs</strong>
      <ul>${agent.beliefs.map((belief) => `<li>${escapeHtml(belief)}</li>`).join("") || "<li>No beliefs yet.</li>"}</ul>
    </div>
    <div class="inventory">
      <strong>Growth Profile</strong>
      <div class="stats">
        ${renderTraitRows(agent.personality)}
      </div>
      <ul>
        <li>intrinsic reward: ${Number(agent.intrinsic_reward || 0).toFixed(1)}</li>
        <li>cumulative curiosity: ${Number(agent.cumulative_curiosity || 0).toFixed(1)}</li>
        <li>visited tiles: ${Number(agent.visited_tiles_count || 0)}</li>
        <li>known minds: ${Number(agent.known_agents_count || 0)}</li>
        <li>cooperative acts: ${Number(agent.cooperative_actions || 0)}</li>
        <li>curiosity events: ${Number(agent.curiosity_events || 0)}</li>
        <li>fulfilled commitments: ${Number(agent.fulfilled_commitments || 0)}</li>
        <li>broken commitments: ${Number(agent.broken_commitments || 0)}</li>
        <li>trade cooldown: ${Number(agent.trade_cooldown || 0)}</li>
        <li>current danger: ${escapeHtml(agent.current_danger || "none")}</li>
        <li>trust score: ${Number(agent.trust_score || 0).toFixed(2)}</li>
        <li>identity drift: ${escapeHtml(agent.identity_drift?.label || "unknown")} (${Number(agent.identity_drift?.score || 0).toFixed(2)})</li>
      </ul>
    </div>
    <div class="memory">
      <strong>Recent memory</strong>
      <ul>${agent.short_memory.map((note) => `<li>${escapeHtml(note)}</li>`).join("") || "<li>No memory yet.</li>"}</ul>
    </div>
    <div class="beliefs">
      <strong>Mission Timeline</strong>
      <ul class="timeline-list">${renderMissionTimeline(agent.mission_history)}</ul>
    </div>
    <div class="beliefs">
      <strong>Motivation Timeline</strong>
      <ul class="timeline-list">${renderMotivationTimeline(agent.motivation_history)}</ul>
    </div>
    <div class="beliefs">
      <strong>Bias Consolidation</strong>
      <ul class="timeline-list">${renderBiasTimeline(agent.bias_history)}</ul>
    </div>
    <div class="inventory">
      <strong>Active commitments</strong>
      <ul>${renderCommitmentList(agent.active_commitments, latestState)}</ul>
    </div>
    <div class="inventory">
      <strong>Inventory</strong>
      <ul>
        <li>berry: ${agent.inventory.berry}</li>
        <li>wood: ${agent.inventory.wood}</li>
        <li>stone: ${agent.inventory.stone}</li>
      </ul>
    </div>
    <div class="inventory">
      <strong>Decision source</strong>
      <ul>
        <li>provider: ${escapeHtml(agent.last_provider)}</li>
        <li>model: ${escapeHtml(agent.last_model)}</li>
        <li>decision reason: ${escapeHtml(agent.last_decision_reason || "builtin-heuristic")}</li>
        <li>decision latency: ${Number(agent.last_decision_latency_ms || 0)} ms</li>
        <li>night reflection: ${escapeHtml(agent.last_reflection_source)}</li>
        <li>reflection reason: ${escapeHtml(agent.last_reflection_reason || "builtin-reflection")}</li>
        <li>reflection latency: ${Number(agent.last_reflection_latency_ms || 0)} ms</li>
        <li>environment feedback: ${escapeHtml(agent.last_feedback || "none")}</li>
      </ul>
    </div>
    ${renderMotivation(agent)}
    <div class="beliefs">
      <strong>Closed-Loop Trace</strong>
      <ul class="timeline-list">${renderCycleHistory(agent.cycle_history)}</ul>
    </div>
    <div class="inventory">
      <strong>Decision prompt preview</strong>
      <pre class="preview-box">${escapeHtml(agent.last_decision_prompt_preview || "No prompt preview captured yet.")}</pre>
    </div>
    <div class="inventory">
      <strong>Raw decision preview</strong>
      <pre class="preview-box">${escapeHtml(agent.last_decision_preview || "No remote output captured yet.")}</pre>
    </div>
    <div class="inventory">
      <strong>Reflection prompt preview</strong>
      <pre class="preview-box">${escapeHtml(agent.last_reflection_prompt_preview || "No reflection prompt preview captured yet.")}</pre>
    </div>
    <div class="inventory">
      <strong>Raw reflection preview</strong>
      <pre class="preview-box">${escapeHtml(agent.last_reflection_preview || "No reflection preview captured yet.")}</pre>
    </div>
    <div class="inventory">
      <strong>Recent model events</strong>
      <ul>${renderModelEventHistory(agent.recent_model_events)}</ul>
    </div>
  `;
}

function renderLogs(state) {
  const commitmentItems = (state.commitments || [])
    .slice()
    .reverse()
    .map((commitment) => {
      const proposer = state.agents.find((agent) => agent.id === commitment.proposer_id)?.name || commitment.proposer_id;
      const target = state.agents.find((agent) => agent.id === commitment.target_id)?.name || commitment.target_id;
      return `<div class="log-item commitment">[commitment] ${escapeHtml(commitment.id)} | ${escapeHtml(proposer)} -> ${escapeHtml(target)} | ${escapeHtml(commitment.offer_item)} for ${escapeHtml(commitment.request_item)} | ${escapeHtml(commitment.status)}</div>`;
    });
  const speechItems = state.speeches.map((speech) => {
    const target = speech.target ? ` -> ${speech.target}` : "";
    return `<div class="log-item speech">[dialogue] ${escapeHtml(speech.speaker)}${escapeHtml(target)}: ${escapeHtml(speech.text)}</div>`;
  });
  const eventItems = state.logs.map((log) => `<div class="log-item">${escapeHtml(log)}</div>`);
  logList.innerHTML = [...commitmentItems, ...speechItems, ...eventItems].join("");
}

function renderMeta(state) {
  const phaseText = state.meta.phase === "day" ? "DAY" : "NIGHT";
  worldMeta.textContent = `Day ${state.meta.day} - Tick ${state.meta.tick} - ${phaseText} - ${state.meta.experiment_stage}`;
  phaseBadge.textContent = phaseText;
  phaseBadge.className = `badge ${state.meta.phase}`;
  agentCount.textContent = `${state.agents.length} agents`;
}

async function loadState() {
  const response = await fetch("/api/state");
  if (!response.ok) {
    throw new Error("state fetch failed");
  }
  latestState = await response.json();
  renderMeta(latestState);
  renderProviderHealth(latestState.meta.provider_health);
  renderExperimentIntegrity(latestState, latestConfig);
  renderMotivationHeatmap(latestState);
  renderWorld(latestState);
  renderLogs(latestState);
  renderAtlas(latestState);

  if (!selectedAgentId && latestState.agents.length) {
    selectedAgentId = latestState.agents[0].id;
  }
  const selected = latestState.agents.find((agent) => agent.id === selectedAgentId);
  renderAgentDetails(selected);
}

async function loadConfig() {
  if (configLoaded) return;
  const response = await fetch("/api/config");
  if (!response.ok) return;
  latestConfig = await response.json();
  const model = latestConfig.mind_mode === "remote" ? latestConfig.remote_model : latestConfig.ollama_model;
  configMeta.textContent = `mind: ${latestConfig.mind_mode} - model: ${model} - strict: ${latestConfig.strict_llm} - cadence: ${latestConfig.decision_cadence}`;
  configLoaded = true;
}

canvas.addEventListener("click", (event) => {
  if (!latestState) return;
  const rect = canvas.getBoundingClientRect();
  const x = Math.floor(((event.clientX - rect.left) / rect.width) * canvas.width / CELL);
  const y = Math.floor(((event.clientY - rect.top) / rect.height) * canvas.height / CELL);
  const clicked = latestState.agents.find((agent) => agent.x === x && agent.y === y);
  if (clicked) {
    selectedAgentId = clicked.id;
    renderWorld(latestState);
    renderAgentDetails(clicked);
  }
});

resetButton.addEventListener("click", async () => {
  await fetch("/api/reset", { method: "POST" });
  await loadState();
});

async function tick() {
  try {
    await loadConfig();
    await loadState();
  } catch (error) {
    worldMeta.textContent = "Connection failed. Make sure the backend is running.";
    console.error(error);
  }
}

tick();
setInterval(tick, 700);
