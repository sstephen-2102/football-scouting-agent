const ARTIFACT_FOR_PAGE = {
  archetypes: "archetypes",
  forecast: "forecast",
  scores: "scores",
  search: "search",
  squad: "squad",
  policy: "policy",
  simplex: "simplex",
  sensitivity: "sensitivity",
};

const cache = {};

async function api(path, options) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options && options.headers) },
    ...options,
  });
  let body = {};
  try {
    body = await response.json();
  } catch (_error) {
    body = {};
  }
  return { ok: response.ok, status: response.status, body };
}

function detail(body) {
  return body.detail || body;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function notReadyCard(info) {
  const row = info.detail || info;
  return (
    `<div class="empty"><h3>Not ready</h3>` +
    `<p>Missing artifact <code>${escapeHtml(row.artifact || "unknown")}</code> ` +
    `(owner: ${escapeHtml(row.owner || "unassigned")}).</p>` +
    `<p>Run <code>${escapeHtml(row.producer || "python -m src.pipeline status")}</code>, then retry.</p></div>`
  );
}

function resultCard(title, payload) {
  return (
    `<div class="result"><h3>${escapeHtml(title)}</h3>` +
    `<pre>${escapeHtml(JSON.stringify(payload, null, 2))}</pre></div>`
  );
}

async function loadCore() {
  if (!cache.meta) {
    cache.meta = (await api("/v1/meta")).body;
    cache.agent = (await api("/v1/agent")).body;
    cache.status = (await api("/v1/status")).body;
  }
  return cache;
}

function currentPage() {
  const hash = window.location.hash.replace(/^#\/?/, "");
  return hash || "dashboard";
}

function showPage(name) {
  document.querySelectorAll(".page").forEach((node) => {
    const active = node.id === `page-${name}`;
    node.classList.toggle("active", active);
    node.hidden = !active;
  });
  document.querySelectorAll(".nav-group a").forEach((link) => {
    link.classList.toggle("active", link.dataset.page === name);
  });
}

function renderDashboard(core) {
  const artifacts = core.status.artifacts || {};
  const ready = Object.values(artifacts).filter((row) => row.ready).length;
  const total = Object.keys(artifacts).length;
  document.getElementById("dash-metrics").innerHTML = [
    ["Snapshot", core.meta.snapshot_date],
    ["Artifacts ready", `${ready} / ${total}`],
    ["Min appearances", core.meta.min_appearances],
    ["Leagues", core.meta.big5.join(" · ")],
  ]
    .map(
      ([label, value]) =>
        `<div class="metric"><div class="label">${escapeHtml(label)}</div>` +
        `<div class="value">${escapeHtml(value)}</div></div>`,
    )
    .join("");

  document.getElementById("dash-artifacts").innerHTML = Object.entries(artifacts)
    .map(
      ([name, row]) =>
        `<tr><td>${escapeHtml(name)}</td>` +
        `<td class="${row.ready ? "ready" : "missing"}">${row.ready ? "ready" : "missing"}</td></tr>`,
    )
    .join("");

  document.getElementById("dash-disclaimer").innerHTML =
    `<h3>Methodology notes</h3><p>${escapeHtml(core.agent.disclaimer)}</p>` +
    `<p>Negative results are in scope. This lab does not recommend buying or selling players.</p>`;
}

function renderAgent(core) {
  const peas = core.agent.peas || {};
  document.getElementById("peas-cards").innerHTML = Object.entries(peas)
    .map(
      ([key, value]) =>
        `<div class="card"><h2>${escapeHtml(key)}</h2><p>${escapeHtml(value)}</p></div>`,
    )
    .join("");
  document.getElementById("dimension-rows").innerHTML = Object.entries(
    core.agent.dimensions || {},
  )
    .map(
      ([axis, text]) =>
        `<tr><td>${escapeHtml(axis)}</td><td>${escapeHtml(text)}</td></tr>`,
    )
    .join("");
}

function renderData(core) {
  document.getElementById("data-metrics").innerHTML = [
    ["Dataset", core.meta.dataset],
    ["Train seasons", core.meta.train_seasons.join(", ")],
    ["Validation", core.meta.val_seasons.join(", ")],
    ["Test", core.meta.test_seasons.join(", ")],
  ]
    .map(
      ([label, value]) =>
        `<div class="metric"><div class="label">${escapeHtml(label)}</div>` +
        `<div class="value">${escapeHtml(value)}</div></div>`,
    )
    .join("");
}

function artifactBanner(page, core) {
  const name = ARTIFACT_FOR_PAGE[page];
  if (!name) return;
  const row = core.status.artifacts[name];
  const host = document.getElementById(`${page}-status`);
  if (!host || !row) return;
  if (row.ready) {
    host.innerHTML = `<div class="result"><h3>Artifact ready</h3><p><code>${escapeHtml(row.path)}</code></p></div>`;
    return;
  }
  host.innerHTML = notReadyCard({ ...row, artifact: name });
}

function parseIds(raw) {
  return raw
    .split(/[,\s]+/)
    .map((item) => Number(item.trim()))
    .filter((item) => Number.isInteger(item) && item > 0);
}

function metricCards(rows) {
  return rows
    .map(
      ([label, value]) =>
        `<div class="metric"><div class="label">${escapeHtml(label)}</div>` +
        `<div class="value">${escapeHtml(value)}</div></div>`,
    )
    .join("");
}

function tableHtml(columns, rows) {
  const head = `<tr>${columns.map((name) => `<th>${escapeHtml(name)}</th>`).join("")}</tr>`;
  const body = rows
    .map((row) => `<tr>${row.map((cell) => `<td>${escapeHtml(cell)}</td>`).join("")}</tr>`)
    .join("");
  return { head, body };
}

function millions(value, digits = 1) {
  return value === null || value === undefined ? "-" : (value / 1e6).toFixed(digits);
}

function showNotReady(page, response) {
  document.getElementById(`${page}-body`).hidden = true;
  if (response.status === 503) {
    document.getElementById(`${page}-status`).innerHTML = notReadyCard(detail(response.body));
  } else {
    document.getElementById(`${page}-status`).innerHTML = resultCard("Error", response.body);
  }
}

async function renderSimplex() {
  const response = await api("/v1/simplex");
  if (!response.ok) return showNotReady("simplex", response);
  const demo = response.body;
  const names = demo.variables;
  document.getElementById("simplex-body").hidden = false;
  document.getElementById("simplex-metrics").innerHTML = metricCards([
    ["Status", demo.solver_status],
    ["Objective value", Number(demo.objective_value).toFixed(2)],
    ["Pivots", demo.pivots],
  ]);
  const term = (coefs) =>
    coefs
      .map((coef, index) => (coef ? `${coef}·${names[index]}` : null))
      .filter(Boolean)
      .join(" + ");
  document.getElementById("simplex-story").textContent = demo.story;
  document.getElementById("simplex-objective").textContent = `Maximise ${term(demo.objective)}, subject to:`;
  document.getElementById("simplex-constraints").innerHTML = demo.constraints
    .map((row) => `<li>${escapeHtml(term(row.coefficients))} ≤ ${escapeHtml(row.rhs)} (${escapeHtml(row.label)})</li>`)
    .join("");
  document.getElementById("simplex-optimum").textContent =
    "Optimum: " + names.map((name, index) => `${name} = ${demo.x[index]}`).join(", ");

  const history = demo.tableau_history;
  const slacks = Array.from({ length: history[0][0].length - names.length - 1 }, (_, i) => `s${i + 1}`);
  const columns = ["", ...names, ...slacks, "RHS"];
  const labels = [...demo.constraints.map((row) => row.label), "objective row (z)"];
  const slider = document.getElementById("simplex-step");
  slider.max = history.length - 1;
  const draw = () => {
    const step = Number(slider.value);
    document.getElementById("simplex-step-label").textContent = step;
    const rows = history[step].map((row, index) => [labels[index], ...row.map((v) => Number(v).toFixed(2))]);
    const table = tableHtml(columns, rows);
    document.getElementById("simplex-head").innerHTML = table.head;
    document.getElementById("simplex-rows").innerHTML = table.body;
    document.getElementById("simplex-hint").textContent =
      step < history.length - 1
        ? "A negative value in the objective row means that column can still raise the objective."
        : "No negative values left in the objective row, so this tableau is optimal.";
  };
  slider.oninput = draw;
  draw();
}

async function renderExperiments() {
  const response = await api("/v1/experiments");
  if (!response.ok) return showNotReady("experiments", response);
  const report = response.body;
  document.getElementById("experiments-body").hidden = false;
  document.getElementById("experiments-split").innerHTML = `<div class="note"><p>${escapeHtml(
    report.split === "val"
      ? "These numbers are on the validation split. The test split is opened once, in the final run."
      : "These numbers are on the test split (final run)."
  )}</p></div>`;
  const columns = ["Model", "MAE (€M)", "RMSE (€M)", "Spearman", "n", "PR AUC", "ROC AUC", "Brier"];
  const fixed = (value) => (value === null || value === undefined ? "-" : Number(value).toFixed(3));
  const rows = report.comparison.map((row) => [
    row.model,
    millions(row.mae_eur, 2),
    millions(row.rmse_eur, 2),
    fixed(row.spearman),
    row.n ?? "-",
    fixed(row.pr_auc),
    fixed(row.roc_auc),
    fixed(row.brier),
  ]);
  const table = tableHtml(columns, rows);
  document.getElementById("experiments-table").innerHTML =
    `<table><thead>${table.head}</thead><tbody>${table.body}</tbody></table>`;
  const verdict = report.params?.S1_vs_R1;
  const verdictText = verdict === "R1"
    ? "Sequence vs tabular: R1 beats S1 on Spearman on this split."
    : verdict === "S1"
      ? "Sequence vs tabular: S1 beats R1 on Spearman on this split."
      : "Sequence vs tabular: tie on Spearman.";
  document.getElementById("experiments-verdict").textContent = verdict ? verdictText : "";
  document.getElementById("experiments-caveat").textContent = verdict
    ? "S1 sees only appearance channels (minutes, goals, assists, cards over the last 10 games). R1 uses season aggregates only (not the last known value; that ablation is R1_plus_last_value), so this is not an equal-information test."
    : "";
  const ablation = report.params?.S1_plus_tabular_vs_R1;
  document.getElementById("experiments-ablation").textContent = ablation
    ? `Equal-information check: the same LSTM with the R1 features added. Winner on Spearman: ${ablation}. If R1 still wins, the sequence windows add nothing beyond the tabular features on this split.`
    : "";
  const windowCheck = report.params?.S1_plus_tabular_vs_tabular_only;
  document.getElementById("experiments-control").textContent = windowCheck
    ? `Window check: the same network with no appearance windows (tabular-only control), compared with S1_LSTM_plus_tabular. Winner on Spearman: ${windowCheck}. If the control matches or beats the LSTM, the windows add nothing on this split.`
    : "";
  const tabularVsR1 = report.params?.S1_tabular_only_vs_R1;
  document.getElementById("experiments-tabular-vs-r1").textContent = tabularVsR1
    ? `Tabular-only vs R1: Winner on Spearman: ${tabularVsR1} (gaps below 0.001 count as a tie).`
    : "";
  const sweep = report.params?.sequence_seed_sweep;
  document.getElementById("experiments-seed-sweep").textContent = sweep
    ? `Window-check seed sweep (${sweep.split}, ${sweep.n_seeds} seeds): tabular-only Spearman ${Number(sweep.S1_tabular_only_spearman_mean).toFixed(3)}±${Number(sweep.S1_tabular_only_spearman_std).toFixed(3)}; LSTM+tabular ${Number(sweep.S1_LSTM_plus_tabular_spearman_mean).toFixed(3)}±${Number(sweep.S1_LSTM_plus_tabular_spearman_std).toFixed(3)}. Control matched or beat the LSTM in ${sweep.control_matches_or_beats_lstm}/${sweep.n_seeds} seeds (control wins ${sweep.control_wins}, ties ${sweep.ties}, LSTM wins ${sweep.lstm_wins}). Validation is primary; the same seeds on test are confirmation. The table above is still the single seed-42 run.`
    : "";
  const importance = report.importance ?? [];
  document.getElementById("experiments-importance").innerHTML = importance.length
    ? (() => {
        const t = tableHtml(["Feature", "Importance (mean RMSE rise)"], importance.map((row) => [row.feature, Number(row.importance_mean).toFixed(4)]));
        return `<table><thead>${t.head}</thead><tbody>${t.body}</tbody></table>`;
      })()
    : "<p>No importance table yet.</p>";
  document.getElementById("experiments-fig-r0").src = report.figure_urls.r0_vs_r1;
  document.getElementById("experiments-fig-pr").src = report.figure_urls.pr_roc;
}

async function renderArchetypes() {
  const response = await api("/v1/archetypes");
  if (!response.ok) return showNotReady("archetypes", response);
  const a = response.body;
  document.getElementById("archetypes-body").hidden = false;
  const m = a.manifest;
  const num = (value, digits = 2) => (value === null || value === undefined ? "-" : Number(value).toFixed(digits));
  const metric = (label, value) =>
    `<div class="metric"><div class="label">${escapeHtml(label)}</div><div class="value">${escapeHtml(value)}</div></div>`;
  document.getElementById("archetypes-cards").innerHTML =
    `<div class="metrics">${metric("Selected groups", m.k)}${metric("Training player-seasons", Number(m.train_rows).toLocaleString())}${metric("Labelled player-seasons", Number(a.n_player_seasons).toLocaleString())}${metric("Primary algorithm", m.primary_algorithm)}</div>`;
  const profileColumns = ["Group", "Position mode", "Player-seasons", "Goals/90", "Assists/90", "Yellow/90", "Red/90", "Minutes", "Age", "Median later value (€M)"];
  const profileRows = a.profiles.map((row) => [
    row.archetype,
    row.position_mode,
    Number(row.n_player_seasons).toLocaleString(),
    num(row.goals_per90),
    num(row.assists_per90),
    num(row.yellow_per90),
    num(row.red_per90, 3),
    num(row.minutes, 0),
    num(row.age, 1),
    millions(row.median_next_value_eur, 2),
  ]);
  const profileTable = tableHtml(profileColumns, profileRows);
  document.getElementById("archetypes-profiles").innerHTML =
    `<table><thead>${profileTable.head}</thead><tbody>${profileTable.body}</tbody></table>`;
  const comparison = tableHtml(
    ["Algorithm", "k", "Silhouette", "Davies-Bouldin", "BIC"],
    (m.algorithm_comparison ?? []).map((row) => [row.algorithm, row.k, num(row.silhouette, 3), num(row.davies_bouldin, 3), num(row.bic, 1)])
  );
  document.getElementById("archetypes-comparison").innerHTML =
    `<table><thead>${comparison.head}</thead><tbody>${comparison.body}</tbody></table>`;
  document.getElementById("archetypes-comparison-note").textContent =
    `Silhouette uses a seeded sample of ${Number(m.silhouette_sample_n).toLocaleString()} training rows; Davies-Bouldin and BIC use all training rows.`;
  const players = tableHtml(
    ["Player ID", "Season", "Split", "Position", "Group", "Goals/90", "Assists/90", "Minutes", "Age"],
    a.players.map((row) => [row.player_id, row.season, row.split, row.position, row.archetype, num(row.goals_per90), num(row.assists_per90), num(row.minutes, 0), num(row.age, 1)])
  );
  document.getElementById("archetypes-players").innerHTML =
    `<table><thead>${players.head}</thead><tbody>${players.body}</tbody></table>`;
  document.getElementById("archetypes-preview-note").textContent =
    `First ${a.preview_limit} of ${Number(a.n_player_seasons).toLocaleString()} labelled player-seasons. The Streamlit Archetype Lab has the full CSV download.`;
  document.getElementById("archetypes-fig-profiles").src = a.figure_url;
  document.getElementById("archetypes-fig-comparison").src = a.comparison_figure_url;
}

async function renderForecast() {
  const response = await api("/v1/forecast");
  if (!response.ok) return showNotReady("forecast", response);
  const f = response.body;
  document.getElementById("forecast-body").hidden = false;
  const pct = (value) => (value === null || value === undefined ? "-" : `${(Number(value) * 100).toFixed(1)}%`);
  const num = (value, digits = 1) => (value === null || value === undefined ? "-" : Number(value).toFixed(digits));
  document.getElementById("forecast-cards").innerHTML = `
    <div class="metrics">
      <div class="metric"><div class="label">Selected model</div><div class="value">${escapeHtml(String(f.selected_model).replace(/_/g, " "))}</div></div>
      <div class="metric"><div class="label">Test MAE (goals / week)</div><div class="value">${num(f.test_mae)}</div></div>
      <div class="metric"><div class="label">Test MAPE, fixture weeks</div><div class="value">${pct(f.mape)}</div></div>
      <div class="metric"><div class="label">Implied budget (illustrative)</div><div class="value">${f.budget_eur === undefined ? "-" : `€${millions(f.budget_eur, 1)}M`}</div></div>
    </div>
    <p>${escapeHtml(f.unstable ? "Forecast stability checks failed. The forecast fails the all-week stability check because percentage errors become very large in weeks with few or zero goals, so the squad optimiser uses a separate budget." : "Forecast budget in use.")}</p>
    <p class="lede">Model chosen on 2023/24 validation MAE (${num(f.val_mae)} goals per week). Test window 2024/25 is for confirmation.</p>`;
  const columns = ["Model", "Val MAE", "Test MAE", "Test RMSE", "Val MAPE (fixture weeks)", "Test MAPE (fixture weeks)"];
  const rows = (f.comparison ?? []).map((row) => [
    row.model,
    num(row.val_mae),
    num(row.test_mae),
    num(row.test_rmse),
    pct(row.val_mape_fixture_weeks),
    pct(row.test_mape_fixture_weeks),
  ]);
  const table = tableHtml(columns, rows);
  document.getElementById("forecast-table").innerHTML =
    `<table><thead>${table.head}</thead><tbody>${table.body}</tbody></table>`;
  document.getElementById("forecast-fig-stl").src = f.figure_url;
  document.getElementById("forecast-fig-cmp").src = f.comparison_figure_url;
}

async function renderSensitivity() {
  const response = await api("/v1/sensitivity");
  if (!response.ok) return showNotReady("sensitivity", response);
  const { budget, caps, budget_figure_url: budgetFigure, cap_figure_url: capFigure } = response.body;
  document.getElementById("sensitivity-body").hidden = false;
  const minimum = budget.map((row) => row.min_feasible_budget_eur).find((v) => v !== null);
  const feasible = budget.filter((row) => row.mip_status === "optimal").length;
  const mostBought = Math.max(...budget.map((row) => row.greedy_n_players));
  document.getElementById("sensitivity-metrics").innerHTML = metricCards([
    ["Cheapest legal XI", minimum === undefined ? "n/a" : `€${millions(minimum)}M`],
    ["Budgets with a feasible MIP", `${feasible} / ${budget.length}`],
    ["Most players greedy bought", `${mostBought} / 11`],
  ]);
  document.getElementById("sensitivity-budget-figure").src = budgetFigure;
  const budgetTable = tableHtml(
    ["Budget (€M)", "MIP status", "MIP players", "MIP quality (€M)", "Greedy players", "Greedy quality (€M)", "Comparable", "Gap (€M)"],
    budget.map((row) => [
      millions(row.budget_eur, 0), row.mip_status, row.mip_n_players, millions(row.mip_quality),
      row.greedy_n_players, millions(row.greedy_quality), row.comparable ? "yes" : "no", millions(row.quality_gap),
    ]),
  );
  document.getElementById("sensitivity-budget-head").innerHTML = budgetTable.head;
  document.getElementById("sensitivity-budget-rows").innerHTML = budgetTable.body;

  const capImage = document.getElementById("sensitivity-cap-figure");
  capImage.hidden = caps.length === 0;
  if (caps.length) capImage.src = capFigure;
  const capTable = tableHtml(
    ["Node cap", "BFS quality (€M)", "BFS hit cap", "A* quality (€M)", "A* hit cap"],
    caps.map((row) => [row.expansion_cap, millions(row.bfs_quality), row.bfs_hit_cap ? "yes" : "no", millions(row.astar_quality), row.astar_hit_cap ? "yes" : "no"]),
  );
  document.getElementById("sensitivity-cap-head").innerHTML = capTable.head;
  document.getElementById("sensitivity-cap-rows").innerHTML = capTable.body;
}

function wireForms() {
  document.getElementById("scores-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const playerId = event.target.player_id.value;
    const response = await api(`/v1/scores/${playerId}`);
    const host = document.getElementById("scores-result");
    host.innerHTML = response.ok
      ? resultCard("Score", response.body)
      : response.status === 503
        ? notReadyCard(detail(response.body))
        : resultCard("Error", response.body);
  });

  document.getElementById("search-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const ids = parseIds(event.target.shortlist.value);
    const response = await api("/v1/search/xi", {
      method: "POST",
      body: JSON.stringify({
        club_id: Number(event.target.club_id.value),
        season: Number(event.target.season.value),
        shortlist_player_ids: ids,
      }),
    });
    const host = document.getElementById("search-result");
    host.innerHTML = response.ok
      ? resultCard("XI search", response.body)
      : response.status === 503
        ? notReadyCard(detail(response.body))
        : resultCard("Error", response.body);
  });

  document.getElementById("squad-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const response = await api("/v1/squad/allocate", {
      method: "POST",
      body: JSON.stringify({
        club_id: Number(event.target.club_id.value),
        season: Number(event.target.season.value),
        budget_eur: Number(event.target.budget_eur.value),
      }),
    });
    const host = document.getElementById("squad-result");
    const mipStatus = response.ok ? response.body.manifest?.mip?.status : null;
    const warning = mipStatus && mipStatus !== "optimal"
      ? `<div class="note"><p>No legal XI fits €${millions(response.body.budget_eur)}M on this shortlist (MIP status: ${escapeHtml(mipStatus)}). The greedy squad below is partial. The Sensitivity page lists the cheapest budget with a legal XI.</p></div>`
      : "";
    host.innerHTML = response.ok
      ? warning + resultCard("Allocation", response.body)
      : response.status === 503
        ? notReadyCard(detail(response.body))
        : resultCard("Error", response.body);
  });

  document.getElementById("policy-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const response = await api("/v1/policy/bid", {
      method: "POST",
      body: JSON.stringify({
        player_id: Number(event.target.player_id.value),
        remaining_budget_eur: Number(event.target.remaining_budget_eur.value),
        position_hole: event.target.position_hole.value,
      }),
    });
    const host = document.getElementById("policy-result");
    host.innerHTML = response.ok
      ? resultCard("Policy", response.body)
      : response.status === 503
        ? notReadyCard(detail(response.body))
        : resultCard("Error", response.body);
  });
}

async function render() {
  const page = currentPage();
  showPage(page);
  const core = await loadCore();
  renderDashboard(core);
  renderAgent(core);
  renderData(core);
  Object.keys(ARTIFACT_FOR_PAGE).forEach((name) => artifactBanner(name, core));
  if (page === "simplex") await renderSimplex();
  if (page === "sensitivity") await renderSensitivity();
  if (page === "experiments") await renderExperiments();
  if (page === "forecast") await renderForecast();
  if (page === "archetypes") await renderArchetypes();
}

window.addEventListener("hashchange", render);
wireForms();
render();
