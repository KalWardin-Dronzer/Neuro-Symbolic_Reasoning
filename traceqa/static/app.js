"use strict";

const byId = (id) => document.getElementById(id);
const projectTitle = byId("inspector-heading").textContent;
const state = { cases: [], run: null, pending: null, metricsLoaded: false, metricsPending: false };

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function request(url, options) {
  const bundle = window.TRACEQA_BUNDLE;
  if (bundle) {
    if (url === "/api/cases") return bundle.catalog;
    if (url === "/api/metrics") return bundle.metrics;
    if (url === "/api/run") {
      const { case_id, condition } = JSON.parse(options.body);
      const run = bundle.runs[`${case_id}:${condition}`];
      if (!run) throw new Error("Missing bundled comparison");
      return run;
    }
  }
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`Request failed (${response.status}).`);
  return response.json();
}

function showError(id, message) {
  const notice = byId(id);
  notice.querySelector("span").textContent = message;
  notice.hidden = false;
}

function changeView() {
  const results = location.hash === "#results";
  byId("inspector-view").hidden = results;
  byId("results-view").hidden = !results;
  const active = byId(results ? "results-link" : "inspector-link");
  const inactive = byId(results ? "inspector-link" : "results-link");
  active.setAttribute("aria-current", "page");
  inactive.removeAttribute("aria-current");
  document.title = results ? `Benchmark results · ${projectTitle}` : projectTitle;
  if (results && !state.metricsLoaded) loadMetrics();
}

async function loadCases() {
  byId("case-error").hidden = true;
  byId("case-loading").hidden = false;
  try {
    const { cases, featured_case_ids, model } = await request("/api/cases");
    if (!Array.isArray(cases) || !cases.length) throw new Error("Missing recorded cases");
    state.cases = cases;
    const select = byId("case-select");
    const featuredIds = new Set(featured_case_ids);
    const featured = element("optgroup");
    featured.label = "Featured examples";
    const remaining = element("optgroup");
    remaining.label = "Other benchmark questions";
    cases.forEach((item, index) => {
      const option = element("option", `${index + 1}. ${item.question}`);
      option.value = item.id;
      (featuredIds.has(item.id) ? featured : remaining).append(option);
    });
    select.replaceChildren(...(featured.children.length
      ? [featured, remaining].filter(group => group.children.length)
      : remaining.children));
    const params = new URLSearchParams(location.search);
    const requestedCase = params.get("case");
    if (cases.some(item => item.id === requestedCase)) select.value = requestedCase;
    byId("model-name").textContent = model;
    byId("model-label").hidden = !model;
    byId("workspace").hidden = false;
    selectCase(params.get("condition") === "withheld" ? "withheld" : "full");
  } catch {
    showError("case-error", "The recorded questions could not be loaded.");
  } finally {
    byId("case-loading").hidden = true;
  }
}

function selectCase(condition = "full") {
  const index = state.cases.findIndex(item => item.id === byId("case-select").value);
  const item = state.cases[index];
  if (!item) return;
  byId("question").textContent = item.question;
  byId("case-count").textContent = `Question ${index + 1} of ${state.cases.length}`;
  byId("hop-count").textContent = `${item.hops}-hop`;
  document.querySelector(`input[value="${condition}"]`).checked = true;
  runComparison();
}

async function runComparison() {
  const caseId = byId("case-select").value;
  const condition = document.querySelector('input[name="condition"]:checked').value;
  const url = new URL(location.href);
  url.searchParams.set("case", caseId);
  url.searchParams.set("condition", condition);
  // Browsers restrict query-string changes for local file URLs.
  if (url.protocol !== "file:") history.replaceState(null, "", url);
  state.pending?.abort();
  const controller = new AbortController();
  state.pending = controller;
  byId("comparison").setAttribute("aria-busy", "true");
  byId("comparison").hidden = true;
  byId("run-error").hidden = true;
  const status = byId("run-status");
  status.className = "notice";
  status.textContent = "Loading recorded comparison…";
  try {
    const run = await request("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ case_id: caseId, condition }),
      signal: controller.signal
    });
    if (state.pending !== controller) return;
    renderComparison(run);
    byId("comparison").hidden = false;
    status.className = "sr-only";
    status.textContent = `Comparison loaded with ${condition === "full" ? "all facts" : "one fact withheld"}.`;
  } catch (error) {
    if (state.pending !== controller || error.name === "AbortError") return;
    status.textContent = "";
    status.className = "sr-only";
    showError("run-error", "This recorded comparison could not be loaded.");
  } finally {
    if (state.pending === controller) byId("comparison").setAttribute("aria-busy", "false");
  }
}

const statusLabels = {
  answered: "Answered", abstained: "Abstained", invalid_plan: "Invalid plan", ambiguous: "Ambiguous"
};

function renderAnswer(target, result, title, method) {
  const top = element("div", undefined, "answer-card-top");
  const status = statusLabels[result.status] || result.status || "Unavailable";
  top.append(element("h3", title), element("span", status, "status" + (result.status === "answered" ? "" : " unanswered")));
  const answer = element("p", result.answer ?? "No answer returned", "answer-value");
  const meta = element("div", undefined, "answer-meta");
  const latency = Number.isFinite(result.latency_ms) ? `${(result.latency_ms / 1000).toFixed(2)} s` : "—";
  const time = element("span", latency);
  time.title = "Recorded latency";
  time.setAttribute("aria-label", `Recorded latency ${latency}`);
  meta.append(element("span", method), time);
  byId(target).replaceChildren(top, answer, meta);
}

function factCount(n) { return `${n} ${n === 1 ? "fact" : "facts"}`; }

function renderComparison(run) {
  state.run = run;
  const threeMethods = Boolean(run.planner_v1);
  renderAnswer("direct-answer", run.direct, "Direct answer", "Language model");
  byId("original-answer").hidden = !threeMethods;
  byId("answer-grid").classList.toggle("three-methods", threeMethods);
  if (threeMethods) renderAnswer("original-answer", run.planner_v1, "Original planner", "Language model + graph");
  renderAnswer("hybrid-answer", run.hybrid, threeMethods ? "Revised planner" : "Neuro-symbolic", "Language model + graph");
  byId("expected").textContent = run.expected;
  byId("reference").open = false;
  byId("shared-count").textContent = `${factCount(run.facts.length)} shared by ${threeMethods ? "all three" : "both"} systems`;
  byId("evidence-count").textContent = `${factCount(run.facts.length)} supplied`;
  byId("single-trace-label").hidden = threeMethods;
  byId("trace-picker").hidden = !threeMethods;
  renderSelectedTrace();
  const hidden = byId("hidden-fact");
  hidden.hidden = !run.hidden_fact;
  hidden.open = false;
  if (run.hidden_fact) {
    const { id, subject, relation, object } = run.hidden_fact;
    hidden.querySelector("p").textContent = `${id} · ${subject} → ${relation} → ${object}`;
  }
  const provenance = byId("provenance");
  provenance.replaceChildren();
  for (const [key, value] of [
    ["Case", run.case.id],
    ["Model", run.provenance.model],
    ["Run mode", run.provenance.mode],
    ["Direct prompt", run.direct.prompt_version],
    ["Original planner version", run.planner_v1?.prompt_version],
    [threeMethods ? "Revised planner version" : "Planner version", run.hybrid.prompt_version],
    ["Model digest", run.provenance.model_digest],
    ["Evidence SHA-256", run.provenance.evidence_sha256]
  ]) {
    if (value != null) provenance.append(element("dt", key), element("dd", value));
  }
}

function renderSelectedTrace() {
  const run = state.run;
  if (!run) return;
  const planner = run[byId("trace-method").value] || run.hybrid;
  const rowIds = renderFacts(run.facts, planner.trace || []);
  renderTrace(planner, rowIds);
}

function renderFacts(facts, trace) {
  const used = new Set(trace.map(step => step.fact_id).filter(id => id != null));
  const rowIds = new Map();
  const list = byId("fact-list");
  if (facts.length === 0) {
    list.replaceChildren(element("p", "No facts were supplied in this condition.", "notice"));
    return rowIds;
  }
  const table = element("table", undefined, "fact-table");
  table.setAttribute("aria-label", "Shared evidence with citations from the selected planner");
  const head = table.createTHead().insertRow();
  for (const label of ["Fact", "Subject", "Relation", "Object"]) {
    const cell = element("th", label);
    cell.scope = "col";
    head.append(cell);
  }
  const body = table.createTBody();
  facts.forEach((fact, index) => {
    const row = body.insertRow();
    row.id = `evidence-row-${index}`;
    row.tabIndex = -1;
    rowIds.set(fact.id, row.id);
    const cell = row.insertCell();
    cell.className = "fact-key";
    cell.textContent = fact.id;
    if (used.has(fact.id)) {
      row.className = "used";
      cell.append(element("span", "In trace", "used-label"));
    }
    [fact.subject, fact.relation, fact.object].forEach(value => { row.insertCell().textContent = value; });
  });
  const wrapper = element("div", undefined, "table-wrap");
  wrapper.append(table);
  list.replaceChildren(wrapper);
  return rowIds;
}

function renderTrace(hybrid, rowIds) {
  const panel = byId("trace");
  panel.replaceChildren();
  const steps = hybrid.trace || [];
  const start = hybrid.plan?.start ?? steps[0]?.from;
  if (start) {
    const origin = element("div", undefined, "trace-start");
    origin.append(element("span", "Starting entity", "trace-start-label"), element("span", start));
    panel.append(origin);
  }
  if (steps.length) {
    const path = element("ol", undefined, "trace-path");
    for (const [i, step] of steps.entries()) {
      const item = element("li");
      const meta = element("div", undefined, "trace-meta");
      meta.append(element("span", `Hop ${i + 1}`), element("span", step.relation, "trace-relation"), element("span", step.direction));
      if (step.fact_id != null && rowIds.has(step.fact_id)) {
        const target = rowIds.get(step.fact_id);
        const link = element("a", step.fact_id, "trace-id");
        link.href = `#${target}`;
        link.setAttribute("aria-label", `Inspect evidence ${step.fact_id}`);
        link.addEventListener("click", event => {
          event.preventDefault();
          byId(target).focus();
        });
        meta.append(link);
      }
      const missing = step.to == null;
      const noTarget = hybrid.status === "ambiguous" ? "Multiple matching entities" : "No matching evidence";
      item.append(meta, element("div", missing ? noTarget : step.to, "trace-to" + (missing ? " missing" : "")));
      path.append(item);
    }
    panel.append(path);
  } else if (hybrid.status === "ambiguous" && hybrid.candidates?.length) {
    panel.append(element("p", `Multiple reachable entities · ${hybrid.candidates.join(", ")}`, "plan-note"));
  } else {
    let message = "No graph traversal was recorded for this answer.";
    if (hybrid.status === "invalid_plan") message = "The model did not produce an executable plan.";
    if (hybrid.status === "abstained" && !hybrid.plan) {
      message = hybrid.reason || "The planner abstained before executing a path.";
    }
    panel.append(element("p", message, "trace-empty"));
  }
  const remaining = (hybrid.plan?.steps || []).slice(steps.length);
  if (remaining.length) {
    const labels = remaining.map(step => `${step.relation} (${step.direction})`);
    const label = hybrid.status === "ambiguous" ? "Planned steps" : "Unexecuted steps";
    panel.append(element("p", `${label} · ${labels.join(" → ")}`, "plan-note"));
  }
}

async function loadMetrics() {
  if (state.metricsPending) return;
  state.metricsPending = true;
  byId("metrics-error").hidden = true;
  byId("metrics-loading").hidden = false;
  try {
    const { splits, model, dataset } = await request("/api/metrics");
    if (!Array.isArray(splits) || !splits.length) throw new Error("Missing evaluation results");
    byId("metric-model").textContent = model;
    byId("metric-dataset").textContent = dataset;
    const methods = Object.hasOwn(splits[0], "planner_v1_correct")
      ? [["direct", "Direct answer"], ["planner_v1", "Original planner"], ["hybrid", "Revised planner"]]
      : [["direct", "Direct answer"], ["hybrid", "Neuro-symbolic"]];
    renderMetricTable("metric-rows", splits, methods, "correct");
    const haveWithheld = splits.every(split => methods.every(([method]) => Number.isInteger(split[`${method}_abstained`])));
    byId("abstention-section").hidden = !haveWithheld;
    if (haveWithheld) renderMetricTable("abstention-rows", splits, methods, "abstained");
    byId("metric-content").hidden = false;
    state.metricsLoaded = true;
  } catch {
    showError("metrics-error", "The measured benchmark results could not be loaded.");
  } finally {
    byId("metrics-loading").hidden = true;
    state.metricsPending = false;
  }
}

function renderMetricTable(tableId, splits, methods, metric) {
  const body = byId(tableId);
  body.replaceChildren();
  const columns = ["Question depth", ...methods.map(([, title]) => title)];
  body.closest("table").tHead.rows[0].replaceChildren(...columns.map(title => {
    const header = element("th", title);
    header.scope = "col";
    return header;
  }));
  const keys = methods.map(([name]) => `${name}_${metric}`);
  const total = { n: 0, ...Object.fromEntries(keys.map(key => [key, 0])) };
  for (const split of splits) {
    renderMetricRow(body, `${split.hops}-hop`, split, keys);
    for (const key of Object.keys(total)) total[key] += split[key];
  }
  renderMetricRow(body, "All questions", total, keys, true);
}

function renderMetricRow(body, label, scores, keys, total = false) {
  const row = body.insertRow();
  if (total) row.className = "total";
  const heading = element("th", label);
  heading.scope = "row";
  row.append(heading);
  for (const key of keys) {
    const cell = row.insertCell();
    cell.className = "metric-score";
    const percent = scores.n ? (scores[key] * 100 / scores.n) : null;
    const percentage = percent == null ? "—" : `${Number(percent.toFixed(1))}%`;
    const count = element("span", `${scores[key]} / ${scores.n}`, "metric-count");
    const bar = element("span", undefined, "metric-bar");
    if (key.startsWith("hybrid_")) bar.classList.add("hybrid-bar");
    if (key.startsWith("planner_v1_")) bar.classList.add("original-bar");
    bar.setAttribute("aria-hidden", "true");
    const fill = element("i");
    fill.style.width = `${percent ?? 0}%`;
    bar.append(fill);
    cell.append(element("strong", percentage), count, bar);
  }
}

byId("case-select").addEventListener("change", () => selectCase());
byId("trace-method").addEventListener("change", renderSelectedTrace);
document.querySelectorAll('input[name="condition"]').forEach(input => input.addEventListener("change", runComparison));
byId("retry-cases").addEventListener("click", loadCases);
byId("retry-run").addEventListener("click", runComparison);
byId("retry-metrics").addEventListener("click", loadMetrics);
window.addEventListener("hashchange", changeView);
document.querySelector(".skip").addEventListener("click", event => {
  event.preventDefault();
  byId("main").focus();
});
changeView();
loadCases();
