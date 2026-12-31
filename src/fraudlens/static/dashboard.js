// Connects the page to the API. All text is set with textContent, never as HTML.

import { cheapestIndex, indexOfThreshold, readCost, withCosts } from "./calculations.js";
import { drawChart } from "./chart.js";

const COST_CHART_HEADROOM = 1.5; // cost can grow without limit; the chart shows up to 1.5 x "no model"

const byId = (id) => document.getElementById(id);
const setText = (id, text) => { byId(id).textContent = text; };
const percent = (value) => (value === null ? "–" : `${(value * 100).toFixed(1)}%`);
const money = (value) => Math.round(value).toLocaleString("en");
const count = (value) => value.toLocaleString("en");
const thresholdText = (point) => (point.flagged ? point.threshold.toFixed(4) : "flag nothing");

const state = { model: null, curves: null, points: [], selected: 0, falseAlarm: 0, missedFee: 0 };

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} answered with status ${response.status}`);
  return response.json();
}

function recalculate(chooseIndex) {
  state.points = withCosts(state.curves[byId("part").value], state.falseAlarm, state.missedFee);
  byId("threshold").max = state.points.length - 1;
  select(chooseIndex(state.points));
  renderTable();
}

function select(index) {
  state.selected = index;
  byId("threshold").value = index;
  const point = state.points[index];
  const withoutModel = state.points[0].cost;
  setText("threshold-value", thresholdText(point));
  byId("threshold").setAttribute("aria-valuetext", thresholdText(point));
  setText("precision", percent(point.precision));
  setText("precision-note", `${count(point.false_alarms)} good payments blocked`);
  setText("recall", percent(point.recall));
  setText("recall-note", `${count(point.caught)} frauds caught, ${count(point.missed)} missed`);
  setText("cost", money(point.cost));
  setText("cost-note", `${money(withoutModel)} without a model`);
  renderCharts();
}

function renderCharts() {
  const shared = { selected: state.selected, onHover: showTooltip, onPick: select };
  drawChart(
    byId("quality-chart"),
    state.points,
    [{ key: "precision", className: "first" }, { key: "recall", className: "second" }],
    { ...shared, yMax: 1, format: (value) => `${Math.round(value * 100)}%` },
  );
  const withoutModel = state.points[0].cost;
  drawChart(byId("cost-chart"), state.points, [{ key: "cost", className: "first" }], {
    ...shared,
    yMax: withoutModel * COST_CHART_HEADROOM || 1,
    format: money,
    baseline: withoutModel,
  });
}

function showTooltip(index, event) {
  const tooltip = byId("tooltip");
  tooltip.hidden = index === null;
  if (index === null) return;
  const point = state.points[index];
  tooltip.textContent = [
    `${percent(point.precision)} precision`,
    `${percent(point.recall)} recall`,
    `${money(point.cost)} cost`,
    `${count(point.flagged)} flagged, threshold ${thresholdText(point)}`,
  ].join("\n");
  const left = Math.min(event.clientX + 14, window.innerWidth - tooltip.offsetWidth - 8);
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${event.clientY + 14}px`;
}

function renderTable() {
  byId("rows").replaceChildren(...state.points.map((point) => {
    const row = document.createElement("tr");
    [
      thresholdText(point), count(point.flagged), count(point.caught), count(point.false_alarms),
      percent(point.precision), percent(point.recall), money(point.cost),
    ].forEach((text) => { row.insertCell().textContent = text; });
    return row;
  }));
}

function changeCost(name, input) {
  const value = readCost(input.value);
  input.setAttribute("aria-invalid", String(value === null));
  if (value === null) return;
  state[name] = value;
  recalculate(() => state.selected);
}

function connectControls() {
  const inUse = (points) => indexOfThreshold(points, state.model.threshold);
  byId("controls").addEventListener("submit", (event) => event.preventDefault());
  byId("part").addEventListener("change", () => recalculate(inUse));
  byId("false-alarm").addEventListener("input", (event) => changeCost("falseAlarm", event.target));
  byId("missed-fee").addEventListener("input", (event) => changeCost("missedFee", event.target));
  byId("threshold").addEventListener("input", (event) => select(Number(event.target.value)));
  byId("cheapest").addEventListener("click", () => select(cheapestIndex(state.points)));
  byId("in-use").addEventListener("click", () => select(inUse(state.points)));
  window.addEventListener("resize", renderCharts);
  recalculate(inUse);
}

async function start() {
  try {
    [state.model, state.curves] = await Promise.all([fetchJson("/v1/model"), fetchJson("/v1/thresholds")]);
  } catch (error) {
    setText("model-line", "");
    setText("error", `The model could not be loaded: ${error.message}`);
    byId("error").hidden = false;
    return;
  }
  const { model } = state;
  state.falseAlarm = model.cost_policy.false_alarm;
  state.missedFee = model.cost_policy.missed_fraud_fee;
  byId("false-alarm").value = state.falseAlarm;
  byId("missed-fee").value = state.missedFee;
  byId("synthetic-note").hidden = model.data_source !== "synthetic";
  const { pr_auc: value, pr_auc_low: low, pr_auc_high: high } = model.test_metrics;
  setText("model-line", `Model ${model.version}. Test PR-AUC ${value.toFixed(3)} `
    + `(95% interval ${low.toFixed(3)} to ${high.toFixed(3)}).`);
  connectControls();
}

start();
