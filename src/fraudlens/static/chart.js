// A small SVG line chart. x = number of flagged payments on a log scale (0 is allowed).

const SVG = "http://www.w3.org/2000/svg";
const SIZE = { height: 280, left: 56, right: 16, top: 12, bottom: 40 };
const DEFAULT_WIDTH = 900;
const X_TICKS = [0, 1, 10, 100, 1_000, 10_000, 100_000, 1_000_000];
const Y_STEPS = 4;

function element(name, attributes, text) {
  const node = document.createElementNS(SVG, name);
  Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
  if (text !== undefined) node.textContent = text;
  return node;
}

/**
 * series: [{ key, className }], options: { yMax, format, baseline, selected, onHover, onPick }.
 */
export function drawChart(svg, points, series, options) {
  const { left, right, top, bottom, height } = SIZE;
  const width = svg.clientWidth || DEFAULT_WIDTH; // real pixels, so text stays readable on a phone
  const xMax = Math.log1p(points.at(-1).flagged);
  const x = (flagged) => left + (Math.log1p(flagged) / xMax) * (width - left - right);
  const y = (value) => height - bottom - (value / options.yMax) * (height - top - bottom);
  const line = (className, x1, y1, x2, y2) => element("line", { class: className, x1, y1, x2, y2 });

  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.replaceChildren();
  for (let step = 0; step <= Y_STEPS; step += 1) {
    const value = (options.yMax * step) / Y_STEPS;
    svg.append(line("grid", left, y(value), width - right, y(value)));
    svg.append(element("text", { x: left - 8, y: y(value) + 4, "text-anchor": "end" }, options.format(value)));
  }
  X_TICKS.filter((tick) => tick <= points.at(-1).flagged).forEach((tick) => {
    svg.append(element("text", { x: x(tick), y: height - bottom + 18, "text-anchor": "middle" }, tick.toLocaleString("en")));
  });
  svg.append(element("text", { x: (left + width - right) / 2, y: height - 4, "text-anchor": "middle" }, "Payments flagged (log scale)"));
  if (options.baseline !== undefined) {
    svg.append(line("baseline", left, y(options.baseline), width - right, y(options.baseline)));
  }

  const chosen = points[options.selected];
  svg.append(line("chosen", x(chosen.flagged), top, x(chosen.flagged), height - bottom));
  series.forEach(({ key, className }) => {
    const path = points
      .filter((point) => point[key] !== null && point[key] <= options.yMax)
      .map((point) => `${x(point.flagged).toFixed(1)},${y(point[key]).toFixed(1)}`);
    svg.append(element("polyline", { class: `series ${className}`, points: path.join(" ") }));
    if (chosen[key] !== null && chosen[key] <= options.yMax) {
      svg.append(element("circle", { class: `dot ${className}`, cx: x(chosen.flagged), cy: y(chosen[key]), r: 5 }));
    }
  });

  const pointer = line("pointer", 0, top, 0, height - bottom);
  pointer.setAttribute("visibility", "hidden");
  svg.append(pointer);
  const nearest = (event) => {
    const box = svg.getBoundingClientRect();
    const position = ((event.clientX - box.left) / box.width) * width;
    const distance = (point) => Math.abs(x(point.flagged) - position);
    return points.reduce((best, point, index) => (distance(point) < distance(points[best]) ? index : best), 0);
  };
  svg.onpointermove = (event) => {
    const index = nearest(event);
    const at = x(points[index].flagged);
    pointer.setAttribute("x1", at);
    pointer.setAttribute("x2", at);
    pointer.setAttribute("visibility", "visible");
    options.onHover(index, event);
  };
  svg.onpointerleave = () => {
    pointer.setAttribute("visibility", "hidden");
    options.onHover(null);
  };
  svg.onclick = (event) => options.onPick(nearest(event));
}
