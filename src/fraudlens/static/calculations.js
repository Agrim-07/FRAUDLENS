// Pure calculations, without the page, so that they can be tested alone.

/** Adds the numbers that depend on the two costs. `points` start at "flag nothing". */
export function withCosts(curve, falseAlarmCost, missedFee) {
  return curve.points.map((point) => {
    const flagged = point.caught + point.false_alarms;
    const missed = curve.frauds - point.caught;
    return {
      ...point,
      flagged,
      missed,
      // Nothing flagged: precision has no meaning, so it is null and not 0% or 100%.
      precision: flagged ? point.caught / flagged : null,
      recall: point.caught / curve.frauds,
      cost: point.missed_amount + missed * missedFee + point.false_alarms * falseAlarmCost,
    };
  });
}

/** On a tie the first point wins: it flags the fewest payments. */
export function cheapestIndex(points) {
  return points.reduce((best, point, index) => (point.cost < points[best].cost ? index : best), 0);
}

/** The last point whose threshold is not below `threshold`, like the API decides. */
export function indexOfThreshold(points, threshold) {
  return Math.max(0, points.filter((point) => point.threshold >= threshold).length - 1);
}

/** An empty or negative cost is not usable; null tells the page to keep the last good value. */
export function readCost(text) {
  const value = Number(text);
  return text.trim() !== "" && Number.isFinite(value) && value >= 0 ? value : null;
}
