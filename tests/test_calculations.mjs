// Run with: node --test tests/test_calculations.mjs

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  cheapestIndex, indexOfThreshold, readCost, withCosts,
} from "../src/fraudlens/static/calculations.js";

const CURVE = {
  rows: 5,
  frauds: 2,
  points: [
    { threshold: 1.01, caught: 0, false_alarms: 0, missed_amount: 150 },
    { threshold: 0.9, caught: 1, false_alarms: 0, missed_amount: 50 },
    { threshold: 0.4, caught: 2, false_alarms: 2, missed_amount: 0 },
  ],
};

test("costs, precision and recall by hand", () => {
  const [nothing, one, both] = withCosts(CURVE, 5, 15);
  assert.equal(nothing.cost, 180);
  assert.equal(nothing.precision, null);
  assert.equal(one.cost, 65);
  assert.equal(one.recall, 0.5);
  assert.equal(both.cost, 10);
  assert.equal(both.precision, 0.5);
});

test("the cheapest point moves with the cost of a false alarm", () => {
  assert.equal(cheapestIndex(withCosts(CURVE, 5, 15)), 2);
  assert.equal(cheapestIndex(withCosts(CURVE, 100, 15)), 1);
});

test("a tie goes to the point that flags less", () => {
  assert.equal(cheapestIndex([{ cost: 3 }, { cost: 3 }]), 0);
});

test("a threshold between two points uses the higher one", () => {
  assert.equal(indexOfThreshold(CURVE.points, 0.9), 1);
  assert.equal(indexOfThreshold(CURVE.points, 0.5), 1);
  assert.equal(indexOfThreshold(CURVE.points, 1.01), 0);
  assert.equal(indexOfThreshold(CURVE.points, 2), 0);
});

test("only usable costs are read", () => {
  assert.equal(readCost("2.5"), 2.5);
  assert.equal(readCost("0"), 0);
  ["", " ", "-1", "abc", "Infinity"].forEach((text) => assert.equal(readCost(text), null));
});
