import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { regressions } from "./check.mjs";

const warning = { file: "lib.rs", severity: "warn", rule: "RAW_BOOL_PARAM", line: 1 };
const clones = count => ({ ...warning, rule: "CLONE_DENSITY", message: `High .clone() count (${count})` });

test("moving a warning is fine; replacing it or adding a duplicate is not", t => {
  function tree(source, findings) {
    const cwd = mkdtempSync(join(tmpdir(), "arena-lint-"));
    writeFileSync(join(cwd, "lib.rs"), source);
    t.after(() => rmSync(cwd, { recursive: true }));
    return { cwd, findings };
  }
  const old = "fn old(value: bool) {}";
  const base = tree(old, [warning]);
  const moved = { ...warning, line: 2 };
  assert.deepEqual(regressions(base, tree(`\n  ${old}`, [moved])), []);
  assert.deepEqual(regressions(base, tree("fn new(value: bool) {}", [warning])), [warning]);
  assert.deepEqual(regressions(base, tree(`${old}\n${old}`, [warning, moved])), [moved]);
  const error = { ...warning, severity: "error", rule: "PROD_UNWRAP" };
  const invalid = tree("call().unwrap();", [error]);
  assert.deepEqual(regressions(invalid, invalid), [error]);
});

test("clone density can fall, but cannot grow in an already flagged file", () => {
  const report = count => ({ findings: [clones(count)] });
  assert.deepEqual(regressions(report(10), report(9)), []);
  assert.deepEqual(regressions(report(10), report(11)), [clones(11)]);
});
