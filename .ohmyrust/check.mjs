// Compare the same scanner on two source trees. Line numbers move; the triggering
// statement and its multiplicity identify a warning more reliably than the total.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

function identify(report) {
  const sources = new Map();
  return report.findings.map(finding => {
    const { file, line, rule, message } = finding;
    if (rule === "CLONE_DENSITY") {
      // This rule points at line 1 and describes the entire file.
      const match = message.match(/count \((\d+)\)/);
      if (!match) throw new Error(`Unknown clone diagnostic: ${message}`);
      return { finding, key: JSON.stringify([file, rule]), count: Number(match[1]) };
    }
    if (!sources.has(file)) {
      sources.set(file, readFileSync(resolve(report.cwd, file), "utf8").split(/\r?\n/));
    }
    const source = sources.get(file)[line - 1].trim();
    return { finding, key: JSON.stringify([file, rule, source]), count: 1 };
  });
}

export function regressions(base, current) {
  const budget = new Map();
  for (const { key, count } of identify(base)) {
    budget.set(key, (budget.get(key) ?? 0) + count);
  }
  const blocked = [];
  for (const { finding, key, count } of identify(current)) {
    const remaining = (budget.get(key) ?? 0) - count;
    budget.set(key, remaining);
    if (finding.severity === "error" || remaining < 0) blocked.push(finding);
  }
  return blocked;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [, , scanner, baseDir] = process.argv;
  if (!scanner || !baseDir) throw new Error("Usage: node .ohmyrust/check.mjs <audit.mjs> <base-tree>");
  const { runAudit } = await import(pathToFileURL(resolve(scanner)).href);
  const base = runAudit({ cwd: resolve(baseDir) });
  const current = runAudit({ cwd: process.cwd() });
  const blocked = regressions(base, current);
  console.log(`ohmyrust: ${current.files_scanned} Rust files, ${current.errors} errors, ` +
              `warnings ${base.warnings} -> ${current.warnings}, ${blocked.length} blocking findings`);
  for (const f of blocked) console.error(`${f.file}:${f.line} [${f.rule}] ${f.message}`);
  if (blocked.length) process.exitCode = 1;
}
