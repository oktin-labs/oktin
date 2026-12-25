// Minimal sidecar launcher for Node / Bun / Tauri / Electron apps.
import { spawn, spawnSync } from "node:child_process";

const model = process.argv[2];
if (!model) {
  console.error("Usage: sidecar.ts <model>");
  process.exit(1);
}

const daemon = spawn("oktin", ["serve", "--model", model, "--device", "auto"], {
  stdio: "inherit",
});

const ready = spawnSync("oktin", ["health", "--wait", "--timeout", "15"], {
  stdio: "inherit",
});
if (ready.status !== 0) {
  daemon.kill("SIGTERM");
  process.exit(1);
}

console.log("Oktin daemon ready.");

const run = spawnSync("oktin", ["run", model, "Explain Rust ownership in one sentence."], {
  stdio: "inherit",
});
if (run.status !== 0) {
  daemon.kill("SIGTERM");
  process.exit(run.status ?? 1);
}

process.on("SIGINT", () => daemon.kill("SIGTERM"));
process.on("SIGTERM", () => daemon.kill("SIGTERM"));
