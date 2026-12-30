// Builds the panel from fastygo/core's web application and copies it into cmd/llm-trainer/dist.
import { cpSync, existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const root = join(import.meta.dir, "..");
const web = join(root, "node_modules", "@fastygo", "core-workspace", "web");
const run = (args: string[]) => {
  const p = Bun.spawnSync(args, { cwd: web, stdout: "inherit", stderr: "inherit" });
  if (p.exitCode !== 0) process.exit(p.exitCode ?? 1);
};
const mode = process.argv[2] ?? "build";
if (mode === "check") run(["bunx", "svelte-check", "--tsconfig", "./tsconfig.json"]);
else if (mode === "test") run(["bunx", "vitest", "run"]);
else if (mode === "build") {
  run(["bunx", "vite", "build"]);
  const dist = join(root, "cmd", "llm-trainer", "dist");
  if (!existsSync(join(web, "dist", "index.html"))) {
    console.error("core panel build did not produce web/dist/index.html");
    process.exit(1);
  }
  rmSync(dist, { recursive: true, force: true });
  cpSync(join(web, "dist"), dist, { recursive: true });
  const indexPath = join(dist, "index.html");
  let index = readFileSync(indexPath, "utf8");
  index = index.replace("<title>Adminity</title>", "<title>LLM Trainer</title>");
  if (!index.includes("overlay.js")) {
    index = index.replace("</body>", `    <script src="./overlay.js"></script>\n  </body>`);
  }
  writeFileSync(indexPath, index);
  cpSync(join(root, "web", "overlay.js"), join(dist, "overlay.js"));
  cpSync(join(root, "web", "console.html"), join(dist, "console.html"));
  cpSync(join(root, "web", "locales"), join(dist, "locales"), { recursive: true });
  console.log("Copied the core panel build to cmd/llm-trainer/dist");
} else {
  console.error("usage: build-panel.ts [build|check|test]");
  process.exit(1);
}
