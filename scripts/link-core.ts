// Links the @fastygo/core-* packages from the pinned fastygo/core git dependency.
// They are not published to npm yet, and a git dependency installs the core repository as one package.
import { existsSync, mkdirSync, rmSync, symlinkSync } from "node:fs";
import { join, relative } from "node:path";

const root = join(import.meta.dir, "..");
const core = join(root, "node_modules", "@fastygo", "core-workspace");
if (!existsSync(core)) {
  console.error("fastygo/core is not installed; run bun install");
  process.exit(1);
}
const packages: Record<string, string> = {
  "@fastygo/core-tokens": "packages/tokens",
  "@fastygo/core-icons": "packages/icons",
  "@fastygo/core-fonts": "packages/fonts",
  "@fastygo/core-specs": "packages/specs",
  "@fastygo/core-ui": "packages/ui",
  "@fastygo/core-panel": "web",
};
// The panel sources resolve bare imports and "../../node_modules/..." icon globs from these two places.
for (const base of [join(root, "node_modules"), join(core, "web", "node_modules")]) {
  mkdirSync(join(base, "@fastygo"), { recursive: true });
  for (const [name, dir] of Object.entries(packages)) {
    const link = join(base, name);
    const target = join(core, dir);
    rmSync(link, { force: true });
    symlinkSync(relative(join(base, "@fastygo"), target), link);
  }
}
console.log("Linked @fastygo/core-* packages from " + relative(root, core));
