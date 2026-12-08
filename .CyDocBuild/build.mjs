import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

const root = new URL('./', import.meta.url);
const pkg = JSON.parse(readFileSync(new URL('node_modules/cydoc/package.json', root), 'utf8'));
if (pkg.name !== 'cydoc' || pkg.version !== '0.2.0') {
  throw new Error('This manual requires the official CyDoc 0.2.0 package.');
}
const command = process.argv[2] ?? 'build';
if (!['build', 'check'].includes(command)) throw new Error('Expected build or check.');
const result = spawnSync(process.execPath, [
  fileURLToPath(new URL('node_modules/cydoc/tools/cli.mjs', root)),
  command,
  fileURLToPath(new URL('cydoc.config.json', root))
], { cwd: fileURLToPath(root), stdio: 'inherit' });
if (result.error) throw result.error;
process.exitCode = result.status ?? 1;
