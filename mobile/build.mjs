/**
 * Copies the web app into www/ for Capacitor to bundle.
 *
 * The app is plain ES modules with no build step, so this is a file copy plus
 * one substitution: the native shells have no site to link back to, so the
 * "Asha Technology" header link is dropped. Everything else — including the
 * model weights — is bundled verbatim and runs offline.
 */
import { cp, rm, mkdir, readFile, writeFile, stat } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const source = resolve(here, '../apps/master');
const target = resolve(here, 'www');

await rm(target, { recursive: true, force: true });
await mkdir(target, { recursive: true });
await cp(source, target, { recursive: true });
await rm(join(target, 'README.md'), { force: true });

// The link back to the website is meaningless inside a native app.
const indexPath = join(target, 'index.html');
let html = await readFile(indexPath, 'utf8');
html = html.replace(
  /\s*<a class="home-link" href="\.\.\/\.\.\/index\.html">Asha Technology<\/a>/,
  '',
);
html = html.replace(
  /\s*<footer class="sitefoot">[\s\S]*?<\/footer>/,
  `
<footer class="sitefoot">
  <p>&copy; Asha Technology LLC</p>
</footer>`,
);
await writeFile(indexPath, html);

const { size } = await stat(join(target, 'model', 'profiler.json'));
console.log(`copied ${source} -> ${target}`);
console.log(`model bundled: ${(size / 1024).toFixed(1)} kB`);
