# CyNCH manual sources

The public reader is `../Documentation/Documentation.html`. Ship the complete
`Documentation/` directory; reading it needs neither Node.js nor a web server.

To rebuild, use Node.js 22+ and npm from this directory:

```sh
npm ci
npm run build
npm run check
```

Both build and check regenerate the public export. Edit `manual/en/` first,
then translate every page under `manual/fr/`. Keep page IDs and explicit anchors
identical, increment English `revision`, and update French `sourceRevision` after
translation. The build rejects missing or outdated required translations.

CyDoc is pinned to **0.2.0**, independently of CyNCH's version. The bundled
`vendor/cydoc-0.2.0.tgz` was produced with `npm pack --ignore-scripts` from the
official CyDoc 0.2.0 checkout after its distribution had been built. CyDoc 0.2.0
is not published on npm; do not replace this archive with a registry namesake.
Its license and upstream documentation are inside the archive. `package-lock.json`
records package integrity and generation dependencies. `build.mjs` also refuses
a different CyDoc version.

Use the packaged `node_modules/cydoc/ai/` guides for maintenance. Build notes,
private records and verification output belong outside the human content tree.
The original design and benchmark notes remain in `../docs/`.
