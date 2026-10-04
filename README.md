# ashatech.org

The Asha Technology LLC website and the web apps hosted on it. A static
site — no build step, no framework, no server-side anything.

## Contents

- `index.html` — the landing page.
- `apps/master/` — **Asha Master**, a stem mastering app that runs entirely
  in the browser, using the device's neural accelerator where one is
  available. See [its README](apps/master/README.md).
- `mobile/` — native iOS, macOS and Android shells for the app, built with
  Capacitor, with a Core ML plugin so the profiler runs on Apple's Neural
  Engine. See [its README](mobile/README.md).
- `tools/` — development scripts: a static server, the model trainer, the
  Core ML exporter, and the test suites.

## Development

```sh
node tools/serve.mjs      # serve the site at http://localhost:8123
node tools/test/run.mjs   # unit tests, no browser needed
node tools/e2e/run.mjs    # pipeline tests in headless Chromium
node tools/e2e/ui.mjs     # interface tests
node tools/e2e/npu.mjs    # WebNN acceleration path
```

The unit tests have no dependencies. The browser tests need `playwright`
(`npm install playwright`) and a Chromium binary; set `CHROMIUM_PATH` if it
is not where Playwright puts it.

Deployment is whatever serves these files — the app needs no special
configuration beyond correct `text/javascript` content types for `.js`.

Building the native apps needs a Mac and is documented separately in
`mobile/README.md`.
