/** Recette locale du vrai import Lessive 0.3.0 et de son worker WASM. */
import assert from "node:assert/strict";
import { dirname, join, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";

const [lessivePath, distPath, playwrightPath, e0Path, e1Path, requested = "chrome,webkit"] = process.argv.slice(2);
const benchmark = process.env.LESSIVE_EXPORT_SMOKE !== "1";
if (![lessivePath, distPath, playwrightPath, e0Path, e1Path].every(Boolean)) {
  throw new Error("Usage : node scripts/check_export_browser.mjs <lessive> <dist> <playwright> <E0> <E1> [chrome,webkit]");
}
const load = path => import(pathToFileURL(resolve(lessivePath, path)).href);
const { startServer } = await load("tests/e2e/server.ts");
const { PackRegistry } = await load("src/core/index.ts");
const { bundledPackDirs, loadPackDir } = await load("packs/_tools/load.ts");
const { createAnalysisHandler } = await load("src/web/analysis-engine.ts");
const { TransformersNerEngine } = await load("src/ner/transformers-engine.ts");
const { chromium, webkit } = await import(pathToFileURL(resolve(playwrightPath, "index.mjs")).href);

const MODELS = [
  ["e0", "Xenova/camembert-ner", resolve(e0Path)],
  ["e1", "nbocquet/lessive-ner-e1", resolve(e1Path)],
];
const SEED_TEXT = "Bonjour Mme Solène Rivelune, merci de transmettre ce dossier à Solène Rivelune.";
const CASES = [
  "📩 Bonjour Mme Solène Rivelune,\r\nRory Brindlewick relit le courrier.\r\nBien cordialement,\r\nMaël de Brumel",
  "Vu avec Iona Kervelle puis Iona Kervelle à l’atelier des Ailes de Verre. Le rendez-vous est décalé.",
  "La pièce jointe est attendue. ".repeat(32) + "📎 Anna-Lise Morval a confirmé la remise. "
    + "Le pli est à conserver sur le bureau. ".repeat(29) + "La copie est pour Loris Marnel.",
];

function fixture(length, index) {
  const opening = `${SEED_TEXT} Lot fictif ${index}. `;
  const filler = "Merci de joindre les deux feuilles au dossier avant la réunion. ";
  return (opening + filler.repeat(Math.ceil(length / filler.length))).slice(0, length);
}

function signature(detections) {
  return detections.map(({ start, end, entityType, source }) => [start, end, entityType, source]);
}

function compareSignatures(browser, node) {
  const wasmKeys = new Set(browser.map(entry => JSON.stringify(entry)));
  const nodeKeys = new Set(node.map(entry => JSON.stringify(entry)));
  const missing = [...nodeKeys].filter(entry => !wasmKeys.has(entry)).length;
  const extra = [...wasmKeys].filter(entry => !nodeKeys.has(entry)).length;
  return { detections: browser.length, same: missing === 0 && extra === 0, missing_in_wasm: missing, extra_in_wasm: extra };
}

function instrument() {
  const NativeWorker = globalThis.Worker;
  let analysis, template, next = 1_000_000;
  const waiting = new Map();
  const started = new Map();
  const probe = {
    last: null,
    invoke(text) {
      if (!analysis || !template) throw new Error("Le worker d’analyse n’est pas prêt");
      const id = next++;
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          waiting.delete(id);
          reject(new Error("Le worker n’a pas rendu de résultat"));
        }, 120_000);
        waiting.set(id, result => {
          clearTimeout(timer);
          resolve(result);
        });
        analysis.postMessage({ ...template, text, knownPersons: [], id, type: "analyze" });
      });
    },
    parameters() {
      return template;
    },
  };
  globalThis.exportProbe = probe;
  globalThis.Worker = class extends NativeWorker {
    constructor(...args) {
      super(...args);
      this.addEventListener("message", ({ data }) => {
        if (!started.has(data.id) || !["result", "error", "cancelled"].includes(data.type)) return;
        const result = {
          status: data.nerStatus ?? data.type,
          duration: performance.now() - started.get(data.id),
          detections: (data.result?.detections ?? []).map(
            ({ start, end, entityType, source }) => [start, end, entityType, source],
          ),
        };
        started.delete(data.id);
        const resolve = waiting.get(data.id);
        if (resolve) {
          waiting.delete(data.id);
          resolve(result);
        } else {
          probe.last = result;
        }
      });
    }
    postMessage(data, ...args) {
      if (data.type === "analyze") {
        analysis = this;
        started.set(data.id, performance.now());
        if (!waiting.has(data.id)) {
          const { id, text, type, knownPersons, ...params } = data;
          template = params;
        }
      }
      return super.postMessage(data, ...args);
    }
  };
}

function timing(values) {
  const ordered = [...values].sort((a, b) => a - b);
  return { median_ms: (ordered[14] + ordered[15]) / 2, p95_ms: ordered[Math.ceil(0.95 * ordered.length) - 1] };
}

async function nodeAnalysis(modelId, bundle, parameters, texts, { benchmark }) {
  const registry = new PackRegistry();
  for (const dir of bundledPackDirs()) registry.register(loadPackDir(dir));
  const engine = new TransformersNerEngine({
    modelId, localModelPath: dirname(dirname(bundle)) + sep, device: "cpu",
  });
  const start = performance.now();
  await engine.load();
  const loadMs = performance.now() - start;
  let pending;
  let id = 0;
  const handler = createAnalysisHandler(() => registry, response => {
    if (response.type === "result") pending.resolve(response);
    if (response.type === "error") pending.reject(new Error("Échec du moteur Node Lessive"));
  }, async () => engine);
  async function run(text) {
    const started = performance.now();
    const response = await new Promise((resolve, reject) => {
      pending = { resolve, reject };
      handler.handle({ ...parameters, text, knownPersons: [], id: ++id, type: "analyze" });
    });
    assert.equal(response.nerStatus, "ready");
    return { detections: signature(response.result.detections), duration: performance.now() - started };
  }
  try {
    const values = [];
    for (const text of texts) values.push(await run(text));
    const timings = benchmark ? await measure(run) : {};
    return { values, timings, cold_load_ms: loadMs };
  } finally {
    await engine.dispose();
  }
}

async function measure(run) {
  const results = {};
  for (const length of [250, 1_000, 10_000]) {
    const times = [];
    for (let i = 0; i < 35; i++) {
      const result = await run(fixture(length, i));
      if (i >= 5) times.push(result.duration);
    }
    results[length] = timing(times);
    process.stderr.write(`Mesure ${length} unités UTF-16 terminée\n`);
  }
  return results;
}

async function browserAnalysis(browser, origin, modelId, bundle, benchmarkNode) {
  const context = await browser.newContext();
  const external = new Set();
  const wasm = new Set();
  context.on("request", request => {
    const url = new URL(request.url());
    if (/^https?:$/.test(url.protocol) && url.origin !== origin) external.add(url.origin);
    if (url.origin === origin && url.pathname.endsWith(".wasm")) wasm.add(url.pathname);
  });
  await context.route(url => /^https?:$/.test(url.protocol) && url.origin !== origin, route => route.abort());
  await context.addInitScript(instrument);
  try {
    const page = await context.newPage();
    await page.goto(origin);
    await page.locator("details.settings > summary").click();
    await page.locator("input[webkitdirectory]").setInputFiles(bundle);
    await page.waitForFunction(() => (
      document.querySelector(".model .info") && !document.querySelector("input[webkitdirectory]").value
    ), null, { timeout: 120_000 });
    const cache = await page.locator(".model .info").textContent();
    assert.match(cache, /cache local/);
    await page.locator("#source-text").fill(SEED_TEXT);
    await page.waitForFunction(() => (
      globalThis.exportProbe.last?.status === "ready"
      || globalThis.exportProbe.last?.status === "error"
    ), null, { timeout: 120_000 });
    const cold = await page.evaluate(() => globalThis.exportProbe.last);
    assert.equal(cold.status, "ready", "Le modèle importé doit être utilisable");
    assert.ok(cold.detections.some(row => row[2] === "PERSON"), "Le résultat doit contenir une personne");
    process.stderr.write("Import et premier résultat WASM vérifiés\n");
    const run = async text => {
      const result = await page.evaluate(text => globalThis.exportProbe.invoke(text), text);
      assert.equal(result.status, "ready");
      return result;
    };
    const texts = [...CASES, ...[250, 1_000, 10_000].map(length => fixture(length, 0))];
    const browserValues = [];
    for (const text of texts) browserValues.push(await run(text));
    const parameters = await page.evaluate(() => globalThis.exportProbe.parameters());
    const node = await nodeAnalysis(modelId, bundle, parameters, texts, { benchmark: benchmarkNode });
    const parity = browserValues.map((result, i) => compareSignatures(result.detections, node.values[i].detections));
    assert.ok(wasm.size > 0, "Le runtime WASM local doit être chargé");
    assert.deepEqual([...external], []);

    await page.waitForFunction(() => Boolean(navigator.serviceWorker.controller), null, { timeout: 45_000 });
    await context.setOffline(true);
    await page.reload({ waitUntil: "domcontentloaded" });
    await page.locator("#source-text").fill(SEED_TEXT);
    await page.waitForFunction(() => globalThis.exportProbe.last?.status === "ready", null, { timeout: 120_000 });
    const offline = await page.evaluate(() => globalThis.exportProbe.last);
    assert.deepEqual(offline.detections, cold.detections);
    assert.deepEqual([...external], []);
    process.stderr.write("Rechargement hors ligne vérifié\n");
    await context.setOffline(false);
    const timings = benchmark ? await measure(run) : {};
    return {
      offline_reload: true, wasm: [...wasm], external_requests: external.size, parity,
      cold_worker_ms: cold.duration, warm: timings, node_cold_load_ms: node.cold_load_ms, node_warm: node.timings,
    };
  } finally {
    await context.close();
  }
}

const server = await startServer(resolve(distPath));
const output = {};
try {
  for (const [index, product] of requested.split(",").entries()) {
    if (!["chrome", "webkit"].includes(product)) throw new Error("Navigateur inconnu");
    const engine = product === "chrome" ? chromium : webkit;
    const browser = await engine.launch(product === "chrome" ? { channel: "chrome" } : {});
    try {
      const models = {};
      for (const [label, modelId, bundle] of MODELS) {
        process.stderr.write(`Vérification ${product} ${label}\n`);
        models[label] = await browserAnalysis(browser, server.origin, modelId, bundle, benchmark && index === 0);
      }
      output[product] = { version: browser.version(), models };
    } finally {
      await browser.close();
    }
  }
  console.log(JSON.stringify(output, null, 2));
} finally {
  await server.close();
}
