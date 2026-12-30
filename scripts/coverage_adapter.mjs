/** Adaptateur en lecture seule du moteur Lessive, sur des documents reçus par stdin. */
import { text } from "node:stream/consumers";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [lessive, reference, candidate] = process.argv.slice(2);
let phase = "arguments";

async function evaluate() {
  if (!lessive || !reference || !candidate) throw new Error();
  phase = "chargement du moteur";
  const load = path => import(pathToFileURL(resolve(lessive, path)).href);
  const { ENGINE_VERSION, PackRegistry, createAnalyzer, transform } = await load("src/core/index.ts");
  const { bundledPackDirs, loadPackDir } = await load("packs/_tools/load.ts");
  const { guardNer, loadNer } = await load("src/cli/ner.ts");
  const registry = new PackRegistry();
  for (const dir of bundledPackDirs()) registry.register(loadPackDir(dir));
  const rules = registry.orderedPacks().flatMap(pack => pack.rules.map(rule => ({
    globalId: `${pack.manifest.id}/${rule.id}`,
    packId: pack.manifest.id,
    rule,
  })));
  const withRules = createAnalyzer(rules);
  const withoutRules = createAnalyzer([]);

  phase = "lecture du lot externe";
  const documents = JSON.parse(await text(process.stdin));
  const modes = {};

  async function applied(label, analyzer, ner) {
    const results = [];
    for (const [index, document] of documents.entries()) {
      phase = `${label}, document ${index + 1}`;
      const { detections } = await analyzer.analyze(document.text, { language: document.lang, ner });
      if (ner?.failed) throw new Error();
      const result = transform(document.text, detections, { mode: "masking", defaultOperator: "mask" });
      if (result.errors.length) throw new Error();
      results.push(result.applied
        .filter(item => item.replacement !== document.text.slice(item.originalStart, item.originalEnd))
        .map(item => ({ start: item.originalStart, end: item.originalEnd, type: item.entityType })));
    }
    return results;
  }

  modes.rules = await applied("règles", withRules);
  for (const [label, directory] of [["reference", reference], ["candidate", candidate]]) {
    phase = `chargement du modèle ${label}`;
    const engine = guardNer(await loadNer(directory));
    try {
      modes[`${label}.model`] = await applied(`${label}, modèle seul`, withoutRules, engine);
      modes[`${label}.combined`] = await applied(`${label}, combinaison`, withRules, engine);
    } finally {
      await engine.dispose();
    }
  }
  return { engine: ENGINE_VERSION, node: process.version, modes };
}

try {
  console.log(JSON.stringify(await evaluate()));
} catch {
  console.error(`Échec du harnais Lessive pendant ${phase}.`);
  process.exitCode = 1;
}
