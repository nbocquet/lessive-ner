import { readFile } from "node:fs/promises";
import { join, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";

const casesUrl = new URL("../tests/fixtures/critical-names/cases.jsonl", import.meta.url);

function personOutcome(text, entities, detections) {
  const people = detections.filter(({ entityType }) => entityType === "PERSON");
  const expected = entities.find(({ type }) => type === "PERSON");
  if (!expected) return people.length;

  const codepoints = Array.from(text);
  const start = codepoints.slice(0, expected.start).join("").length;
  const end = start + codepoints.slice(expected.start, expected.end).join("").length;
  if (people.some(person => person.start === start && person.end === end)) return "exact";

  let covered = 0;
  let total = 0;
  for (let index = start; index < end; index++) {
    if (/\s/u.test(text[index])) continue;
    total++;
    if (people.some(person => person.start <= index && index < person.end)) covered++;
  }
  if (covered === 0) return "absent";
  return covered === total ? "couvert" : "partiel";
}

async function replay(lessiveDir, modelsDir, modelId) {
  const loadLessive = path => import(pathToFileURL(join(lessiveDir, path)).href);
  const { PackRegistry, createAnalyzer } = await loadLessive("src/core/index.ts");
  const { TransformersNerEngine } = await loadLessive("src/ner/transformers-engine.ts");
  const { bundledPackDirs, loadPackDir } = await loadLessive("packs/_tools/load.ts");
  const registry = new PackRegistry();
  for (const dir of bundledPackDirs()) registry.register(loadPackDir(dir));
  const rules = registry.orderedPacks().flatMap(pack => pack.rules.map(rule => ({
    globalId: `${pack.manifest.id}/${rule.id}`,
    packId: pack.manifest.id,
    rule,
  })));
  const analyzer = createAnalyzer(rules);
  const engine = new TransformersNerEngine({
    modelId, localModelPath: modelsDir + sep, device: "cpu", dtype: "q8",
  });
  const cases = (await readFile(casesUrl, "utf8")).trimEnd().split("\n").map(line => JSON.parse(line));
  const results = [];
  try {
    await engine.load();
    for (const { id, lang, family, text, entities } of cases) {
      let nextId = 0;
      const { detections: packs } = await analyzer.analyze(text, { language: lang });
      const model = await engine.recognize(text, { language: lang, nextId: () => `e${++nextId}` });
      const combined = await analyzer.analyze(text, { language: lang, ner: engine });
      if (combined.warnings.length) throw new Error(`Analyse combinée incomplète (${id})`);
      results.push({
        id,
        lang,
        family,
        packs: personOutcome(text, entities, packs),
        model: personOutcome(text, entities, model),
        combined: personOutcome(text, entities, combined.detections),
      });
    }
  } finally {
    await engine.dispose();
  }
  return results;
}

const [lessive, models, modelId = "Xenova/camembert-ner"] = process.argv.slice(2);
if (!lessive || !models) {
  console.error("Usage : node scripts/replay_critical_names.mjs <lessive> <models> [model-id]");
  process.exitCode = 1;
} else {
  const cases = await replay(resolve(lessive), resolve(models), modelId);
  console.log(JSON.stringify({ modelId, cases }, null, 2));
}
