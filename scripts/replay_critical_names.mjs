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

function coveredAfterAnalysis(text, entities, detections) {
  const expected = entities.find(({ type }) => type === "PERSON");
  if (!expected) return null;
  const codepoints = Array.from(text);
  let index = codepoints.slice(0, expected.start).join("").length;
  for (const character of codepoints.slice(expected.start, expected.end)) {
    if (!/\s/u.test(character) && !detections.some(d => d.start <= index && index + character.length <= d.end)) {
      return false;
    }
    index += character.length;
  }
  return true;
}

async function replay(lessiveDir, modelsDir, modelId, dtype) {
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
    modelId, localModelPath: modelsDir + sep, device: "cpu", dtype,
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
        coveredAfterAnalysis: coveredAfterAnalysis(text, entities, combined.detections),
      });
    }
  } finally {
    await engine.dispose();
  }
  return results;
}

const [lessive, models, modelId = "Xenova/camembert-ner", dtype = "q8"] = process.argv.slice(2);
if (!lessive || !models || !["q8", "fp32"].includes(dtype)) {
  console.error("Usage : node scripts/replay_critical_names.mjs <lessive> <models> [model-id] [q8|fp32]");
  process.exitCode = 1;
} else {
  const cases = await replay(resolve(lessive), resolve(models), modelId, dtype);
  console.log(JSON.stringify({ modelId, cases }, null, 2));
}
