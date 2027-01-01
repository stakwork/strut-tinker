/**
 * stadeum/tinker as strut runs it: read as a package by strut's own reader,
 * and its `train` workflow run by strut's runner with strut's steps, on a
 * dataset made up here: two experiments, `t1` and `t2`, of two short
 * conversations each, one held out when asked. The trials are stood in for
 * by what strut's `knowledge/dataset` asks of them (a build, the built
 * file), and the job's budget by a `jobs.budget` that answers one. Nothing
 * here is anyone's data.
 *
 * - The dry run renders the dataset with the base model's own tokenizer and
 *   calls nothing at Tinker. It needs `uv` on PATH, and its first run
 *   downloads the trainer's dependencies and the tokenizer.
 * - With `STRUT_TINKER_LIVE=1` and a real `TINKER_API_KEY` in the
 *   environment, it also trains one step on Tinker (a few hundred tokens),
 *   and asks the trained model one question through strut's `llm` step.
 *   Tinker deletes its weights an hour later (`keepHours`).
 *
 *   STRUT_DIR=../strut npm test
 */
import { after, before, describe, it } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const STRUT = resolve(process.env["STRUT_DIR"] ?? "../strut");
const from = async <T>(path: string): Promise<T> => (await import(pathToFileURL(join(STRUT, "src", path)).href)) as T;
const HERE = resolve(".");
const UV = spawnSync("uv", ["--version"]).status === 0;
const LIVE = process.env["STRUT_TINKER_LIVE"] === "1" && !!process.env["TINKER_API_KEY"];

/** Made-up conversations in the dataset's format (strut's src/datasets.ts `DatasetLine`), two an experiment; one answer carries the model's thinking. */
const LINES = [
  { trial: "t1", sample: "s1", case: "c1", split: "train", question: "What is the capital of France?", answer: "Paris" },
  { trial: "t1", sample: "s2", case: "c2", split: "test", question: "What is the capital of Italy?", answer: "Rome" },
  { trial: "t2", sample: "s3", case: "c3", split: "train", question: "What is the capital of Spain?", answer: "Madrid", thinking: "Spain's capital is Madrid." },
  { trial: "t2", sample: "s4", case: "c4", split: "test", question: "What is the capital of Peru?", answer: "Lima" },
].map(({ question, answer, thinking, ...where }: { question: string; answer: string; thinking?: string; trial: string; sample: string; case: string; split: string }) => ({
  ...where,
  arm: "main",
  run: where.sample,
  step: "job/work",
  model: "anthropic/claude-haiku-5-5",
  system: "Answer in one word.",
  tools: [{ name: "final_answer", description: "Give the answer.", parameters: { type: "object", properties: { text: { type: "string" } }, required: ["text"] } }],
  messages: [
    { role: "user", content: question },
    { role: "assistant", content: answer, ...(thinking ? { reasoning_content: thinking } : {}), trainable: true },
  ],
}));

describe("stadeum/tinker", () => {
  let dir = "";
  const builds: Array<{ trial: string } & Record<string, unknown>> = [];
  before(async () => {
    dir = await mkdtemp(join(tmpdir(), "strut-tinker-"));
  });
  after(async () => {
    await rm(dir, { recursive: true, force: true });
  });

  /** `train` run by strut's runner, in a job with a budget unless told otherwise. */
  const train = async (input: Record<string, unknown>, opts: { params?: Record<string, unknown>; budget?: boolean; key?: string } = {}) => {
    const { flowFromYaml } = await from<typeof import("../strut/src/workspace.ts")>("workspace.ts");
    const { runWorkflow } = await from<typeof import("../strut/src/runner.ts")>("runner.ts");
    const { createRegistry } = await from<typeof import("../strut/src/steps/registry.ts")>("steps/registry.ts");
    const { fileArtifactsCapability, secretsCapability, shellCapability } = await from<typeof import("../strut/src/capabilities.ts")>("capabilities.ts");
    const { MemoryRunStore } = await from<typeof import("../strut/src/store.ts")>("store.ts");
    const wf = flowFromYaml("stadeum/tinker/train", "v1", await readFile(join(HERE, "workflows", "train.yaml"), "utf8"));
    const services = {
      artifacts: fileArtifactsCapability(join(dir, "artifacts")),
      secrets: secretsCapability({ TINKER_API_KEY: opts.key ?? "not-a-key" }),
      shell: shellCapability(),
      trials: {
        dataset: async (id: string, opts: Record<string, unknown>) => {
          builds.push({ trial: id, ...opts });
          const lines = LINES.filter((l) => l.trial === id).map(({ trial: _, ...l }) => (opts["holdOut"] ? l : { ...l, split: "train" }));
          if (!lines.length) return { error: `no trial "${id}" here` };
          await writeFile(join(dir, `${id}.jsonl`), lines.map((l) => JSON.stringify(l)).join("\n") + "\n");
          return { ok: true, dataset: { arms: ["main"], holdOut: opts["holdOut"], samples: 2, heldOut: opts["holdOut"] ? 1 : 0 } };
        },
        datasetFile: async (id: string) => join(dir, `${id}.jsonl`),
        markEval: async () => {},
      },
      jobs: { budget: async (id: string) => (id === "train" ? { usd: 1, spentUsd: 0, leftUsd: 1 } : undefined) },
    };
    return runWorkflow(wf, input, await createRegistry([]), {
      store: new MemoryRunStore(),
      services,
      // A job's run spends that job's budget: "plain" has none.
      ...(opts.budget === false ? { job: "plain", budgetJob: "plain" } : { job: "train", budgetJob: "train" }),
      ...(opts.params ? { params: opts.params } : {}),
    } as never);
  };

  it("is a package strut reads: one workflow, the Tinker key and uv required", async () => {
    const { readPackage } = await from<typeof import("../strut/src/packages/format.ts")>("packages/format.ts");
    const info = await readPackage(HERE);
    assert.equal(info.manifest.package, "stadeum/tinker");
    assert.deepEqual(info.items.map((i: { kind: string; name: string }) => [i.kind, i.name]), [["workflow", "stadeum/tinker/train"]]);
    assert.deepEqual(info.manifest.requires?.secrets, ["TINKER_API_KEY"]);
    assert.deepEqual(info.manifest.requires?.binaries, ["uv"]);
  });

  it("is refused in a job with no budget, before anything runs", async () => {
    const r = await train({ trials: ["t1"], dryRun: true }, { budget: false });
    assert.equal(r.status, "error");
    assert.match(String((r as { error?: { message?: string } }).error?.message), /an admin's, or a budgeted job's/);
  });

  it("dry run: renders the dataset's splits with the base model's renderer and calls nothing at Tinker", { skip: !UV && "uv is not on PATH" }, async () => {
    const r = await train({ trials: ["t1"], holdOut: 1, dryRun: true });
    assert.equal(r.status, "success", JSON.stringify((r as { error?: unknown }).error));
    const out = r.output as Record<string, any>;
    assert.equal(out["dryRun"], true);
    assert.equal(out["base"], "thinkingmachines/Inkling-2-Small");
    assert.deepEqual(builds.at(-1), { trial: "t1", holdOut: 1 });
    assert.deepEqual(out["conversations"], { train: 1, test: 1 }, "the dataset's own split, not one of its own");
    assert.deepEqual(out["datums"], { train: 1, test: 1 });
    assert.ok(out["tokens"].trained > 0 && out["tokens"].trained < out["tokens"].train, "only the answer is trained");
    assert.equal(out["leftOut"].maxLength, 262144, "the cap is the context in the model's name");
    assert.equal(out["model"], undefined, "nothing trained, no model");
  });

  it("trains several experiments' datasets together, holding out none by default", { skip: !UV && "uv is not on PATH" }, async () => {
    builds.length = 0;
    const r = await train({ trials: ["t1", "t2"], arms: ["main"], dryRun: true });
    assert.equal(r.status, "success", JSON.stringify((r as { error?: unknown }).error));
    assert.deepEqual(builds, [{ trial: "t1", arms: ["main"], holdOut: 0 }, { trial: "t2", arms: ["main"], holdOut: 0 }]);
    assert.deepEqual((r.output as Record<string, any>)["conversations"], { train: 4, test: 0 });
    assert.deepEqual((r.output as Record<string, any>)["thinking"], { messages: 1, of: 4 }, "the one answer with reasoning_content is trained with its thinking");
  });

  it("trains the model's thinking with its answer, where the answer has any", { skip: !UV && "uv is not on PATH" }, async () => {
    const plain = (await train({ trials: ["t1"], dryRun: true })).output as Record<string, any>;
    const thought = (await train({ trials: ["t2"], dryRun: true })).output as Record<string, any>;
    // Same shape of conversation; t2's first answer has a sentence of thinking before it.
    assert.ok(thought["tokens"].trained > plain["tokens"].trained + 4, JSON.stringify({ plain: plain["tokens"], thought: thought["tokens"] }));
  });

  it("fails on an experiment it cannot build, naming it", async () => {
    const r = await train({ trials: ["t1", "t9"], dryRun: true });
    assert.equal(r.status, "error");
    assert.match(String((r as { error?: { message?: string } }).error?.message), /no trial "t9"/);
  });

  it("leaves out, and counts, a conversation longer than maxLength: never cut", { skip: !UV && "uv is not on PATH" }, async () => {
    const r = await train({ trials: ["t1"], holdOut: 1, dryRun: true }, { params: { maxLength: 8 } });
    assert.equal(r.status, "success", JSON.stringify((r as { error?: unknown }).error));
    const out = r.output as Record<string, any>;
    assert.deepEqual(out["datums"], { train: 0, test: 0 });
    assert.deepEqual(out["leftOut"].conversations.map((c: { case: string }) => c.case).sort(), ["c1", "c2"]);
    assert.ok(out["leftOut"].conversations.every((c: { tokens: number }) => c.tokens > 8));
  });

  it("live: trains one step on Tinker, closes the session, and the model it answers runs in strut", { skip: !LIVE && "set STRUT_TINKER_LIVE=1 and TINKER_API_KEY", timeout: 900_000 }, async () => {
    const r = await train({ trials: ["t1"], holdOut: 1, name: "strut-tinker-test" }, { params: { batch: 1, maxSteps: 1, keepHours: 1 }, key: process.env["TINKER_API_KEY"] });
    assert.equal(r.status, "success", JSON.stringify((r as { error?: unknown }).error));
    const out = r.output as Record<string, any>;
    assert.equal(out["steps"], 1);
    assert.match(out["checkpoint"], /^tinker:\/\/.+\/sampler_weights\/strut-tinker-test$/);
    assert.equal(out["model"], `tinker/thinkingmachines/Inkling-2-Small:peft:262144:serving;${out["checkpoint"]}`);
    assert.ok(Number.isFinite(out["heldOutLoss"].before) && Number.isFinite(out["heldOutLoss"].after));

    const { runWorkflow } = await from<typeof import("../strut/src/runner.ts")>("runner.ts");
    const { flow } = await from<typeof import("../strut/src/core.ts")>("core.ts");
    const { createRegistry } = await from<typeof import("../strut/src/steps/registry.ts")>("steps/registry.ts");
    const { secretsCapability } = await from<typeof import("../strut/src/capabilities.ts")>("capabilities.ts");
    const { MemoryRunStore } = await from<typeof import("../strut/src/store.ts")>("store.ts");
    const { z } = await import(pathToFileURL(join(STRUT, "node_modules", "zod", "index.js")).href);
    const ask = flow("ask", { input: z.any(), steps: [{ id: "ask", type: "llm", config: { model: out["model"], prompt: "What is the capital of France? One word." } }] as never });
    const answer = await runWorkflow(ask, {}, await createRegistry([]), {
      store: new MemoryRunStore(),
      services: { secrets: secretsCapability({ TINKER_API_KEY: process.env["TINKER_API_KEY"] }) },
    } as never);
    assert.equal(answer.status, "success", JSON.stringify((answer as { error?: unknown }).error));
    assert.ok(String((answer.output as { text?: string }).text).trim().length > 0);
  });
});
