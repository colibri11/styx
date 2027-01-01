// Test bridge pinned to the installed OpenClaw distribution. No network calls.
import { readdirSync } from "node:fs";
import { registerHooks } from "node:module";
import assert from "node:assert/strict";
import { createInterface } from "node:readline";
import { createStyxContextEngine } from "../dist/src/context-engine.js";

const dist = new URL("../node_modules/openclaw/dist/", import.meta.url);
const file = readdirSync(dist).find(name => /^context-engine-lifecycle-.*\.mjs$/.test(name));
const sdk = await import(new URL(file, dist));
const prepare = Object.values(sdk).find(fn => fn.name === "prepareHarnessContextEnginePrompt");
const input = createInterface({ input: process.stdin })[Symbol.asyncIterator]();
async function receive() {
  return JSON.parse((await input.next()).value);
}
const { agent, session, budget } = await receive();
let first;
let preturns = 0;
let commit;
const contextEngine = createStyxContextEngine({
  client: {
    async contextBootstrap() {},
    async cognitionCommit(payload) {
      commit = payload;
      return { committed: true, duplicate: false };
    },
    async cognitionPreturn(payload) {
      preturns++;
      if (first) {
        assert.deepEqual(payload, first.payload);
        return first.response;
      }
      console.log(JSON.stringify({ payload }));
      first = { payload, response: await receive() };
      return first.response;
    },
  },
  async resolveAgentId() { return agent; },
  ctx: {}, logger: { warn: console.error }, ownsCompaction: true,
});
const prompt = "Can the shipment proceed?";
const options = {
  contextEngine, sessionId: session, sessionKey: "agent:main:session:" + session,
  agentId: "main", providerId: "fixture", modelId: "fixture", warn: console.error,
  messages: [{ role: "user", content: prompt, timestamp: 1 }], prompt,
  promptBudget: { contextTokens: budget, reserveTokens: 128, systemPrompt: "Fixture", prompt },
};
const prepared = await prepare(options);
const fallback = await prepare({ ...options, modelId: "fallback" });
assert.equal(fallback.systemPrompt, prepared.systemPrompt);
assert.equal(preturns, 2);
const guardFile = readdirSync(dist).find(name => /^attempt-system-prompt-prepare-.*\.mjs$/.test(name));
async function loadContextGuard() {
  if (guardFile) {
    const guards = await import(new URL(guardFile, dist));
    return Object.values(guards).find(fn => fn.name === "installEmbeddedAttemptContextGuards");
  }
  // The 2026.12.23 SDK bundles the same guard inside the attempt module.
  // Expose it only in this offline test process. Leave the installed files intact.
  const attemptFile = readdirSync(dist).find(name => /^attempt-[\w-]{8}\.mjs$/.test(name));
  assert.ok(attemptFile, "OpenClaw attempt bundle not found");
  const target = new URL(attemptFile + "?styx-probe", dist).href;
  const hook = registerHooks({
    load(url, context, next) {
      const result = next(url, context);
      if (url !== target) return result;
      const source = Buffer.from(result.source).toString("utf8");
      assert.ok(source.includes("function installEmbeddedAttemptContextGuards("));
      return { ...result, source: source + "\nexport { installEmbeddedAttemptContextGuards };\n" };
    },
  });
  try {
    return (await import(target)).installEmbeddedAttemptContextGuards;
  } finally {
    hook.deregister();
  }
}
const install = await loadContextGuard();
let midTurn = 0;
const runner = { state: { tools: [] } };
const hook = install({
  activeContextEngine: {
    ...contextEngine,
    assemble(params) {
      if (params.budget) midTurn++;
      return contextEngine.assemble(params);
    },
  },
  attempt: {
    ...options, onContextEngineTurnCandidate() {}, runId: "fixture",
    model: { id: "fixture", api: "openai-completions", contextWindow: budget, input: ["text"] },
    provider: "fixture", workspaceDir: process.cwd(), contextTokenBudget: budget,
  },
  activeSession: { agent: runner }, sessionManager: {}, computerContextEpoch: {},
  settingsManager: { getBlockImages: () => false, getCompactionReserveTokens: () => 128 },
  getSystemPrompt: () => prepared.systemPrompt, getPromptCache: () => ({}),
  getPrePromptMessageCount: () => 0, effectiveWorkspace: process.cwd(), effectiveFsWorkspaceOnly: true,
});
try {
  const loop = [...options.messages,
    { role: "assistant", content: [{ type: "toolCall", id: "c", name: "inspect", arguments: {} }],
      timestamp: 2, stopReason: "toolUse" },
    { role: "toolResult", toolCallId: "c", toolName: "inspect", isError: false,
      content: [{ type: "text", text: "ok" }], timestamp: 3 }];
  const after = await runner.transformContext(loop);
  assert.equal(after.at(-1).toolCallId, "c");
  assert.equal(midTurn, 1);
  assert.equal(preturns, 2);
} finally {
  hook.remove();
}
const wire = prepared.systemPrompt;
const action = wire.includes("RELEASE shipment") && !wire.includes("HOLD") ? "dispatch" : "wait";
await contextEngine.commitTurn({
  sessionId: session, sessionKey: options.sessionKey, advancementKey: "accepted-next",
  admission: { logicalTurnId: "next", generation: "fixture", entryId: "user",
    effectiveParentId: budget === 1024 ? "delayed" : "review" },
  terminal: { generation: "fixture", entryId: "finished" },
  messages: [...options.messages,
    { role: "assistant", content: [{ type: "toolCall", id: "d", name: action, arguments: {} }] },
    { role: "toolResult", toolCallId: "d", toolName: action, content: [{ type: "text", text: "ok" }] },
    { role: "assistant", content: action }],
});
console.log(JSON.stringify({ wire, commit }));
