import assert from "node:assert/strict";
import { createSleepTool } from "../dist/src/tools/sleep.js";

for (const status of ["sleep_completed", "sleep_failed", "cancelled"]) {
  const target = {};
  const scheduled = [];
  const sent = [];
  const scope = { agent_id: "mapped", session_id: "physical" };
  const system = {
    async captureSessionEventTarget(agent, key) {
      assert.equal(agent, "main");
      assert.equal(key, "agent:main:one");
      return target;
    },
    enqueueSessionEvent(text, options) {
      sent.push({ text, options });
      return { accepted: Promise.resolve({ ok: true }) };
    },
  };
  const client = {
    async requestSleep(body) {
      assert.deepEqual(body, { ...scope, tool_event_id: "call", resume_intent: "next step", reason: "private" });
      return { ticket: "opaque", status: "after_turn" };
    },
    async claimSleepWake(body) {
      assert.deepEqual(body, { ...scope, ticket: "opaque" });
      return { status };
    },
  };
  const params = {
    toolCtx: { agentId: "main", sessionId: "physical", sessionKey: "agent:main:one" },
    logger: {}, client, resolveAgentId: async () => "mapped",
  };
  assert.equal(createSleepTool(params, undefined), null);
  assert.equal(createSleepTool({
    ...params, toolCtx: { ...params.toolCtx, agentId: "other" },
  }, system), null);
  const tool = createSleepTool(params, system);
  const saved = globalThis.setTimeout;
  try {
    globalThis.setTimeout = (fn) => ({ unref: () => scheduled.push(fn) });
    const out = await tool.execute("call", {
      sessionKey: "agent:evil", reason: "private", resume_intent: "next step",
    });
    assert.equal(out.details.status, "after_turn");
    assert.equal(scheduled.length, 1);
    await scheduled[0]();
    assert.equal(sent.length, status === "cancelled" ? 0 : 1);
    if (sent.length) {
      assert.equal(sent[0].text, "Styx: " + status);
      assert.equal(sent[0].options.sessionKey, "agent:main:one");
      assert.equal(sent[0].options.presentation, "internal");
      assert.equal(sent[0].options.expectedTarget, target);
      assert.equal(sent[0].options.idempotencyKey, "styx-sleep:opaque");
    }
  } finally {
    globalThis.setTimeout = saved;
  }
}
