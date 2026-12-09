import assert from "node:assert/strict";
import { registerHostModelService } from "../dist/src/host-model.js";

const fetchBefore = globalThis.fetch;
const schema = { type: "object" };
for (const execution of ["direct", "isolated"]) {
  let service;
  let finish;
  let request;
  const submitted = new Promise((resolve) => { finish = resolve; });
  const messages = [
    { role: "system", content: "extract a result" },
    { role: "user", content: "bounded evidence" },
  ];
  try {
    globalThis.fetch = async (url, init) => {
      const body = JSON.parse(init.body);
      assert.equal(body.agent_id, "styx-agent");
      assert.equal(init.headers["X-Styx-Model-Token"], "fake-executor-token");
      assert.equal(init.redirect, "error");
      if (url.endsWith("/claim")) {
        return Response.json({ request: {
          request_id: "job", messages, json_schema: schema, timeout_s: 30,
        } });
      }
      assert.ok(url.endsWith("/complete"));
      service.stop();
      finish(body);
      return Response.json({ accepted: true });
    };
    registerHostModelService({
      daemonUrl: "http://styx.test",
      tokens: { "openclaw-agent": "fake-executor-token" },
      execution,
      async resolveAgentId() { return "styx-agent"; },
      logger: {},
      api: {
        registerService(value) { service = value; },
        runtime: { llm: { async complete(params) {
          request = params;
          return { agentId: "openclaw-agent", text: '{"valid":true}', stopReason: "stop" };
        } } },
      },
    });
    service.start();
    const timer = AbortSignal.timeout(2000);
    const completed = await Promise.race([submitted, new Promise((_, reject) => {
      timer.addEventListener("abort", () => reject(timer.reason), { once: true });
    })]);
    assert.equal(request.agentId, "openclaw-agent");
    assert.equal(request.model, undefined);
    if (execution === "direct") {
      assert.deepEqual(request.messages, messages);
      assert.deepEqual(request.responseFormat.json_schema.schema, schema);
    } else {
      assert.equal(request.execution.mode, "isolated-agent-runtime");
      assert.equal(request.messages.length, 1);
      assert.deepEqual(request.outputSchema, schema);
    }
    assert.deepEqual(completed, {
      agent_id: "styx-agent", request_id: "job", status: "ok", text: '{"valid":true}',
    });
  } finally {
    service?.stop();
    globalThis.fetch = fetchBefore;
  }
}
