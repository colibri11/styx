import type { OpenClawPluginApi } from "openclaw/plugin-sdk/plugin-entry";

import type { StyxLogger } from "./client.js";

type ModelRequest = {
  request_id: string;
  messages: Array<{ role: "system" | "user" | "assistant"; content: string }>;
  json_schema: Record<string, unknown> | null;
  timeout_s: number;
};

export function registerHostModelService(params: {
  api: OpenClawPluginApi;
  daemonUrl: string;
  tokens: Record<string, string>;
  execution?: "direct" | "isolated";
  resolveAgentId: (agentId: string) => Promise<string>;
  logger: StyxLogger;
}): void {
  const { api, tokens, resolveAgentId, logger } = params;
  const baseUrl = params.daemonUrl.replace(/\/+$/, "");
  let stop: AbortController | undefined;

  api.registerService({
    id: "styx-host-model",
    start() {
      const controller = new AbortController();
      stop = controller;
      const startedAgents = new Set<string>();
      for (const [openclawId, token] of Object.entries(tokens)) {
        void run(openclawId, token, startedAgents, controller.signal).catch(() => {
          logger.warn?.("[styx] host model executor stopped");
        });
      }
    },
    stop() {
      stop?.abort();
    },
  });

  async function run(openclawId: string, token: string, started: Set<string>, signal: AbortSignal) {
    let agentId: string | undefined;
    while (!signal.aborted && agentId === undefined) {
      try {
        agentId = await resolveAgentId(openclawId);
      } catch {
        await pause(signal);
      }
    }
    if (signal.aborted || !agentId) return;
    if (started.has(agentId)) {
      logger.warn?.("[styx] host model routes require distinct Styx agent IDs");
      return;
    }
    started.add(agentId);
    let refused = false;
    try {
      while (!signal.aborted) {
        try {
          const claim = await post("claim", { agent_id: agentId }, token, signal);
          if ([401, 403, 404].includes(claim.status)) {
            if (!refused) logger.warn?.("[styx] host model executor was not accepted by the daemon");
            refused = true;
            await pause(signal, 5000);
            continue;
          }
          if (claim.ok) {
            refused = false;
            const { request } = await claim.json() as { request: ModelRequest | null };
            if (request && !signal.aborted) await execute(agentId, openclawId, token, request, signal);
          }
        } catch {
          logger.debug?.("[styx] host model handoff unavailable");
        }
        await pause(signal);
      }
    } finally {
      started.delete(agentId);
    }
  }

  function post(path: string, payload: Record<string, unknown>, token: string, signal: AbortSignal) {
    return fetch(`${baseUrl}/model/host/${path}`, {
      method: "POST",
      body: JSON.stringify(payload),
      headers: { "Content-Type": "application/json", "X-Styx-Model-Token": token },
      signal: AbortSignal.any([signal, AbortSignal.timeout(3000)]),
      redirect: "error",
    });
  }

  async function execute(agentId: string, openclawId: string, token: string,
                         request: ModelRequest, signal: AbortSignal) {
    let status = "retry";
    let text: string | undefined;
    try {
      const common = {
        agentId: openclawId,
        purpose: "styx.memory",
        signal: AbortSignal.any([signal, AbortSignal.timeout(Math.max(100, request.timeout_s * 1000 - 1000))]),
      };
      const schema = request.json_schema;
      const result = params.execution === "isolated"
        ? await api.runtime.llm.complete({
          ...common,
          systemPrompt: request.messages.filter(({ role }) => role === "system")
            .map(({ content }) => content).join("\n\n"),
          messages: [{ role: "user", content: [
            ...request.messages.filter(({ role }) => role !== "system").map(({ content }) => content),
            schema ? `Return JSON matching this schema: ${JSON.stringify(schema)}` : "Return one JSON value.",
          ].join("\n\n") }],
          outputSchema: schema ?? undefined,
          execution: { mode: "isolated-agent-runtime" },
        })
        : await api.runtime.llm.complete({
          ...common, messages: request.messages,
          responseFormat: schema === null ? { type: "json_object" } : {
            type: "json_schema", json_schema: { name: "styx_result", schema },
          },
        });
      if (result.agentId !== openclawId) {
        logger.warn?.("[styx] host model returned a different agent scope");
      } else if (result.stopReason === "length" || result.stopReason === "toolUse") {
        status = "invalid";
      } else if (result.stopReason !== "error" && result.stopReason !== "aborted") {
        status = typeof result.text === "string" && result.text.length <= 131072 ? "ok" : "invalid";
        if (status === "ok") text = result.text;
      }
    } catch {
      logger.debug?.("[styx] OpenClaw model call for Styx failed");
    }
    if (!signal.aborted) {
      await post("complete", { agent_id: agentId, request_id: request.request_id, status, text }, token, signal);
    }
  }
}

function pause(signal: AbortSignal, delay = 1000): Promise<void> {
  if (signal.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const timer = setTimeout(finish, delay);
    function finish() {
      clearTimeout(timer);
      signal.removeEventListener("abort", finish);
      resolve();
    }
    signal.addEventListener("abort", finish, { once: true });
  });
}
