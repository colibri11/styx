import { jsonResult } from "openclaw/plugin-sdk/core";
import type { AnyAgentTool, OpenClawPluginApi } from "openclaw/plugin-sdk/plugin-entry";
import { normalizeIdentifier } from "../identifiers.js";
import { parseAgentIdFromSessionKey } from "../agent-id-shared.js";
import { deriveOpenclawAgentIdFromTool } from "./agent-id.js";
import { styxDisabledResult } from "./errors.js";
import type { StyxToolFactoryParams } from "./factory-types.js";

type System = Pick<OpenClawPluginApi["runtime"]["system"],
  "captureSessionEventTarget" | "enqueueSessionEvent">;
const name = "styx_request_sleep";

export function createSleepTool(
  params: StyxToolFactoryParams, system: System | undefined,
): AnyAgentTool | null {
  const { client, logger, toolCtx, resolveAgentId } = params;
  const agentId = deriveOpenclawAgentIdFromTool(toolCtx);
  const { sessionKey, sessionId } = toolCtx;
  if (!system?.captureSessionEventTarget || !system.enqueueSessionEvent ||
      !agentId || !sessionKey || !sessionId) return null;

  const routeAgent = parseAgentIdFromSessionKey(sessionKey);
  if (routeAgent && routeAgent !== agentId) return null;

  return {
    name, label: "Styx Sleep",
    description: "Voluntarily consolidate memory after this turn, including outside the nightly window. " +
      "Finish the turn after acceptance. Continue on the internal wake event. " +
      "Use only for real unfinished work. Do not immediately repeat on waking.",
    parameters: {
      type: "object", additionalProperties: false, required: ["resume_intent"],
      properties: {
        resume_intent: { type: "string", minLength: 1, maxLength: 500,
          description: "Next unfinished step. No credentials." },
        reason: { type: "string", maxLength: 300 },
      },
    },
    execute: async (call, input) => {
      try {
        const target = await system.captureSessionEventTarget(agentId, sessionKey);
        const owner = await resolveAgentId(agentId);
        if (!owner || !target) return styxDisabledResult(name, "no bound session");
        const { resume_intent, reason } = input as { resume_intent: string; reason?: string };
        const scope = { agent_id: owner, session_id: sessionId };
        const { ticket } = await client.requestSleep({
          ...scope, resume_intent, reason, tool_event_id: normalizeIdentifier(call, 256),
        });
        // The handle belongs to this exact runtime. Never reconstruct a target on reset.
        let disconnectDeadline = Date.now() + 600_000;
        function poll(delay: number) {
          if (Date.now() >= disconnectDeadline) return;
          setTimeout(async () => {
            let status;
            try {
              ({ status } = await client.claimSleepWake({ ...scope, ticket }));
            } catch {
              poll(Math.min(15000, delay * 2));
              return;
            }
            if (status === "waiting") {
              disconnectDeadline = Date.now() + 600_000;
              return poll(1000);
            }
            if (status !== "sleep_completed" && status !== "sleep_failed") return;
            try {
              const receipt = system!.enqueueSessionEvent("Styx: " + status, {
                agentId: agentId!, sessionKey: sessionKey!, expectedTarget: target,
                presentation: "internal", idempotencyKey: "styx-sleep:" + ticket,
              });
              const accepted = await receipt.accepted;
              if (!accepted.ok) logger.warn?.("[styx] sleep wake declined");
            } catch {
              logger.warn?.("[styx] sleep wake handoff unavailable");
            }
          }, delay).unref();
        }
        poll(1000);
        return jsonResult({ status: "after_turn", next: "Finish this turn now. Wait for a Styx wake event." });
      } catch {
        return styxDisabledResult(name, "sleep unavailable for this turn");
      }
    },
  };
}
