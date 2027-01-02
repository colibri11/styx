// HTTP клиент к styx-core daemon.
//
// Тонкий fetch-wrapper. Каждый запрос идёт с per-call таймаутом через
// AbortController; если httpToken задан — добавляется
// `Authorization: Bearer <token>` (auth.py в core).
//
// Phase B методы: agentInitialize, contextBootstrap, contextIngest,
// contextIngestBatch, contextDispose. Phase C добавил contextAssemble,
// contextCompact, contextAfterTurn. Phase D расширил поверхность под
// 16 LLM tools (memory_store, recall, search_archive, reinterpret,
// ingest_experience, dialogue_*, relations/graph/link, analytics,
// explain.{decompose,lifetime,topK}, confirm_usage).
//
// Типы 1:1 матчат Pydantic models в
// packages/styx-core/src/styx/http/models.py.

import { createHmac } from "node:crypto";

export type StyxLogger = {
  debug?: (msg: string, ...args: unknown[]) => void;
  info?: (msg: string, ...args: unknown[]) => void;
  warn?: (msg: string, ...args: unknown[]) => void;
  error?: (msg: string, ...args: unknown[]) => void;
};

/**
 * Форматирует ошибку в одну строку. Источник проблемы: OpenClaw
 * `createPluginLogger` принимает только первый строковый аргумент,
 * любой второй (Error, payload) теряется → в Phase E это привело к
 * silent fail ContextEngine.ingest. Все вызовы logger.{warn,error,...}
 * в plugin code обязаны быть одноаргументными; err склеиваем сюда.
 *
 * Для Error предпочитаем `stack` (даёт причину + место), для прочего
 * — `String(err)`. Безопасно для unknown unions с try/catch.
 */
export function fmtErr(err: unknown): string {
  if (err instanceof Error) {
    return err.stack ?? `${err.name}: ${err.message}`;
  }
  return String(err);
}

export type StyxClientOptions = {
  baseUrl: string;
  httpToken?: string;
  /** Separate deny-by-default principal credential for `/social/*`. */
  socialToken?: string;
  timeoutMs?: number;
  logger?: StyxLogger;
  fetchImpl?: typeof fetch;
};

export type StyxRequestOptions = {
  signal?: AbortSignal;
  timeoutMs?: number;
};

export type StyxMessage = {
  role: string;
  content?: string;
  // OpenClaw присылает дополнительные поля (tool_calls, name, ts...) —
  // core в Phase B игнорирует их (model_config extra=ignore).
};

// ── agent lifecycle ──────────────────────────────────────────────────────

export type AgentInitializeRequest = {
  agent_id: string;
  session_id?: string | null;
  agent_identity?: string | null;
  platform?: string | null;
  model?: string | null;
};

export type AgentInitializeResponse = {
  agent_id: string;
  tools: Array<{ name: string; description: string; parameters: unknown }>;
};

// ── context lifecycle ────────────────────────────────────────────────────

export type ContextBootstrapRequest = {
  agent_id: string;
  session_id?: string | null;
  parent_session_id?: string | null;
};

export type ContextBootstrapResponse = {
  ok: boolean;
  initialized: boolean;
};

export type ContextIngestRequest = {
  agent_id: string;
  session_id?: string | null;
  message: StyxMessage;
  is_heartbeat?: boolean;
};

export type ContextIngestResponse = {
  ok: boolean;
  ingested: boolean;
  memory_id: string | null;
};

export type ContextIngestBatchRequest = {
  agent_id: string;
  session_id?: string | null;
  messages: StyxMessage[];
  idempotency_key?: string | null;
};

export type ContextIngestBatchResponse = {
  ok: boolean;
  ingested_count: number;
};

export type ContextDisposeRequest = {
  agent_id?: string | null;
  session_id?: string | null;
};

export type ContextDisposeResponse = {
  ok: boolean;
};

export type ContextAssembleRequest = {
  agent_id: string;
  session_id?: string | null;
  messages: Array<Record<string, unknown>>;
  token_budget?: number | null;
  available_tools?: string[] | null;
  citations_mode?: string | null;
  model?: string | null;
  prompt?: string | null;
};

export type ContextAssembleResponse = {
  messages: Array<Record<string, unknown>>;
  estimated_tokens: number;
  system_prompt_addition?: string | null;
  prompt_authority?: "assembled" | "preassembly_may_overflow" | null;
};

export type ContextCompactRequest = {
  agent_id: string;
  session_id?: string | null;
  force?: boolean;
};

export type ContextCompactResponse = {
  ok: boolean;
  compacted: boolean;
  reason?: string | null;
  session_id?: string | null;
  session_file?: string | null;
};

export type ContextAfterTurnRequest = {
  agent_id: string;
  session_id?: string | null;
  messages: Array<Record<string, unknown>>;
};

export type ContextAfterTurnResponse = {
  ok: boolean;
};

export type AffectObserveTurnRequest = {
  agent_id: string;
  idempotency_key: string;
  turn_id: string;
  session_id?: string | null;
  user_message: string;
  assistant_response: string;
  conversation_history: Array<{
    role: "system" | "user" | "assistant";
    content: string;
    name?: string | null;
  }>;
  tool_events: Array<{
    kind: "call" | "result";
    tool_call_id: string;
    name: string;
    content: string;
  }>;
  model?: string | null;
  platform?: string | null;
};

export type AffectObserveTurnResponse = {
  accepted: boolean;
  duplicate: boolean;
  reason?: string | null;
};

export type CognitionPreturnRequest = {
  agent_id: string;
  require_fresh?: boolean;
  host_key?: string | null;
  parent_host_key?: string | null;
  session_id?: string | null;
  messages: Array<{
    role: "system" | "user" | "assistant" | "tool";
    content: string;
    name?: string | null;
    tool_call_id?: string | null;
  }>;
  query?: string | null;
  token_budget?: number | null;
  model?: string | null;
  platform?: string | null;
  planned_execution_provenance?: ExecutionProvenance | null;
  extra?: Record<string, string | Record<string, unknown>>;
};

export type SyncTurnRequest = {
  agent_id: string;
  session_id?: string | null;
  user_content?: string;
  assistant_content?: string;
  tool_calls?: Array<Record<string, unknown>> | null;
  idempotency_key?: string | null;
};

export type SyncTurnResponse = {
  memory_ids: string[];
  recall_event_ids: string[];
};

/** Coordinates refer to one-based semantic_roots rows in the same carrier. */
export type WillContinuation = {
  status: "insufficient" | "withheld" | "directed" | "sustained" | "undirected" | "competing";
  basis: "semantic_roots_1_based";
  tension_roots: number[];
  branches: Array<{
    basis: "line" | "recent" | "sustained" | "undirected";
    points: number;
    strength: number;
    speed: number;
    confidence?: number;
    magnitude?: number;
    inertia?: number;
    transferred?: boolean;
    omitted: number;
    coordinates: Array<{ root: number; direction?: number; now: number; velocity: number; next: number; then: number }>;
  }>;
};

export type CognitionPreturnResponse = {
  messages: Array<Record<string, unknown>>;
  line_version: number;
  snapshot_token: string;
  will_projection: {
    continuation?: WillContinuation | null;
    formed: boolean;
    technical_projection: true;
    line_version: number;
    source_count: number;
    source_hash: string;
    supports: Array<Record<string, unknown>>;
    computation_version: string;
    projection_status: "empty" | "provisional" | "ready" | "stale" | "degraded";
    projection_available: boolean;
    covered_line_version: number;
    coverage_count: number;
    coverage_hash: string;
    causal_root_hash: string;
    causal_root_version: number;
    causal_frontier: string[];
    root_coverage_hash: string;
    root_count: number;
    covered_node_count: number;
    carrier_text: string;
    carrier_version: string | null;
    pending_reduction_count: number;
    reduction_failure_count: number;
    technical_strength: number;
    coherence: number | null;
    diagnostics: Record<string, unknown>;
  };
  affect?: Record<string, unknown> | null;
  reconstruction: {
    traces: Array<Record<string, unknown>>;
    query_used: boolean;
    embed_available: boolean;
  };
  observations: Array<Record<string, unknown>>;
  pending_consequences: Array<Record<string, unknown>>;
  observation_queue: Record<string, unknown>;
  continuity_freshness: Record<string, unknown>;
  system_prompt_addition?: string | null;
};

export type CognitionObserveRequest = {
  agent_id: string;
  source_id: string;
  source_stream: string;
  source_sequence: number;
  observation_key: string;
  difference_kind:
    | "state_change"
    | "delivery_receipt"
    | "action_result"
    | "action_error"
    | "external_signal";
  content: string;
  salience: number;
  confidence: number;
  reducer_name: string;
  reducer_version: string;
  action_ref?: {
    host_key: string;
    agent_id?: string | null;
    action_ordinal?: number | null;
    action_event_id?: string | null;
  } | null;
  source_observed_at?: string | null;
  metadata?: Record<string, unknown>;
};

export type CognitionObserveResponse = {
  observation_id: string;
  duplicate: boolean;
  payload_hash: string;
  correlation_status: "uncorrelated" | "pending" | "resolved" | "conflict";
  action_act_id: string | null;
  late: boolean;
  pending_count: number;
  created_at: string;
  ready_generation?: number | null;
};

export type ExecutionProvenance = {
  schema_version: 1;
  provider_family: "ollama" | "openai" | "anthropic" | "openai_compatible" | "other";
  runtime_family: "ollama" | "sglang" | "vllm" | "cloud" | "unknown";
  model_id: string;
  model_revision: string | null;
  endpoint_id: string;
  adapter: string;
  adapter_version: string | null;
  protocol: "chat_completions" | "responses" | "messages" | "generate" | "native" | "unknown";
  sampling_hash: string | null;
  toolset_hash: string | null;
};

export type CognitionReadyClaimRequest = {
  agent_id: string;
  consumer_id: string;
  after_generation?: number;
  limit?: number;
  wait_ms?: number;
};

export type CognitionReadyClaimResponse = {
  claim_token: string | null;
  lease_expires_at: string | null;
  events: Array<{
    event_id: string;
    ready_generation: number;
    reason: "observation_available" | "observation_redeliverable" | "operator_signal";
    source_generation: number;
    observation_high_water: number | null;
    pending_count: number;
    created_at: string;
    redelivery_count: number;
  }>;
};

export type CognitionReadyResolveRequest = {
  agent_id: string;
  consumer_id: string;
  claim_token: string;
  outcome: "presented" | "deferred" | "discarded";
  snapshot_token?: string | null;
  policy_reason?: string | null;
};

export type CognitionReadyResolveResponse = {
  resolved_count: number;
  outcome: "presented" | "deferred" | "discarded";
  redelivered: boolean;
};

export type CognitionReadySignalRequest = {
  agent_id: string;
  signal_generation: number;
};

export type CognitionReadySignalResponse = {
  event_id: string;
  ready_generation: number;
  duplicate: boolean;
};

export type CognitionToolEvent = {
  kind: "call" | "result" | "error";
  tool_event_id: string;
  name: string;
  content: string;
  metadata: Record<string, string>;
};

export type CognitionCommitRequest = {
  agent_id: string;
  host_key: string;
  parent_host_key?: string | null;
  session_id?: string | null;
  snapshot_token?: string | null;
  snapshot_policy?: "explicit" | "latest_session";
  parent_policy?: "explicit" | "latest_session";
  status: "completed" | "failed";
  user_message: string;
  assistant_response: string;
  conversation_history: Array<Record<string, unknown>>;
  tool_events: CognitionToolEvent[];
  consequences: Array<{
    kind: string;
    content: string;
    incorporate: boolean;
    line_eligible?: boolean;
    memory_kind?: "fact" | "episode" | "decision" | "concept" | "note";
    metadata: Record<string, string>;
  }>;
  model?: string | null;
  platform?: string | null;
  execution_provenance?: ExecutionProvenance | null;
  extra?: Record<string, string | null>;
};

export type CognitionCommitResponse = {
  act_id: string;
  duplicate: boolean;
  committed: boolean;
  line_version: number;
  consumed_observations: number;
  /** @deprecated Mixed-version compatibility alias. */
  acknowledged_consequences: number;
  consequence_ids: string[];
  memory_ids: string[];
  reduction_id: string;
  reduction_status:
    | "pending"
    | "running"
    | "applied"
    | "no_residue"
    | "retryable"
    | "terminal_failure";
  reduction_task_id: string | null;
};

// ── memory_store (волна 17) ──────────────────────────────────────────────

export type MemoryStoreRequest = {
  agent_id: string;
  content: string;
  kind?: string;
  kind_src?: string;
  session_id?: string | null;
  metadata?: Record<string, unknown>;
  importance_provisional?: number | null;
};

export type MemoryStoreResponse = {
  action: string;
  memory_id?: string | null;
  existing_id?: string | null;
  similarity?: number | null;
  routed: boolean;
  document_id?: string | null;
  chunks_count?: number | null;
};

// ── recall (волна 7) ─────────────────────────────────────────────────────

export type RecallRequest = {
  agent_id: string;
  query: string;
  limit?: number | null;
  min_score?: number | null;
  session_id?: string | null;
};

export type RecallMemory = {
  id: string;
  content: string;
  score: number;
  role: string;
  created_at?: string | null;
  affective_provenance?: {
    state_id?: number | null;
    context_at?: string | null;
    vad: { valence: number; arousal: number; dominance: number };
    confidence?: number | null;
    causal_refs: Array<{
      evidence_id?: number | null;
      source_ref?: string | null;
      cause_class: string;
      cause_subject: string;
      status_at_capture: string;
      current_status?: string | null;
      current_active?: boolean | null;
      intensity?: number | null;
      confidence?: number | null;
      observed_at?: string | null;
      lease_expires_at?: string | null;
    }>;
  } | null;
};

export type RecallResponse = {
  memories: RecallMemory[];
  queried_count: number;
  internal_duplicates_removed: number;
  elapsed_ms: number;
  // Волна 30: pre-rendered обёрнутая строка с маркером
  // `<styx-recall>...</styx-recall>` если caller установил
  // `?wrap_for_llm=1` или `X-Wrap-For-LLM: 1`. Plugin клиент
  // устанавливает header автоматически для всех LLM-facing routes
  // (см. createStyxClient ниже).
  llm_text?: string | null;
};

// ── search_archive (волна 20) ────────────────────────────────────────────

export type SearchArchiveRequest = {
  agent_id: string;
  query: string;
  scope?: string;
  limit?: number | null;
  date_from?: string | null;
  date_to?: string | null;
  snapshot_cycle_start?: string | null;
};

export type SearchArchiveResult = {
  scope: string;
  text: string;
  snippet: string;
  score: number;
  document_id?: string | null;
  chunk_position?: number | null;
  chunk_positions?: number[] | null;
  char_start?: number | null;
  char_end?: number | null;
  memory_id?: string | null;
  role?: string | null;
  created_at?: string | null;
};

export type SearchArchiveResponse = {
  results: SearchArchiveResult[];
  total_matched: number;
  llm_text?: string | null;
};

// ── reinterpret (волна 22) ───────────────────────────────────────────────

export type ReinterpretRequest = {
  agent_id: string;
  memory_id: string;
  new_understanding_text: string;
  weight?: number | null;
};

export type ReinterpretResponse = {
  status: string;
  memory_id?: string | null;
  task_id?: string | null;
  application_id?: number | null;
  message?: string | null;
  next_available_at?: string | null;
  last_reinterpreted_at?: string | null;
  pending_application_id?: number | null;
};

// ── ingest_experience (волна 23) ─────────────────────────────────────────

export type IngestExperienceRequest = {
  agent_id: string;
  content: string;
  kind?: string;
  kind_src?: string;
  metadata?: Record<string, unknown>;
  importance_provisional?: number | null;
  content_hash?: string | null;
  pipeline_id?: string | null;
  pipeline_version?: string | null;
  content_ref?: Record<string, unknown> | null;
};

export type IngestExperienceResponse = {
  memory_id: string;
  deduplicated: boolean;
  content_hash?: string | null;
};

// ── ingest_document (волна 28) ───────────────────────────────────────────

export type IngestDocumentRequest = {
  agent_id: string;
  path: string;
  source_ref?: string | null;
  visibility?: string | null;
  metadata?: Record<string, unknown>;
  content_hash?: string | null;
};

export type IngestDocumentResponse = {
  document_id: string;
  deduplicated: boolean;
  chunks_count: number;
  mime_type: string;
  original_name: string;
  size_bytes: number;
  char_count: number;
  content_hash: string;
};

// ── dialogue tools (волна 24) ────────────────────────────────────────────

export type DialogueSaveRequest = {
  agent_id: string;
  role: "user" | "assistant";
  content: string;
  session_id?: string | null;
  metadata?: Record<string, unknown>;
};

export type DialogueSaveResponse = {
  memory_id: string;
  llm_text?: string | null;
};

export type DialogueSearchRequest = {
  agent_id: string;
  query: string;
  session_id?: string | null;
  after?: string | null;
  before?: string | null;
  semantic_only?: boolean;
  // Optional: пропуск (undefined) → server использует Pydantic default.
  // Не отправлять `null` — Pydantic field `int` не принимает None.
  limit?: number;
};

export type DialogueSearchHit = {
  memory_id: string;
  role: string;
  content: string;
  score: number;
  created_at: string;
  session_id?: string | null;
};

export type DialogueSearchResponse = {
  results: DialogueSearchHit[];
  llm_text?: string | null;
};

export type DialogueRecentRequest = {
  agent_id: string;
  session_id?: string | null;
  before?: string | null;
  // Optional: пропуск (undefined) → server использует Pydantic default.
  // Не отправлять `null` — Pydantic field `int` не принимает None.
  limit?: number;
};

export type DialogueRecentRow = {
  memory_id: string;
  role: string;
  content: string;
  created_at: string;
  session_id?: string | null;
};

export type DialogueRecentResponse = {
  rows: DialogueRecentRow[];
  llm_text?: string | null;
};

export type DialogueSessionsRequest = {
  agent_id: string;
  limit?: number;
};

export type DialogueSessionInfo = {
  session_id: string;
  message_count: number;
  first_message_at: string;
  last_message_at: string;
};

export type DialogueSessionsResponse = {
  sessions: DialogueSessionInfo[];
  llm_text?: string | null;
};

export type DialoguePrepareSummaryRequest = {
  agent_id: string;
  session_id: string;
  limit?: number;
};

export type DialoguePrepareSummaryResponse = {
  session_id: string;
  message_count: number;
  first_message_at?: string | null;
  last_message_at?: string | null;
  transcript: string;
  llm_text?: string | null;
};

// ── relations / graph / link (волна 21) ──────────────────────────────────

export type RelationsQueryRequest = {
  agent_id: string;
  source_type?: string | null;
  source_id?: string | null;
  target_type?: string | null;
  target_id?: string | null;
  relation?: string | null;
  limit?: number;
};

export type RelationRow = {
  id: string;
  source_type: string;
  source_id: string;
  target_type: string;
  target_id: string;
  relation: string;
  weight: number;
  metadata: Record<string, unknown>;
  created_at?: string | null;
};

export type RelationsQueryResponse = {
  rows: RelationRow[];
  llm_text?: string | null;
};

export type GraphTraverseRequest = {
  agent_id: string;
  entity_id: string;
  entity_type?: string | null;
  depth?: number;
  relation_filter?: string | null;
  limit?: number;
};

export type GraphNode = {
  id: string;
  type: string;
  relation: string;
  direction: string;
  depth: number;
  weight: number;
  content_preview: string;
};

export type GraphTraverseResponse = {
  root?: GraphNode | null;
  nodes: GraphNode[];
  llm_text?: string | null;
};

export type LinkRequest = {
  agent_id: string;
  source_type: string;
  source_id: string;
  target_type: string;
  target_id: string;
  relation: string;
  weight?: number;
  metadata?: Record<string, unknown>;
};

export type LinkResponse = {
  created: boolean;
};

// ── analytics / explain / confirm_usage (волна 25) ───────────────────────

export type AnalyticsResponse = {
  agents: Array<Record<string, unknown>>;
  global: Record<string, unknown>;
  pending_indexing: Record<string, unknown>;
};

export type ExplainDecomposeRequest = {
  agent_id: string;
  memory_id: string;
  query: string;
  top_k_limit?: number;
  min_score?: number | null;
};

export type ExplainDecomposeResponse = {
  mode: "decompose";
  memory_id: string;
  kind: string;
  query: string;
  final_score: number;
  rank_in_result_set?: number | null;
  top_k_limit: number;
  would_be_returned: boolean;
  return_reason?: "top_k" | "top_k_with_min_score" | null;
  not_returned_because?: Record<string, unknown> | null;
  factors: Record<string, unknown>;
  computed_at: string;
  llm_text?: string | null;
};

export type ExplainLifetimeRequest = {
  agent_id: string;
  memory_id: string;
  include_recall_history?: boolean;
  recall_history_limit?: number;
  prune_min_relevance?: number | null;
};

export type ExplainLifetimeResponse = {
  mode: "lifetime";
  memory_id: string;
  content_preview: string;
  kind: string;
  agent_id: string;
  visibility: string;
  created_at: string;
  updated_at: string;
  age_days: number;
  importance: Record<string, unknown>;
  lifecycle: Record<string, unknown>;
  access: Record<string, unknown>;
  relevance: Record<string, unknown>;
  usefulness: Record<string, unknown>;
  decay: Record<string, unknown>;
  recall_history?: Array<Record<string, unknown>> | null;
  co_retrieval_links: Array<Record<string, unknown>>;
  computed_at: string;
  llm_text?: string | null;
};

export type ExplainTopKRequest = {
  agent_id: string;
  query: string;
  limit?: number;
  kinds?: string[] | null;
  after?: string | null;
  before?: string | null;
  min_score?: number | null;
  include_factors?: boolean;
};

export type ExplainTopKResponse = {
  mode: "top_k";
  query: string;
  limit: number;
  total_candidates_considered: number;
  items: Array<Record<string, unknown>>;
  computed_at: string;
  llm_text?: string | null;
};

export type ConfirmUsageRequest = {
  agent_id: string;
  memory_ids: string[];
};

export type ConfirmUsageResponse = {
  updated: number;
  requested: number;
  missing: string[];
};

// ── scoped social evidence (wave 42) ────────────────────────────────────
//
// These are explicit host operations.  The client never derives an
// attestation from dialogue, model output, actor kind, or an encounter, and
// exposes no global person/consciousness classification.

export type SocialActorKind =
  | "local_agent"
  | "external_agent"
  | "human"
  | "collective"
  | "unknown";
export type SocialVerdict = "positive" | "negative" | "undetermined";
export type SocialAttestationKind = "direct" | "self" | "revocation" | "reported";
export type SocialTrustLevel = "verified" | "unverified";
export type SocialProjectionStatus =
  | "mutual_positive"
  | "mutual_denied"
  | "unilateral"
  | "undetermined"
  | "scope_dissolved";

export type SocialActorRequest = {
  agent_id: string;
  identity_namespace: string;
  actor_key: string;
  actor_kind: SocialActorKind;
  private_label?: string | null;
  identity_evidence_hash: string;
  attestation_principal_id?: string | null;
};

export type SocialActorResponse = {
  actor_id: string;
  duplicate: boolean;
  status: "active" | "merged" | "retired";
};

export type SocialScopeRequest = {
  agent_id: string;
  scope_key: string;
  protocol_id: string;
  protocol_version: string;
  policy_hash: string;
};

export type SocialScopeResponse = {
  scope_id: string;
  duplicate: boolean;
  status: "active" | "dissolved";
};

export type SocialEncounterRequest = {
  agent_id: string;
  encounter_key: string;
  scope_id: string;
  observer_actor_id: string;
  encountered_actor_id: string;
  direction: "inbound" | "outbound" | "bidirectional";
  channel_kind: string;
  source_act_id?: string | null;
  source_observation_id?: string | null;
  summary?: string | null;
  evidence_hash: string;
  confidence: number;
};

export type SocialEncounterResponse = {
  encounter_id: string;
  duplicate: boolean;
};

export type SocialAttestationRequest = {
  agent_id: string;
  scope_id: string;
  issuer_actor_id: string;
  subject_actor_id: string;
  attestation_key: string;
  attestation_kind?: SocialAttestationKind;
  verdict: SocialVerdict;
  protocol_id: string;
  protocol_version: string;
  source_act_id: string;
  source_action_ordinal?: number | null;
  evidence_refs?: Array<Record<string, unknown>>;
  trust_level: SocialTrustLevel;
  signature_metadata?: Record<string, unknown>;
  /** Direct-create route accepts only absent/null; use socialRevise for a revision. */
  supersedes_attestation_id?: null;
};

export type SocialAttestationRevisionRequest = Omit<
  SocialAttestationRequest,
  "supersedes_attestation_id"
> & {
  supersedes_attestation_id: string;
};

export type SocialAttestationResponse = {
  attestation_id: string;
  duplicate: boolean;
  projection_version: number;
  projection_status: SocialProjectionStatus;
};

export type SocialScopeDissolveRequest = {
  agent_id: string;
  scope_id: string;
};

export type SocialScopeDissolveResponse = {
  scope_id: string;
  duplicate: boolean;
  status: "dissolved";
};

export type SocialGrantRequest = {
  agent_id: string;
  grant_key: string;
  scope_id: string;
  grantee_principal_id: string;
  capability: "social:read" | "social:encounter";
  evidence_class: "actor" | "encounter" | "attestation" | "projection";
  evidence_id?: string | null;
  actor_a_id?: string | null;
  actor_b_id?: string | null;
  expires_at?: string | null;
};

export type SocialGrantResponse = {
  grant_id: string;
  duplicate: boolean;
};

export type SocialGrantRevokeRequest = {
  agent_id: string;
  revocation_key: string;
  grant_id: string;
};

export type SocialGrantRevokeResponse = {
  grant_id: string;
  duplicate: boolean;
  revoked: true;
};

export type SocialQueryRequest = {
  agent_id: string;
  scope_id: string;
  actor_a_id: string;
  actor_b_id: string;
};

export type SocialQueryResponse = {
  scope_id: string;
  actor_low_id: string;
  actor_high_id: string;
  projection_version: number;
  status: SocialProjectionStatus;
  policy_hash: string | null;
  computed_at: string | null;
};

export type SocialExplainRequest = {
  agent_id: string;
  scope_id: string;
};

export type SocialExplainResponse = {
  scope: {
    id: string;
    protocol_id: string;
    protocol_version: string;
    policy_hash: string;
    status: "active" | "dissolved";
    created_at: string;
    dissolved_at: string | null;
  };
  counts: {
    actors: number;
    encounters: number;
    attestations: number;
    projections: number;
    deliveries: number;
  };
  projections: Array<{
    actor_low_id: string;
    actor_high_id: string;
    projection_version: number;
    status: SocialProjectionStatus;
    policy_hash: string;
    computed_at: string;
  }>;
};

export type SocialDeliverRequest = {
  agent_id: string;
  delivery_key: string;
  scope_id: string;
  evidence_class: "attestation" | "encounter";
  evidence_id: string;
  receiving_agent_id: string;
};

export type SocialDeliverResponse = {
  delivery_id: string;
  observation_id: string;
  duplicate: boolean;
};

// ── error / client ───────────────────────────────────────────────────────

export class StyxHttpError extends Error {
  readonly status: number;
  readonly responseText: string;

  constructor(status: number, message: string, responseText: string) {
    super(`styx http ${status}: ${message}`);
    this.name = "StyxHttpError";
    this.status = status;
    this.responseText = responseText;
  }
}

export type StyxClient = {
  requestSleep: (body: {
    agent_id: string; session_id: string; resume_intent: string; tool_event_id: string; reason?: string;
  }) => Promise<{ ticket: string; status: "after_turn" }>;
  claimSleepWake: (body: {
    agent_id: string; session_id: string; ticket: string;
  }) => Promise<{ status: "waiting" | "cancelled" | "sleep_completed" | "sleep_failed" }>;
  // agent lifecycle
  agentInitialize: (
    body: AgentInitializeRequest,
  ) => Promise<AgentInitializeResponse>;
  // context lifecycle (Phase B/C)
  contextBootstrap: (
    body: ContextBootstrapRequest,
    options?: StyxRequestOptions,
  ) => Promise<ContextBootstrapResponse>;
  contextIngest: (
    body: ContextIngestRequest,
  ) => Promise<ContextIngestResponse>;
  contextIngestBatch: (
    body: ContextIngestBatchRequest,
    options?: StyxRequestOptions,
  ) => Promise<ContextIngestBatchResponse>;
  contextDispose: (
    body: ContextDisposeRequest,
  ) => Promise<ContextDisposeResponse>;
  contextAssemble: (
    body: ContextAssembleRequest,
  ) => Promise<ContextAssembleResponse>;
  contextCompact: (
    body: ContextCompactRequest,
  ) => Promise<ContextCompactResponse>;
  contextAfterTurn: (
    body: ContextAfterTurnRequest,
  ) => Promise<ContextAfterTurnResponse>;
  affectObserveTurn: (
    body: AffectObserveTurnRequest,
    options?: StyxRequestOptions,
  ) => Promise<AffectObserveTurnResponse>;
  cognitionPreturn: (
    body: CognitionPreturnRequest,
    options?: StyxRequestOptions,
  ) => Promise<CognitionPreturnResponse>;
  cognitionObserve: (
    body: CognitionObserveRequest,
    options?: StyxRequestOptions,
  ) => Promise<CognitionObserveResponse>;
  cognitionCommit: (
    body: CognitionCommitRequest,
    options?: StyxRequestOptions,
  ) => Promise<CognitionCommitResponse>;
  cognitionReadyClaim: (
    body: CognitionReadyClaimRequest,
    options?: StyxRequestOptions,
  ) => Promise<CognitionReadyClaimResponse>;
  cognitionReadyResolve: (
    body: CognitionReadyResolveRequest,
    options?: StyxRequestOptions,
  ) => Promise<CognitionReadyResolveResponse>;
  cognitionReadySignal: (
    body: CognitionReadySignalRequest,
    options?: StyxRequestOptions,
  ) => Promise<CognitionReadySignalResponse>;
  syncTurn: (
    body: SyncTurnRequest,
    options?: StyxRequestOptions,
  ) => Promise<SyncTurnResponse>;
  // tools (Phase D)
  memoryStore: (body: MemoryStoreRequest) => Promise<MemoryStoreResponse>;
  recall: (body: RecallRequest) => Promise<RecallResponse>;
  searchArchive: (
    body: SearchArchiveRequest,
  ) => Promise<SearchArchiveResponse>;
  reinterpret: (body: ReinterpretRequest) => Promise<ReinterpretResponse>;
  ingestExperience: (
    body: IngestExperienceRequest,
  ) => Promise<IngestExperienceResponse>;
  ingestDocument: (
    body: IngestDocumentRequest,
    options?: StyxRequestOptions,
  ) => Promise<IngestDocumentResponse>;
  dialogueSave: (body: DialogueSaveRequest) => Promise<DialogueSaveResponse>;
  dialogueSearch: (
    body: DialogueSearchRequest,
  ) => Promise<DialogueSearchResponse>;
  dialogueRecent: (
    body: DialogueRecentRequest,
  ) => Promise<DialogueRecentResponse>;
  dialogueSessions: (
    body: DialogueSessionsRequest,
  ) => Promise<DialogueSessionsResponse>;
  dialoguePrepareSummary: (
    body: DialoguePrepareSummaryRequest,
  ) => Promise<DialoguePrepareSummaryResponse>;
  relationsQuery: (
    body: RelationsQueryRequest,
  ) => Promise<RelationsQueryResponse>;
  graphTraverse: (
    body: GraphTraverseRequest,
  ) => Promise<GraphTraverseResponse>;
  link: (body: LinkRequest) => Promise<LinkResponse>;
  analytics: (params: { agent_id: string }) => Promise<AnalyticsResponse>;
  explainDecompose: (
    body: ExplainDecomposeRequest,
  ) => Promise<ExplainDecomposeResponse>;
  explainLifetime: (
    body: ExplainLifetimeRequest,
  ) => Promise<ExplainLifetimeResponse>;
  explainTopK: (body: ExplainTopKRequest) => Promise<ExplainTopKResponse>;
  confirmUsage: (
    body: ConfirmUsageRequest,
  ) => Promise<ConfirmUsageResponse>;
  // Explicit scoped-social operations.  None are called by context lifecycle
  // hooks or inferred from model/dialogue content.
  socialActor: (
    body: SocialActorRequest,
    options?: StyxRequestOptions,
  ) => Promise<SocialActorResponse>;
  socialScope: (
    body: SocialScopeRequest,
    options?: StyxRequestOptions,
  ) => Promise<SocialScopeResponse>;
  socialEncounter: (
    body: SocialEncounterRequest,
    options?: StyxRequestOptions,
  ) => Promise<SocialEncounterResponse>;
  socialAttestation: (
    body: SocialAttestationRequest,
    options?: StyxRequestOptions,
  ) => Promise<SocialAttestationResponse>;
  socialRevise: (
    body: SocialAttestationRevisionRequest,
    options?: StyxRequestOptions,
  ) => Promise<SocialAttestationResponse>;
  socialDissolve: (
    body: SocialScopeDissolveRequest,
    options?: StyxRequestOptions,
  ) => Promise<SocialScopeDissolveResponse>;
  socialGrant: (
    body: SocialGrantRequest,
    options?: StyxRequestOptions,
  ) => Promise<SocialGrantResponse>;
  socialGrantRevoke: (
    body: SocialGrantRevokeRequest,
    options?: StyxRequestOptions,
  ) => Promise<SocialGrantRevokeResponse>;
  socialQuery: (
    body: SocialQueryRequest,
    options?: StyxRequestOptions,
  ) => Promise<SocialQueryResponse>;
  socialExplain: (
    body: SocialExplainRequest,
    options?: StyxRequestOptions,
  ) => Promise<SocialExplainResponse>;
  socialDeliver: (
    body: SocialDeliverRequest,
    options?: StyxRequestOptions,
  ) => Promise<SocialDeliverResponse>;
};

// Волна 30: paths которые core маршрутизирует под opt-in LLM wrap
// (см. http/_wrap.py). Plugin клиент устанавливает
// `X-Wrap-For-LLM: 1` для них автоматически — все эти tools
// возвращают результаты, попадающие напрямую в LLM input. Остальные
// endpoint'ы (lifecycle, observability, write-only) идут raw.
const LLM_FACING_PATHS: ReadonlySet<string> = new Set([
  "/recall",
  "/search_archive",
  "/dialogue/save",
  "/dialogue/search",
  "/dialogue/recent",
  "/dialogue/sessions",
  "/dialogue/prepare_summary",
  "/relations/query",
  "/graph/traverse",
  "/explain/decompose",
  "/explain/lifetime",
  "/explain/topK",
]);

export function createStyxClient(options: StyxClientOptions): StyxClient {
  const baseUrl = options.baseUrl.replace(/\/+$/, "");
  const timeoutMs = options.timeoutMs ?? 30_000;
  const fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);

  function buildHeaders(path: string): Record<string, string> {
    const headers: Record<string, string> = {
      "content-type": "application/json",
    };
    if (options.httpToken) {
      headers["authorization"] = `Bearer ${options.httpToken}`;
    }
    // The ordinary daemon bearer does not authorize social operations.  Keep
    // the principal token on the social route family only, so it can never be
    // leaked to memory/context endpoints or their logs.
    if (options.socialToken && path.startsWith("/social/")) {
      headers["x-styx-social-token"] = options.socialToken;
    }
    if (LLM_FACING_PATHS.has(path)) {
      headers["x-wrap-for-llm"] = "1";
    }
    return headers;
  }

  async function postCall<TResp>(
    path: string,
    body: unknown,
    requestOptions?: StyxRequestOptions,
  ): Promise<TResp> {
    const url = `${baseUrl}${path}`;
    const serializedBody = JSON.stringify(body);
    const headers = buildHeaders(path);
    if (
      options.socialToken
      && (path === "/social/attestations" || path === "/social/attestations/revise")
      && typeof body === "object"
      && body !== null
      && "trust_level" in body
      && body.trust_level === "verified"
    ) {
      headers["x-styx-social-signature"] = createHmac(
        "sha256",
        options.socialToken,
      ).update(serializedBody, "utf8").digest("hex");
    }
    const controller = new AbortController();
    const timer = setTimeout(
      () => controller.abort(),
      Math.min(timeoutMs, requestOptions?.timeoutMs ?? timeoutMs),
    );
    const abortFromCaller = () => controller.abort();
    requestOptions?.signal?.addEventListener("abort", abortFromCaller, { once: true });
    if (requestOptions?.signal?.aborted) controller.abort();

    try {
      const resp = await fetchImpl(url, {
        method: "POST",
        headers,
        body: serializedBody,
        signal: controller.signal,
      });
      const text = await resp.text();
      if (!resp.ok) {
        options.logger?.warn?.(
          `[styx-client] POST ${path} → ${resp.status} ${resp.statusText}`,
        );
        throw new StyxHttpError(resp.status, resp.statusText, text);
      }
      return text ? (JSON.parse(text) as TResp) : ({} as TResp);
    } finally {
      clearTimeout(timer);
      requestOptions?.signal?.removeEventListener("abort", abortFromCaller);
    }
  }

  async function getCall<TResp>(
    path: string,
    query?: Record<string, string | number | undefined | null>,
  ): Promise<TResp> {
    const url = new URL(`${baseUrl}${path}`);
    if (query) {
      for (const [k, v] of Object.entries(query)) {
        if (v === undefined || v === null) continue;
        url.searchParams.set(k, String(v));
      }
    }
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const resp = await fetchImpl(url.toString(), {
        method: "GET",
        headers: buildHeaders(path),
        signal: controller.signal,
      });
      const text = await resp.text();
      if (!resp.ok) {
        options.logger?.warn?.(
          `[styx-client] GET ${path} → ${resp.status} ${resp.statusText}`,
        );
        throw new StyxHttpError(resp.status, resp.statusText, text);
      }
      return text ? (JSON.parse(text) as TResp) : ({} as TResp);
    } finally {
      clearTimeout(timer);
    }
  }

  return {
    // agent lifecycle
    requestSleep: (body) => postCall("/sleep/request", body),
    claimSleepWake: (body) => postCall("/sleep/wake", body),
    agentInitialize: (body) => postCall("/agent/initialize", body),
    // context lifecycle
    contextBootstrap: (body, options) => postCall("/context/bootstrap", body, options),
    contextIngest: (body) => postCall("/context/ingest", body),
    contextIngestBatch: (body, options) => postCall("/context/ingest_batch", body, options),
    contextDispose: (body) => postCall("/context/dispose", body),
    contextAssemble: (body) => postCall("/context/assemble", body),
    contextCompact: (body) => postCall("/context/compact", body),
    contextAfterTurn: (body) => postCall("/context/after_turn", body),
    affectObserveTurn: (body, options) => postCall("/affect/observe_turn", body, options),
    cognitionPreturn: (body, options) => postCall("/cognition/preturn", body, options),
    cognitionObserve: (body, options) => postCall("/cognition/observations", body, options),
    cognitionCommit: (body, options) => postCall("/cognition/commit", body, options),
    cognitionReadyClaim: (body, options) =>
      postCall("/cognition/ready-events/claim", body, options),
    cognitionReadyResolve: (body, options) =>
      postCall("/cognition/ready-events/resolve", body, options),
    cognitionReadySignal: (body, options) =>
      postCall("/cognition/ready-events/signal", body, options),
    syncTurn: (body, options) => postCall("/sync_turn", body, options),
    // tools
    memoryStore: (body) => postCall("/memory_store", body),
    recall: (body) => postCall("/recall", body),
    searchArchive: (body) => postCall("/search_archive", body),
    reinterpret: (body) => postCall("/reinterpret", body),
    ingestExperience: (body) => postCall("/ingest_experience", body),
    ingestDocument: (body, options) => postCall("/ingest_document", body, options),
    dialogueSave: (body) => postCall("/dialogue/save", body),
    dialogueSearch: (body) => postCall("/dialogue/search", body),
    dialogueRecent: (body) => postCall("/dialogue/recent", body),
    dialogueSessions: (body) => postCall("/dialogue/sessions", body),
    dialoguePrepareSummary: (body) =>
      postCall("/dialogue/prepare_summary", body),
    relationsQuery: (body) => postCall("/relations/query", body),
    graphTraverse: (body) => postCall("/graph/traverse", body),
    link: (body) => postCall("/link", body),
    analytics: (params) =>
      getCall("/analytics", { agent_id: params.agent_id }),
    explainDecompose: (body) => postCall("/explain/decompose", body),
    explainLifetime: (body) => postCall("/explain/lifetime", body),
    explainTopK: (body) => postCall("/explain/topK", body),
    confirmUsage: (body) => postCall("/confirm_usage", body),
    socialActor: (body, options) => postCall("/social/actors", body, options),
    socialScope: (body, options) => postCall("/social/scopes", body, options),
    socialEncounter: (body, options) =>
      postCall("/social/encounters", body, options),
    socialAttestation: (body, options) =>
      postCall("/social/attestations", body, options),
    socialRevise: (body, options) =>
      postCall("/social/attestations/revise", body, options),
    socialDissolve: (body, options) =>
      postCall("/social/scopes/dissolve", body, options),
    socialGrant: (body, options) =>
      postCall("/social/grants", body, options),
    socialGrantRevoke: (body, options) =>
      postCall("/social/grants/revoke", body, options),
    socialQuery: (body, options) =>
      postCall("/social/query", body, options),
    socialExplain: (body, options) =>
      postCall("/social/explain", body, options),
    socialDeliver: (body, options) =>
      postCall("/social/deliver", body, options),
  };
}
