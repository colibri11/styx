# Styx HTTP API

Контракт REST API styx-core daemon. Поддерживается через FastAPI, OpenAPI
schema автогенерируется на `GET /openapi.json`, интерактивные docs —
`GET /docs`.

## Auth

- `STYX_HTTP_TOKEN` ENV — bearer token. Если задан, обычные маршруты памяти
  требуют `Authorization: Bearer <token>`, иначе 401.
- Loopback rule: если `STYX_HTTP_BIND` не loopback (127.0.0.1, localhost, ::1)
  и `STYX_HTTP_TOKEN` пустой — daemon **не стартует**. Защита от
  случайно открытого endpoint'а.
- `/healthz`, `/readyz` — без auth всегда (для probe).

### Исполнитель модели

`POST /model/host/claim` и `POST /model/host/complete` требуют
`X-Styx-Model-Token` соответствующего агента независимо от HTTP bearer.
При неверной привязке daemon возвращает 403. Повторный, чужой или просроченный
результат отклоняется с кодом 409.

В ответ на `{"agent_id":"…"}` маршрут `claim` возвращает `{"request":null}`
или объект `request` с полями `request_id`, `messages`, `json_schema`, `timeout_s`
и необязательным `task_type`. Хост выбирает модель по собственным настройкам.
Исполнитель отправляет в `complete` поля `agent_id`, `request_id`, `status`
(`ok`, `invalid` или `retry`) и текст результата в `text` при успехе.

Принятый ответ обновляет время связи. Свободный исполнитель доступен пять
секунд с последнего контакта. Занятый сохраняет готовность до дедлайна
захваченного запроса. Одновременно выдаётся один запрос на агента. После
`retry` или таймаута действует отдельная пауза пять секунд. В `/readyz`
поле `host_executors_ready` учитывает занятых исполнителей, а
`queue.returned_pending` считает возвраты задания в ожидание без расхода попытки.

При [включённом сне](SLEEP.md) вызов `/cognition/ready-events/claim`
во время сна возвращает пустой список без резервирования событий.
Входящий ход прерывает сон своего агента. Состояние передаётся в `cognitive_posture.internal_needs.sleep` внутри системного контекста `/cognition/preturn`.

### Добровольный сон

Оба метода используют обычную авторизацию daemon. Маршрут пробуждения хранится только у адаптера.

- `POST /sleep/request` принимает `agent_id`, `session_id`, непустой `resume_intent` до 500 символов, опциональные `reason` до 300 символов и `tool_event_id` до 256 символов. Последний передаётся адаптером OpenClaw для сверки с журналом хода. Ответ содержит `status=after_turn` и одноразовый `ticket`. До подтверждения хода через `/cognition/commit` сон не начинается. Отказ при выключенном сне, повторном запросе или отсутствии подходящего хода возвращает HTTP 409.
- `POST /sleep/wake` принимает `agent_id`, `session_id`, `ticket`. Поле `status` равно `waiting` до окончания обработки. Значения `sleep_completed` и `sleep_failed` выдаются однократно. Повторный опрос, чужое назначение, прерывание или истечение срока возвращают `cancelled`. Адаптер завершает ожидание при любом результате, кроме `waiting`.

Билет и идентификаторы маршрута не передаются модели. Время действия запроса до подтверждения хода и время для получения результата после сна составляют по десять минут. [Условия пробуждения в Hermes и OpenClaw](SLEEP.md).

### Отдельная авторизация `/social/*`

Social routes дополнительно требуют `X-Styx-Social-Token`. Обычный
`Authorization: Bearer` по-прежнему обязателен, если настроен
`STYX_HTTP_TOKEN`, но сам по себе не даёт social-доступ.

Daemon загружает operator-managed JSON registry из
`STYX_SOCIAL_PRINCIPALS_FILE`. В нём хранятся только SHA-256 token hashes,
разрешённые `agent_ids` и capabilities `social:scope-admin`, `social:attest`,
`social:encounter`, `social:read`. Если registry не настроен, весь route family
возвращает `404`; неверный/отсутствующий social token — `401`; попытка выйти за
agent/capability grant — `404`, чтобы не давать enumeration oracle.

Registry grant на source agent позволяет owner-like чтение его локального
ledger. Cross-principal visibility и delivery дополнительно требуют живой
durable grant на конкретные scope, capability и evidence class. Он не
наследуется из `/relations/*` и не переносится между scopes.

## Opt-in LLM wrap (`?wrap_for_llm=1` / `X-Wrap-For-LLM: 1`)

Волна 30 (memory markers). 11 LLM-facing endpoint'ов (см. список
ниже) поддерживают опциональную обёртку результата pre-rendered
строкой с маркером таксономии: `<styx-{channel}>...</styx-{channel}>`.
Это explicit-tool taxonomy. Основной автоматический Wave 37 preturn не
использует отдельные channel wrappers: он приходит одним fenced
`<styx-cognitive-continuity>` block. `<styx-salient>` и
`<styx-self-state>` сохранены как legacy automatic markers для старых
preturn surfaces, а не как primary path.
Caller активирует обёртку одним из эквивалентных способов:

- query-параметр `?wrap_for_llm=1` (значения `0` / `1`),
- header `X-Wrap-For-LLM: 1` (значения `1` / `true` / `yes` / `on`).

Когда флаг установлен, response получает дополнительное поле
`llm_text: str` — pre-rendered обёртка вокруг JSON-сериализации
остального payload'а. Default response (без флага) сохраняет старый
shape — `llm_text` отсутствует или равен `null`. Не-LLM consumers
(CLI, тесты, host-side провайдеры) ничего не теряют.

| Channel | Endpoint(s) |
|---|---|
| `recall` | `POST /recall` |
| `archive` | `POST /search_archive` |
| `dialogue` | `POST /dialogue/{save,search,recent,sessions,prepare_summary}` |
| `relations` | `POST /relations/query`, `POST /graph/traverse` |
| `explain` | `POST /explain/{decompose,lifetime,topK}` |

Пример:

```
$ curl -s -X POST http://127.0.0.1:8788/recall \
    -H 'content-type: application/json' \
    -d '{"agent_id":"agent_demo","query":"что мы решили про X"}' | jq .
{
  "memories": [...],
  "queried_count": 12,
  "internal_duplicates_removed": 1,
  "elapsed_ms": 187,
  "llm_text": null
}

$ curl -s -X POST 'http://127.0.0.1:8788/recall?wrap_for_llm=1' \
    -H 'content-type: application/json' \
    -d '{"agent_id":"agent_demo","query":"что мы решили про X"}' | jq .
{
  "memories": [...],
  "queried_count": 12,
  "internal_duplicates_removed": 1,
  "elapsed_ms": 192,
  "llm_text": "<styx-recall>\n{\n  \"memories\": [...],\n  ...\n}\n</styx-recall>"
}
```

Plugin'ы (OpenClaw `extensions/styx`, Hermes `packages/styx-hermes`)
устанавливают header автоматически для всех LLM-facing paths и
подставляют `llm_text` напрямую как content tool result'а — LLM
видит маркер источника инжекта.

**Sanitize counter** (`/analytics`) различает per-tag breakdown
вырезанных входящих блоков:

```
"styx_sanitized_blocks_total": 0,
"styx_sanitized_blocks_by_tag": {
  "salient": 0,    "recall": 0,    "archive": 0,
  "dialogue": 0,   "relations": 0, "explain": 0,
  "working-set": 0, "legacy": 0
}
```

Ненулевое значение — leak assembled view / tool result в historical
messages (transcript echo, snapshot replay, native memory dump).
Per-tag breakdown указывает на источник.

## Граница памяти и cognitive continuity

Миграция `0009_cognitive_continuity.sql` вводит три явных домена
`memories.memory_domain`:

- `dialogue` — сырой user/assistant/tool transcript;
- `external_evidence` — документы, attachments и `experience_intake`;
- `subjective_trace` — след, который может участвовать в реконструкции линии.

Одного домена недостаточно. Миграция `0010_act_residue_carrier.sql` добавляет
`line_provenance`, reducer/evidence/causal coordinates, per-act outcome ledger
и честные carrier fields. В active subjective recall/carrier входят только
live rows с `memory_domain="subjective_trace"`, `line_eligible=true` и
`line_provenance="validated_act_residue"`. Legacy/unknown rows сохраняются и
участвуют в диагностическом coverage, но не попадают в active prompt;
`validated_transform` зарезервирован до causal rewiring. Диалог и внешнее
свидетельство остаются доступными через отдельные cited-evidence/archive
surfaces, но не становятся частью subjective line только из-за хранения.
Изменение causal coordinates live eligible trace транзакционно инвалидирует
materialized carrier; semantic change также продвигает line version.

Основной host-контракт состоит из двух additive endpoint'ов:
`POST /cognition/preturn` перед генерацией и `POST /cognition/commit` только
на terminal seam после полного tool loop. Legacy endpoints сохранены для
mixed-version deployment. Hermes/OpenClaw используют fallback только при
HTTP `404` от соответствующего cognition endpoint; timeout, `401`, `422` или
`5xx` являются fail-open ошибкой текущего вызова и не запускают второй writer.

## Объекты мира одного агента

Все четыре метода используют обычную авторизацию daemon и требуют инициализированный
`agent_id`. Доверенный клиент daemon сам выбирает этот идентификатор.
Ограничивайте доступ к daemon согласно границам доверия установки.

| POST | Дополнительные поля JSON | Результат |
|---|---|---|
| `/world/context` | `query` и необязательный `session_id` | `context` содержит строку JSON до 4000 символов или пустую строку. Снимок хода и аренда наблюдений не создаются. |
| `/world/profile/import` | `files`, словарь из `SOUL.md`, `USER.md` или `MEMORY.md` с текстом | `files` со статусами `imported` или `duplicate`. Иной текст по существующему имени отклоняет всю транзакцию. |
| `/world/objects` | `query` | `objects` с локальными UUID, именами и максимум 64 активными основаниями на объект |
| `/world/revise` | `operation=merge`, `source_id`, `target_id` либо `operation=split`, `source_id`, `name`, `memory_ids` | `revision`, `target_id` и число `moved` |

Пример и правила интерпретации необязательного `world_context` в `/cognition/preturn`
приведены в [описании памяти об объектах](WORLD.md). Ошибки формата возвращают 422,
конфликт с текущими данными возвращает 409. В ответе ошибки текст профиля отсутствует.

## Scoped social evidence

Social ledger отделён от subjective memory и knowledge graph. Actor обозначает
локальную identity coordinate, encounter — факт ограниченного контакта, а
attestation — отдельный явный act с `source_act_id`. Создание actor/encounter,
текстовая фраза, classifier/model output, self-report или generic graph link не
создают attestation автоматически.

Pair projection вычисляется только внутри одного `scope_id` и совпадающих
protocol coordinates. Возможные статусы: `mutual_positive`, `mutual_denied`,
`unilateral`, `undetermined`, `scope_dissolved`. Это локальный результат
заданных правил, не глобальный флаг сознания, личности или социального статуса.

| Endpoint | Registry capability | Основные request fields | Response |
|---|---|---|---|
| `POST /social/actors` | `social:scope-admin` | `agent_id`, identity namespace/key/kind, evidence hash; optional private label/principal | `actor_id`, `duplicate`, `status` |
| `POST /social/scopes` | `social:scope-admin` | `agent_id`, scope key, protocol id/version, policy hash | `scope_id`, `duplicate`, `status` |
| `POST /social/encounters` | `social:encounter` | actor/scope UUIDs, key, direction, channel, evidence hash, confidence и source act/observation | `encounter_id`, `duplicate` |
| `POST /social/attestations` | `social:attest` | scope/actor UUIDs, key, kind/verdict/protocol, обязательный completed `source_act_id`, bounded evidence/signature metadata, trust | attestation id и projection version/status |
| `POST /social/attestations/revise` | `social:attest` | тот же contract плюс обязательный `supersedes_attestation_id` | новый append-only attestation и projection |
| `POST /social/scopes/dissolve` | `social:scope-admin` | `agent_id`, `scope_id` | scope status `dissolved`, `duplicate` |
| `POST /social/grants` | `social:scope-admin` | key, scope, grantee principal, capability/class; read требует exact `evidence_id` либо projection actor pair; optional expiry | `grant_id`, `duplicate` |
| `POST /social/grants/revoke` | `social:scope-admin` | `revocation_key`, exact `grant_id` | `grant_id`, `revoked`, `duplicate` |
| `POST /social/query` | owner `social:read` или exact actor-pair visibility grant | scope и два actor UUID | canonical actor order, projection status/version/policy/time |
| `POST /social/explain` | owner `social:read` | `agent_id`, `scope_id` | content-free scope coordinates, counts и bounded projections |
| `POST /social/deliver` | receiver `social:read` + source visibility grant | delivery key, source scope/class/id, `receiving_agent_id` | durable delivery id, observation id, `duplicate` |

Для `trust_level=verified` обязателен `X-Styx-Social-Signature`: lowercase
HMAC-SHA256 точных UTF-8 bytes JSON body с raw social token как key. Hermes и
OpenClaw clients вычисляют его автоматически только для явных attestation
методов. HMAC подтверждает possession credential и целостность body, но не
является независимой identity signature/non-repudiation. Две reciprocal записи
одного principal не образуют mutual status.

Все request models запрещают неизвестные поля. Hash fields — 64 lowercase hex;
UUID coordinates agent-scoped. Идемпотентный повтор с тем же key/payload
возвращает `duplicate=true`; тот же key с другой семантикой либо несовместимая
revision/protocol/scope дают `409`. Невалидный shape даёт sanitised `422` без
echo request values, закрытая или чужая coordinate — generic `404`.

`/social/explain` не возвращает private labels, encounter summaries или raw
evidence. `/social/deliver` — единственный явный мост в cognition: после обоих
уровней grant он создаёт bounded preliminary observation и durable receipt.
Эта запись не попадает напрямую в carrier/prompt; влияние возможно только
после обычных presentation, consumption и act reduction.
Текущая authority проверяется до receipt replay: после expiry, revoke или
dissolution закрывается также exact retry ранее успешного `delivery_key`.

## Endpoint'ы

### `GET /healthz`

Liveness probe — процесс жив, Postgres ping ok.

**Response 200:**
```json
{
  "status": "ok",
  "uptime_s": 12.3,
  "postgres": "ok",
  "version": "<version>"
}
```

**Response 503:** `status="down"`, `postgres="down"` если Postgres недоступен.

### `GET /readyz`

Readiness учитывает готовность эмбеддингов, генерации и продвижение очереди.

**Response 200:**
```json
{
  "status": "ok",
  "uptime_s": 12.3,
  "last_drain_progress_age_s": 0.5,
  "ollama": "unused",
  "embeddings": "ok",
  "generation": "ok",
  "host_executors_ready": 1,
  "queue": {"processed": 4, "failed": 0},
  "version": "<version>"
}
```

**Response 503** при недоступности настроенного бэкенда или остановке
продвижения очереди сверх порога. В режиме `host` нужен хотя бы один
подключённый исполнитель. В режиме `local` при первой проверке выполняется
пробная векторизация, затем используется сохранённый успешный результат.
Если Ollama не выбрана, проверка не обращается к ней.

### `POST /agent/initialize`

Регистрирует agent_id в registry, configure'ит module-global state
(salient_bridge, focus_tracker, hot_tier, eviction_relevance_bridge,
pre_llm_inject), restore'ит working_set из БД.

Идемпотентный (Q15): повторный вызов для уже зарегистрированного
agent_id обновляет session_id и tools, не пересоздаёт state.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "session_id": "20260504_103000_abc123",
  "agent_identity": "agent_demo",
  "platform": "cli",
  "model": "zai/glm-5.1"
}
```

**Response 200:**
```json
{
  "agent_id": "agent_demo",
  "tools": [
    {
      "name": "styx_recall",
      "description": "Recall up to N memories from long-tier storage...",
      "parameters": {"type": "object", "properties": {...}, "required": ["query"]}
    }
  ]
}
```

### `POST /agent/shutdown`

Сбрасывает state агента, flush working_set, освобождает connection.
Идемпотентный (unknown agent_id → 204 без ошибки).

**Request:** `{"agent_id": "agent_demo"}`

**Response 204:** No body.

### `POST /sync_turn`

Legacy запись turn'а для callers без `/cognition/commit`: INSERT diary rows с
текущим affective provenance, embedding-after-commit, importance enqueue и
classifier enqueue. В mixed-version fallback finalized affect принимается
отдельным `/affect/observe_turn` до этого вызова. Новый host не вызывает этот
writer после успешного `/cognition/commit`.

**Defect-fix B — split больших реплик:** реплика (user/assistant)
длиннее `STYX_MESSAGE_SPLIT_PART_CHARS` (default 2000) режется на N
рядов дневника того же role/session, каждый ≤ лимита (CHECK
constraint `memories_content_length_check`, 2400). Все ряды остаются
в `memories` (по исторической схеме Styx дневник сохранял речь целиком;
в архив части НЕ уходят). Группа помечается в metadata `msg_group` (uuid) / `part`
(индекс) / `parts` (всего); композиция (`StyxComposer`,
`recent_messages`) пересобирает группу обратно в один блок. Inline-
embed ограничен `STYX_MESSAGE_SPLIT_INLINE_EMBED_CAP` (default 4) —
остаток embed'ит re-embed CLI / воркер. Реплика ≤ лимита → один ряд,
поведение не меняется.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "session_id": "20260504_103000_abc123",
  "user_content": "Привет",
  "assistant_content": "Привет, что нового?",
  "idempotency_key": "hermes:physical-session:turn-9",
  "ts": "2026-05-04T10:00:00Z"
}
```

`idempotency_key` необязателен для legacy callers, но host adapters передают
устойчивый идентификатор физического turn. Повтор после неоднозначного сетевого
исхода, включая повтор с изменившимся content/split, не создаёт вторую пару.

**Response 200:**
```json
{
  "memory_ids": [],
  "recall_event_ids": []
}
```

(Поля `memory_ids` / `recall_event_ids` зарезервированы; текущая
реализация возвращает пустые списки — расширится когда `MemoryCore.sync_turn`
научится возвращать вставленные ids.)

### `POST /recall`

On-demand recall — embed query, search_similar, format. Используется
`styx_recall` tool на стороне обёртки (Hermes/OpenClaw). Ranked subjective
recall фильтрует `memory_domain=subjective_trace` и `line_eligible=true`;
dialogue/external evidence запрашиваются через отдельные surfaces.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "query": "что мы обсуждали про Hermes",
  "limit": 5
}
```

**Response 200:**
```json
{
  "memories": [
    {
      "id": "uuid",
      "content": "...",
      "score": 0.45,
      "role": "user",
      "created_at": "2026-05-01T10:00:00Z",
      "affective_provenance": {
        "state_id": 42,
        "context_at": "2026-05-01T10:00:00Z",
        "vad": {"valence": -0.1, "arousal": 0.3, "dominance": 0.4},
        "confidence": 0.8,
        "causal_refs": [
          {"evidence_id": 17, "source_ref": "turn-17", "cause_class": "semantic_alignment", "cause_subject": "response_correctness", "status_at_capture": "active", "current_status": "resolved", "current_active": false, "intensity": 0.7, "confidence": 0.8, "observed_at": "2026-05-01T09:59:00Z", "lease_expires_at": "2026-05-01T10:14:00Z"}
        ]
      }
    }
  ],
  "queried_count": 12,
  "internal_duplicates_removed": 2,
  "elapsed_ms": 31
}
```

`affective_provenance` — optional снимок координат в момент рождения memory;
для legacy rows он `null`. `causal_refs` ограничены восемью controlled
записями, явно разделяют статус при capture и текущий lifecycle и не содержат
`cause_summary`, posture или команды стиля.

### `POST /context/build`

Принимает messages list, возвращает compose'нутый context. Внутри —
`StyxComposer.compress()` со всем pipeline (salient inject, focus
update, eviction relevance).

**Request:**
```json
{
  "agent_id": "agent_demo",
  "messages": [{"role": "user", "content": "..."}],
  "current_tokens": 12000,
  "focus_topic": null
}
```

**Response 200:**
```json
{
  "messages": [{"role": "user", "content": "..."}],
  "compression_count": 1,
  "salient_injected": true
}
```

### `POST /pre_llm_inject`

Legacy pre-generation surface для mixed-version core: возвращает строки
каналов для inject'а в user message. Новый host вызывает её только если
`/cognition/preturn` вернул `404`.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "session_id": "20260504_103000_abc123",
  "user_message": "...",
  "is_first_turn": false,
  "model": "zai/glm-5.1",
  "platform": "cli"
}
```

**Response 200:**
```json
{
  "context": "<styx-self-state version=\"1\">{\"kind\":\"cognitive_posture\",\"version\":1,\"causal_coordinates\":{...},\"decision_policy\":{\"attention_order\":[\"task_goal\",\"explicit_constraints\",\"semantic_alignment\"],\"verification_depth\":\"high\",\"branch_budget\":\"one_primary\",\"ambiguity_handling\":\"track\",\"closure_threshold\":\"high\",\"constraint_priority\":\"explicit_first\"}}</styx-self-state>"
}
```

или `{"context": null}` если нет достаточно сильного residue и текущих
явных сигналов. Payload не содержит названия эмоции и не является командой
по тону; он распределяет внимание и глубину проверки до генерации текста.

### `POST /cognition/observations`

Authenticated append одного уже предварительно редуцированного внешнего
различия. Endpoint не принимает raw sensor blob, transcript, document или
tool dump и не создаёт memory/affect/line residue. Stable
`agent_id+source_id+observation_key` делает exact retry идемпотентным;
изменённый payload под тем же key и повтор source sequence с другим key дают
`409`.

```json
{
  "agent_id": "agent_demo",
  "source_id": "environment-monitor",
  "source_stream": "workspace/main",
  "source_sequence": 42,
  "observation_key": "event-42",
  "difference_kind": "action_error",
  "content": "Проверка после предыдущего действия завершилась ошибкой.",
  "salience": 0.8,
  "confidence": 0.95,
  "reducer_name": "monitor-diff",
  "reducer_version": "1",
  "action_ref": {"host_key": "openclaw:run-018f", "action_ordinal": 1},
  "source_observed_at": "2026-09-02T08:00:30Z",
  "metadata": {}
}
```

`difference_kind` ограничен
`state_change|delivery_receipt|action_result|action_error|external_signal`.
Action reference agent-scoped и означает только совпадение координат, не
доказанную причинность. Observation может прийти до act и получить
`correlation_status=pending`; commit указанного act детерминированно переведёт
его в `resolved|conflict`. При per-agent cap endpoint возвращает `429` с
`Retry-After`, не удаляя старые rows.

```json
{
  "observation_id": "<uuid>",
  "duplicate": false,
  "payload_hash": "<sha256>",
  "correlation_status": "pending",
  "action_act_id": null,
  "late": false,
  "pending_count": 1,
  "created_at": "2026-09-02T08:00:31Z"
}
```

#### Проверка конкретного решения

Внешний проверяющий может передать результат через существующий `POST /cognition/observations`. Пример для вызова, которым агент выбрал маршрут, с нумерацией действий от нуля.

```json
{
  "agent_id": "agent_demo",
  "source_id": "route-monitor",
  "source_stream": "line-5",
  "source_sequence": 27,
  "observation_key": "audit-27",
  "difference_kind": "action_result",
  "content": "Независимый замер подтвердил преимущество выбранного маршрута.",
  "confidence": 0.95,
  "salience": 0.8,
  "reducer_name": "route-audit",
  "reducer_version": "1",
  "action_ref": {"host_key": "route-choice-27", "action_ordinal": 0},
  "metadata": {"decision_verdict": "confirmed"}
}
```

Проверяющий указывает `confirmed` или `rejected` только для проверки обоснованности самого выбора. Успешное выполнение запроса, `action_error` и квитанция доставки недостаточны. Если проверить решение невозможно, поле следует опустить. Можно указать `action_event_id` или оба идентификатора. Они должны однозначно задавать вызов в акте того же агента.

Для автоматической привязки нужны положительная уверенность, статус `resolved` уже при предъявлении, подтверждение получения и явная ссылка из принятого следа на это наблюдение. В предыдущем акте ровно один след собственного выбора должен ссылаться на данный вызов. При неоднозначности или противоречии с оценкой другого выбора автоматическая привязка пропускается. Если уже есть согласованная ссылка на собственный ответ того же акта, она остаётся действующей. Прежний путь с явной смысловой ссылкой работает и без нового поля. Система доверяет указанной внешним источником оценке в рамках существующего доступа к записи наблюдений. Независимость источника и правильность вердикта должен обеспечить интегратор.

Поле `decision_verdict` используется при расчёте проекции, не добавляется к тексту наблюдения и не изменяет журнал, связи и уже выданные снимки. Для текущих клиентов Hermes и OpenClaw отдельная разметка со стороны наблюдателя необязательна.

### `POST /cognition/ready-events/claim`

Host-owned bounded long poll. Request: `agent_id`, stable `consumer_id`,
optional `after_generation`, `limit` (1..32), `wait_ms` (0..30000). Response
содержит один `claim_token`, lease expiry и content-free events:
`event_id`, monotonic `ready_generation`, reason, source/high-water generation,
pending count и redelivery count. Пустой список — штатный timeout. Styx не
делает model call и не считает событие намерением.

### `POST /cognition/ready-events/resolve`

Тот же consumer/token завершает claim с `presented|deferred|discarded`.
`presented` требует `snapshot_token`, который действительно арендовал exact
observation coordinate event-а. `deferred` освобождает claim после cooldown;
`discarded` требует bounded `policy_reason`, не удаляет observation и допускает
content-free redelivery. Expired или чужой claim получает `409`.

### `POST /cognition/ready-events/signal`

Authenticated operator-only content-free hint с идемпотентным
`signal_generation`. Он проходит тот же ledger/backpressure и также не
запускает модель.

### Execution provenance v1

`/cognition/preturn` принимает optional `planned_execution_provenance`, а
terminal `/cognition/commit` — фактическую `execution_provenance`. Объект имеет
строго поля `schema_version`, `provider_family`, `runtime_family`, `model_id`,
`model_revision`, `endpoint_id`, `adapter`, `adapter_version`, `protocol`,
`sampling_hash`, `toolset_hash`. `endpoint_id` — operator alias, не URL/IP;
секреты, неизвестные поля и невалидные hashes отвергаются. Legacy
`model/platform` детерминированно нормализуются. Provenance входит в strict
commit idempotency, но не в line/root/carrier identity.

### `GET /cognition/will?agent_id=…`

Возвращает текущую проекцию инициализированного агента в формате объекта `will_projection`. Применяется обычная авторизация daemon. Для неизвестного агента возвращается `404`. Ответ содержит личную память и помечен `Cache-Control: no-store`.

Вычисление `continuation` использует сохранённые следы и причинные связи. Запрос обходится без генерации, векторизации, запуска хода и пробуждения агента. Может обновить производный кэш. Подробности и пример приведены в [описании вектора воли](WILL.md).

### `POST /cognition/preturn`

Строит один атомарный fenced snapshot перед генерацией. Window mechanics,
query-independent whole-line carrier, current affect/posture, frozen pending
observations и query-dependent reconstruction читаются под одним per-agent
lock. Непосредственный predecessor перед этим ожидается bounded-время, а его
freshness повторно проверяется под тем же lock. По умолчанию блок содержит
`technical_projection`, `continuity_freshness`, `cognitive_posture`, `observations` и
`reconstructed_subjective_traces`. Обращайтесь к полям JSON по имени.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "host_key": "openclaw:run-018f",
  "parent_host_key": "openclaw:run-018e",
  "session_id": "5d7cc2e8-6fd2-42e8-b91f-bf92fb8dd26c",
  "messages": [
    {"role": "system", "content": "Follow operator constraints."},
    {"role": "user", "content": "Что изменилось после прошлого действия?"}
  ],
  "query": "изменения после прошлого действия",
  "token_budget": 12000,
  "model": "local-model",
  "platform": "openclaw",
  "extra": {"current_goal": "проверить deploy", "risk": "high"}
}
```

`messages` ограничены 256 элементами; допустимы роли
`system|user|assistant|tool`, `content` ≤ 20 000 символов. Если задан
`token_budget` (256..1 000 000), core сохраняет system frame и новейшие
целые сообщения, помещающиеся в детерминированную оценку бюджета. Если
`query` пуст, используется последняя непустая user-replica.
`prompt_max_chars` (1..16 000, необязательный) ограничивает размер
`system_prompt_addition` после JSON-сериализации. По умолчанию предел
16 000. Переданный лимит входит в идентичность запроса для replay.
Ядро включает в запрос наиболее релевантные следы, помещающиеся вместе
с целым carrier, posture и выданными наблюдениями. Поле
`reconstruction.traces` содержит кандидатов, а `system_prompt_addition` —
фрагменты, выбранные для передачи модели. Если даже минимальный блок
с выданными наблюдениями превышает предел, ядро возвращает `422` и
откатывает выдачу snapshot и аренду наблюдений.

`extra` — bounded JSON object (до 16 top-level keys; те же depth/node/byte
guards, что journal metadata). Legacy string values поддерживаются;
`current_event` может быть object или JSON-object string. В posture учитываются
только allowlisted `goal|current_goal|task|constraints|conflicts|risk|urgency`.
Query/user text также может дать correction/precision signals; остальные host
metadata не попадают в trusted prompt.

`host_key` опционален для callers, которые ещё не знают identity будущего
terminal act. Hermes передаёт его уже в preturn: повтор с тем же
`agent_id+host_key` возвращает точный сохранённый envelope и не арендует второй
набор observations; несовпадающий request получает `409`.
`parent_host_key` задаёт predecessor для bounded freshness wait этого
snapshot; durable ancestry всё равно декларируется terminal commit-ом.
OpenClaw v2026.8.2
не имеет advancement key на стадии `assemble`, поэтому unkeyed повтор
дедуплицируется только для byte-equivalent request внутри той же live session.
После commit использованный snapshot больше не replay'ится.

**Response 200:**
```json
{
  "messages": [
    {"role": "system", "content": "Follow operator constraints."},
    {"role": "user", "content": "Что изменилось после прошлого действия?"}
  ],
  "line_version": 18,
  "snapshot_token": "7f3be3bd11ea4c7893222c6b031945c1",
  "will_projection": {
    "formed": true,
    "technical_projection": true,
    "line_version": 18,
    "source_count": 27,
    "source_hash": "<sha256>",
    "supports": [],
    "computation_version": "causal_continuation_v4",
    "projection_status": "ready",
    "projection_available": true,
    "covered_line_version": 18,
    "coverage_count": 27,
    "coverage_hash": "<sha256>",
    "causal_root_hash": "<sha256>",
    "causal_root_version": 18,
    "causal_frontier": ["<uuid>"],
    "root_coverage_hash": "<sha256>",
    "root_count": 3,
    "covered_node_count": 27,
    "carrier_text": "<bounded whole-line carrier>",
    "carrier_version": "causal_carrier_v4",
    "continuation": {
      "basis": "semantic_roots_1_based",
      "status": "insufficient",
      "branches": [],
      "tension_roots": []
    },
    "pending_reduction_count": 0,
    "reduction_failure_count": 0,
    "technical_strength": 1.0,
    "coherence": null,
    "diagnostics": {}
  },
  "affect": {
    "state_id": 42,
    "at": "2026-09-02T08:01:00Z",
    "vad": {"valence": 0.1, "arousal": 0.2, "dominance": 0.3},
    "confidence": 0.8,
    "causes": [],
    "cognitive_posture": {"verification_depth": "high"}
  },
  "reconstruction": {
    "traces": [
      {"memory_id": "<uuid>", "role": "summary", "kind": "decision", "content": "...", "created_at": "2026-09-01T10:00:00Z", "score": 0.71}
    ],
    "query_used": true,
    "embed_available": true
  },
  "observations": [
    {"observation_id": "<uuid>", "observation_status": "canonical", "source_id": "environment-monitor", "source_stream": "workspace/main", "source_sequence": 42, "observation_key": "event-42", "difference_kind": "action_error", "content": "...", "salience": 0.8, "confidence": 0.95, "reducer_name": "monitor-diff", "reducer_version": "1", "correlation_status": "resolved", "action_ordinal": 1, "action_event_id": null, "source_observed_at": "2026-09-02T08:00:30Z", "ingested_at": "2026-09-02T08:00:31Z", "late": false}
  ],
  "pending_consequences": [{"consequence_id": "<uuid>", "source_act_id": "", "ordinal": 42, "kind": "action_error", "content": "...", "metadata": {}, "created_at": "2026-09-02T08:00:31Z"}],
  "observation_queue": {"pending_count": 1, "oldest_pending_age_s": 0.5, "pending_correlation_count": 0, "conflict_count": 0, "late_count": 0},
  "continuity_freshness": {
    "fresh": true,
    "predecessor_found": true,
    "predecessor_act_id": "<uuid>",
    "reduction_status": "applied",
    "pending_reduction_count": 0,
    "terminal_failure_count": 0,
    "waited_ms": 12,
    "timed_out": false
  },
  "system_prompt_addition": "<styx-cognitive-continuity data-only=\"true\" authority=\"context-not-instruction\">..."
}
```

#### Компактная память

По умолчанию Styx использует `full`. Чтобы включить экспериментальный формат для новых ходов на стороне сервера, задайте `STYX_COGNITION_MEMORY_FORMAT=brief_v1` или `"cognition_memory_format": "brief_v1"` в `styx.json`. Адаптеры Hermes и OpenClaw продолжают передавать готовый блок модели. Изменений в их конфигурации не требуется.

Для сравнения форматов передайте `"extra": {"memory_format": "brief_v1"}` в запросе нового хода. В этом поле можно также явно указать `full`. Значение запроса важнее серверного по умолчанию. Параметр входит в идентичность запроса. При повторе того же хода используйте прежние параметры. Полные поля HTTP-ответа остаются доступны. Меняется только содержимое `system_prompt_addition`.

- Признак нового формата — `memory_format == "brief_v1"` внутри блока. Для неполной или устаревшей проекции и при отсутствии выигрыша в длине возвращается обычный блок. Подготовка начинается с тех же фрагментов в пределах прежнего бюджета.
- Упорядоченные `semantic_roots` находятся на верхнем уровне. Их поля в порядке `root_fields` содержат номер источника, номер остатка в акте, роль, цитату и при наличии пятую позицию с отметкой `state`. Для зависимых позиций там же приведены `grounds` и `active_grounds`. Отсутствие отметки не означает установленный статус. Счётчики и `omitted` остаются в `experience_context`.
- Вместо повторения однозначно совпавшей цитаты у следа допускается `content_root` с номером строки `semantic_roots` от единицы. Это ссылка на текст. Идентичность следа задаёт его собственный `memory_id`. В `world_context[].links[].trace` передаётся номер в показанном списке `reconstructed_subjective_traces` от единицы.
- В `technical_projection` остаются готовность, статус, доступность и число корней. Вложенная строка `carrier_text` и служебные хеши исключены из короткого блока. Редуктор раскрывает ссылки из самого снимка с проверкой границ. Прогноз и отметки опыта не могут использоваться как свидетельство.

#### Прогноз и опыт

Поле `will_projection.continuation` описывает возможное продолжение линии. В старых снимках оно может отсутствовать или быть `null`. При доставке в контекст гипотеза доступна как `possible_continuation`, а `diagnostics.continuation_in_prompt` равно `true`. Гипотеза исключается из входных свидетельств последующей редукции.

Поле `continuation` версии `causal_continuation_v4` включает `branches[].confidence`, `branches[].magnitude` и `branches[].coordinates[].direction`. [Метод расчёта](WILL.md) использует все координаты, включая не показанные из-за ограничения размера. Ветвь может содержать `inertia` от 0 до 1 и признак частичного переноса `transferred`. Пара появляется только при подходящем проверенном опыте и явном противоречии. Проверенный опыт меняет чувствительность уверенности к свидетельствам. У `status: "undirected"` единственная ветвь с `basis: "undirected"`. У неё нулевые уверенность, сила, скорость и длина шага, все компоненты направления равны нулю, а обе прогнозируемые точки совпадают с текущей. У устойчивой позиции (`sustained`) при нулевом шаге сохраняется опора. Снимки v1–v3 сохраняют прежний формат.

В `will_projection.diagnostics.experience` доступны счётчики всего сохранённого опыта агента в пределах проекции. `external_events` учитывает различные внешние свидетельства, `choices` и `retellings` — акты собственного выбора и пересказа, `trials` — проверенные решения с установленной стратегией сохранения или пересмотра, `review_count` — число корней с открытым вопросом. Счётчики не определяют частоту конкретного типа происшествий без дополнительной информации о предмете. Один общий вердикт по нескольким решениям не увеличивает `trials`. Несколько действующих возражений к одному корню добавляют единицу к `review_count` до снятия последнего возражения или решения по самой позиции.

Отдельный счётчик `will_projection.diagnostics.evaluated_choices` показывает число актов, для которых есть хотя бы один собственный выбор с однозначной оценкой. Он может быть больше `experience.trials`, если неизвестна связь с прежней позицией. Идентификаторы актов и оценок в эту диагностику не входят.

В `roots` полного формата передаются до 32 отметок. `root` и до восьми позиций `grounds` нумеруются с 1 в том же массиве `semantic_roots`. `active_grounds` указывает число действующих оснований среди показанных, `omitted` — число пропущенных отметок. Поле `state` принимает значения `current`, `withdrawn`, `unsupported`, `review`, `resolved`, `exception` и `mixed`. Последнее обозначает сводку с несколькими статусами. Доставка в `experience_context` зависит от готовности проекции и свободного места. Её показывает `diagnostics.experience_in_prompt`. Редуктор проверяет формат и исключает сводку из входных свидетельств.

В `diagnostics` доступны отдельные счётчики отказов. Их сумма соответствует `reduction_failure_count` в согласованном состоянии журнала.

| Поле | Что учитывается |
| --- | --- |
| `required_failure_count` | У отказавшего акта есть зависимый ход по ключу либо ссылке на родителя |
| `historical_failure_count` | Подтверждена независимость отказа от текущей линии |
| `unresolved_failure_count` | Недостаточно данных для безопасного исключения |

`continuation_withheld_reasons` перечисляет одновременно действующие причины. Возможны `pending_reduction`, `required_parent_failure`, `unresolved_failure`, `excerpt_collision`, `carrier_unavailable`, `edge_integrity`, `incomplete_graph`, `branch_limit` и `insufficient_evidence`. Для конкретного хода возможны также `requested_parent_failure` и `requested_parent_missing`. При `require_fresh=true` по-прежнему действует проверка предшественника с ответом 409.

Для нового хода `continuation_prompt_reason` равно `null` при доставке гипотезы. Значение `unavailable` означает отсутствие доступной гипотезы, `carrier_clipped` указывает на сокращённый текст, а `prompt_budget` на нехватку места. Эти диагностические поля не содержат фрагментов памяти или идентификаторов сеансов. Полный ответ API содержит личные данные.

`will_projection` не зависит от query. `coverage_hash`/`coverage_count`
охватывают весь live eligible set, включая quarantined legacy rows и rows без
embedding, и действующие проверенные связи в журнале. В `causal_carrier_v4`
пути через замещённые записи восстанавливают порядок активных следов.
`diagnostics.bridged_edge_count` считает дополнительные связи между ними.
Эти связи учитываются в `causal_frontier` и не увеличивают `coverage_count`
повторно. Текст проекции и строгая реконструкция используют активные
`validated_act_residue` и `validated_transform`. Для векторного поиска нужен
эмбеддинг. Архив и уже выданный снимок сохраняют предыдущие данные.

`projection_status` принимает `empty|provisional|ready|stale|degraded`.
В публичном ответе `ready` и `formed` характеризуют структурный охват.
Полноту текста показывает `will_projection.diagnostics.root_text_status`.

- `complete` означает точное сохранение текста всех представленных корней.
- `shortened` означает сокращение хотя бы одного корня.
- `collision` означает совпадение показанных фрагментов разных текстов одной роли.
- `withheld` означает отсутствие текста при наличии корней, `empty` — отсутствие корней.

Числа сокращений и групп совпадений доступны в `shortened_root_count` и
`indistinguishable_excerpt_groups`. Укороченная проекция со структурным статусом
`ready` передаётся модели как `degraded` с `formed=false`. Если готовая проекция
не помещается в общий бюджет, ядро убирает её целиком. В диагностике ответа
`carrier_in_prompt` отражает доставку в сформированный ядром запрос,
`carrier_unavailable_reason=complete_carrier_exceeds_prompt_budget` указывает
на нехватку места. Старые снимки могут не содержать этих полей.

`continuity_freshness` показывает состояние reduction непосредственного
predecessor и фактический bounded wait. Default — 0.35 s,
`STYX_COGNITION_REDUCTION_WAIT_S` clamp 0..5. При timeout последний полный
carrier может остаться `projection_available=true`, но получает честный
`stale`; pending/failure counters остаются видимы.

Опциональный `require_fresh=true` откладывает выдачу снимка при неготовом
предшественнике. После исчерпания времени ожидания сервер возвращает HTTP 503
с `Retry-After: 1` и `detail.retryable=true`. Можно повторить тот же запрос.
Терминальный сбой редукции возвращает HTTP 409 с `detail.retryable=false`.
В обоих случаях сервер не создаёт снимок и не занимает наблюдения.
`no_residue` завершает ожидание. При отсутствии предшественника первый ход
разрешён. По умолчанию `require_fresh=false`, оба хоста продолжают работу.
Режим входит в отпечаток запроса, его нельзя менять при повторе выданного снимка.

Preturn выбирает до 4 `pending` observations (effective hard cap,
даже если `STYX_COGNITION_PENDING_LIMIT` выше) и выдаёт их snapshot'у по
recoverable lease (default 60 s, `STYX_COGNITION_SNAPSHOT_LEASE_S`, clamp
1..3600). Пока lease активен, другой act их не получает. Если snapshot
был брошен и commit не состоялся, после lease observations снова становятся
доступны следующему preturn. Они считаются consumed только когда
`/cognition/commit` предъявит арендовавший их `snapshot_token`; consumption
идемпотентен. Поздний commit истёкшего token фиксирует свой act, но не
подтверждает observation, уже доступный новой presentation. Это at-least-once
delivery с recoverability после abandoned
snapshot, а не exactly-once обещание при падении host. Metadata есть в
Deprecated `pending_consequences` зеркалит те же rows только в HTTP response
на один mixed-version цикл; active prompt содержит их ровно один раз под
`observations`. Сам tagged block всегда bounded до 16 000 символов.

### `POST /cognition/commit`

Фиксирует terminal cognitive act после завершения model/tool loop. Один
транзакционный saga-step сохраняет act, diary rows, ordered action journal,
explicit consequences и ровно один durable reduction outcome. Host-declared
`incorporate=true` сохраняется только как `external_evidence`; включить себя в
subjective line такой payload не может. Canonical asynchronous reducer затем
возвращает 0..4 evidence-bound residues и атомарно применяет их к линии.

В проекции для редуктора длинное содержимое события сокращается после
маскирования секретов. От начала и конца остаётся суммарно до 512 символов
вместе со знаком пропуска. При нехватке места Styx сохраняет последний
результат или ошибку и соответствующий вызов по `tool_event_id`. Передавайте
один и тот же уникальный идентификатор для обеих частей пары. Номера
`ordinal` остаются исходными даже при пропусках. Ограничение проекции
не сокращает запись в журнале.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "host_key": "openclaw:run-018f",
  "parent_host_key": "openclaw:run-018e",
  "session_id": "5d7cc2e8-6fd2-42e8-b91f-bf92fb8dd26c",
  "snapshot_token": "7f3be3bd11ea4c7893222c6b031945c1",
  "status": "completed",
  "user_message": "Проверь результат команды",
  "assistant_response": "Проверка завершена",
  "conversation_history": [
    {"role": "user", "content": "Проверь результат команды"},
    {"role": "assistant", "content": "Проверка завершена"}
  ],
  "tool_events": [
    {"kind": "call", "tool_event_id": "call-1", "name": "check", "content": "{\"target\":\"workspace\"}", "metadata": {}},
    {"kind": "result", "tool_event_id": "call-1", "name": "check", "content": "passed", "metadata": {}}
  ],
  "consequences": [
    {"kind": "verification", "content": "Workspace check passed", "incorporate": true, "line_eligible": true, "memory_kind": "decision", "metadata": {}}
  ],
  "model": "local-model",
  "platform": "openclaw",
  "extra": {"projection_scope": "finalized_channel_output"}
}
```

`host_key` обязателен (1..512) и является durable idempotency key per agent.
Повтор с тем же ключом возвращает исходный `act_id`, `duplicate=true` и не
дублирует diary/action/consequence/reduction; response повторяет стабильный
исходный ack count и reduction coordinates. Идентичность проверяется по
детерминированному hash caller-owned bounded request до динамического
`latest_session` resolution. Тот же `agent_id+host_key` с изменённым request
возвращает **409**; legacy act без сохранённого request hash остаётся
совместимым duplicate. `parent_host_key` задаёт ancestry
явно: если parent приходит позже, child сохраняет declared key и связь
разрешается при записи parent; timestamp/порядок доставки parentage не меняют.

По умолчанию `snapshot_policy=explicit` и `parent_policy=explicit`: работают
переданные `snapshot_token`/`parent_host_key`. OpenClaw использует
`latest_session`. У `assemble` отсутствует ключ будущего `commitTurn`.
Допускается один завершённый, свободный, действующий снимок без ключа той же
сессии. При пересечении с другой незанятой арендой ядро оставляет снимки
свободными. В журнале `metadata.continuity_resolution.snapshot_source`
различает `explicit`, `session_inferred`, `ambiguous`, `prompt_mismatch` и
`unknown`. Для новых анонимных снимков OpenClaw отсутствие или несовпадение
входного текста с принятым сообщением исключает привязку. Совпадение текста
само по себе не подтверждает идентичность хода. Если в сессии остался
незанятый снимок с тем же текстом или без проверяемого отпечатка, новый
снимок не привязывается даже после истечения старой аренды. При сборке внутри цикла
инструментов с параметром `budget` адаптер сохраняет сообщения хоста без
новой аренды снимка. Хост уже использует исходную системную проекцию.

Если передан `admission_parent_id`, ядро сопоставляет его с терминальной записью
в пределах агента, сессии и поколения. Явный null обозначает начало ветви.
При отсутствии однозначной записи `parent_source=unresolved`, слияния с текущей
границей нет. Для прежнего клиента без этого поля допускается предположение
по сессии до момента подготовки снимка. Повтор проверяется до выбора нового
снимка. Конфликт явно переданного токена с агентом, сессией или ходом
возвращает HTTP 409.

Для хода без объявленного предшественника снимок фиксирует границу графа.
Обработка соседнего хода позднее не расширяет эту границу. Слияние всей
текущей границы сохраняется для прежней записи без координат хоста и снимка.
К моменту редукции источник может быть заменён или забыт. Новые связи ведут к
активному результату преобразования либо ближайшим сохранившимся предшественникам
забытого узла. Старые результаты редукции и повтор выданного снимка не переписываются.

Редуктор может дополнить свидетельство текущего акта ссылкой
`{"source":"trace","memory_id":"<uuid>","use":"revised"}`. Допустимы
`confirmed`, `revised`, `rejected`, `restored_reason`, `conflict`, `maintained`
(осознанное сохранение позиции), `derived` (вывод из основания),
`retold` (пересказ), `exception` (разовое исключение), `same_event`
(установлено общее исходное событие у нескольких сообщений).
Для `same_event` нужен отдельный `updated_belief` со ссылками минимум
на два разных следа без других видов связей с прежними следами.
Проверяется непустой след из замороженного текста запроса этого акта.
Одного попадания в публичный список реконструкции недостаточно.
Ссылка фиксирует вывод редуктора. Для проверки влияния нужен отдельный опыт.

`tool_events` (до 64 суммарно) сохраняются ровно в переданном порядке с
ordinal и kind `call|result|error`. Встроенные Hermes/OpenClaw adapters
передают bounded finalized projection до того же общего bound 64. Result/error,
уже предъявленный модели внутри этого act, остаётся same-act evidence и **не**
создаёт consequence следующего act.
Для повторных сообщений об одном событии хост может передать в `metadata`
результата или ошибки стабильные непустые строки `source_id` и `event_key`.
В проекции опыта одинаковая пара считается один раз в пределах агента.
При отсутствии пары используются акт и ordinal. Для наблюдений используется
`observation_id`. Разметка `retold` отделяет пересказ от нового события.
Для учёта [опыта источника](WILL.md#откуда-берётся-доверие-к-источнику)
приоритет имеет явно названный автор `world[].aspect=source`. Затем используется
идентификатор `source_id` результата инструмента или предъявленного наблюдения.
Если через один инструмент проходят сообщения от разных авторов, учитывайте
это при назначении `source_id`. Этот идентификатор сам по себе не подтверждает
личность автора и точность сообщения.
Content ограничен 8000 символами. Metadata принимает
JSON с максимум 16 keys/items на уровень, глубиной до 6, key до 64 и string
до 1000 символов; storage повторно bounds/redacts распространённые credential
формы. Явные legacy `consequences` ограничены 32 и сохраняют external journal
evidence; новый post-act feedback публикуется через observation endpoint.
`incorporate=true` дополнительно сохраняет bounded
`external_evidence`; compatibility-поле `line_eligible` не может повысить его
до subjective trace. При `incorporate=false` запись остаётся только в
consequence inbox. Автоматическое включение в линию принадлежит исключительно
canonical reducer-у.

Reduction получает frozen bounded/redacted snapshot того, что реально было
предъявлено акту, channel projection и ordered events. Валидация разрешает
только controlled роли `choice`, `updated_belief`, `goal`, `constraint`,
`unresolved_tension`, `affective_coordinate`, evidence references на
координаты этого act и не более
одной affect-coordinate. Успех одной транзакцией создаёт
`validated_act_residue`, меняет causal root/frontier и перестраивает carrier;
`no_residue` является штатным terminal outcome и не создаёт memory. Возможные
статусы: `pending|running|applied|no_residue|retryable|terminal_failure`.

**Response 200:**
```json
{
  "act_id": "<uuid>",
  "duplicate": false,
  "committed": true,
  "line_version": 18,
  "consumed_observations": 1,
  "acknowledged_consequences": 1,
  "consequence_ids": ["<uuid>"],
  "memory_ids": ["<uuid>"],
  "reduction_id": "<uuid>",
  "reduction_status": "pending",
  "reduction_task_id": "<uuid>"
}
```

`memory_ids` относится только к синхронно сохранённым explicit
`external_evidence`; reducer-created subjective ids в terminal response ещё
неизвестны. `snapshot_token` опционален для callers без preturn, но если
передан, он
должен принадлежать этому agent и может быть committed только один раз. Commit
consumes observations, представленные этим token, и связывает act с
`input_line_version` snapshot. `status` — `completed|failed`: failed terminal
act всё равно журналируется как завершившийся host outcome.

### `POST /affect/observe_turn`

Legacy idempotent fail-open observation завершённого cognitive act. Canonical
`/cognition/commit` больше не запускает отдельный observer: affect-coordinate
является частью общего act reducer-а. Прямой host-вызов нужен только при `404`
нового endpoint в mixed-version deployment.
Core отделяет stimulus от reaction и
сохраняет immutable evidence плюс append-only transition. Последовательный
повтор с тем же `idempotency_key` возвращает `duplicate=true` без повторного
model-call; конкурентный evaluator может стартовать дважды, но UNIQUE и
advisory-lock позволяют применить переход только один раз.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "idempotency_key": "host:session:turn",
  "turn_id": "turn",
  "session_id": "session",
  "user_message": "Проверь, что механизм не подменён формулировкой",
  "assistant_response": "Проверил причинный путь и исправил переход",
  "conversation_history": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "tool_events": [
    {"kind": "result", "tool_call_id": "call-1", "name": "tests", "content": "passed"}
  ],
  "model": "local-model",
  "platform": "cli"
}
```

History ограничена 24 сообщениями, tool events — 32; все строковые поля
имеют schema bounds. Сырой turn в `emotional_events.metadata` не хранится.

**Response 200:**
```json
{"accepted": true, "duplicate": false, "reason": null}
```

`accepted=false` с `reason=observation_failed|write_failed|affective_transition_disabled` не
делает host turn ошибочным.

### `GET /agent_state?agent_id=agent_demo`

Snapshot причинного состояния (legacy VAD ABI + evidence provenance).

**Response 200:**
```json
{
  "agent_id": "agent_demo",
  "instant": {"valence": 0.2, "arousal": 0.5, "dominance": 0.1},
  "baseline": {"valence": 0.15, "arousal": 0.4, "dominance": 0.05},
  "mood": null,
  "instant_evidence": {
    "state_id": 42,
    "at": "2026-09-01T10:00:00Z",
    "source": "turn_transition",
    "parent_state_id": 41,
    "event_id": 17,
    "delta": {"valence": -0.04, "arousal": 0.12, "dominance": 0.09},
    "intensity": 0.75,
    "transition_confidence": 0.72,
    "confidence": 0.8,
    "causal_components": [{"evidence_id": 17, "cause_class": "semantic_alignment", "cause_subject": "response_correctness", "status_at_capture": "active", "current_status": "active", "current_active": true, "intensity": 0.75, "confidence": 0.72, "observed_at": "2026-09-01T10:00:00Z", "lease_expires_at": "2026-09-01T10:15:00Z"}],
    "computation_version": "causal-turn-v1"
  }
}
```

`mood` остаётся legacy-зарезервированным полем; отдельная mood-сущность не
вычисляется. Старые клиенты могут игнорировать additive `instant_evidence`.
`transition_confidence` относится только к последнему наблюдению;
`confidence` — агрегированная достоверность всей текущей проекции.
Причины типизированы и ограничены восемью наиболее значимыми; audit prose и
`cognitive_posture` через observability API не возвращаются.

### `POST /memory_store`

Explicit structured write через selective gatekeeper (волна 17). Каждое
решение gatekeeper'а — `skip` / `merge` / `supersede` / `store` — применяется
синхронно: insert + sync embed + apply, всё в одной транзакции. Default
`kind_src=subjective` создаёт eligible subjective trace; legacy-compatible
`kind_src=experience_intake` создаёт `external_evidence` с
`line_eligible=false`.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "content": "напоминание про релиз пятницы",
  "kind": "note",
  "kind_src": "subjective",
  "session_id": "...",
  "metadata": {},
  "importance_provisional": null
}
```

- `content` — 1..500_000 chars. Короткий (≤ `STYX_STORE_ROUTING_LIMIT`,
  default 2400) идёт через gatekeeper в `memories` с CHECK ≤ 2400.
  Длинный (> limit) роутится в `documents` + `chunks` с tail-memory
  ≤ summary_chars (волна 19).
- `kind` — fact / episode / decision / concept / note (CHECK constraint).
  Mapping kind→role: всё → `summary`.
- `kind_src` — subjective / subjective_tail / experience_intake /
  dialogue_consolidation_daily / dialogue_batch_consolidation
  (CHECK constraint). Значение `experience_intake` не входит в subjective
  recall/will; само сохранение external evidence не является incorporation.

**Response 200 (короткий content):**
```json
{
  "action": "store",
  "memory_id": "uuid-новой-записи",
  "existing_id": null,
  "similarity": 0.42,
  "routed": false,
  "document_id": null,
  "chunks_count": null
}
```

**Response 200 (длинный content, store-routing — волна 19):**
```json
{
  "action": "store",
  "memory_id": "uuid-tail-memory",
  "existing_id": null,
  "similarity": null,
  "routed": true,
  "document_id": "uuid-virtual-document",
  "chunks_count": 3
}
```

Семантика `action`:
- `store` — memory создан, `memory_id` populated. При `routed=true`
  это tail-memory с `archive_ref` на `document_id`; gatekeeper
  пропущен (волна 19, ADR § 35.5).
- `merge` — поглощён existing (тот получил длинный новый content +
  embedding); `memory_id=null`, `existing_id` указывает на сохранившийся
  ряд.
- `supersede` — новый создан, `existing_id` — старый ряд (получил
  `superseded_by=new_id`); INSERT relation `supersedes`.
- `skip` — отсечено noise filter'ом (`content < STYX_SELECTIVE_NOISE_MIN_LENGTH`),
  `memory_id=null`.

При `routed=true`: `memory_id` указывает на tail-memory, `document_id`
— на virtual document'а в таблице `documents`, `chunks_count` — сколько
chunks (с embedding'ами) лежит в `chunks`. Auto-link применяется к
tail-memory; gatekeeper — нет.

**Errors:**
- 422 — content вне 1..500_000 (Pydantic upper-bound), либо
  неизвестный `kind`.
- 500 — CHECK violation `memories_content_length_check` если
  `STYX_STORE_ROUTING_ENABLED=0` И content > 2400 (routing отключён,
  ряд не помещается в legacy схему).
- 404 — `agent_id` не зарегистрирован.

**ENV (selective gatekeeper):**
- `STYX_SELECTIVE_ENABLED` (default `true`) — главный toggle. False →
  каждый writer пишет как раньше (action=store).
- `STYX_SELECTIVE_MERGE_THRESHOLD` (0.92), `_SUPERSEDE_THRESHOLD`
  (0.85), `_LEVENSHTEIN_THRESHOLD` (0.3).
- `STYX_SELECTIVE_NOISE_FILTER` (true), `_NOISE_MIN_LENGTH` (10).

**Auto-link (волна 18):** на ветках `store` и `supersede` после
gatekeeper'а сразу же находятся ближайшие соседи по embedding'у (cosine
distance ≤ 0.25, до 3 штук) и в `relations` пишется `related_to` ребро
от `memory_id` к каждому соседу. На `merge`/`skip` — нет (нет нового
ряда). Cross-agent: соседей ищет без agent_id фильтра — общий пул
знаний между всеми агентами в одном PG. Идемпотентно через UNIQUE
constraint в `relations`.

Также auto-link срабатывает для каждого user/assistant ряда в
legacy `/sync_turn` после embed-after-commit. Такие rows остаются доменом
`dialogue`; graph relation не делает их `subjective_trace` и не включает в
will/reconstruction.

**ENV (auto-link):**
- `STYX_AUTO_LINK_ENABLED` (default `true`) — главный toggle.
- `STYX_AUTO_LINK_MAX_DISTANCE` (0.25 → similarity ≥ 0.75),
  `_MAX_LINKS` (3).

**ENV (store-routing — волна 19):**
- `STYX_STORE_ROUTING_ENABLED` (default `true`) — главный toggle. False →
  длинный content падает с CHECK violation как до волны 19.
- `STYX_STORE_ROUTING_LIMIT` (default `2400`) — boundary chars; ≤ limit
  идёт в `memories` напрямую, > limit — в documents+chunks.
- `STYX_CHUNK_SIZE` (1600), `STYX_CHUNK_OVERLAP` (320) — параметры
  chunker'а.
- `STYX_STORE_ROUTING_SUMMARY_CHARS` (1500) — длина tail-memory
  summary; truncate стратегия с word-boundary, маркер `…` при
  truncate'е.

### `POST /relations/query`

Плоский фильтр-запрос по таблице `relations` (волна 21). Cross-agent:
без фильтра по `agent_id` (общий пул знаний между всеми агентами в
одном PG).

**Request:**
```json
{
  "agent_id": "agent_demo",
  "source_type": "memory",
  "source_id": "uuid-source",
  "target_type": "memory",
  "target_id": "uuid-target",
  "relation": "related_to",
  "limit": 50
}
```

Все фильтры опциональны. `limit` ∈ [1, 500] (default 50).

**Response 200:** `{"rows": [...]}` со списком `{id, source_type,
source_id, target_type, target_id, relation, weight, metadata,
created_at}`.

### `POST /graph/traverse`

Recursive CTE traversal от `entity_id`, depth ≤ 3, limit ≤ 20
(волна 21). Cross-agent — видит соседей всех агентов через рёбра
auto-link / Hebbian / supersedes / manual links.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "entity_id": "uuid",
  "entity_type": "memory",  
  "depth": 2,
  "relation_filter": "related_to",
  "limit": 20
}
```

`relation_filter` (опциональный) применяется в каждой ветке CTE — не
пропускает через рёбра другого типа между depth-уровнями. Сейчас
`entity_type` — только `memory`; после волны 19 расширится.

**Response 200:**
```json
{
  "root": {"id": "...", "type": "memory", "content_preview": "...", ...},
  "nodes": [
    {"id": "...", "type": "memory", "relation": "related_to",
     "direction": "outgoing", "depth": 1, "weight": 1.0,
     "content_preview": "..."},
    ...
  ]
}
```

**Errors:**
- 404 — entity не найден.
- 422 — depth/limit вне допустимых границ.

### `POST /link`

Manual edge insert (волна 21). Идемпотентен через UNIQUE constraint
(миграция 0004). Primary use — pipeline ingest (`/ingest_experience`
в волне 23) и debug.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "source_type": "memory",
  "source_id": "uuid",
  "target_type": "memory",
  "target_id": "uuid",
  "relation": "custom_label",
  "weight": 1.0,
  "metadata": {}
}
```

**Response 200:** `{"created": true}` если ребро создано, `false` если
уже существовало (no-op через `ON CONFLICT DO NOTHING`).

**Hebbian co-retrieval (волна 21):** на любом recall'е через
`/recall` или styx_recall tool с N≥2 results автоматически создаются
рёбра `relation='co_retrieved'` для всех C(N,2) пар. Initial weight
1.1; повторный recall тех же ids bump'ит weight на 0.1 до cap 2.0.
Cold links (last_reinforced > 14d) decay'ят в periodic-task на 0.05
раз в час до floor 1.0.

**ENV (Hebbian + decay):**
- `STYX_HEBBIAN_ENABLED` (default `true`) — главный toggle.
- `STYX_HEBBIAN_WEIGHT_BUMP` (0.1), `_INITIAL_WEIGHT` (1.1),
  `_WEIGHT_MAX` (2.0).
- `STYX_RELATION_DECAY_ENABLED` (default `true`),
  `_INTERVAL_S` (3600), `_RATE` (0.05), `_IDLE_DAYS` (14).

### `POST /search_archive`

Pull-канал к архиву (волна 20). FTS+vector hybrid query поверх
`documents`/`chunks` (миграции 0005+0006) и `memories WHERE role IN
('user','assistant')`. Pull-only — никогда не инжектится в context;
вызов через explicit tool на стороне Hermes-плагина (`styx_search_archive`)
либо OpenClaw-плагина.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "query": "что мы решили про gatekeeper",
  "scope": "all",
  "limit": 10,
  "date_from": "2026-04-01T00:00:00Z",
  "date_to": "2026-05-05T23:59:59Z",
  "snapshot_cycle_start": null
}
```

`scope` ∈ `documents` / `chunks` / `dialogue` / `all` (default `all`).

- `documents` — chunks search'нуты по hybrid score, затем grouped по
  `document_id` и stitched в regions (overlap из chunker'а удаляется).
  Region.score = max chunk score across stitched.
- `chunks` — top-K индивидуальных chunks без stitching'а (для точечных
  citation snippet'ов).
- `dialogue` — top-K реплик из `memories WHERE role IN
  ('user','assistant')`.
- `all` — fair-share interleave **`documents`+`dialogue`** (НЕ
  chunks): `[doc_0, dlg_0, doc_1, dlg_1, ...]`, slice `limit`.

`limit` — clamp `[1, search_archive_max_limit]`; default из
`STYX_SEARCH_ARCHIVE_DEFAULT_LIMIT` (10). `search_archive_max_limit`
— 50.

`snapshot_cycle_start: datetime | null` — опц. temporal isolation.
Если передан, фильтр `chunks.created_at <= cycle_start` и
`memories.created_at <= cycle_start`. По default не передаётся.

**Response 200:**
```json
{
  "results": [
    {
      "scope": "document",
      "text": "склеенный текст региона",
      "snippet": "первые 300 chars",
      "score": 0.87,
      "document_id": "uuid",
      "chunk_position": null,
      "chunk_positions": [0, 1, 2],
      "char_start": 0, "char_end": 1500,
      "memory_id": null, "role": null, "created_at": null
    },
    {
      "scope": "dialogue",
      "text": "реплика",
      "snippet": "реплика", "score": 0.62,
      "document_id": null, "chunk_position": null,
      "chunk_positions": null, "char_start": null, "char_end": null,
      "memory_id": "uuid", "role": "user",
      "created_at": "2026-05-04T18:30:00+00:00"
    }
  ],
  "total_matched": 2
}
```

`scope` поле — discriminator. Поля, нерелевантные для данного
scope, остаются `null`. `snippet = text[:300]` без highlight'а.

**Hybrid ranking:** `vector_weight × (1 - cosine) + bm25_weight ×
ts_rank(content_tsv, plainto_tsquery('simple', query), 32)`. Веса
адаптивные через `compute_weights(query)`: ≤ 2 words → 0.8/0.2; ≤ 4
words → 0.7/0.3; > 4 words → 0.6/0.4.

**agent_id isolation:** strict через `AgentScopedQueries`. Для
chunks — JOIN на `documents` по `agent_id`. Для dialogue —
`memories.agent_id` фильтр + `superseded_by IS NULL`.

**Errors:**
- 422 — invalid `scope` (не из 4 enum'ов) или Pydantic validation.
- 503 — agent core / embedder не initialized.

**ENV:**
- `STYX_SEARCH_ARCHIVE_DEFAULT_LIMIT` (10)
- `STYX_SEARCH_ARCHIVE_MAX_LIMIT` (50)
- `STYX_SEARCH_ARCHIVE_K_CANDIDATES_FACTOR` (8) — для `documents`-scope
  тянем `max(limit*factor, k_candidates_min)` chunks для stitching'а.
- `STYX_SEARCH_ARCHIVE_K_CANDIDATES_MIN` (80) — floor на k_candidates.

**Hermes tool wrapper:** `styx_search_archive` (через
`get_tool_schemas()` + `handle_tool_call`). LLM-видимые параметры:
`query`, `scope`, `limit`, `date_from`, `date_to`.
`snapshot_cycle_start` НЕ exposed в tool schema (internal parameter
для in-process callers).

### `POST /reinterpret`

Explicit reinterpret memory (волна 22). Агент явно переосмысляет
существующую memory: добавляет координату смысла, не переписывая
историю. memory_id сохраняется, граф цел. Cooldown 24h на memory.

**Enqueue-only:** route не ждёт LLM. Apply применяется через
`reinterpret_apply_sweeper` (раз в 30s) после закрытия turn'а агента
(write-gate из волны 14). Worst-case latency apply'а: ~30-90s.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "memory_id": "uuid",
  "new_understanding_text": "Что добавилось в понимании. 1-3 предложения.",
  "weight": 0.5
}
```

`weight` — опциональный blend weight в [0, 1] для embedding'ов.
None → default `STYX_REINTERPRET_BLEND_WEIGHT` (0.5). 0.5 =
равноправный микс prev+next; больше = новое сильнее тянет recall.

**Response 200 (queued):**
```json
{
  "status": "queued",
  "memory_id": "uuid",
  "task_id": "uuid",
  "application_id": 7,
  "message": "reinterpret queued; will apply once current turn closes and the sweeper runs (~30-60s)"
}
```

**Response 404 (memory_not_found):**
```json
{
  "detail": {
    "status": "memory_not_found",
    "memory_id": "uuid"
  }
}
```

**Response 409 (cooldown):**
```json
{
  "detail": {
    "status": "cooldown",
    "memory_id": "uuid",
    "next_available_at": "2026-05-06T12:00:00+00:00",
    "last_reinterpreted_at": "2026-05-05T12:00:00+00:00"
  }
}
```

**Response 409 (already_pending):** `pending_application_id`
populated; для memory уже есть pending_sleep application — повторный
enqueue заблокирован partial UNIQUE индексом.

**Response 422:** validation error (Pydantic) или невалидный UUID.
**Response 503:** core не initialized или `STYX_REINTERPRET_ENABLED=0`.

**Apply pipeline:**
1. HTTP enqueue → INSERT `llm_tasks` (`reinterpret_merge` task_type)
   + INSERT `reinterpret_applications` (status='pending_sleep')
   атомарно.
2. Worker drain task → handler читает memory.{content, embedding},
   LLM call qwen3:4b-local → `merged_text` или `skip`. Если skip=False:
   embed merged_text → `blend_embeddings(prev, next, weight)` +
   L2-norm. Result сохраняется в `llm_tasks.result`.
3. `reinterpret_apply_sweeper` (раз в 30s) — per-agent loop:
   `is_active(agent_id)` → fast-path skip; иначе для каждого
   pending_sleep + done-task: UPDATE memory.{content, embedding} +
   INSERT `memory_reinterpretations` (audit revision) + UPDATE
   applications status='applied'. Per-row `conn.transaction()` —
   atomic.

**ENV:**
- `STYX_REINTERPRET_ENABLED` (1) — включает HTTP route + apply-sweeper.
- `STYX_REINTERPRET_APPLY_TICK_S` (30) — period sweeper'а.
- `STYX_REINTERPRET_COOLDOWN_S` (86400) — cooldown 24h на memory.
- `STYX_REINTERPRET_BLEND_WEIGHT` (0.5) — default weight.

**Hermes tool wrapper:** `styx_reinterpret` (через
`get_tool_schemas()` + `handle_tool_call`). LLM-видимые параметры:
`memory_id`, `new_understanding_text`, `weight`. Возвращает
structured `{status, ...}` JSON, симметрично HTTP-ответу.

### `POST /ingest_experience`

Внешний канал для pipelines (волна 23) — AudioBox и future ingest
workers пишут в память агента через HTTP, не лезут в Postgres
напрямую. Идемпотентен по `content_hash`: повторный ingest того же
payload'а от того же агента возвращает существующий `memory_id` с
`deduplicated: true`, без побочных эффектов (embedding/metadata из
второго вызова игнорируются).

**Pipeline-канал — не subjective:**
- Selective gatekeeper НЕ применяется (gatekeeper только для
  subjective writers, D11 в waves/17).
- Auto-link НЕ применяется (для structural edges есть `POST /link`).
- Store-routing НЕ применяется (content ≤ 2400 chars; длинные доки —
  через OpenClaw plugin track).

**Request:**
```json
{
  "agent_id": "agent_demo",
  "content": "транскрипт записи",
  "kind": "fact",
  "kind_src": "experience_intake",
  "metadata": {"any": "user fields"},
  "importance_provisional": 0.5,
  "content_hash": "abc...64hex...",
  "pipeline_id": "audiobox",
  "pipeline_version": "v1.2",
  "content_ref": {"file_path": "/recordings/a.wav"}
}
```

`content` — 1..2400 chars (CHECK constraint
`memories_content_length_check`). `kind` — одно из
`{fact, episode, decision, concept, note}`. `kind_src` default
`"experience_intake"`.

**Hash priority:**
1. **Explicit `content_hash`** — pipeline сам контролирует политику.
2. **Auto-compute** из `(pipeline_id, pipeline_version, content_ref)`
   если все три заданы и `content_ref` не пуст. Hash =
   `sha256(canonicalize({pipeline_id, pipeline_version, content_ref}))`,
   ключи объектов сортируются рекурсивно.
3. **Иначе** — `content_hash=null`, partial UNIQUE индекс
   `memories_agent_content_hash_uniq` игнорирует NULL, idempotency не
   применяется (каждый INSERT новый ряд).

**Response 200:**
```json
{
  "memory_id": "uuid",
  "deduplicated": false,
  "content_hash": "<hex>|null"
}
```

`deduplicated=true` означает что ряд с этим `(agent_id, content_hash)`
уже существовал — `memory_id` указывает на existing.

**Atomic UPSERT pattern:**
```sql
INSERT INTO memories (agent_id, role, kind, kind_src, content,
                     embedding, metadata, content_hash)
VALUES (...)
ON CONFLICT (agent_id, content_hash) WHERE content_hash IS NOT NULL
   DO NOTHING
RETURNING id
```

При пустом RETURNING — SELECT existing по `(agent_id, content_hash)`.
ON CONFLICT vs SELECT+INSERT — race-safe: параллельные ingest'ы
одного payload'а не дадут unique_violation 23505.

**metadata enrichment:** `pipeline_id` / `pipeline_version` /
`content_ref` (если заданы) автомерж'аются в memory.metadata для
трассируемости:
```json
{
  ...user_metadata,
  "source": {"pipeline_id": "audiobox", "pipeline_version": "v1.2"},
  "content_ref": {"file_path": "/recordings/a.wav"}
}
```
User metadata имеет priority (явно переданные ключи не затираются).

**agent_id isolation:** UNIQUE constraint partial по
`(agent_id, content_hash)` — два агента с одинаковым hash имеют
независимые ряды.

**Errors:**
- 422 — `content` > 2400 / unknown `kind` / Pydantic validation.
- 503 — `STYX_INGEST_API_ENABLED=0` либо provider не initialize'нут.

**ENV:**
- `STYX_INGEST_API_ENABLED` (default `true`) — главный toggle.

**Hermes wrapper:** нет (pipeline-канал, LLM не вызывает; для
explicit edges используется `POST /link` который тоже не имеет
wrapper'а, симметрия).

### `POST /ingest_document`

File-ingest pipeline (волна 28 + Defect-fix A) — core читает файл по
абсолютному пути, парсит (PDF/DOCX/XLSX/Markdown/text), режет на
chunks через `route_long_content`, embed'ит, INSERT'ит document +
chunks. Документ-артефакт уходит в архив (`documents`+`chunks`),
доступен через `/search_archive`.

**Defect-fix A — маркер акта вместо «no tail-memory»:** документ ≠
subjective memory по инженерной границе Styx. В `memories` пишется
tail-memory с **маркером акта архивации** — «я положил в архив документ такого-то рода»
(тип / происхождение / о чём / ссылка `styx://store/<id>`), БЕЗ
содержания документа. Маркер — это сохранённый след акта. Раньше
(волна 28) tail-memory не создавалась вовсе.

**Defect-fix A — async ingest большого документа:** документ, который
chunker делит больше чем на `STYX_DOCUMENT_INGEST_ASYNC_CHUNK_
THRESHOLD` chunks (default 12), ingest'ится async — chunks
INSERT'ятся с `embedding=NULL`, embedding выполняется в worker pool
(task `document_chunk_embed`), endpoint возвращается быстро
(`chunks_embedded_inline=false`). Маркер акта embed'ится всегда
inline (один embed — дёшево).

**Lightweight plugin pattern (directive 2026-05-12):** plugin шлёт
один POST с маленьким JSON `{path}`, core делает всё (disk read +
parse + chunk + embed + INSERT). Multipart upload не используется.

**Pipeline-канал — не subjective** (симметрично `/ingest_experience`):
- Selective gatekeeper НЕ применяется.
- Auto-link НЕ применяется.
- Classifier-enqueue / sentiment hot-path НЕ применяются.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "path": "/var/lib/styx/uploads/spec.pdf",
  "source_ref": "support-ticket-#142",
  "visibility": "private",
  "metadata": {"uploaded_by": "agent_demo"},
  "content_hash": "optional-explicit-hash-override"
}
```

`path` — обязательный абсолютный путь. Поддерживаемые расширения:
`.pdf` / `.docx` / `.xlsx` / `.md` / `.markdown` / `.txt` / `.text`.
Остальные поля опциональны.

**Response 200:**
```json
{
  "document_id": "uuid",
  "deduplicated": false,
  "chunks_count": 3,
  "mime_type": "application/pdf",
  "original_name": "spec.pdf",
  "size_bytes": 12345,
  "char_count": 5000,
  "content_hash": "sha256-hex-64-chars",
  "act_marker_memory_id": "uuid",
  "chunks_embedded_inline": true
}
```

`deduplicated=true` — повторный ingest того же файла (matched
`(agent_id, content_hash)` через partial UNIQUE index
`uq_documents_agent_content_hash`); `document_id` указывает на
existing ряд, `chunks_count=0` (нет новых INSERT'ов),
`act_marker_memory_id=null` (новый маркер не создаётся — акт уже
зафиксирован при первом ingest'е).

`act_marker_memory_id` — id ровно одной короткой memory-маркера акта архивации
(Defect-fix A); она создаётся с `memory_domain=external_evidence` и
`line_eligible=false`. Тело документа остаётся только в `documents`+`chunks` и
не превращается в subjective trace. При dedup маркер не дублируется и поле
равно `null`. `chunks_embedded_inline=false` —
большой документ, chunks embed'ятся async в worker pool;
`/search_archive` найдёт документ после того как async-задача
отработает.

**Path validation pipeline (D10):**
1. Absolute path (`Path.is_absolute()`).
2. Resolve symlinks strictly (`Path.resolve(strict=True)`) — кидает
   если файл не существует.
3. Если `STYX_INGEST_DOC_ROOTS` непуст — resolved path должен
   начинаться с одного из roots (защита от symlink escape).
4. Size guard: `STYX_INGEST_DOC_MAX_BYTES` (default 50 MiB).

**mime detection (D11):** Расширение определяет canonical mime;
первые 8 байт проверяются как magic bytes для binary форматов
(PDF `%PDF-`, DOCX/XLSX `PK\x03\x04`). Mismatch → 422.

**content_hash:** SHA256 от file bytes (streaming через 1 MiB
блоки). Explicit override через request возможен. Partial UNIQUE
`uq_documents_agent_content_hash` WHERE NOT NULL обеспечивает
идемпотентность.

**Errors:**
- 422 — relative path, file not found, not a regular file, outside
  allowed roots, file too large, unsupported extension, mime
  mismatch, encrypted PDF, empty document (image-only PDF / blank
  file), malformed PDF/DOCX/XLSX.
- 503 — `STYX_INGEST_DOC_ENABLED=0` либо provider не initialize'нут.

**ENV:**
- `STYX_INGEST_DOC_ENABLED` (default `true`) — главный toggle.
- `STYX_INGEST_DOC_ROOTS` (default empty = lab mode) — colon-
  separated whitelist абсолютных директорий. Production:
  `STYX_INGEST_DOC_ROOTS=/var/lib/styx/docs:/var/lib/styx/uploads`.
- `STYX_INGEST_DOC_MAX_BYTES` (default `52428800` = 50 MiB).
- `STYX_DOCUMENT_INGEST_ASYNC_CHUNK_THRESHOLD` (default `12`) —
  документ с числом chunks больше порога ingest'ится async
  (Defect-fix A).

**Plugin wrappers (D14):** OpenClaw plugin `styx_ingest_document`
tool (factory + impl + lazy HTTP call). Hermes plugin —
`_handle_ingest_document` в provider'е + tool schema через core's
`get_tool_schemas`. Оба тонкие HTTP-обёртки к этому endpoint'у.

### `POST /dialogue/save`

Explicit ad-hoc save одной реплики (волна 24). Пишет в `memories`
с `role IN ('user','assistant')`, `memory_domain=dialogue` и
`line_eligible=false`. Основной auto-capture выполняет terminal
`/cognition/commit`; legacy callers используют `/sync_turn`. Этот route —
для programmatic explicit save (OpenClaw `dialogue_save` tool).

**Pipeline-канал — не subjective:**
- Auto-link НЕ применяется (D5 в waves/24, симметрия с `/ingest_experience`).
- Classifier-enqueue / sentiment hot-path legacy `/sync_turn` НЕ применяются.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "role": "user",
  "content": "явно сохранённая реплика",
  "session_id": "uuid|null",
  "metadata": {"hermes_session_idx": 12}
}
```

`role` — `'user'` либо `'assistant'`. `content` — 1..2400 chars.
`session_id` опц.: если задан — `upsert_session` идемпотентно перед
INSERT'ом, иначе FK NULL (session-list этот ряд не увидит).

**Response 200:**
```json
{"memory_id": "uuid"}
```

**Errors:**
- 422 — bad role / `content` > 2400 / Pydantic validation.
- 503 — `STYX_DIALOGUE_API_ENABLED=0` либо provider не initialize'нут.

### `POST /dialogue/search`

Hybrid (FTS+vector) либо pure-vector search поверх
`memories WHERE role IN ('user','assistant')` под `agent_id`
(cross-agent НЕТ, D13 в waves/24).

**Request:**
```json
{
  "agent_id": "agent_demo",
  "query": "postgres tuning",
  "session_id": "uuid|null",
  "after": "2026-04-01T00:00:00Z",
  "before": "2026-05-01T00:00:00Z",
  "semantic_only": false,
  "limit": 10
}
```

`semantic_only=false` (default) — hybrid через
`compute_weights(query)` (те же веса что `search_archive` dialogue-
scope). `semantic_only=true` — pure cosine, score = `1 - distance`
∈ [0..1]. `limit` clamp [1..50], default 10.

**Response 200:**
```json
{
  "results": [
    {
      "memory_id": "uuid",
      "role": "user",
      "content": "postgres performance tuning",
      "score": 0.91,
      "created_at": "2026-04-15T12:34:56Z",
      "session_id": "uuid|null"
    }
  ]
}
```

**Errors:**
- 422 — empty `query` / bad limit.
- 503 — disabled / not initialized.

### `POST /dialogue/recent`

Последние N реплик в chronological order (oldest first после
internal reverse). Без vector ranking'а — pure `ORDER BY seq DESC
LIMIT` + reverse в Python.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "session_id": "uuid|null",
  "before": "2026-05-01T00:00:00Z",
  "limit": 20
}
```

`limit` clamp [1..200], default 20.

**Response 200:**
```json
{
  "rows": [
    {
      "memory_id": "uuid",
      "role": "user",
      "content": "первая",
      "created_at": "2026-05-01T10:00:00Z",
      "session_id": "uuid|null"
    }
  ]
}
```

`role IN ('tool','system','summary')` отфильтровываются (SQL фильтр).

### `POST /dialogue/sessions`

List of sessions с counts + first/last_message_at, ORDER DESC по
last_message_at. Реплики без `session_id` (FK NULL) не учитываются.

**Request:**
```json
{"agent_id": "agent_demo", "limit": 10}
```

`limit` clamp [1..100], default 10.

**Response 200:**
```json
{
  "sessions": [
    {
      "session_id": "uuid",
      "message_count": 42,
      "first_message_at": "2026-05-01T10:00:00Z",
      "last_message_at": "2026-05-01T18:00:00Z"
    }
  ]
}
```

### `POST /dialogue/prepare_summary`

Готовит chronological transcript конкретной session для
summarizer-агента (LLM-driven summary — за пределами скоупа этого
route'а; здесь только подготовка текста).

**Request:**
```json
{"agent_id": "agent_demo", "session_id": "uuid", "limit": 200}
```

`session_id` обязателен (D9 в waves/24). `limit` clamp [1..1000],
default 200.

**Response 200:**
```json
{
  "session_id": "uuid",
  "message_count": 42,
  "first_message_at": "2026-05-01T10:00:00Z",
  "last_message_at": "2026-05-01T18:00:00Z",
  "transcript": "[2026-05-01 10:00:00] Human: ...\n[2026-05-01 10:00:30] Agent: ..."
}
```

Формат строк: `[YYYY-MM-DD HH:MM:SS] Speaker: content` (UTC,
без миллисекунд). Speaker mapping: `user → Human`, `assistant →
Agent`. Реплики `tool`/`system`/`summary` не попадают (SQL фильтр).

**Empty session:**
```json
{
  "session_id": "uuid",
  "message_count": 0,
  "first_message_at": null,
  "last_message_at": null,
  "transcript": ""
}
```

Не 404 — пустая session валидна (могла быть только что создана).

**ENV для всей dialogue surface:**
- `STYX_DIALOGUE_API_ENABLED` (default `true`) — главный toggle.
  При `false` все 5 routes отвечают 503.

**Hermes wrappers:**

Read-only три обёрнуты как LLM-tools в Styx-Hermes plugin (волна 24
follow-up):

- `styx_dialogue_search` — wrapper над `POST /dialogue/search`.
- `styx_dialogue_recent` — wrapper над `POST /dialogue/recent`.
- `styx_dialogue_prepare_summary` — wrapper над `POST /dialogue/prepare_summary`.

`POST /dialogue/save` — без Hermes wrapper'а: Hermes capture идёт через
`/cognition/commit`; explicit save — для plugin-канала.

`POST /dialogue/sessions` — без Hermes wrapper'а: административная
поверхность без LLM use case (list of UUIDs без UI бесполезен LLM).

OpenClaw plugin регистрирует все 5 routes как LLM-tools через HTTP.

### `POST /explain/decompose`

11-факторный breakdown скоринга для `(memory_id, query)`. Возвращает
`final_score`, `rank_in_result_set` и блок factors с объяснением
каждого множителя (base_match, recency_boost, frequency_boost,
lifecycle_factor, feedback_factor, importance_factor, diversity_bonus,
usage_factor, decay_factor, relevance, emotional_resonance).

**Request:**
```json
{
  "agent_id": "agent_demo",
  "memory_id": "uuid",
  "query": "что мы обсуждали",
  "top_k_limit": 10,
  "min_score": 0.45
}
```

`top_k_limit` clamp [1..200], default 10. `min_score` опц. — если
задан и `final_score < min_score`, возвращается
`not_returned_because.code = "below_min_score"`.

**Response 200:**
```json
{
  "mode": "decompose",
  "memory_id": "uuid",
  "kind": "fact",
  "query": "что мы обсуждали",
  "final_score": 0.523,
  "rank_in_result_set": 3,
  "top_k_limit": 10,
  "would_be_returned": true,
  "return_reason": "top_k",
  "not_returned_because": null,
  "factors": {
    "base_match": {"value": 0.7, "mode": "vector", ...},
    "recency_boost": {"value": 1.3, "rule": "< 1 day", "age_days": 0.4},
    "decay_factor": {"value": 0.99, "lambda_base": 0.005, ...},
    "...": "..."
  },
  "computed_at": "2026-05-05T12:00:00Z"
}
```

`not_returned_because.code` ∈ `{superseded, below_min_score, outside_top_k}`.
`return_reason` ∈ `{top_k, top_k_with_min_score}` либо `null`.

**Errors:**
- 404 — memory_id не найдено для этого agent_id (cross-agent scope).
- 422 — bad memory_id (не uuid) / empty query.
- 503 — `STYX_EXPLAIN_API_ENABLED=0`.

### `POST /explain/lifetime`

Lifecycle trace memory: importance lifecycle (provisional/final/llm_task
status), lifecycle state, access stats, recall_history, co-retrieval
links (relation='co_retrieved' Hebbian), decay projections.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "memory_id": "uuid",
  "include_recall_history": true,
  "recall_history_limit": 10,
  "prune_min_relevance": 0.1
}
```

`prune_min_relevance` опц. — если задан, считается
`decay.estimated_days_to_prune_threshold` (через закрытое выражение
`d = ln(relevance/threshold)/effective_lambda - age_days`).

**Response 200:**
```json
{
  "mode": "lifetime",
  "memory_id": "uuid",
  "content_preview": "...",
  "kind": "fact",
  "agent_id": "agent_demo",
  "visibility": "private",
  "created_at": "2026-04-30T10:00:00Z",
  "updated_at": "2026-04-30T10:00:00Z",
  "age_days": 5.2,
  "importance": {
    "provisional": 0.5,
    "final": 0.7,
    "effective": 0.7,
    "source": "final",
    "llm_task_status": "completed",
    "...": "..."
  },
  "lifecycle": {"current_state": "fresh", "multiplier": 1.0},
  "access": {
    "access_count": 3,
    "total_recall_events": 5,
    "avg_match_score": 0.62,
    "...": "..."
  },
  "decay": {
    "lambda_base": 0.005,
    "effective_lambda": 0.00325,
    "current_decay_factor": 0.983,
    "projected_decay_in_30d": 0.890,
    "estimated_days_to_prune_threshold": 211.5,
    "...": "..."
  },
  "recall_history": [
    {"matched_at": "...", "query_hash": "0xdeadbeef...", "match_score": 0.62}
  ],
  "co_retrieval_links": [
    {"target_memory_id": "uuid", "target_preview": "...", "weight": 1.5, "...": "..."}
  ],
  "causal_lineage": {
    "node": {
      "line_provenance": "validated_transform",
      "line_status": "active",
      "causal_node_hash": "sha256",
      "causal_node_kind": "reinterpretation",
      "causal_payload_version": "causal_node_v1",
      "causal_operation_id": "uuid"
    },
    "operation": {
      "operation_kind": "reinterpret",
      "status": "applied",
      "input_line_version": 7,
      "output_line_version": 8,
      "source_count": 1,
      "target_count": 1
    },
    "edges": [{
      "transform": "reinterpreted",
      "valid_from_line_version": 8,
      "valid_to_line_version": null,
      "edge_hash": "sha256"
    }],
    "tombstone": null
  },
  "computed_at": "2026-05-05T12:00:00Z"
}
```

`causal_lineage` содержит только технические operation/hash/version
coordinates; forgotten raw content через tombstone не восстанавливается.
Для legacy memory поле может содержать quarantined node без operation/edges
или быть `null`.

**Errors:**
- 404 — memory не найдено для agent_id.
- 422 — bad memory_id.
- 503 — disabled.

### `POST /explain/topK`

Top-K кандидатов для query'а с factor breakdown'ом. Возвращает items в score-DESC,
nu`ranks` 1..N + total_candidates_considered.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "query": "postgres tuning",
  "limit": 10,
  "kinds": ["fact", "decision"],
  "after": "2026-04-01T00:00:00Z",
  "before": null,
  "min_score": null,
  "include_factors": true
}
```

`limit` clamp [1..50], default 10. `kinds` опц. (subset валидных
kind'ов: fact/episode/decision/concept/note). `after`/`before` опц.
по `created_at`. `include_factors=false` — items без factor blocks
(быстрее).

**Response 200:**
```json
{
  "mode": "top_k",
  "query": "postgres tuning",
  "limit": 10,
  "total_candidates_considered": 137,
  "items": [
    {
      "memory_id": "uuid",
      "kind": "fact",
      "content_preview": "...",
      "final_score": 0.812,
      "rank": 1,
      "factors": {"base_match": {...}, "...": "..."}
    }
  ],
  "computed_at": "2026-05-05T12:00:00Z"
}
```

**Errors:**
- 422 — limit > 50 / empty query.
- 503 — disabled.

### `GET /analytics?agent_id=…`

Per-agent counts + global totals + pending indexing. Caller-scoped:
один агент в `agents`, без enumeration других (audit-fix v0.7).

`agent_id` обязателен в query string.

**Response 200:**
```json
{
  "agents": [{
    "agent_id": "agent_demo",
    "display_name": null,
    "memories_count": 1247,
    "memories_by_kind": {"fact": 800, "episode": 300, "decision": 147},
    "documents_count": 12,
    "chunks_count": 348,
    "dialogue_messages_count": 4521,
    "total_storage_bytes": 24518,
    "causal_graph": {
      "active_nodes": 14,
      "active_roots": 2,
      "superseded_nodes": 3,
      "forgotten_nodes": 2,
      "active_edges": 13,
      "rewired_edges": 1,
      "tombstones": 2,
      "pending_operations": 0,
      "failed_operations": 0
    }
  }],
  "global": {
    "total_memories": 1247,
    "total_documents": 12,
    "total_chunks": 348,
    "total_dialogue_messages": 4521,
    "total_relations": 8214,
    "total_storage_bytes": 24518,
    "database_size_bytes": 158000000
  },
  "pending_indexing": {
    "dialogue_messages": 0,
    "memories": 5,
    "chunks": 0,
    "oldest_pending_at": "2026-05-04T15:00:00Z"
  }
}
```

`display_name` всегда `null` — Styx не имеет таблицы `agents`.

`dialogue_messages` в `pending_indexing` всегда 0 — Styx не имеет
отдельной `dialogue_messages` таблицы (реплики живут в `memories`,
их pending count учитывается в `memories`).

`total_relations` — глобальный (cross-agent) — relations это shared
knowledge graph (§ 33.2 / § 34.1).

**Errors:**
- 422 — отсутствует `agent_id` query param.
- 503 — disabled.

### `POST /confirm_usage`

Explicit `used_in_output=true` маркер для последних recall_event'ов
указанных memory_ids. Cross-agent guard через JOIN на
`memories.agent_id` — recall_event чужого агента не апдейтится,
memory_id попадает в response.missing.

**Request:**
```json
{
  "agent_id": "agent_demo",
  "memory_ids": ["uuid1", "uuid2", "uuid3"]
}
```

`memory_ids` capped [1..100] в Pydantic. Дубликаты collapsed на
Python-стороне.

**Response 200:**
```json
{
  "updated": 2,
  "requested": 3,
  "missing": ["uuid3"]
}
```

`updated` — number of memory_ids которые имели подходящий recall_event
и были UPDATE'нуты. `missing` — те что не нашлись (либо memory не
существует, либо чужого агента, либо не было recall_event'а).

Идемпотентно — повторный call с тем же payload'ом возвращает то же
`updated` (RETURNING row не зависит от факта изменения значения).

**ENV для всей explain/analytics/confirm_usage surface:**
- `STYX_EXPLAIN_API_ENABLED` (default `true`) — главный toggle.
  При `false` все 5 routes отвечают 503.

**Hermes wrappers:** none (D10 в waves/25). Это observability surface
для оператора (CLI / Postman / future Grafana dashboard), не для LLM.

**Errors:**
- 422 — empty memory_ids / > 100 / bad uuid.
- 503 — disabled.

### `POST /maintenance/reembed`

Backfill / re-embed `memories.embedding` через HTTP (волна 31) — тот же
`run_reembed`, что и CLI `styx reembed` (волна 7e). Нужен host-агенту в
контейнере, который ходит к Styx только по HTTP (docker.sock не
примонтирован → CLI/`docker exec` недоступны): агент сам добивает
NULL-хвосты, а не только наблюдает счётчик `pending_indexing.memories`
в `/analytics`.

Sync-хендлер (FastAPI оффлоудит в threadpool) — rate-limited backfill-loop
не блокирует event loop. Конкурентность ограничена session-level advisory
lock'ом (key `9876543211`, отдельный от sweep `9876543210`): параллельные
вызовы не дублируют embed и не перегружают модель — второй получит
`skipped: true`.

**Scope — только memories.** chunks (`chunks.embedding IS NULL`) — отдельный
follow-up.

**Request** (все поля опциональны, паритет CLI):
```json
{
  "mode": "null_only",
  "agent_id": "agent_demo",
  "limit": null,
  "dry_run": false,
  "batch_size": 50,
  "rate_per_second": 5.0
}
```

- `mode` — `"null_only"` (default; только `embedding IS NULL`) | `"all"`
  (полный re-embed, например после смены модели).
- `agent_id` — `str | null`; `null` означает все агенты.
- `limit` — `int ≥ 0 | null`; ограничивает число обработанных рядов.
- `dry_run` — `bool` (default `false`); `true` возвращает `would_process`
  без UPDATE.
- `batch_size` — `int ≥ 1` (default 50) — cursor-pagination batch.
- `rate_per_second` — `float > 0` (default 5.0) — token-bucket лимит на
  вызовы модели эмбеддингов.

**Response 200:**
```json
{
  "processed": 79,
  "failed": 0,
  "would_process": 0,
  "dry_run": false,
  "elapsed_ms": 15234,
  "skipped": false
}
```

- `processed` — сколько рядов перезаписано embedding'ом (0 при `dry_run`
  или `skipped`).
- `failed` — embed/UPDATE упали на этих рядах (continue, не abort).
- `would_process` — прогноз при `dry_run` (иначе 0).
- `skipped` — `true` если advisory lock занят другим instance'ом; backfill
  не запускался.
- `elapsed_ms` — wall-clock хендлера (connect + embed-loop).

**Auth:** `Depends(require_auth)` — Bearer как у `/ingest_experience`
(mutating route, защита не слабее).

**Hermes wrapper:** нет (operational surface, не LLM-facing).

**Errors:**
- 401 — нет / неверный Bearer (при заданном `http_token`).
- 422 — Pydantic validation (например `rate_per_second: 0`, `mode` вне
  enum, `limit < 0`) либо `ValueError` из `run_reembed`.
- 503 — Postgres недоступен (`psycopg.OperationalError` при connect).

## Коды ошибок

- **400** — Pydantic schema validation fail / business validation
  (например, пустой `query` в `/recall`).
- **401** — auth fail (missing / invalid bearer).
- **404** — `agent_id` не зарегистрирован (нужен `/agent/initialize` first).
- **422** — Pydantic schema validation fail (FastAPI default).
- **500** — внутренняя ошибка (psycopg, etc.).
- **503** — daemon недоступен / Postgres down / inference down (на healthz/readyz).

## Examples

```bash
# Liveness
curl -s http://127.0.0.1:8788/healthz | jq .

# Initialize agent (loopback, без token)
curl -sX POST http://127.0.0.1:8788/agent/initialize \
  -H 'Content-Type: application/json' \
  -d '{"agent_id":"agent_demo","session_id":"sid-1","agent_identity":"agent_demo"}' \
  | jq .

# С bearer token
curl -sX POST http://styx-daemon:8788/recall \
  -H "Authorization: Bearer $STYX_HTTP_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"agent_id":"agent_demo","query":"что мы обсуждали"}' \
  | jq .
```

## Schema discovery

Полный JSON-Schema:
```bash
curl -s http://127.0.0.1:8788/openapi.json
```

Интерактивный Swagger UI: `http://127.0.0.1:8788/docs`.
