# Configuration

Полная карта ENV-переменных Styx. Все toggle'ы безопасно отключаются
(default — production-ready); пороги откалиброваны на
`embeddinggemma:300m-qat-q8_0` (768-dim) + `qwen3:4b-local`.

В таблицах ниже значение `default` — то, что применяется если переменная
не задана. Empty/unset поведение разное для разных типов:
- `bool` toggle'ы: `=0` → off, `=1`/unset → on (если default on).
- `int` / `float`: unset → default. Пустая строка обычно эквивалентна
  unset.

## Connectivity

| Var | Default | Назначение |
|---|---|---|
| `STYX_DATABASE_URL` | (required) | PostgreSQL DSN. Без него daemon не стартует. |
| `DATABASE_URL` | — | Fallback для `STYX_DATABASE_URL`. |
| `STYX_OLLAMA_URL` | `http://ollama:11434` | Ollama endpoint для embeddings. |
| `STYX_LLM_URL` | = `STYX_OLLAMA_URL` | Endpoint chat LLM для workers (qwen3 на той же Ollama). |
| `STYX_HTTP_BIND` | `127.0.0.1` | Address binding daemon'а. |
| `STYX_HTTP_PORT` | `8788` | Port HTTP API. |
| `STYX_HTTP_TOKEN` | — | Bearer-token для всех non-healthz routes. **Обязателен** если `STYX_HTTP_BIND` не loopback (daemon откажется стартовать иначе). |
| `STYX_SOCIAL_PRINCIPALS_FILE` | — | Путь к отдельному hash-only registry для `/social/*`. Unset отключает social surface deny-by-default. Не заменяет `STYX_HTTP_TOKEN`. |
| `STYX_SOCIAL_TOKEN` | — | Raw social credential только для Hermes-клиента; daemon его не читает. OpenClaw использует sensitive option `socialToken`. |
| `STYX_DAEMON_URL` | `http://127.0.0.1:8788` | URL daemon'а для plugin'ов. |
| `STYX_PG_POOL_MIN` | `1` | Минимум connection'ов в pool. |
| `STYX_PG_POOL_MAX` | `4` | Максимум connection'ов. |
| `STYX_SESSION_NAMESPACE` | `default` | Префикс для derived `agent_id` (изоляция инсталляций). |

### Social principal registry

Social routes требуют отдельный `X-Styx-Social-Token`. Его открытое значение
не хранится в конфиге: registry содержит только lowercase SHA-256 hash,
разрешённые локальные `agent_ids` и controlled capabilities:

```json
{
  "principals": [
    {
      "principal_id": "social-operator",
      "token_sha256": "<64 lowercase hex characters>",
      "agent_ids": ["agent_demo"],
      "capabilities": [
        "social:scope-admin",
        "social:attest",
        "social:encounter",
        "social:read"
      ]
    }
  ]
}
```

Registry загружается при старте daemon, ограничен 256 principals и должен
управляться оператором с файловыми permissions, исключающими чтение другими
пользователями. Неизвестные поля, невалидные hashes/capabilities и пустые
agent grants останавливают startup. Principal grant разрешает действовать от
имени конкретного локального agent, но не открывает social evidence другого
scope: для cross-principal visibility дополнительно нужен явный durable
`social_visibility_grant`. Token и путь registry не возвращаются API и не
должны попадать в логи.

Hermes-клиент принимает raw credential через `STYX_SOCIAL_TOKEN`; OpenClaw —
через sensitive plugin option `socialToken`. Оба посылают его только в
`X-Styx-Social-Token` на `/social/*`. Эти client-настройки не заменяют daemon
registry `STYX_SOCIAL_PRINCIPALS_FILE`. Для `trust_level=verified` Hermes и
OpenClaw дополнительно вычисляют `X-Styx-Social-Signature` как HMAC-SHA256
точных UTF-8 bytes JSON body тем же raw social credential. Daemon проверяет
подпись до записи и хранит только её SHA-256 coordinate; raw token/signature в
ledger не попадают. Этот HMAC доказывает владение предъявленным credential и
целостность request body, но не является независимой identity signature или
механизмом non-repudiation.

## Embeddings

### Выбор бэкенда инференса

Styx настраивает генерацию и эмбеддинги отдельно. Новая установка использует
встроенную модель GGUF и генерацию через хост. [Установка и офлайн-переход](OLLAMA_TO_LOCAL.md).
Для старых конфигураций без явно заданного бэкенда адрес `STYX_OLLAMA_URL`
сохраняет Ollama для обеих функций, а `STYX_LLM_URL` и `STYX_EMBEDDING_URL`
только для соответствующей функции. Явный выбор имеет приоритет. Для vLLM, SGLang, `llama-server` и других OpenAI-совместимых серверов
используйте режим `openai`. Передавайте точный URL базы API с нужным префиксом,
обычно `/v1`, и имя модели, под которым её выдаёт сервер.

| Переменная | Назначение |
|---|---|
| `STYX_LLM_BACKEND` | `host` по умолчанию (Hermes/OpenClaw), `ollama` или `openai` для прямого вызова. |
| `STYX_LLM_URL`, `STYX_LLM_MODEL` | Адрес API и модель для прямой генерации. |
| `STYX_LLM_API_KEY` | Необязательный Bearer для OpenAI-совместимого сервера генерации. |
| `STYX_LLM_JSON_FORMAT` | `json_schema` по умолчанию. `json_object` запрашивает JSON и добавляет схему в инструкции. `prompt` передаёт инструкцию и схему через текст. Styx проверяет результат обработки во всех режимах. |
| `STYX_EMBEDDING_BACKEND` | `local` по умолчанию, `ollama` или `openai` для HTTP. |
| `STYX_EMBEDDING_URL`, `STYX_EMBEDDING_MODEL` | Адрес API и модель для эмбеддингов. Для Ollama адрес по умолчанию берётся из `STYX_OLLAMA_URL`. |
| `STYX_EMBEDDING_API_KEY` | Необязательный Bearer для OpenAI-совместимого сервера эмбеддингов. |
| `STYX_HOST_MODEL_TOKENS` | JSON-объект `{"styx-agent-id":"токен исполнителя"}`. Каждый токен генерируется отдельно, в ASCII, длиной от 32 символов. Эти агенты используют хост независимо от режима по умолчанию. |

Модель эмбеддингов должна выдавать векторы текущей схемы Styx, 768 координат.
Перед сменой модели или её подготовки текста проверьте совместимость со
старыми векторами. При несовместимости нужен согласованный перенос памяти
и документных фрагментов. `reembed --all` пересчитывает только строки памяти.

Режим хоста использует встроенный воркер `styx daemon run`. В Hermes положите
токен в `STYX_HOST_MODEL_TOKEN` в secret scope выбранного профиля. Исполнитель
подключается при вызове хука активной сессии с привязанной памятью Styx. После
перезапуска он возобновит обработку при первом таком ходе. В OpenClaw укажите
`plugins.entries.styx.config.hostModelTokens` с ключами OpenClaw agent ID и
разрешите `plugins.entries.styx.llm.allowAgentIdOverride` для вызова модели
нужного агента из фонового сервиса. На стороне daemon ключом всегда служит
соответствующий **Styx agent ID** из `agentMapping`.

OpenClaw по умолчанию вызывает провайдера напрямую через SDK. Если агент
использует CLI или harness с доступным изолированным вызовом, поставьте
`plugins.entries.styx.config.hostModelExecution: isolated`. Styx передаёт
схему результата также в тексте запроса, поскольку возможности нативного
ограничения вывода зависят от выбранного рантайма.

Задания агента с токеном ждут подключения его исполнителя. Удаление агента
из `STYX_HOST_MODEL_TOKENS` переключает ещё не выполненные задачи на выбранный
прямой бэкенд после перезапуска daemon. При `STYX_LLM_BACKEND=host` настройте
исполнителей для всех активных агентов, которым нужна генерация. При облачной
модели фоновые вызовы могут передавать провайдеру подготовленные данные хода
и учитываются как дополнительные запросы к модели.

Для работы без Ollama настройте `local` или `openai` для эмбеддингов и `openai` или `host`
для генерации. Провайдеры, настроенные внутри Hermes или OpenClaw, также
могут использовать Ollama. `/readyz` показывает `embeddings`, `generation`
и число подключённых `host_executors_ready`.

| Var | Default | Назначение |
|---|---|---|
| `STYX_EMBEDDING_MODEL` | `embeddinggemma:300m-qat-q8_0` | Имя модели или абсолютный путь к совместимому GGUF. |
| `STYX_MODEL_DIR` | `~/.cache/styx/models` | Каталог весов по умолчанию, задаётся через окружение. |
| `STYX_EMBEDDING_DIM` | `768` | Размерность вектора. Должна совпадать с моделью. |
| `STYX_EMBEDDING_TIMEOUT_S` | `30` | Таймаут HTTP или ожидания доступа к локальной модели. Начатый нативный расчёт не прерывается. |

## LLM workers

| Var | Default | Назначение |
|---|---|---|
| `STYX_LLM_MODEL` | `qwen3:4b-local` | Модель для importance / classifier / consolidation / canonical act-residue handlers. |
| `STYX_LLM_TIMEOUT_S` | `60` | Таймаут chat-запроса. |
| `STYX_LLM_MAX_ATTEMPTS` | `2` | Retry на transient errors. |
| `STYX_LLM_RATE_LIMIT_CAPACITY` | `4` | Token-bucket capacity (защита Ollama от наплыва). |
| `STYX_LLM_RATE_LIMIT_REFILL_PER_S` | `1.0` | Refill rate token-bucket'а. |

## Recall

| Var | Default | Назначение |
|---|---|---|
| `STYX_RECALL_MIN_SCORE` | `0.32` | Composite-score cutoff в `recall_full` (откалиброван под embeddinggemma). |
| `STYX_RECALL_DIALOGUE_MIN_SCORE` | `0.6` | Отдельный порог для companion-mode dialogue recall (зарезервировано). |
| `STYX_RECALL_MEMORY_LIMIT` | `6` | Сколько memories максимум попадает в `recall_full` / salient-блок. |

## Salient injection (ContextEngine)

| Var | Default | Назначение |
|---|---|---|
| `STYX_SALIENT_ENABLED` | on | `=0` отключает inject салиента в `compress()` / `assemble()`. Bridge не configure'ится, payload возвращается head+tail. |
| `STYX_SALIENT_TIMEOUT_S` | `1.0` | Общий timeout на recall внутри `build_salient_block`. Превышение → skip salient (fail-open). |
| `STYX_SALIENT_MIN_QUERY_LEN` | `20` | Минимум длины last user message для запуска recall'а. |

## Drift detection (focus tracker)

| Var | Default | Назначение |
|---|---|---|
| `STYX_DRIFT_ENABLED` | on | `=0` отключает кэш salient'а — fresh recall каждый turn. |
| `STYX_DRIFT_THRESHOLD` | `0.4` | Cosine ниже = drift detected. |
| `STYX_FOCUS_WINDOW_SIZE` | `3` | K последних user-embed'ов в sliding centroid'е. |

## Legacy pre-LLM inject compatibility

| Var | Default | Назначение |
|---|---|---|
| `STYX_PRE_LLM_INJECT_ENABLED` | on | `=0` отключает hook целиком. |
| `STYX_SELF_STATE_ENABLED` | on | `=0` отключает только self_state channel. |
| `STYX_SELF_STATE_MIN_NORM` | `0.2` | Норма causal residue, ниже которой унаследованное состояние не создаёт cognitive posture само по себе. |
| `STYX_SELF_STATE_MAX_AGE_S` | `900.0` | Максимальный возраст активного residue для inject'а — safety net на случай мёртвого `styx-worker`; текущие явные сигналы хода всё равно учитываются. |

## Cognitive continuity

| Var | Default | Назначение |
|---|---|---|
| `STYX_COGNITION_MEMORY_FORMAT` | `full` | Формат памяти для новых ходов Hermes и OpenClaw. Значение `brief_v1` включает [компактное представление](HTTP_API.md#компактная-память) готовых проекций. Ключ в `styx.json` — `cognition_memory_format`. |
| `STYX_COGNITION_RECALL_LIMIT` | `8` | Максимум live eligible subjective traces в reconstruction одного fenced preturn; clamp 1..8. |
| `STYX_COGNITION_PENDING_LIMIT` | `16` | Совместимый верхний предел выдачи pending observations; clamp 1..16, effective hard cap snapshot/prompt — 4. |
| `STYX_COGNITION_OBSERVATION_PENDING_CAP` | `1024` | Per-agent backpressure bound durable observation inbox; clamp 1..100000. При достижении cap ingest возвращает `429` и `Retry-After`, не удаляя старые observations. |
| `STYX_COGNITION_READY_EVENT_CAP` | `1024` | Per-agent cap незавершённых readiness events; clamp 1..100000. |
| `STYX_COGNITION_READY_GLOBAL_CAP` | `100000` | Daemon-wide cap незавершённых readiness events; clamp 1..1000000. |
| `STYX_COGNITION_READY_CLAIM_LEASE_S` | `30` | Lease host claim; clamp 1..3600 секунд, после expiry event redeliverable. |
| `STYX_COGNITION_READY_CONSUMER_CLAIM_CAP` | `8` | Максимум одновременно claimed events одного stable consumer; clamp 1..128. |
| `STYX_COGNITION_READY_DISCARD_COOLDOWN_S` | `30` | Cooldown defer/discard redelivery; clamp 0..3600 секунд. |
| `STYX_COGNITION_SNAPSHOT_LEASE_S` | `60.0` | Lease snapshot/presentation в секундах; clamp 1..3600. Same-act retry по `host_key` использует тот же snapshot. После abandoned preturn и expiry непризнанные consequences снова доступны для at-least-once delivery; commit ack идемпотентен. |
| `STYX_COGNITION_REDUCTION_WAIT_S` | `0.35` | Bounded ожидание terminal reduction непосредственного predecessor перед preturn; clamp 0..5 s. По timeout запрос продолжается с явным `continuity_freshness`, stale не маскируется как current. `0` отключает ожидание. |
| `STYX_ACT_RESIDUE_RETRY_TICK_S` | `30.0` | Интервал sweeper-а, который reconciles retryable/crashed act-residue outcomes; clamp 1..3600 s. |
| `STYX_ACT_RESIDUE_MAX_ATTEMPTS` | `3` | Общий bounded budget reducer-а: initial attempt плюс retries; clamp 1..20. После исчерпания outcome становится `terminal_failure`. |

## Versioned causal graph и forgetting

Canonical consolidation/reinterpretation создают новый immutable node и
versioned edges; они не меняют validated residue in-place. Автоматическое
forgetting выключено по умолчанию. Оно рассматривает только старые idle
active nodes с embedding, низкой bounded relevance, готовым current carrier и
без активной emotional cause lease или незавершённой causal operation.

| Var | Default | Назначение |
|---|---|---|
| `STYX_CAUSAL_FORGETTING_ENABLED` | off | Явно включает conservative automatic forgetting. |
| `STYX_CAUSAL_FORGETTING_TICK_S` | `3600.0` | Интервал sweep; минимум 1 s. |
| `STYX_CAUSAL_FORGETTING_MIN_AGE_DAYS` | `90` | Минимальный возраст кандидата; минимум 1 день. |
| `STYX_CAUSAL_FORGETTING_MIN_IDLE_DAYS` | `30` | Минимум дней без доступа; минимум 1 день. |
| `STYX_CAUSAL_FORGETTING_RELEVANCE_CEILING` | `0.15` | Максимальная relevance кандидата; clamp 0..1. |
| `STYX_CAUSAL_FORGETTING_MAX_BATCH` | `2` | Максимум nodes одного agent-scoped operation; clamp 1..16, последняя active node не удаляется. |

## Causal affect / emotional baseline

| Var | Default | Назначение |
|---|---|---|
| `STYX_AFFECTIVE_TRANSITION_ENABLED` | on | `=0` отключает причинное наблюдение finalized turn. При выключении доступен legacy sentiment rollback path. |
| `STYX_AFFECTIVE_TRANSITION_TIMEOUT_S` | `8.0` | Жёсткий timeout одного fail-open наблюдения завершённого хода. |
| `STYX_SENTIMENT_ENABLED` | on | Используется только legacy rollback path, когда causal transition выключен. |
| `STYX_SENTIMENT_TIMEOUT_S` | `0.8` | Timeout legacy peer-only extractor. |
| `STYX_EMOTIONAL_TICK_INTERVAL_S` | `60` | Интервал periodic-task `emotional_tick` (decay + baseline EMA). |
| `STYX_BATCH_SENTIMENT_ENABLED` | on | `=0` отключает сохранение batch peer-signal evidence; signal никогда не применяется к agent state напрямую. |

## Classifier (post-hoc usage)

| Var | Default | Назначение |
|---|---|---|
| `STYX_CLASSIFIER_MIN_ASSISTANT_LENGTH` | `50` | Ниже этой длины assistant_content classifier не enqueue'ится. |
| `STYX_CLASSIFIER_MAX_RECALL_EVENTS_PER_TURN` | `20` | Лимит ids в payload одного classifier-task'а. |

## Hot-tier

| Var | Default | Назначение |
|---|---|---|
| `STYX_HOT_TIER_ENABLED` | on | `=0` отключает hot-tier — recall работает только с БД. |
| `STYX_HOT_TIER_TTL_S` | `300` | TTL записи в hot (5 мин). |
| `STYX_HOT_TIER_LRU_BOUND` | `100` | Максимум items в hot per process. |

## Eviction relevance

| Var | Default | Назначение |
|---|---|---|
| `STYX_EVICTION_RELEVANCE_ENABLED` | on | `=0` — eviction чисто recency-based (head + tail без middle). |
| `STYX_EVICTION_RELEVANCE_KEEP_K` | `2` | Сколько top pair-групп из middle сохраняется по cosine к focus centroid'у. |
| `STYX_EVICTION_RELEVANCE_THRESHOLD` | `0.4` | Floor cosine — группы ниже отбрасываются (симметрично drift threshold'у). |

## Working set persistence

| Var | Default | Назначение |
|---|---|---|
| `STYX_WORKING_SET_PERSISTENCE_ENABLED` | on | `=0` — focus_tracker / hot_tier не load'ятся при initialize, save-thread не стартует. |
| `STYX_WORKING_SET_SAVE_INTERVAL_S` | `30` | Период save tick в background thread'е. |
| `STYX_WORKING_SET_TTL_S` | `86400` | TTL persisted state'а — past возраста state дропается на load (cold start). |
| `STYX_TURN_STATE_TTL_S` | `60.0` | TTL inactivity для temporal isolation turn'а (safety net). |

## Selective gatekeeper (subjective writes)

| Var | Default | Назначение |
|---|---|---|
| `STYX_SELECTIVE_ENABLED` | on | `=0` — каждый writer пишет напрямую (action=store, без skip/merge/supersede). |
| `STYX_SELECTIVE_MERGE_THRESHOLD` | `0.92` | Cosine ≥ → merge в existing. |
| `STYX_SELECTIVE_SUPERSEDE_THRESHOLD` | `0.85` | Cosine ≥ + Levenshtein ratio > threshold → supersede. |
| `STYX_SELECTIVE_LEVENSHTEIN_THRESHOLD` | `0.3` | Минимум Levenshtein ratio для supersede ветки. |
| `STYX_SELECTIVE_NOISE_FILTER` | on | `=0` отключает фильтр коротких писаний. |
| `STYX_SELECTIVE_NOISE_MIN_LENGTH` | `10` | Content < этой длины → skip (если noise filter on). |

## Auto-link

| Var | Default | Назначение |
|---|---|---|
| `STYX_AUTO_LINK_ENABLED` | on | `=0` — никаких `related_to` рёбер при INSERT. |
| `STYX_AUTO_LINK_MAX_DISTANCE` | `0.25` | Cosine distance ≤ (= similarity ≥ 0.75) — кандидат для auto-link. |
| `STYX_AUTO_LINK_MAX_LINKS` | `3` | До скольких соседей подключаем на один INSERT. |

## Hebbian co-retrieval + relation decay

| Var | Default | Назначение |
|---|---|---|
| `STYX_HEBBIAN_ENABLED` | on | `=0` отключает создание `co_retrieved` рёбер при recall. |
| `STYX_HEBBIAN_INITIAL_WEIGHT` | `1.1` | Начальный weight нового co_retrieved ребра. |
| `STYX_HEBBIAN_WEIGHT_BUMP` | `0.1` | На сколько повышается weight при повторном recall'е. |
| `STYX_HEBBIAN_WEIGHT_MAX` | `2.0` | Cap weight'а. |
| `STYX_RELATION_DECAY_ENABLED` | on | `=0` отключает periodic decay. |
| `STYX_RELATION_DECAY_INTERVAL_S` | `3600` | Интервал sweep'а (1 час). |
| `STYX_RELATION_DECAY_RATE` | `0.05` | На сколько падает weight idle-ребра за tick. |
| `STYX_RELATION_DECAY_IDLE_DAYS` | `14` | Сколько дней без reinforce → idle. |

## Reinterpret

| Var | Default | Назначение |
|---|---|---|
| `STYX_REINTERPRET_ENABLED` | on | `=0` отключает route + apply-sweeper. |
| `STYX_REINTERPRET_APPLY_TICK_S` | `30` | Period sweeper'а. |
| `STYX_REINTERPRET_COOLDOWN_S` | `86400` | Cooldown на memory (24h). |
| `STYX_REINTERPRET_BLEND_WEIGHT` | `0.5` | Default weight для embedding blend. |

## Memory consolidation (cluster N→1)

| Var | Default | Назначение |
|---|---|---|
| `STYX_MEMORY_CONSOLIDATION_ENABLED` | on | `=0` отключает scheduler + apply-sweeper. |
| `STYX_MEMORY_CONSOLIDATION_TICK_S` | `3600` | Интервал scheduler tick'а. |
| `STYX_MEMORY_CONSOLIDATION_APPLY_TICK_S` | `30` | Интервал apply-sweeper'а. |
| `STYX_MEMORY_CONSOLIDATION_COSINE` | `0.88` | Cluster cosine threshold. |
| `STYX_MEMORY_CONSOLIDATION_MIN_SIZE` | `3` | Минимум memories в cluster'е. |
| `STYX_MEMORY_CONSOLIDATION_MAX_SIZE` | `8` | Максимум. |
| `STYX_MEMORY_CONSOLIDATION_WINDOW_DAYS` | `7` | Окно поиска кандидатов. |
| `STYX_MEMORY_CONSOLIDATION_WINDOW_TAIL_H` | `24` | Дополнительный tail-window. |
| `STYX_MEMORY_CONSOLIDATION_COOLDOWN_H` | `23` | Cooldown между consolidation'ами одного агента. |

## Dialogue batch consolidation

| Var | Default | Назначение |
|---|---|---|
| `STYX_BATCH_CONSOLIDATION_ENABLED` | on | `=0` отключает scheduler. |
| `STYX_BATCH_TICK_INTERVAL_S` | `60` | Период scheduler tick'а. |
| `STYX_BATCH_TRIGGER_MESSAGES` | `20` | Порог новых user/assistant memories для триггера batch'а. |
| `STYX_BATCH_TRIGGER_INTERVAL_S` | `1200` | Минимум секунд между двумя batch'ами одного агента (20 мин). |
| `STYX_BATCH_PERIOD_GAP_S` | `21600` | Пауза с последней реплики, после которой batch идёт без overlap'а (6 ч). |

## Lifecycle sweep

| Var | Default | Назначение |
|---|---|---|
| `STYX_SWEEP_INTERVAL_S` | `3600` | Интервал consolidation sweep (1 час). |
| `STYX_SWEEP_LOCK_TIMEOUT_S` | `1800` | Per-task statement_timeout (защита от длинных запросов). |

## Store-routing (long content → documents+chunks)

| Var | Default | Назначение |
|---|---|---|
| `STYX_STORE_ROUTING_ENABLED` | on | `=0` — длинный content падает с CHECK violation как до волны 19. |
| `STYX_STORE_ROUTING_LIMIT` | `2400` | Boundary chars; ≤ limit идёт в `memories`, > limit — в documents+chunks. |
| `STYX_STORE_ROUTING_SUMMARY_CHARS` | `1500` | Длина tail-memory summary. |
| `STYX_CHUNK_SIZE` | `1600` | Размер chunk'а в symbols. |
| `STYX_CHUNK_OVERLAP` | `320` | Overlap между chunks для smoothing границ. |

## Search archive

| Var | Default | Назначение |
|---|---|---|
| `STYX_SEARCH_ARCHIVE_DEFAULT_LIMIT` | `10` | Default limit response'а. |
| `STYX_SEARCH_ARCHIVE_MAX_LIMIT` | `50` | Hard cap. |
| `STYX_SEARCH_ARCHIVE_K_CANDIDATES_FACTOR` | `8` | Сколько chunks подтянуть для stitching'а (factor × limit). |
| `STYX_SEARCH_ARCHIVE_K_CANDIDATES_MIN` | `80` | Floor на k_candidates. |

## Ingest API (pipelines)

| Var | Default | Назначение |
|---|---|---|
| `STYX_INGEST_API_ENABLED` | on | `=0` → `POST /ingest_experience` отвечает 503. |
| `STYX_INGEST_DOC_ENABLED` | on | `=0` → `POST /ingest_document` отвечает 503. |
| `STYX_INGEST_DOC_ROOTS` | (empty) | Colon-separated whitelist абсолютных директорий. Production: `/var/lib/styx/docs:/var/lib/styx/uploads`. Empty = lab mode (любой path). |
| `STYX_INGEST_DOC_MAX_BYTES` | `52428800` | Hard cap размера файла (50 MiB). |

> **OpenClaw media-store.** Когда OpenClaw plugin перехватывает
> вложения turn'а, он шлёт `/ingest_document` path-mode'ом на файлы
> из media-store OpenClaw (`media://inbound/...`). Демон читает файл
> **с диска сам** — байты по HTTP не передаются. Отсюда happy-path
> documents-канала зависит от **двух** условий:
> 1. styx-daemon и OpenClaw-хост видят media-root по **идентичному
>    абсолютному пути** (общая ФС / общий volume) — иначе `422 file
>    not found`;
> 2. если `STYX_INGEST_DOC_ROOTS` непуст, директория media-store
>    **обязана быть в whitelist** — иначе resolved path не пройдёт
>    проверку и `/ingest_document` вернёт `422 path outside allowed
>    roots`. В lab mode (пустой whitelist) этого ограничения нет.
>
> Полный deploy-runbook по обоим условиям — `docs/DEPLOYMENT.md`
> § 4.4 «Общий media-root (documents-канал OpenClaw)».

## Dialogue routes

| Var | Default | Назначение |
|---|---|---|
| `STYX_DIALOGUE_API_ENABLED` | on | `=0` → все 5 `/dialogue/*` routes отвечают 503. |

## Explain / analytics / confirm_usage

| Var | Default | Назначение |
|---|---|---|
| `STYX_EXPLAIN_API_ENABLED` | on | `=0` → все 5 observability routes отвечают 503. |

## Memory markers (taxonomy)

Canonical automatic preturn использует фиксированную обёртку
`<styx-cognitive-continuity>` для всего fenced envelope. Таблица ниже —
настраиваемые explicit-tool channels и compatibility taxonomy;
`<styx-salient>` и `<styx-self-state>` относятся к legacy automatic paths,
а не к primary Wave 37 contract.

| Var | Default | Назначение |
|---|---|---|
| `STYX_TAG_SALIENT` | `salient` | Имя channel'а в обёртке `<styx-{name}>`. |
| `STYX_TAG_RECALL` | `recall` | Override `<styx-recall>` тега. |
| `STYX_TAG_ARCHIVE` | `archive` | Override `<styx-archive>` тега. |
| `STYX_TAG_DIALOGUE` | `dialogue` | Override `<styx-dialogue>` тега. |
| `STYX_TAG_RELATIONS` | `relations` | Override `<styx-relations>` тега. |
| `STYX_TAG_EXPLAIN` | `explain` | Override `<styx-explain>` тега. |
| `STYX_TAG_WORKING_SET` | `working-set` | Override `<styx-working-set>` тега. |
| `STYX_FAMILY_BLOCK_RE` | (computed) | Regex для wholesale sanitize всех `<styx-*>` блоков. Обычно не override'ится. |
| `STYX_LEGACY_BLOCK_RE` | (computed) | Regex для legacy `<styx>` (без channel). Sanitize backwards-compat. |

## Healthz / readyz

| Var | Default | Назначение |
|---|---|---|
| `STYX_HEALTHZ_PORT` | `8788` | Port для `/healthz` + `/readyz`. `=0` отключает HTTP-сервер healthz. |
| `STYX_HEALTHZ_BIND` | `127.0.0.1` | Bind interface (в Docker — `0.0.0.0`). |
| `STYX_HEALTHZ_LIVENESS_THRESHOLD_S` | `120` | Возраст последней main-loop итерации старше → `/healthz` 503. |
| `STYX_HEALTHZ_READINESS_THRESHOLD_S` | `300` | Возраст drain-progress старше → `/readyz` 503. |

## Logging

| Var | Default | Назначение |
|---|---|---|
| `STYX_LOG_FORMAT` | `text` | `text` (для dev) или `json` (для production / vector / fluentbit). |
| `STYX_LOG_LEVEL` | `INFO` | `INFO` / `DEBUG` / `WARNING`. |
| `STYX_WIRE_LOG_RAW` | off | `=1` записывает payload-slice в wire-log на INFO. Только debug, privacy off. |

## Hermes integration

| Var | Default | Назначение |
|---|---|---|
| `STYX_ALLOW_HERMES_HOME` | off | `=1` снимает path-traversal guard в `styx-hermes-setup` для нестандартных путей (Docker, `/opt/...`). |
| `HERMES_PATH` | — | Путь к Hermes checkout'у для dev/test (если Hermes не установлен через pip). |

## Версия

| Var | Default | Назначение |
|---|---|---|
| `STYX_VERSION` | (auto) | Override version string в `/healthz` response. Обычно подбирается из package metadata. |
