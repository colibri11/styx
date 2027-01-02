# Styx — Deployment Runbook

Инструкция по установке Styx в production (актуальные версии пакетов —
[`CHANGELOG.md`](../CHANGELOG.md)). Архитектура изменилась относительно 0.1.0 — теперь это два пакета и
три процесса:

- **`styx-core`** — host-agnostic ядро + HTTP API daemon
- **`styx-hermes`** — тонкий plugin для Hermes Agent (HTTP клиент)
- **PostgreSQL** с pgvector. Эмбеддинги вычисляются внутри daemon.

Полный архитектурный контекст — `.design/host-agnostic-split-v1.md`
(если есть в чекауте) и `docs/HTTP_API.md`.

## 0. Breaking changes при апгрейде

<a id="will-sources"></a>

### v1.0.34 — источники свидетельств и уверенность

В этом выпуске используются `styx-core 1.17.0`, `styx-hermes 1.11.6` и расширение OpenClaw `0.9.4`. При переходе с v1.0.33 нужна миграция схемы с `0018` на `0019`.

Перед запуском нового worker приостановите запись, сохраните резервную копию и выполните `styx migrate`. Миграция `0019_world_source.sql` расширяет допустимые значения аспекта в `world_evidence`. Проверка ограничения требует блокировки таблицы. История и прежние снимки сохраняются. Обновите daemon и worker вместе. Первое чтение перестроит производный кэш. Настройки моделей и сна сохраняются. Для отката учитывайте, что прежнее ядро не читает новые значения `source` и `same_event`. После записи таких данных потребуется совместимая версия либо восстановление резервной копии.

Для текущих исходников используйте [Hermes Agent v1.1.3](https://github.com/NousResearch/hermes-agent/releases/tag/v1.1.3) (`2973acab88a1`). При явном переопределении `HERMES_IMAGE` проверьте также локальный файл окружения. Новый отчёт Hermes о предварительном поиске может показывать `no_match` для Styx при успешной передаче контекста через `pre_llm_call`.

<a id="will-inertia"></a>

### v1.0.33 — влияние проверенных решений на волю

1. При переходе с v1.0.32 сохраните схему `0018`, модели, расписание сна и историю. Для более ранних версий сначала выполните применимые шаги ниже, включая `styx migrate`.
2. Обновите daemon и worker до `styx-core 1.16.0`, соответствующий адаптер до `styx-hermes 1.11.5` или плагина OpenClaw `0.9.3`. Перезапустите обновлённые компоненты вместе. Старый worker не распознаёт новые виды связей и снимки с `experience_context`.
3. Проверьте `/healthz` и [проекцию воли](WILL.md#как-получить-метрику). Для готовой линии ожидаются `causal_carrier_v4` и `causal_continuation_v4`. При первом чтении ядро обновит производный кэш. Поле `inertia` может отсутствовать до появления опыта с проверяемым исходом и явного конфликта.
4. Перед откатом завершите ходы и редукции со снимками v3. Верните предыдущие версии компонентов вместе. Старое ядро не учитывает новые связи при расчёте направления.

<a id="will-recovery"></a>

### v1.0.32 — восстановление проекции воли

1. Сделайте резервную копию и приостановите запись в Styx. Обновите daemon и worker вместе до `styx-core 1.15.0`. Выполните `styx migrate` один раз. Миграция `0018_act_recovery.sql` добавляет таблицу аудита и индексы. На большой базе предусмотрите время на построение индексов.
2. Установите `styx-hermes 1.11.4` в окружениях Hermes и отдельного исполнителя, если он используется. Для OpenClaw пересоберите расширение `0.9.2`. Перезапустите обновлённые процессы. Настройки моделей и расписание сна сохраняются.
3. Проверьте `/healthz` и [метрику инициализированного профиля](WILL.md#как-получить-метрику). Для готовой проекции ожидаются `causal_carrier_v4` и `causal_continuation_v2`. Первый запрос обновляет производный кэш. Уже выданные снимки не пересчитываются. Для отката верните предыдущие пакеты вместе. Перед откатом завершите начатые повторы и ходы со снимками v2, которые старый редуктор не понимает. Сохраните журнал аудита.

#### Повтор отдельной редукции

Команду запускает оператор с прямым доступом к базе Styx. Проверьте, что `STYX_DATABASE_URL` указывает на нужную базу. При отсутствии переменной CLI использует `DATABASE_URL`. Начните с копии. Восстановление изменяет дальнейшую память агента. Чтение метрики, установка и сон не подтверждают повтор автоматически.

```sh
styx will-recovery --agent-id "$AGENT_ID"
styx will-recovery --agent-id "$AGENT_ID" --act-id "$ACT_ID"
```

Оба варианта открывают транзакцию только для чтения. В отчёте перечислены UUID актов, число зависимых ходов, предыдущих попыток и готовых заданий, причина блокировки либо одноразовый план `plan`. Текст запроса и идентификаторы сеансов исключены. Оценка `estimated_model_calls_before_retries` предполагает по одному запросу к редуктору на доступный акт. Проверки могут остановить работу до вызова модели. Штатные повторы worker и провайдера, вычисление эмбеддингов и последующая обработка памяти могут потребовать дополнительных вызовов.

Если отказ изолирован, его можно оставить в журнале. Перед повтором устраните причину отказа. Начинайте с родителя. При `parent_terminal_failure` проверьте `parent_act_id`. Дождитесь `applied` или `no_residue` и получите свежий план для потомка. При изменившихся входных данных, отсутствии проверяемых зависимостей или необходимости использовать сегодняшнюю линию для старого акта команда отказывается от повтора. Не меняйте статусы вручную.

```sh
styx will-recovery --agent-id "$AGENT_ID" --act-id "$ACT_ID" --apply "$PLAN"
```

Один вызов подтверждает один акт. Команда повторно проверяет план под блокировкой профиля, записывает прежний исход в `act_recovery_audit` и создаёт задание штатного редуктора в одной транзакции. Предыдущая запись очереди сохраняется. `queued` означает постановку в очередь. `already_applied` означает, что это подтверждение уже принято. Для устаревшего плана запросите новый отчёт. После работы worker повторно проверьте отчёт и причины в `diagnostics`. Восстановление редукции не устраняет независимые проблемы графа или неоднозначность цитат.

### v1.0.31 — непрерывность памяти после сна

При переходе с v1.0.30 обновите daemon и worker до `styx-core 1.14.1`. Для Hermes установите `styx-hermes 1.11.3` в окружениях агента и отдельного исполнителя, если он используется. Перезапустите обновлённые процессы. Оставьте плагин OpenClaw `0.9.1`, схему БД 0017, настройки моделей и расписание сна.

При первом чтении новой версии Styx пересчитает производный кэш по сохранённым связям. Для готовой проекции нового хода проверьте `carrier_version` со значением `causal_carrier_v3`. Уже выданные снимки сохраняют прежнюю версию. Повторная консолидация для обновления кэша не нужна.

### v1.0.30 — вектор воли и редукция памяти

Обновите daemon и worker вместе до `styx-core 1.14.0`. Оба процесса должны понимать новое поле снимка. Для Hermes установите `styx-hermes 1.11.2`, включая отдельный исполнитель, если он используется. Для OpenClaw пересоберите расширение `0.9.1`. Перезапустите обновлённые процессы. При переходе с v1.0.29 сохраняются схема БД 0017, расписание сна и настройки моделей.

[Вектор воли](WILL.md) рассчитывается локально. Старые снимки можно воспроизводить без нового поля. Сохранение связи с `@self` действует при последующих преобразованиях памяти. Ранее потерянные связи автоматически не восстанавливаются.

### v1.0.29 — оценка важности

Обновите daemon и worker до `styx-core 1.13.1`, а плагин Hermes и отдельный исполнитель, если он используется, до `styx-hermes 1.11.1`. Перезапустите обновлённые процессы. При переходе с v1.0.28 миграция базы не требуется. Сохраните схему 0017, OpenClaw 0.9.0, настройки моделей и расписание. При включённом сне учитывайте [один возможный дополнительный запрос за цикл на агента](SLEEP.md#повтор-оценки-важности).

### v1.0.28 — память об объектах мира

Сделайте резервную копию базы, остановите обработку новых ходов и обновите daemon и worker
до `styx-core 1.13.0`. Выполните `styx migrate` один раз до запуска новой версии.
Миграция `0017_world.sql` добавляет таблицы и необязательное поле снимка.
Адаптер Hermes обновите до `1.11.0`. OpenClaw `0.9.0` принимает тот же блок через preturn.
Оставьте действующие назначения моделей и расписание сна. Инструкция по [переносу
исходных файлов профиля](WORLD.md) применима только при явном выборе владельца.

### v1.0.27 — потребность во сне и продолжение работы

Обновите ядро и worker до 1.12.0, адаптер Hermes до 1.10.0 и [расширение OpenClaw](../extensions/styx/README.md) до 0.9.0. Сохраните `STYX_SLEEP`, настройки моделей и схему 0016. Для автоматического продолжения в Hermes проверьте разрешение профиля `plugins.entries.styx.allow_gateway_injection`. Условия доставки и действия при прерывании описаны в [руководстве по сну](SLEEP.md).

### v1.0.26 — расписание сна и модели памяти

Обновите `styx-core` и `styx-hermes` вместе. Схема остаётся 0016.
[Расписание сна, модели и запуск без сеанса](SLEEP.md) настраиваются отдельно.
Существующие установки продолжают работать без изменения расписания.
Если используете отдельный процесс, проверьте его доступность до завершения
перехода. Для OpenClaw достаточно обновить daemon.

### v1.0.25 — Hermes v1.1.2 и OpenClaw 2026.12.23

Обновите адаптер Hermes вместе с хостом, чтобы согласовать размер вставки
с окном модели. Для OpenClaw [пересоберите и подключите расширение](../extensions/styx/README.md)
из отдельного каталога без `node_modules`. Сохраните привязку движка контекста
Styx. Для записи через `commitTurn` дополнительные права на сообщения
при сжатии и сбросе сессии не требуются. Схема Styx остаётся 0016.

[Hermes v1.1.2](https://github.com/NousResearch/hermes-agent/releases/tag/v1.1.2) ·
[OpenClaw 2026.12.23](https://github.com/openclaw/openclaw/blob/v2026.12.23/CHANGELOG/2026.12.23.md)

### v1.0.24 — пропуск циклических планов консолидации

Обновите ядро до 1.10.1 и пакет Hermes до 1.8.6. При обновлении с v1.0.23
без смены модели и бэкенда миграция БД и пересчёт векторов не требуются.
Следующий проход обработчика проверит ожидающие заявки. Заявки со статусом
`skipped` оставьте в этом состоянии.

### v1.0.23 — переход на встроенную модель

Для базы с векторами выполните [офлайн-переход](OLLAMA_TO_LOCAL.md)
до запуска daemon. Для новой базы достаточно установить движок, веса и
токены исполнителей. Схема 0016 сохраняется.

### v1.0.22 — активная память и привязка актов

Обновите ядро до 1.9.0, Hermes до 1.8.4 и расширение OpenClaw до 0.8.2.
При обновлении с v1.0.21 схема остаётся на 0016. Сохраните снимки
незавершённых ходов. Оба хоста продолжают работу при таймауте по умолчанию.
Параметр `require_fresh` описан в [HTTP API](HTTP_API.md).
Перед откатом завершите очередь новым редуктором. Предыдущая версия
не поддерживает ссылки `trace` в результатах редукции.

### v1.0.21 — исправление чтения ветвящегося причинного графа

Состав: `styx-core 1.8.1`, `styx-hermes 1.8.3`, OpenClaw plugin `0.8.1`.

Для исправления `ActReductionConflict` при границе графа больше четырёх узлов
обновите ядро и выполните `styx migrate`: миграция
`0016_act_reduction_frontier.sql` разрешает сохранять до 64 предшественников
в журнале редукций, как уже допускают `line_state` и `memories`.
Лимит новых остатков одного акта остаётся равным четырём. Миграция меняет
только проверку ограничения; сохранённые узлы и связи не обрезаются.

### Hermes 1.0.3 / OpenClaw 2026.12.10

Подготовлен релиз `v1.0.20`: `styx-core 1.8.0`, `styx-hermes 1.8.2`,
OpenClaw plugin `0.8.1`. Проверены exact source Hermes и npm runtime OpenClaw.
При обновлении с `v1.0.19` выполните `styx migrate`: релиз включает
`0015_embedding_migrations.sql`. Фоновую смену модели эмбеддингов запускайте
отдельно через `styx embedding-migration`; она не включается автоматически.

Используйте `styx-hermes >=1.8.2` вместе с Hermes `v1.0.3`: старый
адаптер хранит active agent/client в общих переменных процесса и несовместим
с multiplexing нескольких профилей. Новый адаптер выбирает память,
snapshot/ancestry state и credentials в пределах текущего profile home.
Attach остаётся отдельным явным действием для каждого нужного профиля.
`styx.json` с `daemon_url` читается из home этого профиля; `STYX_HTTP_TOKEN`
и отдельный `STYX_SOCIAL_TOKEN` задавайте в его secret scope. Нельзя
рассчитывать на process-global `.env` как credential другого профиля.

Hermes владеет cache TTL/keep-alive и compaction; Styx не подменяет эти
механизмы. `compression.checkpoint_required: true` по-прежнему требует
checkpoint API v2, которого Styx не объявляет. Прямые transport registrations
нуждаются в restart Hermes после обновления или отключения плагина.

OpenClaw plugin `>=0.8.0` требует Gateway/SDK `>=2026.12.5` и Node
`>=24.16.0 <25 || >=26.1.0`. Обновите host Node до установки npm-пакета;
официальный Docker image уже содержит подходящий Node. Новые optional
`activeTurnProjection`/`requestCompaction` не включаются этим обновлением:
Styx сохраняет проверенный durable `commitTurn` lifecycle и роли хостов.
Для локального bind-mounted плагина сохраните managed запись командой
`openclaw plugins install --link --force --accept-capabilities <path>` до
старта Gateway: bare `plugins.load.paths` не сохраняет provenance и
capability acceptance. `--link --force` подтверждает выбранный локальный
источник, не копирует и не перезаписывает его. Нужен свободный диск для
source capture (не менее 512 MiB) и recovery copies Doctor.
Новых миграций Styx для этого перехода нет. Перед обновлением хостов
сохраните их собственные конфигурации и transcript stores; откат host SQLite
после его миграций требует отдельного плана.

Проверяемые upstream источники:
[Hermes release](https://github.com/NousResearch/hermes-agent/releases/tag/v1.0.3),
[MemoryProvider contract](https://github.com/NousResearch/hermes-agent/blob/v1.0.3/agent/memory_provider.py),
[OpenClaw release](https://github.com/openclaw/openclaw/releases/tag/v2026.12.10).

### Текущий переход: causal continuity и migrations 0009–0014

Core и оба host adapter'а нужно обновлять как один rollout. Миграция
`0009_cognitive_continuity.sql`:

- классифицирует `memories` в `dialogue`, `external_evidence` и
  `subjective_trace`, добавляет обязательный guard `line_eligible`;
- создаёт append-only cognitive acts, ordered actions, consequence inbox,
  fenced snapshots и отдельную typed `memory_lineage`;
- создаёт versioned `line_state`/`will_projections`; любое изменение live
  eligible subjective trace транзакционно помечает projection dirty;
- сохраняет UUID и archive/search поверхности существующих rows.

Следующая additive migration `0010_act_residue_carrier.sql`:

- вводит agent-scoped outcome ledger каждого terminal act со статусами
  `pending|running|applied|no_residue|retryable|terminal_failure`;
- добавляет reducer provenance/evidence/causal coordinates к memories и
  quarantine для legacy/unknown rows;
- добавляет root/frontier и exact coverage/status/carrier поля, а также
  invalidation по всем causal coordinates;
- создаёт bounded retry/outbox guards. Queue payload содержит только
  координаты и digest, без raw dialogue.

Migration `0011_durable_observations.sql` эволюционирует существующий inbox
без второй конкурирующей очереди:

- добавляет immutable source idempotency, source stream/sequence, controlled
  difference kind и preliminary reducer provenance;
- разрешает observation прийти до act и поздно разрешает optional
  agent-scoped action coordinates, не объявляя correlation доказанной
  причинностью;
- замораживает exact presented payload/hash/version; один observation не имеет
  двух активных leases, а omitted rows остаются pending;
- вводит authenticated `POST /cognition/observations`, queue age/count
  observability и per-agent backpressure.

Migration `0013_ready_events_model_provenance.sql` добавляет host-neutral
readiness ledger и typed execution provenance. Ready event — только сигнал о
наличии внешнего различия, не намерение и не разрешение на model/tool call.
Host явно claim/resolve'ит lease с stable consumer id; Styx не запускает
background wake loop. `endpoint_id` в provenance — alias, URL/IP/credentials
запрещены; provider/model не участвуют в causal identity.

Migration `0012_causal_rewiring.sql` переводит validated subjective line на
versioned causal DAG:

- canonical nodes становятся immutable; consolidation и reinterpretation
  создают новый `validated_transform`, а не меняют исходный content;
- `causal_operations` и versioned `memory_lineage` фиксируют exact input/root,
  source coverage, active edge interval и идемпотентный outcome;
- forgetting сначала пишет content-free tombstone, затем атомарно закрывает
  старые edges и создаёт deterministic nearest-retained rewiring;
- существующие Wave 38 residues аттестуются content-addressed backfill-ом,
  прежние transforms остаются quarantined, root/frontier пересчитываются;
- carrier-v1 cache инвалидируется и перестраивается из полного active
  node+edge snapshot по carrier v2.

Migration `0014_social_attestations.sql` добавляет отдельный agent-scoped
social ledger: actors, scopes, encounters, append-only attestations,
versioned pair projections, exact-target visibility grants, их append-only
revocation audit и delivery receipts. Он не
создаёт глобальный статус личности/сознания и не переносит generic knowledge
graph relations в social state. Никакой backfill из текста, classifier output,
actor или encounter не выполняется: attestation всегда отдельный явный act.

`STYX_CAUSAL_FORGETTING_ENABLED=0` остаётся безопасным default. Включать его
следует только после проверки нового carrier на реальных данных и выбора
retention thresholds из `docs/CONFIGURATION.md`; отсутствие embedding,
активная emotional cause lease или stale/degraded projection запрещают
автоматическое забывание.

Новый host path — `/cognition/preturn` перед model call и ровно один
`/cognition/commit` после завершения tool loop. Commit несёт finalized channel
projection, ordered `call|result|error`, `host_key`, declared parent и
`snapshot_token`. Legacy commit принимает до 32 явных consequences; canonical
future-world feedback приходит отдельно через `/cognition/observations` уже
как короткое предварительно редуцированное различие.
`result`/`error`, уже увиденный моделью в том же tool loop, остаётся ordered
journal evidence и не переиздаётся следующему акту как новое последствие.
Каждый terminal commit в той же транзакции получает ровно один reduction
outcome; canonical reducer асинхронно выводит 0..4 evidence-bound residues и
атомарно обновляет causal root/frontier и whole-line carrier.
Observations выдаются snapshot'у по lease, consumed только terminal
act'ом с этим token и после истечения lease снова доступны, если snapshot был
брошен. Поэтому доставка recoverable at-least-once, а acknowledgement и retry
того же act идемпотентны; поздний commit истёкшего snapshot не подтверждает
повторную presentation, exactly-once при падении host не обещается.
Идентичный retry commit возвращает `duplicate=true`; изменённый bounded
request под тем же `host_key` возвращает `409`. Legacy
writers используются только если новый endpoint вернул `404`; не на timeout,
auth, validation или `5xx`.

Рекомендуемый порядок rollout:

1. Сделать обычный backup PostgreSQL и остановить host writes либо перевести
   gateway'и в maintenance.
2. Обновить checkout/пакеты, затем выполнить `.venv/bin/styx migrate` один раз.
3. Перезапустить `styx-daemon`; reducer handler и retry sweeper работают в том
   же процессе. Проверить `/healthz` и наличие обоих cognition paths в
   `/openapi.json`, включая `/cognition/observations`. Проверить, что
   `/analytics?agent_id=...` содержит causal graph counters, а ready carrier
   сообщает `causal_carrier_v4`.
4. Если нужен social API, до старта daemon подготовить отдельный registry с
   `principal_id`, SHA-256 hash токена, точными `agent_ids` и минимальными
   capabilities. Хранить файл вне checkout с доступом только service account,
   указать `STYX_SOCIAL_PRINCIPALS_FILE` и перезапустить daemon. Без registry
   `/social/*` должен отвечать `404`; registry перечитывается только при старте.
5. Обновить `styx-hermes` и OpenClaw plugin, затем перезапустить host
   процессы. Не оставлять mixed-version fallback постоянным режимом.
6. Выполнить два последовательных хода с tool result. Для Hermes передавать
   физический `host_key` уже в preturn; OpenClaw v2026.12.5 сам доставляет
   accepted advancement key через durable `commitTurn` outbox. Commit должен
   вернуть `reduction_id` и status; второй preturn — явные
   `continuity_freshness` и carrier status. Same-act tool result не должен
   появиться в `observations`. Отдельно опубликованный post-act observation
   должен пройти lease/consumption. Повтор commit с тем же body возвращает
   `duplicate=true`, а с изменённым body — `409` без новых rows.

Social credential передаётся только явно авторизованному client: Hermes читает
`STYX_SOCIAL_TOKEN`, OpenClaw — sensitive option `socialToken`. Он не равен
`STYX_HTTP_TOKEN` и посылается только заголовком `X-Styx-Social-Token` на
`/social/*`. Не сохраняйте raw token в registry, tracked compose/config,
command history или diagnostics. Verified attestation clients автоматически
добавляют HMAC-SHA256 exact-body подпись в `X-Styx-Social-Signature`; daemon
не принимает `trust_level=verified` без валидной подписи. Это подтверждение
владения credential и целостности body, а не независимая identity signature
или non-repudiation.

Перед включением cross-principal delivery проверьте deny-by-default path:

- owner registry grant разрешает только заявленные agent/capability;
- transfer имеет отдельный неистёкший и неотозванный visibility grant на
  точный evidence id либо actor pair;
- owner-only `/social/explain` возвращает только coordinates/counts/projections без
  labels, summaries и raw evidence;
- `/social/deliver` создаёт ровно один receipt и observation при одинаковом
  retry, пока grant и scope остаются действующими, но ничего не внедряет
  напрямую в cognitive carrier. Authority проверяется до receipt replay:
  expiry, revoke или dissolution закрывают и exact retry старого key.

Для мониторинга используйте owner-authorized `/social/explain` либо
закрытый операторский SQL. Обычный `/analytics` намеренно не содержит social
counts/status. Не экспортируйте `private_label`, summaries, token hashes,
evidence refs или identity coordinates в общие metrics/logs.

OpenClaw-плагин требует v2026.12.5: `assemble` сохраняет rich messages и строит
session-fenced snapshot, а `commitTurn` атомарно и идемпотентно продвигает
принятый transcript turn. Hooks `agent_end`/`before_prompt_build` для finality
не используются.

Схема additive, но откат только binaries на старый writer после `0012`
семантически
небезопасен: legacy writer не поддерживает immutable canonical nodes,
operation ledger и versioned edges.
Для rollback возвращайте согласованный snapshot БД либо сохраняйте новый core
до завершения обратной миграции данных.
После начала social writes rollback на binary без `0014` не удаляет новые
таблицы, но прекращает их обслуживание и delivery; сначала остановите social
clients и сохраните ledger/receipts для последующего совместимого возврата.

### Исторический переход: causal affect continuity и migration 0008

Миграция `0008_emotional_evidence.sql` добавила `emotional_events` и
provenance-колонки. Она не объявляет старые rows достоверным evidence: legacy
provenance остаётся `NULL`.

- `STYX_AFFECTIVE_TRANSITION_ENABLED=0` отключает causal observer. Только в
  этом режиме `STYX_SENTIMENT_ENABLED` возвращает peer-only rollback path.
- `STYX_AFFECTIVE_TRANSITION_TIMEOUT_S` (default `8.0`) ограничивает один
  fail-open model-call. Ошибка observer не роняет durable cognitive act.
- Для OpenClaw требуется версия не ниже `2026.12.5`; старые hook permissions
  для causal finality больше не нужны.

### Историческое изменение 1.0.7

**styx-core 1.0.7 (волна 35, ADR § 58, 2026-07-01) — переименование
pre-LLM emotional-канала.** Если на этом деплое (например, действующий
Hermes-профиль) когда-либо выставлялись любые из этих ENV —
**они больше не читаются, вообще:**

- `STYX_PRE_LLM_PEER_VAD_ENABLED`
- `STYX_PEER_VAD_MIN_NORM`
- `STYX_PEER_VAD_TTL_S`

Канал `channel_peer_vad` был полностью заменён на `channel_self_state`.
В 1.1.0 его собственная семантика дополнительно изменена: вместо описательной
эмоциональной фразы он передаёт cognitive posture. Это не deprecated-алиас — старые имена не работают ни
как fallback, ни как no-op-предупреждение, они просто ничего не
конфигурируют. Эквиваленты для миграции конфига:

| Было (не читается) | Стало |
|---|---|
| `STYX_PRE_LLM_PEER_VAD_ENABLED` | `STYX_SELF_STATE_ENABLED` |
| `STYX_PEER_VAD_MIN_NORM` | `STYX_SELF_STATE_MIN_NORM` (тот же дефолт `0.2`) |
| `STYX_PEER_VAD_TTL_S` (default `60.0`, «окно свежести реакции») | `STYX_SELF_STATE_MAX_AGE_S` (default `900.0`, **другая семантика** — safety net на мёртвый `styx-worker`, не freshness-окно; см. `docs/CONFIGURATION.md`) |

Если ни одна из старых переменных не выставлялась явно (типичный
случай — все три жили на дефолтах) — апгрейд безопасен, действие не
требуется. Полный список текущих ENV — `docs/CONFIGURATION.md`.

## 1. Prerequisites

| Компонент | Версия | Зачем |
|---|---|---|
| Hermes Agent | точный tag `v1.1.3` | Проверенный canonical cognition host-контракт |
| PostgreSQL | 18+ с расширением `pgvector` | Long-tier memories + working_set persistence |
| styx-core[local] | из lock-файла | Встроенная EmbeddingGemma, 768 координат |
| Python | 3.11+ | Для `styx-core` daemon (минимальный slim Python) |
| `uv` | 0.5+ | Установка пакетов (стандарт workspace) |

Postgres инициализирован:
```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Для генерации настройте [исполнителя хоста](CONFIGURATION.md#выбор-бэкенда-инференса).

## 2. Install

### 2.1. Hermes Agent

Для canonical `/cognition/{preturn,commit}` deployment установите точно Hermes
Agent tag `v1.1.3`. Docker-путь ниже пинит официальный
образ `nousresearch/hermes-agent:v1.1.3`; host-install должен быть закреплён
на том же релизе, а не следовать `main` или непинованному installer channel.

Upstream installer поддерживает pin через `--branch`; до attach Styx проверьте
его canonical version output:
```bash
curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh \
  | bash -s -- --branch v1.1.3
hermes --version
# Сверьте release tag и image/source revision: см. pins ниже.
```

После установки `hermes` доступен в `$PATH`, `~/.hermes/` создан как
`$HERMES_HOME`.

Более старые Hermes не являются canonical cognition deployment. Их можно
временно оставить только как документированный degraded legacy/mixed-version
lane: legacy preturn/sync/affect surfaces не дают атомарный fenced envelope,
recoverable consequence lease и полный terminal action feedback. Успешный
legacy fallback не считается проверкой семантики Wave 37.

### 2.2. Styx (workspace из git checkout)

```bash
cd /path/to/styx
uv sync --all-packages --extra local
.venv/bin/styx embedding-model --download
```

`uv sync` ставит и `styx-core`, и `styx-hermes` как editable из workspace.
Проверить что обе команды доступны:
```bash
.venv/bin/styx --help
.venv/bin/styx-hermes-setup --help
```

### 2.3. Hermes integration shim

Скопировать `styx-memory` shim в `$HERMES_HOME/plugins/`:
```bash
.venv/bin/styx-hermes-setup --hermes-home ~/.hermes
```

Это путь для **host-деплоя** (без Docker). В Docker-образе shim **bundled**
в `/opt/hermes/plugins/memory/styx-memory/` (см. § 7.1), отдельная установка
не нужна.

General plugin (`styx`) подхватывается через entry-point `hermes_agent.plugins`
из pip-установки — отдельного shim'а не требует.

### 2.4. Hermes config.yaml

```yaml
memory:
  provider: styx-memory

plugins:
  enabled:
    - styx
```

Для подключения Styx как провайдера памяти достаточно `memory.provider: styx-memory`
и `styx` в списке `plugins.enabled`. На Hermes 1.0 память для текущего хода
передаётся через `pre_llm_call`, который получает единый блок из
`/cognition/preturn`. Hermes добавляет его в запрос к модели и сам управляет
компрессией окна.

Эти ключи на профиль выставляет идемпотентная команда
`styx-hermes-setup --attach` (см. § 4.7) — это **предпочтительный** способ
подключения профиля; ручная правка YAML — альтернатива. (`--attach` также
снимает legacy `context.engine: styx`, оставшийся от прежних версий.) Под
текущей моделью config **не патчится автоматически** при старте контейнера
(авто-bootstrap ретайрен, см. § 7.1): чистая установка оставляет все профили
на штатной памяти Hermes, пока их явно не подключат через `--attach`.

#### Лимит вставки памяти Styx

Для профилей, которым нужен весь бюджет Styx в **16 000 символов**, добавьте
в `config.yaml` каждого целевого профиля Hermes:

```yaml
hooks:
  output_spill:
    max_chars: 16000
```

Если `hooks.output_spill` уже есть, измените только `max_chars`. В Docker
правьте конфигурацию профиля на постоянном томе Hermes. Лимит применяется
отдельно к выводу каждого хука профиля, поэтому увеличение затронет также
другие хуки этого профиля. Оставьте механизм ограничения включённым.

В Hermes v1.1.3 лимит по умолчанию зависит от окна модели. Вне активной
сессии Styx использует безопасный минимум 8 000 символов. Явный лимит
профиля имеет приоритет. Верхняя граница Styx остаётся 16 000 символов. Начиная со Styx
`v1.0.19` адаптер `1.8.1` и ядро `1.7.2` согласуют этот лимит при сборке
вставки. При обновлении сначала замените `styx-daemon`, затем обновите
адаптер и перезапустите Hermes штатным способом для вашего деплоя.
Значение `16000` подходит и для уже развёрнутого `v1.0.18`, чтобы Hermes
передал подготовленную Styx вставку без сокращения до превью.

На стенде проверьте запрос с синтетической вставкой больше 10 000 символов.
При лимите 16 000 в запросе к модели должны быть полный блок с закрывающим
тегом `</styx-cognitive-continuity>` и его данные вместо превью. Для возврата к
стандартному лимиту восстановите прежнее значение или удалите `max_chars`.

## 3. Database setup

```bash
export STYX_DATABASE_URL="postgresql://user:pass@host:5432/styx"
.venv/bin/styx migrate
```

Идемпотентно — повторный вызов ничего не пересоздаёт.

## 4. Three-process deploy

### 4.1. styx-daemon

Запускается отдельным процессом (systemd unit / docker container):
```bash
export STYX_DATABASE_URL="postgresql://user:pass@host:5432/styx"
export STYX_EMBEDDING_BACKEND=local STYX_LLM_BACKEND=host
: "${STYX_HOST_MODEL_TOKENS:?Configure a host executor first}"
export STYX_HTTP_BIND="127.0.0.1"   # или 0.0.0.0 для удалённого Hermes
export STYX_HTTP_TOKEN="$(openssl rand -hex 32)"  # обязательно если bind != loopback
.venv/bin/styx daemon run
```

Проверка: `curl http://127.0.0.1:8788/healthz`.

Loopback rule: если `STYX_HTTP_BIND` не loopback и `STYX_HTTP_TOKEN`
пустой — daemon **не стартует**.

### 4.2. Hermes (с styx plugin)

```bash
export STYX_DAEMON_URL="http://127.0.0.1:8788"
export STYX_HTTP_TOKEN="<тот же что у daemon>"
hermes
```

`styx_hermes` plugin при старте сделает `POST /agent/initialize` к daemon'у.
Если daemon недоступен — Hermes упадёт с понятной ошибкой.

### 4.3. PostgreSQL и локальная модель

Daemon получает `STYX_DATABASE_URL` и доступ на чтение к `STYX_MODEL_DIR`.
Хостам достаточно HTTP-доступа к daemon. Проверьте `/readyz` после подключения исполнителя.

### 4.4. Общий media-root (documents-канал OpenClaw)

Обязательно при использовании OpenClaw plugin'а с документами-вложениями
(fix cdc5221 часть A — documents-канал).

Когда OpenClaw runtime получает вложение, он сохраняет файл в свой
media-store (`<config-dir>/media/inbound/<id>`) и в turn-текст
вставляет маркер `[media attached: media://inbound/<id>]`. Styx
OpenClaw plugin (`media-attachments.ts`) перехватывает маркер,
резолвит его в **абсолютный путь файла** и шлёт этот путь в
`POST /ingest_document` (path-mode) к styx-daemon. Демон **читает
файл с диска сам** — он не получает байты по HTTP.

Отсюда два жёстких требования к deploy:

1. **Общий media-root по идентичному абсолютному пути.** styx-daemon
   и OpenClaw-хост обязаны видеть директорию media-store по одному и
   тому же абсолютному пути. Если они на одной машине / в одном
   контейнере — условие выполнено само. Если в разных контейнерах —
   смонтируйте один volume в оба по идентичному `target` (см.
   `docker/docker-compose.test.yml`: named volume `styx-openclaw-media`
   → `/home/node/.openclaw/media` в openclaw-сервисах и в styx-daemon).
   Если пути расходятся — `/ingest_document` вернёт `422 file not
   found`.

2. **Media-root в `STYX_INGEST_DOC_ROOTS`.** Если whitelist непуст,
   директория media-store обязана быть в нём (resolved path
   проверяется через `relative_to`). Иначе — `422 path outside
   allowed roots`. Подробности про сам whitelist —
   `docs/CONFIGURATION.md` § «Ingest API (pipelines)».

happy-path documents-канала зависит **от обоих** условий. При сбое
ingest'а вложение деградирует безопасно: маркер остаётся в turn-тексте,
реплика уходит дневник-каналом как обычное сообщение (нарезается при
длине свыше лимита) — документ не теряется молча, но и не
архивируется. Чтобы документы реально попадали в архив
(`documents`+`chunks`), оба условия должны быть выполнены.

### 4.5. Периодический reembed (обязательный шаг эксплуатации)

Styx **не добивает `embedding IS NULL` автоматически** — воркера-комплитера
в daemon нет (reembed по дизайну — on-demand утилита). Хвосты длинных ходов
(inline embed-after-commit ограничен `message_split_inline_embed_cap`,
default 4) копятся с `embedding = NULL` и **не находятся семантическим
поиском**, пока их не реембедить. Авто-драйвер внутри daemon — open
follow-up; **пока backfill драйвится снаружи, и это надо настроить при
деплое.**

Поставь периодический прогон внешним планировщиком (cron / systemd timer),
например раз в 10 минут:

```bash
# host-агент / любой клиент с доступом к daemon по HTTP (styx-core ≥ 1.0.2):
*/10 * * * * curl -fsS -X POST http://127.0.0.1:8788/maintenance/reembed \
  -H "Authorization: Bearer $STYX_HTTP_TOKEN" \
  -H "Content-Type: application/json" -d '{"mode":"null_only"}' >/dev/null

# либо на хосте с доступом к процессу/контейнеру daemon'а — тем же cron'ом:
# */10 * * * * /path/to/.venv/bin/styx reembed
```

Перехлёст расписания безопасен: параллельные вызовы взаимоисключаются
session-level advisory lock'ом → лишний вернёт `{"skipped":true}`, двойного
embed'а нет. `--all` / `{"mode":"all"}` пересчитывает памяти в активном
пространстве каждого агента. Для смены модели используйте миграцию ниже.
Контракт эндпоинта —
`docs/HTTP_API.md` § `POST /maintenance/reembed`.

#### Фоновая смена модели эмбеддингов

Примените миграцию БД `0015_embedding_migrations.sql`. Сохраните действующие
`STYX_EMBEDDING_*` как профиль `default` и добавьте кандидат в окружение CLI
и daemon. Ниже показана настройка OpenAI-совместимого сервера с выходом в
768 координат.

```bash
export STYX_EMBEDDING_PROFILES='{"next":{"backend":"openai","url":"http://embeddings:8000/v1","model":"embedding-model","revision":"pinned-build","api_key_env":"NEXT_EMBEDDING_API_KEY"}}'
styx embedding-migration start --agent-id AGENT --target next
styx embedding-migration status --agent-id AGENT
```

`api_key_env` указывает имя переменной с ключом и опционален для сервера без
авторизации. Профиль с `backend: "ollama"` также поддерживается. Имя модели,
endpoint и ревизию запланированного профиля сохраняйте до завершения работы.

Daemon пересчитывает активные следы и свежие записи в первую очередь. Он
берёт по одному элементу, по умолчанию раз в две секунды, пропускает работу
при недавних запросах, занятых задачах инференса или при минутной нагрузке
выше `0.65` на доступное CPU. Порог регулирует `STYX_EMBEDDING_BACKFILL_LOAD_LIMIT`,
интервал — `STYX_EMBEDDING_BACKFILL_INTERVAL_S`. Для внешнего сервера держите
интервал с запасом по его нагрузке. При таймауте, ответе `429` или другой
временной недоступности daemon делает паузу для этого эмбеддера. Ошибка
отдельной записи откладывает её и позволяет очереди продолжить пересчёт.
Доступны `pause`, `resume` и `cancel`
с тем же `--agent-id`. Прогресс сохранён в PostgreSQL, повторный `start` с тем
же профилем обновляет список пропущенных или изменившихся записей.

Когда очередь пуста, остановите daemon и отдельные воркеры на этой БД. В
коротком окне обслуживания выполните `styx embedding-migration activate
--agent-id AGENT` из окружения с теми же профилями, затем запустите Styx.
Команда повторно проверяет полноту и актуальность векторов памяти и документов,
переключает только выбранного агента одной транзакцией и освежает его рабочие
кэши. При незавершённой миграции повторите `start`, запустите daemon для
досчёта и повторите активацию после остановки.

Для возврата к предыдущей модели начните миграцию с именем прежнего профиля
(`default` для исходного). Подходящие старые векторы будут переиспользованы.
После досчёта записей, появившихся или изменившихся после переключения,
выполните `activate` в таком же окне обслуживания.

### 4.6. Переименование агента (`styx rename-agent`)

Админская миграционная операция (styx-core ≥ 1.0.3): переименовать
`agent_id` по всем agent-scoped таблицам. Нужна, в частности, при
переносе agent-scoped памяти в Styx, чтобы накопленные данные смотрели под
именем Hermes-профиля (`agent_identity` = имя профиля), — выравнивание
`agent_id` под Hermes-профили перед миграцией.

```bash
# сухой прогон — counts по таблицам, БД не трогается:
.venv/bin/styx rename-agent old-id new-profile-name --dry-run

# реальное переименование (одна транзакция; --yes для docker exec / скриптов):
docker exec -e STYX_DATABASE_URL="$STYX_DATABASE_URL" styx-daemon \
  styx rename-agent old-id new-profile-name --yes
```

Список таблиц вычисляется из `information_schema` в рантайме (новые
agent_id-таблицы покрываются автоматически). UUID'ы не меняются —
эмбеддинги, граф и переосмысления остаются нетронутыми; cross-agent
рёбра сохраняются. `new` не должен уже существовать (collision-refuse —
слияние агентов не поддержано).

**Операционная оговорка:** это прямая запись в БД. Если daemon в этот
момент держит in-memory state агента `old`
(focus_tracker / hot_tier / working_set), он осиротеет — выполняй на
**неактивном** агенте либо рестартни daemon после. Для агентов, ещё не
обслуживаемых styx-daemon (например на старом фронтенде), это безопасно.

### 4.7. Multi-agent Hermes — привязка профилей к Styx

**Модель.** Каждый Hermes-профиль = отдельный агент. `agent_id` в общем
styx-daemon = имя профиля (базовый профиль → `default`, именованный → его
имя). Один gateway-процесс на профиль; styx-daemon общий на все профили.
Чистая установка Styx на Hermes оставляет Styx установленным, но **не
подключённым ни к одному профилю** (включая базовый): bundled memory-shim
(§ 7.1) делает `StyxMemoryProvider` обнаружимым из любого профиля, но ни один
профиль его не использует — все работают на штатной памяти Hermes, пока их
явно не привяжут командой ниже. Авто-патча config больше нет (§ 7.1).

**Предусловие.** В env hermes-контейнера должны быть `STYX_DATABASE_URL`
(гейт выбора провайдера, § 7.1), `STYX_DAEMON_URL` и `STYX_HTTP_TOKEN`
(§ 4.2). Без `STYX_DATABASE_URL` провайдер не выберется даже после attach.
Эти переменные **контейнер-уровневые** — общие для всех профилей; `--clone`
копирует per-profile `.env` (идентичность профиля), но connection-vars Styx
берутся из env контейнера, не из профильного `.env`.

Все команды ниже — формат `docker exec -u hermes <hermes-container>
/opt/hermes/.venv/bin/styx-hermes-setup …`. В test-стеке
(`docker/docker-compose.test.yml`) hermes-контейнер — `styx-test-hermes`,
postgres — `styx-test-postgres`, `HERMES_HOME=/opt/data`. В произвольном
деплое имена контейнеров узнать через `docker compose -f <file> ps`.

**Применение attach — test-стек vs прод.**
- *Test-стек*: hermes-контейнер живёт как `sleep infinity`, постоянного
  gateway нет — профиль прогоняется разовым `hermes chat` (читает config
  заново при каждом запуске), поэтому attach действует **со следующего
  `hermes chat`, без рестарта**.
- *Прод* (`command=["gateway","run"]`): на каждый профиль свой long-running
  gateway (s6). Живой gateway переписывает `config.yaml` из памяти
  (`save_config_value`) → после attach **рестартнуть gateway этого профиля**.
  В одно-контейнерном test-стеке рестарт контейнера задел бы все профили; в
  проде рестартится только сервис нужного профиля.

**1. Подключить БАЗОВЫЙ профиль:**
```bash
docker exec -u hermes <hermes> /opt/hermes/.venv/bin/styx-hermes-setup \
  --attach --hermes-home /opt/data
```
Ожидаемый stdout (дословно):
```
attached '<name>' to Styx:
  memory.provider = styx-memory
  plugins.enabled += styx
  (context.engine не выставляется — компрессию ведёт сам Hermes)
  config: <path>/config.yaml
  backup: <path>/config.yaml.bak.<YYYYMMDD-HHMMSS>
Restart the profile gateway / container to apply (a running gateway reverts config edits).
```
Применить: в test-стеке — следующий `hermes chat` (рестарт не нужен); в
проде — **рестартнуть gateway этого профиля** (иначе живой gateway перезапишет
config из памяти и откатит attach). См. «Применение attach» выше.

**2. Подключить ИМЕНОВАННЫЙ профиль.** Профилю сперва нужен `config.yaml`.
Голый `hermes profile create <name>` его **НЕ создаёт** → attach выдаст
ошибку (см. п. 4). Создавай с наследованием config от активного профиля:
```bash
docker exec -u hermes -e HOME=/opt/data <hermes> \
  /opt/hermes/.venv/bin/hermes profile create <name> --clone
```
(`--clone` копирует `config.yaml`/`.env`/`SOUL.md` из активного профиля.)
Затем:
```bash
docker exec -u hermes <hermes> /opt/hermes/.venv/bin/styx-hermes-setup \
  --attach --profile <name> --hermes-home /opt/data
```
Применить как в п. 1 (test-стек: следующий `hermes chat` под профилем; прод:
рестарт gateway профиля). Если клонируешь от **уже подключённой** базы — клон
уже несёт styx-config, attach будет no-op (см. п. 3); клонируешь от
неподключённого профиля — attach патчит config.

**3. Идемпотентность.** Повторный attach уже подключённого профиля:
```
'<name>' already attached to Styx; no changes
```
EXIT 0, новый бэкап **не создаётся**.

**4. Ошибка «нет config»** (EXIT 1, дословно):
```
Config not found for profile '<name>' at <path>/config.yaml. The profile has no config.yaml yet — initialize it first (run the profile once), then re-run --attach.
```
Что делать: создать профиль через `--clone` (п. 2) **либо** один раз
запустить профиль, чтобы Hermes лениво создал config, затем повторить attach.

**5. Бэкап и откат.** Каждый реальный патч пишет `config.yaml.bak.<ts>` —
дословную копию исходника. attach переписывает весь `config.yaml` через YAML
round-trip, поэтому **комментарии / форматирование штатного config
теряются**; дословный исходник остаётся в `.bak`. Detach вручную:
восстановить из `.bak.<ts>` + рестарт.

**6. Выравнивание agent_id под существующую линию `я`.** Если имя профиля
отличается от уже накопленного styx-`agent_id` (миграция агента в Styx),
привести id командой `styx rename-agent <old> <new>` (§ 4.6) — чтобы профиль
смотрел на накопленную память, а не на пустого агента.

**7. Верификация.** Прогнать профиль (создаёт его `agent_id` в БД) — `hermes
chat` под `HERMES_HOME` этого профиля. `agent_identity` (=`agent_id`)
выводится из `HERMES_HOME`: `/opt/data`→`default`,
`/opt/data/profiles/<name>`→`<name>`:
```bash
# именованный профиль agent-a (agent_id=agent-a):
docker exec -u hermes -e HOME=/opt/data/profiles/agent-a \
  -e HERMES_HOME=/opt/data/profiles/agent-a styx-test-hermes \
  /opt/hermes/.venv/bin/hermes chat -Q -q "ping" -m <model>
```
Затем проверить, что профиль появился отдельным `agent_id`:
```bash
docker exec styx-test-postgres psql -U postgres -d styx -c \
  "select agent_id, count(*) from memories group by agent_id order by agent_id;"
```
Базовый профиль → `default`, именованный → его имя. Контент изолирован
per-agent.

**8. Чистая установка.** Чтобы воспроизвести чистый старт (Styx ни к одному
профилю не подключён), нужен **чистый `HERMES_HOME` volume**: переиспользуемый
volume может нести
styx-привязку от прошлых сессий (config уже пропатчен).

## 5. Validation

```bash
# Daemon живой
curl -s http://127.0.0.1:8788/healthz | jq .
# {"status":"ok","postgres":"ok","version":"<version>",...}

# Inspect API schema
curl -s http://127.0.0.1:8788/openapi.json | jq '.paths | keys'
curl -fsS http://127.0.0.1:8788/openapi.json | jq -e \
  '.paths["/cognition/preturn"] and .paths["/cognition/commit"]'

# Из Hermes-process (one-shot turn; актуальный проверенный host — v1.1.3,
# subcommand — chat, не ask)
hermes chat -q "Привет"  # в логах: "StyxMemoryProvider initialized" + "Styx pre_llm_call hook зарегистрирован"
```

После двух последовательных validation-turn'ов проверьте журнал без вывода
содержимого сообщений:

```sql
SELECT count(*) AS acts,
       count(*) FILTER (WHERE status = 'completed') AS completed
FROM cognitive_acts
WHERE agent_id = 'agent_demo';

SELECT status, count(*)
FROM cognitive_consequences
WHERE agent_id = 'agent_demo'
GROUP BY status ORDER BY status;

SELECT status, count(*) AS outcomes,
       max(clock_timestamp() - updated_at) AS oldest_age
FROM cognitive_act_reductions
WHERE agent_id = 'agent_demo'
GROUP BY status ORDER BY status;

SELECT projection_status, projection_available,
       line_version, covered_line_version,
       pending_reduction_count,
       (coverage_count = source_count AND coverage_hash = source_hash) AS exact_coverage
FROM will_projections
WHERE agent_id = 'agent_demo';
```

Устойчивый рост возраста `pending|running|retryable`, появление
`terminal_failure`, ненулевой `pending_reduction_count` без снижения или
длительный `stale|degraded` carrier требуют проверки worker logs и
доступности `STYX_LLM_URL`. Retry sweeper не бесконечен: после
`STYX_ACT_RESIDUE_MAX_ATTEMPTS` outcome терминализируется. Не переводите
reduction rows или queue tasks вручную без отдельной recovery-процедуры:
ledger, task attempt и causal frontier должны оставаться согласованными.

Не включайте `channel_input`, `channel_output`, action/consequence content или
reducer input/result или provider credentials в deploy-логи и тикеты.

### Проверка фоновой редукции Hermes

HTTP 200 от `/model/host/complete` подтверждает приём сообщения исполнителя.
Итог редукции проверяйте отдельно. Для одного акта подставьте его UUID
в запрос. Значение NULL в `same_session` означает, что сравнение недоступно.

```sql
SELECT c.id, r.status, r.attempt_count, r.last_error_code,
       c.metadata #>> '{continuity_resolution,parent_source}' AS parent_source,
       p.id AS parent_id, c.session_id = p.session_id AS same_session,
       pr.status AS parent_status, pr.last_error_code AS parent_error
FROM cognitive_acts c
JOIN cognitive_act_reductions r ON r.agent_id = c.agent_id AND r.act_id = c.id
LEFT JOIN cognitive_acts p ON p.agent_id = c.agent_id AND p.host_key = c.declared_parent_key
LEFT JOIN cognitive_act_reductions pr ON pr.agent_id = p.agent_id
     AND pr.act_id = p.id AND pr.reducer_version = r.reducer_version
WHERE c.id = '<act_uuid>'::uuid;
```

В режиме `STYX_LLM_BACKEND=host` обновите пакет `styx-hermes` вместе с
зависимостью `jsonschema` в окружении Hermes. Если ответ на редукцию акта
не разбирается как JSON или нарушает схему, адаптер при наличии времени
повторяет вызов модели один раз с уточнённой инструкцией. Модель повторно
получает исходные данные акта. Это может увеличить расход токенов.
Оба вызова используют общий таймаут и одну попытку задачи. Ответ проходит
ту же проверку, включая ограничение `reason` в 240 символов. При двух
невалидных ответах исполнитель передаёт `invalid`. В журнале Hermes
ищите `Reduction output rejected` с категорией, типом корневого значения,
безопасным путём и номером вызова.

* `host_output_rejected` означает, что исполнитель передал `invalid`.
  При `host_output_not_json` ядро не смогло извлечь JSON из ответа `ok`.
  При `reducer_schema_mismatch` ответ не прошёл проверку редуктора.
* `act_reduction_input_missing`, `invalid_reduction_input_hash`,
  `act_reduction_input_hash_mismatch` и `invalid_reduction_input` относятся
  к подготовке данных до генерации. Прочие терминальные ошибки модели
  сохраняют код `reducer_terminal`. Старые записи с этим кодом неоднозначны.
* При `parent_terminal_failure` начните с родителя. Дочерний акт сохраняет
  зависимость и завершается без повторов. При `dependency_pending` родитель
  ещё может завершиться, действуют обычные ограничения повторов.

В Hermes v1.0.3 маршрут `/v1/chat/completions` без явного
`X-Hermes-Session-Id` вычисляет ID по профилю, системному промпту и первому
сообщению пользователя. Разные `X-Hermes-Session-Key` допускают совпадение ID.
Для независимых проверок используйте отдельные сессии с разными явными ID
и сверяйте `X-Hermes-Session-Id` в ответах. Источник `explicit` означает,
что хост передал родителя, `session_inferred` — что его выбрало ядро по сессии.

## 6. Troubleshooting

### Daemon не стартует: `STYX_HTTP_BIND=0.0.0.0 != loopback требует STYX_HTTP_TOKEN`

Это loopback rule. Поставь `STYX_HTTP_TOKEN`:
```bash
export STYX_HTTP_TOKEN="$(openssl rand -hex 32)"
```

Или binding на 127.0.0.1 (если Hermes на той же машине).

### Hermes падает: `styx-core daemon недоступен`

Проверь что daemon запущен и доступен по `STYX_DAEMON_URL`:
```bash
curl -fsS http://127.0.0.1:8788/healthz
```

### `/healthz` отдаёт `503 postgres=down`

Daemon не может подключиться к `STYX_DATABASE_URL`. Проверь DSN, доступ
к Postgres и применённость миграций (`styx migrate`).

### `/readyz` отдаёт `503 ollama=down`

`STYX_OLLAMA_URL` недоступен или Ollama не отвечает. Liveness (`/healthz`)
независим от Ollama.

### `/analytics` показывает растущий `pending_indexing.memories > 0`

Это NULL-хвосты длинных ходов (embedding не добит). Само не рассосётся:
авто-комплитера нет. Если счётчик растёт и не падает — **периодический
reembed не настроен**, см. § 4.5. Разовый прогон — `styx reembed` или
`POST /maintenance/reembed`.

## 7. Docker

См. `docker/docker-compose.test.yml` — готовый стек для integration-тестов
и быстрого деплоя. Сервисы: `postgres`, `styx-daemon`, `hermes-styx`
(Hermes-фронт) + `openclaw-gateway`, `openclaw-cli` (OpenClaw-track).
Собирается:

```bash
docker compose -f docker/docker-compose.test.yml --env-file .env up -d --build
```

`.env` содержит `OLLAMA_HOST_IP`, `STYX_HTTP_TOKEN`, провайдерские ключи
для Hermes и воспроизводимые host pins. Canonical defaults:

```dotenv
HERMES_IMAGE=nousresearch/hermes-agent:v1.1.3
OPENCLAW_IMAGE=ghcr.io/openclaw/openclaw:2026.12.23
```

OpenClaw `2026.12.23` совпадает с plugin SDK в `extensions/styx/package-lock.json`.
Override `OPENCLAW_IMAGE=ghcr.io/openclaw/openclaw:latest` разрешён только как
отдельный latest-compat lane: его результат документируется отдельно и не
заменяет canonical pin. Аналогично, override `HERMES_IMAGE` не считается
canonical cognition deployment без отдельной compat-валидации exact tag/package.

### 7.1. hermes-styx обёртка на s6-overlay образе

Базовый образ `nousresearch/hermes-agent` — **s6-overlay**. `gateway` в нём
не самостоятельный бинарь на PATH: его поднимает s6-супервизор, а docker
CMD маршрутизируется `main-wrapper.sh` в `s6-setuidgid hermes hermes
gateway run`. Поэтому:

- **Styx ставится в образ** (pip: `styx-core` + `styx-hermes`), а
  **bundled memory-shim** копируется в `/opt/hermes/plugins/memory/styx-memory/`
  (Dockerfile `COPY`) → `StyxMemoryProvider` **обнаружим из любого профиля**.
  Bundled-каталог приоритетнее user-`$HERMES_HOME/plugins/`. Bundled-shim
  через `COPY` работает на любой базе, но runtime Hermes рассчитан на s6.
- **Авто-attach'а НЕТ.** В чистом образе shim обнаружим, но
  **ни один профиль не подключён**, включая базовый. Все профили работают на
  штатной памяти Hermes, пока их явно не подключат. Авто-патч `config.yaml`
  при старте контейнера ретайрен (cont-init `30-styx-bootstrap` удалён,
  `docker/styx-bootstrap.sh` ретайрен). Привязка профиля — явный
  идемпотентный шаг `styx-hermes-setup --attach` (см. § 4.7).
- **Конфигурация доступности per-profile:** достаточно `STYX_DAEMON_URL`
  в secret/environment scope профиля или `daemon_url` в его `styx.json`.
  Legacy `STYX_DATABASE_URL`/`database_url` также остаётся маркером настройки;
  сам адаптер работает по HTTP и не требует DSN базы в каждом профиле.
- **`HERMES_IMAGE` — exact `nousresearch/hermes-agent:v1.1.3`** для
  canonical contract; override обязан оставаться s6-overlay образом и является
  отдельным compat lane (нужно для маршрутизации gateway-CMD через
  `main-wrapper.sh`).
- **Production Compose обязан задать `command: ["gateway","run"]`**:
  официальный образ v1.1.3 не задаёт Docker CMD. В test-стеке команда —
  `["sleep","infinity"]` (контейнер живёт для
  `docker compose exec ... pytest` / `docker exec ... styx-hermes-setup`).
