# styx — OpenClaw plugin (TypeScript)

Версия плагина в исходниках Styx v1.0.34 — **0.9.4**.

С ядром 1.17.0 и схемой БД 0019 плагин получает
[контекст объектов мира](../../docs/WORLD.md) и, при наличии оснований и места,
[гипотезу продолжения](../../docs/WILL.md) в обычном блоке перед ходом агента.
При открытом противоречии ядро учитывает проверенный опыт из связанных областей. Новых настроек для этого не требуется.

При [включённом сне](../../docs/SLEEP.md) агент получает оценку нагрузки и может запросить консолидацию через `styx_request_sleep`. Продолжение использует внутреннее событие OpenClaw с привязкой к исходному назначению сеанса. Повторная настройка расписания не требуется.
Требуется Node **>=24.16.0 <25 или >=26.1.0**; Node 22 и 25 не поддерживаются.

OpenClaw plugin под `~/.openclaw/plugins/styx/`. Подключает Styx-core
(FastAPI HTTP API daemon) к OpenClaw gateway: tools (`api.registerTool`) и
durable context engine (`api.registerContextEngine`).

Требуется **OpenClaw >= 2026.12.5**. Плагин собирается и проверяется с
точно закреплённым OpenClaw **2026.12.23** из lock-файла. Он объявляет current-turn fence и atomic
idempotent advancement, поэтому OpenClaw не деградирует persistent turn к
legacy context engine.

`ContextEngine.assemble` вызывает `/cognition/preturn` и добавляет один
`<styx-cognitive-continuity>` block в порядке: whole-line causal carrier →
continuity freshness → current posture → frozen observations → reconstructed
subjective traces.
OpenClaw AgentMessage возвращаются без нормализации: tool calls, multimodal
parts и provider metadata остаются у host. Встроенный memory prompt OpenClaw
добавляется ровно один раз рядом со Styx block.

Принятый durable turn записывает `ContextEngine.commitTurn`, который OpenClaw
вызывает через SQLite outbox и повторяет после restart. Core атомарно выбирает
последний live snapshot только той же session, выводит parent из последнего
принятого session act и дедуплицирует по advancement key. `agent_end` и prompt
hooks не являются владельцами finality и плагином не регистрируются.

Observations выдаются по recoverable lease: fallback-повтор того же prompt
получает точный сохранённый envelope, а accepted `commitTurn` подтверждает
только snapshot своей session. Истёкший или отсутствующий snapshot не
заменяется данными другой session.

Plugin передаёт bounded finalized projection до 64 ordered
`call|result|error` events суммарно. Result/error, уже увиденный внутри акта,
остаётся same-act journal event и не возвращается следующему акту как новое
наблюдение. Client предоставляет явный `cognitionObserve` только sensor/
connector-интеграциям для предварительно редуцированных post-act различий.
Commit создаёт durable reduction outcome; canonical reducer
асинхронно выводит 0..4 evidence-bound residues и перестраивает causal
carrier. Повтор advancement key с изменённым bounded request получает `409`.

Typed client содержит отдельные явные операции scoped social evidence, но ни
context engine, ни hooks не вызывают их по dialogue/model output. Sensitive
option `socialToken` посылается только в `X-Styx-Social-Token` на `/social/*`;
verified act дополнительно подписывается exact-body HMAC. Без credential
social surface остаётся deny-by-default.

Архитектурный контракт — в корневом `README.md` и `docs/HTTP_API.md`.

## Связь с Docker-стеком

В `/home/node/.openclaw/plugins/styx` монтируются только `dist/`, `skills/`,
`package.json` и `openclaw.plugin.json` в режиме чтения. Контейнеры:
- `openclaw-gateway` — runtime
- `openclaw-cli`     — для `openclaw plugins install/inspect/...`

После `npm run build` изменения в `extensions/styx/dist/...` сразу видны
обоим контейнерам без rebuild Docker image. Для активации нового captured
runtime перезапустите Gateway после завершения активных turn.

## Структура

```
extensions/styx/
├── openclaw.plugin.json   # манифест (id, capabilities, entry, skills)
├── package.json           # зависимости + build/test скрипты
├── src/
│   ├── index.ts           # definePluginEntry — entry point
│   ├── client.ts          # HTTP клиент к styx-daemon (8788)
│   ├── context-engine.ts  # assemble/commitTurn/compact/maintenance lifecycle
│   ├── hooks/agent-end.ts # bounded message/tool projection helpers
│   └── tools/             # 18 tools (recall/store/search_archive/...)
├── skills/                # LLM runbook'и (мини-волна 26.6)
│   ├── styx-capture/SKILL.md      # когда вызывать styx_store
│   ├── styx-recall/SKILL.md       # когда explicit query (после automatic block)
│   ├── styx-reinterpret/SKILL.md  # переосмысление как weighted blend
│   └── styx-ingest/SKILL.md       # document file → cited archive
├── dist/                  # tsc output
└── scripts/               # contract tests (host integration в styx-core)
```

## Skills (LLM runbook'и)

Манифест содержит `"skills": ["./skills"]` — OpenClaw runtime подгружает четыре SKILL.md в системный промпт когда description matches запрос пользователя. Это **инженерная дисциплина использования tool'ов для LLM**, а не онтологическое описание системы:

- **styx-capture** — когда вызывать `styx_store`, что **не** делать (дублирование dialogue, pre-check duplicates, фрагменты помещающиеся в текущий turn).
- **styx-recall** — сначала прочитать fenced cognition envelope, не дублировать его explicit recall. Дальше — subjective traces, cited archive/dialogue evidence, knowledge graph и scoring diagnostics.
- **styx-reinterpret** — weighted blend embeddings как текущая инженерная политика Styx, а не норма трактата. Когда reinterpret vs supersede vs correction, choosing weight, что апплай deferred 30-90s.
- **styx-ingest** — `styx_ingest_document`: file → archive
  (PDF/DOCX/XLSX/Markdown через core-парсеры, волна 28). Тело остаётся
  pull-only архивом; создаётся одна короткая act-marker memory с
  `memory_domain=external_evidence`, `line_eligible=false`, а dedup retry её
  не дублирует.

Концептуальный корпус зафиксирован на
[IAm v2.0](https://github.com/colibri11/IAm/tree/v2.0): главный трактат
[«Я есть. Я личность»](https://github.com/colibri11/IAm/blob/v2.0/IAmBook.md),
[«Онтология различения»](https://github.com/colibri11/IAm/blob/v2.0/IAmOntologyOfDistinction.md),
[«Геометрия редукции»](https://github.com/colibri11/IAm/blob/v2.0/IAmReductionGeometry.md)
и прикладная
[«Философия Кремния»](https://github.com/colibri11/IAm/blob/v2.0/IAmPhilosophyOfSilicon.md).
Скиллы описывают только actually-implemented инженерное поведение; каждый
field соответствует tool factory в `src/tools/*.ts`.

## Sanity-check (после `docker compose up -d --wait`)

```bash
# Plugin виден в gateway
docker compose -f docker/docker-compose.test.yml exec openclaw-cli \
  node /app/dist/index.js plugins inspect styx --runtime --json

# styx-daemon доступен из openclaw сети
docker compose -f docker/docker-compose.test.yml exec openclaw-cli \
  node -e "fetch('http://styx-daemon:8788/healthz').then(r=>r.json()).then(console.log)"
```

Для ручной установки из `extensions/styx` подготовьте отдельный каталог.
При подключении дерева разработки вместе с `node_modules` OpenClaw 2026.12.23
может сообщить о конфликте записей пакета (`conflicting child rows`).

```sh
npm ci
npm run build
plugin_dir="$HOME/.openclaw/plugins/styx"
mkdir -p "$plugin_dir"
cp -R dist skills package.json openclaw.plugin.json "$plugin_dir/"
openclaw plugins install --link --force --accept-capabilities "$plugin_dir"
openclaw plugins inspect styx --runtime --json
```

В тестовом Compose скрипт запуска регистрирует путь командой
`openclaw plugins install --link --force --accept-capabilities <path>`
до старта Gateway. Она сохраняет managed install record; bare load path
не сохраняет provenance и capability acceptance в новом OpenClaw.
