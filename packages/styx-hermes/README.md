# styx-hermes

Релиз [`v1.0.34`](https://github.com/colibri11/styx/releases/tag/v1.0.34)
включает `styx-hermes 1.11.6` и `styx-core 1.17.0`.
Текущий адаптер проверен с [Hermes Agent v1.1.3](https://github.com/NousResearch/hermes-agent/releases/tag/v1.1.3) на коммите `2973acab88a1`.

Hermes показывает результат предварительного поиска в `MemoryManager.recall_outcomes()`. В обычном ходе Styx передаёт контекст через `pre_llm_call` один раз. Поэтому для пустого `prefetch` ожидается `no_match`, а при пропуске поиска — `skipped`. Наличие контекста Styx проверяйте по фактическому запросу к модели.

[Вектор воли](https://github.com/colibri11/styx/blob/v1.0.34/docs/WILL.md) вычисляется в ядре без обращения к модели Hermes.
При открытом противоречии ядро учитывает проверенный опыт из связанных областей. Новых настроек для этого не требуется.

[Память об объектах мира](https://github.com/colibri11/styx/blob/v1.0.34/docs/WORLD.md) поступает в текущий ход и в
штатный механизм сжатия Hermes. Команда `styx-hermes-import` проверяет
исходный профиль локально. Отправка в Styx требует флага `--apply`.

[Выбор модели по типу задачи и ночной исполнитель](https://github.com/colibri11/styx/blob/v1.0.34/docs/SLEEP.md).
Слоты наследуют `auxiliary.styx_memory`. Команда `styx-hermes-executor`
обслуживает один профиль без открытого чата. Для оценки важности Hermes
получает JSON Schema. При включённом сне один запрос за цикл может уйти
на повторную оценку через тот же слот `styx_importance`.

При включённом сне агент видит потребность в отдыхе. Инструмент `styx_request_sleep` требует текущего адресуемого сеанса, действующего обработчика сообщений и разрешения Hermes `plugins.entries.styx.allow_gateway_injection: true` для продолжения в том же профиле.

Тонкая Hermes-обёртка для styx-core. Регистрирует слоты Hermes
(`MemoryProvider`, три `Transport`, `pre_llm_call` и `post_llm_call` hooks)
и проксирует все вызовы по HTTP в `styx-core` daemon.

Hermes 1.0 обслуживает несколько профилей в одном процессе. Привязки
клиентов и bounded cognition coordination изолированы по текущему Hermes
profile home, а session/turn keys — внутри этого профиля. Credentials
читаются из secret scope Hermes при создании клиента. Остановка одной
сессии сохраняет другие привязки; orphan-профиль не наследует чужую память.

`pre_llm_call` получает единый fenced envelope через `/cognition/preturn`,
передаёт физический `host_key` когда Hermes его предоставляет и сохраняет
`snapshot_token`. Same-act preturn retry идемпотентен; abandoned snapshot не
теряет feedback навсегда — observation lease делает доставку recoverable
at-least-once. `post_llm_call` после завершения tool loop
передаёт finalized channel projection, ordered bounded tool trajectory,
`host_key`, declared parent и snapshot в `/cognition/commit`. Retry одного
физического turn идемпотентен по `host_key`; declared ancestry не выводится из
времени доставки. Ack идемпотентен; exactly-once при падении host не
обещается. Terminal hook fail-open: сбой Styx не меняет уже завершённый ответ
Hermes.

### Размер вставки памяти

Адаптер учитывает `hooks.output_spill.max_chars` активного профиля Hermes.
Без явного лимита Hermes v1.1.3 рассчитывает бюджет по окну модели.
Styx ограничивает вставку 16 000 символами и при отсутствии привязки к
текущей сессии использует нижний предел Hermes в 8 000. Ядро добавляет
найденные записи по порядку релевантности, пока они помещаются. Для профиля,
которому нужен весь бюджет Styx в 16 000 символов, добавьте в его `config.yaml`:

```yaml
hooks:
  output_spill:
    max_chars: 16000
```

Лимит действует на каждый хук профиля, в том числе сторонние. Используйте
адаптер и ядро с поддержкой согласования бюджета. Со старым ядром эта
настройка также позволяет передать весь подготовленный блок. Если лимит
меньше блока старого ядра, адаптер пропустит вставку с предупреждением и
оставит наблюдения доступными для повторной доставки после истечения аренды.

### Запись завершённого хода

Adapter передаёт bounded finalized projection до 64 ordered
`call|result|error` events суммарно. Явный client method
`cognition_observe` предназначен только для независимо пришедших после act,
предварительно редуцированных различий. `result`/`error`, уже увиденные внутри
этого tool loop, остаются same-act journal events и не переиздаются как
future observation. После commit core создаёт durable reduction outcome;
canonical reducer асинхронно выводит 0..4 evidence-bound residues и обновляет
causal carrier. Повтор с тем же `host_key`, но иным bounded request получает
`409`, а не молча принимается как прежний act.

Legacy `/pre_llm_inject` и `/affect/observe_turn` + provider `sync_turn`
используются только в mixed-version deployment, когда cognition endpoint
ответил именно `404`. Другие HTTP-ошибки не запускают двойную запись.

На стороне Hermes-процесса нет durable или authoritative state Styx.
Адаптер держит только bounded transient coordination caches для
snapshot/ancestry и idempotent retry; после рестарта источником истины остаётся
daemon/PostgreSQL (`styx daemon run`).

Клиент также предоставляет только явные `social_*` methods для scoped social
ledger. Они не вызываются lifecycle hooks автоматически. Для `/social/*`
Hermes читает отдельный `STYX_SOCIAL_TOKEN` и передаёт его только как
`X-Styx-Social-Token`; verified act дополнительно получает exact-body HMAC
подпись. Обычный daemon bearer не заменяет этот credential.

См. корневой [`README.md`](../../README.md) для установочного пути,
[`docs/HTTP_API.md`](../../docs/HTTP_API.md) для контракта API и
[`docs/DEPLOYMENT.md`](../../docs/DEPLOYMENT.md) для порядка обновления.
